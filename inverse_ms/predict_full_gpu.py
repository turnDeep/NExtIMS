"""
Full-Scale GPU Ensemble Inference CLI (256k Candidate Library, 2,214-bit FP).

Loads the 3 heterogeneous PyTorch models trained on 236,036 unique NIST17 molecules:
  - Model A: DeepResNetMLP
  - Model B: SpecCNNResNet (Multi-Scale 1D-CNN + SE)
  - Model C: PeakSetTransformer (Top-64 Peak Set + Sinusoidal m/z + Self-Attention)
and ranks candidate chemical structures from the full 256,036-molecule library using
Weighted Full Bayesian LLR.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import torch

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import score_candidates
from inverse_ms.predict import KEY_MACCS_LABELS, parse_single_msp_entry
from inverse_ms.torch_models import (
    DeepResNetMLP,
    PeakSetTransformer,
    SpecCNNResNet,
    extract_top_peaks,
)


class FullScaleInverseMSPredictor:
    def __init__(
        self,
        exp_dir: str = r"D:\NExtIMS_scale\exp_full",
        cache_dir: str = r"D:\NExtIMS_scale\cache_full",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        exp_path = Path(exp_dir)

        scaler = np.load(exp_path / "v2_scaler.npz")
        self.x_mean = scaler["x_mean"]
        self.x_std = scaler["x_std"]

        cal = np.load(exp_path / "ensemble_calibration.npz")
        self.bit_prior = cal["bit_prior"]
        self.bit_weight = cal["bit_weight"]
        self.weights = cal["weights"]

        self.m_res = DeepResNetMLP(in_dim=1864, out_dim=2214, hidden_dim=1024, n_blocks=3).to(self.device)
        self.m_res.load_state_dict(torch.load(exp_path / "model_a_resnet_mlp.pt", map_location=self.device, weights_only=True))
        self.m_res.eval()

        self.m_cnn = SpecCNNResNet(out_dim=2214).to(self.device)
        self.m_cnn.load_state_dict(torch.load(exp_path / "model_b_spec_cnn.pt", map_location=self.device, weights_only=True))
        self.m_cnn.eval()

        self.m_trf = PeakSetTransformer(out_dim=2214, d_model=192, nhead=6, num_layers=3, stat_dim=64).to(self.device)
        self.m_trf.load_state_dict(torch.load(exp_path / "model_c_peak_transformer.pt", map_location=self.device, weights_only=True))
        self.m_trf.eval()

        self.meta, _, _, _, self.y_all = load_full_dataset(cache_dir)
        self.v022_model = None
        self.v022_weights = None
        w_path = exp_path / "v022_dual_fusion_weights.npz"
        if w_path.exists():
            self.v022_weights = np.load(w_path)["weights"]

    def _ensure_v022(self):
        if self.v022_model is not None:
            return
        v022_scripts = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
        if v022_scripts not in sys.path:
            sys.path.insert(0, v022_scripts)
        import run_full_feedback_off_experiment as FULL
        run_dir = Path(
            r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\verification\v022_r04_full_continuation_20261014\run"
        )
        state = torch.load(run_dir / "best_model.pth", map_location="cpu", weights_only=False)
        model = FULL.COMPONENT.ComponentModel(**state["model_config"]).to(self.device)
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.eval()
        self.v022_model = (model, FULL)

    @torch.no_grad()
    def predict_spectrum(
        self,
        mz: np.ndarray,
        intensity: np.ndarray,
        formula: Optional[str] = None,
        mw: Optional[float] = None,
        mw_tol: float = 1.0,
        top_k: int = 5,
        use_v022: bool = False,
        shortlist_k: int = 20,
    ) -> Dict:
        mz_u16 = np.asarray(mz, dtype=np.uint16)
        int_u16 = np.asarray(intensity, dtype=np.uint16)
        indptr = np.array([0, len(mz_u16)], dtype=np.int64)

        X_v2 = (extract_v2_domain(indptr, mz_u16, int_u16) - self.x_mean) / self.x_std
        xt = torch.from_numpy(X_v2).to(self.device)

        p_res = torch.sigmoid(self.m_res(xt)).cpu().numpy()[0]
        p_cnn = torch.sigmoid(self.m_cnn(xt)).cpu().numpy()[0]

        pmz, pint, pnl, pmask = extract_top_peaks(indptr, mz_u16, int_u16, max_peaks=64)
        p_trf = torch.sigmoid(
            self.m_trf(
                torch.from_numpy(pmz).to(self.device),
                torch.from_numpy(pint).to(self.device),
                torch.from_numpy(pnl).to(self.device),
                torch.from_numpy(pmask).to(self.device),
                torch.from_numpy(X_v2[:, -64:]).to(self.device),
            )
        ).cpu().numpy()[0]

        prob = np.clip(
            float(self.weights[0]) * p_res + float(self.weights[1]) * p_cnn + float(self.weights[2]) * p_trf,
            1e-5,
            1.0 - 1e-5,
        )

        # Functional groups from MACCS (tail 166 bits starting at index 2048)
        maccs_p = prob[2048:]
        fg_preds = [(label, float(maccs_p[k])) for k, label in KEY_MACCS_LABELS.items() if k < len(maccs_p)]
        fg_preds.sort(key=lambda x: -x[1])

        mask = np.ones(len(self.meta), dtype=bool)
        if formula:
            mask &= self.meta["formula"].values == formula
        elif mw is not None:
            mask &= np.abs(self.meta["mw"].values - mw) <= mw_tol

        pool_idx = np.where(mask)[0]
        if len(pool_idx) == 0:
            return {"functional_groups": fg_preds[:10], "candidates": [], "pool_size": 0}

        scores = score_candidates(prob, self.y_all[pool_idx], "bayesian_llr_full", self.bit_prior, self.bit_weight)

        if use_v022 and len(pool_idx) >= 2:
            self._ensure_v022()
            v022_model, FULL = self.v022_model
            from torch_geometric.loader import DataLoader
            from spectral_feedback_support.data import make_graph
            from inverse_ms.eval_v022_rerank import spectral_similarities

            sl_order = np.argsort(-scores)[: max(top_k, shortlist_k)]
            sl_pool = pool_idx[sl_order]
            sl_inv = scores[sl_order]

            obs = np.zeros(1000, dtype=np.float32)
            mx = float(int_u16.max()) if len(int_u16) > 0 else 0.0
            if mx > 0:
                valid = (mz_u16 >= 1) & (mz_u16 <= 1000)
                obs[mz_u16[valid] - 1] = int_u16[valid].astype(np.float32) / mx
            mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

            graphs, g_pos = [], []
            for k, gi in enumerate(sl_pool):
                try:
                    graphs.append(make_graph(str(self.meta.iloc[int(gi)]["smiles"]), sample_id=int(gi)))
                    g_pos.append(k)
                except Exception:
                    pass

            c_raw = np.zeros(len(sl_pool), dtype=np.float32)
            c_ss = np.zeros(len(sl_pool), dtype=np.float32)
            c_log = np.zeros(len(sl_pool), dtype=np.float32)
            if graphs:
                loader = DataLoader(graphs, batch_size=min(48, len(graphs)), shuffle=False)
                ptr = 0
                with FULL.COMPONENT.installed(FULL.RECIPE):
                    for batch in loader:
                        batch = batch.to(self.device)
                        pred, _, _ = FULL.BASE.forward(v022_model, batch)
                        for row in pred.detach().cpu().numpy().astype(np.float32):
                            pos = g_pos[ptr]
                            c_raw[pos], c_ss[pos], c_log[pos] = spectral_similarities(row, obs, mz_sqrt)
                            ptr += 1

            mat = np.column_stack([sl_inv, c_raw, c_ss, c_log]).astype(np.float32)
            z_mat = (mat - mat.mean(axis=0, keepdims=True)) / (mat.std(axis=0, keepdims=True) + 1e-6)
            w = self.v022_weights if self.v022_weights is not None else np.array([1.72, 1.12, -0.05, 1.07], dtype=np.float32)
            dual_scores = z_mat @ w
            order = np.argsort(-dual_scores)[:top_k]
            pool_idx = sl_pool
            scores = dual_scores
        else:
            order = np.argsort(-scores)[:top_k]

        cands = []
        for rank, pos in enumerate(order, 1):
            gi = int(pool_idx[pos])
            row = self.meta.iloc[gi]
            cands.append(
                {
                    "rank": rank,
                    "name": str(row["name"]),
                    "smiles": str(row["smiles"]),
                    "formula": str(row["formula"]),
                    "mw": float(row["mw"]),
                    "ik14": str(row["ik14"]),
                    "split": str(row["split"]),
                    "score": float(scores[pos]),
                }
            )
        return {"functional_groups": fg_preds[:10], "candidates": cands, "pool_size": len(pool_idx)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--msp", required=True)
    parser.add_argument("--entry-index", type=int, default=0)
    parser.add_argument("--use-formula", action="store_true")
    parser.add_argument("--use-mw", action="store_true")
    parser.add_argument("--use-v022", action="store_true", help="Enable Stage 2 EXP-V022/r04 forward reranking")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--exp-dir", default=r"D:\NExtIMS_scale\exp_full")
    parser.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\cache_full")
    args = parser.parse_args()

    entry = parse_single_msp_entry(args.msp, args.entry_index)
    predictor = FullScaleInverseMSPredictor(exp_dir=args.exp_dir, cache_dir=args.cache_dir)
    res = predictor.predict_spectrum(
        entry["mz"],
        entry["intensity"],
        formula=entry.get("formula") if args.use_formula else None,
        mw=entry.get("mw") if args.use_mw else None,
        top_k=args.top_k,
        use_v022=args.use_v022,
    )
    print(f"\nQuery: {entry.get('name')} | Formula={entry.get('formula')} | MW={entry.get('mw')} | Peaks={len(entry['mz'])}")
    print("Top Predicted Functional Groups:")
    for fg, p in res["functional_groups"][:8]:
        print(f"  {fg:32s}: {p*100:5.1f}%")
    print(f"\nTop-{args.top_k} Candidate Structures (Full 256k Library, pool={res['pool_size']}):")
    for c in res["candidates"]:
        print(f"  #{c['rank']} | {c['name'][:40]:40s} | {c['formula']:12s} | [{c['split']:5s}] | SMILES: {c['smiles']}")
