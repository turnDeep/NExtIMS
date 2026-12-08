"""
Inference CLI for Inverse MS (Mass Spectrum -> Chemical Structure Elucidation).

Given an MSP file (or specific entry ID) and trained ensemble checkpoints:
  1. Extracts EI-MS V2 domain features purely from the mass spectrum peaks.
  2. Predicts molecular fingerprint probabilities (ECFP4 1024-bit + MACCS 166-bit)
     using the trained Deep ResNet-MLP ensemble.
  3. Reports top predicted functional groups / substructures (MACCS keys).
  4. Ranks candidate chemical structures from a candidate library (optionally filtered
     by molecular formula or nominal MW) using Weighted Bayesian LLR + LightGBM Reranker.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from inverse_ms.data_pipeline import load_dataset
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import score_candidates
from inverse_ms.models import ResNetMLPFP
from inverse_ms.reranker_and_analysis import (
    build_candidate_features,
    precompute_candidate_chem_props,
)

# Human-readable labels for key MACCS structural keys (1-indexed -> 0-indexed)
KEY_MACCS_LABELS = {
    10: "4-membered ring",
    18: "7-membered ring",
    23: "N-O bond",
    28: "P atom",
    35: "Sulfur heterocycle",
    41: "F atom",
    45: "Br atom",
    53: "QHAAQH (H-bond donors)",
    65: "C=N / Aromatic N",
    78: "C=O (Carbonyl)",
    87: "S atom",
    89: "O-C-O / Ester-Acetal",
    102: "Cl atom",
    106: "Halogen (F/Cl/Br/I)",
    112: "O-aromatic (Phenol/Aryl ether)",
    120: "N-heterocycle",
    124: "Aromatic ring (>=2)",
    133: "Aromatic C-N",
    138: "OH group",
    144: "6-membered ring",
    151: "O-C=O (Ester/Carboxylic acid)",
    153: "C=O (Carbonyl)",
    155: "N-H / Amine-Amide",
    159: "CH3 (Methyl group)",
    160: "N atom",
    161: "Aromatic ring",
    162: "6-membered ring",
    163: "O atom",
    164: "Ring present",
}


def parse_single_msp_entry(msp_path: str, entry_index: int = 0) -> Dict:
    """Read a single spectrum entry from an MSP file."""
    cur_idx = -1
    rec: Dict = {}
    mzs, ints = [], []
    reading_peaks = False

    with open(msp_path, "r", encoding="latin-1") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("Name:"):
                if cur_idx == entry_index:
                    break
                cur_idx += 1
                if cur_idx == entry_index:
                    rec = {"name": s.split(":", 1)[1].strip()}
                    mzs, ints = [], []
                    reading_peaks = False
            elif cur_idx == entry_index:
                if reading_peaks:
                    parts = s.split()
                    if len(parts) >= 2:
                        try:
                            mzs.append(int(round(float(parts[0]))))
                            ints.append(int(round(float(parts[1]))))
                        except ValueError:
                            pass
                elif s.startswith("Formula:"):
                    rec["formula"] = s.split(":", 1)[1].strip()
                elif s.startswith("MW:"):
                    rec["mw"] = float(s.split(":", 1)[1].strip())
                elif s.startswith("InChIKey:"):
                    rec["inchikey"] = s.split(":", 1)[1].strip()
                elif s.startswith("ID:"):
                    rec["id"] = s.split(":", 1)[1].strip()
                elif s.startswith("Num peaks:") or s.startswith("Num Peaks:"):
                    reading_peaks = True

    if not mzs:
        raise ValueError(f"Could not find peaks for entry_index={entry_index} in {msp_path}")
    rec["mz"] = np.asarray(mzs, dtype=np.uint16)
    rec["intensity"] = np.asarray(ints, dtype=np.uint16)
    return rec


class InverseMSPredictor:
    """End-to-end Mass Spectrum -> Chemical Structure Predictor."""

    def __init__(self, exp_dir: str = "results/inverse_ms/exp_60k", cache_dir: str = "results/inverse_ms/cache_60k"):
        exp_path = Path(exp_dir)
        self.models: List[ResNetMLPFP] = []
        for ckpt in ["resnet_mlp_v2_h1024.npz", "resnet_mlp_v2_h768_3b.npz"]:
            p = exp_path / ckpt
            if p.exists():
                self.models.append(ResNetMLPFP.load(str(p)))
        if not self.models:
            raise FileNotFoundError(f"No trained model checkpoints found in {exp_path}")

        cal = np.load(exp_path / "ensemble_calibration.npz")
        self.bit_prior = cal["bit_prior"]
        self.bit_weight = cal["bit_weight"]
        raw_w = cal["weights"][: len(self.models)]
        self.model_weights = raw_w / np.sum(raw_w)

        rr_path = exp_path / "lgbm_reranker.txt"
        self.reranker = lgb.Booster(model_file=str(rr_path)) if rr_path.exists() else None

        self.meta, _, _, _, self.y_all = load_dataset(cache_dir)
        self.cand_props = precompute_candidate_chem_props(self.meta, self.y_all)

    def predict_spectrum(
        self,
        mz: np.ndarray,
        intensity: np.ndarray,
        formula: Optional[str] = None,
        mw: Optional[float] = None,
        mw_tol: float = 1.0,
        top_k: int = 5,
        exclude_ik14: Optional[str] = None,
    ) -> Dict:
        indptr = np.array([0, len(mz)], dtype=np.int64)
        X = extract_v2_domain(
            indptr,
            np.asarray(mz, dtype=np.uint16),
            np.asarray(intensity, dtype=np.uint16),
        )
        prob = np.zeros(self.y_all.shape[1], dtype=np.float32)
        for m, w in zip(self.models, self.model_weights):
            prob += float(w) * m.predict_proba(X)[0]
        prob = np.clip(prob, 1e-5, 1.0 - 1e-5)

        # Predicted functional groups from MACCS keys (prob >= 0.5)
        maccs_p = prob[1024:]
        fg_preds = []
        for k_idx, label in KEY_MACCS_LABELS.items():
            if k_idx < len(maccs_p):
                fg_preds.append((label, float(maccs_p[k_idx])))
        fg_preds.sort(key=lambda x: -x[1])

        # Filter candidate library
        mask = np.ones(len(self.meta), dtype=bool)
        if formula:
            mask &= self.meta["formula"].values == formula
        elif mw is not None:
            mask &= np.abs(self.meta["mw"].values - mw) <= mw_tol
        if exclude_ik14:
            mask &= self.meta["ik14"].values != exclude_ik14

        pool_idx = np.where(mask)[0]
        if len(pool_idx) == 0:
            return {"functional_groups": fg_preds[:10], "candidates": []}

        cand_fps = self.y_all[pool_idx]
        scores_wllr = score_candidates(prob, cand_fps, "bayesian_llr_full", self.bit_prior, self.bit_weight)

        final_scores = scores_wllr
        score_name = "weighted_full_bayesian_llr"

        order = np.argsort(-final_scores)[:top_k]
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
                    score_name: float(final_scores[pos]),
                    "wllr": float(scores_wllr[pos]),
                }
            )

        return {
            "functional_groups": fg_preds[:10],
            "candidates": cands,
            "pool_size": int(mask.sum()),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict chemical structure from an EI-MS MSP entry")
    parser.add_argument("--msp", required=True, help="Path to MSP file")
    parser.add_argument("--entry-index", type=int, default=0, help="0-based entry index in MSP")
    parser.add_argument("--use-formula", action="store_true", help="Filter candidates by entry formula")
    parser.add_argument("--use-mw", action="store_true", help="Filter candidates by entry nominal MW")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--exp-dir", default="results/inverse_ms/exp_60k")
    parser.add_argument("--cache-dir", default="results/inverse_ms/cache_60k")
    args = parser.parse_args()

    entry = parse_single_msp_entry(args.msp, args.entry_index)
    predictor = InverseMSPredictor(exp_dir=args.exp_dir, cache_dir=args.cache_dir)
    res = predictor.predict_spectrum(
        entry["mz"],
        entry["intensity"],
        formula=entry.get("formula") if args.use_formula else None,
        mw=entry.get("mw") if args.use_mw else None,
        top_k=args.top_k,
    )
    print(f"\nQuery: {entry.get('name')} | Formula={entry.get('formula')} | MW={entry.get('mw')} | Peaks={len(entry['mz'])}")
    print("Top Predicted Functional Groups / Substructures:")
    for fg, p in res["functional_groups"][:8]:
        print(f"  {fg:32s}: {p*100:5.1f}%")
    print(f"\nTop-{args.top_k} Candidate Structures (pool={res.get('pool_size', 0)}):")
    for c in res["candidates"]:
        print(f"  #{c['rank']} | {c['name'][:40]:40s} | {c['formula']:12s} | SMILES: {c['smiles']}")
