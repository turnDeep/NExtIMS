"""
Strict Leak-Free Double-Unseen Verification:
  Stage 1: Full 256k Inverse 3-Architecture GPU Ensemble (ResNet-MLP + 1D-CNN + Peak-Set Transformer)
  Stage 2: EXP-V022/r04 (51.96M GATv2Conv + Neutral-Loss Fusion 0.30 + ACT) Forward Reranker

Zero-leakage guarantee:
  - Weight tuning set: Inv='val'  AND EXP-V022='validation' (974 molecules, unseen by both)
  - Independent Test : Inv='test' AND EXP-V022='test'       (1,006 molecules, never used in
    training, validation, or checkpoint selection of either model!)

Evaluates across all 3 benchmarks against the Full 256k candidate library:
  A. Formula Isomer Retrieval (all 256k molecules sharing same formula, pool >= 2)
  B. Nominal MW Retrieval (up to 100 molecules sharing same integer MW)
  C. Open-Library Retrieval (10,000 unseen test molecules, no formula/MW constraint)
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
V022_RUN_DIR = Path(
    r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\verification\v022_r04_full_continuation_20261014\run"
)
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from scipy.optimize import minimize
from torch_geometric.loader import DataLoader

import run_full_feedback_off_experiment as FULL
from spectral_feedback_support.data import make_graph, split_for_smiles

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates
from inverse_ms.torch_models import (
    DeepResNetMLP,
    PeakSetTransformer,
    SpecCNNResNet,
    extract_top_peaks,
)


def build_obs_spectra_1000(indptr: np.ndarray, mz: np.ndarray, intensity: np.ndarray, indices: np.ndarray) -> Dict[int, np.ndarray]:
    """Build max-normalized 1,000-dim observed EI-MS spectra (matching EXP-V022/r04 target format)."""
    obs = {}
    for gi in indices:
        s, e = int(indptr[gi]), int(indptr[gi + 1])
        vec = np.zeros(1000, dtype=np.float32)
        if s < e:
            m = mz[s:e]
            v = intensity[s:e].astype(np.float32)
            mx = float(v.max())
            if mx > 0:
                valid = (m >= 1) & (m <= 1000)
                vec[m[valid] - 1] = v[valid] / mx
        obs[int(gi)] = vec
    return obs


@torch.no_grad()
def predict_inverse_ensemble(
    indices: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    exp_dir: Path,
    device: torch.device,
) -> np.ndarray:
    """Run Full 256k 3-architecture Inverse ensemble on selected query indices."""
    # Slice CSR spectra for only the requested indices (fast & low memory)
    sub_lens = np.array([int(indptr[i + 1] - indptr[i]) for i in indices], dtype=np.int64)
    sub_indptr = np.zeros(len(indices) + 1, dtype=np.int64)
    np.cumsum(sub_lens, out=sub_indptr[1:])
    sub_mz = np.concatenate([mz[indptr[i] : indptr[i + 1]] for i in indices])
    sub_int = np.concatenate([intensity[indptr[i] : indptr[i + 1]] for i in indices])

    scaler = np.load(exp_dir / "v2_scaler.npz")
    cal = np.load(exp_dir / "ensemble_calibration.npz")
    weights = cal["weights"]

    X_v2 = (extract_v2_domain(sub_indptr, sub_mz, sub_int) - scaler["x_mean"]) / scaler["x_std"]
    pmz, pint, pnl, pmask = extract_top_peaks(sub_indptr, sub_mz, sub_int, max_peaks=64)

    def _run_tab(model_cls, kwargs, ckpt_name):
        m = model_cls(**kwargs).to(device)
        m.load_state_dict(torch.load(exp_dir / ckpt_name, map_location=device, weights_only=True))
        m.eval()
        outs = []
        for s in range(0, len(X_v2), 512):
            xb = torch.from_numpy(X_v2[s : s + 512]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = m(xb)
            outs.append(torch.sigmoid(logits.float()).cpu().numpy())
        del m
        torch.cuda.empty_cache()
        return np.vstack(outs).astype(np.float32)

    p_res = _run_tab(DeepResNetMLP, dict(in_dim=1864, out_dim=2214, hidden_dim=1024, n_blocks=3), "model_a_resnet_mlp.pt")
    p_cnn = _run_tab(SpecCNNResNet, dict(out_dim=2214), "model_b_spec_cnn.pt")

    m_trf = PeakSetTransformer(out_dim=2214, d_model=192, nhead=6, num_layers=3, stat_dim=64).to(device)
    m_trf.load_state_dict(torch.load(exp_dir / "model_c_peak_transformer.pt", map_location=device, weights_only=True))
    m_trf.eval()
    outs = []
    for s in range(0, len(X_v2), 512):
        e = min(len(X_v2), s + 512)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = m_trf(
                torch.from_numpy(pmz[s:e]).to(device),
                torch.from_numpy(pint[s:e]).to(device),
                torch.from_numpy(pnl[s:e]).to(device),
                torch.from_numpy(pmask[s:e]).to(device),
                torch.from_numpy(X_v2[s:e, -64:]).to(device),
            )
        outs.append(torch.sigmoid(logits.float()).cpu().numpy())
    p_trf = np.vstack(outs).astype(np.float32)
    del m_trf
    torch.cuda.empty_cache()

    p_ens = np.clip(weights[0] * p_res + weights[1] * p_cnn + weights[2] * p_trf, 1e-5, 1.0 - 1e-5)
    return p_ens


@torch.no_grad()
def predict_v022_forward_batch(
    cand_indices: List[int],
    smiles_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 48,
) -> Dict[int, np.ndarray]:
    """Run EXP-V022/r04 (best_model.pth) forward spectrum prediction on unique candidate indices."""
    t0 = time.time()
    state = torch.load(V022_RUN_DIR / "best_model.pth", map_location="cpu", weights_only=False)
    model = FULL.COMPONENT.ComponentModel(**state["model_config"]).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    print(f"  Loaded EXP-V022/r04 (epoch {state['epoch']}) | Building graphs for {len(cand_indices):,} unique candidates...")

    valid_ids = []
    graphs = []
    failed = 0
    for gi in cand_indices:
        try:
            g = make_graph(str(smiles_arr[gi]), sample_id=int(gi))
            graphs.append(g)
            valid_ids.append(int(gi))
        except Exception:
            failed += 1
    print(f"  Built {len(graphs):,} graphs ({failed} skipped) in {time.time() - t0:.1f}s. Running GPU inference...")

    t_inf = time.time()
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
    preds: Dict[int, np.ndarray] = {}
    ptr = 0
    with FULL.COMPONENT.installed(FULL.RECIPE):
        for batch in loader:
            batch = batch.to(device)
            pred, _, _ = FULL.BASE.forward(model, batch)
            pred_np = pred.detach().cpu().numpy().astype(np.float32)
            for row in pred_np:
                preds[valid_ids[ptr]] = row
                ptr += 1

    print(
        f"  EXP-V022/r04 inferred {len(preds):,} spectra in {time.time() - t_inf:.1f}s "
        f"({len(preds) / max(time.time() - t_inf, 1e-3):.1f} mol/s)"
    )
    del model
    torch.cuda.empty_cache()
    return preds


def spectral_similarities(pred: np.ndarray, obs: np.ndarray, mz_sqrt: np.ndarray) -> Tuple[float, float, float]:
    """Compute (raw_cosine, stein_scott_weighted_cosine, log_cosine) between 1000-dim spectra."""
    # 1. Raw cosine (exact EXP-V022/r04 training metric)
    c_raw = float(np.dot(pred, obs) / (np.linalg.norm(pred) * np.linalg.norm(obs) + 1e-8))
    # 2. Stein-Scott mass-weighted sqrt cosine
    pw = np.sqrt(np.maximum(pred, 0.0)) * mz_sqrt
    ow = np.sqrt(np.maximum(obs, 0.0)) * mz_sqrt
    c_ss = float(np.dot(pw, ow) / (np.linalg.norm(pw) * np.linalg.norm(ow) + 1e-8))
    # 3. Log-intensity cosine (high sensitivity to high-m/z diagnostic peaks)
    pl = np.log1p(100.0 * np.maximum(pred, 0.0))
    ol = np.log1p(100.0 * np.maximum(obs, 0.0))
    c_log = float(np.dot(pl, ol) / (np.linalg.norm(pl) * np.linalg.norm(ol) + 1e-8))
    return c_raw, c_ss, c_log


def main():
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(r"D:\NExtIMS_scale\exp_full")
    cache_dir = r"D:\NExtIMS_scale\cache_full"

    print("=== Loading Full 256k Dataset & Extracting Double-Unseen Splits ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    smiles_arr = meta["smiles"].values
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])

    # Double-Unseen Validation (tune weights) & Independent Double-Unseen Test (strict evaluation)
    val_q_idx = np.where((inv_splits == "val") & (v022_splits == "validation"))[0]
    test_q_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    all_inv_test_idx = np.where(inv_splits == "test")[0]
    print(
        f"Double-Unseen Val (Inv=val & V022=val): {len(val_q_idx)} | "
        f"Double-Unseen Test (Inv=test & V022=test): {len(test_q_idx)}"
    )

    # Index 256k library by formula & nominal MW
    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx)
        mw_to_idx.setdefault(int(m), []).append(idx)

    # 1. Stage 1: Run Full 256k Inverse 3-Arch Ensemble on Double-Unseen Val + Test queries
    print("\n=== Stage 1: Running Full 256k Inverse 3-Architecture Ensemble ===")
    cal = np.load(exp_dir / "ensemble_calibration.npz")
    bit_prior, bit_weight = cal["bit_prior"], cal["bit_weight"]
    both_q = np.concatenate([val_q_idx, test_q_idx])
    p_both = predict_inverse_ensemble(both_q, indptr, mz, intensity, exp_dir, device)
    p_val_q = p_both[: len(val_q_idx)]
    p_test_q = p_both[len(val_q_idx) :]

    # Build Stage 1 candidate pools & shortlist Top-K for Stage 2 EXP-V022/r04 reranking
    top_k_iso_mw = 20
    top_k_open = 30
    rng = np.random.default_rng(42)

    def build_shortlists(q_indices: np.ndarray, q_probs: np.ndarray, include_open: bool):
        pools_iso, pools_mw, pools_open = [], [], []
        open_fps = y_all[all_inv_test_idx]

        for li, gi in enumerate(q_indices):
            gi = int(gi)
            # Iso pool
            f_pool = formula_to_idx.get(formulas[gi], [])
            if len(f_pool) >= 2:
                pa = np.asarray(f_pool, dtype=np.int64)
                s_inv = score_candidates(q_probs[li], y_all[pa], "bayesian_llr_full", bit_prior, bit_weight)
                order = np.argsort(-s_inv)
                sl_idx = pa[order[:top_k_iso_mw]]
                sl_inv = s_inv[order[:top_k_iso_mw]]
                tp = int(np.where(pa == gi)[0][0])
                base_rank = int(np.sum(s_inv > s_inv[tp])) + 1
                pools_iso.append((gi, pa, s_inv, sl_idx, sl_inv, base_rank, len(pa)))

            # MW pool (<= 100)
            m_pool = mw_to_idx.get(int(nom_mws[gi]), [])
            if len(m_pool) >= 2:
                if len(m_pool) > 100:
                    others = [x for x in m_pool if x != gi]
                    pa = np.concatenate([[gi], rng.choice(others, size=99, replace=False)])
                else:
                    pa = np.asarray(m_pool, dtype=np.int64)
                s_inv = score_candidates(q_probs[li], y_all[pa], "bayesian_llr_full", bit_prior, bit_weight)
                order = np.argsort(-s_inv)
                sl_idx = pa[order[:top_k_iso_mw]]
                sl_inv = s_inv[order[:top_k_iso_mw]]
                tp = int(np.where(pa == gi)[0][0])
                base_rank = int(np.sum(s_inv > s_inv[tp])) + 1
                pools_mw.append((gi, pa, s_inv, sl_idx, sl_inv, base_rank, len(pa)))

            # Open pool (all 10,000 Inv test molecules)
            if include_open:
                s_inv = score_candidates(q_probs[li], open_fps, "bayesian_llr_full", bit_prior, bit_weight)
                order = np.argsort(-s_inv)
                sl_idx = all_inv_test_idx[order[:top_k_open]]
                sl_inv = s_inv[order[:top_k_open]]
                tp = int(np.where(all_inv_test_idx == gi)[0][0])
                base_rank = int(np.sum(s_inv > s_inv[tp])) + 1
                pools_open.append((gi, all_inv_test_idx, s_inv, sl_idx, sl_inv, base_rank, len(all_inv_test_idx)))

        return pools_iso, pools_mw, pools_open

    print("Building Stage 1 Top-20/Top-30 shortlists...")
    val_iso, val_mw, _ = build_shortlists(val_q_idx, p_val_q, include_open=False)
    test_iso, test_mw, test_open = build_shortlists(test_q_idx, p_test_q, include_open=True)

    # Collect all unique candidate molecules needed for EXP-V022/r04 Stage 2 inference
    unique_cands: Set[int] = set(int(i) for i in both_q)
    for plist in (val_iso, val_mw, test_iso, test_mw, test_open):
        for item in plist:
            unique_cands.update(int(x) for x in item[3])
    unique_cand_list = sorted(unique_cands)

    # 2. Stage 2: Run EXP-V022/r04 Forward Inference on all unique shortlisted candidates
    print("\n=== Stage 2: Running EXP-V022/r04 Forward Inference on Unique Shortlisted Candidates ===")
    fwd_preds = predict_v022_forward_batch(unique_cand_list, smiles_arr, device, batch_size=48)
    obs_specs = build_obs_spectra_1000(indptr, mz, intensity, both_q)
    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    # Sanity check: EXP-V022/r04 standalone cosine on Double-Unseen Test molecules
    sanity_raw, sanity_ss = [], []
    for gi in test_q_idx:
        gi = int(gi)
        if gi in fwd_preds:
            c_r, c_s, _ = spectral_similarities(fwd_preds[gi], obs_specs[gi], mz_sqrt)
            sanity_raw.append(c_r)
            sanity_ss.append(c_s)
    print(
        f"  [Sanity Check] EXP-V022/r04 on Double-Unseen Test (n={len(sanity_raw)}): "
        f"Mean Raw Cosine={np.mean(sanity_raw):.4f} | Mean Stein-Scott Cosine={np.mean(sanity_ss):.4f}"
    )

    # Helper to compute z-normalized feature matrix (M, 4) for a shortlist: [z_inv, z_raw_cos, z_ss_cos, z_log_cos]
    def shortlist_features(gi: int, sl_idx: np.ndarray, sl_inv: np.ndarray) -> np.ndarray:
        obs = obs_specs[gi]
        M = len(sl_idx)
        c_raw = np.zeros(M, dtype=np.float32)
        c_ss = np.zeros(M, dtype=np.float32)
        c_log = np.zeros(M, dtype=np.float32)
        for k, ci in enumerate(sl_idx):
            ci = int(ci)
            if ci in fwd_preds:
                c_raw[k], c_ss[k], c_log[k] = spectral_similarities(fwd_preds[ci], obs, mz_sqrt)
        mat = np.column_stack([sl_inv, c_raw, c_ss, c_log]).astype(np.float32)
        mu = mat.mean(axis=0, keepdims=True)
        sd = mat.std(axis=0, keepdims=True) + 1e-6
        return (mat - mu) / sd

    # 3. Tune Fusion Weights strictly on Double-Unseen Validation (val_mw + val_iso)
    print("\n=== Tuning Dual Fusion Weights on Double-Unseen Validation (n=974) ===")
    val_tuples = []
    for gi, _pa, _sinv, sl_idx, sl_inv, _br, _psz in val_mw:
        if gi not in sl_idx:
            continue
        tp = int(np.where(sl_idx == gi)[0][0])
        val_tuples.append((shortlist_features(gi, sl_idx, sl_inv), tp))

    def listwise_nll(w):
        loss = 0.0
        for feat, tp in val_tuples:
            sc = feat @ w
            sc = sc - np.max(sc)
            loss += -(sc[tp] - np.log(np.sum(np.exp(sc)) + 1e-12))
        return loss / len(val_tuples) + 0.005 * float(np.sum(w * w))

    opt = minimize(listwise_nll, np.array([2.0, 1.0, 1.0, 0.5]), method="BFGS")
    w_opt = opt.x.astype(np.float32)
    f_names = ["w_inverse_256k", "w_v022_raw_cos", "w_v022_ss_cos", "w_v022_log_cos"]
    for nm, val in zip(f_names, w_opt):
        print(f"  {nm:18s}: {val:+.4f}")

    # 4. Evaluate on Independent Double-Unseen Test (1,006 molecules)
    def eval_benchmark(name: str, pools):
        r_inv, r_fwd_only, r_dual = [], [], []
        t_inv, t_fwd_only, t_dual = [], [], []
        pool_sizes = []
        in_shortlist = 0

        for gi, pa, s_inv, sl_idx, sl_inv, base_rank, psz in pools:
            pool_sizes.append(psz)
            r_inv.append(base_rank)
            t_inv.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[0])]))

            feats = shortlist_features(gi, sl_idx, sl_inv)
            sc_dual = feats @ w_opt
            sc_fwd = feats[:, 2]  # Stein-Scott weighted cosine of EXP-V022/r04 alone

            if gi in sl_idx:
                in_shortlist += 1
                tp = int(np.where(sl_idx == gi)[0][0])
                rk_d = int(np.sum(sc_dual > sc_dual[tp])) + 1
                rk_f = int(np.sum(sc_fwd > sc_fwd[tp])) + 1
            else:
                rk_d = base_rank
                rk_f = base_rank

            r_dual.append(rk_d)
            r_fwd_only.append(rk_f)
            t_dual.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_dual))])]))
            t_fwd_only.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_fwd))])]))

        def _agg(ranks, tans):
            ra = np.asarray(ranks, dtype=np.float32)
            return {
                "top1": float(np.mean(ra == 1)),
                "top5": float(np.mean(ra <= 5)),
                "top10": float(np.mean(ra <= 10)),
                "mrr": float(np.mean(1.0 / ra)),
                "tan1": float(np.mean(tans)),
            }

        res = {
            "n": len(pools),
            "med_pool": float(np.median(pool_sizes)) if pool_sizes else 0.0,
            "shortlist_recall": in_shortlist / max(1, len(pools)),
            "inverse_only": _agg(r_inv, t_inv),
            "v022_forward_only_on_shortlist": _agg(r_fwd_only, t_fwd_only),
            "dual_inverse_plus_v022": _agg(r_dual, t_dual),
        }
        io, fo, du = res["inverse_only"], res["v022_forward_only_on_shortlist"], res["dual_inverse_plus_v022"]
        print(
            f"\n  [{name}] (n={res['n']}, med_pool={res['med_pool']:.0f}, shortlist_recall={res['shortlist_recall']*100:.2f}%)\n"
            f"    Inverse-256k Only : Top-1={io['top1']*100:5.2f}% | Top-5={io['top5']*100:5.2f}% | Top-10={io['top10']*100:5.2f}% | MRR={io['mrr']:.4f} | Tan@1={io['tan1']:.4f}\n"
            f"    EXP-V022/r04 Only : Top-1={fo['top1']*100:5.2f}% | Top-5={fo['top5']*100:5.2f}% | Top-10={fo['top10']*100:5.2f}% | MRR={fo['mrr']:.4f} | Tan@1={fo['tan1']:.4f}\n"
            f"    Dual (Inv + V022) : Top-1={du['top1']*100:5.2f}% ({(du['top1']-io['top1'])*100:+5.2f}pt) | Top-5={du['top5']*100:5.2f}% | Top-10={du['top10']*100:5.2f}% | MRR={du['mrr']:.4f} | Tan@1={du['tan1']:.4f}"
        )
        return res

    print("\n=== Independent Double-Unseen Test Results (Inv=test & V022=test, n=1,006) ===")
    res_iso = eval_benchmark("Iso (Full 256k Same-Formula Isomers)", test_iso)
    res_mw = eval_benchmark("MW  (Full 256k Same-MW <=100)", test_mw)
    res_open = eval_benchmark("Open (10,000 Unseen Test Library)", test_open)

    out = {
        "v022_checkpoint": str(V022_RUN_DIR / "best_model.pth"),
        "double_unseen_val_n": int(len(val_q_idx)),
        "double_unseen_test_n": int(len(test_q_idx)),
        "v022_sanity_raw_cosine": float(np.mean(sanity_raw)),
        "v022_sanity_ss_cosine": float(np.mean(sanity_ss)),
        "fusion_weights": dict(zip(f_names, [float(x) for x in w_opt])),
        "iso": res_iso,
        "mw": res_mw,
        "open": res_open,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    np.savez_compressed(exp_dir / "v022_dual_fusion_weights.npz", weights=w_opt, names=np.array(f_names))
    out_json = Path("results/inverse_ms/v022_dual_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t_start:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
