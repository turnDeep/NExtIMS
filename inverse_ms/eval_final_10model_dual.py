"""
Final 10-Model Strict Leak-Free Double-Unseen Verification (All 10 Models Unseen!):
  Stage 1: Extended Full 256k Inverse 3-Architecture GPU Ensemble
           (DeepResNetMLP + SpecCNNResNet + PeakSetTransformer, extended +12 ep Cosine Annealing)
  Stage 2: 7-Model Heterogeneous Forward Ensemble:
           F1 (BiDirCountFP_ResNet) + F2 (BiDirCountFP_SwiGLU)
           + F3 (TopoSwiGLU-Wide 10k) + F4 (TopoSwiGLU-Deep 10k) + F5 (TopoSwiGLU-5B 40ep)
           + SimpleGINE (8L H=384, 6.60M, 40ep, pure FP32)
           + EXP-V022/r04 (14L GATv2, 51.96M, 12ep)

Evaluated on the EXACT SAME 1,006 Double-Unseen Independent Test molecules
(Inv='test' AND EXP-V022='test') as eval_fwd5_dual_rerank.py, enabling an exact
apples-to-apples comparison against the previous best:
  - Previous Best Forward Cosine (Double-Unseen 1k): 0.85138
  - Previous Best Iso Top-1:  76.94% (Fwd5) / 74.39% (Dual)
  - Previous Best MW Top-1:   92.64% (Dual)
  - Previous Best Open Top-1: 89.86% (Fwd5) / 88.97% (Dual)
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from scipy.optimize import minimize

from spectral_feedback_support.data import split_for_smiles

from inverse_ms.ablate_forward_gnn import ModularForwardGNN
from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.eval_v022_rerank import (
    build_obs_spectra_1000,
    predict_v022_forward_batch,
    spectral_similarities,
)
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates
from inverse_ms.torch_models import (
    DeepResNetMLP,
    PeakSetTransformer,
    SpecCNNResNet,
    extract_top_peaks,
)
from inverse_ms.train_forward_v085 import BiDirCountFPModel, predict_spectra_subset
from inverse_ms.train_forward_v085_push import BiDirTopoSwiGLU, predict_topo_subset
from inverse_ms.train_full_gpu import predict_tabular_proba, predict_transformer_proba
from inverse_ms.train_fwd_f5_and_ens6 import predict_gine_subset
from inverse_ms.train_simple_gine_ep12 import build_store_parallel


def predict_extended_inverse_ensemble(
    indices: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    exp_full: Path,
    exp_ext: Path,
    device: torch.device,
) -> np.ndarray:
    """Run Extended Inverse 3-Arch ensemble on a subset of molecule indices."""
    cal = np.load(exp_ext / "ensemble_calibration.npz")
    weights = cal["weights"]
    scaler = np.load(exp_full / "v2_scaler.npz")

    # Build sub-CSR for indices
    sub_indptr = np.zeros(len(indices) + 1, dtype=np.int64)
    chunks_mz, chunks_int = [], []
    for i, gi in enumerate(indices):
        s, e = int(indptr[gi]), int(indptr[gi + 1])
        chunks_mz.append(mz[s:e])
        chunks_int.append(intensity[s:e])
        sub_indptr[i + 1] = sub_indptr[i] + (e - s)
    sub_mz = np.concatenate(chunks_mz) if chunks_mz else np.empty(0, dtype=mz.dtype)
    sub_int = np.concatenate(chunks_int) if chunks_int else np.empty(0, dtype=intensity.dtype)

    X_v2 = extract_v2_domain(sub_indptr, sub_mz, sub_int)
    X_v2 -= scaler["x_mean"]
    X_v2 /= scaler["x_std"]

    m_res = DeepResNetMLP(1864, 2214, 1024, 3, dropout=0.18).to(device)
    m_res.load_state_dict(torch.load(exp_ext / "model_a_resnet_mlp_ext.pt", map_location=device, weights_only=True))
    p_res = predict_tabular_proba(m_res, X_v2, device)
    del m_res; torch.cuda.empty_cache()

    m_cnn = SpecCNNResNet(2214, dropout=0.20).to(device)
    m_cnn.load_state_dict(torch.load(exp_ext / "model_b_spec_cnn_ext.pt", map_location=device, weights_only=True))
    p_cnn = predict_tabular_proba(m_cnn, X_v2, device)
    del m_cnn; torch.cuda.empty_cache()

    stats_std = X_v2[:, -64:].copy()
    del X_v2

    peak_mz, peak_int, peak_nl, peak_mask = extract_top_peaks(sub_indptr, sub_mz, sub_int, max_peaks=64)
    m_trf = PeakSetTransformer(2214, d_model=192, nhead=6, num_layers=3, stat_dim=64, dropout=0.15).to(device)
    m_trf.load_state_dict(torch.load(exp_ext / "model_c_peak_transformer_ext.pt", map_location=device, weights_only=True))
    local_idx = np.arange(len(indices), dtype=np.int64)
    p_trf = predict_transformer_proba(m_trf, local_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, device)
    del m_trf; torch.cuda.empty_cache()

    return np.clip(weights[0] * p_res + weights[1] * p_cnn + weights[2] * p_trf, 1e-5, 1.0 - 1e-5).astype(np.float32)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_full = Path(r"D:\NExtIMS_scale\exp_full")
    exp_ext = Path(r"D:\NExtIMS_scale\exp_full_ext")
    exp_fwd = Path(r"D:\NExtIMS_scale\exp_fwd_v085")
    gine_ckpt = Path(r"D:\NExtIMS_scale\exp_fwd_simple_gine\simple_gine_ep40.pt")
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    cache_dir = r"D:\NExtIMS_scale\cache_full"

    print("=== Final 10-Model Double-Unseen Verification (Extended Inverse 3-Arch + 7-Model Forward Ensemble) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    smiles_arr = meta["smiles"].values
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])

    val_q_idx = np.where((inv_splits == "val") & (v022_splits == "validation"))[0]
    test_q_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    all_inv_test_idx = np.where(inv_splits == "test")[0]
    print(f"Double-Unseen Val={len(val_q_idx)} | Double-Unseen Test={len(test_q_idx)} (0% leak across all 10 models)")

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx)
        mw_to_idx.setdefault(int(m), []).append(idx)

    # 1. Stage 1: Extended Inverse 256k 3-Architecture Ensemble
    print("\n=== Stage 1: Running Extended Inverse 3-Architecture Ensemble ===")
    cal = np.load(exp_ext / "ensemble_calibration.npz")
    bit_prior, bit_weight = cal["bit_prior"], cal["bit_weight"]
    both_q = np.concatenate([val_q_idx, test_q_idx])
    p_both = predict_extended_inverse_ensemble(both_q, indptr, mz, intensity, exp_full, exp_ext, device)
    p_val_q = p_both[: len(val_q_idx)]
    p_test_q = p_both[len(val_q_idx) :]

    top_k_iso_mw = 20
    top_k_open = 30
    rng = np.random.default_rng(42)

    def build_shortlists(q_indices: np.ndarray, q_probs: np.ndarray, include_open: bool):
        pools_iso, pools_mw, pools_open = [], [], []
        open_fps = y_all[all_inv_test_idx]
        for li, gi in enumerate(q_indices):
            gi = int(gi)
            f_pool = formula_to_idx.get(formulas[gi], [])
            if len(f_pool) >= 2:
                pa = np.asarray(f_pool, dtype=np.int64)
                s_inv = score_candidates(q_probs[li], y_all[pa], "bayesian_llr_full", bit_prior, bit_weight)
                order = np.argsort(-s_inv)
                sl_idx = pa[order[:top_k_iso_mw]]
                sl_inv = s_inv[order[:top_k_iso_mw]]
                tp = int(np.where(pa == gi)[0][0])
                pools_iso.append((gi, sl_idx, sl_inv, int(np.sum(s_inv > s_inv[tp])) + 1, len(pa)))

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
                pools_mw.append((gi, sl_idx, sl_inv, int(np.sum(s_inv > s_inv[tp])) + 1, len(pa)))

            if include_open:
                s_inv = score_candidates(q_probs[li], open_fps, "bayesian_llr_full", bit_prior, bit_weight)
                order = np.argsort(-s_inv)
                sl_idx = all_inv_test_idx[order[:top_k_open]]
                sl_inv = s_inv[order[:top_k_open]]
                tp = int(np.where(all_inv_test_idx == gi)[0][0])
                pools_open.append((gi, sl_idx, sl_inv, int(np.sum(s_inv > s_inv[tp])) + 1, len(all_inv_test_idx)))
        return pools_iso, pools_mw, pools_open

    val_iso, val_mw, _ = build_shortlists(val_q_idx, p_val_q, include_open=False)
    test_iso, test_mw, test_open = build_shortlists(test_q_idx, p_test_q, include_open=True)

    unique_cands: Set[int] = set(int(i) for i in both_q)
    for plist in (val_iso, val_mw, test_iso, test_mw, test_open):
        for item in plist:
            unique_cands.update(int(x) for x in item[1])
    cand_arr = np.asarray(sorted(unique_cands), dtype=np.int64)
    cand_pos_map = {int(gi): i for i, gi in enumerate(cand_arr)}
    print(f"Total unique shortlisted candidates for Stage 2: {len(cand_arr):,}")

    # 2. Stage 2: Run all 7 Forward Models on unique candidates!
    print("\n=== Stage 2: Running 7-Model Forward Ensemble (F1..F5 + SimpleGINE_40ep + EXP-V022/r04) ===")
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode="r")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    exact_mw = np.load(cfp_dir / "exact_mw_f32.npy")

    het7 = np.load(exp_fwd / "het7_weights.npz")
    w7 = het7["weights"]
    gamma7 = float(het7["gamma"][0])
    print(f"Loaded 7-Model Forward Weights={[round(float(x), 4) for x in w7]}, gamma={gamma7:.4f}")

    t_f = time.time()
    m_f1 = BiDirCountFPModel(5310, 1000, 1536, 4, "resnet").to(device)
    m_f1.load_state_dict(torch.load(exp_fwd / "model_f1_resnet.pt", map_location=device, weights_only=True))
    p_acc = w7[0] * predict_spectra_subset(m_f1, cand_arr, fp_u8, desc_f32, exact_mw, device)
    del m_f1; torch.cuda.empty_cache()

    m_f2 = BiDirCountFPModel(5310, 1000, 1280, 4, "swiglu").to(device)
    m_f2.load_state_dict(torch.load(exp_fwd / "model_f2_swiglu.pt", map_location=device, weights_only=True))
    p_acc += w7[1] * predict_spectra_subset(m_f2, cand_arr, fp_u8, desc_f32, exact_mw, device)
    del m_f2; torch.cuda.empty_cache()

    m_f3 = BiDirTopoSwiGLU(10430, 1000, 1536, 4).to(device)
    m_f3.load_state_dict(torch.load(exp_fwd / "model_f3_topo_swiglu_wide.pt", map_location=device, weights_only=True))
    p_acc += w7[2] * predict_topo_subset(m_f3, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f3; torch.cuda.empty_cache()

    m_f4 = BiDirTopoSwiGLU(10430, 1000, 1280, 6).to(device)
    m_f4.load_state_dict(torch.load(exp_fwd / "model_f4_topo_swiglu_deep.pt", map_location=device, weights_only=True))
    p_acc += w7[3] * predict_topo_subset(m_f4, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f4; torch.cuda.empty_cache()

    m_f5 = BiDirTopoSwiGLU(10430, 1000, 1536, 5).to(device)
    m_f5.load_state_dict(torch.load(exp_fwd / "model_f5_topo_swiglu_5b_40ep.pt", map_location=device, weights_only=True))
    p_acc += w7[4] * predict_topo_subset(m_f5, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f5; torch.cuda.empty_cache()
    print(f"  Inferred F1..F5 on {len(cand_arr):,} candidates in {time.time() - t_f:.1f}s")

    # Simple GINE (40 ep)
    cand_store = build_store_parallel("Stage2Cands", cand_arr, smiles_arr, n_workers=8)
    m_gine = ModularForwardGNN(
        backbone="gine", hidden_dim=384, num_layers=8, num_heads=8, nl_mode="fixed", use_act=False, dropout=0.12
    ).to(device)
    m_gine.load_state_dict(torch.load(gine_ckpt, map_location=device, weights_only=True))
    pg_raw = predict_gine_subset(m_gine, cand_store, device)
    for row_i, sid in enumerate(cand_store.sid):
        p_acc[cand_pos_map[int(sid)]] += w7[5] * pg_raw[row_i]
    del m_gine, cand_store, pg_raw; torch.cuda.empty_cache()

    # EXP-V022/r04 (51.96M GATv2)
    v022_map = predict_v022_forward_batch(cand_arr.tolist(), smiles_arr, device, batch_size=48)
    for gi, vec in v022_map.items():
        pos = cand_pos_map[gi]
        vn = vec / (np.linalg.norm(vec) + 1e-8)
        p_acc[pos] += w7[6] * vn
    del v022_map

    # Learned power sharpening
    p_acc = np.power(np.maximum(p_acc, 0.0), gamma7).astype(np.float32)

    obs_specs = build_obs_spectra_1000(indptr, mz, intensity, both_q)
    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    # Sanity check: 7-Model Forward Ensemble Cosine on Double-Unseen Test (1,006 mols)
    san_raw, san_ss, san_log = [], [], []
    for gi in test_q_idx:
        gi = int(gi)
        c_r, c_s, c_l = spectral_similarities(p_acc[cand_pos_map[gi]], obs_specs[gi], mz_sqrt)
        san_raw.append(c_r); san_ss.append(c_s); san_log.append(c_l)
    print(
        f"  [Sanity Check] 7-Model Forward Ensemble on Double-Unseen Test (n={len(san_raw)}): "
        f"Mean Raw Cosine={np.mean(san_raw):.5f} (prev 0.85138) | Stein-Scott={np.mean(san_ss):.4f} | LogCos={np.mean(san_log):.4f}"
    )

    def shortlist_features(gi: int, sl_idx: np.ndarray, sl_inv: np.ndarray) -> np.ndarray:
        obs = obs_specs[gi]
        M = len(sl_idx)
        c_raw = np.zeros(M, dtype=np.float32)
        c_ss = np.zeros(M, dtype=np.float32)
        c_log = np.zeros(M, dtype=np.float32)
        for k, ci in enumerate(sl_idx):
            c_raw[k], c_ss[k], c_log[k] = spectral_similarities(p_acc[cand_pos_map[int(ci)]], obs, mz_sqrt)
        mat = np.column_stack([sl_inv, c_raw, c_ss, c_log]).astype(np.float32)
        mu = mat.mean(axis=0, keepdims=True)
        sd = mat.std(axis=0, keepdims=True) + 1e-6
        return (mat - mu) / sd

    # 3. Tune Dual Fusion Weights strictly on Double-Unseen Validation (974 mols)
    print("\n=== Tuning Dual Fusion Weights on Double-Unseen Validation (n=974) ===")
    val_tuples = []
    for gi, sl_idx, sl_inv, _br, _psz in val_mw:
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

    opt = minimize(listwise_nll, np.array([1.5, 1.5, 0.5, 1.0]), method="BFGS")
    w_opt = opt.x.astype(np.float32)
    f_names = ["w_inv_ext3", "w_fwd7_raw_cos", "w_fwd7_ss_cos", "w_fwd7_log_cos"]
    for nm, val in zip(f_names, w_opt):
        print(f"  {nm:18s}: {val:+.4f}")

    # 4. Evaluate on Exact Same 1,006 Double-Unseen Independent Test Molecules
    def eval_bench(name: str, pools):
        r_inv, r_fwd7_only, r_dual = [], [], []
        t_inv, t_fwd7_only, t_dual = [], [], []
        pool_sizes = []
        in_sl = 0
        for gi, sl_idx, sl_inv, base_rank, psz in pools:
            pool_sizes.append(psz)
            r_inv.append(base_rank)
            t_inv.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[0])]))

            feats = shortlist_features(gi, sl_idx, sl_inv)
            sc_dual = feats @ w_opt
            sc_fwd = feats[:, 1] + feats[:, 3]

            if gi in sl_idx:
                in_sl += 1
                tp = int(np.where(sl_idx == gi)[0][0])
                rk_d = int(np.sum(sc_dual > sc_dual[tp])) + 1
                rk_f = int(np.sum(sc_fwd > sc_fwd[tp])) + 1
            else:
                rk_d = base_rank
                rk_f = base_rank

            r_dual.append(rk_d)
            r_fwd7_only.append(rk_f)
            t_dual.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_dual))])]))
            t_fwd7_only.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_fwd))])]))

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
            "shortlist_recall": in_sl / max(1, len(pools)),
            "inverse_ext_only": _agg(r_inv, t_inv),
            "fwd7_only_on_shortlist": _agg(r_fwd7_only, t_fwd7_only),
            "dual_inv_ext_plus_fwd7": _agg(r_dual, t_dual),
        }
        io, fo, du = res["inverse_ext_only"], res["fwd7_only_on_shortlist"], res["dual_inv_ext_plus_fwd7"]
        print(
            f"\n  [{name}] (n={res['n']}, med_pool={res['med_pool']:.0f}, shortlist_recall={res['shortlist_recall']*100:.2f}%)\n"
            f"    Inverse-Ext Only  : Top-1={io['top1']*100:5.2f}% | Top-5={io['top5']*100:5.2f}% | Top-10={io['top10']*100:5.2f}% | MRR={io['mrr']:.4f} | Tan@1={io['tan1']:.4f}\n"
            f"    Fwd-7Model Only   : Top-1={fo['top1']*100:5.2f}% | Top-5={fo['top5']*100:5.2f}% | Top-10={fo['top10']*100:5.2f}% | MRR={fo['mrr']:.4f} | Tan@1={fo['tan1']:.4f}\n"
            f"    Dual (Inv + Fwd7) : Top-1={du['top1']*100:5.2f}% ({(du['top1']-io['top1'])*100:+5.2f}pt) | Top-5={du['top5']*100:5.2f}% | Top-10={du['top10']*100:5.2f}% | MRR={du['mrr']:.4f} | Tan@1={du['tan1']:.4f}"
        )
        return res

    print("\n=== Final 10-Model Independent Double-Unseen Test Results (n=1,006) ===")
    res_iso = eval_bench("Iso (Full 256k Same-Formula Isomers)", test_iso)
    res_mw = eval_bench("MW  (Full 256k Same-MW <=100)", test_mw)
    res_open = eval_bench("Open (10,000 Unseen Test Library)", test_open)

    out = {
        "double_unseen_val_n": int(len(val_q_idx)),
        "double_unseen_test_n": int(len(test_q_idx)),
        "fwd7_sanity_raw_cosine": float(np.mean(san_raw)),
        "fwd7_sanity_ss_cosine": float(np.mean(san_ss)),
        "fwd7_sanity_log_cosine": float(np.mean(san_log)),
        "dual_weights": dict(zip(f_names, [float(x) for x in w_opt])),
        "iso": res_iso,
        "mw": res_mw,
        "open": res_open,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    np.savez_compressed(exp_fwd / "fwd7_dual_weights.npz", weights=w_opt, names=np.array(f_names))
    out_json = Path("results/inverse_ms/final_10model_dual_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
