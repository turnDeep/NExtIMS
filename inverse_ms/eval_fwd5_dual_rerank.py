"""
Strict Leak-Free Double-Unseen Verification (All 8 Models Unseen!):
  Stage 1: Full 256k Inverse 3-Architecture GPU Ensemble (ResNet-MLP + 1D-CNN + Peak-Set Transformer)
  Stage 2: 5-Model Heterogeneous Forward Ensemble (Val 0.8529 / Test 0.8490):
           F1 (BiDirCountFP_ResNet) + F2 (BiDirCountFP_SwiGLU)
           + F3 (TopoSwiGLU-Wide 10k) + F4 (TopoSwiGLU-Deep 10k)
           + EXP-V022/r04 (14-layer GATv2 51.96M)

Evaluated on the EXACT SAME 1,006 Double-Unseen Independent Test molecules
(Inv='test' AND EXP-V022='test') as eval_v022_rerank.py, enabling an exact
apples-to-apples comparison of:
  1. Inverse-256k Only
  2. Dual (Inverse-256k + EXP-V022/r04 Only, Cosine ~0.798)
  3. Forward 5-Model Only (within Stage 1 shortlist)
  4. Dual (Inverse-256k + Forward 5-Model Ensemble, Cosine ~0.850)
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

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.eval_v022_rerank import (
    build_obs_spectra_1000,
    predict_inverse_ensemble,
    predict_v022_forward_batch,
    spectral_similarities,
)
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates
from inverse_ms.train_forward_v085 import BiDirCountFPModel, predict_spectra_subset
from inverse_ms.train_forward_v085_push import BiDirTopoSwiGLU, predict_topo_subset


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_full = Path(r"D:\NExtIMS_scale\exp_full")
    exp_fwd = Path(r"D:\NExtIMS_scale\exp_fwd_v085")
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    cache_dir = r"D:\NExtIMS_scale\cache_full"

    print("=== 8-Model Double-Unseen Verification (Inverse 3-Arch + Forward 5-Model [0.8529]) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    smiles_arr = meta["smiles"].values
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])

    val_q_idx = np.where((inv_splits == "val") & (v022_splits == "validation"))[0]
    test_q_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    all_inv_test_idx = np.where(inv_splits == "test")[0]
    print(f"Double-Unseen Val={len(val_q_idx)} | Double-Unseen Test={len(test_q_idx)} (0% leak across all 8 models)")

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx)
        mw_to_idx.setdefault(int(m), []).append(idx)

    # 1. Stage 1: Inverse 256k 3-Architecture Ensemble
    print("\n=== Stage 1: Running Full 256k Inverse 3-Architecture Ensemble ===")
    cal = np.load(exp_full / "ensemble_calibration.npz")
    bit_prior, bit_weight = cal["bit_prior"], cal["bit_weight"]
    both_q = np.concatenate([val_q_idx, test_q_idx])
    p_both = predict_inverse_ensemble(both_q, indptr, mz, intensity, exp_full, device)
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

    # 2. Stage 2: Run all 5 Forward Models on the unique candidates!
    print("\n=== Stage 2: Running 5-Model Forward Ensemble (F1+F2+F3+F4+EXP-V022/r04) ===")
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode="r")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    exact_mw = np.load(cfp_dir / "exact_mw_f32.npy")

    het5 = np.load(exp_fwd / "het5_weights.npz")
    w5 = het5["weights"]
    gamma5 = float(het5["gamma"][0])
    print(f"Loaded 5-Model Forward Weights={[round(float(x), 3) for x in w5]}, gamma={gamma5:.4f}")

    t_f = time.time()
    m_f1 = BiDirCountFPModel(5310, 1000, 1536, 4, "resnet").to(device)
    m_f1.load_state_dict(torch.load(exp_fwd / "model_f1_resnet.pt", map_location=device, weights_only=True))
    p_acc = w5[0] * predict_spectra_subset(m_f1, cand_arr, fp_u8, desc_f32, exact_mw, device)
    del m_f1; torch.cuda.empty_cache()

    m_f2 = BiDirCountFPModel(5310, 1000, 1280, 4, "swiglu").to(device)
    m_f2.load_state_dict(torch.load(exp_fwd / "model_f2_swiglu.pt", map_location=device, weights_only=True))
    p_acc += w5[1] * predict_spectra_subset(m_f2, cand_arr, fp_u8, desc_f32, exact_mw, device)
    del m_f2; torch.cuda.empty_cache()

    m_f3 = BiDirTopoSwiGLU(10430, 1000, 1536, 4).to(device)
    m_f3.load_state_dict(torch.load(exp_fwd / "model_f3_topo_swiglu_wide.pt", map_location=device, weights_only=True))
    p_acc += w5[2] * predict_topo_subset(m_f3, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f3; torch.cuda.empty_cache()

    m_f4 = BiDirTopoSwiGLU(10430, 1000, 1280, 6).to(device)
    m_f4.load_state_dict(torch.load(exp_fwd / "model_f4_topo_swiglu_deep.pt", map_location=device, weights_only=True))
    p_acc += w5[3] * predict_topo_subset(m_f4, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f4; torch.cuda.empty_cache()
    print(f"  Inferred F1..F4 on {len(cand_arr):,} candidates in {time.time() - t_f:.1f}s")

    # Add EXP-V022/r04 (51.96M GATv2)
    v022_map = predict_v022_forward_batch(cand_arr.tolist(), smiles_arr, device, batch_size=48)
    for gi, vec in v022_map.items():
        pos = cand_pos_map[gi]
        vn = vec / (np.linalg.norm(vec) + 1e-8)
        p_acc[pos] += w5[4] * vn
    del v022_map

    # Apply learned power sharpening (gamma = 0.9638)
    p_acc = np.power(np.maximum(p_acc, 0.0), gamma5).astype(np.float32)

    obs_specs = build_obs_spectra_1000(indptr, mz, intensity, both_q)
    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    # Sanity check: 5-Model Forward Ensemble Cosine on Double-Unseen Test (1,006 mols)
    san_raw, san_ss, san_log = [], [], []
    for gi in test_q_idx:
        gi = int(gi)
        c_r, c_s, c_l = spectral_similarities(p_acc[cand_pos_map[gi]], obs_specs[gi], mz_sqrt)
        san_raw.append(c_r); san_ss.append(c_s); san_log.append(c_l)
    print(
        f"  [Sanity Check] 5-Model Forward Ensemble on Double-Unseen Test (n={len(san_raw)}): "
        f"Mean Raw Cosine={np.mean(san_raw):.5f} | Stein-Scott={np.mean(san_ss):.4f} | LogCos={np.mean(san_log):.4f}"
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
    f_names = ["w_inverse_256k", "w_fwd5_raw_cos", "w_fwd5_ss_cos", "w_fwd5_log_cos"]
    for nm, val in zip(f_names, w_opt):
        print(f"  {nm:18s}: {val:+.4f}")

    # 4. Evaluate on Exact Same 1,006 Double-Unseen Independent Test Molecules
    def eval_bench(name: str, pools):
        r_inv, r_fwd5_only, r_dual = [], [], []
        t_inv, t_fwd5_only, t_dual = [], [], []
        pool_sizes = []
        in_sl = 0
        for gi, sl_idx, sl_inv, base_rank, psz in pools:
            pool_sizes.append(psz)
            r_inv.append(base_rank)
            t_inv.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[0])]))

            feats = shortlist_features(gi, sl_idx, sl_inv)
            sc_dual = feats @ w_opt
            sc_fwd = feats[:, 1] + feats[:, 3]  # Forward 5-model (raw + log cosine) alone

            if gi in sl_idx:
                in_sl += 1
                tp = int(np.where(sl_idx == gi)[0][0])
                rk_d = int(np.sum(sc_dual > sc_dual[tp])) + 1
                rk_f = int(np.sum(sc_fwd > sc_fwd[tp])) + 1
            else:
                rk_d = base_rank
                rk_f = base_rank

            r_dual.append(rk_d)
            r_fwd5_only.append(rk_f)
            t_dual.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_dual))])]))
            t_fwd5_only.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_fwd))])]))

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
            "inverse_only": _agg(r_inv, t_inv),
            "fwd5_only_on_shortlist": _agg(r_fwd5_only, t_fwd5_only),
            "dual_inverse_plus_fwd5": _agg(r_dual, t_dual),
        }
        io, fo, du = res["inverse_only"], res["fwd5_only_on_shortlist"], res["dual_inverse_plus_fwd5"]
        print(
            f"\n  [{name}] (n={res['n']}, med_pool={res['med_pool']:.0f}, shortlist_recall={res['shortlist_recall']*100:.2f}%)\n"
            f"    Inverse-256k Only : Top-1={io['top1']*100:5.2f}% | Top-5={io['top5']*100:5.2f}% | Top-10={io['top10']*100:5.2f}% | MRR={io['mrr']:.4f} | Tan@1={io['tan1']:.4f}\n"
            f"    Fwd-5Model Only   : Top-1={fo['top1']*100:5.2f}% | Top-5={fo['top5']*100:5.2f}% | Top-10={fo['top10']*100:5.2f}% | MRR={fo['mrr']:.4f} | Tan@1={fo['tan1']:.4f}\n"
            f"    Dual (Inv + Fwd5) : Top-1={du['top1']*100:5.2f}% ({(du['top1']-io['top1'])*100:+5.2f}pt) | Top-5={du['top5']*100:5.2f}% | Top-10={du['top10']*100:5.2f}% | MRR={du['mrr']:.4f} | Tan@1={du['tan1']:.4f}"
        )
        return res

    print("\n=== Final 8-Model Independent Double-Unseen Test Results (n=1,006) ===")
    res_iso = eval_bench("Iso (Full 256k Same-Formula Isomers)", test_iso)
    res_mw = eval_bench("MW  (Full 256k Same-MW <=100)", test_mw)
    res_open = eval_bench("Open (10,000 Unseen Test Library)", test_open)

    out = {
        "double_unseen_val_n": int(len(val_q_idx)),
        "double_unseen_test_n": int(len(test_q_idx)),
        "fwd5_sanity_raw_cosine": float(np.mean(san_raw)),
        "fwd5_sanity_ss_cosine": float(np.mean(san_ss)),
        "fwd5_sanity_log_cosine": float(np.mean(san_log)),
        "dual_weights": dict(zip(f_names, [float(x) for x in w_opt])),
        "iso": res_iso,
        "mw": res_mw,
        "open": res_open,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    np.savez_compressed(exp_fwd / "fwd5_dual_weights.npz", weights=w_opt, names=np.array(f_names))
    out_json = Path("results/inverse_ms/fwd5_dual_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
