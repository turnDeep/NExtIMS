"""
Clean V022-Free Evaluation & Comparison:
  - 6-Model Forward Ensemble (F1..F5 + SimpleGINE_40ep, NO EXP-V022/r04)
    on the EXACT same 3k Val (weight tuning) & 5k Strict Independent Test.
  - 9-Model Double-Unseen Dual Verification (Extended Inverse 3-Arch + 6-Model Forward, NO V022)
    on the EXACT same 1,006 Double-Unseen Independent Test molecules.
  - Direct comparison against V022 standalone and the +V022 (7-Model / 10-Model) ensemble.
"""

import json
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
from inverse_ms.eval_final_10model_dual import predict_extended_inverse_ensemble
from inverse_ms.eval_v022_rerank import build_obs_spectra_1000, spectral_similarities
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates
from inverse_ms.train_forward_v085 import (
    BiDirCountFPModel,
    compute_metrics_batch,
    csr_to_dense_batch,
    predict_spectra_subset,
)
from inverse_ms.train_forward_v085_push import BiDirTopoSwiGLU, predict_topo_subset
from inverse_ms.train_fwd_f5_and_ens6 import predict_gine_subset
from inverse_ms.train_simple_gine_ep12 import build_store_parallel


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_full = Path(r"D:\NExtIMS_scale\exp_full")
    exp_ext = Path(r"D:\NExtIMS_scale\exp_full_ext")
    exp_fwd = Path(r"D:\NExtIMS_scale\exp_fwd_v085")
    gine_ckpt = Path(r"D:\NExtIMS_scale\exp_fwd_simple_gine\simple_gine_ep40.pt")
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    cache_dir = r"D:\NExtIMS_scale\cache_full"

    print("=== [Part 1/2] 6-Model Forward Ensemble (NO V022: F1..F5 + SimpleGINE_40ep) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    smiles_arr = meta["smiles"].values
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    splits = np.load(cfp_dir / "v022_splits.npy")

    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode="r")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    exact_mw = np.load(cfp_dir / "exact_mw_f32.npy")

    va_idx = np.where(splits == "validation")[0]
    te_idx = np.where(splits == "test")[0]
    rng = np.random.default_rng(42)
    va_sub = np.sort(rng.choice(va_idx, size=3000, replace=False))
    te_sub = np.sort(rng.choice(te_idx, size=5000, replace=False))

    def _load_and_pred(cls, kwargs, ckpt, is_topo):
        m = cls(**kwargs).to(device)
        m.load_state_dict(torch.load(exp_fwd / ckpt, map_location=device, weights_only=True))
        if is_topo:
            pv = predict_topo_subset(m, va_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
            pt = predict_topo_subset(m, te_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
        else:
            pv = predict_spectra_subset(m, va_sub, fp_u8, desc_f32, exact_mw, device)
            pt = predict_spectra_subset(m, te_sub, fp_u8, desc_f32, exact_mw, device)
        del m; torch.cuda.empty_cache()
        return pv, pt

    p1_va, p1_te = _load_and_pred(BiDirCountFPModel, dict(in_dim=5310, spec_dim=1000, hidden_dim=1536, n_blocks=4, block_type="resnet"), "model_f1_resnet.pt", False)
    p2_va, p2_te = _load_and_pred(BiDirCountFPModel, dict(in_dim=5310, spec_dim=1000, hidden_dim=1280, n_blocks=4, block_type="swiglu"), "model_f2_swiglu.pt", False)
    p3_va, p3_te = _load_and_pred(BiDirTopoSwiGLU, dict(in_dim=10430, spec_dim=1000, hidden_dim=1536, n_blocks=4), "model_f3_topo_swiglu_wide.pt", True)
    p4_va, p4_te = _load_and_pred(BiDirTopoSwiGLU, dict(in_dim=10430, spec_dim=1000, hidden_dim=1280, n_blocks=6), "model_f4_topo_swiglu_deep.pt", True)
    p5_va, p5_te = _load_and_pred(BiDirTopoSwiGLU, dict(in_dim=10430, spec_dim=1000, hidden_dim=1536, n_blocks=5), "model_f5_topo_swiglu_5b_40ep.pt", True)

    va_store = build_store_parallel("Val3k", va_sub, smiles_arr, n_workers=8)
    te_store = build_store_parallel("Test5k", te_sub, smiles_arr, n_workers=8)
    m_gine = ModularForwardGNN(backbone="gine", hidden_dim=384, num_layers=8, num_heads=8, nl_mode="fixed", use_act=False, dropout=0.12).to(device)
    m_gine.load_state_dict(torch.load(gine_ckpt, map_location=device, weights_only=True))
    pg_va_raw = predict_gine_subset(m_gine, va_store, device)
    pg_te_raw = predict_gine_subset(m_gine, te_store, device)
    del m_gine; torch.cuda.empty_cache()

    def align_store(sub_idx, store, arr):
        pos_map = {int(g): i for i, g in enumerate(sub_idx)}
        out = np.zeros((len(sub_idx), 1000), dtype=np.float32)
        for row_i, sid in enumerate(store.sid):
            out[pos_map[int(sid)]] = arr[row_i]
        return out

    pg_va = align_store(va_sub, va_store, pg_va_raw)
    pg_te = align_store(te_sub, te_store, pg_te_raw)

    yt_va = csr_to_dense_batch(indptr, mz, intensity, va_sub)
    yt_va_n = yt_va / (np.linalg.norm(yt_va, axis=1, keepdims=True) + 1e-8)
    yt_te = csr_to_dense_batch(indptr, mz, intensity, te_sub)

    va_stack = [p1_va, p2_va, p3_va, p4_va, p5_va, pg_va]
    te_stack = [p1_te, p2_te, p3_te, p4_te, p5_te, pg_te]
    names = ["F1_ResNet", "F2_SwiGLU", "F3_TopoWide", "F4_TopoDeep", "F5_Topo5B_40ep", "SimpleGINE_40ep"]

    def neg_val_cos(params):
        w = np.maximum(params[:6], 0.0)
        gamma = float(np.clip(params[6], 0.7, 1.5))
        if w.sum() < 1e-6:
            return 0.0
        w = w / w.sum()
        p = sum(wi * pi for wi, pi in zip(w, va_stack))
        p = np.power(np.maximum(p, 0.0), gamma)
        pn = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
        return -float(np.mean(np.sum(pn * yt_va_n, axis=1)))

    res_opt = minimize(neg_val_cos, np.array([0.07, 0.14, 0.15, 0.12, 0.31, 0.21, 0.96]), method="Nelder-Mead", options={"maxiter": 1000})
    w6 = np.maximum(res_opt.x[:6], 0.0)
    w6 = w6 / w6.sum()
    g6 = float(np.clip(res_opt.x[6], 0.7, 1.5))

    p_6m_te = np.power(np.maximum(sum(wi * pi for wi, pi in zip(w6, te_stack)), 0.0), g6)
    c, r5, r10, r20 = compute_metrics_batch(torch.from_numpy(p_6m_te), torch.from_numpy(yt_te))
    n_te = len(yt_te)
    test5k_6m = {"cosine": c / n_te, "top5": r5 / n_te, "top10": r10 / n_te, "top20": r20 / n_te}

    print("\n--- 6-Model Forward Ensemble (NO V022) ---")
    for nm, wi in zip(names, w6):
        print(f"  Weight {nm:16s}: {wi:.4f}")
    print(f"  gamma={g6:.4f} | Val Cosine (6-Model, NO V022) = {-res_opt.fun:.5f}")
    print(f"  Test 5k (6-Model, NO V022): Cosine={test5k_6m['cosine']:.5f} | Top5={test5k_6m['top5']:.4f} | Top10={test5k_6m['top10']:.4f} | Top20={test5k_6m['top20']:.4f}")
    np.savez_compressed(exp_fwd / "het6_no_v022_weights.npz", weights=w6.astype(np.float32), gamma=np.array([g6], dtype=np.float32), names=np.array(names))

    # --- Part 2/2: 9-Model Double-Unseen Verification (Extended Inverse 3-Arch + 6-Model Forward, NO V022) ---
    print("\n=== [Part 2/2] 9-Model Double-Unseen Verification (NO V022, Exact Same 1,006 Test Mols) ===")
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])
    val_q_idx = np.where((inv_splits == "val") & (v022_splits == "validation"))[0]
    test_q_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    all_inv_test_idx = np.where(inv_splits == "test")[0]

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx)
        mw_to_idx.setdefault(int(m), []).append(idx)

    cal = np.load(exp_ext / "ensemble_calibration.npz")
    bit_prior, bit_weight = cal["bit_prior"], cal["bit_weight"]
    both_q = np.concatenate([val_q_idx, test_q_idx])
    p_both = predict_extended_inverse_ensemble(both_q, indptr, mz, intensity, exp_full, exp_ext, device)
    p_val_q = p_both[: len(val_q_idx)]
    p_test_q = p_both[len(val_q_idx) :]

    top_k_iso_mw = 20
    top_k_open = 30
    rng2 = np.random.default_rng(42)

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
                    pa = np.concatenate([[gi], rng2.choice(others, size=99, replace=False)])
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

    t_f = time.time()
    m_f1 = BiDirCountFPModel(5310, 1000, 1536, 4, "resnet").to(device)
    m_f1.load_state_dict(torch.load(exp_fwd / "model_f1_resnet.pt", map_location=device, weights_only=True))
    p_acc = w6[0] * predict_spectra_subset(m_f1, cand_arr, fp_u8, desc_f32, exact_mw, device)
    del m_f1; torch.cuda.empty_cache()

    m_f2 = BiDirCountFPModel(5310, 1000, 1280, 4, "swiglu").to(device)
    m_f2.load_state_dict(torch.load(exp_fwd / "model_f2_swiglu.pt", map_location=device, weights_only=True))
    p_acc += w6[1] * predict_spectra_subset(m_f2, cand_arr, fp_u8, desc_f32, exact_mw, device)
    del m_f2; torch.cuda.empty_cache()

    m_f3 = BiDirTopoSwiGLU(10430, 1000, 1536, 4).to(device)
    m_f3.load_state_dict(torch.load(exp_fwd / "model_f3_topo_swiglu_wide.pt", map_location=device, weights_only=True))
    p_acc += w6[2] * predict_topo_subset(m_f3, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f3; torch.cuda.empty_cache()

    m_f4 = BiDirTopoSwiGLU(10430, 1000, 1280, 6).to(device)
    m_f4.load_state_dict(torch.load(exp_fwd / "model_f4_topo_swiglu_deep.pt", map_location=device, weights_only=True))
    p_acc += w6[3] * predict_topo_subset(m_f4, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f4; torch.cuda.empty_cache()

    m_f5 = BiDirTopoSwiGLU(10430, 1000, 1536, 5).to(device)
    m_f5.load_state_dict(torch.load(exp_fwd / "model_f5_topo_swiglu_5b_40ep.pt", map_location=device, weights_only=True))
    p_acc += w6[4] * predict_topo_subset(m_f5, cand_arr, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f5; torch.cuda.empty_cache()

    cand_store = build_store_parallel("Stage2Cands", cand_arr, smiles_arr, n_workers=8)
    m_gine = ModularForwardGNN(backbone="gine", hidden_dim=384, num_layers=8, num_heads=8, nl_mode="fixed", use_act=False, dropout=0.12).to(device)
    m_gine.load_state_dict(torch.load(gine_ckpt, map_location=device, weights_only=True))
    pg_raw = predict_gine_subset(m_gine, cand_store, device)
    for row_i, sid in enumerate(cand_store.sid):
        p_acc[cand_pos_map[int(sid)]] += w6[5] * pg_raw[row_i]
    del m_gine, cand_store, pg_raw; torch.cuda.empty_cache()
    t_stage2 = time.time() - t_f
    print(f"  Stage 2 (6-Model NO V022) total inference on {len(cand_arr):,} candidates: {t_stage2:.1f}s (vs +V022 ~310s)")

    p_acc = np.power(np.maximum(p_acc, 0.0), g6).astype(np.float32)

    obs_specs = build_obs_spectra_1000(indptr, mz, intensity, both_q)
    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    san_raw, san_ss, san_log = [], [], []
    for gi in test_q_idx:
        gi = int(gi)
        c_r, c_s, c_l = spectral_similarities(p_acc[cand_pos_map[gi]], obs_specs[gi], mz_sqrt)
        san_raw.append(c_r); san_ss.append(c_s); san_log.append(c_l)
    print(
        f"  [Sanity Check] 6-Model Forward (NO V022) on Double-Unseen Test (n={len(san_raw)}): "
        f"Mean Raw Cosine={np.mean(san_raw):.5f} (vs +V022 0.85647) | Stein-Scott={np.mean(san_ss):.4f} | LogCos={np.mean(san_log):.4f}"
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

    def eval_bench(name: str, pools):
        r_inv, r_fwd6, r_dual = [], [], []
        t_inv, t_fwd6, t_dual = [], [], []
        in_sl = 0
        for gi, sl_idx, sl_inv, base_rank, _psz in pools:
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
            r_dual.append(rk_d); r_fwd6.append(rk_f)
            t_dual.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_dual))])]))
            t_fwd6.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_fwd))])]))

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
            "shortlist_recall": in_sl / max(1, len(pools)),
            "fwd6_only_on_shortlist": _agg(r_fwd6, t_fwd6),
            "dual_inv_ext_plus_fwd6": _agg(r_dual, t_dual),
        }
        fo, du = res["fwd6_only_on_shortlist"], res["dual_inv_ext_plus_fwd6"]
        print(
            f"\n  [{name}] (n={res['n']})\n"
            f"    Fwd-6Model (NO V022) : Top-1={fo['top1']*100:5.2f}% | Top-5={fo['top5']*100:5.2f}% | MRR={fo['mrr']:.4f} | Tan@1={fo['tan1']:.4f}\n"
            f"    Dual (Inv + Fwd6)    : Top-1={du['top1']*100:5.2f}% | Top-5={du['top5']*100:5.2f}% | MRR={du['mrr']:.4f} | Tan@1={du['tan1']:.4f}"
        )
        return res

    res_iso = eval_bench("Iso (Same-Formula Isomers)", test_iso)
    res_mw = eval_bench("MW  (Same-MW <=100)", test_mw)
    res_open = eval_bench("Open (10,000 Unseen Library)", test_open)

    out = {
        "val_cos_6model_no_v022": float(-res_opt.fun),
        "test5k_6model_no_v022": test5k_6m,
        "weights_6model_no_v022": dict(zip(names, [float(x) for x in w6])),
        "gamma_6model": g6,
        "double_unseen_1k_raw_cosine_6model": float(np.mean(san_raw)),
        "double_unseen_1k_ss_cosine_6model": float(np.mean(san_ss)),
        "double_unseen_1k_log_cosine_6model": float(np.mean(san_log)),
        "stage2_inference_sec_no_v022": round(t_stage2, 1),
        "iso": res_iso,
        "mw": res_mw,
        "open": res_open,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = Path("results/inverse_ms/no_v022_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
