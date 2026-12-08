"""
2-Model Ultimate Dual Verification (ZERO Retraining, Strict Leak-Free Double-Unseen 1,006 Test):
  - Stage 1 (1 Inverse Model): Peak2Graph-LI v2 (D:/NExtIMS_scale/exp_peak2graph_inverse_v2/peak2graph_li_v2_best.pt)
  - Stage 2 (1 Forward Model): SR-MGT           (D:/NExtIMS_scale/exp_srmgt_forward/srmgt_forward_best.pt)

Evaluated on the EXACT SAME 1,006 Double-Unseen Independent Test molecules
(Inv='test' AND EXP-V022='test', 0% leak for both models), with fusion weights
tuned strictly on Double-Unseen Validation (974 molecules).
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

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.eval_v022_rerank import build_obs_spectra_1000, spectral_similarities
from inverse_ms.metrics import _binary_tanimoto_1_to_1
from inverse_ms.train_forward_v085 import csr_to_dense_batch
from inverse_ms.train_inverse_peak2graph_v2 import Peak2GraphLIv2, extract_hybrid_peak_tensors
from inverse_ms.train_srmgt_forward import SRMGTDataStore, SRMGTForward


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_full = r"D:\NExtIMS_scale\cache_full"
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    srmgt_dir = Path(r"D:\NExtIMS_scale\cache_srmgt")
    inv_ckpt = Path(r"D:\NExtIMS_scale\exp_peak2graph_inverse_v2\peak2graph_li_v2_best.pt")
    fwd_ckpt = Path(r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")

    print("=== 2-Model Ultimate Dual Verification: Peak2Graph-LI v2 (1 Inv) + SR-MGT (1 Fwd) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_full)
    smiles_arr = meta["smiles"].values
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])

    val_q_idx = np.where((inv_splits == "val") & (v022_splits == "validation"))[0]
    test_q_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    all_inv_test_idx = np.where(inv_splits == "test")[0]
    both_q = np.concatenate([val_q_idx, test_q_idx])
    print(f"Double-Unseen Val={len(val_q_idx)} | Double-Unseen Test={len(test_q_idx)} (0% leak for both models)")

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx_i, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx_i)
        mw_to_idx.setdefault(int(m), []).append(idx_i)

    # --- Stage 1: Peak2Graph-LI v2 ---
    print("\n=== Stage 1: Running Peak2Graph-LI v2 (1 Inverse Model) ===")
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)

    inv_model = Peak2GraphLIv2(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(inv_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    sg_w = float(inv_model.log_scale_g.exp().clamp(1.0, 28.0).item())
    sm_w = float(inv_model.log_scale_m.exp().clamp(1.0, 28.0).item())

    def fetch_mol_x(indices: np.ndarray) -> torch.Tensor:
        fp1 = torch.from_numpy(fp_u8[indices]).to(device, non_blocking=True)
        fp2 = torch.from_numpy(topo_u8[indices]).to(device, non_blocking=True)
        desc = torch.from_numpy(desc_f32[indices]).to(device, non_blocking=True)
        form = torch.from_numpy(mol_formula[indices] / 20.0).to(device, non_blocking=True)
        m0 = torch.from_numpy((mol_m0[indices] / 500.0)[:, None]).to(device, non_blocking=True)
        return torch.cat([torch.log1p(fp1.float()), torch.log1p(fp2.float()), desc, form, m0], dim=1)

    # Encode all candidate pools needed (all 256k molecules offline)
    t_s1 = time.time()
    n_all = len(meta)
    all_mg = np.zeros((n_all, 512), dtype=np.float16)
    all_mt = np.zeros((n_all, 8, 96), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, n_all, 1024):
            e = min(n_all, s + 1024)
            idx = np.arange(s, e, dtype=np.int64)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                mg, mt = inv_model.mol_enc(fetch_mol_x(idx))
            all_mg[s:e] = mg.cpu().numpy().astype(np.float16)
            all_mt[s:e] = mt.cpu().numpy().astype(np.float16)

    # Encode query spectra (both_q = 1,980 spectra)
    sub_indptr = np.zeros(len(both_q) + 1, dtype=np.int64)
    c_mz, c_in = [], []
    for i, gi in enumerate(both_q):
        s, e = int(indptr[gi]), int(indptr[gi + 1])
        c_mz.append(mz[s:e]); c_in.append(intensity[s:e])
        sub_indptr[i + 1] = sub_indptr[i] + (e - s)
    sub_mz = np.concatenate(c_mz)
    sub_in = np.concatenate(c_in)
    q_pmz, q_pft, q_pmk = extract_hybrid_peak_tensors(sub_indptr, sub_mz, sub_in, max_peaks=80, top_int=48)

    d_raw = csr_to_dense_batch(indptr, mz, intensity, both_q)
    d_raw = d_raw / np.maximum(d_raw.max(axis=1, keepdims=True), 1e-6)

    q_sg_l, q_st_l = [], []
    with torch.no_grad():
        for s in range(0, len(both_q), 512):
            e = min(len(both_q), s + 512)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                sg, st, _ = inv_model.spec_enc(
                    torch.from_numpy(q_pmz[s:e]).to(device),
                    torch.from_numpy(q_pft[s:e]).to(device),
                    torch.from_numpy(q_pmk[s:e]).to(device),
                    torch.from_numpy(d_raw[s:e]).to(device),
                )
            q_sg_l.append(sg.float()); q_st_l.append(st.float())
    q_sg_all = torch.cat(q_sg_l, dim=0)
    q_st_all = torch.cat(q_st_l, dim=0)
    del inv_model; torch.cuda.empty_cache()

    q_sg_val, q_st_val = q_sg_all[: len(val_q_idx)], q_st_all[: len(val_q_idx)]
    q_sg_te, q_st_te = q_sg_all[len(val_q_idx) :], q_st_all[len(val_q_idx) :]

    top_k_iso_mw = 15
    top_k_open = 20
    rng = np.random.default_rng(42)
    open_mg = torch.from_numpy(all_mg[all_inv_test_idx]).to(device, dtype=torch.float32)
    open_mt = torch.from_numpy(all_mt[all_inv_test_idx]).to(device, dtype=torch.float32)
    te_pos_map = {int(g): i for i, g in enumerate(all_inv_test_idx)}

    @torch.no_grad()
    def score_pool(q_sg_vec, q_st_mat, pool_arr: np.ndarray) -> np.ndarray:
        mg = torch.from_numpy(all_mg[pool_arr]).to(device, dtype=torch.float32)
        mt = torch.from_numpy(all_mt[pool_arr]).to(device, dtype=torch.float32)
        s_g = torch.matmul(mg, q_sg_vec)
        s_m = torch.einsum("md,knd->kmn", q_st_mat, mt).max(dim=-1).values.mean(dim=-1)
        return (sg_w * s_g + sm_w * s_m).cpu().numpy()

    @torch.no_grad()
    def build_shortlists(q_indices, q_sg, q_st, include_open: bool):
        pools_iso, pools_mw, pools_open = [], [], []
        for li, gi in enumerate(q_indices):
            gi = int(gi)
            fp = formula_to_idx.get(formulas[gi], [])
            if len(fp) >= 2:
                pa = np.asarray(fp, dtype=np.int64)
                sc = score_pool(q_sg[li], q_st[li], pa)
                order = np.argsort(-sc)
                sl_idx = pa[order[:top_k_iso_mw]]
                sl_inv = sc[order[:top_k_iso_mw]]
                tp = int(np.where(pa == gi)[0][0])
                pools_iso.append((gi, sl_idx, sl_inv, int(np.sum(sc > sc[tp])) + 1, len(pa)))

            mp = mw_to_idx.get(int(nom_mws[gi]), [])
            if len(mp) >= 2:
                if len(mp) > 100:
                    others = [x for x in mp if x != gi]
                    pa = np.concatenate([[gi], rng.choice(others, size=99, replace=False)])
                else:
                    pa = np.asarray(mp, dtype=np.int64)
                sc = score_pool(q_sg[li], q_st[li], pa)
                order = np.argsort(-sc)
                sl_idx = pa[order[:top_k_iso_mw]]
                sl_inv = sc[order[:top_k_iso_mw]]
                tp = int(np.where(pa == gi)[0][0])
                pools_mw.append((gi, sl_idx, sl_inv, int(np.sum(sc > sc[tp])) + 1, len(pa)))

            if include_open:
                g_sc = torch.matmul(open_mg, q_sg[li])
                top100 = torch.topk(g_sc, k=100).indices
                s_g = (q_sg[li].unsqueeze(0) * open_mg[top100]).sum(dim=-1)
                s_m = torch.einsum("md,knd->kmn", q_st[li], open_mt[top100]).max(dim=-1).values.mean(dim=-1)
                sc100 = (sg_w * s_g + sm_w * s_m).cpu().numpy()
                top100_np = top100.cpu().numpy()
                order = np.argsort(-sc100)
                sl_idx = all_inv_test_idx[top100_np[order[:top_k_open]]]
                sl_inv = sc100[order[:top_k_open]]
                tp_g = te_pos_map[gi]
                where = np.where(top100_np == tp_g)[0]
                if len(where) > 0:
                    rk = int(np.sum(sc100 > sc100[int(where[0])])) + 1
                else:
                    g_np = g_sc.cpu().numpy()
                    rk = int(np.sum(g_np > g_np[tp_g])) + 1
                pools_open.append((gi, sl_idx, sl_inv, rk, len(all_inv_test_idx)))
        return pools_iso, pools_mw, pools_open

    val_iso, val_mw, _ = build_shortlists(val_q_idx, q_sg_val, q_st_val, include_open=False)
    test_iso, test_mw, test_open = build_shortlists(test_q_idx, q_sg_te, q_st_te, include_open=True)
    del all_mg, all_mt, open_mg, open_mt, fp_u8, topo_u8; torch.cuda.empty_cache()

    unique_cands: Set[int] = set(int(i) for i in both_q)
    for plist in (val_iso, val_mw, test_iso, test_mw, test_open):
        for item in plist:
            unique_cands.update(int(x) for x in item[1])
    cand_arr = np.asarray(sorted(unique_cands), dtype=np.int64)
    cand_pos_map = {int(gi): i for i, gi in enumerate(cand_arr)}
    print(f"Stage 1 built compact shortlists (Top-15 Iso/MW, Top-20 Open): {len(cand_arr):,} unique candidates")

    # --- Stage 2: Single Forward Model SR-MGT ---
    print("\n=== Stage 2: Running Single Forward Model SR-MGT ===")
    store = SRMGTDataStore(srmgt_dir, cfp_dir)
    fwd_model = SRMGTForward(
        fp_dim=10430, motif_dim=1280, motif_blocks=4, graph_dim=192, graph_layers=2, n_motif_tokens=8, dropout=0.24
    ).to(device)
    fwd_model.load_state_dict(torch.load(fwd_ckpt, map_location=device, weights_only=True))
    fwd_model.eval()

    t_f = time.time()
    p_fwd = np.zeros((len(cand_arr), 1000), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(cand_arr), 256):
            e = min(len(cand_arr), s + 256)
            inputs = store.make_batch(cand_arr[s:e], device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                pred = fwd_model(*inputs)
            p_fwd[s:e] = pred.float().cpu().numpy()
    t_stage2 = time.time() - t_f
    print(f"  SR-MGT inferred {len(cand_arr):,} spectra in {t_stage2:.1f}s ({len(cand_arr)/t_stage2:.0f} mol/s)")
    del fwd_model; torch.cuda.empty_cache()

    obs_specs = build_obs_spectra_1000(indptr, mz, intensity, both_q)
    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    san_raw, san_ss, san_log = [], [], []
    for gi in test_q_idx:
        gi = int(gi)
        c_r, c_s, c_l = spectral_similarities(p_fwd[cand_pos_map[gi]], obs_specs[gi], mz_sqrt)
        san_raw.append(c_r); san_ss.append(c_s); san_log.append(c_l)
    print(
        f"  [Sanity Check] SR-MGT on Double-Unseen Test (n={len(san_raw)}): "
        f"Raw Cos={np.mean(san_raw):.5f} | Stein-Scott={np.mean(san_ss):.4f} | LogCos={np.mean(san_log):.4f}"
    )

    def shortlist_features(gi: int, sl_idx: np.ndarray, sl_inv: np.ndarray) -> np.ndarray:
        obs = obs_specs[gi]
        M = len(sl_idx)
        c_raw = np.zeros(M, dtype=np.float32)
        c_ss = np.zeros(M, dtype=np.float32)
        c_log = np.zeros(M, dtype=np.float32)
        for k, ci in enumerate(sl_idx):
            c_raw[k], c_ss[k], c_log[k] = spectral_similarities(p_fwd[cand_pos_map[int(ci)]], obs, mz_sqrt)
        # Include BOTH z-scored features AND raw score gaps from shortlist top-1!
        inv_gap = sl_inv - sl_inv.max()
        raw_gap = c_raw - c_raw.max()
        ss_gap = c_ss - c_ss.max()
        log_gap = c_log - c_log.max()
        mat = np.column_stack([sl_inv, c_raw, c_ss, c_log]).astype(np.float32)
        mu = mat.mean(axis=0, keepdims=True)
        sd = mat.std(axis=0, keepdims=True) + 1e-6
        z_mat = (mat - mu) / sd
        return np.column_stack([z_mat, inv_gap / 5.0, raw_gap * 10.0, ss_gap * 10.0, log_gap * 10.0]).astype(np.float32)

    # Tune Dual Fusion Weights strictly on Double-Unseen Validation (both val_iso + val_mw)
    print("\n=== Tuning 2-Model Dual Fusion Weights on Double-Unseen Validation (n=974) ===")
    val_tuples = []
    for pools_v in (val_iso, val_mw):
        for gi, sl_idx, sl_inv, _br, _psz in pools_v:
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
        return loss / len(val_tuples) + 0.01 * float(np.sum(w * w))

    w_init = np.array([1.5, 1.0, 0.8, 1.0, 0.5, 0.5, 0.5, 0.5])
    opt = minimize(listwise_nll, w_init, method="BFGS")
    w_opt = opt.x.astype(np.float32)
    f_names = ["z_inv", "z_raw", "z_ss", "z_log", "gap_inv", "gap_raw", "gap_ss", "gap_log"]
    for nm, val in zip(f_names, w_opt):
        print(f"  {nm:10s}: {val:+.4f}")

    def eval_bench(name: str, pools):
        r_inv, r_fwd, r_dual = [], [], []
        t_inv, t_fwd, t_dual = [], [], []
        in_sl = 0
        for gi, sl_idx, sl_inv, base_rank, _psz in pools:
            r_inv.append(base_rank)
            t_inv.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[0])]))

            feats = shortlist_features(gi, sl_idx, sl_inv)
            sc_dual = feats @ w_opt
            sc_fwd = feats[:, 1] + feats[:, 2] + feats[:, 3]

            if gi in sl_idx:
                in_sl += 1
                tp = int(np.where(sl_idx == gi)[0][0])
                rk_d = int(np.sum(sc_dual > sc_dual[tp])) + 1
                rk_f = int(np.sum(sc_fwd > sc_fwd[tp])) + 1
            else:
                rk_d = base_rank
                rk_f = base_rank
            r_dual.append(rk_d); r_fwd.append(rk_f)
            t_dual.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_dual))])]))
            t_fwd.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc_fwd))])]))

        def _agg(ranks, tans):
            ra = np.asarray(ranks, dtype=np.float32)
            return {
                "n": len(ranks),
                "top1": float(np.mean(ra == 1)),
                "top5": float(np.mean(ra <= 5)),
                "top10": float(np.mean(ra <= 10)),
                "mrr": float(np.mean(1.0 / ra)),
                "tan1": float(np.mean(tans)),
            }

        res = {
            "n": len(pools),
            "shortlist_recall": in_sl / max(1, len(pools)),
            "inv_only_peak2graph_v2": _agg(r_inv, t_inv),
            "fwd_only_srmgt_on_sl": _agg(r_fwd, t_fwd),
            "dual_2model": _agg(r_dual, t_dual),
        }
        io, fo, du = res["inv_only_peak2graph_v2"], res["fwd_only_srmgt_on_sl"], res["dual_2model"]
        print(
            f"\n  [{name}] (n={res['n']}, shortlist_recall={res['shortlist_recall']*100:.2f}%)\n"
            f"    1-Inv (Peak2Graph-LI v2) : Top-1={io['top1']*100:5.2f}% | Top-5={io['top5']*100:5.2f}% | Top-10={io['top10']*100:5.2f}% | MRR={io['mrr']:.4f} | Tan@1={io['tan1']:.4f}\n"
            f"    1-Fwd (SR-MGT on SL)     : Top-1={fo['top1']*100:5.2f}% | Top-5={fo['top5']*100:5.2f}% | Top-10={fo['top10']*100:5.2f}% | MRR={fo['mrr']:.4f} | Tan@1={fo['tan1']:.4f}\n"
            f"    2-Model Dual (Inv + Fwd) : Top-1={du['top1']*100:5.2f}% ({(du['top1']-io['top1'])*100:+5.2f}pt) | Top-5={du['top5']*100:5.2f}% | Top-10={du['top10']*100:5.2f}% | MRR={du['mrr']:.4f} | Tan@1={du['tan1']:.4f}"
        )
        return res

    print("\n=== Final 2-Model Independent Double-Unseen Test Results (n=1,006) ===")
    res_iso = eval_bench("Iso (Full 256k Same-Formula Isomers)", test_iso)
    res_mw = eval_bench("MW  (Full 256k Same-MW <=100)", test_mw)
    res_open = eval_bench("Open (10,000 Unseen Test Library)", test_open)

    out = {
        "double_unseen_val_n": int(len(val_q_idx)),
        "double_unseen_test_n": int(len(test_q_idx)),
        "unique_stage2_cands": int(len(cand_arr)),
        "stage2_srmgt_sec": round(t_stage2, 1),
        "srmgt_double_unseen_raw_cos": float(np.mean(san_raw)),
        "srmgt_double_unseen_ss_cos": float(np.mean(san_ss)),
        "srmgt_double_unseen_log_cos": float(np.mean(san_log)),
        "dual_weights": dict(zip(f_names, [float(x) for x in w_opt])),
        "iso": res_iso,
        "mw": res_mw,
        "open": res_open,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = Path("results/inverse_ms/dual_2model_ultimate_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
