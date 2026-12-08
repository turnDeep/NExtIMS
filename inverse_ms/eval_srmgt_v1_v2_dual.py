"""
Compare SR-MGT v1 vs SR-MGT v2 vs SR-MGT (v1+v2) Blend on:
  1. Strict Independent Test 5,000 (Forward Cosine)
  2. Exact Same Double-Unseen 1,006 Test (Dual Retrieval with Peak2Graph-LI v3)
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

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.eval_v022_rerank import build_obs_spectra_1000, spectral_similarities
from inverse_ms.metrics import _binary_tanimoto_1_to_1
from inverse_ms.train_forward_v085 import compute_metrics_batch, csr_to_dense_batch
from inverse_ms.train_inverse_peak2graph_v3 import Peak2GraphLIv3, extract_hybrid_peak_tensors
from inverse_ms.train_srmgt_forward import SRMGTDataStore, SRMGTForward
from inverse_ms.train_srmgt_v2 import SRMGTDataStoreV2, SRMGTForwardV2


@torch.no_grad()
def infer_srmgt(model, store, indices: np.ndarray, device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    out = np.zeros((len(indices), 1000), dtype=np.float32)
    for s in range(0, len(indices), batch_size):
        e = min(len(indices), s + batch_size)
        inputs = store.make_batch(indices[s:e], device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = model(*inputs)
        p = pred.float().cpu().numpy()
        out[s:e] = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_full = r"D:\NExtIMS_scale\cache_full"
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    srmgt_dir = Path(r"D:\NExtIMS_scale\cache_srmgt")

    inv_ckpt = Path(r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    fwd1_ckpt = Path(r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    fwd2_ckpt = Path(r"D:\NExtIMS_scale\exp_srmgt_v2_forward\srmgt_v2_best.pt")

    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_full)
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    v022_splits = np.load(cfp_dir / "v022_splits.npy")

    # 1. Forward Test 5k: SR-MGT v1 vs v2 vs (v1+v2) Blend
    te_idx = np.where(v022_splits == "test")[0]
    te_sub = np.sort(np.random.default_rng(42).choice(te_idx, size=5000, replace=False))
    yt_te = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, te_sub))

    store1 = SRMGTDataStore(srmgt_dir, cfp_dir)
    m1 = SRMGTForward(10430, 1280, 4, 192, 2, 8, 1000, 0.24).to(device)
    m1.load_state_dict(torch.load(fwd1_ckpt, map_location=device, weights_only=True))
    p1_te = infer_srmgt(m1, store1, te_sub, device, batch_size=256)
    del m1; torch.cuda.empty_cache()

    store2 = SRMGTDataStoreV2(srmgt_dir, cfp_dir, ram_load=False)
    m2 = SRMGTForwardV2(10430, 1536, 5, 256, 4, 8, 8, 1000, 0.25).to(device)
    m2.load_state_dict(torch.load(fwd2_ckpt, map_location=device, weights_only=True))
    p2_te = infer_srmgt(m2, store2, te_sub, device, batch_size=128)
    del m2; torch.cuda.empty_cache()

    p12_te = 0.55 * p1_te + 0.45 * p2_te
    for lbl, arr in [("SR-MGT v1 (Local)", p1_te), ("SR-MGT v2 (Colab L4)", p2_te), ("SR-MGT (v1+v2 Blend)", p12_te)]:
        c, r5, r10, r20 = compute_metrics_batch(torch.from_numpy(arr), yt_te)
        n = len(yt_te)
        print(f"  [Test 5k] {lbl:22s}: Cosine={c/n:.5f} | Top5={r5/n:.4f} | Top10={r10/n:.4f} | Top20={r20/n:.4f}")

    # 2. Double-Unseen 1,006 Dual with Peak2Graph-LI v3 + SR-MGT (v1+v2 Blend)
    val_q_idx = np.where((inv_splits == "val") & (v022_splits == "validation"))[0]
    test_q_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    all_inv_test_idx = np.where(inv_splits == "test")[0]
    both_q = np.concatenate([val_q_idx, test_q_idx])

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx_i, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx_i)
        mw_to_idx.setdefault(int(m), []).append(idx_i)

    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)

    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(inv_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    sg_w = float(inv_model.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm_w = float(inv_model.log_scale_m.exp().clamp(8.0, 28.0).item())

    def fetch_mol_x(indices):
        fp1 = torch.from_numpy(fp_u8[indices]).to(device, non_blocking=True)
        fp2 = torch.from_numpy(topo_u8[indices]).to(device, non_blocking=True)
        desc = torch.from_numpy(desc_f32[indices]).to(device, non_blocking=True)
        form = torch.from_numpy(mol_formula[indices] / 20.0).to(device, non_blocking=True)
        m0 = torch.from_numpy((mol_m0[indices] / 500.0)[:, None]).to(device, non_blocking=True)
        return torch.cat([torch.log1p(fp1.float()), torch.log1p(fp2.float()), desc, form, m0], dim=1)

    n_all = len(meta)
    all_mg = np.zeros((n_all, 512), dtype=np.float16)
    all_mt = np.zeros((n_all, 8, 96), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, n_all, 1024):
            e = min(n_all, s + 1024)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                mg, mt = inv_model.mol_enc(fetch_mol_x(np.arange(s, e, dtype=np.int64)))
            all_mg[s:e] = mg.cpu().numpy().astype(np.float16)
            all_mt[s:e] = mt.cpu().numpy().astype(np.float16)

    sub_indptr = np.zeros(len(both_q) + 1, dtype=np.int64)
    c_mz, c_in = [], []
    for i, gi in enumerate(both_q):
        s, e = int(indptr[gi]), int(indptr[gi + 1])
        c_mz.append(mz[s:e]); c_in.append(intensity[s:e])
        sub_indptr[i + 1] = sub_indptr[i] + (e - s)
    q_pmz, q_pft, q_pmk = extract_hybrid_peak_tensors(sub_indptr, np.concatenate(c_mz), np.concatenate(c_in), max_peaks=80, top_int=48)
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
    q_sg_all, q_st_all = torch.cat(q_sg_l, dim=0), torch.cat(q_st_l, dim=0)
    del inv_model; torch.cuda.empty_cache()

    q_sg_val, q_st_val = q_sg_all[: len(val_q_idx)], q_st_all[: len(val_q_idx)]
    q_sg_te, q_st_te = q_sg_all[len(val_q_idx) :], q_st_all[len(val_q_idx) :]

    rng = np.random.default_rng(42)
    open_mg = torch.from_numpy(all_mg[all_inv_test_idx]).to(device, dtype=torch.float32)
    open_mt = torch.from_numpy(all_mt[all_inv_test_idx]).to(device, dtype=torch.float32)
    te_pos_map = {int(g): i for i, g in enumerate(all_inv_test_idx)}

    @torch.no_grad()
    def score_pool(q_sg_v, q_st_m, pa):
        mg = torch.from_numpy(all_mg[pa]).to(device, dtype=torch.float32)
        mt = torch.from_numpy(all_mt[pa]).to(device, dtype=torch.float32)
        return (sg_w * torch.matmul(mg, q_sg_v) + sm_w * torch.einsum("md,knd->kmn", q_st_m, mt).max(dim=-1).values.mean(dim=-1)).cpu().numpy()

    @torch.no_grad()
    def build_sl(q_idx, q_sg, q_st, inc_open):
        p_iso, p_mw, p_open = [], [], []
        for li, gi in enumerate(q_idx):
            gi = int(gi)
            fp = formula_to_idx.get(formulas[gi], [])
            if len(fp) >= 2:
                pa = np.asarray(fp, dtype=np.int64)
                sc = score_pool(q_sg[li], q_st[li], pa)
                order = np.argsort(-sc)
                tp = int(np.where(pa == gi)[0][0])
                p_iso.append((gi, pa[order[:15]], sc[order[:15]], int(np.sum(sc > sc[tp])) + 1))
            mp = mw_to_idx.get(int(nom_mws[gi]), [])
            if len(mp) >= 2:
                pa = np.concatenate([[gi], rng.choice([x for x in mp if x != gi], size=99, replace=False)]) if len(mp) > 100 else np.asarray(mp, dtype=np.int64)
                sc = score_pool(q_sg[li], q_st[li], pa)
                order = np.argsort(-sc)
                tp = int(np.where(pa == gi)[0][0])
                p_mw.append((gi, pa[order[:15]], sc[order[:15]], int(np.sum(sc > sc[tp])) + 1))
            if inc_open:
                g_sc = torch.matmul(open_mg, q_sg[li])
                top100 = torch.topk(g_sc, k=100).indices
                sc100 = (sg_w * (q_sg[li].unsqueeze(0) * open_mg[top100]).sum(dim=-1) + sm_w * torch.einsum("md,knd->kmn", q_st[li], open_mt[top100]).max(dim=-1).values.mean(dim=-1)).cpu().numpy()
                top100_np = top100.cpu().numpy()
                order = np.argsort(-sc100)
                tp_g = te_pos_map[gi]
                where = np.where(top100_np == tp_g)[0]
                rk = int(np.sum(sc100 > sc100[int(where[0])])) + 1 if len(where) > 0 else int(np.sum(g_sc.cpu().numpy() > float(g_sc[tp_g]))) + 1
                p_open.append((gi, all_inv_test_idx[top100_np[order[:20]]], sc100[order[:20]], rk))
        return p_iso, p_mw, p_open

    val_iso, val_mw, _ = build_sl(val_q_idx, q_sg_val, q_st_val, False)
    test_iso, test_mw, test_open = build_sl(test_q_idx, q_sg_te, q_st_te, True)
    del all_mg, all_mt, open_mg, open_mt, fp_u8, topo_u8; torch.cuda.empty_cache()

    unique_cands: Set[int] = set(int(i) for i in both_q)
    for pl in (val_iso, val_mw, test_iso, test_mw, test_open):
        for item in pl:
            unique_cands.update(int(x) for x in item[1])
    cand_arr = np.asarray(sorted(unique_cands), dtype=np.int64)
    cand_pos_map = {int(gi): i for i, gi in enumerate(cand_arr)}

    m1 = SRMGTForward(10430, 1280, 4, 192, 2, 8, 1000, 0.24).to(device)
    m1.load_state_dict(torch.load(fwd1_ckpt, map_location=device, weights_only=True))
    p1_c = infer_srmgt(m1, store1, cand_arr, device, batch_size=256)
    del m1; torch.cuda.empty_cache()

    m2 = SRMGTForwardV2(10430, 1536, 5, 256, 4, 8, 8, 1000, 0.25).to(device)
    m2.load_state_dict(torch.load(fwd2_ckpt, map_location=device, weights_only=True))
    p2_c = infer_srmgt(m2, store2, cand_arr, device, batch_size=128)
    del m2; torch.cuda.empty_cache()

    p12_c = 0.55 * p1_c + 0.45 * p2_c
    obs_specs = build_obs_spectra_1000(indptr, mz, intensity, both_q)
    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    san_r, san_s, san_l = [], [], []
    for gi in test_q_idx:
        c_r, c_s, c_l = spectral_similarities(p12_c[cand_pos_map[int(gi)]], obs_specs[int(gi)], mz_sqrt)
        san_r.append(c_r); san_s.append(c_s); san_l.append(c_l)
    print(f"\n  [Double-Unseen 1k] SR-MGT (v1+v2 Blend): Raw Cos={np.mean(san_r):.5f} | Stein-Scott={np.mean(san_s):.4f} | LogCos={np.mean(san_l):.4f}")

    def sl_feats(gi, sl_idx, sl_inv):
        obs = obs_specs[gi]
        M = len(sl_idx)
        cr, cs, cl = np.zeros(M, np.float32), np.zeros(M, np.float32), np.zeros(M, np.float32)
        for k, ci in enumerate(sl_idx):
            cr[k], cs[k], cl[k] = spectral_similarities(p12_c[cand_pos_map[int(ci)]], obs, mz_sqrt)
        mat = np.column_stack([sl_inv, cr, cs, cl]).astype(np.float32)
        z = (mat - mat.mean(0, keepdims=True)) / (mat.std(0, keepdims=True) + 1e-6)
        return np.column_stack([z, (sl_inv - sl_inv.max()) / 5.0, (cr - cr.max()) * 10.0, (cs - cs.max()) * 10.0, (cl - cl.max()) * 10.0]).astype(np.float32)

    val_tuples = []
    for pv in (val_iso, val_mw):
        for gi, sl_idx, sl_inv, _br in pv:
            if gi in sl_idx:
                val_tuples.append((sl_feats(gi, sl_idx, sl_inv), int(np.where(sl_idx == gi)[0][0])))

    def nll(w):
        loss = 0.0
        for f, tp in val_tuples:
            sc = f @ w; sc -= sc.max()
            loss += -(sc[tp] - np.log(np.sum(np.exp(sc)) + 1e-12))
        return loss / len(val_tuples) + 0.01 * float(np.sum(w * w))

    w_opt = minimize(nll, np.array([1.5, 1.0, 0.8, 1.0, 0.5, 0.5, 0.5, 0.5]), method="BFGS").x.astype(np.float32)

    def eval_b(name, pools):
        r_d, t_d = [], []
        for gi, sl_idx, sl_inv, br in pools:
            sc = sl_feats(gi, sl_idx, sl_inv) @ w_opt
            rk = int(np.sum(sc > sc[int(np.where(sl_idx == gi)[0][0])])) + 1 if gi in sl_idx else br
            r_d.append(rk)
            t_d.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc))])]))
        ra = np.asarray(r_d, np.float32)
        res = {"top1": float(np.mean(ra == 1)), "top5": float(np.mean(ra <= 5)), "top10": float(np.mean(ra <= 10)), "mrr": float(np.mean(1.0 / ra)), "tan1": float(np.mean(t_d))}
        print(f"  [3-Model Dual (Peak2Graph v3 + SR-MGT v1&v2)] {name:10s}: Top-1={res['top1']*100:5.2f}% | Top-5={res['top5']*100:5.2f}% | Top-10={res['top10']*100:5.2f}% | MRR={res['mrr']:.4f} | Tan@1={res['tan1']:.4f}")
        return res

    r_iso = eval_b("Iso", test_iso)
    r_mw = eval_b("MW", test_mw)
    r_open = eval_b("Open-10k", test_open)

    c12, r5_12, r10_12, r20_12 = compute_metrics_batch(torch.from_numpy(p12_te), yt_te)
    n5 = len(yt_te)
    out = {
        "test5k_blend_v1_v2": {"cosine": c12 / n5, "top5": r5_12 / n5, "top10": r10_12 / n5, "top20": r20_12 / n5},
        "double_unseen_1k_blend_raw_cos": float(np.mean(san_r)),
        "double_unseen_1k_blend_ss_cos": float(np.mean(san_s)),
        "double_unseen_1k_blend_log_cos": float(np.mean(san_l)),
        "dual_3model_iso": r_iso,
        "dual_3model_mw": r_mw,
        "dual_3model_open": r_open,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = Path("results/inverse_ms/dual_3model_srmgt_v1_v2_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
