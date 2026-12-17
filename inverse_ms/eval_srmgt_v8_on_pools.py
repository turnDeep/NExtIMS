"""
Evaluate SR-MGT v8 (Exact 2-Bond Cut-Edge Quantum Transformer) on Double-Unseen 400 + Real Shimadzu GC-MS:
  A. Pure Forward: Single v8, Triple v1+v2+v8, Quad v1+v2+v3+v8
  B. Aligned Bias-Corrected Peak2Graph-LI v3 Pairwise BT (same-formula & all-formula)
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import rank_v31
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_srmgt_v8 import SRMGTForwardV8, SRMGTv8DataStore, predict_smiles_v8
from train_srmgt_v3 import csr_to_dense_batch
from train_inverse_peak2graph_v3 import Peak2GraphLIv3
import eval_v33_bias_corrected_scorer as v33
from eval_srmgt_v4_on_pools import comp_score, eval_pure, eval_real_pure


def build_v8_pairwise_features(r: dict, scale: np.ndarray, mode: str, allow_all_formulas: bool = False, k_top: int = 12) -> dict:
    obs = v33._unit(r["obs"])
    ids = tuple(r["ids"])
    n = len(ids)
    neural = np.asarray(r["neural"], dtype=np.float64)

    p1, p2, p3, p8 = v33._unit(r["p1"]), v33._unit(r["p2"]), v33._unit(r["p3"]), v33._unit(r["p8"])
    s1, s2, s3, s8 = comp_score(obs, p1), comp_score(obs, p2), comp_score(obs, p3), comp_score(obs, p8)

    if mode == "v8_single":
        p_main, s_base, p_spread, s_spread, s1_elig = p8, s8, np.zeros_like(p8), np.zeros(n), s8
    elif mode == "triple_v128":
        p_main = v33._unit((p1 + p2 + p8) / 3.0)
        s_base = (s1 + s2 + s8) / 3.0
        p_spread = np.std(np.stack([p1, p2, p8], axis=0), axis=0)
        s_spread = np.std(np.stack([s1, s2, s8], axis=0), axis=0)
        s1_elig = s8
    else:  # quad_v1238
        p_main = v33._unit((p1 + p2 + p3 + p8) / 4.0)
        s_base = (s1 + s2 + s3 + s8) / 4.0
        p_spread = np.std(np.stack([p1, p2, p3, p8], axis=0), axis=0)
        s_spread = np.std(np.stack([s1, s2, s3, s8], axis=0), axis=0)
        s1_elig = s8

    order = np.argsort(-s_base, kind="stable")
    lead = int(order[0])
    lead_form = r["formulas"][lead]

    p2g_db = r[f"p2g_debias_{mode}"].astype(np.float64)
    p2g_raw = r[f"p2g_raw_{mode}"].astype(np.float64)
    p2g_dg = r[f"p2g_debias_g_{mode}"].astype(np.float64)
    p2g_dm = r[f"p2g_debias_m_{mode}"].astype(np.float64)
    p2g_sg = r[f"p2g_self_gap_{mode}"].astype(np.float64)

    elig = set(order[:k_top].tolist()) | set(np.argsort(-s1_elig, kind="stable")[:k_top].tolist()) | set(np.argsort(-p2g_db, kind="stable")[:6].tolist())
    if allow_all_formulas:
        active = np.asarray([lead] + [int(i) for i in order[1:] if int(i) in elig], dtype=np.int64)
    else:
        active = np.asarray([lead] + [int(i) for i in order[1:] if (int(i) in elig and r["formulas"][int(i)] == lead_form)], dtype=np.int64)
    m = len(active)

    lo = v33._log100(obs)
    obs_mask = obs > 0
    lp = v33._log100(p_main[active])
    err_obs = np.abs(lo[None, :] - lp)
    sig = np.vstack([scale[v33._bin_idx(p_main[idx])] for idx in active]) + 0.5 * v33._log100(p_spread[active])
    same_f = np.array([1.0 if r["formulas"][int(i)] == lead_form else 0.0 for i in active], dtype=np.float64)

    u_feat = np.column_stack([
        s_base[active], p2g_dg[active], p2g_dm[active], p2g_raw[active],
        p2g_sg[active], neural[active], -s_spread[active], same_f,
    ])

    pair_feat = np.zeros((m, m, 3), dtype=np.float64)
    over_pred = np.maximum(0.0, lp - v33._log100(np.array([0.015]))[0]) * (~obs_mask)[None, :]
    obs_idx = np.where(obs_mask)[0]
    for a in range(m):
        for b in range(a + 1, m):
            diff_ab = np.abs(lp[a] - lp[b])
            u_ab = 0.5 * (sig[a] ** 2 + sig[b] ** 2) + 1e-4
            w_disc = (diff_ab ** 2) / (diff_ab ** 2 + u_ab)
            w_o = w_disc * obs_mask
            f0 = float((w_o * (err_obs[b] - err_obs[a])).sum() / (w_o.sum() + 1e-6))
            w_u = w_disc * (~obs_mask)
            f1 = float((w_u * (over_pred[b] - over_pred[a])).sum() / (w_u.sum() + 1e-6))
            if len(obs_idx) >= 2:
                sc_pk = w_o[obs_idx] * (lo[obs_idx] + 0.1)
                tk = obs_idx[np.argsort(-sc_pk)[: min(8, len(obs_idx))]]
                om = lo[tk][:, None] - lo[tk][None, :]
                ra = lp[a, tk][:, None] - lp[a, tk][None, :]
                rb = lp[b, tk][:, None] - lp[b, tk][None, :]
                f2 = float(np.abs(rb - om).mean() - np.abs(ra - om).mean())
            else:
                f2 = 0.0
            pair_feat[a, b] = [f0, f1, f2]
            pair_feat[b, a] = [-f0, -f1, -f2]

    q_feat = np.array([
        float(s_base[lead]),
        float(s_base[lead] - s_base[order[1]]) if n > 1 else 0.0,
        float(p2g_raw[lead]),
        float(p2g_db[active].max()),
    ], dtype=np.float64)

    return {
        "ids": ids, "order": order, "active": active, "u_feat": u_feat,
        "pair_feat": pair_feat, "q_feat": q_feat, "truth_ik": r["truth_ik"],
        "name": r.get("name", r["truth_ik"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--v8-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v8\srmgt_v8_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--pools-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v8\srmgt_v8_double_unseen_eval.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"=== [Eval SR-MGT v8 on Double-Unseen 400 + Real Shimadzu GC-MS] ({device}) ===", flush=True)

    with open(args.pools_cache, "rb") as f:
        cache = pickle.load(f)

    # 1. Calibrate v8 error scale on held-out Val 2000 (0% test leak)
    root = Path(args.data_root)
    store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
    splits_arr = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
    va_idx = np.sort(np.random.default_rng(7).choice(np.where((splits_arr == "validation") & (store.mol_valid > 0))[0], size=2000, replace=False))

    model = SRMGTForwardV8().to(device)
    model.load_state_dict(torch.load(args.v8_ckpt, map_location=device, weights_only=True))
    model.eval()

    va_pred = np.zeros((len(va_idx), 1000), dtype=np.float32)
    va_true = np.zeros((len(va_idx), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(va_idx), 64):
            ed = min(len(va_idx), st + 64)
            b = store.make_batch_v8(va_idx[st:ed], device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                p = model(*b)
            pf = p.float().cpu().numpy()
            va_pred[st:ed] = pf / np.maximum(pf.max(axis=1, keepdims=True), 1e-8)
            tr = csr_to_dense_batch(indptr, mz, intensity, va_idx[st:ed])
            va_true[st:ed] = tr / np.maximum(tr.max(axis=1, keepdims=True), 1e-8)
    scale_v8 = rank_v31.fit_error_scale(
        [(va_true[i], va_pred[i], None) for i in range(len(va_idx)) if va_true[i].max() > 0 and va_pred[i].max() > 0]
    )

    # 2. Predict SR-MGT v8 on all unique pool SMILES
    all_smis = sorted({s for sk in ("fit_records", "gate_records", "test_records", "real_records") for r in cache[sk] for s in r["smiles"]})
    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    t_p = time.time()
    p8_map = predict_smiles_v8(model, bde_t, rc_t, all_smis, device, amp_dtype)
    print(f"  Predicted SR-MGT v8 for {len(p8_map):,} unique pool SMILES in {time.time()-t_p:.1f}s", flush=True)
    del model, bde_t, rc_t
    torch.cuda.empty_cache()

    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in cache[sk]:
            r["p8"] = np.stack([p8_map.get(s, np.zeros(1000, dtype=np.float32)) for s in r["smiles"]]).astype(np.float32)

    # 3. Pure forward evaluation
    pure = {
        "v8_single": eval_pure(cache["test_records"], lambda r: comp_score(r["obs"], r["p8"])),
        "triple_v128": eval_pure(cache["test_records"], lambda r: (comp_score(r["obs"], r["p1"]) + comp_score(r["obs"], r["p2"]) + comp_score(r["obs"], r["p8"])) / 3.0),
        "quad_v1238": eval_pure(cache["test_records"], lambda r: (comp_score(r["obs"], r["p1"]) + comp_score(r["obs"], r["p2"]) + comp_score(r["obs"], r["p3"]) + comp_score(r["obs"], r["p8"])) / 4.0),
    }
    real_pure = {
        "v8_single": eval_real_pure(cache["real_records"], lambda r: comp_score(r["obs"], r["p8"])),
        "triple_v128": eval_real_pure(cache["real_records"], lambda r: (comp_score(r["obs"], r["p1"]) + comp_score(r["obs"], r["p2"]) + comp_score(r["obs"], r["p8"])) / 3.0),
        "quad_v1238": eval_real_pure(cache["real_records"], lambda r: (comp_score(r["obs"], r["p1"]) + comp_score(r["obs"], r["p2"]) + comp_score(r["obs"], r["p3"]) + comp_score(r["obs"], r["p8"])) / 4.0),
    }
    for k, v in pure.items():
        print(f"  [Pure {k:12s}] Exact@1={v['hits']}/400 ({v['exact_top1']*100:.2f}%) | Top3={v['top3']*100:.2f}% | Real={[(x['name'].split()[0], x['rank']) for x in real_pure[k]]}", flush=True)

    # 4. Aligned Peak2Graph-LI v3 Bias-Corrected Reranking
    p2g = Peak2GraphLIv3().to(device)
    p2g.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    p2g.eval()
    mol_embs = v33.encode_all_molecules_p2g(p2g, all_smis, device, amp_dtype)
    obs_specs = np.stack([r["obs"] for sk in ("fit_records", "gate_records", "test_records", "real_records") for r in cache[sk]])
    obs_g, obs_t = v33.encode_spectra_p2g(p2g, obs_specs, device, amp_dtype)
    sg = float(p2g.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm = float(p2g.log_scale_m.exp().clamp(8.0, 28.0).item())

    for mode in ("v8_single", "triple_v128", "quad_v1238"):
        all_pred, rec_refs = [], []
        for sk in ("fit_records", "gate_records", "test_records", "real_records"):
            for r in cache[sk]:
                if mode == "v8_single":
                    pm = r["p8"]
                elif mode == "triple_v128":
                    pm = (r["p1"] + r["p2"] + r["p8"]) / 3.0
                else:
                    pm = (r["p1"] + r["p2"] + r["p3"] + r["p8"]) / 4.0
                all_pred.append(pm)
                rec_refs.append((r, len(r["smiles"])))
        pred_mat = np.vstack(all_pred)
        pred_g, pred_t = v33.encode_spectra_p2g(p2g, pred_mat, device, amp_dtype)
        off = 0
        for idx_r, (r, nc) in enumerate(rec_refs):
            zm_g = np.zeros((nc, 512), dtype=np.float32)
            zm_t = np.zeros((nc, 8, 96), dtype=np.float32)
            for ci, smi in enumerate(r["smiles"]):
                if smi in mol_embs:
                    zm_g[ci], zm_t[ci] = mol_embs[smi][0].astype(np.float32), mol_embs[smi][1].astype(np.float32)
            og, om, oc = v33.compute_p2g_sim_matrix(obs_g[idx_r : idx_r + 1], obs_t[idx_r : idx_r + 1], zm_g, zm_t, sg, sm)
            pg, pm_, pc = v33.compute_p2g_sim_matrix(pred_g[off : off + nc], pred_t[off : off + nc], zm_g, zm_t, sg, sm)
            off += nc
            r[f"p2g_raw_{mode}"] = oc[0].astype(np.float32)
            r[f"p2g_debias_{mode}"] = (oc[0] - pc.mean(axis=0)).astype(np.float32)
            r[f"p2g_debias_g_{mode}"] = (og[0] - pg.mean(axis=0)).astype(np.float32)
            r[f"p2g_debias_m_{mode}"] = (om[0] - pm_.mean(axis=0)).astype(np.float32)
            r[f"p2g_self_gap_{mode}"] = (oc[0] - np.diag(pc)).astype(np.float32)

    v83_res = {}
    for mode in ("v8_single", "triple_v128", "quad_v1238"):
        for all_f in (False, True):
            label = f"v8.3 {mode} ({'ALL-F' if all_f else 'same-F'})"
            pools = {
                sk: [build_v8_pairwise_features(r, scale_v8, mode, allow_all_formulas=all_f) for r in cache[sk]]
                for sk in ("fit_records", "gate_records", "test_records", "real_records")
            }
            res = v33.tune_and_eval_v33(label, pools["fit_records"], pools["gate_records"], pools["test_records"], pools["real_records"], ridge=0.25)
            v83_res[label] = res
            r_str = " | ".join(f"{x['name'].split()[0]}:{'#1' if x['selected_exact'] else 'MISS'}" for x in res["real_gcms"])
            print(
                f"  [{label:28s}] Base={res['baseline_hits']}/400 ({res['baseline_exact_top1']*100:5.2f}%) -> "
                f"{res['reranked_hits']:3d}/400 ({res['reranked_exact_top1']*100:5.2f}%, {res['delta_pt']:+5.2f}pt, +{res['gains']}/-{res['losses']}) "
                f"| InPool@1={res['in_pool_top1']*100:5.2f}% | Real: {r_str}",
                flush=True,
            )

    out_rep = {"elapsed_sec": round(time.time() - t0, 1), "pure_forward": pure, "real_pure": real_pure, "v83_reranked": v83_res}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_rep, f, indent=2, ensure_ascii=False)
    print(f"\nSaved SR-MGT v8 Double-Unseen evaluation to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
