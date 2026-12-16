"""
Evaluate From-Scratch SR-MGT v7 (Layer-1 Quantum-Graph Transformer, 0% v3 warm-start)
on Double-Unseen 400 + Real Shimadzu GC-MS (delta9-THCO & HHCH):
  A. Pure Forward: Single v7, Triple v1+v2+v7, Quad v1+v2+v3+v7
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
from train_srmgt_v7 import SRMGTForwardV7
from train_srmgt_v6 import SRMGTv6DataStore, predict_smiles_v6
from train_srmgt_v3 import csr_to_dense_batch
from train_inverse_peak2graph_v3 import Peak2GraphLIv3
import eval_v33_bias_corrected_scorer as v33
from eval_srmgt_v4_on_pools import comp_score, eval_pure, eval_real_pure


def build_v7_pairwise_features(r: dict, scale: np.ndarray, mode: str, allow_all_formulas: bool = False, k_top: int = 12) -> dict:
    obs = v33._unit(r["obs"])
    ids = tuple(r["ids"])
    n = len(ids)
    neural = np.asarray(r["neural"], dtype=np.float64)

    p1, p2, p3, p7 = v33._unit(r["p1"]), v33._unit(r["p2"]), v33._unit(r["p3"]), v33._unit(r["p7"])
    s1 = comp_score(obs, p1)
    s2 = comp_score(obs, p2)
    s3 = comp_score(obs, p3)
    s7 = comp_score(obs, p7)

    if mode == "v7_single":
        p_main, s_base, p_spread, s_spread, s1_elig = p7, s7, np.zeros_like(p7), np.zeros(n), s7
    elif mode == "triple_v127":
        p_main = v33._unit((p1 + p2 + p7) / 3.0)
        s_base = (s1 + s2 + s7) / 3.0
        p_spread = np.std(np.stack([p1, p2, p7], axis=0), axis=0)
        s_spread = np.std(np.stack([s1, s2, s7], axis=0), axis=0)
        s1_elig = s7
    else:  # quad_v1237
        p_main = v33._unit((p1 + p2 + p3 + p7) / 4.0)
        s_base = (s1 + s2 + s3 + s7) / 4.0
        p_spread = np.std(np.stack([p1, p2, p3, p7], axis=0), axis=0)
        s_spread = np.std(np.stack([s1, s2, s3, s7], axis=0), axis=0)
        s1_elig = s7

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
    parser.add_argument("--v7-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v7\srmgt_v7_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--cache-in", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v7\srmgt_v7_double_unseen_eval.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"=== [Eval From-Scratch SR-MGT v7 on Double-Unseen 400 + Real GC-MS + Aligned v3.3 Scorer] ({device}) ===", flush=True)

    with open(args.cache_in, "rb") as f:
        cache = pickle.load(f)

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()

    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()

    model = SRMGTForwardV7().to(device)
    model.load_state_dict(torch.load(args.v7_ckpt, map_location=device, weights_only=True))
    model.eval()

    all_smiles = sorted({s for sk in ("fit_records", "gate_records", "test_records", "real_records") for r in cache[sk] for s in r["smiles"]})
    t_p = time.time()
    smi_to_p7 = predict_smiles_v6(model, bde_t, rc_t, all_smiles, device, amp_dtype)
    print(f"  Predicted {len(smi_to_p7):,}/{len(all_smiles):,} SMILES with BDE+RC Teachers + SR-MGT v7 in {time.time()-t_p:.1f}s", flush=True)

    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in cache[sk]:
            r["p7"] = np.vstack([
                smi_to_p7[s].astype(np.float32) if (s in smi_to_p7 and float(smi_to_p7[s].max()) > 0) else r["p3"][ci]
                for ci, s in enumerate(r["smiles"])
            ])

    real_diag = []
    for r in cache["real_records"]:
        ti = r["ids"].index(r["truth_ik"])
        obs = v33._unit(r["obs"])
        pr7 = v33._unit(r["p7"][ti])
        rcos = float(np.dot(obs, pr7) / (np.linalg.norm(obs) * np.linalg.norm(pr7) + 1e-8))
        d = {"name": r["name"], "v7_raw_cosine": round(rcos, 4)}
        if "356" in r["name"]:
            d["obs_297_314_ratio"] = round(float(obs[296] / max(obs[313], 1e-8)), 3)
            d["v7_297_314_ratio"] = round(float(pr7[296] / max(pr7[313], 1e-8)), 3)
        real_diag.append(d)
        print(f"  [Real GC-MS v7] {d}", flush=True)

    root = Path(args.data_root)
    store = SRMGTv6DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
    va_idx = np.where((splits == "validation") & (store.mol_valid > 0))[0][:1000]
    cal_v7 = []
    with torch.no_grad():
        for st in range(0, len(va_idx), 128):
            mids = va_idx[st : st + 128]
            batch = store.make_batch_v6(mids, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pr = model(*batch).float().cpu().numpy()
            ob = csr_to_dense_batch(indptr, mz, intensity, mids)
            for bi in range(len(mids)):
                if ob[bi].max() > 0 and pr[bi].max() > 0:
                    cal_v7.append((ob[bi], pr[bi], None))
    scale_v7 = rank_v31.fit_error_scale(cal_v7)

    del model, bde_t, rc_t
    torch.cuda.empty_cache()

    pure_modes = {
        "Pure SR-MGT v3 (Single)": lambda r: comp_score(r["obs"], r["p3"]),
        "Pure SR-MGT v7 (Single!)": lambda r: comp_score(r["obs"], r["p7"]),
        "Pure Triple v1+v2+v3": lambda r: (comp_score(r["obs"], r["p1"]) + comp_score(r["obs"], r["p2"]) + comp_score(r["obs"], r["p3"])) / 3.0,
        "Pure Triple v1+v2+v7": lambda r: (comp_score(r["obs"], r["p1"]) + comp_score(r["obs"], r["p2"]) + comp_score(r["obs"], r["p7"])) / 3.0,
        "Pure Quad v1+v2+v3+v7": lambda r: (comp_score(r["obs"], r["p1"]) + comp_score(r["obs"], r["p2"]) + comp_score(r["obs"], r["p3"]) + comp_score(r["obs"], r["p7"])) / 4.0,
    }
    pure_res = {}
    print("\n=== [A] Pure Forward Scoring on Double-Unseen 400 (Zero Reranker) ===", flush=True)
    for mname, fn in pure_modes.items():
        res = eval_pure(cache["test_records"], fn)
        res["real_gcms"] = eval_real_pure(cache["real_records"], fn)
        pure_res[mname] = res
        r_str = " | ".join(f"{x['name']}#{x['rank']}" for x in res["real_gcms"])
        print(f"  {mname:26s} | Exact@1={res['hits']:3d}/400 ({res['exact_top1']*100:5.2f}%) | InPool@1={res['in_pool_top1']*100:5.2f}% | Top3={res['top3']*100:5.2f}% | Real: {r_str}", flush=True)

    p2g = Peak2GraphLIv3().to(device)
    p2g.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    p2g.eval()
    sg = float(p2g.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm = float(p2g.log_scale_m.exp().clamp(8.0, 28.0).item())

    mol_embs = v33.encode_all_molecules_p2g(p2g, all_smiles, device, amp_dtype)
    all_obs = [r["obs"] for sk in ("fit_records", "gate_records", "test_records", "real_records") for r in cache[sk]]
    obs_g, obs_t = v33.encode_spectra_p2g(p2g, np.vstack(all_obs), device, amp_dtype)

    for mkey, spec_fn in [
        ("v7_single", lambda r: r["p7"]),
        ("triple_v127", lambda r: (r["p1"] + r["p2"] + r["p7"]) / 3.0),
        ("quad_v1237", lambda r: (r["p1"] + r["p2"] + r["p3"] + r["p7"]) / 4.0),
    ]:
        all_pred, rec_refs = [], []
        for sk in ("fit_records", "gate_records", "test_records", "real_records"):
            for r in cache[sk]:
                all_pred.append(spec_fn(r))
                rec_refs.append((r, len(r["smiles"])))
        pred_g, pred_t = v33.encode_spectra_p2g(p2g, np.vstack(all_pred), device, amp_dtype)
        off = 0
        for idx_r, (r, nc) in enumerate(rec_refs):
            zm_g = np.stack([mol_embs[s][0].astype(np.float32) for s in r["smiles"]])
            zm_t = np.stack([mol_embs[s][1].astype(np.float32) for s in r["smiles"]])
            og, om, oc = v33.compute_p2g_sim_matrix(obs_g[idx_r : idx_r + 1], obs_t[idx_r : idx_r + 1], zm_g, zm_t, sg, sm)
            pg, pm, pc = v33.compute_p2g_sim_matrix(pred_g[off : off + nc], pred_t[off : off + nc], zm_g, zm_t, sg, sm)
            off += nc
            r[f"p2g_raw_{mkey}"] = oc[0].astype(np.float32)
            r[f"p2g_debias_{mkey}"] = (oc[0] - pc.mean(axis=0)).astype(np.float32)
            r[f"p2g_debias_g_{mkey}"] = (og[0] - pg.mean(axis=0)).astype(np.float32)
            r[f"p2g_debias_m_{mkey}"] = (om[0] - pm.mean(axis=0)).astype(np.float32)
            r[f"p2g_self_gap_{mkey}"] = (oc[0] - np.diag(pc)).astype(np.float32)

    print("\n=== [B] Aligned Bias-Corrected Peak2Graph-LI v3 Pairwise BT on Double-Unseen 400 ===", flush=True)
    scorer_res = {}
    for mkey in ("v7_single", "triple_v127", "quad_v1237"):
        for all_f in (False, True):
            label = f"v7.3 {mkey} ({'ALL-F' if all_f else 'same-F'})"
            fp = [build_v7_pairwise_features(r, scale_v7, mkey, allow_all_formulas=all_f) for r in cache["fit_records"]]
            gp = [build_v7_pairwise_features(r, scale_v7, mkey, allow_all_formulas=all_f) for r in cache["gate_records"]]
            tp = [build_v7_pairwise_features(r, scale_v7, mkey, allow_all_formulas=all_f) for r in cache["test_records"]]
            rp = [build_v7_pairwise_features(r, scale_v7, mkey, allow_all_formulas=all_f) for r in cache["real_records"]]
            res = v33.tune_and_eval_v33(label, fp, gp, tp, rp, ridge=0.25)
            scorer_res[label] = res
            r_str = " | ".join(f"{x['name']}:{'#1' if x['selected_exact'] else 'MISS'}(m={x['margin']})" for x in res["real_gcms"])
            print(
                f"  [{label:26s}] Base={res['baseline_hits']}/400 ({res['baseline_exact_top1']*100:5.2f}%) -> "
                f"{res['reranked_hits']:3d}/400 ({res['reranked_exact_top1']*100:5.2f}%, {res['delta_pt']:+5.2f}pt, +{res['gains']}/-{res['losses']}) "
                f"| InPool@1={res['in_pool_top1']*100:5.2f}% | Real: {r_str}",
                flush=True,
            )

    out_report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "real_gcms_v7_forward": real_diag,
        "pure_forward": pure_res,
        "aligned_p2g_pairwise_bt": scorer_res,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved SR-MGT v7 Double-Unseen evaluation to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
