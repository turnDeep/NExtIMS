r"""
Step D-1.5 Standalone Error Audit (ZERO blends, ~30s on Colab L4 using existing cached shards):
  1. Train-500 vs Unseen-300 generalization gap for Step D-1 (`118k` params at 10k scale)
  2. Exact `Real_d9_THCO` vs `Ref_d8_THCO` absolute peak intensities (356, 314, 297, 43, etc.)
  3. Standalone root-cause breakdown of the `Dual won, QET D-1 missed` cases on `Double-Unseen 400`:
       - DAG coverage / Base-Peak & Top-3 peak missing rate
       - Same-formula vs Diff-formula band-wise WCos error (low / mid / high / M+•)
       - Molecular weight & ring-count stratification (identifies where Depth-3 vs kinetics vs E_theta dominates)
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--shard-dir", type=str, required=True)
    ap.add_argument("--du400-shard-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--stepd1-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (str(work_dir), str(work_dir / "inverse_ms")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import colab_productgraph_cascade_v3 as v3
    import colab_phase25_scaled_dag_and_train as fast
    import stepc3_diag_and_ab as s3
    import colab_stepd01_blend_and_phys_ds as sd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    print(f"=== [Step D-1.5 Standalone Error Audit (ZERO Blends) on {device}] ===", flush=True)

    # 1. Load DU400 shards
    pack = pickle.load(open(args.eval_pack, "rb"))
    du400 = pack["du400"]
    uid_recs, uid_masses, uid_m0, uid_nrings = {}, {}, {}, {}
    for sf in sorted(Path(args.du400_shard_dir).glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for k, d in part.items():
            uid = d["id"]
            if uid in uid_recs or not d.get("dag_edges"):
                continue
            rec = sd.enrich_cpu_record_d1(fast.prepare_cpu_dag_record(d, v3), d)
            uid_recs[uid] = rec
            uid_masses[uid] = set(int(nd["mass"]) for nd in d["nodes"])
            uid_m0[uid] = int(d["m0_mass"])
            m = Chem.MolFromSmiles(d.get("smi", ""))
            uid_nrings[uid] = int(m.GetRingInfo().NumRings()) if m is not None else 0
        del part; gc.collect()
    uids_ordered = sorted(uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    rc_dim = int(next(r["edges_by_depth"][0]["rc_emb"].shape[1] for r in uid_recs.values() if r["edges_by_depth"][0] is not None))

    mdl = sd.StepD1PhysDeltaSMasterEq(n_grid=32, rc_dim=rc_dim).to(device)
    mdl.load_state_dict(torch.load(args.stepd1_ckpt, map_location=device, weights_only=True), strict=True)
    mdl.eval()

    # 2. Load Val300, Blind50, Ref_d8_THCO, and first 500 Train mols for Train-vs-Val gap
    tr500_recs, va_recs, be_recs, d8_rec = [], [], [], None
    seen = set()
    for sf in sorted(Path(args.shard_dir).glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for k, d in part.items():
            if k in seen or not d.get("dag_edges"):
                continue
            seen.add(k)
            sp = d["split"]
            if sp == "train" and len(tr500_recs) < 500:
                tr500_recs.append(sd.enrich_cpu_record_d1(fast.prepare_cpu_dag_record(d, v3), d))
            elif sp == "val300":
                va_recs.append(sd.enrich_cpu_record_d1(fast.prepare_cpu_dag_record(d, v3), d))
            elif sp == "bench50":
                be_recs.append(sd.enrich_cpu_record_d1(fast.prepare_cpu_dag_record(d, v3), d))
            elif k == "ref_d8:Ref_d8_THCO":
                d8_rec = sd.enrich_cpu_record_d1(fast.prepare_cpu_dag_record(d, v3), d)
        del part; gc.collect()

    @torch.no_grad()
    def eval_split(recs):
        raws, wcs = [], []
        bp = 0
        for st in range(0, len(recs), 128):
            bt = sd.collate_super_dag_d1(recs[st : st + 128], fast, device)
            pr = mdl.forward_super_dag(bt)[0]
            raws.append(s3.batch_rawcos(pr, bt["obs"]).cpu().numpy())
            wcs.append(s3.batch_wcos(pr, bt["obs"], mz_t).cpu().numpy())
            bp += int((pr.argmax(dim=1) == bt["obs"].argmax(dim=1)).sum().item())
        raws = np.concatenate(raws); wcs = np.concatenate(wcs)
        return {
            "n": len(recs),
            "raw_mean": round(float(raws.mean()), 4), "raw_med": round(float(np.median(raws)), 4),
            "wcos_mean": round(float(wcs.mean()), 4), "bp_hit": bp, "bp_pct": round(100.0 * bp / len(recs), 2),
        }

    tr_stat = eval_split(tr500_recs)
    va_stat = eval_split(va_recs)
    be_stat = eval_split(be_recs)
    print(f"  [Gap] Train500: {tr_stat} | Unseen300: {va_stat} | Blind50: {be_stat}", flush=True)

    # 3. Exact Real_d9_THCO vs Ref_d8_THCO absolute intensities
    d9_rec = next(r for r in be_recs if r["id"] == "Real_d9_THCO")
    with torch.no_grad():
        p_d9 = mdl.forward_super_dag(sd.collate_super_dag_d1([d9_rec], fast, device))[0][0].cpu().numpy() * 100.0
        p_d8 = mdl.forward_super_dag(sd.collate_super_dag_d1([d8_rec], fast, device))[0][0].cpu().numpy() * 100.0
    o_d9 = d9_rec["obs"] * 100.0
    peaks_check = [356, 314, 313, 299, 298, 297, 296, 281, 243, 231, 57, 43]
    d9_d8_tbl = []
    for mz in peaks_check:
        d9_d8_tbl.append({
            "mz": mz, "obs_d9": round(float(o_d9[mz - 1]), 1),
            "pred_d9": round(float(p_d9[mz - 1]), 2), "pred_d8": round(float(p_d8[mz - 1]), 2),
        })
    print("  [d9 vs d8 Absolute Peaks]", d9_d8_tbl, flush=True)

    # 4. Predict DU400 standalone and audit Dual-won / QET-missed cases
    p_d1 = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 128):
            cu = uids_ordered[st : st + 128]
            bt = sd.collate_super_dag_d1([uid_recs[u] for u in cu], fast, device)
            p_d1[st : st + len(cu)] = mdl.forward_super_dag(bt)[0].cpu().numpy()

    m_axis = s3.M_AXIS_NP
    miss_recs = []
    for r in du400:
        obs = r["obs_f16"].astype(np.float32)
        if obs.max() > 0:
            obs = obs / obs.max()
        cands = r["cands"]
        truth_idx = next((ci for ci, c in enumerate(cands) if c["ik14"] == r["truth_ik"]), -1)
        if truth_idx < 0:
            continue
        Pd = np.zeros((len(cands), 1000), dtype=np.float32)
        dual_sc = np.array([float(c["dual_wcos"]) for c in cands], dtype=np.float32)
        for ci, c in enumerate(cands):
            if c["uid"] in uid_to_pos:
                Pd[ci] = p_d1[uid_to_pos[c["uid"]]]
        qet_sc = s3.score_pool_variance_weighted(Pd, obs, m_axis)["s_wcos"]
        dual_win = int(np.argmax(dual_sc)) == truth_idx
        qet_win_idx = int(np.argmax(qet_sc))
        qet_win = qet_win_idx == truth_idx
        if dual_win and not qet_win:
            tc = cands[truth_idx]
            wc = cands[qet_win_idx]
            t_uid, w_uid = tc["uid"], wc["uid"]
            t_ms = uid_masses.get(t_uid, set())
            w_ms = uid_masses.get(w_uid, set())
            t_m0 = uid_m0.get(t_uid, 200)
            same_f = (tc.get("formula", "") == wc.get("formula", ""))
            # Top-1 and Top-3 observed peaks
            top3_mzs = [int(i + 1) for i in np.argsort(-obs)[:3] if obs[i] > 0.05]
            bp_mz = top3_mzs[0] if top3_mzs else 0
            bp_in_t = (bp_mz in t_ms) or ((bp_mz - 1) in t_ms)
            top3_miss_t = sum(1 for mm in top3_mzs if (mm not in t_ms and (mm - 1) not in t_ms))
            # TIC coverage
            tot_obs = float(obs.sum()) + 1e-8
            t_tic = float(sum(obs[mm - 1] for mm in t_ms if 1 <= mm <= 1000)) / tot_obs
            w_tic = float(sum(obs[mm - 1] for mm in w_ms if 1 <= mm <= 1000)) / tot_obs
            # Band-wise weighted cosine contribution gap (winner - truth)
            ow = np.sqrt(np.maximum(obs, 0.0)) * m_axis
            ow = ow / (np.linalg.norm(ow) + 1e-8)
            ptw = np.sqrt(np.maximum(Pd[truth_idx], 0.0)) * m_axis
            ptw = ptw / (np.linalg.norm(ptw) + 1e-8)
            pww = np.sqrt(np.maximum(Pd[qet_win_idx], 0.0)) * m_axis
            pww = pww / (np.linalg.norm(pww) + 1e-8)
            diff_c = ow * (pww - ptw)
            low_m = m_axis < 0.45 * t_m0
            mid_m = (m_axis >= 0.45 * t_m0) & (m_axis < 0.85 * t_m0)
            hi_m = (m_axis >= 0.85 * t_m0) & (m_axis <= 1.05 * t_m0)
            # Rank of truth in QET
            t_rank = int((qet_sc > qet_sc[truth_idx]).sum()) + 1
            miss_recs.append({
                "same_formula": same_f, "t_m0": t_m0, "t_nrings": uid_nrings.get(t_uid, 0),
                "t_rank": t_rank, "gap_total": float(qet_sc[qet_win_idx] - qet_sc[truth_idx]),
                "bp_missing_in_t_dag": not bp_in_t, "top3_any_missing_t": top3_miss_t > 0,
                "t_tic": t_tic, "w_tic": w_tic, "tic_t_worse_by_5pct": (w_tic - t_tic) > 0.05,
                "gap_low": float(diff_c[low_m].sum()), "gap_mid": float(diff_c[mid_m].sum()), "gap_hi": float(diff_c[hi_m].sum()),
            })

    def _agg(sub):
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "truth_in_qet_top3_pct": round(100.0 * np.mean([x["t_rank"] <= 3 for x in sub]), 1),
            "truth_in_qet_top5_pct": round(100.0 * np.mean([x["t_rank"] <= 5 for x in sub]), 1),
            "bp_missing_in_truth_dag_pct": round(100.0 * np.mean([x["bp_missing_in_t_dag"] for x in sub]), 1),
            "top3_any_missing_in_truth_dag_pct": round(100.0 * np.mean([x["top3_any_missing_t"] for x in sub]), 1),
            "tic_truth_worse_5pct_rate": round(100.0 * np.mean([x["tic_t_worse_by_5pct"] for x in sub]), 1),
            "mean_t_tic": round(float(np.mean([x["t_tic"] for x in sub])), 4),
            "mean_w_tic": round(float(np.mean([x["w_tic"] for x in sub])), 4),
            "mean_gap_total": round(float(np.mean([x["gap_total"] for x in sub])), 4),
            "mean_gap_low": round(float(np.mean([x["gap_low"] for x in sub])), 4),
            "mean_gap_mid": round(float(np.mean([x["gap_mid"] for x in sub])), 4),
            "mean_gap_hi": round(float(np.mean([x["gap_hi"] for x in sub])), 4),
            "mw_ge_250_pct": round(100.0 * np.mean([x["t_m0"] >= 250 for x in sub]), 1),
            "polycyclic_ge2_rings_pct": round(100.0 * np.mean([x["t_nrings"] >= 2 for x in sub]), 1),
        }

    audit = {
        "train500_vs_val300_gap": {"train500": tr_stat, "unseen300": va_stat, "blind50": be_stat},
        "d9_vs_d8_absolute_table": d9_d8_tbl,
        "dual_won_qet_missed_audit": {
            "all": _agg(miss_recs),
            "same_formula": _agg([x for x in miss_recs if x["same_formula"]]),
            "diff_formula": _agg([x for x in miss_recs if not x["same_formula"]]),
        },
        "wall_sec": round(time.time() - t0, 1),
    }
    print("\n=== [DU400 Dual-Won / QET-D1-Missed Standalone Audit] ===", flush=True)
    print(json.dumps(audit["dual_won_qet_missed_audit"], indent=2), flush=True)
    out_p = out_dir / "stepd15_audit_report.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"\n=== Saved {out_p} in {audit['wall_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
