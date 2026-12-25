r"""
15-Second Exact Same-Denominator `v1` vs `v2_D0RO_SelD3` Audit on `Double-Unseen 400` (`n=250` in-pool queries):
  1. `v1` vs `v2` exact `truth_bp_missing_pct` & `truth_top3_any_missing_pct` on the SAME `n=250` denominator!
  2. `max_nodes=260` truncation check on the remaining `v2` Top-3 misses (separates `max_nodes` cap vs `E_theta` pruning).
  3. Same-Formula Decoy Dilution Check: `Truth TIC` vs `Same-Formula Decoy TIC` (`Truth - Same-Formula Decoy` gap in `v1` vs `v2`)!
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np


def load_v1_masses(v1_dir: Path):
    uid_m, uid_n = {}, {}
    for sf in sorted(v1_dir.glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for d in part.values():
            uid = d["id"]
            if uid not in uid_m and d.get("nodes"):
                uid_m[uid] = set(int(nd["mass"]) for nd in d["nodes"])
                uid_n[uid] = len(d["nodes"])
        del part; gc.collect()
    return uid_m, uid_n


def load_v2_masses(v2_dir: Path):
    uid_m, uid_n = {}, {}
    for tf in sorted(v2_dir.glob("shard_*_topo.pkl")):
        part = pickle.load(open(tf, "rb"))
        for td in part.values():
            if td.get("split") == "du400" and td.get("nodes"):
                uid = td["id"]
                uid_m[uid] = set(int(nd["mass"]) for nd in td["nodes"])
                uid_n[uid] = len(td["nodes"])
        del part; gc.collect()
    return uid_m, uid_n


def eval_schema_on_du400(du400: list, uid_m: dict, uid_n: dict, max_nodes_cap: int = 260) -> dict:
    bp_miss, top3_miss, hit_cap_all, hit_cap_on_t3miss = [], [], [], []
    t_tics, all_d_tics, sf_d_tics, df_d_tics = [], [], [], []
    sf_gaps, all_gaps = [], []
    n_nodes_t = []

    for r in du400:
        obs = r["obs_f16"].astype(np.float32)
        if obs.max() > 0:
            obs = obs / obs.max()
        tot_o = float(obs.sum()) + 1e-8
        top3 = [int(i + 1) for i in np.argsort(-obs)[:3] if obs[i] > 0.05]
        bp_mz = top3[0] if top3 else 0
        cands = r["cands"]
        t_idx = next((ci for ci, c in enumerate(cands) if c["ik14"] == r["truth_ik"]), -1)
        if t_idx < 0:
            continue
        tc = cands[t_idx]
        t_uid = tc["uid"]
        t_form = tc.get("formula", "")
        tms = uid_m.get(t_uid, set())
        tn = uid_n.get(t_uid, 0)
        n_nodes_t.append(tn)
        t_tic = float(sum(obs[m - 1] for m in tms if 1 <= m <= 1000)) / tot_o
        t_tics.append(t_tic)
        is_bp_m = 0 if (bp_mz in tms or (bp_mz - 1) in tms) else 1
        is_t3_m = 1 if any((mm not in tms and (mm - 1) not in tms) for mm in top3) else 0
        bp_miss.append(is_bp_m)
        top3_miss.append(is_t3_m)
        is_cap = 1 if tn >= max_nodes_cap else 0
        hit_cap_all.append(is_cap)
        if is_t3_m:
            hit_cap_on_t3miss.append(is_cap)

        ad, sfd, dfd = [], [], []
        for ci, c in enumerate(cands):
            if ci == t_idx:
                continue
            dms = uid_m.get(c["uid"], set())
            if not dms:
                continue
            dtic = float(sum(obs[m - 1] for m in dms if 1 <= m <= 1000)) / tot_o
            ad.append(dtic)
            if c.get("formula", "") == t_form:
                sfd.append(dtic)
            else:
                dfd.append(dtic)
        if ad:
            all_d_tics.append(float(np.mean(ad)))
            all_gaps.append(t_tic - float(np.mean(ad)))
        if sfd:
            sf_d_tics.append(float(np.mean(sfd)))
            sf_gaps.append(t_tic - float(np.mean(sfd)))
        if dfd:
            df_d_tics.append(float(np.mean(dfd)))

    return {
        "n_in_pool": len(t_tics),
        "mean_truth_nodes": round(float(np.mean(n_nodes_t)), 1),
        "p90_truth_nodes": round(float(np.percentile(n_nodes_t, 90)), 1),
        "hit_max_nodes_cap_pct": round(100.0 * float(np.mean(hit_cap_all)), 2),
        "hit_max_nodes_cap_on_top3_miss_pct": round(100.0 * float(np.mean(hit_cap_on_t3miss)), 2) if hit_cap_on_t3miss else 0.0,
        "truth_bp_missing_pct": round(100.0 * float(np.mean(bp_miss)), 2),
        "truth_top3_any_missing_pct": round(100.0 * float(np.mean(top3_miss)), 2),
        "mean_truth_tic": round(float(np.mean(t_tics)), 4),
        "mean_all_decoy_tic": round(float(np.mean(all_d_tics)), 4),
        "truth_minus_all_decoy_tic": round(float(np.mean(all_gaps)), 4),
        "n_with_same_formula_decoys": len(sf_gaps),
        "mean_same_formula_decoy_tic": round(float(np.mean(sf_d_tics)), 4) if sf_d_tics else 0.0,
        "truth_minus_same_formula_decoy_tic": round(float(np.mean(sf_gaps)), 4) if sf_gaps else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-dir", type=str, required=True)
    ap.add_argument("--v2-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    t0 = time.time()
    du400 = pickle.load(open(args.eval_pack, "rb"))["du400"]
    v1_m, v1_n = load_v1_masses(Path(args.v1_dir))
    v2_m, v2_n = load_v2_masses(Path(args.v2_dir))
    r1 = eval_schema_on_du400(du400, v1_m, v1_n, max_nodes_cap=260)
    r2 = eval_schema_on_du400(du400, v2_m, v2_n, max_nodes_cap=260)
    out = {"v1_du400_n250": r1, "v2_du400_n250": r2, "wall_sec": round(time.time() - t0, 1)}
    print(json.dumps(out, indent=2), flush=True)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
