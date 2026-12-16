"""
Evaluate SR-MGT v3 (Cascade + Isomer-Diff + Peak-Ratio) on:
  1. Cached Double-Unseen 400 candidate pools (v31_pools_cache.pkl)
  2. Real Shimadzu GC-MS targets (delta9-THCO & HHCH)

Zero test leak:
  - Error scale calibrated on Val held-out molecules (disjoint from fit/gate/test)
  - Pairwise reranker (rank_v31) fitted on fit_records (200)
  - Switch gate tuned on gate_records (150)
  - Final Exact@1 reported strictly on Double-Unseen test_records (400) + real_records (2)
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import rank_v31
from train_srmgt_v3 import SRMGTForwardV3, SRMGTv3DataStore, predict_smiles_v3, csr_to_dense_batch


def composite_score(obs: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return rank_v31.views(obs, pred) @ np.array([0.35, 0.35, 0.30])


def eval_pure(records: List[dict], get_score_fn) -> dict:
    hits = 0
    in_pool = 0
    ranks = []
    for r in records:
        ids = r["ids"]
        tik = r["truth_ik"]
        sc = get_score_fn(r)
        order = np.argsort(-sc, kind="stable")
        if tik in ids:
            in_pool += 1
            rk = int(np.where(order == ids.index(tik))[0][0]) + 1
            ranks.append(rk)
            if rk == 1:
                hits += 1
    n = len(records)
    return {
        "n": n,
        "in_pool": in_pool,
        "hits": hits,
        "exact_top1": round(hits / max(n, 1), 6),
        "in_pool_top1": round(hits / max(in_pool, 1), 6),
        "top3": round(sum(1 for rk in ranks if rk <= 3) / max(n, 1), 6),
        "top5": round(sum(1 for rk in ranks if rk <= 5) / max(n, 1), 6),
    }


def eval_real_pure(real_records: List[dict], get_score_fn) -> List[dict]:
    out = []
    for r in real_records:
        ids = r["ids"]
        tik = r["truth_ik"]
        sc = get_score_fn(r)
        order = np.argsort(-sc, kind="stable")
        rk = int(np.where(order == ids.index(tik))[0][0]) + 1 if tik in ids else -1
        out.append({
            "name": r.get("name", tik),
            "truth_ik": tik,
            "rank": rk,
            "top1_score": round(float(sc[order[0]]), 5),
            "truth_score": round(float(sc[ids.index(tik)]), 5) if tik in ids else 0.0,
        })
    return out


def run_rank_v31_mode(
    name: str,
    fit_recs: List[dict],
    gate_recs: List[dict],
    test_recs: List[dict],
    real_recs: List[dict],
    scale: np.ndarray,
    get_p1_p2_fn,
    floor: Optional[float] = None,
) -> dict:
    def make_pools(recs):
        pools, truths = [], []
        for r in recs:
            p1, p2, base_sc = get_p1_p2_fn(r)
            pool = rank_v31.prepare(
                r["ids"], r["formulas"], r["obs"], p1, scale,
                p2=p2, neural=r["neural"], floor=floor, k=10, same_formula=True,
                base_scores=base_sc,
            )
            pools.append(pool)
            truths.append(r["truth_ik"])
        return pools, truths

    fit_rows = list(zip(*make_pools(fit_recs)))
    gate_rows = list(zip(*make_pools(gate_recs)))
    test_rows = list(zip(*make_pools(test_recs)))
    real_pools, real_truths = make_pools(real_recs)

    ranker = rank_v31.fit(fit_rows)
    ranker = rank_v31.tune_gate(gate_rows, ranker)
    ev = rank_v31.evaluate(test_rows, ranker)

    real_out = []
    tau = ranker["threshold"]
    for r, pool, tik in zip(real_recs, real_pools, real_truths):
        res = rank_v31.decide(pool, ranker)
        real_out.append({
            "name": r.get("name", tik),
            "truth_ik": tik,
            "baseline_exact": (res["baseline"] == tik),
            "selected_exact": (res["winner"] == tik),
            "switched": bool(res["swapped"]),
            "margin": round(float(res["margin"]), 4),
            "tau": round(float(tau), 4) if tau is not None else None,
        })

    n = ev["n"]
    return {
        "mode": name,
        "floor": floor,
        "tau": round(float(tau), 4) if tau is not None else None,
        "baseline_hits": ev["base_hits"],
        "baseline_exact_top1": round(ev["base_hits"] / max(n, 1), 6),
        "reranked_hits": ev["hits"],
        "reranked_exact_top1": round(ev["hits"] / max(n, 1), 6),
        "delta_hits": ev["hits"] - ev["base_hits"],
        "delta_pt": round((ev["hits"] - ev["base_hits"]) / max(n, 1) * 100.0, 2),
        "gains": ev["gains"],
        "losses": ev["losses"],
        "switches": ev["swaps"],
        "real_gcms": real_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--v3-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\srmgt_v3_best.pt")
    parser.add_argument("--pools-cache", type=str, default=r"D:\NExtIMS_scale\exp_nextims_v31\v31_pools_cache.pkl")
    parser.add_argument("--out-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\srmgt_v3_double_unseen_eval.json")
    parser.add_argument("--reuse-cache", action="store_true", help="Load already-augmented out-cache with p3")
    args = parser.parse_args()

    t0 = time.time()
    if args.reuse_cache and Path(args.out_cache).exists():
        print(f"=== [Eval SR-MGT v3 on Double-Unseen 400 + Real GC-MS] (reusing {args.out_cache}) ===", flush=True)
        with open(args.out_cache, "rb") as f:
            cache = pickle.load(f)
        scale_v3 = cache["scale_v3"]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

        print(f"=== [Eval SR-MGT v3 on Double-Unseen 400 + Real GC-MS] ({device}) ===", flush=True)
        with open(args.pools_cache, "rb") as f:
            cache = pickle.load(f)

        model = SRMGTForwardV3().to(device)
        model.load_state_dict(torch.load(args.v3_ckpt, map_location=device, weights_only=True))
        model.eval()

        # 1. Predict p3 for all unique candidate SMILES in the cached pools
        all_smiles = set()
        for split_k in ("fit_records", "gate_records", "test_records", "real_records"):
            for r in cache[split_k]:
                all_smiles.update(r["smiles"])
        all_smiles_list = sorted(all_smiles)
        print(f"  Scoring {len(all_smiles_list):,} unique candidate SMILES with SR-MGT v3...", flush=True)
        t_pred = time.time()
        smi_to_p3 = predict_smiles_v3(model, all_smiles_list, device, amp_dtype)
        print(f"  Predicted {len(smi_to_p3):,}/{len(all_smiles_list):,} SMILES in {time.time()-t_pred:.1f}s", flush=True)

        # Attach p3 to every record (fallback to p1 if RDKit ever fails, though all cached SMILES are valid)
        for split_k in ("fit_records", "gate_records", "test_records", "real_records"):
            for r in cache[split_k]:
                p3_list = []
                for idx_c, smi in enumerate(r["smiles"]):
                    pr = smi_to_p3.get(smi)
                    if pr is None or float(pr.max()) <= 0:
                        pr = r["p1"][idx_c]
                    p3_list.append(pr.astype(np.float32))
                r["p3"] = np.vstack(p3_list)

        # 2. Calibrate SR-MGT v3 error scale on 1,000 held-out NIST17 Validation molecules (0% test leak!)
        root = Path(args.data_root)
        store = SRMGTv3DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
        splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
        sp = np.load(root / "cache_full" / "spectra.npz")
        indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
        va_idx = np.where((splits == "validation") & (store.mol_valid > 0))[0][:1000]

        cal_examples_v3 = []
        with torch.no_grad():
            for st in range(0, len(va_idx), 128):
                mids = va_idx[st : st + 128]
                batch = store.make_batch(mids, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pr = model(*batch).float().cpu().numpy()
                obs_b = csr_to_dense_batch(indptr, mz, intensity, mids)
                for bi in range(len(mids)):
                    if obs_b[bi].max() > 0 and pr[bi].max() > 0:
                        cal_examples_v3.append((obs_b[bi], pr[bi], None))
        scale_v3 = rank_v31.fit_error_scale(cal_examples_v3)
        cache["scale_v3"] = scale_v3

        Path(args.out_cache).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_cache, "wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved augmented cache with p3 to {args.out_cache}", flush=True)

    fit_r = cache["fit_records"]
    gate_r = cache["gate_records"]
    test_r = cache["test_records"]
    real_r = cache["real_records"]

    # 3. Pure forward scoring comparisons (ZERO reranker!)
    pure_modes = {
        "Pure SR-MGT v1": lambda r: composite_score(r["obs"], r["p1"]),
        "Pure SR-MGT v2": lambda r: composite_score(r["obs"], r["p2"]),
        "Pure SR-MGT v3 (Single!)": lambda r: composite_score(r["obs"], r["p3"]),
        "Pure Dual v1+v2": lambda r: 0.5 * composite_score(r["obs"], r["p1"]) + 0.5 * composite_score(r["obs"], r["p2"]),
        "Pure Dual v1+v3": lambda r: 0.5 * composite_score(r["obs"], r["p1"]) + 0.5 * composite_score(r["obs"], r["p3"]),
        "Pure Dual v2+v3": lambda r: 0.5 * composite_score(r["obs"], r["p2"]) + 0.5 * composite_score(r["obs"], r["p3"]),
        "Pure Triple v1+v2+v3": lambda r: (composite_score(r["obs"], r["p1"]) + composite_score(r["obs"], r["p2"]) + composite_score(r["obs"], r["p3"])) / 3.0,
    }
    pure_results = {}
    print("\n=== [A] Pure Forward Scoring on Double-Unseen 400 (Zero Reranker) ===", flush=True)
    for mname, fn in pure_modes.items():
        res = eval_pure(test_r, fn)
        r_real = eval_real_pure(real_r, fn)
        res["real_gcms"] = r_real
        pure_results[mname] = res
        r_str = " | ".join(f"{x['name']}#{x['rank']}" for x in r_real)
        print(f"  {mname:26s} | Exact@1={res['hits']:3d}/400 ({res['exact_top1']*100:5.2f}%) | InPool@1={res['in_pool_top1']*100:5.2f}% | Top3={res['top3']*100:5.2f}% | Real: {r_str}", flush=True)

    # 4. Pairwise reranker (rank_v31, noFloor) comparisons
    scale_dual = cache["scale_dual"]
    rerank_specs = [
        ("v31 Dual v1+v2 (baseline)", scale_dual, lambda r: (r["p1"], r["p2"], None)),
        ("v31 Single SR-MGT v3", scale_v3, lambda r: (r["p3"], None, None)),
        ("v31 Dual v1+v3", scale_v3, lambda r: (r["p3"], r["p1"], None)),
        ("v31 Dual v2+v3", scale_v3, lambda r: (r["p3"], r["p2"], None)),
        (
            "v31 Triple v1+v2+v3",
            scale_v3,
            lambda r: (
                r["p3"],
                0.5 * r["p1"] + 0.5 * r["p2"],
                (composite_score(r["obs"], r["p1"]) + composite_score(r["obs"], r["p2"]) + composite_score(r["obs"], r["p3"])) / 3.0,
            ),
        ),
    ]
    rerank_results = {}
    print("\n=== [B] Pairwise Reranker (rank_v31, noFloor) on Double-Unseen 400 ===", flush=True)
    for mname, sc_vec, fn in rerank_specs:
        rr = run_rank_v31_mode(mname, fit_r, gate_r, test_r, real_r, sc_vec, fn, floor=None)
        rerank_results[mname] = rr
        r_str = " | ".join(f"{x['name']}:{'#1' if x['selected_exact'] else 'MISS'}(base={'#1' if x['baseline_exact'] else 'MISS'})" for x in rr["real_gcms"])
        print(f"  {mname:26s} | Base={rr['baseline_exact_top1']*100:5.2f}% -> Rerank={rr['reranked_hits']:3d}/400 ({rr['reranked_exact_top1']*100:5.2f}%, {rr['delta_pt']:+5.2f}pt, +{rr['gains']}/-{rr['losses']}) | Real: {r_str}", flush=True)

    report = {
        "v3_ckpt": str(args.v3_ckpt),
        "elapsed_sec": round(time.time() - t0, 1),
        "pure_forward": pure_results,
        "rank_v31_nofloor": rerank_results,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full evaluation report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
