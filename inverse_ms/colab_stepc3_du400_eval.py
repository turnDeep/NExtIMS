r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Step C-3 (Double-Unseen 400 + Real 2 Head-to-Head Benchmark!):
  Part 1: Builds reusable atomic-shard DAG cache (`du400_dag_shards/shard_XXX.pkl`, ~6,060 unique SMILES)
          for Double-Unseen 400 (Top-15 Dual SR-MGT pool, PoolRecall@15 = 250/400 = 62.50%) + Real 2 (ALL 70 cands)!
          Once cached, EVERY future model re-evaluates DU400 + Real2 in ~15 seconds (`--skip-dag-build`)!
  Part 2: Runs ALL 4 User-Requested Diagnostic Checks on Step B / Step C-1 / Step C-2 checkpoints:
    1. Exact `PoolRecall@15` upfront.
    2. 4 Leak-Free Comparisons:
       - `QET-ME` Standalone (`RawCos`, `WCos`, `50:50`)
       - Fixed Equal-Weight Blend (`zscore(Dual_SRMGT_WCos) + zscore(QET_ME_5050)` & `zscore(Stage2b_Neural) + zscore(QET_ME_5050)`)
       - Reference Oracle Blend Upper Bound (explicitly marked `[Oracle Reference]`)
       - Exact Win/Loss counts vs `Dual SR-MGT WCos` & `Stage2b_Neural` + `Real_d9_THCO` / `Real_HHCH` pool ranks!
    3. Automatic Error-Type Breakdown for QET-ME misses (same-formula positional isomer, diff-formula,
       low-mass <0.45M unenumerated peak, DAG TIC coverage deficit).
    4. Orthogonality / Spearman Rank Correlation + Exclusive Win Counts (`QET wins where SR-MGT missed`!).
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-6 else 1.0)


def score_candidates_against_obs(preds: np.ndarray, obs: np.ndarray, mz_w: np.ndarray):
    """preds: (K, 1000), obs: (1000,) -> returns raw_cos (K,), wcos (K,), comb50 (K,)."""
    on = float(np.linalg.norm(obs)) + 1e-8
    raw = (preds @ obs) / (np.linalg.norm(preds, axis=1) * on + 1e-8)
    wo = np.sqrt(mz_w * np.maximum(obs, 0.0) + 1e-8)
    won = float(np.linalg.norm(wo)) + 1e-8
    wp = np.sqrt(mz_w[None, :] * np.maximum(preds, 0.0) + 1e-8)
    wc = (wp @ wo) / (np.linalg.norm(wp, axis=1) * won + 1e-8)
    return raw, wc, 0.50 * raw + 0.50 * wc


def compute_tic_cov(dag_masses: set, obs: np.ndarray) -> float:
    tot = float(obs.sum())
    if tot <= 1e-8:
        return 0.0
    cov = 0.0
    for m in dag_masses:
        for dm in (0, 1, 2):
            idx = m - 1 + dm
            if 0 <= idx < 1000:
                cov += float(obs[idx])
    return min(1.0, cov / tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--l1-ckpt", type=str, required=True)
    ap.add_argument("--stepb-ckpt", type=str, required=True)
    ap.add_argument("--stepc1-ckpt", type=str, required=True)
    ap.add_argument("--stepc2-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(2, min(6, (os.cpu_count() or 4))))
    ap.add_argument("--skip-dag-build", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (str(work_dir), str(work_dir / "inverse_ms")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import colab_zerobuild_layer1_species_thermonet as zb
    import colab_productgraph_cascade_v3 as v3
    import colab_phase25_scaled_dag_and_train as fast
    import colab_stepc12_phase3_residual_contrast as sc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Step C-3: Double-Unseen 400 + Real 2 Head-to-Head Benchmark ({device}, workers={args.workers})] ===", flush=True)

    pack = pickle.load(open(args.eval_pack, "rb"))
    du400 = pack["du400"]
    real2 = pack["real2"]
    uniq_smis = pack["unique_smiles"]
    print(f"  Loaded eval pack: DU400={len(du400)} | Real2={len(real2)} | Unique SMILES={len(uniq_smis):,}", flush=True)

    # ==================================================================================
    # PART 1: STREAMING LOW-RAM ATOMIC SHARD DAG BUILD FOR ~6,060 UNIQUE CANDIDATES
    # ==================================================================================
    shard_dir = out_dir / "du400_dag_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    done_uids = set()
    valid_shards = []
    for sf in sorted(shard_dir.glob("shard_*.pkl")):
        try:
            part = pickle.load(open(sf, "rb"))
            done_uids.update(part.keys())
            valid_shards.append(sf)
            del part
        except Exception as e:
            print(f"  [WARN] Ignoring corrupted shard {sf.name}: {e}", flush=True)
    gc.collect()
    if done_uids:
        print(f"  Resumed {len(done_uids):,} cached candidate DAGs across {len(valid_shards)} shards.", flush=True)

    if not args.skip_dag_build:
        dummy_obs = np.zeros(1000, dtype=np.float16)
        todo = [(f"du:{u['uid']}", {"id": u["uid"], "smi": u["smi"], "obs_f16": dummy_obs}) for u in uniq_smis if f"du:{u['uid']}" not in done_uids]
        print(f"  Building DAGs for {len(todo):,} remaining unique candidates...", flush=True)
        if todo:
            ck = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            dim = int(sd["n_emb.0.weight"].shape[0])
            l1_model = zb.UniversalSpeciesThermoNet(dim=dim).to(device)
            l1_model.load_state_dict(sd); l1_model.eval()

            t_b = time.time()
            done_now, shard_buf, shard_idx = 0, {}, len(valid_shards)
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
                for st in range(0, len(todo), args.chunk_size):
                    chunk = todo[st : st + args.chunk_size]
                    out_chunk = fast.build_dags_chunk_parallel(chunk, l1_model, device, ex)
                    shard_buf.update(out_chunk)
                    done_uids.update(out_chunk.keys())
                    done_now += len(chunk)
                    dt_s = time.time() - t_b
                    print(f"    [DU-DAG] {done_now}/{len(todo)} in {dt_s:.1f}s ({done_now/max(dt_s,0.1):.1f} mol/s) | cached={len(done_uids)}", flush=True)
                    if len(shard_buf) >= args.ckpt_every:
                        tmp_p = shard_dir / f".tmp_shard_{shard_idx:03d}.pkl"
                        fin_p = shard_dir / f"shard_{shard_idx:03d}.pkl"
                        with open(tmp_p, "wb") as f:
                            pickle.dump(shard_buf, f, protocol=4)
                        tmp_p.replace(fin_p)
                        print(f"      -> Saved {fin_p.name} ({len(shard_buf)} mols, {fin_p.stat().st_size/1e6:.1f} MB)", flush=True)
                        shard_buf.clear(); gc.collect(); shard_idx += 1
            if shard_buf:
                tmp_p = shard_dir / f".tmp_shard_{shard_idx:03d}.pkl"
                fin_p = shard_dir / f"shard_{shard_idx:03d}.pkl"
                with open(tmp_p, "wb") as f:
                    pickle.dump(shard_buf, f, protocol=4)
                tmp_p.replace(fin_p)
                print(f"      -> Saved final {fin_p.name} ({len(shard_buf)} mols, {fin_p.stat().st_size/1e6:.1f} MB)", flush=True)
                shard_buf.clear()
            del l1_model, ck, sd
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ==================================================================================
    # PART 2: STREAM COMPACT RECORDS + RUN BATCHED GPU INFERENCE FOR ALL 3 MODELS!
    # ==================================================================================
    print("\n=== [Part 2: Evaluating Step B / Step C-1 / Step C-2 on Double-Unseen 400 + Real 2] ===", flush=True)
    uid_recs: Dict[str, dict] = {}
    uid_masses: Dict[str, set] = {}
    uid_m0: Dict[str, int] = {}
    for sf in sorted(shard_dir.glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for k, d in part.items():
            uid = d["id"]
            if uid in uid_recs or not d.get("dag_edges"):
                continue
            uid_recs[uid] = fast.prepare_cpu_dag_record(d, v3)
            uid_masses[uid] = set(int(nd["mass"]) for nd in d["nodes"])
            uid_m0[uid] = int(d["m0_mass"])
        del part; gc.collect()
    uids_ordered = sorted(uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    rc_dim = int(next(r["edges_by_depth"][0]["rc_emb"].shape[1] for r in uid_recs.values() if r["edges_by_depth"][0] is not None))
    print(f"  Loaded {len(uids_ordered):,}/{len(uniq_smis):,} valid candidate DAGs (rc_dim={rc_dim})", flush=True)

    # Load 3 models: StepB Base, StepC1 Residual, StepC2 Residual+Contrast
    stepb_sd = torch.load(args.stepb_ckpt, map_location="cpu", weights_only=True)
    m_b = sc.Phase3BoundedResidualMasterEq(fast.RingAwarePhase25MasterEq(32, True, rc_dim), rc_dim, 0.50).to(device)
    m_b.base.load_state_dict(stepb_sd, strict=True); m_b.eval()

    m_c1 = sc.Phase3BoundedResidualMasterEq(fast.RingAwarePhase25MasterEq(32, True, rc_dim), rc_dim, 0.50).to(device)
    m_c1.load_state_dict(torch.load(args.stepc1_ckpt, map_location=device, weights_only=True), strict=True); m_c1.eval()

    m_c2 = sc.Phase3BoundedResidualMasterEq(fast.RingAwarePhase25MasterEq(32, True, rc_dim), rc_dim, 0.50).to(device)
    m_c2.load_state_dict(torch.load(args.stepc2_ckpt, map_location=device, weights_only=True), strict=True); m_c2.eval()

    @torch.no_grad()
    def predict_all_spectra(mdl, disable_res: bool) -> np.ndarray:
        out = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        for st in range(0, len(uids_ordered), 128):
            chunk_u = uids_ordered[st : st + 128]
            bt = fast.collate_super_dag([uid_recs[u] for u in chunk_u], device)
            pr, _, _ = mdl.forward_super_dag(bt, disable_residual=disable_res)
            out[st : st + len(chunk_u)] = pr.cpu().numpy()
        return out

    mz_w = np.arange(1, 1001, dtype=np.float32)

    # Check PoolRecall@15 upfront!
    recall15 = sum(1 for r in du400 if any(c["ik14"] == r["truth_ik"] for c in r["cands"]))
    dual_wcos_top1 = sum(1 for r in du400 if r["cands"][int(np.argmax([c["dual_wcos"] for c in r["cands"]]))]["ik14"] == r["truth_ik"])
    neural_top1 = sum(1 for r in du400 if r["cands"][int(np.argmax([c["neural"] for c in r["cands"]]))]["ik14"] == r["truth_ik"])
    print(f"  [Check 1] DU400 PoolRecall@15 = {recall15}/400 ({recall15/4:.2f}%) | Dual_SRMGT_WCos Top1 = {dual_wcos_top1}/400 ({dual_wcos_top1/4:.2f}%) | Stage2b_Neural Top1 = {neural_top1}/400 ({neural_top1/4:.2f}%)", flush=True)

    report = {
        "n_du400": len(du400),
        "n_unique_cands_built": len(uids_ordered),
        "pool_recall_at_15": recall15,
        "pool_recall_at_15_pct": round(recall15 / 4.0, 2),
        "baselines": {
            "Dual_SRMGT_WCos_Top1": dual_wcos_top1,
            "Dual_SRMGT_WCos_Top1_pct": round(dual_wcos_top1 / 4.0, 2),
            "Stage2b_Neural_Top1": neural_top1,
            "Stage2b_Neural_Top1_pct": round(neural_top1 / 4.0, 2),
        },
        "models": {},
    }

    for mname, mdl, dis_res in (
        ("StepB_10k_Base", m_b, True),
        ("StepC1_BoundedResidual", m_c1, False),
        ("StepC2_Residual_IsomerContrast", m_c2, False),
    ):
        t_inf = time.time()
        all_preds = predict_all_spectra(mdl, dis_res)
        print(f"\n=== [{mname}] Inference on {len(uids_ordered):,} cands in {time.time()-t_inf:.1f}s ===", flush=True)

        # Collect per-record scores
        hits_raw, hits_wcos, hits_5050, top3_5050, top5_5050 = 0, 0, 0, 0, 0
        hits_eq_dual, hits_eq_neu = 0, 0
        qet_wins_dual_miss, dual_wins_qet_miss = 0, 0
        qet_wins_neu_miss, neu_wins_qet_miss = 0, 0
        spearman_dual, spearman_neu = [], []
        err_same_form, err_diff_form, err_low_mass, err_dag_cov = 0, 0, 0, 0
        n_qet_misses_in_pool = 0
        per_rec_cache = []

        for r in du400:
            obs = r["obs_f16"].astype(np.float32)
            cands = r["cands"]
            K = len(cands)
            preds = np.zeros((K, 1000), dtype=np.float32)
            for ci, c in enumerate(cands):
                if c["uid"] in uid_to_pos:
                    preds[ci] = all_preds[uid_to_pos[c["uid"]]]
            s_raw, s_wc, s_50 = score_candidates_against_obs(preds, obs, mz_w)
            s_dw = np.array([c["dual_wcos"] for c in cands], dtype=np.float32)
            s_nu = np.array([c["neural"] for c in cands], dtype=np.float32)

            tik = r["truth_ik"]
            iks = [c["ik14"] for c in cands]
            truth_idxs = [i for i, ik in enumerate(iks) if ik == tik]
            has_truth = len(truth_idxs) > 0

            i_raw = int(np.argmax(s_raw))
            i_wc = int(np.argmax(s_wc))
            i_50 = int(np.argmax(s_50))
            ord_50 = np.argsort(-s_50)
            i_dw = int(np.argmax(s_dw))
            i_nu = int(np.argmax(s_nu))

            s_eq_dw = 0.5 * zscore(s_dw) + 0.5 * zscore(s_50)
            s_eq_nu = 0.5 * zscore(s_nu) + 0.5 * zscore(s_50)
            i_eq_dw = int(np.argmax(s_eq_dw))
            i_eq_nu = int(np.argmax(s_eq_nu))

            if iks[i_raw] == tik: hits_raw += 1
            if iks[i_wc] == tik: hits_wcos += 1
            if iks[i_50] == tik: hits_5050 += 1
            if any(iks[j] == tik for j in ord_50[:3]): top3_5050 += 1
            if any(iks[j] == tik for j in ord_50[:5]): top5_5050 += 1
            if iks[i_eq_dw] == tik: hits_eq_dual += 1
            if iks[i_eq_nu] == tik: hits_eq_neu += 1

            q_ok, d_ok, n_ok = (iks[i_50] == tik), (iks[i_dw] == tik), (iks[i_nu] == tik)
            if q_ok and not d_ok: qet_wins_dual_miss += 1
            if d_ok and not q_ok: dual_wins_qet_miss += 1
            if q_ok and not n_ok: qet_wins_neu_miss += 1
            if n_ok and not q_ok: neu_wins_qet_miss += 1

            rho_d = spearmanr(s_50, s_dw).statistic
            rho_n = spearmanr(s_50, s_nu).statistic
            if np.isfinite(rho_d): spearman_dual.append(float(rho_d))
            if np.isfinite(rho_n): spearman_neu.append(float(rho_n))

            per_rec_cache.append((iks, tik, zscore(s_dw), zscore(s_nu), zscore(s_50)))

            # Check 3: Error-type breakdown when truth IS in Top-15 but QET-ME missed!
            if has_truth and not q_ok:
                n_qet_misses_in_pool += 1
                ti = truth_idxs[0]
                if cands[i_50]["formula"] == cands[ti]["formula"]:
                    err_same_form += 1
                else:
                    err_diff_form += 1
                # Low-mass (<0.45 M) error check
                m0_t = uid_m0.get(cands[ti]["uid"], 250)
                cut_m = max(40, int(0.45 * m0_t))
                low_tic = float(obs[:cut_m].sum() / max(obs.sum(), 1e-8))
                # Check if truth beats winner on high-mass (>=0.45 M) alone!
                hi_t = float(np.dot(preds[ti, cut_m:], obs[cut_m:]) / (np.linalg.norm(preds[ti, cut_m:]) * np.linalg.norm(obs[cut_m:]) + 1e-8))
                hi_w = float(np.dot(preds[i_50, cut_m:], obs[cut_m:]) / (np.linalg.norm(preds[i_50, cut_m:]) * np.linalg.norm(obs[cut_m:]) + 1e-8))
                if hi_t > hi_w and low_tic > 0.25:
                    err_low_mass += 1
                # DAG coverage deficit check
                cov_t = compute_tic_cov(uid_masses.get(cands[ti]["uid"], set()), obs)
                cov_w = compute_tic_cov(uid_masses.get(cands[i_50]["uid"], set()), obs)
                if cov_t < cov_w - 0.05:
                    err_dag_cov += 1

        # Oracle reference blend sweep (explicitly labeled Oracle Reference!)
        best_or_dw, best_w_dw = 0, 0.0
        best_or_nu, best_w_nu = 0, 0.0
        for w in np.linspace(0.05, 0.95, 19):
            hd = sum(1 for iks, tik, zd, zn, zq in per_rec_cache if iks[int(np.argmax((1 - w) * zd + w * zq))] == tik)
            hn = sum(1 for iks, tik, zd, zn, zq in per_rec_cache if iks[int(np.argmax((1 - w) * zn + w * zq))] == tik)
            if hd > best_or_dw: best_or_dw, best_w_dw = hd, round(float(w), 2)
            if hn > best_or_nu: best_or_nu, best_w_nu = hn, round(float(w), 2)

        # Real 2 candidate-pool ranks (Real_d9_THCO & Real_HHCH!)
        real_ranks = []
        for r in real2:
            obs = r["obs_f16"].astype(np.float32)
            cands = r["cands"]
            preds = np.zeros((len(cands), 1000), dtype=np.float32)
            for ci, c in enumerate(cands):
                if c["uid"] in uid_to_pos:
                    preds[ci] = all_preds[uid_to_pos[c["uid"]]]
            _, _, s_50 = score_candidates_against_obs(preds, obs, mz_w)
            s_dw = np.array([c["dual_wcos"] for c in cands], dtype=np.float32)
            s_nu = np.array([c["neural"] for c in cands], dtype=np.float32)
            s_eq_dw = 0.5 * zscore(s_dw) + 0.5 * zscore(s_50)
            s_eq_nu = 0.5 * zscore(s_nu) + 0.5 * zscore(s_50)
            tik = r["truth_ik"]
            def _rank(sc_arr):
                for rk, idx in enumerate(np.argsort(-sc_arr), 1):
                    if cands[idx]["ik14"] == tik:
                        return rk
                return -1
            real_ranks.append({
                "truth_ik": tik, "pool_size": len(cands),
                "rank_QET_5050": _rank(s_50), "rank_Dual_WCos": _rank(s_dw),
                "rank_Neural": _rank(s_nu), "rank_EqBlend_Dual": _rank(s_eq_dw), "rank_EqBlend_Neural": _rank(s_eq_nu),
            })

        print(f"  [Standalone QET-ME] Raw={hits_raw}/400 ({hits_raw/4:.2f}%) | WCos={hits_wcos}/400 ({hits_wcos/4:.2f}%) | 50:50={hits_5050}/400 ({hits_5050/4:.2f}%) | Top3={top3_5050}/400 ({top3_5050/4:.2f}%) | Top5={top5_5050}/400 ({top5_5050/4:.2f}%)", flush=True)
        print(f"  [Equal-Weight 50:50] Dual+QET={hits_eq_dual}/400 ({hits_eq_dual/4:.2f}%, vs Dual {dual_wcos_top1/4:.2f}%) | Neural+QET={hits_eq_neu}/400 ({hits_eq_neu/4:.2f}%, vs Neural {neural_top1/4:.2f}%)", flush=True)
        print(f"  [Oracle Reference  ] Dual+QET={best_or_dw}/400 ({best_or_dw/4:.2f}% @ w_qet={best_w_dw}) | Neural+QET={best_or_nu}/400 ({best_or_nu/4:.2f}% @ w_qet={best_w_nu})", flush=True)
        print(f"  [Orthogonality     ] Spearman(QET,Dual)={np.mean(spearman_dual):.3f} | QET_wins_Dual_miss={qet_wins_dual_miss} vs Dual_wins_QET_miss={dual_wins_qet_miss} | QET_wins_Neu_miss={qet_wins_neu_miss} vs Neu_wins_QET_miss={neu_wins_qet_miss}", flush=True)
        print(f"  [Error Breakdown   ] n_misses_in_pool={n_qet_misses_in_pool} | same_formula={err_same_form} ({100*err_same_form/max(n_qet_misses_in_pool,1):.1f}%) | diff_formula={err_diff_form} | low_mass<0.45M={err_low_mass} | dag_cov_deficit={err_dag_cov}", flush=True)
        print(f"  [Real 2 Pool Ranks ] {real_ranks}", flush=True)

        report["models"][mname] = {
            "standalone": {
                "raw_top1": hits_raw, "raw_top1_pct": round(hits_raw / 4.0, 2),
                "wcos_top1": hits_wcos, "wcos_top1_pct": round(hits_wcos / 4.0, 2),
                "comb50_top1": hits_5050, "comb50_top1_pct": round(hits_5050 / 4.0, 2),
                "comb50_top3": top3_5050, "comb50_top3_pct": round(top3_5050 / 4.0, 2),
                "comb50_top5": top5_5050, "comb50_top5_pct": round(top5_5050 / 4.0, 2),
            },
            "equal_weight_blend": {
                "dual_plus_qet_top1": hits_eq_dual, "dual_plus_qet_pct": round(hits_eq_dual / 4.0, 2),
                "neural_plus_qet_top1": hits_eq_neu, "neural_plus_qet_pct": round(hits_eq_neu / 4.0, 2),
            },
            "oracle_reference": {
                "dual_plus_qet_top1": best_or_dw, "dual_plus_qet_pct": round(best_or_dw / 4.0, 2), "w_qet": best_w_dw,
                "neural_plus_qet_top1": best_or_nu, "neural_plus_qet_pct": round(best_or_nu / 4.0, 2), "w_qet_neu": best_w_nu,
            },
            "orthogonality": {
                "spearman_vs_dual": round(float(np.mean(spearman_dual)), 4),
                "spearman_vs_neural": round(float(np.mean(spearman_neu)), 4),
                "qet_wins_dual_miss": qet_wins_dual_miss,
                "dual_wins_qet_miss": dual_wins_qet_miss,
                "qet_wins_neural_miss": qet_wins_neu_miss,
                "neural_wins_qet_miss": neu_wins_qet_miss,
            },
            "error_breakdown": {
                "n_misses_in_pool": n_qet_misses_in_pool,
                "same_formula_isomer": err_same_form,
                "diff_formula": err_diff_form,
                "low_mass_lt_045M": err_low_mass,
                "dag_cov_deficit": err_dag_cov,
            },
            "real2_ranks": real_ranks,
        }

    report["wall_sec"] = round(time.time() - t0, 1)
    rep_p = out_dir / "stepc3_du400_eval_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== Step C-3 ALL DONE in {report['wall_sec']:.1f}s -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
