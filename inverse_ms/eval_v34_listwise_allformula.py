"""
NExtIMS v3.4: All-Formula Simultaneous Listwise Top-12 Scorer
  - Uses exact aligned Peak2Graph-LI v3 features (via train_inverse_peak2graph_v3.extract_hybrid_peak_tensors)
  - Removes forced same_formula exclusion (recovers 16 lost solvable molecules: 239 -> 255 in-pool truth!)
  - Scores ALL Top-12 candidates simultaneously via Listwise Softmax Cross-Entropy (Plackett-Luce / ListNet)
  - Non-collinear feature set: Triple SR-MGT (v1, v2, v3) + Aligned Bias-Corrected Peak2Graph (g, m, self_gap)
    + Pairwise Discriminative-Peak Tournament Advantages + Neural Origin + Soft Formula Indicator + Plausibility Critic
  - Strict 0% test leak: 5-fold CV on fit+gate (350 queries), evaluated strictly on untouched Double-Unseen 400 + Real GC-MS
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rank_v31

try:
    from plausibility_critic import ChemPlausibilityCritic
    HAS_CRITIC = True
except Exception:
    HAS_CRITIC = False


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mx = np.maximum(x.max(axis=-1, keepdims=True), 1e-8)
    return x / mx


def _log100(x: np.ndarray) -> np.ndarray:
    return np.log1p(x * 100.0)


def _bin_idx(p: np.ndarray) -> np.ndarray:
    return (np.arange(1000) // 100) * 5 + np.searchsorted([0.005, 0.02, 0.1, 0.5], p, side="right")


def _zscore(v: np.ndarray) -> np.ndarray:
    sd = float(np.std(v))
    if sd < 1e-8:
        return np.zeros_like(v)
    return (v - float(np.mean(v))) / sd


FEATURE_NAMES = [
    "s_fwd_main",          # 0: primary forward composite score (triple / dual / v3)
    "s_v1",                # 1: SR-MGT v1 composite
    "s_v2",                # 2: SR-MGT v2 composite
    "s_v3",                # 3: SR-MGT v3 composite
    "fwd_raw_cos",         # 4: raw cosine of ensemble spectrum
    "fwd_sqrt_cos",        # 5: sqrt(m/z * I) cosine of ensemble spectrum
    "fwd_log_cos",         # 6: log1p(100*I) cosine of ensemble spectrum
    "neg_fwd_spread",      # 7: -std(s_v1, s_v2, s_v3)
    "p2g_debias_g",        # 8: aligned Peak2Graph bias-corrected global C_g (non-collinear!)
    "p2g_debias_m",        # 9: aligned Peak2Graph bias-corrected motif C_m (non-collinear!)
    "p2g_raw",             # 10: aligned Peak2Graph raw S_inv(S_obs, G_i)
    "p2g_self_gap",        # 11: aligned Peak2Graph self-consistency S_inv(obs,G) - S_inv(pred,G)
    "z_fwd_in_pool",       # 12: within-pool z-score of forward score
    "z_p2g_in_pool",       # 13: within-pool z-score of bias-corrected Peak2Graph
    "pair_obs_resid",      # 14: tournament mean observed discriminative-peak residual advantage
    "pair_unobs_overpred", # 15: tournament mean unobserved over-prediction advantage
    "pair_ratio_agree",    # 16: tournament mean top-8 discriminative peak ratio advantage
    "neural_origin",       # 17: Chimera neural origin (1) vs Explorer (0)
    "same_form_leader",    # 18: soft indicator: same formula as forward leader (no hard guillotine!)
    "plausibility_logit",  # 19: ChEMBL37+COCONUT2 chemical plausibility log-odds
]


def build_listwise_pool(
    r: dict,
    p2g_rec: dict,
    scale: np.ndarray,
    mode: str,
    allow_all_formulas: bool = True,
    k_top: int = 12,
    plaus_map: Optional[Dict[str, float]] = None,
) -> dict:
    obs = _unit(r["obs"])
    ids = tuple(r["ids"])
    n = len(ids)
    neural = np.asarray(r["neural"], dtype=np.float64)

    p1, p2, p3 = _unit(r["p1"]), _unit(r["p2"]), _unit(r["p3"])
    s1 = rank_v31.views(obs, p1) @ np.array([0.35, 0.35, 0.30])
    s2 = rank_v31.views(obs, p2) @ np.array([0.35, 0.35, 0.30])
    s3 = rank_v31.views(obs, p3) @ np.array([0.35, 0.35, 0.30])

    if mode == "v3_single":
        p_main = p3
        s_main = s3
        s_v1_u, s_v2_u, s_v3_u = s3, s3, s3
        p_spread = np.zeros_like(p3)
        s_spread = np.zeros(n, dtype=np.float64)
    elif mode == "dual_v12":
        p_main = _unit(0.5 * p1 + 0.5 * p2)
        s_main = 0.5 * (s1 + s2)
        s_v1_u, s_v2_u, s_v3_u = s1, s2, s_main
        p_spread = np.abs(p1 - p2)
        s_spread = np.abs(s1 - s2)
    else:  # triple
        p_main = _unit((p1 + p2 + p3) / 3.0)
        s_main = (s1 + s2 + s3) / 3.0
        s_v1_u, s_v2_u, s_v3_u = s1, s2, s3
        p_spread = np.std(np.stack([p1, p2, p3], axis=0), axis=0)
        s_spread = np.std(np.stack([s1, s2, s3], axis=0), axis=0)

    v_main = rank_v31.views(obs, p_main)  # (n, 3): raw, sqrt, log
    p2g_dg = p2g_rec[f"p2g_debias_g_{mode}"].astype(np.float64)
    p2g_dm = p2g_rec[f"p2g_debias_m_{mode}"].astype(np.float64)
    p2g_db = p2g_rec[f"p2g_debias_{mode}"].astype(np.float64)
    p2g_raw = p2g_rec[f"p2g_raw_{mode}"].astype(np.float64)
    p2g_sg = p2g_rec[f"p2g_self_gap_{mode}"].astype(np.float64)

    order = np.argsort(-s_main, kind="stable")
    lead = int(order[0])
    lead_form = r["formulas"][lead]

    # Candidate selection: top-k by forward + top-6 by bias-corrected Peak2Graph + top-6 by v3
    elig = (
        set(order[:k_top].tolist())
        | set(np.argsort(-p2g_db, kind="stable")[:6].tolist())
        | set(np.argsort(-s3, kind="stable")[:6].tolist())
    )
    if allow_all_formulas:
        active = [lead] + [int(i) for i in order[1:] if int(i) in elig]
    else:
        active = [lead] + [int(i) for i in order[1:] if (int(i) in elig and r["formulas"][int(i)] == lead_form)]
    active = np.asarray(active, dtype=np.int64)
    m = len(active)

    # Compute pairwise discriminative-peak tournament advantages over all m active candidates
    lo = _log100(obs)
    obs_mask = obs > 0
    lp = _log100(p_main[active])
    err_obs = np.abs(lo[None, :] - lp)
    sig = np.vstack([scale[_bin_idx(p_main[idx])] for idx in active]) + 0.5 * _log100(p_spread[active])
    over_pred = np.maximum(0.0, lp - _log100(np.array([0.015]))[0]) * (~obs_mask)[None, :]

    t_obs = np.zeros(m, dtype=np.float64)
    t_unobs = np.zeros(m, dtype=np.float64)
    t_ratio = np.zeros(m, dtype=np.float64)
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
                top_k = obs_idx[np.argsort(-sc_pk)[: min(8, len(obs_idx))]]
                o_mat = lo[top_k][:, None] - lo[top_k][None, :]
                ra_mat = lp[a, top_k][:, None] - lp[a, top_k][None, :]
                rb_mat = lp[b, top_k][:, None] - lp[b, top_k][None, :]
                f2 = float(np.abs(rb_mat - o_mat).mean() - np.abs(ra_mat - o_mat).mean())
            else:
                f2 = 0.0

            t_obs[a] += f0; t_obs[b] -= f0
            t_unobs[a] += f1; t_unobs[b] -= f1
            t_ratio[a] += f2; t_ratio[b] -= f2

    if m > 1:
        t_obs /= (m - 1)
        t_unobs /= (m - 1)
        t_ratio /= (m - 1)

    same_f = np.array([1.0 if r["formulas"][int(i)] == lead_form else 0.0 for i in active], dtype=np.float64)
    if plaus_map is not None:
        plaus = np.array([plaus_map.get(r["smiles"][int(i)], 0.0) for i in active], dtype=np.float64)
    else:
        plaus = np.zeros(m, dtype=np.float64)

    X = np.column_stack([
        s_main[active],
        s_v1_u[active],
        s_v2_u[active],
        s_v3_u[active],
        v_main[active, 0],
        v_main[active, 1],
        v_main[active, 2],
        -s_spread[active],
        p2g_dg[active],
        p2g_dm[active],
        p2g_raw[active],
        p2g_sg[active],
        _zscore(s_main[active]),
        _zscore(p2g_db[active]),
        t_obs,
        t_unobs,
        t_ratio,
        neural[active],
        same_f,
        plaus,
    ])  # (m, 20)

    sub_ids = [ids[int(i)] for i in active]
    truth_pos = sub_ids.index(r["truth_ik"]) if r["truth_ik"] in sub_ids else -1

    return {
        "ids": ids,
        "active": active,
        "sub_ids": sub_ids,
        "lead_id": ids[lead],
        "truth_ik": r["truth_ik"],
        "truth_pos": truth_pos,
        "X": X,
        "name": r.get("name", r["truth_ik"]),
    }


def fit_listwise_softmax(pools: List[dict], ridge: float = 1.0, lr: float = 0.2, iters: int = 2500) -> dict:
    """Convex L2-regularized Listwise Softmax Cross-Entropy (Plackett-Luce / ListNet) over all active candidates."""
    eligible = [p for p in pools if p["truth_pos"] >= 0 and len(p["active"]) >= 2]
    # Standardize features across all eligible pool rows
    all_X = np.vstack([p["X"] for p in eligible])
    mu = all_X.mean(axis=0)
    sd = np.maximum(all_X.std(axis=0), 1e-6)
    Xn_list = [(p["X"] - mu) / sd for p in eligible]
    y_list = [p["truth_pos"] for p in eligible]

    d = all_X.shape[1]
    w = np.zeros(d, dtype=np.float64)
    n_q = float(len(eligible))

    # L-BFGS / accelerated gradient descent on convex listwise CE + 0.5*ridge*||w||^2
    v = np.zeros(d, dtype=np.float64)
    for it in range(iters):
        grad = ridge * w
        for Xn, yi in zip(Xn_list, y_list):
            logits = Xn @ w
            logits -= logits.max()
            ex = np.exp(logits)
            probs = ex / ex.sum()
            probs[yi] -= 1.0
            grad += (Xn.T @ probs) / n_q
        # Nesterov momentum
        v_new = 0.85 * v - lr * grad
        w_new = w + v_new
        w_new[0] = max(0.0, w_new[0])  # keep forward main score nonnegative
        if np.max(np.abs(w_new - w)) < 1e-9:
            w = w_new
            break
        w, v = w_new, v_new

    return {"w": w, "mu": mu, "sd": sd, "ridge": ridge, "n_fit": len(eligible)}


def predict_listwise_scores(pool: dict, model: dict) -> np.ndarray:
    Xn = (pool["X"] - model["mu"]) / model["sd"]
    return Xn @ model["w"]


def evaluate_5fold_cv_listwise(
    name: str,
    dev_pools: List[dict],
    test_pools: List[dict],
    real_pools: List[dict],
    ridges: Tuple[float, ...] = (0.15, 0.3, 0.6, 1.2, 2.5),
) -> dict:
    """
    Strictly zero-leak 5-fold CV on dev_pools (350 = fit 200 + gate 150):
      1. Select best L2 ridge by 5-fold CV Exact@1 on dev_pools
      2. Average the 5 fold models (bagged linear Listwise ensemble) + tune optional switch gate tau on OOF predictions
      3. Evaluate BOTH Direct Listwise Top-1 AND Gated Listwise Top-1 strictly on untouched Double-Unseen 400 + Real GC-MS!
    """
    n_dev = len(dev_pools)
    fold_ids = np.arange(n_dev) % 5

    best_ridge = ridges[0]
    best_cv_hits = -1
    best_oof_events = []
    best_models = None

    for rg in ridges:
        cv_hits = 0
        oof_events = []
        fold_models = []
        for f in range(5):
            tr = [dev_pools[i] for i in range(n_dev) if fold_ids[i] != f]
            va = [dev_pools[i] for i in range(n_dev) if fold_ids[i] == f]
            m = fit_listwise_softmax(tr, ridge=rg)
            fold_models.append(m)
            for p in va:
                sc = predict_listwise_scores(p, m)
                bi = int(np.argmax(sc))
                win = p["sub_ids"][bi]
                cv_hits += int(win == p["truth_ik"])
                gap = float(sc[bi] - sc[0])
                if bi != 0 and gap > 0:
                    val = int(win == p["truth_ik"]) - int(p["lead_id"] == p["truth_ik"])
                    oof_events.append((gap, val))
        if cv_hits > best_cv_hits:
            best_cv_hits = cv_hits
            best_ridge = rg
            best_oof_events = oof_events
            best_models = fold_models

    # Tune OOF gate threshold tau on 350 dev queries
    best_oof_events.sort(reverse=True)
    net, best_net, tau = 0, 0, 0.0
    for j, (mg, v) in enumerate(best_oof_events):
        net += v
        if (j + 1 == len(best_oof_events) or best_oof_events[j + 1][0] != mg) and net > best_net:
            best_net, tau = net, mg

    # Helper: ensemble score across the 5 fold models (average standardized logits)
    def ens_scores(p: dict) -> np.ndarray:
        return np.mean([predict_listwise_scores(p, m) for m in best_models], axis=0)

    def eval_split(pools: List[dict], use_gate: bool) -> dict:
        base_hits = hits = gains = losses = switches = in_active = top3 = top5 = 0
        for p in pools:
            sc = ens_scores(p)
            order = np.argsort(-sc, kind="stable")
            bi = int(order[0])
            gap = float(sc[bi] - sc[0])
            if use_gate:
                sw = (bi != 0 and gap >= tau)
                win = p["sub_ids"][bi] if sw else p["lead_id"]
            else:
                sw = (bi != 0)
                win = p["sub_ids"][bi]
            b_ok = (p["lead_id"] == p["truth_ik"])
            n_ok = (win == p["truth_ik"])
            base_hits += int(b_ok)
            hits += int(n_ok)
            switches += int(sw)
            gains += int((not b_ok) and n_ok)
            losses += int(b_ok and (not n_ok))
            if p["truth_pos"] >= 0:
                in_active += 1
                rk = int(np.where(order == p["truth_pos"])[0][0]) + 1
                if rk <= 3:
                    top3 += 1
                if rk <= 5:
                    top5 += 1
        n = len(pools)
        return {
            "n": n,
            "in_active": in_active,
            "baseline_hits": base_hits,
            "baseline_exact_top1": round(base_hits / max(n, 1), 6),
            "hits": hits,
            "exact_top1": round(hits / max(n, 1), 6),
            "in_active_top1": round(hits / max(in_active, 1), 6),
            "top3": round(top3 / max(n, 1), 6),
            "top5": round(top5 / max(n, 1), 6),
            "delta_pt": round((hits - base_hits) / max(n, 1) * 100.0, 2),
            "gains": gains,
            "losses": losses,
            "switches": switches,
        }

    direct_test = eval_split(test_pools, use_gate=False)
    gated_test = eval_split(test_pools, use_gate=True)

    real_out = []
    for p in real_pools:
        sc = ens_scores(p)
        order = np.argsort(-sc, kind="stable")
        bi = int(order[0])
        gap = float(sc[bi] - sc[0])
        rk = int(np.where(order == p["truth_pos"])[0][0]) + 1 if p["truth_pos"] >= 0 else -1
        real_out.append({
            "name": p["name"],
            "listwise_rank": rk,
            "direct_exact": (p["sub_ids"][bi] == p["truth_ik"]),
            "gated_exact": ((p["sub_ids"][bi] if (bi != 0 and gap >= tau) else p["lead_id"]) == p["truth_ik"]),
            "gap_vs_lead": round(gap, 4),
            "tau": round(float(tau), 4),
        })

    avg_w = np.mean([m["w"] for m in best_models], axis=0)
    return {
        "name": name,
        "best_ridge": best_ridge,
        "dev_5fold_cv_hits": best_cv_hits,
        "dev_5fold_cv_acc": round(best_cv_hits / max(n_dev, 1), 4),
        "oof_tau": round(float(tau), 4),
        "direct_listwise": direct_test,
        "gated_listwise": gated_test,
        "real_gcms": real_out,
        "std_weights": {FEATURE_NAMES[i]: round(float(avg_w[i]), 4) for i in range(len(FEATURE_NAMES))},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--p2g-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_aligned_p2g_cache.pkl")
    parser.add_argument("--critic-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_plausibility\chem_plausibility_critic_int8.pt")
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v34_listwise_allformula_eval.json")
    args = parser.parse_args()

    t0 = time.time()
    print("=== [NExtIMS v3.4: All-Formula Simultaneous Listwise Top-12 Scorer] ===", flush=True)
    with open(args.pools_cache, "rb") as f:
        cache = pickle.load(f)
    with open(args.p2g_cache, "rb") as f:
        p2g_cache = pickle.load(f)

    # Precompute ChEMBL37+COCONUT2 plausibility log-odds for all unique SMILES (if available)
    plaus_map = None
    if HAS_CRITIC and Path(args.critic_ckpt).exists():
        critic = ChemPlausibilityCritic.load(args.critic_ckpt)
        all_s = set()
        for sk in ("fit_records", "gate_records", "test_records", "real_records"):
            for r in cache[sk]:
                all_s.update(r["smiles"])
        plaus_map = {}
        for s in all_s:
            prob = float(critic.score_smiles(s))
            prob = min(max(prob, 1e-4), 1.0 - 1e-4)
            plaus_map[s] = math.log(prob / (1.0 - prob))
        print(f"  Scored {len(plaus_map):,} unique SMILES with ChEMBL37+COCONUT2 Plausibility Critic ({time.time()-t0:.1f}s)", flush=True)

    configs = [
        ("dual_v12", False, "v3.4 Dual v1+v2 (same-formula)", cache["scale_dual"]),
        ("dual_v12", True,  "v3.4 Dual v1+v2 (ALL-formula)", cache["scale_dual"]),
        ("v3_single", True, "v3.4 Single SR-MGT v3 (ALL-formula)", cache["scale_v3"]),
        ("triple", False,   "v3.4 Triple v1+v2+v3 (same-formula)", cache["scale_v3"]),
        ("triple", True,    "v3.4 Triple v1+v2+v3 (ALL-formula)", cache["scale_v3"]),
    ]

    all_res = {}
    for mkey, all_f, label, sc_vec in configs:
        dev_pools = [
            build_listwise_pool(r, pr, sc_vec, mkey, allow_all_formulas=all_f, plaus_map=plaus_map)
            for sk in ("fit_records", "gate_records")
            for r, pr in zip(cache[sk], p2g_cache[sk])
        ]
        test_pools = [
            build_listwise_pool(r, pr, sc_vec, mkey, allow_all_formulas=all_f, plaus_map=plaus_map)
            for r, pr in zip(cache["test_records"], p2g_cache["test_records"])
        ]
        real_pools = [
            build_listwise_pool(r, pr, sc_vec, mkey, allow_all_formulas=all_f, plaus_map=plaus_map)
            for r, pr in zip(cache["real_records"], p2g_cache["real_records"])
        ]
        res = evaluate_5fold_cv_listwise(label, dev_pools, test_pools, real_pools)
        all_res[label] = res
        d = res["direct_listwise"]
        g = res["gated_listwise"]
        r_str = " | ".join(f"{x['name']}:#{x['listwise_rank']}" for x in res["real_gcms"])
        print(
            f"  [{label:36s}] ActiveTruth={d['in_active']}/400 | "
            f"Direct={d['hits']:3d}/400 ({d['exact_top1']*100:5.2f}%, {d['delta_pt']:+5.2f}pt, +{d['gains']}/-{d['losses']}) | "
            f"Gated={g['hits']:3d}/400 ({g['exact_top1']*100:5.2f}%) | Top3={d['top3']*100:5.2f}% | Real: {r_str}",
            flush=True,
        )

    out = {"elapsed_sec": round(time.time() - t0, 1), "results": all_res}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved v3.4 Listwise evaluation report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
