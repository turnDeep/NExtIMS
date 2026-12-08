"""
Exp 7: LightGBM Candidate Reranker + Detailed Error & Stratified Analysis.

Hypothesis:
  Pure fingerprint scoring (even Weighted Bayesian LLR) treats all similarity signals
  as a single linear sum over FP bits. A LightGBM reranker operating on the Top-K
  candidates can combine multiple complementary signals:
    1. Separate ECFP4 and MACCS similarity scores (Weighted BayesLLR, Full LLR, Tanimoto, Cosine, BCE)
    2. Rank / margin features relative to the top candidate in the pool (score - max_score, z-score)
    3. Physicochemical & EI-MS spectrum-to-candidate consistency features:
       - Apparent M+ vs candidate MW difference (M+ - MW)
       - Nitrogen rule parity consistency (apparent M+ parity vs candidate N-atom parity)
       - Isotope M+2/M ratio vs candidate heavy-isotope atom count (Cl, Br, S, Si)
       - Candidate bit density (total on-bits in ECFP4 & MACCS) vs predicted bit mass

  Trained strictly on Validation queries (never touching Test), evaluated on held-out Test!
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from inverse_ms.data_pipeline import load_dataset
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates


_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula_counts(formula: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    if not isinstance(formula, str):
        return counts
    for elem, num in _FORMULA_RE.findall(formula):
        counts[elem] = counts.get(elem, 0) + (int(num) if num else 1)
    return counts


def precompute_candidate_chem_props(meta: pd.DataFrame, y_all: np.ndarray) -> np.ndarray:
    """
    Precompute fast per-molecule chemical properties from formula & FP:
      [mw, n_C, n_N, n_O, n_Cl, n_Br, n_S, n_Si, n_F, n_P, n_N_odd, m2_heavy, ecfp_bits, maccs_bits]
    Shape: (N, 14)
    """
    n = len(meta)
    props = np.zeros((n, 14), dtype=np.float32)
    mws = meta["mw"].values.astype(np.float32)
    formulas = meta["formula"].values

    for i in range(n):
        c = parse_formula_counts(formulas[i])
        nC = c.get("C", 0)
        nN = c.get("N", 0)
        nO = c.get("O", 0)
        nCl = c.get("Cl", 0)
        nBr = c.get("Br", 0)
        nS = c.get("S", 0)
        nSi = c.get("Si", 0)
        nF = c.get("F", 0)
        nP = c.get("P", 0)
        props[i, 0] = mws[i]
        props[i, 1] = nC
        props[i, 2] = nN
        props[i, 3] = nO
        props[i, 4] = nCl
        props[i, 5] = nBr
        props[i, 6] = nS
        props[i, 7] = nSi
        props[i, 8] = nF
        props[i, 9] = nP
        props[i, 10] = float(nN & 1)
        # Expected M+2 isotope intensity proxy: ~0.32*Cl + 0.98*Br + 0.044*S + 0.034*Si
        props[i, 11] = 0.32 * nCl + 0.98 * nBr + 0.044 * nS + 0.034 * nSi

    props[:, 12] = y_all[:, :1024].sum(axis=1)
    props[:, 13] = y_all[:, 1024:].sum(axis=1)
    return props


def build_candidate_features(
    pred_prob: np.ndarray,
    spec_stats: np.ndarray,
    cand_fps: np.ndarray,
    cand_props: np.ndarray,
    bit_prior: np.ndarray,
    bit_weight: np.ndarray,
) -> np.ndarray:
    """
    Build rich pairwise reranking features for M candidates of a single query spectrum.
    Returns: (M, 24) float32
    """
    M = len(cand_fps)
    p = np.clip(pred_prob.astype(np.float32), 1e-5, 1.0 - 1e-5)
    p_ecfp, p_maccs = p[:1024], p[1024:]
    c_ecfp, c_maccs = cand_fps[:, :1024], cand_fps[:, 1024:]
    pi_ecfp, pi_maccs = bit_prior[:1024], bit_prior[1024:]
    w_ecfp, w_maccs = bit_weight[:1024], bit_weight[1024:]

    # 1. Multiple FP similarity signals (full, ECFP4, MACCS)
    s_wllr = score_candidates(p, cand_fps, "bayesian_llr", bit_prior, bit_weight)
    s_fllr = score_candidates(p, cand_fps, "bayesian_llr_full", bit_prior, bit_weight)
    s_bce = score_candidates(p, cand_fps, "bce", bit_weight=bit_weight)
    s_tan = score_candidates(p, cand_fps, "tanimoto")
    s_cos = score_candidates(p, cand_fps, "cosine")

    s_ecfp_wllr = score_candidates(p_ecfp, c_ecfp, "bayesian_llr", pi_ecfp, w_ecfp)
    s_ecfp_tan = score_candidates(p_ecfp, c_ecfp, "tanimoto")
    s_maccs_wllr = score_candidates(p_maccs, c_maccs, "bayesian_llr", pi_maccs, w_maccs)
    s_maccs_tan = score_candidates(p_maccs, c_maccs, "tanimoto")

    # 2. Pool-relative margin & z-score features (critical for ranking!)
    def _norm_pool(arr):
        mx = float(np.max(arr))
        sd = float(np.std(arr)) + 1e-6
        return arr - mx, (arr - float(np.mean(arr))) / sd

    d_wllr, z_wllr = _norm_pool(s_wllr)
    d_tan, z_tan = _norm_pool(s_tan)
    d_bce, _ = _norm_pool(s_bce)

    # 3. Spectrum-to-candidate physicochemical consistency
    # spec_stats is the 64-dim tail of V2 features
    app_m_plus = float(spec_stats[0]) * 500.0
    app_m_odd = float(spec_stats[13])
    iso_p1 = float(spec_stats[18])
    iso_p2 = float(spec_stats[19])
    max_iso_p2 = float(spec_stats[24])

    pred_ecfp_sum = float(np.sum(p_ecfp))
    pred_maccs_sum = float(np.sum(p_maccs))

    mw_diff = (cand_props[:, 0] - app_m_plus) / 50.0
    n_parity_match = (cand_props[:, 10] == app_m_odd).astype(np.float32)
    iso_p2_err = np.abs(cand_props[:, 11] - iso_p2)
    iso_p2_max_err = np.abs(cand_props[:, 11] - max_iso_p2)
    iso_p1_err = np.abs(cand_props[:, 1] * 0.011 - iso_p1)
    ecfp_sum_diff = (cand_props[:, 12] - pred_ecfp_sum) / 20.0
    maccs_sum_diff = (cand_props[:, 13] - pred_maccs_sum) / 10.0

    feats = np.column_stack(
        [
            s_wllr,
            s_fllr,
            s_bce,
            s_tan,
            s_cos,
            s_ecfp_wllr,
            s_ecfp_tan,
            s_maccs_wllr,
            s_maccs_tan,
            d_wllr,
            z_wllr,
            d_tan,
            z_tan,
            d_bce,
            mw_diff,
            n_parity_match,
            iso_p2_err,
            iso_p2_max_err,
            iso_p1_err,
            ecfp_sum_diff,
            maccs_sum_diff,
            cand_props[:, 11],  # expected M+2
            cand_props[:, 12] / 50.0,
            np.full(M, np.log1p(M), dtype=np.float32),
        ]
    ).astype(np.float32)
    return feats


def run_reranker_and_analysis(cache_dir: str, exp_dir: str):
    exp_path = Path(exp_dir)
    meta, indptr, mz, intensity, y_all = load_dataset(cache_dir)
    cal = np.load(exp_path / "ensemble_calibration.npz")
    preds = np.load(exp_path / "test_predictions.npz")

    bit_prior = cal["bit_prior"]
    bit_weight = cal["bit_weight"]
    va_idx = preds["va_idx"]
    te_idx = preds["te_idx"]
    p_va = preds["p_ens_va"].astype(np.float32)
    p_te = preds["p_ens_te"].astype(np.float32)

    print("Extracting V2 domain stats for spectrum-candidate consistency...")
    X_v2 = extract_v2_domain(indptr, mz, intensity)
    spec_stats = X_v2[:, -64:].copy()
    del X_v2

    cand_props = precompute_candidate_chem_props(meta, y_all)
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx)
        mw_to_idx.setdefault(int(m), []).append(idx)

    # ------------------------------------------------------------------
    # Train LightGBM LambdaRank Reranker on Validation queries (MW & Isomer pools)
    # ------------------------------------------------------------------
    print("\n=== Exp 7: Training LightGBM LambdaRank Reranker (strictly on Val queries) ===")
    t0 = time.time()
    rng = np.random.default_rng(42)

    X_rows, y_rows, groups = [], [], []
    # Use MW pools (up to 30 top-ranked candidates by WLLR + true molecule) on Val set
    for local_i, global_i in enumerate(va_idx):
        m = int(nom_mws[global_i])
        pool = mw_to_idx.get(m, [])
        if len(pool) < 2:
            continue
        if len(pool) > 100:
            others = [x for x in pool if x != global_i]
            pool_arr = np.concatenate([[global_i], rng.choice(others, size=99, replace=False)])
        else:
            pool_arr = np.asarray(pool, dtype=np.int64)

        # Pre-filter to top-30 by WLLR (always keeping true molecule)
        base_s = score_candidates(p_va[local_i], y_all[pool_arr], "bayesian_llr", bit_prior, bit_weight)
        if len(pool_arr) > 30:
            top_pos = np.argsort(-base_s)[:30]
            true_pos = int(np.where(pool_arr == global_i)[0][0])
            if true_pos not in top_pos:
                top_pos[-1] = true_pos
            pool_arr = pool_arr[top_pos]

        feats = build_candidate_features(
            p_va[local_i], spec_stats[global_i], y_all[pool_arr], cand_props[pool_arr], bit_prior, bit_weight
        )
        labels = (pool_arr == global_i).astype(np.int32)
        X_rows.append(feats)
        y_rows.append(labels)
        groups.append(len(pool_arr))

    X_rank_tr = np.vstack(X_rows)
    y_rank_tr = np.concatenate(y_rows)
    groups_arr = np.asarray(groups, dtype=np.int32)

    # Split val queries 80/20 internally for early stopping of reranker (Test untouched!)
    n_g = len(groups_arr)
    g_split = int(0.8 * n_g)
    row_split = int(np.sum(groups_arr[:g_split]))

    dtrain = lgb.Dataset(X_rank_tr[:row_split], label=y_rank_tr[:row_split], group=groups_arr[:g_split])
    dval = lgb.Dataset(X_rank_tr[row_split:], label=y_rank_tr[row_split:], group=groups_arr[g_split:], reference=dtrain)

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [1, 5],
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "verbose": -1,
        "n_jobs": 8,
        "seed": 42,
    }
    reranker = lgb.train(
        params,
        dtrain,
        num_boost_round=400,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    reranker.save_model(str(exp_path / "lgbm_reranker.txt"))
    print(f"  Trained LightGBM Reranker ({reranker.best_iteration} trees) in {time.time() - t0:.1f}s")

    # Feature importance
    feat_names = [
        "wllr", "fllr", "bce", "tan", "cos", "ecfp_wllr", "ecfp_tan", "maccs_wllr", "maccs_tan",
        "d_wllr", "z_wllr", "d_tan", "z_tan", "d_bce",
        "mw_diff", "n_parity_match", "iso_p2_err", "iso_p2_max_err", "iso_p1_err",
        "ecfp_sum_diff", "maccs_sum_diff", "exp_m2", "ecfp_bits", "log_pool_size",
    ]
    imp = reranker.feature_importance(importance_type="gain")
    top_imp = sorted(zip(feat_names, imp), key=lambda x: -x[1])[:10]
    print("  Top-10 Reranker Feature Importances (gain):")
    for fn, val in top_imp:
        print(f"    {fn:18s}: {val:10.1f}")

    # ------------------------------------------------------------------
    # Evaluate Reranker on Held-Out Test Set (Isomer & MW Benchmarks)
    # ------------------------------------------------------------------
    def eval_reranked(pool_type: str):
        rng_e = np.random.default_rng(42)
        ranks_base, ranks_rr = [], []
        tan1_base, tan1_rr = [], []
        per_mol_records = []

        for local_i, global_i in enumerate(te_idx):
            if pool_type == "iso":
                pool = formula_to_idx.get(formulas[global_i], [])
                if len(pool) < 2:
                    continue
                pool_arr = np.asarray(pool, dtype=np.int64)
            else:
                pool = mw_to_idx.get(int(nom_mws[global_i]), [])
                if len(pool) < 2:
                    continue
                if len(pool) > 100:
                    others = [x for x in pool if x != global_i]
                    pool_arr = np.concatenate([[global_i], rng_e.choice(others, size=99, replace=False)])
                else:
                    pool_arr = np.asarray(pool, dtype=np.int64)

            cand_fps = y_all[pool_arr]
            s_base = score_candidates(p_te[local_i], cand_fps, "bayesian_llr_full", bit_prior, bit_weight)
            true_pos = int(np.where(pool_arr == global_i)[0][0])
            r_base = int(np.sum(s_base > s_base[true_pos])) + 1
            t1_base = _binary_tanimoto_1_to_1(y_all[global_i], cand_fps[int(np.argmax(s_base))])

            feats = build_candidate_features(
                p_te[local_i], spec_stats[global_i], cand_fps, cand_props[pool_arr], bit_prior, bit_weight
            )
            s_rr = reranker.predict(feats)
            r_rr = int(np.sum(s_rr > s_rr[true_pos])) + 1
            top1_pos = int(np.argmax(s_rr))
            t1_rr = _binary_tanimoto_1_to_1(y_all[global_i], cand_fps[top1_pos])

            ranks_base.append(r_base)
            ranks_rr.append(r_rr)
            tan1_base.append(t1_base)
            tan1_rr.append(t1_rr)

            per_mol_records.append(
                {
                    "global_i": int(global_i),
                    "mw": float(meta.iloc[global_i]["mw"]),
                    "formula": str(formulas[global_i]),
                    "name": str(meta.iloc[global_i]["name"]),
                    "smiles": str(meta.iloc[global_i]["smiles"]),
                    "pred_smiles": str(meta.iloc[pool_arr[top1_pos]]["smiles"]),
                    "pred_name": str(meta.iloc[pool_arr[top1_pos]]["name"]),
                    "pool_size": len(pool_arr),
                    "rank_base": r_base,
                    "rank_rr": r_rr,
                    "tan1_rr": t1_rr,
                }
            )

        rb = np.asarray(ranks_base, dtype=np.float32)
        rr = np.asarray(ranks_rr, dtype=np.float32)
        res = {
            "n": len(rr),
            "base_top1": float(np.mean(rb == 1)),
            "base_top5": float(np.mean(rb <= 5)),
            "base_mrr": float(np.mean(1.0 / rb)),
            "base_tan1": float(np.mean(tan1_base)),
            "rr_top1": float(np.mean(rr == 1)),
            "rr_top5": float(np.mean(rr <= 5)),
            "rr_top10": float(np.mean(rr <= 10)),
            "rr_mrr": float(np.mean(1.0 / rr)),
            "rr_tan1": float(np.mean(tan1_rr)),
        }
        return res, pd.DataFrame(per_mol_records)

    iso_res, iso_df = eval_reranked("iso")
    mw_res, mw_df = eval_reranked("mw")

    print("\n=== Exp 7 Results: Ensemble+WLLR vs Ensemble+LightGBM Reranker (Held-Out Test) ===")
    print(
        f"  Iso (n={iso_res['n']}): "
        f"Base Top-1={iso_res['base_top1']*100:.2f}% -> Rerank Top-1={iso_res['rr_top1']*100:.2f}% | "
        f"Top-5={iso_res['rr_top5']*100:.2f}% | MRR={iso_res['base_mrr']:.4f}->{iso_res['rr_mrr']:.4f} | "
        f"Tan@1={iso_res['rr_tan1']:.4f}"
    )
    print(
        f"  MW  (n={mw_res['n']}): "
        f"Base Top-1={mw_res['base_top1']*100:.2f}% -> Rerank Top-1={mw_res['rr_top1']*100:.2f}% | "
        f"Top-5={mw_res['rr_top5']*100:.2f}% | MRR={mw_res['base_mrr']:.4f}->{mw_res['rr_mrr']:.4f} | "
        f"Tan@1={mw_res['rr_tan1']:.4f}"
    )

    # ------------------------------------------------------------------
    # Stratified Analysis by MW bin & Candidate Pool Size
    # ------------------------------------------------------------------
    print("\n=== Stratified Analysis (Formula Isomer Retrieval by MW bin) ===")
    iso_df["mw_bin"] = pd.cut(iso_df["mw"], bins=[50, 150, 250, 350, 450, 650])
    strat_mw = {}
    for b, grp in iso_df.groupby("mw_bin", observed=True):
        t1 = float((grp["rank_rr"] == 1).mean())
        t5 = float((grp["rank_rr"] <= 5).mean())
        tan = float(grp["tan1_rr"].mean())
        med_p = float(grp["pool_size"].median())
        strat_mw[str(b)] = {"n": len(grp), "med_pool": med_p, "top1": t1, "top5": t5, "tan1": tan}
        print(f"  MW {str(b):12s} | n={len(grp):4d} | med_pool={med_p:4.0f} | Top-1={t1*100:5.2f}% | Top-5={t5*100:5.2f}% | Tan@1={tan:.4f}")

    # Sample successes & hard failures
    successes = iso_df[(iso_df["rank_rr"] == 1) & (iso_df["pool_size"] >= 10)].head(5)
    failures = iso_df[(iso_df["rank_rr"] > 5) & (iso_df["pool_size"] >= 10)].head(5)

    out_summary = {
        "iso_rerank": iso_res,
        "mw_rerank": mw_res,
        "top_feature_importances": [(fn, float(v)) for fn, v in top_imp],
        "stratified_mw": strat_mw,
        "example_successes": successes[["name", "formula", "mw", "pool_size", "smiles"]].to_dict(orient="records"),
        "example_failures": failures[["name", "formula", "mw", "pool_size", "rank_rr", "tan1_rr", "smiles", "pred_name", "pred_smiles"]].to_dict(orient="records"),
    }
    with open(exp_path / "reranker_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\nSaved reranker & analysis summary to {exp_path / 'reranker_analysis.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="results/inverse_ms/cache_60k")
    parser.add_argument("--exp-dir", default="results/inverse_ms/exp_60k")
    args = parser.parse_args()
    run_reranker_and_analysis(args.cache_dir, args.exp_dir)
