"""
Comprehensive evaluation suite for Inverse MS (Spectrum -> Chemical Structure).

Evaluates:
1. Fingerprint prediction quality:
   - Mean Continuous Tanimoto (probabilistic Tanimoto)
   - Mean Binary Tanimoto (at optimal validation threshold)
   - Mean Cosine similarity
   - Bit-wise Macro AUROC & Macro F1 (on active bits)
   - Separate breakdown for ECFP4 (1024-bit) vs MACCS functional groups (166-bit)

2. Chemical Structure Identification (Candidate Retrieval):
   - Benchmark A (Formula Isomer Retrieval): Identify exact structure among all unique
     molecules sharing the same molecular formula (pool size >= 2).
   - Benchmark B (Nominal MW Retrieval): Identify exact structure among up to 100
     unique molecules sharing the same nominal MW.
   - Benchmark C (Open-Library Retrieval): Identify exact structure from the entire
     held-out test set (~6,000 unseen molecules) with NO formula/MW constraint.

3. Scoring functions for candidate ranking:
   - cosine: Cosine similarity between predicted FP probabilities and candidate binary FP
   - tanimoto: Probabilistic Tanimoto similarity
   - bayesian_llr: CSI:FingerID-inspired log-likelihood ratio using per-bit prior & accuracy
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def compute_fingerprint_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.4,
    ecfp_dim: int = 1024,
) -> Dict[str, float]:
    """Compute fingerprint prediction metrics."""
    yt = y_true.astype(np.float32)
    yp = np.clip(y_prob.astype(np.float32), 0.0, 1.0)

    # Continuous (probabilistic) Tanimoto per molecule
    inter_c = np.sum(yt * yp, axis=1)
    denom_c = np.sum(yt, axis=1) + np.sum(yp * yp, axis=1) - inter_c + 1e-8
    cont_tan = float(np.mean(inter_c / denom_c))

    # Binary Tanimoto at threshold
    yb = (yp >= threshold).astype(np.float32)
    inter_b = np.sum(yt * yb, axis=1)
    union_b = np.sum(yt, axis=1) + np.sum(yb, axis=1) - inter_b + 1e-8
    bin_tan = float(np.mean(inter_b / union_b))

    # Cosine similarity
    cos = float(
        np.mean(
            inter_c
            / (np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1) + 1e-8)
        )
    )

    # Bit-wise F1 (micro & macro on active bits with >= 10 positives)
    tp = np.sum(yt * yb, axis=0)
    fp = np.sum((1.0 - yt) * yb, axis=0)
    fn = np.sum(yt * (1.0 - yb), axis=0)
    micro_f1 = float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum() + 1e-8))

    pos_counts = yt.sum(axis=0)
    active = (pos_counts >= 10) & (pos_counts <= len(yt) - 10)
    bit_f1 = 2 * tp[active] / (2 * tp[active] + fp[active] + fn[active] + 1e-8)
    macro_f1 = float(np.mean(bit_f1))

    # Bit-wise Macro AUROC (sampled or full active bits)
    aucs = []
    ecfp_aucs = []
    maccs_aucs = []
    for b in np.where(active)[0]:
        try:
            a = roc_auc_score(yt[:, b], yp[:, b])
            aucs.append(a)
            if b < ecfp_dim:
                ecfp_aucs.append(a)
            else:
                maccs_aucs.append(a)
        except ValueError:
            pass

    # MACCS-only binary Tanimoto & micro F1
    yt_m = yt[:, ecfp_dim:]
    yb_m = yb[:, ecfp_dim:]
    inter_m = np.sum(yt_m * yb_m, axis=1)
    union_m = np.sum(yt_m, axis=1) + np.sum(yb_m, axis=1) - inter_m + 1e-8
    maccs_tan = float(np.mean(inter_m / union_m))

    return {
        "cont_tanimoto": cont_tan,
        "bin_tanimoto": bin_tan,
        "cosine": cos,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "macro_auroc": float(np.mean(aucs)) if aucs else 0.0,
        "ecfp_auroc": float(np.mean(ecfp_aucs)) if ecfp_aucs else 0.0,
        "maccs_auroc": float(np.mean(maccs_aucs)) if maccs_aucs else 0.0,
        "maccs_tanimoto": maccs_tan,
    }


def score_candidates(
    pred_prob: np.ndarray,
    cand_fps: np.ndarray,
    method: str = "bayesian_llr",
    bit_prior: Optional[np.ndarray] = None,
    bit_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Score candidate binary fingerprints (M, D) against a single predicted probability vector (D,).
    Also supports batched scoring when pred_prob is (N, D) -> returns (N, M).
    """
    p = np.clip(pred_prob.astype(np.float32), 1e-5, 1.0 - 1e-5)
    C = cand_fps.astype(np.float32)

    if method == "cosine":
        p_norm = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)
        c_norm = C / (np.linalg.norm(C, axis=-1, keepdims=True) + 1e-8)
        return p_norm @ c_norm.T

    elif method == "tanimoto":
        if p.ndim == 1:
            inter = C @ p
            denom = np.sum(C, axis=1) + np.sum(p * p) - inter + 1e-8
            return inter / denom
        else:
            inter = p @ C.T
            p_sq = np.sum(p * p, axis=1, keepdims=True)
            c_sum = np.sum(C, axis=1, keepdims=True).T
            return inter / (p_sq + c_sum - inter + 1e-8)

    elif method == "bce":
        # Direct Bernoulli log-likelihood: sum_k [ c_k log p_k + (1 - c_k) log(1 - p_k) ]
        # = sum_k c_k * log(p_k / (1 - p_k)) + const(p)
        logit = np.log(p / (1.0 - p))
        if bit_weight is not None:
            logit = logit * bit_weight
        return logit @ C.T

    elif method == "bayesian_llr":
        # CSI:FingerID-inspired log-likelihood ratio:
        # LLR(c_k | p_k) = c_k * log(p_k / pi_k) + (1 - c_k) * log((1 - p_k) / (1 - pi_k))
        #                = c_k * [log(p_k/(1-p_k)) - log(pi_k/(1-pi_k))] + const(p)
        # Note: subtracting the prior log-odds prevents common bits from dominating
        # and rewards matching rare informative substructures!
        if bit_prior is None:
            raise ValueError("bit_prior required for bayesian_llr")
        pi = np.clip(bit_prior.astype(np.float32), 1e-4, 1.0 - 1e-4)
        logit_p = np.log(p / (1.0 - p))
        logit_pi = np.log(pi / (1.0 - pi))
        w = logit_p - 0.5 * logit_pi  # damped prior correction (balances precision & specificity)
        if bit_weight is not None:
            w = w * bit_weight
        # Include the (1 - c_k) * log((1-p)/(1-pi)) term only via c_k coefficient difference!
        # Exact expansion: c_k * [log(p/pi) - log((1-p)/(1-pi))] + const_independent_of_c
        # Wait: exact LLR coefficient on c_k is (logit_p - logit_pi)!
        # Using alpha * logit_pi allows tuning prior strength (alpha=1.0 is pure Bayes LLR, alpha=0.0 is pure BCE).
        return w @ C.T

    elif method == "bayesian_llr_full":
        if bit_prior is None:
            raise ValueError("bit_prior required for bayesian_llr_full")
        pi = np.clip(bit_prior.astype(np.float32), 1e-4, 1.0 - 1e-4)
        w = np.log(p / (1.0 - p)) - np.log(pi / (1.0 - pi))
        if bit_weight is not None:
            w = w * bit_weight
        return w @ C.T

    else:
        raise ValueError(f"Unknown scoring method: {method}")


def _binary_tanimoto_1_to_1(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.sum((a > 0) & (b > 0)))
    union = float(np.sum((a > 0) | (b > 0)))
    return inter / union if union > 0 else 0.0


def evaluate_retrieval(
    meta: pd.DataFrame,
    y_all: np.ndarray,
    test_indices: np.ndarray,
    test_probs: np.ndarray,
    method: str = "bayesian_llr",
    bit_prior: Optional[np.ndarray] = None,
    bit_weight: Optional[np.ndarray] = None,
    max_mw_cands: int = 100,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate chemical structure retrieval across 3 realistic benchmarks:
      A. Formula-constrained Isomer Retrieval (all unique molecules in dataset with same formula, pool >= 2)
      B. Nominal-MW Retrieval (up to 100 unique molecules sharing the same integer MW)
      C. Open-Library Retrieval (all held-out test molecules, no formula/MW info)
    """
    rng = np.random.default_rng(seed)

    # Index all molecules by formula and nominal MW
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx)
        mw_to_idx.setdefault(int(m), []).append(idx)

    # --- Benchmark A: Formula Isomer Retrieval ---
    iso_ranks = []
    iso_tan1 = []
    iso_pool_sizes = []

    for local_i, global_i in enumerate(test_indices):
        f = formulas[global_i]
        pool = formula_to_idx.get(f, [])
        if len(pool) < 2:
            continue
        pool_arr = np.asarray(pool, dtype=np.int64)
        cand_fps = y_all[pool_arr]
        scores = score_candidates(
            test_probs[local_i], cand_fps, method=method, bit_prior=bit_prior, bit_weight=bit_weight
        )
        # Rank of true molecule (global_i)
        true_pos = int(np.where(pool_arr == global_i)[0][0])
        true_score = scores[true_pos]
        # Tie-safe rank (count strictly greater + 1)
        rank = int(np.sum(scores > true_score)) + 1
        top1_idx = int(np.argmax(scores))

        iso_ranks.append(rank)
        iso_tan1.append(_binary_tanimoto_1_to_1(y_all[global_i], cand_fps[top1_idx]))
        iso_pool_sizes.append(len(pool))

    iso_ranks_arr = np.asarray(iso_ranks, dtype=np.float32)

    # --- Benchmark B: Nominal MW Retrieval (up to max_mw_cands candidates) ---
    mw_ranks = []
    mw_tan1 = []
    for local_i, global_i in enumerate(test_indices):
        m = int(nom_mws[global_i])
        pool = mw_to_idx.get(m, [])
        if len(pool) < 2:
            continue
        if len(pool) > max_mw_cands:
            # Ensure true molecule is included + (max_mw_cands - 1) random others
            others = [x for x in pool if x != global_i]
            sampled = rng.choice(others, size=max_mw_cands - 1, replace=False)
            pool_arr = np.concatenate([[global_i], sampled])
        else:
            pool_arr = np.asarray(pool, dtype=np.int64)

        cand_fps = y_all[pool_arr]
        scores = score_candidates(
            test_probs[local_i], cand_fps, method=method, bit_prior=bit_prior, bit_weight=bit_weight
        )
        true_pos = int(np.where(pool_arr == global_i)[0][0])
        true_score = scores[true_pos]
        rank = int(np.sum(scores > true_score)) + 1
        top1_idx = int(np.argmax(scores))

        mw_ranks.append(rank)
        mw_tan1.append(_binary_tanimoto_1_to_1(y_all[global_i], cand_fps[top1_idx]))

    mw_ranks_arr = np.asarray(mw_ranks, dtype=np.float32)

    # --- Benchmark C: Open-Library Retrieval (all held-out test molecules) ---
    test_fps = y_all[test_indices]
    n_test = len(test_indices)
    open_ranks = np.empty(n_test, dtype=np.int32)
    open_tan1 = np.empty(n_test, dtype=np.float32)

    batch = 512
    for start in range(0, n_test, batch):
        end = min(n_test, start + batch)
        sim = score_candidates(
            test_probs[start:end], test_fps, method=method, bit_prior=bit_prior, bit_weight=bit_weight
        )
        for j in range(end - start):
            row = sim[j]
            idx_true = start + j
            open_ranks[idx_true] = int(np.sum(row > row[idx_true])) + 1
            top1 = int(np.argmax(row))
            open_tan1[idx_true] = _binary_tanimoto_1_to_1(test_fps[idx_true], test_fps[top1])

    return {
        # Formula Isomer Retrieval
        "iso_n": len(iso_ranks),
        "iso_med_pool": float(np.median(iso_pool_sizes)) if iso_pool_sizes else 0.0,
        "iso_top1": float(np.mean(iso_ranks_arr == 1)),
        "iso_top5": float(np.mean(iso_ranks_arr <= 5)),
        "iso_top10": float(np.mean(iso_ranks_arr <= 10)),
        "iso_mrr": float(np.mean(1.0 / iso_ranks_arr)),
        "iso_tan1": float(np.mean(iso_tan1)),
        # Nominal MW Retrieval
        "mw_n": len(mw_ranks),
        "mw_top1": float(np.mean(mw_ranks_arr == 1)),
        "mw_top5": float(np.mean(mw_ranks_arr <= 5)),
        "mw_top10": float(np.mean(mw_ranks_arr <= 10)),
        "mw_mrr": float(np.mean(1.0 / mw_ranks_arr)),
        "mw_tan1": float(np.mean(mw_tan1)),
        # Open-Library Retrieval (no formula/MW)
        "open_n": n_test,
        "open_top1": float(np.mean(open_ranks == 1)),
        "open_top10": float(np.mean(open_ranks <= 10)),
        "open_top50": float(np.mean(open_ranks <= 50)),
        "open_mrr": float(np.mean(1.0 / open_ranks)),
        "open_tan1": float(np.mean(open_tan1)),
    }
