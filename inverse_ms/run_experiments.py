"""
Systematic experiment & verification suite for Inverse MS (Spectrum -> Structure).

Runs controlled experiments on the exact same leak-free IK14-disjoint split:
  Exp 1: Baseline (V1 Raw Binned Spectrum + Multi-Output Ridge)
  Exp 2: Domain Feature Engineering (V2 EI-MS Domain Features + Multi-Output Ridge)
  Exp 3: Non-Linear Kernel (V2 + Nystrom RBF Kernel Ridge)
  Exp 4: Deep Residual MLP (V2 + ResNetMLPFP trained with exact BCE & peak dropout)
  Exp 5: Scoring Function Ablation (Cosine vs Tanimoto vs BCE vs Bayesian LLR vs Weighted Bayesian LLR)
  Exp 6: Diverse Ensemble (2x ResNetMLPFP + NystromKernelFP) with validation-tuned weights
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np

from inverse_ms.data_pipeline import load_dataset
from inverse_ms.features import extract_v1_baseline, extract_v2_domain
from inverse_ms.metrics import compute_fingerprint_metrics, evaluate_retrieval
from inverse_ms.models import (
    MultiOutputRidgeFP,
    NystromKernelFP,
    ResNetMLPFP,
    compute_bit_reliability_weights,
)


def find_best_threshold(y_val: np.ndarray, y_prob: np.ndarray) -> float:
    best_th, best_tan = 0.4, -1.0
    yt = y_val.astype(np.float32)
    for th in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        yb = (y_prob >= th).astype(np.float32)
        inter = np.sum(yt * yb, axis=1)
        union = np.sum(yt, axis=1) + np.sum(yb, axis=1) - inter + 1e-8
        tan = float(np.mean(inter / union))
        if tan > best_tan:
            best_tan = tan
            best_th = th
    return best_th


def print_summary_row(name: str, fp_m: Dict[str, float], ret_m: Dict[str, float]):
    print(
        f"  [{name}]\n"
        f"    FP   | cTan={fp_m['cont_tanimoto']:.4f} | bTan={fp_m['bin_tanimoto']:.4f} | "
        f"Cos={fp_m['cosine']:.4f} | MacroAUC={fp_m['macro_auroc']:.4f} "
        f"(ECFP={fp_m['ecfp_auroc']:.4f}, MACCS={fp_m['maccs_auroc']:.4f}) | "
        f"MACCS-Tan={fp_m['maccs_tanimoto']:.4f}\n"
        f"    Iso  | Top-1={ret_m['iso_top1']*100:5.2f}% | Top-5={ret_m['iso_top5']*100:5.2f}% | "
        f"Top-10={ret_m['iso_top10']*100:5.2f}% | MRR={ret_m['iso_mrr']:.4f} | "
        f"Tan@1={ret_m['iso_tan1']:.4f} (n={ret_m['iso_n']}, med_pool={ret_m['iso_med_pool']:.0f})\n"
        f"    MW   | Top-1={ret_m['mw_top1']*100:5.2f}% | Top-5={ret_m['mw_top5']*100:5.2f}% | "
        f"Top-10={ret_m['mw_top10']*100:5.2f}% | MRR={ret_m['mw_mrr']:.4f} | "
        f"Tan@1={ret_m['mw_tan1']:.4f} (n={ret_m['mw_n']})\n"
        f"    Open | Top-1={ret_m['open_top1']*100:5.2f}% | Top-10={ret_m['open_top10']*100:5.2f}% | "
        f"Top-50={ret_m['open_top50']*100:5.2f}% | Tan@1={ret_m['open_tan1']:.4f} (pool={ret_m['open_n']})"
    )


def run_all(cache_dir: str, out_dir: str, run_ensemble: bool = True):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading leak-free dataset from {cache_dir} ===")
    meta, indptr, mz, intensity, y_all = load_dataset(cache_dir)
    tr_idx = np.where(meta["split"].values == "train")[0]
    va_idx = np.where(meta["split"].values == "val")[0]
    te_idx = np.where(meta["split"].values == "test")[0]
    print(f"Loaded N={len(meta)} (train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}), FP dim={y_all.shape[1]}")

    Y_tr, Y_va, Y_te = y_all[tr_idx], y_all[va_idx], y_all[te_idx]
    bit_prior = Y_tr.mean(axis=0).astype(np.float32)

    results = {}

    # ------------------------------------------------------------------
    # Exp 1: Baseline (V1 Raw Binned Spectrum + Ridge)
    # ------------------------------------------------------------------
    print("\n=== Exp 1: Baseline (V1 Raw Spectrum 650d + Multi-Output Ridge) ===")
    t0 = time.time()
    X_v1 = extract_v1_baseline(indptr, mz, intensity, max_mz=650)
    print(f"  Extracted V1 features {X_v1.shape} in {time.time() - t0:.2f}s")
    m1 = MultiOutputRidgeFP(alpha=10.0).fit(X_v1[tr_idx], Y_tr)
    p1_va = m1.predict_proba(X_v1[va_idx])
    p1_te = m1.predict_proba(X_v1[te_idx])
    th1 = find_best_threshold(Y_va, p1_va)
    fp1 = compute_fingerprint_metrics(Y_te, p1_te, threshold=th1)
    ret1_cos = evaluate_retrieval(meta, y_all, te_idx, p1_te, method="cosine")
    ret1_tan = evaluate_retrieval(meta, y_all, te_idx, p1_te, method="tanimoto")
    print_summary_row("Exp1_Baseline_V1_Ridge (Tanimoto)", fp1, ret1_tan)
    results["exp1_baseline_v1_ridge"] = {
        "fp": fp1,
        "retrieval_cosine": ret1_cos,
        "retrieval_tanimoto": ret1_tan,
        "threshold": th1,
    }
    del X_v1, m1, p1_va, p1_te

    # ------------------------------------------------------------------
    # Extract V2 EI-MS Domain Features
    # ------------------------------------------------------------------
    print("\n=== Extracting V2 EI-MS Domain Features (1864d) ===")
    t0 = time.time()
    X_v2 = extract_v2_domain(indptr, mz, intensity, max_mz=650, max_nl=300, max_diff=200)
    print(f"  Extracted V2 features {X_v2.shape} in {time.time() - t0:.2f}s")

    # ------------------------------------------------------------------
    # Exp 2: V2 Domain Features + Multi-Output Ridge
    # ------------------------------------------------------------------
    print("\n=== Exp 2: V2 Domain Features (1864d) + Multi-Output Ridge ===")
    t0 = time.time()
    m2 = MultiOutputRidgeFP(alpha=25.0).fit(X_v2[tr_idx], Y_tr)
    p2_va = m2.predict_proba(X_v2[va_idx])
    p2_te = m2.predict_proba(X_v2[te_idx])
    th2 = find_best_threshold(Y_va, p2_va)
    fp2 = compute_fingerprint_metrics(Y_te, p2_te, threshold=th2)
    ret2_tan = evaluate_retrieval(meta, y_all, te_idx, p2_te, method="tanimoto")
    print(f"  Fit & eval in {time.time() - t0:.1f}s")
    print_summary_row("Exp2_V2_Ridge (Tanimoto)", fp2, ret2_tan)
    results["exp2_v2_ridge"] = {"fp": fp2, "retrieval_tanimoto": ret2_tan, "threshold": th2}
    del m2

    # ------------------------------------------------------------------
    # Exp 3: V2 Domain Features + Nystrom RBF Kernel Ridge
    # ------------------------------------------------------------------
    print("\n=== Exp 3: V2 Domain Features + Nystrom RBF Kernel (2500d) ===")
    t0 = time.time()
    m3 = NystromKernelFP(n_components=2500, kernel="rbf", alpha=3.0, seed=42).fit(X_v2[tr_idx], Y_tr)
    p3_va = m3.predict_proba(X_v2[va_idx])
    p3_te = m3.predict_proba(X_v2[te_idx])
    th3 = find_best_threshold(Y_va, p3_va)
    fp3 = compute_fingerprint_metrics(Y_te, p3_te, threshold=th3)
    w3 = compute_bit_reliability_weights(Y_va, p3_va, power=1.5)
    ret3_tan = evaluate_retrieval(meta, y_all, te_idx, p3_te, method="tanimoto")
    ret3_llr = evaluate_retrieval(
        meta, y_all, te_idx, p3_te, method="bayesian_llr", bit_prior=bit_prior, bit_weight=w3
    )
    print(f"  Fit & eval in {time.time() - t0:.1f}s")
    print_summary_row("Exp3_V2_NystromRBF (Tanimoto)", fp3, ret3_tan)
    print_summary_row("Exp3_V2_NystromRBF (Weighted BayesLLR)", fp3, ret3_llr)
    results["exp3_v2_nystrom_rbf"] = {
        "fp": fp3,
        "retrieval_tanimoto": ret3_tan,
        "retrieval_weighted_llr": ret3_llr,
        "threshold": th3,
    }
    del m3

    # ------------------------------------------------------------------
    # Exp 4: Deep Residual MLP (Exact BCE + Peak Dropout)
    # ------------------------------------------------------------------
    print("\n=== Exp 4: V2 Domain Features + Deep ResNet-MLP (H=1024, 2 ResBlocks, BCE) ===")
    m4 = ResNetMLPFP(
        in_dim=X_v2.shape[1],
        out_dim=y_all.shape[1],
        hidden_dim=1024,
        n_blocks=2,
        dropout=0.20,
        input_dropout=0.08,
        lr=2.5e-3,
        weight_decay=1e-4,
        batch_size=512,
        epochs=28,
        patience=5,
        seed=42,
    ).fit(X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va, verbose=True)

    p4_va = m4.predict_proba(X_v2[va_idx])
    p4_te = m4.predict_proba(X_v2[te_idx])
    th4 = find_best_threshold(Y_va, p4_va)
    fp4 = compute_fingerprint_metrics(Y_te, p4_te, threshold=th4)

    # Save best single model checkpoint
    m4.save(str(out_path / "resnet_mlp_v2_h1024.npz"))

    # ------------------------------------------------------------------
    # Exp 5: Scoring Function Ablation on ResNet-MLP
    # ------------------------------------------------------------------
    print("\n=== Exp 5: Scoring Function Ablation (on ResNet-MLP predictions) ===")
    w4 = compute_bit_reliability_weights(Y_va, p4_va, power=1.5)
    ret4_cos = evaluate_retrieval(meta, y_all, te_idx, p4_te, method="cosine")
    ret4_tan = evaluate_retrieval(meta, y_all, te_idx, p4_te, method="tanimoto")
    ret4_bce = evaluate_retrieval(meta, y_all, te_idx, p4_te, method="bce")
    ret4_llr = evaluate_retrieval(meta, y_all, te_idx, p4_te, method="bayesian_llr", bit_prior=bit_prior)
    ret4_wllr = evaluate_retrieval(
        meta, y_all, te_idx, p4_te, method="bayesian_llr", bit_prior=bit_prior, bit_weight=w4
    )
    ret4_wllr_full = evaluate_retrieval(
        meta, y_all, te_idx, p4_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w4
    )

    print_summary_row("Exp4_ResNetMLP (Cosine)", fp4, ret4_cos)
    print_summary_row("Exp4_ResNetMLP (Tanimoto)", fp4, ret4_tan)
    print_summary_row("Exp4_ResNetMLP (BCE Log-Lik)", fp4, ret4_bce)
    print_summary_row("Exp4_ResNetMLP (Bayesian LLR)", fp4, ret4_llr)
    print_summary_row("Exp4_ResNetMLP (Weighted BayesLLR)", fp4, ret4_wllr)
    print_summary_row("Exp4_ResNetMLP (Weighted Full BayesLLR)", fp4, ret4_wllr_full)

    results["exp4_resnet_mlp_h1024"] = {
        "fp": fp4,
        "threshold": th4,
        "history": m4.history,
        "scoring_ablation": {
            "cosine": ret4_cos,
            "tanimoto": ret4_tan,
            "bce": ret4_bce,
            "bayesian_llr": ret4_llr,
            "weighted_bayesian_llr": ret4_wllr,
            "weighted_full_bayesian_llr": ret4_wllr_full,
        },
    }

    # ------------------------------------------------------------------
    # Exp 6: Diverse Ensemble (ResNet-H1024 + Deeper ResNet-H1280 + Nystrom RBF)
    # ------------------------------------------------------------------
    if run_ensemble:
        print("\n=== Exp 6: Training 2nd Diverse ResNet-MLP (H=768, 3 ResBlocks, seed=123) ===")
        m5 = ResNetMLPFP(
            in_dim=X_v2.shape[1],
            out_dim=y_all.shape[1],
            hidden_dim=768,
            n_blocks=3,
            dropout=0.22,
            input_dropout=0.10,
            lr=2.5e-3,
            weight_decay=1.5e-4,
            batch_size=512,
            epochs=32,
            patience=5,
            seed=123,
        ).fit(X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va, verbose=True)

        p5_va = m5.predict_proba(X_v2[va_idx])
        p5_te = m5.predict_proba(X_v2[te_idx])
        th5 = find_best_threshold(Y_va, p5_va)
        fp5 = compute_fingerprint_metrics(Y_te, p5_te, threshold=th5)
        w5 = compute_bit_reliability_weights(Y_va, p5_va, power=1.5)
        ret5_wllr = evaluate_retrieval(
            meta, y_all, te_idx, p5_te, method="bayesian_llr", bit_prior=bit_prior, bit_weight=w5
        )
        print_summary_row("Exp6a_ResNetMLP_H768_3B (Weighted BayesLLR)", fp5, ret5_wllr)
        m5.save(str(out_path / "resnet_mlp_v2_h768_3b.npz"))

        # Tune ensemble weights on Validation BCE
        print("\n=== Tuning Ensemble Weights on Validation Set ===")
        best_w = (0.45, 0.45, 0.10)
        best_bce = float("inf")
        Y_va32 = Y_va.astype(np.float32)
        for w_m4 in [0.35, 0.40, 0.45, 0.50]:
            for w_m5 in [0.35, 0.40, 0.45, 0.50, 0.55]:
                w_k = round(1.0 - w_m4 - w_m5, 2)
                if w_k < 0.0 or w_k > 0.25:
                    continue
                p_ens = np.clip(w_m4 * p4_va + w_m5 * p5_va + w_k * p3_va, 1e-5, 1.0 - 1e-5)
                bce = float(-np.mean(Y_va32 * np.log(p_ens) + (1.0 - Y_va32) * np.log(1.0 - p_ens)))
                if bce < best_bce:
                    best_bce = bce
                    best_w = (w_m4, w_m5, w_k)

        print(f"  Best Val weights (ResNet1024, ResNet1280, NystromRBF) = {best_w} (val_bce={best_bce:.4f})")
        p_ens_va = np.clip(best_w[0] * p4_va + best_w[1] * p5_va + best_w[2] * p3_va, 1e-5, 1.0 - 1e-5)
        p_ens_te = np.clip(best_w[0] * p4_te + best_w[1] * p5_te + best_w[2] * p3_te, 1e-5, 1.0 - 1e-5)

        th_ens = find_best_threshold(Y_va, p_ens_va)
        fp_ens = compute_fingerprint_metrics(Y_te, p_ens_te, threshold=th_ens)
        w_ens = compute_bit_reliability_weights(Y_va, p_ens_va, power=1.5)
        ret_ens_tan = evaluate_retrieval(meta, y_all, te_idx, p_ens_te, method="tanimoto")
        ret_ens_wllr = evaluate_retrieval(
            meta, y_all, te_idx, p_ens_te, method="bayesian_llr", bit_prior=bit_prior, bit_weight=w_ens
        )
        ret_ens_wllr_full = evaluate_retrieval(
            meta, y_all, te_idx, p_ens_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_ens
        )
        print_summary_row("Exp6b_Ensemble (Tanimoto)", fp_ens, ret_ens_tan)
        print_summary_row("Exp6b_Ensemble (Weighted BayesLLR)", fp_ens, ret_ens_wllr)
        print_summary_row("Exp6b_Ensemble (Weighted Full BayesLLR)", fp_ens, ret_ens_wllr_full)

        # Save ensemble calibration metadata (bit_prior & bit_weight)
        np.savez_compressed(
            out_path / "ensemble_calibration.npz",
            bit_prior=bit_prior,
            bit_weight=w_ens,
            weights=np.array(best_w, dtype=np.float32),
            threshold=np.array([th_ens], dtype=np.float32),
        )
        # Also save compact float16 test predictions for error analysis & reranker experiments
        np.savez_compressed(
            out_path / "test_predictions.npz",
            te_idx=te_idx,
            va_idx=va_idx,
            p_ens_va=p_ens_va.astype(np.float16),
            p_ens_te=p_ens_te.astype(np.float16),
        )

        results["exp6_resnet_h1280_3b"] = {
            "fp": fp5,
            "threshold": th5,
            "history": m5.history,
            "retrieval_weighted_llr": ret5_wllr,
        }
        results["exp6_ensemble"] = {
            "weights": list(best_w),
            "val_bce": best_bce,
            "threshold": th_ens,
            "fp": fp_ens,
            "retrieval_tanimoto": ret_ens_tan,
            "retrieval_weighted_llr": ret_ens_wllr,
            "retrieval_weighted_full_llr": ret_ens_wllr_full,
        }

    with open(out_path / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll experiment results saved to {out_path / 'experiment_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="results/inverse_ms/cache_60k")
    parser.add_argument("--out-dir", default="results/inverse_ms/exp_60k")
    parser.add_argument("--no-ensemble", action="store_true")
    args = parser.parse_args()
    run_all(args.cache_dir, args.out_dir, run_ensemble=not args.no_ensemble)
