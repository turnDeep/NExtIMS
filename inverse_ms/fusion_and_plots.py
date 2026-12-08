"""
Exp 7b: Smooth Multi-Signal Fusion Scoring (Validation-tuned) + Summary Visualization.

Tests whether a smooth linear combination of complementary continuous similarity
signals (Weighted Full Bayesian LLR, Tanimoto, Cosine, BCE, ECFP/MACCS bit-mass
consistency, and M+2 isotope consistency) outperforms pure Weighted Full Bayesian LLR
without the quantization loss of shallow trees.
"""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from inverse_ms.data_pipeline import load_dataset
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates
from inverse_ms.reranker_and_analysis import precompute_candidate_chem_props


def compute_smooth_signals(
    p: np.ndarray,
    spec_stats: np.ndarray,
    cand_fps: np.ndarray,
    cand_props: np.ndarray,
    bit_prior: np.ndarray,
    bit_weight: np.ndarray,
) -> np.ndarray:
    """Return (M, 6) standardized-within-pool continuous signals."""
    s_fllr = score_candidates(p, cand_fps, "bayesian_llr_full", bit_prior, bit_weight)
    s_wllr = score_candidates(p, cand_fps, "bayesian_llr", bit_prior, bit_weight)
    s_tan = score_candidates(p, cand_fps, "tanimoto")
    s_cos = score_candidates(p, cand_fps, "cosine")

    # Bit-count consistency (negative abs error)
    pred_bits = float(np.sum(p))
    cand_bits = cand_props[:, 12] + cand_props[:, 13]
    s_bit_match = -np.abs(cand_bits - pred_bits)

    # M+2 isotope consistency (negative abs error)
    iso_p2 = float(spec_stats[19])
    s_iso_match = -np.abs(cand_props[:, 11] - iso_p2)

    raw = np.column_stack([s_fllr, s_wllr, s_tan, s_cos, s_bit_match, s_iso_match]).astype(np.float32)
    # Z-normalize each signal within candidate pool so weights are scale-invariant
    mu = raw.mean(axis=0, keepdims=True)
    sd = raw.std(axis=0, keepdims=True) + 1e-6
    return (raw - mu) / sd


def run_fusion_and_plots(cache_dir: str = "results/inverse_ms/cache_60k", exp_dir: str = "results/inverse_ms/exp_60k"):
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

    # Build validation listwise softmax objective (strictly on Val!)
    rng = np.random.default_rng(42)
    val_pools = []
    for local_i, global_i in enumerate(va_idx):
        pool = mw_to_idx.get(int(nom_mws[global_i]), [])
        if len(pool) < 2:
            continue
        if len(pool) > 100:
            others = [x for x in pool if x != global_i]
            pool_arr = np.concatenate([[global_i], rng.choice(others, size=99, replace=False)])
        else:
            pool_arr = np.asarray(pool, dtype=np.int64)
        sigs = compute_smooth_signals(
            p_va[local_i], spec_stats[global_i], y_all[pool_arr], cand_props[pool_arr], bit_prior, bit_weight
        )
        true_pos = int(np.where(pool_arr == global_i)[0][0])
        val_pools.append((sigs, true_pos))

    def listwise_nll(w):
        loss = 0.0
        for sigs, tp in val_pools:
            sc = sigs @ w
            sc = sc - np.max(sc)
            loss += -(sc[tp] - np.log(np.sum(np.exp(sc)) + 1e-12))
        return loss / len(val_pools) + 0.005 * float(np.sum(w * w))

    w0 = np.array([1.5, 0.5, 0.5, 0.5, 0.1, 0.1], dtype=np.float64)
    opt = minimize(listwise_nll, w0, method="BFGS")
    w_opt = opt.x.astype(np.float32)
    sig_names = ["w_full_llr", "w_damped_llr", "tanimoto", "cosine", "bit_mass", "m2_isotope"]
    print("Learned Smooth Fusion Weights (Val listwise NLL):")
    for nm, val in zip(sig_names, w_opt):
        print(f"  {nm:14s}: {val:+.4f}")

    # Evaluate on Held-Out Test (Iso & MW)
    def eval_fusion(pool_type: str):
        rng_e = np.random.default_rng(42)
        r_base, r_fus, t_base, t_fus = [], [], [], []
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
            true_pos = int(np.where(pool_arr == global_i)[0][0])

            s_b = score_candidates(p_te[local_i], cand_fps, "bayesian_llr_full", bit_prior, bit_weight)
            sigs = compute_smooth_signals(
                p_te[local_i], spec_stats[global_i], cand_fps, cand_props[pool_arr], bit_prior, bit_weight
            )
            s_f = sigs @ w_opt

            r_base.append(int(np.sum(s_b > s_b[true_pos])) + 1)
            r_fus.append(int(np.sum(s_f > s_f[true_pos])) + 1)
            t_base.append(_binary_tanimoto_1_to_1(y_all[global_i], cand_fps[int(np.argmax(s_b))]))
            t_fus.append(_binary_tanimoto_1_to_1(y_all[global_i], cand_fps[int(np.argmax(s_f))]))

        rb, rf = np.asarray(r_base, dtype=np.float32), np.asarray(r_fus, dtype=np.float32)
        return {
            "n": len(rf),
            "base_top1": float(np.mean(rb == 1)),
            "fus_top1": float(np.mean(rf == 1)),
            "fus_top5": float(np.mean(rf <= 5)),
            "fus_top10": float(np.mean(rf <= 10)),
            "base_mrr": float(np.mean(1.0 / rb)),
            "fus_mrr": float(np.mean(1.0 / rf)),
            "fus_tan1": float(np.mean(t_fus)),
        }

    iso_f = eval_fusion("iso")
    mw_f = eval_fusion("mw")
    print(
        f"\n[Exp 7b Smooth Fusion - Held-Out Test]\n"
        f"  Iso (n={iso_f['n']}): Base Top-1={iso_f['base_top1']*100:.2f}% -> Fusion Top-1={iso_f['fus_top1']*100:.2f}% "
        f"| Top-5={iso_f['fus_top5']*100:.2f}% | MRR={iso_f['base_mrr']:.4f}->{iso_f['fus_mrr']:.4f} | Tan@1={iso_f['fus_tan1']:.4f}\n"
        f"  MW  (n={mw_f['n']}): Base Top-1={mw_f['base_top1']*100:.2f}% -> Fusion Top-1={mw_f['fus_top1']*100:.2f}% "
        f"| Top-5={mw_f['fus_top5']*100:.2f}% | MRR={mw_f['base_mrr']:.4f}->{mw_f['fus_mrr']:.4f} | Tan@1={mw_f['fus_tan1']:.4f}"
    )

    np.savez_compressed(exp_path / "fusion_weights.npz", weights=w_opt, names=np.array(sig_names))
    with open(exp_path / "fusion_results.json", "w", encoding="utf-8") as f:
        json.dump({"weights": dict(zip(sig_names, [float(x) for x in w_opt])), "iso": iso_f, "mw": mw_f}, f, indent=2)

    # ------------------------------------------------------------------
    # Generate compact high-DPI summary figure
    # ------------------------------------------------------------------
    with open(exp_path / "experiment_results.json", "r", encoding="utf-8") as f:
        er = json.load(f)
    with open(exp_path / "reranker_analysis.json", "r", encoding="utf-8") as f:
        ra = json.load(f)

    stages = [
        "Exp1\nV1+Ridge",
        "Exp2\nV2+Ridge",
        "Exp3\nNystrom\n+WLLR",
        "Exp4\nResNet\n+Tan",
        "Exp5\nResNet\n+FullLLR",
        "Exp6\nEnsemble\n+FullLLR",
        "Exp7b\nEnsemble\n+Fusion",
    ]
    iso_t1 = [
        er["exp1_baseline_v1_ridge"]["retrieval_tanimoto"]["iso_top1"] * 100,
        er["exp2_v2_ridge"]["retrieval_tanimoto"]["iso_top1"] * 100,
        er["exp3_v2_nystrom_rbf"]["retrieval_weighted_llr"]["iso_top1"] * 100,
        er["exp4_resnet_mlp_h1024"]["scoring_ablation"]["tanimoto"]["iso_top1"] * 100,
        er["exp4_resnet_mlp_h1024"]["scoring_ablation"]["weighted_full_bayesian_llr"]["iso_top1"] * 100,
        er["exp6_ensemble"]["retrieval_weighted_full_llr"]["iso_top1"] * 100,
        iso_f["fus_top1"] * 100,
    ]
    mw_t1 = [
        er["exp1_baseline_v1_ridge"]["retrieval_tanimoto"]["mw_top1"] * 100,
        er["exp2_v2_ridge"]["retrieval_tanimoto"]["mw_top1"] * 100,
        er["exp3_v2_nystrom_rbf"]["retrieval_weighted_llr"]["mw_top1"] * 100,
        er["exp4_resnet_mlp_h1024"]["scoring_ablation"]["tanimoto"]["mw_top1"] * 100,
        er["exp4_resnet_mlp_h1024"]["scoring_ablation"]["weighted_full_bayesian_llr"]["mw_top1"] * 100,
        er["exp6_ensemble"]["retrieval_weighted_full_llr"]["mw_top1"] * 100,
        mw_f["fus_top1"] * 100,
    ]
    open_t1 = [
        er["exp1_baseline_v1_ridge"]["retrieval_tanimoto"]["open_top1"] * 100,
        er["exp2_v2_ridge"]["retrieval_tanimoto"]["open_top1"] * 100,
        er["exp3_v2_nystrom_rbf"]["retrieval_weighted_llr"]["open_top1"] * 100,
        er["exp4_resnet_mlp_h1024"]["scoring_ablation"]["tanimoto"]["open_top1"] * 100,
        er["exp4_resnet_mlp_h1024"]["scoring_ablation"]["weighted_full_bayesian_llr"]["open_top1"] * 100,
        er["exp6_ensemble"]["retrieval_weighted_full_llr"]["open_top1"] * 100,
        er["exp6_ensemble"]["retrieval_weighted_full_llr"]["open_top1"] * 100,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=130)

    x = np.arange(len(stages))
    axes[0].plot(x, iso_t1, marker="o", linewidth=2.2, label="Formula Isomer Top-1")
    axes[0].plot(x, mw_t1, marker="s", linewidth=2.2, label="Nominal MW (<=100) Top-1")
    axes[0].plot(x, open_t1, marker="^", linewidth=2.2, label="Open Library (5,971) Top-1")
    for xi, yi in zip(x, iso_t1):
        axes[0].annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    for xi, yi in zip(x, mw_t1):
        axes[0].annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, fontsize=8)
    axes[0].set_ylabel("Top-1 Accuracy (%)")
    axes[0].set_title("Iterative Model Improvement (Unseen 2D Structures)")
    axes[0].set_ylim(0, 82)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Panel 2: MW-stratified Isomer Top-1 & Tan@1
    mw_bins = list(ra["stratified_mw"].keys())
    b_t1 = [ra["stratified_mw"][k]["top1"] * 100 for k in mw_bins]
    b_t5 = [ra["stratified_mw"][k]["top5"] * 100 for k in mw_bins]
    b_tan = [ra["stratified_mw"][k]["tan1"] * 100 for k in mw_bins]
    xb = np.arange(len(mw_bins))
    w_bar = 0.27
    axes[1].bar(xb - w_bar, b_t1, width=w_bar, label="Isomer Top-1 (%)")
    axes[1].bar(xb, b_t5, width=w_bar, label="Isomer Top-5 (%)")
    axes[1].bar(xb + w_bar, b_tan, width=w_bar, label="Tanimoto@1 x100")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(mw_bins, fontsize=8.5)
    axes[1].set_xlabel("Molecular Weight Range (Da)")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Stratified Performance by Molecular Weight")
    axes[1].set_ylim(0, 108)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    fig_path = exp_path / "benchmark_summary.png"
    plt.savefig(fig_path)
    plt.close(fig)
    print(f"Saved summary chart to {fig_path}")


if __name__ == "__main__":
    run_fusion_and_plots()
