"""
Approach 3 (Stage 2 & 3): Train Inverse Model A-Synth with PubChem 120k Synthetic Spectra
+ NIST17 236k Real Spectra, and directly compare against Model A (Real NIST17 only)
and the 3-Architecture Ensemble on the EXACT same Full 10,000 Test set!

Training Protocol (identical architecture to Model A: DeepResNetMLP H=1024, 3 ResBlocks):
  - Phase 1: Joint Pretraining on 355k (236k Real NIST17 + 120k Synthetic PubChem from EXP-V022/r04)
             for 10 epochs (lr=2.2e-3, bs=1024).
  - Phase 2: Real-Domain Fine-Tuning on 236k Real NIST17 only for 8 epochs (lr=6e-4, bs=1024)
             to eliminate any residual synthetic-to-real distribution shift!
"""

import json
import os
import sys
import time
from pathlib import Path

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import torch
import torch.nn as nn

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import compute_fingerprint_metrics, evaluate_retrieval
from inverse_ms.models import compute_bit_reliability_weights
from inverse_ms.torch_models import (
    DeepResNetMLP,
    PeakSetTransformer,
    SpecCNNResNet,
    extract_top_peaks,
)
from inverse_ms.train_full_gpu import (
    eval_tabular_val,
    init_output_bias,
    predict_tabular_proba,
    predict_transformer_proba,
    print_block,
)


def run_phase(
    label: str,
    model: nn.Module,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int = 42,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_ep = (len(X_tr) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.1)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    rng = np.random.default_rng(seed)

    best_bce = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(X_tr))
        tr_sum = 0.0
        for s in range(0, len(X_tr), batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(X_tr[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(Y_tr[idx]).to(device, non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_sum += float(loss.item()) * len(idx)

        val_bce, val_ctan = eval_tabular_val(model, X_va, Y_va, device, batch_size=1024)
        mark = ""
        if val_bce < best_bce - 1e-5:
            best_bce = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = "*"
        print(
            f"  [{label}] Ep {ep:2d}/{epochs} | tr_bce={tr_sum/len(X_tr):.4f} | "
            f"val_bce={val_bce:.4f} | val_cTan={val_ctan:.4f} | {time.time()-t_ep:.1f}s {mark}"
        )
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_bce


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(r"D:\NExtIMS_scale\exp_full")
    cache_dir = r"D:\NExtIMS_scale\cache_full"
    synth_file = Path(r"D:\NExtIMS_scale\pubchem_synth_120k\pubchem_synth_spectra.npz")

    print("=== Approach 3: Forward-to-Inverse Synthetic Augmentation Verification ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    tr_idx = np.where(meta["split"].values == "train")[0]
    va_idx = np.where(meta["split"].values == "val")[0]
    te_idx = np.where(meta["split"].values == "test")[0]

    scaler = np.load(exp_dir / "v2_scaler.npz")
    x_mean, x_std = scaler["x_mean"], scaler["x_std"]

    print("Extracting V2 features for Real NIST17 (256k)...")
    X_real = extract_v2_domain(indptr, mz, intensity)
    X_real -= x_mean
    X_real /= x_std

    print("Extracting V2 features for Synthetic PubChem (120k)...")
    syn = np.load(synth_file)
    X_syn = extract_v2_domain(syn["indptr"], syn["mz"], syn["intensity"])
    X_syn -= x_mean
    X_syn /= x_std
    Y_syn = np.unpackbits(syn["fp_packed"], axis=1)[:, :2214]
    print(f"  Real Train={len(tr_idx):,} | Synthetic PubChem={len(X_syn):,} | Combined={len(tr_idx)+len(X_syn):,}")

    X_comb = np.vstack([X_real[tr_idx], X_syn])
    Y_comb = np.vstack([y_all[tr_idx], Y_syn])
    del X_syn, Y_syn

    X_va, Y_va = X_real[va_idx], y_all[va_idx]
    X_te, Y_te = X_real[te_idx], y_all[te_idx]
    bit_prior = y_all[tr_idx].mean(axis=0).astype(np.float32)

    # Identical architecture to Model A (DeepResNetMLP H=1024, 3B)
    model = DeepResNetMLP(in_dim=1864, out_dim=2214, hidden_dim=1024, n_blocks=3, dropout=0.18).to(device)
    init_output_bias(model, y_all[tr_idx])

    print("\n--- Phase 1: Joint Pretraining (236k Real + 120k Synthetic = 356k, 10 epochs) ---")
    model, bce_p1 = run_phase("Phase1_356k", model, X_comb, Y_comb, X_va, Y_va, device, epochs=10, batch_size=1024, lr=2.2e-3, seed=42)
    del X_comb, Y_comb

    print("\n--- Phase 2: Real-Domain Fine-Tuning (236k Real NIST17 only, 8 epochs) ---")
    model, bce_p2 = run_phase("Phase2_FT236k", model, X_real[tr_idx], y_all[tr_idx], X_va, Y_va, device, epochs=8, batch_size=1024, lr=6.0e-4, seed=123)

    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, exp_dir / "model_a_synth_resnet_mlp.pt")

    # Standalone Evaluation on Full 10,000 Test
    p_syn_va = predict_tabular_proba(model, X_va, device)
    p_syn_te = predict_tabular_proba(model, X_te, device)
    w_syn = compute_bit_reliability_weights(Y_va, p_syn_va, power=1.5)
    fp_syn = compute_fingerprint_metrics(Y_te, p_syn_te, threshold=0.4, ecfp_dim=2048)
    ret_syn = evaluate_retrieval(meta, y_all, te_idx, p_syn_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_syn)
    print_block("ModelA_Synth (PubChem 120k Synth + NIST 236k FT | Full 10k Test)", fp_syn, ret_syn)
    del model
    torch.cuda.empty_cache()

    # Ensemble Evaluation: Compare existing 3-Arch vs (ModelA_Synth + ModelB CNN + ModelC Transformer)
    print("\n=== Evaluating Ensemble Upgrade (Replacing ModelA with ModelA_Synth) ===")
    m_cnn = SpecCNNResNet(out_dim=2214).to(device)
    m_cnn.load_state_dict(torch.load(exp_dir / "model_b_spec_cnn.pt", map_location=device, weights_only=True))
    p_cnn_va = predict_tabular_proba(m_cnn, X_va, device)
    p_cnn_te = predict_tabular_proba(m_cnn, X_te, device)
    del m_cnn
    torch.cuda.empty_cache()

    stats_std = X_real[:, -64:].copy()
    del X_real
    pmz, pint, pnl, pmask = extract_top_peaks(indptr, mz, intensity, max_peaks=64)
    m_trf = PeakSetTransformer(out_dim=2214, d_model=192, nhead=6, num_layers=3, stat_dim=64).to(device)
    m_trf.load_state_dict(torch.load(exp_dir / "model_c_peak_transformer.pt", map_location=device, weights_only=True))
    p_trf_va = predict_transformer_proba(m_trf, va_idx, pmz, pint, pnl, pmask, stats_std, device)
    p_trf_te = predict_transformer_proba(m_trf, te_idx, pmz, pint, pnl, pmask, stats_std, device)
    del m_trf
    torch.cuda.empty_cache()

    # Tune weights on Val BCE
    Y_va32 = Y_va.astype(np.float32)
    best_w, best_bce = (0.30, 0.45, 0.25), float("inf")
    for wa in np.linspace(0.15, 0.55, 9):
        for wb in np.linspace(0.25, 0.65, 9):
            wc = round(1.0 - wa - wb, 3)
            if wc < 0.05 or wc > 0.45:
                continue
            pe = np.clip(wa * p_syn_va + wb * p_cnn_va + wc * p_trf_va, 1e-5, 1.0 - 1e-5)
            bce = float(-np.mean(Y_va32 * np.log(pe) + (1.0 - Y_va32) * np.log(1.0 - pe)))
            if bce < best_bce:
                best_bce = bce
                best_w = (round(float(wa), 3), round(float(wb), 3), round(float(wc), 3))

    print(f"  Best Val Ensemble Weights (ModelA_Synth, 1D-CNN, Transformer) = {best_w} (val_bce={best_bce:.4f})")
    p_ens_va = np.clip(best_w[0] * p_syn_va + best_w[1] * p_cnn_va + best_w[2] * p_trf_va, 1e-5, 1.0 - 1e-5)
    p_ens_te = np.clip(best_w[0] * p_syn_te + best_w[1] * p_cnn_te + best_w[2] * p_trf_te, 1e-5, 1.0 - 1e-5)
    w_ens = compute_bit_reliability_weights(Y_va, p_ens_va, power=1.5)
    fp_ens = compute_fingerprint_metrics(Y_te, p_ens_te, threshold=0.4, ecfp_dim=2048)
    ret_ens = evaluate_retrieval(meta, y_all, te_idx, p_ens_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_ens)
    print_block("Ensemble_3Arch_with_ModelA_Synth (Full 10k Test)", fp_ens, ret_ens)

    out = {
        "n_synth_pubchem": int(len(syn["indptr"]) - 1),
        "val_bce_phase1": bce_p1,
        "val_bce_phase2_ft": bce_p2,
        "model_a_synth": {"fp": fp_syn, "ret_full10k": ret_syn},
        "ensemble_with_synth": {
            "weights": list(best_w),
            "val_bce": best_bce,
            "fp": fp_ens,
            "ret_full10k": ret_ens,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_file = Path("results/inverse_ms/approach3_synth_verification.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_file}")


if __name__ == "__main__":
    main()
