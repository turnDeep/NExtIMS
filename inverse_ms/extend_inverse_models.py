"""
Step 3 (Part ②): Extend Inverse 3 Models (ResNetMLP, SpecCNNResNet, PeakSetTransformer)
from their saved 16-epoch checkpoints using Cosine Annealing Fine-Tuning (+12 epochs each,
total 28 epochs equivalent) with Early Stopping, then evaluate the upgraded Stage 1 Ensemble
on Full 10,000 Test!
"""

import argparse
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
    eval_transformer_val,
    predict_tabular_proba,
    predict_transformer_proba,
    print_block,
)


def extend_tabular(
    name: str,
    model: nn.Module,
    ckpt_in: Path,
    ckpt_out: Path,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    device: torch.device,
    extra_epochs: int = 12,
    batch_size: int = 512,
    lr: float = 3.5e-4,
):
    model.load_state_dict(torch.load(ckpt_in, map_location=device, weights_only=True))
    model = model.to(device)
    base_bce, base_ctan = eval_tabular_val(model, X_va, Y_va, device)
    print(f"\n=== Extending {name} (+{extra_epochs} ep, lr={lr}) | Start val_bce={base_bce:.4f}, val_cTan={base_ctan:.4f} ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_ep = (len(X_tr) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=extra_epochs * steps_per_ep, eta_min=lr * 0.03)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_bce = base_bce
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(777)
    no_imp = 0

    for ep in range(1, extra_epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(X_tr[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(Y_tr[idx]).to(device, non_blocking=True).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        vb, vc = eval_tabular_val(model, X_va, Y_va, device)
        mark = ""
        if vb < best_bce - 1e-5:
            best_bce = vb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, ckpt_out)
            no_imp = 0
            mark = "*"
        else:
            no_imp += 1
        print(f"  Ext Ep {ep:2d}/{extra_epochs} | val_bce={vb:.4f} | val_cTan={vc:.4f} | {time.time()-t_ep:.1f}s {mark}")
        if no_imp >= 4:
            print(f"  Early stopping at ext ep {ep}")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, ckpt_out)
    return model, best_bce


def extend_transformer(
    name: str,
    model: PeakSetTransformer,
    ckpt_in: Path,
    ckpt_out: Path,
    tr_idx, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, Y_all,
    device: torch.device,
    extra_epochs: int = 12,
    batch_size: int = 512,
    lr: float = 3.5e-4,
):
    model.load_state_dict(torch.load(ckpt_in, map_location=device, weights_only=True))
    model = model.to(device)
    base_bce, base_ctan = eval_transformer_val(model, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, Y_all, device)
    print(f"\n=== Extending {name} (+{extra_epochs} ep, lr={lr}) | Start val_bce={base_bce:.4f}, val_cTan={base_ctan:.4f} ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_ep = (len(tr_idx) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=extra_epochs * steps_per_ep, eta_min=lr * 0.03)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_bce = base_bce
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(777)
    no_imp = 0

    for ep in range(1, extra_epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(
                    torch.from_numpy(peak_mz[idx]).to(device, non_blocking=True),
                    torch.from_numpy(peak_int[idx]).to(device, non_blocking=True),
                    torch.from_numpy(peak_nl[idx]).to(device, non_blocking=True),
                    torch.from_numpy(peak_mask[idx]).to(device, non_blocking=True),
                    torch.from_numpy(stats_std[idx]).to(device, non_blocking=True),
                )
                loss = criterion(logits, torch.from_numpy(Y_all[idx]).to(device, non_blocking=True).float())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        vb, vc = eval_transformer_val(model, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, Y_all, device)
        mark = ""
        if vb < best_bce - 1e-5:
            best_bce = vb
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, ckpt_out)
            no_imp = 0
            mark = "*"
        else:
            no_imp += 1
        print(f"  Ext Ep {ep:2d}/{extra_epochs} | val_bce={vb:.4f} | val_cTan={vc:.4f} | {time.time()-t_ep:.1f}s {mark}")
        if no_imp >= 4:
            print(f"  Early stopping at ext ep {ep}")
            break

    model.load_state_dict(best_state)
    torch.save(best_state, ckpt_out)
    return model, best_bce


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-epochs", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(r"D:\NExtIMS_scale\exp_full")
    out_dir = Path(r"D:\NExtIMS_scale\exp_full_ext")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, indptr, mz, intensity, y_all = load_full_dataset(r"D:\NExtIMS_scale\cache_full")
    tr_idx = np.where(meta["split"].values == "train")[0]
    va_idx = np.where(meta["split"].values == "val")[0]
    te_idx = np.where(meta["split"].values == "test")[0]
    Y_tr, Y_va, Y_te = y_all[tr_idx], y_all[va_idx], y_all[te_idx]
    bit_prior = Y_tr.mean(axis=0).astype(np.float32)

    scaler = np.load(exp_dir / "v2_scaler.npz")
    X_v2 = extract_v2_domain(indptr, mz, intensity)
    X_v2 -= scaler["x_mean"]
    X_v2 /= scaler["x_std"]

    # 1. Extend Model A (DeepResNetMLP)
    m_res = DeepResNetMLP(1864, 2214, 1024, 3, dropout=0.18)
    m_res, bce_res = extend_tabular(
        "ModelA_ResNetMLP_Ext", m_res,
        exp_dir / "model_a_resnet_mlp.pt", out_dir / "model_a_resnet_mlp_ext.pt",
        X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va, device, extra_epochs=args.extra_epochs, batch_size=1024, lr=4e-4
    )
    p_res_va = predict_tabular_proba(m_res, X_v2[va_idx], device)
    p_res_te = predict_tabular_proba(m_res, X_v2[te_idx], device)
    del m_res; torch.cuda.empty_cache()

    # 2. Extend Model B (SpecCNNResNet)
    m_cnn = SpecCNNResNet(2214, dropout=0.20)
    m_cnn, bce_cnn = extend_tabular(
        "ModelB_SpecCNN_Ext", m_cnn,
        exp_dir / "model_b_spec_cnn.pt", out_dir / "model_b_spec_cnn_ext.pt",
        X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va, device, extra_epochs=args.extra_epochs, batch_size=512, lr=3.5e-4
    )
    p_cnn_va = predict_tabular_proba(m_cnn, X_v2[va_idx], device)
    p_cnn_te = predict_tabular_proba(m_cnn, X_v2[te_idx], device)
    del m_cnn; torch.cuda.empty_cache()

    stats_std = X_v2[:, -64:].copy()
    del X_v2

    # 3. Extend Model C (PeakSetTransformer)
    peak_mz, peak_int, peak_nl, peak_mask = extract_top_peaks(indptr, mz, intensity, max_peaks=64)
    m_trf = PeakSetTransformer(2214, d_model=192, nhead=6, num_layers=3, stat_dim=64, dropout=0.15)
    m_trf, bce_trf = extend_transformer(
        "ModelC_PeakTransformer_Ext", m_trf,
        exp_dir / "model_c_peak_transformer.pt", out_dir / "model_c_peak_transformer_ext.pt",
        tr_idx, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, y_all,
        device, extra_epochs=args.extra_epochs, batch_size=512, lr=3.5e-4
    )
    p_trf_va = predict_transformer_proba(m_trf, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, device)
    p_trf_te = predict_transformer_proba(m_trf, te_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, device)
    del m_trf; torch.cuda.empty_cache()

    # Tune Extended 3-Arch Ensemble on Val
    Y_va32 = Y_va.astype(np.float32)
    best_w, best_bce = (0.25, 0.50, 0.25), float("inf")
    for wa in np.linspace(0.15, 0.45, 7):
        for wb in np.linspace(0.35, 0.65, 7):
            wc = round(1.0 - wa - wb, 3)
            if wc < 0.10 or wc > 0.40:
                continue
            pe = np.clip(wa * p_res_va + wb * p_cnn_va + wc * p_trf_va, 1e-5, 1.0 - 1e-5)
            bce = float(-np.mean(Y_va32 * np.log(pe) + (1.0 - Y_va32) * np.log(1.0 - pe)))
            if bce < best_bce:
                best_bce = bce
                best_w = (round(float(wa), 3), round(float(wb), 3), round(float(wc), 3))

    p_ens_va = np.clip(best_w[0] * p_res_va + best_w[1] * p_cnn_va + best_w[2] * p_trf_va, 1e-5, 1.0 - 1e-5)
    p_ens_te = np.clip(best_w[0] * p_res_te + best_w[1] * p_cnn_te + best_w[2] * p_trf_te, 1e-5, 1.0 - 1e-5)
    w_ens = compute_bit_reliability_weights(Y_va, p_ens_va, power=1.5)
    fp_ens = compute_fingerprint_metrics(Y_te, p_ens_te, threshold=0.4, ecfp_dim=2048)
    ret_ens = evaluate_retrieval(meta, y_all, te_idx, p_ens_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_ens)

    print(f"\nExtended Inverse 3-Arch Weights={best_w} | Val BCE={best_bce:.4f} (prev 0.0348)")
    print_block("Extended_Inverse_3Arch (Full 10k Test)", fp_ens, ret_ens)

    np.savez_compressed(out_dir / "ensemble_calibration.npz", bit_prior=bit_prior, bit_weight=w_ens, weights=np.array(best_w, dtype=np.float32))
    summary = {
        "val_bce_res": bce_res, "val_bce_cnn": bce_cnn, "val_bce_trf": bce_trf,
        "ens_val_bce": best_bce, "weights": list(best_w), "fp": fp_ens, "ret_full10k": ret_ens,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open("results/inverse_ms/inverse_extended_verification.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to results/inverse_ms/inverse_extended_verification.json")


if __name__ == "__main__":
    main()
