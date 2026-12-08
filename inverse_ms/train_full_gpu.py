"""
Full-Scale GPU Training & Verification Suite (256k unique molecules, 2,214-bit FP, GTX 1650 Ti AMP).

Trains and evaluates 3 genuinely diverse deep architectures on the exact same leak-free split:
  - Model A: DeepResNetMLP (V2 1864d -> 2214-bit, H=1536, 4 Pre-LN ResBlocks)
  - Model B: SpecCNNResNet (Multi-Scale 1D-CNN + SE + Neutral-Loss CNN + Domain Fusion)
  - Model C: PeakSetTransformer (Top-64 Peak Set + Sinusoidal m/z & NL + 4-layer Self-Attention)
  - Model E: Heterogeneous 3-Architecture Ensemble (validation-optimized weights)

Evaluates on BOTH:
  1. Exact 60k-reference test molecules (5,971 unseen IK14s) -> Direct, apples-to-apples scaling
     comparison against the 60k CPU models (and evaluated against BOTH the 60k-sized Open pool
     AND the full 256k-molecule candidate database!).
  2. Full 10,000 held-out unseen test molecules against the entire 256k candidate library!
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure D:\NExtIMS_scale\pylibs is importable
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


def init_output_bias(model: nn.Module, y_train: np.ndarray):
    priors = np.clip(y_train.mean(axis=0).astype(np.float32), 1e-4, 1.0 - 1e-4)
    bias = np.log(priors / (1.0 - priors)).astype(np.float32)
    with torch.no_grad():
        if isinstance(model.head, nn.Linear):
            model.head.bias.copy_(torch.from_numpy(bias))
        elif isinstance(model.head, nn.Sequential):
            last = model.head[-1]
            if isinstance(last, nn.Linear):
                last.bias.copy_(torch.from_numpy(bias))


def train_tabular_gpu_model(
    name: str,
    model: nn.Module,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    ckpt_path: str = "",
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    t0 = time.time()
    init_output_bias(model, Y_tr)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training {name} ({n_params:.2f}M params, N_tr={len(X_tr)}, bs={batch_size}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = (len(X_tr) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.08
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_bce = float("inf")
    best_state = None
    no_imp = 0
    history = []
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(X_tr))
        tr_loss_sum = 0.0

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
            tr_loss_sum += float(loss.item()) * len(idx)

        # Validation
        val_bce, val_ctan = eval_tabular_val(model, X_va, Y_va, device, batch_size=1024)
        tr_bce = tr_loss_sum / len(X_tr)
        history.append({"epoch": ep, "tr_bce": tr_bce, "val_bce": val_bce, "val_ctan": val_ctan})

        if val_bce < best_val_bce - 1e-5:
            best_val_bce = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            mark = "*"
        else:
            no_imp += 1
            mark = ""

        if ep <= 5 or ep % 5 == 0 or mark == "*" or no_imp >= patience:
            print(
                f"  Ep {ep:2d}/{epochs} | tr_bce={tr_bce:.4f} | val_bce={val_bce:.4f} | "
                f"val_cTan={val_ctan:.4f} | {time.time() - t_ep:.1f}s {mark}"
            )
        if no_imp >= patience:
            print(f"  Early stopping at epoch {ep} (best val_bce={best_val_bce:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if ckpt_path:
            torch.save(best_state, ckpt_path)
    print(f"  {name} done in {time.time() - t0:.1f}s (best val_bce={best_val_bce:.4f})")
    return model, history


@torch.no_grad()
def eval_tabular_val(model: nn.Module, X_va: np.ndarray, Y_va: np.ndarray, device: torch.device, batch_size: int = 1024):
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    tan_sum = 0.0
    n = len(X_va)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = torch.from_numpy(X_va[s:e]).to(device)
        yb = torch.from_numpy(Y_va[s:e].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(xb)
        logits_f = logits.float()
        total_loss += float(criterion(logits_f, yb).item())
        p = torch.sigmoid(logits_f)
        inter = (yb * p).sum(dim=1)
        denom = yb.sum(dim=1) + (p * p).sum(dim=1) - inter + 1e-8
        tan_sum += float((inter / denom).sum().item())
    return total_loss / (n * Y_va.shape[1]), tan_sum / n


@torch.no_grad()
def predict_tabular_proba(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    n = len(X)
    out = []
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = torch.from_numpy(X[s:e]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(xb)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(out).astype(np.float32)


def train_transformer_gpu(
    name: str,
    model: PeakSetTransformer,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    peak_nl: np.ndarray,
    peak_mask: np.ndarray,
    stats_std: np.ndarray,
    Y_all: np.ndarray,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    ckpt_path: str = "",
):
    t0 = time.time()
    init_output_bias(model, Y_all[tr_idx])
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training {name} ({n_params:.2f}M params, N_tr={len(tr_idx)}, bs={batch_size}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = (len(tr_idx) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.08
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_bce = float("inf")
    best_state = None
    no_imp = 0
    history = []
    rng = np.random.default_rng(123)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        tr_loss_sum = 0.0

        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            bmz = torch.from_numpy(peak_mz[idx]).to(device, non_blocking=True)
            bint = torch.from_numpy(peak_int[idx]).to(device, non_blocking=True)
            bnl = torch.from_numpy(peak_nl[idx]).to(device, non_blocking=True)
            bmk = torch.from_numpy(peak_mask[idx]).to(device, non_blocking=True)
            bst = torch.from_numpy(stats_std[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(Y_all[idx]).to(device, non_blocking=True).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(bmz, bint, bnl, bmk, bst)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss_sum += float(loss.item()) * len(idx)

        val_bce, val_ctan = eval_transformer_val(
            model, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, Y_all, device
        )
        tr_bce = tr_loss_sum / len(tr_idx)
        history.append({"epoch": ep, "tr_bce": tr_bce, "val_bce": val_bce, "val_ctan": val_ctan})

        if val_bce < best_val_bce - 1e-5:
            best_val_bce = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            mark = "*"
        else:
            no_imp += 1
            mark = ""

        if ep <= 5 or ep % 5 == 0 or mark == "*" or no_imp >= patience:
            print(
                f"  Ep {ep:2d}/{epochs} | tr_bce={tr_bce:.4f} | val_bce={val_bce:.4f} | "
                f"val_cTan={val_ctan:.4f} | {time.time() - t_ep:.1f}s {mark}"
            )
        if no_imp >= patience:
            print(f"  Early stopping at epoch {ep} (best val_bce={best_val_bce:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if ckpt_path:
            torch.save(best_state, ckpt_path)
    print(f"  {name} done in {time.time() - t0:.1f}s (best val_bce={best_val_bce:.4f})")
    return model, history


@torch.no_grad()
def eval_transformer_val(model, idx_arr, peak_mz, peak_int, peak_nl, peak_mask, stats_std, Y_all, device, batch_size=512):
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    tan_sum = 0.0
    n = len(idx_arr)
    for s in range(0, n, batch_size):
        idx = idx_arr[s : s + batch_size]
        bmz = torch.from_numpy(peak_mz[idx]).to(device)
        bint = torch.from_numpy(peak_int[idx]).to(device)
        bnl = torch.from_numpy(peak_nl[idx]).to(device)
        bmk = torch.from_numpy(peak_mask[idx]).to(device)
        bst = torch.from_numpy(stats_std[idx]).to(device)
        yb = torch.from_numpy(Y_all[idx].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(bmz, bint, bnl, bmk, bst)
        logits_f = logits.float()
        total_loss += float(criterion(logits_f, yb).item())
        p = torch.sigmoid(logits_f)
        inter = (yb * p).sum(dim=1)
        denom = yb.sum(dim=1) + (p * p).sum(dim=1) - inter + 1e-8
        tan_sum += float((inter / denom).sum().item())
    return total_loss / (n * Y_all.shape[1]), tan_sum / n


@torch.no_grad()
def predict_transformer_proba(model, idx_arr, peak_mz, peak_int, peak_nl, peak_mask, stats_std, device, batch_size=512):
    model.eval()
    out = []
    for s in range(0, len(idx_arr), batch_size):
        idx = idx_arr[s : s + batch_size]
        bmz = torch.from_numpy(peak_mz[idx]).to(device)
        bint = torch.from_numpy(peak_int[idx]).to(device)
        bnl = torch.from_numpy(peak_nl[idx]).to(device)
        bmk = torch.from_numpy(peak_mask[idx]).to(device)
        bst = torch.from_numpy(stats_std[idx]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(bmz, bint, bnl, bmk, bst)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(out).astype(np.float32)


def print_block(title: str, fp_m: Dict[str, float], ret_m: Dict[str, float]):
    print(
        f"  [{title}]\n"
        f"    FP   | cTan={fp_m['cont_tanimoto']:.4f} | bTan={fp_m['bin_tanimoto']:.4f} | "
        f"Cos={fp_m['cosine']:.4f} | MacroAUC={fp_m['macro_auroc']:.4f} "
        f"(ECFP2048={fp_m['ecfp_auroc']:.4f}, MACCS={fp_m['maccs_auroc']:.4f}) | MACCS-Tan={fp_m['maccs_tanimoto']:.4f}\n"
        f"    Iso  | Top-1={ret_m['iso_top1']*100:5.2f}% | Top-5={ret_m['iso_top5']*100:5.2f}% | "
        f"Top-10={ret_m['iso_top10']*100:5.2f}% | MRR={ret_m['iso_mrr']:.4f} | "
        f"Tan@1={ret_m['iso_tan1']:.4f} (n={ret_m['iso_n']}, med_pool={ret_m['iso_med_pool']:.0f})\n"
        f"    MW   | Top-1={ret_m['mw_top1']*100:5.2f}% | Top-5={ret_m['mw_top5']*100:5.2f}% | "
        f"Top-10={ret_m['mw_top10']*100:5.2f}% | MRR={ret_m['mw_mrr']:.4f} | "
        f"Tan@1={ret_m['mw_tan1']:.4f} (n={ret_m['mw_n']})\n"
        f"    Open | Top-1={ret_m['open_top1']*100:5.2f}% | Top-10={ret_m['open_top10']*100:5.2f}% | "
        f"Top-50={ret_m['open_top50']*100:5.2f}% | Tan@1={ret_m['open_tan1']:.4f} (pool={ret_m['open_n']})"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\cache_full")
    parser.add_argument("--out-dir", default=r"D:\NExtIMS_scale\exp_full")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # 1. Load Full 256k dataset
    t0 = time.time()
    meta, indptr, mz, intensity, y_all = load_full_dataset(args.cache_dir)
    tr_idx = np.where(meta["split"].values == "train")[0]
    va_idx = np.where(meta["split"].values == "val")[0]
    te_idx = np.where(meta["split"].values == "test")[0]
    ref_te_mask = meta["is_ref60k_test"].values[te_idx]
    ref_te_idx = te_idx[ref_te_mask]
    print(
        f"Loaded Full NIST17 N={len(meta)} in {time.time() - t0:.1f}s | "
        f"train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)} (ref60k_test={len(ref_te_idx)}), "
        f"FP dim={y_all.shape[1]}"
    )

    # 2. Extract V2 domain features (in-place standardization to save RAM)
    t_fe = time.time()
    X_v2 = extract_v2_domain(indptr, mz, intensity)
    x_mean = X_v2[tr_idx].mean(axis=0, keepdims=True)
    x_std = X_v2[tr_idx].std(axis=0, keepdims=True) + np.float32(1e-4)
    X_v2 -= x_mean
    X_v2 /= x_std
    np.savez_compressed(out_path / "v2_scaler.npz", x_mean=x_mean, x_std=x_std)
    print(f"Extracted & standardized V2 features {X_v2.shape} in {time.time() - t_fe:.1f}s")

    Y_tr = y_all[tr_idx]
    Y_va = y_all[va_idx]
    Y_te = y_all[te_idx]
    bit_prior = Y_tr.mean(axis=0).astype(np.float32)

    results = {}

    # ------------------------------------------------------------------
    # Model A: DeepResNetMLP (H=1024, 3 Pre-LN ResBlocks)
    # ------------------------------------------------------------------
    m_res = DeepResNetMLP(in_dim=X_v2.shape[1], out_dim=y_all.shape[1], hidden_dim=1024, n_blocks=3, dropout=0.18)
    m_res, hist_res = train_tabular_gpu_model(
        "ModelA_DeepResNetMLP_H1024_3B",
        m_res,
        X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va,
        device=device,
        epochs=args.epochs,
        batch_size=1024,
        lr=2.2e-3,
        ckpt_path=str(out_path / "model_a_resnet_mlp.pt"),
    )
    p_res_va = predict_tabular_proba(m_res, X_v2[va_idx], device)
    p_res_te = predict_tabular_proba(m_res, X_v2[te_idx], device)
    w_res = compute_bit_reliability_weights(Y_va, p_res_va, power=1.5)
    fp_res = compute_fingerprint_metrics(Y_te, p_res_te, threshold=0.4, ecfp_dim=2048)
    ret_res_full = evaluate_retrieval(
        meta, y_all, te_idx, p_res_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_res
    )
    print_block("ModelA_DeepResNetMLP (Full 10k Test / 256k Library)", fp_res, ret_res_full)
    results["model_a_resnet_mlp"] = {"fp": fp_res, "ret_full10k": ret_res_full, "history": hist_res}
    del m_res
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Model B: SpecCNNResNet (Multi-Scale 1D-CNN + SE + Domain Fusion)
    # ------------------------------------------------------------------
    m_cnn = SpecCNNResNet(out_dim=y_all.shape[1], dropout=0.20)
    m_cnn, hist_cnn = train_tabular_gpu_model(
        "ModelB_SpecCNNResNet_MultiScale1DCNN",
        m_cnn,
        X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va,
        device=device,
        epochs=args.epochs,
        batch_size=512,
        lr=1.5e-3,
        ckpt_path=str(out_path / "model_b_spec_cnn.pt"),
    )
    p_cnn_va = predict_tabular_proba(m_cnn, X_v2[va_idx], device)
    p_cnn_te = predict_tabular_proba(m_cnn, X_v2[te_idx], device)
    w_cnn = compute_bit_reliability_weights(Y_va, p_cnn_va, power=1.5)
    fp_cnn = compute_fingerprint_metrics(Y_te, p_cnn_te, threshold=0.4, ecfp_dim=2048)
    ret_cnn_full = evaluate_retrieval(
        meta, y_all, te_idx, p_cnn_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_cnn
    )
    print_block("ModelB_SpecCNNResNet (Full 10k Test / 256k Library)", fp_cnn, ret_cnn_full)
    results["model_b_spec_cnn"] = {"fp": fp_cnn, "ret_full10k": ret_cnn_full, "history": hist_cnn}
    del m_cnn
    torch.cuda.empty_cache()

    # Keep only 64-dim standardized stats for Transformer, free 1.9GB X_v2
    stats_std = X_v2[:, -64:].copy()
    del X_v2

    # ------------------------------------------------------------------
    # Model C: PeakSetTransformer (Top-64 Peaks + Sinusoidal m/z + 4-Layer Attention)
    # ------------------------------------------------------------------
    print("\nExtracting Top-64 peak sequences for PeakSetTransformer...")
    t_pk = time.time()
    peak_mz, peak_int, peak_nl, peak_mask = extract_top_peaks(indptr, mz, intensity, max_peaks=64)
    print(f"  Extracted top-64 peaks in {time.time() - t_pk:.1f}s")

    m_trf = PeakSetTransformer(out_dim=y_all.shape[1], d_model=192, nhead=6, num_layers=3, stat_dim=64, dropout=0.15)
    m_trf, hist_trf = train_transformer_gpu(
        "ModelC_PeakSetTransformer_3L_d192",
        m_trf,
        tr_idx, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, y_all,
        device=device,
        epochs=args.epochs,
        batch_size=512,
        lr=1.8e-3,
        ckpt_path=str(out_path / "model_c_peak_transformer.pt"),
    )
    p_trf_va = predict_transformer_proba(m_trf, va_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, device)
    p_trf_te = predict_transformer_proba(m_trf, te_idx, peak_mz, peak_int, peak_nl, peak_mask, stats_std, device)
    w_trf = compute_bit_reliability_weights(Y_va, p_trf_va, power=1.5)
    fp_trf = compute_fingerprint_metrics(Y_te, p_trf_te, threshold=0.4, ecfp_dim=2048)
    ret_trf_full = evaluate_retrieval(
        meta, y_all, te_idx, p_trf_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_trf
    )
    print_block("ModelC_PeakSetTransformer (Full 10k Test / 256k Library)", fp_trf, ret_trf_full)
    results["model_c_peak_transformer"] = {"fp": fp_trf, "ret_full10k": ret_trf_full, "history": hist_trf}
    del m_trf
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Heterogeneous 3-Architecture Ensemble (Val-tuned probability blend)
    # ------------------------------------------------------------------
    print("\n=== Tuning Heterogeneous 3-Architecture Ensemble on Validation Set ===")
    Y_va32 = Y_va.astype(np.float32)
    best_w = (0.4, 0.4, 0.2)
    best_bce = float("inf")
    for wa in np.linspace(0.15, 0.65, 11):
        for wb in np.linspace(0.15, 0.65, 11):
            wc = round(1.0 - wa - wb, 3)
            if wc < 0.05 or wc > 0.60:
                continue
            pe = np.clip(wa * p_res_va + wb * p_cnn_va + wc * p_trf_va, 1e-5, 1.0 - 1e-5)
            bce = float(-np.mean(Y_va32 * np.log(pe) + (1.0 - Y_va32) * np.log(1.0 - pe)))
            if bce < best_bce:
                best_bce = bce
                best_w = (round(float(wa), 3), round(float(wb), 3), round(float(wc), 3))

    print(f"  Best Val Ensemble Weights (ResNetMLP, 1D-CNN, Transformer) = {best_w} (val_bce={best_bce:.4f})")
    p_ens_va = np.clip(best_w[0] * p_res_va + best_w[1] * p_cnn_va + best_w[2] * p_trf_va, 1e-5, 1.0 - 1e-5)
    p_ens_te = np.clip(best_w[0] * p_res_te + best_w[1] * p_cnn_te + best_w[2] * p_trf_te, 1e-5, 1.0 - 1e-5)

    w_ens = compute_bit_reliability_weights(Y_va, p_ens_va, power=1.5)
    fp_ens = compute_fingerprint_metrics(Y_te, p_ens_te, threshold=0.4, ecfp_dim=2048)
    ret_ens_full = evaluate_retrieval(
        meta, y_all, te_idx, p_ens_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_ens
    )
    print_block("Ensemble_3Arch (Full 10k Test / 256k Library)", fp_ens, ret_ens_full)

    # Also evaluate specifically on the exact 5,971 ref60k test molecules (apples-to-apples Open-5971 pool!)
    p_ens_ref = p_ens_te[ref_te_mask]
    fp_ens_ref = compute_fingerprint_metrics(y_all[ref_te_idx], p_ens_ref, threshold=0.4, ecfp_dim=2048)
    ret_ens_ref = evaluate_retrieval(
        meta, y_all, ref_te_idx, p_ens_ref, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_ens
    )
    print_block("Ensemble_3Arch (Exact Ref-60k 5,971 Test / Full 256k Iso&MW + 5,971 Open)", fp_ens_ref, ret_ens_ref)

    np.savez_compressed(
        out_path / "ensemble_calibration.npz",
        bit_prior=bit_prior,
        bit_weight=w_ens,
        weights=np.array(best_w, dtype=np.float32),
    )

    results["ensemble_3arch"] = {
        "weights": list(best_w),
        "val_bce": best_bce,
        "fp_full10k": fp_ens,
        "ret_full10k": ret_ens_full,
        "fp_ref60k": fp_ens_ref,
        "ret_ref60k": ret_ens_ref,
    }
    with open(out_path / "full_experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    # Also mirror compact JSON to workspace results/inverse_ms/
    Path("results/inverse_ms").mkdir(parents=True, exist_ok=True)
    with open("results/inverse_ms/full_256k_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full 256k results to {out_path / 'full_experiment_results.json'}")


if __name__ == "__main__":
    main()
