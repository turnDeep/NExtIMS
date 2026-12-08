"""
Small-Scale (60k) Direct Comparison: NExtIMS Architecture Integration vs Exp 6 / Exp 7a / Exp 7b.

Runs on the exact same leak-free 60k split (Train 47,762 / Val 5,970 / Test 5,971, 1,190-bit FP)
and compares directly against results/inverse_ms/exp_60k (Exp 6, Exp 7a LightGBM, Exp 7b Fusion):

  - Exp 8a-0: SpecCNNResNet (60k, without NExtIMS ACT) — clean GPU CNN baseline on 60k
  - Exp 8a-1: SpecCNNResNet + NExtIMS StableACTRecurrentSpectralRefinementBlock
              (LTI-stabilized update + Loop Embedding + ACT halting + Deep Supervision aux BCE)
  - Exp 8b-1: NExtIMS Forward-Inverse 2-Stage Reranking applied directly to Exp 6/7's exact
              saved predictions (test_predictions.npz), using a NExtIMS-style Forward EI-MS
              predictor (Stable ACT Refinement + Neutral-Loss Head & Fusion, trained strictly
              on 60k Train) -> apples-to-apples comparison with Exp 7a (LightGBM) & Exp 7b (Fusion)!
  - Exp 8b-2: Exp 8a-1 (NExtIMS ACT Inverse) + Exp 8b-1 (NExtIMS Forward Reranking) combined!
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize

from inverse_ms.data_pipeline import load_dataset
from inverse_ms.features import extract_v1_baseline, extract_v2_domain
from inverse_ms.metrics import (
    _binary_tanimoto_1_to_1,
    compute_fingerprint_metrics,
    evaluate_retrieval,
    score_candidates,
)
from inverse_ms.models import compute_bit_reliability_weights
from inverse_ms.reranker_and_analysis import precompute_candidate_chem_props
from inverse_ms.torch_models import _SEConvBlock1D


# ======================================================================
# Core NExtIMS Architectural Modules (from src/models/qcgn2oei_minimal.py)
# ======================================================================
def neutral_loss_to_mz_spectrum(
    neutral_loss_spectrum: torch.Tensor,
    molecular_ion_mz: torch.Tensor,
) -> torch.Tensor:
    """NExtIMS neutral-loss -> absolute m/z mapping (fragment_mz = M+ - loss)."""
    output_dim = neutral_loss_spectrum.size(-1)
    device = neutral_loss_spectrum.device
    loss_idx = torch.arange(0, output_dim, dtype=torch.long, device=device).view(1, -1)
    parent_mz = molecular_ion_mz.view(-1, 1).to(device=device, dtype=torch.long)
    mz_idx = parent_mz - loss_idx - 1
    valid = (mz_idx >= 0) & (mz_idx < output_dim)
    safe_idx = mz_idx.clamp(min=0, max=output_dim - 1)
    mz_spectrum = torch.zeros_like(neutral_loss_spectrum)
    mz_spectrum.scatter_add_(
        1,
        safe_idx,
        neutral_loss_spectrum * valid.to(neutral_loss_spectrum.dtype),
    )
    return mz_spectrum


def fuse_neutral_loss_prediction(
    mz_spectrum: torch.Tensor,
    neutral_loss_spectrum: torch.Tensor,
    molecular_ion_mz: torch.Tensor,
    fusion_weight: float = 0.30,
) -> torch.Tensor:
    """NExtIMS standard m/z + neutral-loss fusion output."""
    nl_mz = neutral_loss_to_mz_spectrum(neutral_loss_spectrum, molecular_ion_mz)
    return (1.0 - fusion_weight) * mz_spectrum + fusion_weight * nl_mz


class StableACTRecurrentRefinementBlock(nn.Module):
    """
    Faithful PyTorch implementation of NExtIMS's StableACTRecurrentSpectralRefinementBlock:
      - LTI-style stable update: z_{t+1} = alpha * z_t + beta * cand + (1 - alpha - beta) * ctx
      - Step-specific Loop Embedding
      - Adaptive Computation Time (ACT) with sample-wise halting & ponder cost
      - Returns intermediate states for Deep Supervision auxiliary loss
    """

    def __init__(
        self,
        hidden_dim: int,
        max_steps: int = 6,
        dropout: float = 0.15,
        act_epsilon: float = 0.01,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_steps = max_steps
        self.act_epsilon = act_epsilon
        self.norm_z = nn.LayerNorm(hidden_dim)
        self.norm_ctx = nn.LayerNorm(hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.loop_embedding = nn.Embedding(max_steps, hidden_dim)
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.halt_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.raw_alpha = nn.Parameter(torch.tensor(1.0))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

    def _stable_mix(self) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.raw_alpha)
        beta = (1.0 - alpha) * torch.sigmoid(self.raw_beta)
        return alpha, beta

    def forward(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        B = context.size(0)
        device = context.device
        dtype = context.dtype

        ctx = self.norm_ctx(context)
        z = ctx
        alpha, beta = self._stable_mix()
        gamma = 1.0 - alpha - beta

        halting_prob = torch.zeros((B, 1), device=device, dtype=dtype)
        remainders = torch.zeros((B, 1), device=device, dtype=dtype)
        n_updates = torch.zeros((B, 1), device=device, dtype=dtype)
        acc_z = torch.zeros_like(z)
        intermediates: List[torch.Tensor] = []

        for step in range(self.max_steps):
            loop_emb = self.loop_embedding.weight[step].unsqueeze(0)
            z_in = self.norm_z(z + loop_emb)
            pair = torch.cat([z_in, ctx], dim=-1)
            cand = self.update(pair) * self.gate(pair)
            z = alpha * z + beta * cand + gamma * ctx
            z_out = self.out_norm(z)
            intermediates.append(z_out)

            p = self.halt_head(z_out)
            still_running = (halting_prob < 1.0 - self.act_epsilon).to(dtype)
            new_halted = ((halting_prob + p * still_running) > 1.0 - self.act_epsilon).to(dtype) * still_running
            still_running_after = still_running - new_halted

            p_eff = p * still_running_after + (1.0 - halting_prob) * new_halted
            remainders = remainders + (1.0 - halting_prob) * new_halted
            halting_prob = halting_prob + p_eff
            n_updates = n_updates + still_running
            acc_z = acc_z + p_eff * z_out

        # Flush any unhalted probability mass on final step
        unhalted = (1.0 - halting_prob).clamp(min=0.0)
        acc_z = acc_z + unhalted * intermediates[-1]
        ponder_cost = (n_updates + remainders).mean()
        return acc_z, ponder_cost, intermediates


# ======================================================================
# Exp 8a: Inverse SpecCNN with Optional NExtIMS Stable ACT Refinement
# ======================================================================
class SpecCNNWithNExtIMSACT(nn.Module):
    """Multi-Scale 1D-CNN spectrum encoder with optional NExtIMS Stable ACT Refinement."""

    def __init__(self, out_dim: int = 1190, hidden_dim: int = 1024, use_act_refinement: bool = True, max_steps: int = 6):
        super().__init__()
        self.use_act_refinement = use_act_refinement

        self.spec_k3 = nn.Conv1d(2, 24, kernel_size=3, padding=1)
        self.spec_k7 = nn.Conv1d(2, 24, kernel_size=7, padding=3)
        self.spec_k15 = nn.Conv1d(2, 24, kernel_size=15, padding=7)
        self.spec_bn = nn.BatchNorm1d(72)
        self.spec_blocks = nn.Sequential(
            _SEConvBlock1D(72, 96, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(96, 144, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(144, 192, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(192, 192, kernel_size=3, stride=2, dropout=0.1),
        )

        self.nl_k3 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.nl_k15 = nn.Conv1d(1, 16, kernel_size=15, padding=7)
        self.nl_bn = nn.BatchNorm1d(32)
        self.nl_blocks = nn.Sequential(
            _SEConvBlock1D(32, 64, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(64, 96, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(96, 128, kernel_size=3, stride=2, dropout=0.1),
        )

        self.tab_proj = nn.Sequential(nn.Linear(264, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.2))
        self.bin_skip = nn.Sequential(nn.Linear(1864, 640), nn.LayerNorm(640), nn.GELU(), nn.Dropout(0.2))

        in_fuse = 192 * 2 + 128 * 2 + 384 + 640  # 1664
        self.fuse = nn.Sequential(nn.Linear(in_fuse, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(0.2))

        if use_act_refinement:
            self.refiner = StableACTRecurrentRefinementBlock(hidden_dim, max_steps=max_steps, dropout=0.18)
        else:
            self.plain_res = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(0.2),
            )
            self.plain_ln = nn.LayerNorm(hidden_dim)

        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor):
        if self.training:
            x = F.dropout(x, p=0.06, training=True)

        spec = torch.stack([x[:, :650], x[:, 650:1300]], dim=1)
        nl = x[:, 1300:1600].unsqueeze(1)
        tab = x[:, 1600:]

        hs = F.gelu(self.spec_bn(torch.cat([self.spec_k3(spec), self.spec_k7(spec), self.spec_k15(spec)], dim=1)))
        hs = self.spec_blocks(hs)
        hs_pool = torch.cat([hs.mean(dim=-1), hs.amax(dim=-1)], dim=1)

        hn = F.gelu(self.nl_bn(torch.cat([self.nl_k3(nl), self.nl_k15(nl)], dim=1)))
        hn = self.nl_blocks(hn)
        hn_pool = torch.cat([hn.mean(dim=-1), hn.amax(dim=-1)], dim=1)

        h = self.fuse(torch.cat([hs_pool, hn_pool, self.tab_proj(tab), self.bin_skip(x)], dim=1))

        if self.use_act_refinement:
            h_ref, ponder_cost, interms = self.refiner(h)
            logits = self.head(h_ref)
            return logits, ponder_cost, [self.head(z) for z in interms[:-1]]
        else:
            h_out = self.plain_ln(h + self.plain_res(h))
            return self.head(h_out), torch.tensor(0.0, device=x.device), []


# ======================================================================
# Exp 8b: NExtIMS-Style Forward EI-MS Predictor (ACT + Neutral-Loss Head & Fusion)
# ======================================================================
class ForwardNExtIMSModel(nn.Module):
    """
    Forward Structure -> EI-MS Spectrum Predictor using NExtIMS architecture components:
      - Input: Molecular Fingerprint (1,190-bit) + Graph-level chem features (MW, elemental counts)
      - NExtIMS StableACTRecurrentRefinementBlock (LTI + Loop Embedding + ACT)
      - Dual Prediction Head: Direct m/z spectrum + Neutral-Loss spectrum
      - NExtIMS Neutral-Loss Fusion (fuse_neutral_loss_prediction)
    """

    def __init__(self, in_dim: int = 1204, spec_dim: int = 650, hidden_dim: int = 768, max_steps: int = 5):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.refiner = StableACTRecurrentRefinementBlock(hidden_dim, max_steps=max_steps, dropout=0.15)
        self.mz_head = nn.Linear(hidden_dim, spec_dim)
        self.nl_head = nn.Linear(hidden_dim, spec_dim)

    def forward(self, mol_feat: torch.Tensor, mol_mw: torch.Tensor):
        h = self.encoder(mol_feat)
        h_ref, ponder_cost, _ = self.refiner(h)
        mz_raw = F.softplus(self.mz_head(h_ref))
        nl_raw = F.softplus(self.nl_head(h_ref))
        fused = fuse_neutral_loss_prediction(mz_raw, nl_raw, mol_mw, fusion_weight=0.30)
        # Mask peaks above MW + 4 (physical upper bound for EI-MS + isotope peaks)
        idx = torch.arange(1, fused.size(1) + 1, device=fused.device).unsqueeze(0)
        valid_mask = (idx <= (mol_mw.unsqueeze(1) + 4.0)).to(fused.dtype)
        fused = fused * valid_mask
        return fused, mz_raw * valid_mask, nl_raw, ponder_cost


def weighted_cosine_similarity(pred: torch.Tensor, target: torch.Tensor, mz_weights: torch.Tensor) -> torch.Tensor:
    """Stein-Scott mass-weighted cosine similarity between predicted & observed spectra."""
    pw = pred * mz_weights
    tw = target * mz_weights
    num = (pw * tw).sum(dim=-1)
    den = torch.norm(pw, dim=-1) * torch.norm(tw, dim=-1) + 1e-8
    return num / den


def train_inverse_8a(
    name: str,
    use_act: bool,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 512,
):
    t0 = time.time()
    model = SpecCNNWithNExtIMSACT(out_dim=Y_tr.shape[1], hidden_dim=1024, use_act_refinement=use_act, max_steps=6).to(device)
    priors = np.clip(Y_tr.mean(axis=0).astype(np.float32), 1e-4, 1.0 - 1e-4)
    with torch.no_grad():
        model.head.bias.copy_(torch.from_numpy(np.log(priors / (1.0 - priors)).astype(np.float32)).to(device))

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training {name} (use_act={use_act}, {n_params:.2f}M params) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1.5e-4)
    steps_per_ep = (len(X_tr) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.8e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.1)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_bce = float("inf")
    best_state = None
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(X_tr))
        tr_loss = 0.0
        ponder_avg = 0.0
        n_batches = 0

        for s in range(0, len(X_tr), batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(X_tr[idx]).to(device, non_blocking=True)
            yb = torch.from_numpy(Y_tr[idx]).to(device, non_blocking=True).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits, ponder, aux_logits = model(xb)
                loss = criterion(logits, yb)
                if use_act:
                    # NExtIMS Deep Supervision + ACT Ponder Loss
                    aux_l = sum(criterion(al, yb) for al in aux_logits) / max(1, len(aux_logits))
                    loss = loss + 0.15 * aux_l + 0.001 * ponder
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += float(loss.item()) * len(idx)
            ponder_avg += float(ponder.item())
            n_batches += 1

        # Val
        model.eval()
        val_loss = 0.0
        tan_sum = 0.0
        with torch.no_grad():
            for s in range(0, len(X_va), 1024):
                xb = torch.from_numpy(X_va[s : s + 1024]).to(device)
                yb = torch.from_numpy(Y_va[s : s + 1024]).to(device).float()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits, _, _ = model(xb)
                lf = logits.float()
                val_loss += float(F.binary_cross_entropy_with_logits(lf, yb, reduction="sum").item())
                p = torch.sigmoid(lf)
                inter = (yb * p).sum(dim=1)
                tan_sum += float((inter / (yb.sum(dim=1) + (p * p).sum(dim=1) - inter + 1e-8)).sum().item())

        val_bce = val_loss / (len(X_va) * Y_va.shape[1])
        val_ctan = tan_sum / len(X_va)
        mark = ""
        if val_bce < best_bce:
            best_bce = val_bce
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = "*"
        if ep <= 4 or ep % 4 == 0 or mark == "*":
            p_str = f" | steps={ponder_avg/n_batches:.2f}" if use_act else ""
            print(f"  Ep {ep:2d}/{epochs} | val_bce={val_bce:.4f} | val_cTan={val_ctan:.4f}{p_str} | {time.time()-t_ep:.1f}s {mark}")

    model.load_state_dict(best_state)
    print(f"  {name} finished in {time.time() - t0:.1f}s (best val_bce={best_bce:.4f})")
    return model, best_bce


@torch.no_grad()
def predict_inverse_8a(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, len(X), 1024):
        xb = torch.from_numpy(X[s : s + 1024]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits, _, _ = model(xb)
        outs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def train_forward_nextims(
    mol_feats: np.ndarray,
    mws: np.ndarray,
    target_spec: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 512,
):
    """Train NExtIMS-style Forward EI-MS model (ACT + Neutral-Loss Fusion) strictly on 60k Train."""
    t0 = time.time()
    model = ForwardNExtIMSModel(in_dim=mol_feats.shape[1], spec_dim=650, hidden_dim=768, max_steps=5).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training Exp 8b: Forward NExtIMS Model (ACT + Neutral-Loss Fusion, {n_params:.2f}M params) ===")

    mz_w = torch.pow(torch.arange(1, 651, device=device, dtype=torch.float32) / 100.0, 0.5).unsqueeze(0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps_per_ep = (len(tr_idx) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_cos = -1.0
    best_state = None
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), batch_size):
            idx = perm[s : s + batch_size]
            xf = torch.from_numpy(mol_feats[idx]).to(device, non_blocking=True)
            xm = torch.from_numpy(mws[idx]).to(device, non_blocking=True)
            yt = torch.from_numpy(target_spec[idx]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                fused, mz_raw, _, ponder = model(xf, xm)
                cos_fused = weighted_cosine_similarity(fused, yt, mz_w).mean()
                cos_raw = weighted_cosine_similarity(mz_raw, yt, mz_w).mean()
                loss = (1.0 - cos_fused) + 0.15 * (1.0 - cos_raw) + 0.001 * ponder
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        # Val weighted cosine
        model.eval()
        cos_sum = 0.0
        with torch.no_grad():
            for s in range(0, len(va_idx), 1024):
                idx = va_idx[s : s + 1024]
                xf = torch.from_numpy(mol_feats[idx]).to(device)
                xm = torch.from_numpy(mws[idx]).to(device)
                yt = torch.from_numpy(target_spec[idx]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    fused, _, _, _ = model(xf, xm)
                cos_sum += float(weighted_cosine_similarity(fused.float(), yt, mz_w).sum().item())
        val_cos = cos_sum / len(va_idx)
        mark = ""
        if val_cos > best_cos:
            best_cos = val_cos
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = "*"
        if ep <= 4 or ep % 4 == 0 or mark == "*":
            print(f"  Ep {ep:2d}/{epochs} | val_weighted_cosine={val_cos:.4f} | {time.time()-t_ep:.1f}s {mark}")

    model.load_state_dict(best_state)
    print(f"  Forward NExtIMS finished in {time.time() - t0:.1f}s (best val_weighted_cosine={best_cos:.4f})")
    return model, best_cos


@torch.no_grad()
def predict_all_forward_spectra(model: nn.Module, mol_feats: np.ndarray, mws: np.ndarray, device: torch.device) -> np.ndarray:
    """Predict normalized mass-weighted EI-MS spectra for all 60k molecules (for fast reranking)."""
    model.eval()
    mz_w = torch.pow(torch.arange(1, 651, device=device, dtype=torch.float32) / 100.0, 0.5).unsqueeze(0)
    n = len(mol_feats)
    out = np.empty((n, 650), dtype=np.float32)
    for s in range(0, n, 1024):
        e = min(n, s + 1024)
        xf = torch.from_numpy(mol_feats[s:e]).to(device)
        xm = torch.from_numpy(mws[s:e]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            fused, _, _, _ = model(xf, xm)
        fw = fused.float() * mz_w
        fw = fw / (torch.norm(fw, dim=-1, keepdim=True) + 1e-8)
        out[s:e] = fw.cpu().numpy()
    return out


def eval_forward_inverse_rerank(
    label: str,
    meta,
    y_all: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    p_va: np.ndarray,
    p_te: np.ndarray,
    bit_prior: np.ndarray,
    bit_weight: np.ndarray,
    obs_spec_norm: np.ndarray,
    pred_spec_norm: np.ndarray,
    top_m: int = 20,
) -> Dict[str, Dict[str, float]]:
    """
    Tune fusion weight alpha on Val (listwise NLL) combining:
      Score = z(Weighted_Full_BayesLLR) + alpha * z(Forward_NExtIMS_Cosine)
    for the Top-M inverse candidates, then evaluate on Held-Out Test (Iso & MW)!
    """
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx)
        mw_to_idx.setdefault(int(m), []).append(idx)

    # Tune fusion weights strictly on Val (MW pools)
    rng = np.random.default_rng(42)
    val_samples = []
    for local_i, global_i in enumerate(va_idx):
        pool = mw_to_idx.get(int(nom_mws[global_i]), [])
        if len(pool) < 2:
            continue
        if len(pool) > 100:
            others = [x for x in pool if x != global_i]
            pool_arr = np.concatenate([[global_i], rng.choice(others, size=99, replace=False)])
        else:
            pool_arr = np.asarray(pool, dtype=np.int64)

        s_inv = score_candidates(p_va[local_i], y_all[pool_arr], "bayesian_llr_full", bit_prior, bit_weight)
        # Forward spectrum cosine for all pool candidates
        s_fwd = pred_spec_norm[pool_arr] @ obs_spec_norm[global_i]
        # Z-normalize within pool
        z_inv = (s_inv - s_inv.mean()) / (s_inv.std() + 1e-6)
        z_fwd = (s_fwd - s_fwd.mean()) / (s_fwd.std() + 1e-6)
        tp = int(np.where(pool_arr == global_i)[0][0])
        val_samples.append((z_inv, z_fwd, tp))

    def nll(w):
        loss = 0.0
        for zi, zf, tp in val_samples:
            sc = w[0] * zi + w[1] * zf
            sc = sc - np.max(sc)
            loss += -(sc[tp] - np.log(np.sum(np.exp(sc)) + 1e-12))
        return loss / len(val_samples)

    opt = minimize(nll, np.array([2.0, 1.0]), method="BFGS")
    w_inv, w_fwd = float(opt.x[0]), float(opt.x[1])
    print(f"\n  [{label}] Val-tuned Dual Weights: w_inverse={w_inv:.3f}, w_forward_nextims={w_fwd:.3f}")

    out = {}
    for pool_type in ("iso", "mw"):
        rng_e = np.random.default_rng(42)
        r_base, r_dual, t_base, t_dual = [], [], [], []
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
            tp = int(np.where(pool_arr == global_i)[0][0])
            s_inv = score_candidates(p_te[local_i], cand_fps, "bayesian_llr_full", bit_prior, bit_weight)
            s_fwd = pred_spec_norm[pool_arr] @ obs_spec_norm[global_i]

            z_inv = (s_inv - s_inv.mean()) / (s_inv.std() + 1e-6)
            z_fwd = (s_fwd - s_fwd.mean()) / (s_fwd.std() + 1e-6)
            s_dual = w_inv * z_inv + w_fwd * z_fwd

            r_base.append(int(np.sum(s_inv > s_inv[tp])) + 1)
            r_dual.append(int(np.sum(s_dual > s_dual[tp])) + 1)
            t_base.append(_binary_tanimoto_1_to_1(y_all[global_i], cand_fps[int(np.argmax(s_inv))]))
            t_dual.append(_binary_tanimoto_1_to_1(y_all[global_i], cand_fps[int(np.argmax(s_dual))]))

        rb, rd = np.asarray(r_base, dtype=np.float32), np.asarray(r_dual, dtype=np.float32)
        out[pool_type] = {
            "n": len(rd),
            "base_top1": float(np.mean(rb == 1)),
            "dual_top1": float(np.mean(rd == 1)),
            "dual_top5": float(np.mean(rd <= 5)),
            "dual_top10": float(np.mean(rd <= 10)),
            "base_mrr": float(np.mean(1.0 / rb)),
            "dual_mrr": float(np.mean(1.0 / rd)),
            "base_tan1": float(np.mean(t_base)),
            "dual_tan1": float(np.mean(t_dual)),
        }
        print(
            f"    {pool_type.upper():3s} (n={len(rd):4d}) | "
            f"Base Top-1={out[pool_type]['base_top1']*100:5.2f}% -> Dual Top-1={out[pool_type]['dual_top1']*100:5.2f}% "
            f"({(out[pool_type]['dual_top1']-out[pool_type]['base_top1'])*100:+5.2f}pt) | "
            f"Top-5={out[pool_type]['dual_top5']*100:5.2f}% | MRR={out[pool_type]['base_mrr']:.4f}->{out[pool_type]['dual_mrr']:.4f} | "
            f"Tan@1={out[pool_type]['dual_tan1']:.4f}"
        )
    out["weights"] = {"w_inv": w_inv, "w_fwd": w_fwd}
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 60k Small-Scale NExtIMS Comparison Suite on {device} ===")

    meta, indptr, mz, intensity, y_all = load_dataset("results/inverse_ms/cache_60k")
    tr_idx = np.where(meta["split"].values == "train")[0]
    va_idx = np.where(meta["split"].values == "val")[0]
    te_idx = np.where(meta["split"].values == "test")[0]
    Y_tr, Y_va, Y_te = y_all[tr_idx], y_all[va_idx], y_all[te_idx]
    bit_prior = Y_tr.mean(axis=0).astype(np.float32)

    X_v2 = extract_v2_domain(indptr, mz, intensity)
    x_mean = X_v2[tr_idx].mean(axis=0, keepdims=True)
    x_std = X_v2[tr_idx].std(axis=0, keepdims=True) + np.float32(1e-4)
    X_v2 = (X_v2 - x_mean) / x_std

    results = {}

    # ------------------------------------------------------------------
    # Exp 8a-0 vs Exp 8a-1: SpecCNN (no ACT) vs SpecCNN + NExtIMS Stable ACT Refinement
    # ------------------------------------------------------------------
    m_plain, bce_plain = train_inverse_8a("Exp8a-0_SpecCNN_NoACT", False, X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va, device, epochs=16)
    p_pl_va = predict_inverse_8a(m_plain, X_v2[va_idx], device)
    p_pl_te = predict_inverse_8a(m_plain, X_v2[te_idx], device)
    w_pl = compute_bit_reliability_weights(Y_va, p_pl_va, power=1.5)
    fp_pl = compute_fingerprint_metrics(Y_te, p_pl_te, threshold=0.4, ecfp_dim=1024)
    ret_pl = evaluate_retrieval(meta, y_all, te_idx, p_pl_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_pl)
    print(
        f"  [Exp8a-0 SpecCNN No-ACT] cTan={fp_pl['cont_tanimoto']:.4f} | AUC={fp_pl['macro_auroc']:.4f} | "
        f"Iso Top-1={ret_pl['iso_top1']*100:.2f}% | MW Top-1={ret_pl['mw_top1']*100:.2f}% | Open Top-1={ret_pl['open_top1']*100:.2f}%"
    )
    results["exp8a0_speccnn_no_act"] = {"val_bce": bce_plain, "fp": fp_pl, "ret": ret_pl}
    del m_plain
    torch.cuda.empty_cache()

    m_act, bce_act = train_inverse_8a("Exp8a-1_SpecCNN_NExtIMS_ACT", True, X_v2[tr_idx], Y_tr, X_v2[va_idx], Y_va, device, epochs=16)
    p_act_va = predict_inverse_8a(m_act, X_v2[va_idx], device)
    p_act_te = predict_inverse_8a(m_act, X_v2[te_idx], device)
    w_act = compute_bit_reliability_weights(Y_va, p_act_va, power=1.5)
    fp_act = compute_fingerprint_metrics(Y_te, p_act_te, threshold=0.4, ecfp_dim=1024)
    ret_act = evaluate_retrieval(meta, y_all, te_idx, p_act_te, method="bayesian_llr_full", bit_prior=bit_prior, bit_weight=w_act)
    print(
        f"  [Exp8a-1 SpecCNN+NExtIMS_ACT] cTan={fp_act['cont_tanimoto']:.4f} | AUC={fp_act['macro_auroc']:.4f} | "
        f"Iso Top-1={ret_act['iso_top1']*100:.2f}% | MW Top-1={ret_act['mw_top1']*100:.2f}% | Open Top-1={ret_act['open_top1']*100:.2f}%"
    )
    results["exp8a1_speccnn_nextims_act"] = {"val_bce": bce_act, "fp": fp_act, "ret": ret_act}
    del m_act
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Exp 8b: Forward NExtIMS Model (ACT + Neutral-Loss Fusion) -> 2-Stage Reranking
    # ------------------------------------------------------------------
    # Observed sqrt-normalized spectra (m/z 1..650)
    obs_spec = extract_v1_baseline(indptr, mz, intensity, max_mz=650)
    mz_w_np = np.power(np.arange(1, 651, dtype=np.float32) / 100.0, 0.5)[None, :]
    obs_spec_w = obs_spec * mz_w_np
    obs_spec_norm = obs_spec_w / (np.linalg.norm(obs_spec_w, axis=1, keepdims=True) + 1e-8)

    # Molecular features for Forward NExtIMS: 1,190-bit FP + 14 normalized chem properties (MW, element counts)
    chem_props = precompute_candidate_chem_props(meta, y_all)
    cp_mean = chem_props[tr_idx].mean(axis=0, keepdims=True)
    cp_std = chem_props[tr_idx].std(axis=0, keepdims=True) + 1e-4
    chem_props_std = (chem_props - cp_mean) / cp_std
    mol_feats = np.hstack([y_all.astype(np.float32), chem_props_std]).astype(np.float32)
    mws = meta["mw"].values.astype(np.float32)

    fwd_model, fwd_val_cos = train_forward_nextims(mol_feats, mws, obs_spec, tr_idx, va_idx, device, epochs=20)
    pred_spec_norm = predict_all_forward_spectra(fwd_model, mol_feats, mws, device)
    results["forward_nextims_val_weighted_cosine"] = fwd_val_cos

    # Exp 8b-1: Direct apples-to-apples comparison with Exp 7a / Exp 7b on Exp 6's exact saved predictions!
    exp6_cal = np.load("results/inverse_ms/exp_60k/ensemble_calibration.npz")
    exp6_preds = np.load("results/inverse_ms/exp_60k/test_predictions.npz")
    p6_va = exp6_preds["p_ens_va"].astype(np.float32)
    p6_te = exp6_preds["p_ens_te"].astype(np.float32)

    print("\n=== Exp 8b-1: Forward-Inverse NExtIMS Reranking on Exp 6 Predictions (Direct vs Exp 7a/7b) ===")
    res_8b1 = eval_forward_inverse_rerank(
        "Exp8b-1_Exp6+ForwardNExtIMS",
        meta, y_all, va_idx, te_idx, p6_va, p6_te,
        exp6_cal["bit_prior"], exp6_cal["bit_weight"], obs_spec_norm, pred_spec_norm,
    )
    results["exp8b1_exp6_plus_forward_nextims"] = res_8b1

    # Exp 8b-2: NExtIMS ACT Inverse (Exp 8a-1) + NExtIMS Forward Reranker (Exp 8b-1)
    print("\n=== Exp 8b-2: Exp 8a-1 (SpecCNN+NExtIMS ACT) + Forward NExtIMS Reranking ===")
    res_8b2 = eval_forward_inverse_rerank(
        "Exp8b-2_SpecCNN_ACT+ForwardNExtIMS",
        meta, y_all, va_idx, te_idx, p_act_va, p_act_te,
        bit_prior, w_act, obs_spec_norm, pred_spec_norm,
    )
    results["exp8b2_speccnn_act_plus_forward_nextims"] = res_8b2

    # Exp 8b-3: Blend of Exp 6 + Exp 8a-1 (NExtIMS ACT) + Forward NExtIMS Reranking
    p_blend_va = 0.5 * p6_va + 0.5 * p_act_va
    p_blend_te = 0.5 * p6_te + 0.5 * p_act_te
    w_blend = compute_bit_reliability_weights(Y_va, p_blend_va, power=1.5)
    print("\n=== Exp 8b-3: (Exp 6 + Exp 8a-1 ACT Blend) + Forward NExtIMS Reranking ===")
    res_8b3 = eval_forward_inverse_rerank(
        "Exp8b-3_Blend+ForwardNExtIMS",
        meta, y_all, va_idx, te_idx, p_blend_va, p_blend_te,
        bit_prior, w_blend, obs_spec_norm, pred_spec_norm,
    )
    results["exp8b3_blend_plus_forward_nextims"] = res_8b3

    out_file = Path("results/inverse_ms/exp_60k/exp8_nextims_comparison.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Exp 8 comparison results to {out_file}")


if __name__ == "__main__":
    main()
