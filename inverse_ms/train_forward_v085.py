"""
High-Accuracy Forward EI-MS Prediction on GTX 1650 Ti (Target: Val/Test Raw Cosine >= 0.85).

Uses EXP-V022/r04's EXACT deterministic split (train=204,959 / val=25,578 / test=25,499)
and EXACT Raw Cosine metric on 1,000-dim max-normalized EI-MS spectra.

Key architectural breakthroughs over heavy 14-layer GATv2 (71 min/epoch on GTX 1650 Ti):
  1. Multi-Radius Count-FP (5,286 uint8 -> log1p on GPU) + 24 RDKit physicochemical descriptors.
  2. Bidirectional Dynamic Per-m/z Gate: molecule-specific & m/z-specific sigmoid gate
     blending Direct Fragmentation and Neutral-Loss (M+ - loss) predictions dynamically.
  3. 1D-Conv Local Isotope/Cluster Refinement Head (captures M+1/M+2 isotopes & -H/-2H clusters).
  4. Exponential Moving Average (EMA) weights for free SAM-like generalization boost.
  5. Diverse 2-model Count-FP Ensemble (ResNet + SwiGLU) + Heterogeneous GNN (EXP-V022/r04) Blend!
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
V022_RUN_DIR = Path(
    r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\verification\v022_r04_full_continuation_20261014\run"
)
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from torch_geometric.loader import DataLoader

from inverse_ms.nextims_ablation_60k import neutral_loss_to_mz_spectrum


def build_neutral_loss_target(target_mz: torch.Tensor, mol_ion_mz: torch.Tensor) -> torch.Tensor:
    """Convert observed m/z spectrum to neutral-loss spectrum (loss = M+ - mz)."""
    B, D = target_mz.shape
    device = target_mz.device
    mz_vals = torch.arange(1, D + 1, device=device, dtype=torch.long).unsqueeze(0)  # (1, D)
    loss_idx = mol_ion_mz.view(-1, 1).long() - mz_vals  # (B, D), 0-indexed loss bin
    valid = (loss_idx >= 0) & (loss_idx < D)
    safe_idx = loss_idx.clamp(0, D - 1)
    nl_tgt = torch.zeros_like(target_mz)
    nl_tgt.scatter_add_(1, safe_idx, target_mz * valid.to(target_mz.dtype))
    return nl_tgt


def csr_to_dense_batch(indptr: np.ndarray, mz: np.ndarray, intensity: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Fast CSR -> (B, 1000) max-normalized float32 target spectra (exact EXP-V022 format)."""
    B = len(indices)
    out = np.zeros((B, 1000), dtype=np.float32)
    for row_i, gi in enumerate(indices):
        s, e = int(indptr[gi]), int(indptr[gi + 1])
        if s < e:
            m = mz[s:e]
            v = intensity[s:e].astype(np.float32)
            mx = float(v.max())
            if mx > 0.0:
                valid = (m >= 1) & (m <= 1000)
                out[row_i, m[valid] - 1] = v[valid] / mx
    return out


class _PreLNResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.silu(self.fc1(self.ln(x))))
        return x + self.drop(self.fc2(h))


class _SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.22):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.w_gate_val = nn.Linear(dim, dim * 2)
        self.w_out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w_gate_val(self.ln(x)).chunk(2, dim=-1)
        h = self.drop(F.silu(a) * b)
        return x + self.drop(self.w_out(h))


class BiDirCountFPModel(nn.Module):
    """
    Fast, High-Capacity Forward EI-MS Predictor for GTX 1650 Ti:
      - Multi-Radius Count-FP (5286) + ChemDesc (24) = 5310d
      - Pre-LN ResNet or SwiGLU backbone
      - Bidirectional Dynamic Per-m/z Gate (Direct m/z + Neutral-Loss -> m/z)
      - 1D-Conv Local Isotope & Cluster Refinement Head
      - Physical Exact-Mass Upper Bound Mask (m/z <= round(ExactMass) + 4)
    """

    def __init__(
        self,
        in_dim: int = 5310,
        spec_dim: int = 1000,
        hidden_dim: int = 1536,
        n_blocks: int = 4,
        block_type: str = "resnet",
        dropout: float = 0.20,
    ):
        super().__init__()
        self.spec_dim = spec_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        blk_cls = _SwiGLUResBlock if block_type == "swiglu" else _PreLNResBlock
        self.blocks = nn.ModuleList([blk_cls(hidden_dim, dropout) for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(hidden_dim)

        # Bidirectional heads
        self.direct_head = nn.Linear(hidden_dim, spec_dim)
        self.nl_head = nn.Linear(hidden_dim, spec_dim)
        self.gate_head = nn.Linear(hidden_dim, spec_dim)

        # Lightweight 1D-Conv spectral refiner (captures M+1/M+2 isotope ratios & -H/-2H clusters)
        self.spec_conv = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 1, kernel_size=3, padding=1),
        )
        # Initialize residual conv output small for stable start
        nn.init.zeros_(self.spec_conv[-1].weight)
        nn.init.zeros_(self.spec_conv[-1].bias)

    def forward(self, x: torch.Tensor, exact_mw: torch.Tensor):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_ln(h)

        mol_ion = exact_mw.round().long().clamp(1, self.spec_dim)
        direct = F.softplus(self.direct_head(h))
        nl_raw = F.softplus(self.nl_head(h))
        nl_mz = neutral_loss_to_mz_spectrum(nl_raw, mol_ion)
        gate = torch.sigmoid(self.gate_head(h))

        coarse = (1.0 - gate) * direct + gate * nl_mz

        # 1D-Conv local refinement over [coarse, gate]
        conv_in = torch.stack([coarse, gate], dim=1)
        delta = self.spec_conv(conv_in).squeeze(1)
        pred = F.relu(coarse + delta)

        # Strict physical upper bound mask: m/z <= round(ExactMass) + 4
        mz_grid = torch.arange(1, self.spec_dim + 1, device=x.device).unsqueeze(0)
        mask = (mz_grid <= (exact_mw.round().unsqueeze(1) + 4.0)).to(pred.dtype)
        pred = pred * mask
        direct = direct * mask
        return pred, direct, nl_raw


def compute_metrics_batch(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float, float, float]:
    """Return sum of (cosine, top5_recall, top10_recall, top20_recall) over batch."""
    cos = F.cosine_similarity(pred, target, dim=-1).sum().item()
    rec = []
    for k in (5, 10, 20):
        t_idx = target.topk(k, dim=-1).indices
        p_idx = pred.topk(k, dim=-1).indices
        t_mask = torch.zeros_like(target, dtype=torch.bool).scatter_(1, t_idx, target.gather(1, t_idx) > 0)
        p_mask = torch.zeros_like(pred, dtype=torch.bool).scatter_(1, p_idx, True)
        inter = (t_mask & p_mask).sum(dim=-1).float()
        denom = t_mask.sum(dim=-1).float().clamp(min=1.0)
        rec.append((inter / denom).sum().item())
    return cos, rec[0], rec[1], rec[2]


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    indices: np.ndarray,
    fp_u8: np.ndarray,
    desc_f32: np.ndarray,
    exact_mw: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, float]:
    model.eval()
    cos_s = t5_s = t10_s = t20_s = 0.0
    n = len(indices)
    for s in range(0, n, batch_size):
        idx = indices[s : s + batch_size]
        xf = torch.log1p(torch.from_numpy(fp_u8[idx]).to(device).float())
        xd = torch.from_numpy(desc_f32[idx]).to(device)
        x = torch.cat([xf, xd], dim=-1)
        xm = torch.from_numpy(exact_mw[idx]).to(device)
        yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred, _, _ = model(x, xm)
        c, r5, r10, r20 = compute_metrics_batch(pred.float(), yt)
        cos_s += c
        t5_s += r5
        t10_s += r10
        t20_s += r20
    return {
        "cosine": cos_s / n,
        "top5": t5_s / n,
        "top10": t10_s / n,
        "top20": t20_s / n,
    }


@torch.no_grad()
def predict_spectra_subset(
    model: nn.Module,
    indices: np.ndarray,
    fp_u8: np.ndarray,
    desc_f32: np.ndarray,
    exact_mw: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, len(indices), batch_size):
        idx = indices[s : s + batch_size]
        xf = torch.log1p(torch.from_numpy(fp_u8[idx]).to(device).float())
        xd = torch.from_numpy(desc_f32[idx]).to(device)
        x = torch.cat([xf, xd], dim=-1)
        xm = torch.from_numpy(exact_mw[idx]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred, _, _ = model(x, xm)
        p = pred.float()
        p = p / (torch.norm(p, dim=-1, keepdim=True) + 1e-8)
        outs.append(p.cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def train_one_model(
    name: str,
    block_type: str,
    hidden_dim: int,
    n_blocks: int,
    dropout: float,
    seed: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    fp_u8: np.ndarray,
    desc_f32: np.ndarray,
    exact_mw: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    ckpt_path: str = "",
):
    t0 = time.time()
    torch.manual_seed(seed)
    model = BiDirCountFPModel(
        in_dim=5310, spec_dim=1000, hidden_dim=hidden_dim, n_blocks=n_blocks, block_type=block_type, dropout=dropout
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Training {name} ({block_type}, H={hidden_dim}, B={n_blocks}, {n_params:.2f}M params, ep={epochs}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_ep = (len(tr_idx) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_cos = -1.0
    best_state = None
    rng = np.random.default_rng(seed)
    step = 0

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        tr_cos_sum = 0.0

        for s in range(0, len(perm), batch_size):
            step += 1
            idx = perm[s : s + batch_size]
            xf = torch.log1p(torch.from_numpy(fp_u8[idx]).to(device, non_blocking=True).float())
            xd = torch.from_numpy(desc_f32[idx]).to(device, non_blocking=True)
            x = torch.cat([xf, xd], dim=-1)
            xm = torch.from_numpy(exact_mw[idx]).to(device, non_blocking=True)
            yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device, non_blocking=True)
            mol_ion = xm.round().long().clamp(1, 1000)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                pred, direct, nl_raw = model(x, xm)
                cos_main = F.cosine_similarity(pred, yt, dim=-1).mean()
                cos_dir = F.cosine_similarity(direct, yt, dim=-1).mean()
                nl_tgt = build_neutral_loss_target(yt, mol_ion)
                cos_nl = F.cosine_similarity(nl_raw, nl_tgt, dim=-1).mean()
                cos_sq = F.cosine_similarity(torch.sqrt(pred + 1e-6), torch.sqrt(yt + 1e-6), dim=-1).mean()
                loss = (1.0 - cos_main) + 0.08 * (1.0 - cos_dir) + 0.08 * (1.0 - cos_nl) + 0.12 * (1.0 - cos_sq)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            # EMA update
            ema_decay = min(0.9985, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

            tr_cos_sum += float(cos_main.item()) * len(idx)

        # Evaluate EMA model on full Validation (25,578 molecules)
        val_m = evaluate_model(ema_model, va_idx, fp_u8, desc_f32, exact_mw, indptr, mz, intensity, device)
        mark = ""
        if val_m["cosine"] > best_cos:
            best_cos = val_m["cosine"]
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            mark = "*"
        if ep <= 5 or ep % 5 == 0 or mark == "*" or ep == epochs:
            print(
                f"  Ep {ep:2d}/{epochs} | tr_cos={tr_cos_sum/len(tr_idx):.4f} | "
                f"val_cos={val_m['cosine']:.5f} | top5={val_m['top5']:.4f} | top10={val_m['top10']:.4f} | "
                f"{time.time()-t_ep:.1f}s {mark}"
            )

    ema_model.load_state_dict(best_state)
    if ckpt_path:
        torch.save(best_state, ckpt_path)
    print(f"  {name} done in {time.time() - t0:.1f}s (best val_cos={best_cos:.5f})")
    return ema_model, best_cos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(r"D:\NExtIMS_scale\exp_fwd_v085")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    spec_dir = Path(r"D:\NExtIMS_scale\cache_full")

    print(f"=== High-Accuracy Forward EI-MS (Target >= 0.85) on {device} ===")
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    exact_mw = np.load(cfp_dir / "exact_mw_f32.npy")
    splits = np.load(cfp_dir / "v022_splits.npy")
    meta = pd.read_parquet(spec_dir / "meta.parquet")
    spec = np.load(spec_dir / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]

    tr_idx = np.where(splits == "train")[0]
    va_idx = np.where(splits == "validation")[0]
    te_idx = np.where(splits == "test")[0]
    print(f"Exact EXP-V022 Splits: train={len(tr_idx):,}, val={len(va_idx):,}, test={len(te_idx):,}")

    # 1. Train Model F1: BiDirCountFP_ResNet (H=1536, 4 blocks)
    m_f1, val_cos_f1 = train_one_model(
        "ModelF1_BiDirCountFP_ResNet",
        "resnet", 1536, 4, 0.20, 42,
        tr_idx, va_idx, fp_u8, desc_f32, exact_mw, indptr, mz, intensity,
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=1.5e-3,
        ckpt_path=str(out_dir / "model_f1_resnet.pt"),
    )
    te_m_f1 = evaluate_model(m_f1, te_idx, fp_u8, desc_f32, exact_mw, indptr, mz, intensity, device)
    print(f"  [ModelF1 Full Test n={len(te_idx):,}] Cosine={te_m_f1['cosine']:.5f} | Top5={te_m_f1['top5']:.4f} | Top10={te_m_f1['top10']:.4f} | Top20={te_m_f1['top20']:.4f}")

    # 2. Train Model F2: BiDirCountFP_SwiGLU (H=1280, 4 blocks, seed=123)
    m_f2, val_cos_f2 = train_one_model(
        "ModelF2_BiDirCountFP_SwiGLU",
        "swiglu", 1280, 4, 0.22, 123,
        tr_idx, va_idx, fp_u8, desc_f32, exact_mw, indptr, mz, intensity,
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=1.4e-3,
        ckpt_path=str(out_dir / "model_f2_swiglu.pt"),
    )
    te_m_f2 = evaluate_model(m_f2, te_idx, fp_u8, desc_f32, exact_mw, indptr, mz, intensity, device)
    print(f"  [ModelF2 Full Test n={len(te_idx):,}] Cosine={te_m_f2['cosine']:.5f} | Top5={te_m_f2['top5']:.4f} | Top10={te_m_f2['top10']:.4f} | Top20={te_m_f2['top20']:.4f}")

    # 3. Evaluate Count-FP Ensemble (F1 + F2) on Full Test (25,499) AND Heterogeneous GNN (EXP-V022/r04) + F1 + F2 on 5,000 Val / 5,000 Test!
    print("\n=== Evaluating Ensembles: (F1 + F2) vs (F1 + F2 + EXP-V022/r04 GATv2) ===")
    # Full 25,499 Test for F1 + F2 (50/50 L2-normalized spectral average)
    cos_f12 = t5_f12 = t10_f12 = t20_f12 = 0.0
    for s in range(0, len(te_idx), 512):
        idx = te_idx[s : s + 512]
        xf = torch.log1p(torch.from_numpy(fp_u8[idx]).to(device).float())
        xd = torch.from_numpy(desc_f32[idx]).to(device)
        x = torch.cat([xf, xd], dim=-1)
        xm = torch.from_numpy(exact_mw[idx]).to(device)
        yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            p1, _, _ = m_f1(x, xm)
            p2, _, _ = m_f2(x, xm)
        p1n = p1.float() / (torch.norm(p1.float(), dim=-1, keepdim=True) + 1e-8)
        p2n = p2.float() / (torch.norm(p2.float(), dim=-1, keepdim=True) + 1e-8)
        p_ens = 0.5 * p1n + 0.5 * p2n
        c, r5, r10, r20 = compute_metrics_batch(p_ens, yt)
        cos_f12 += c; t5_f12 += r5; t10_f12 += r10; t20_f12 += r20
    te_m_f12 = {
        "cosine": cos_f12 / len(te_idx),
        "top5": t5_f12 / len(te_idx),
        "top10": t10_f12 / len(te_idx),
        "top20": t20_f12 / len(te_idx),
    }
    print(
        f"  [CountFP Ensemble F1+F2 (Full Test n={len(te_idx):,})] "
        f"Cosine={te_m_f12['cosine']:.5f} | Top5={te_m_f12['top5']:.4f} | Top10={te_m_f12['top10']:.4f} | Top20={te_m_f12['top20']:.4f}"
    )

    # Heterogeneous Blend with EXP-V022/r04 (14-layer GATv2) on 3,000 Val (tune weights) & 5,000 Test (strict eval)
    rng = np.random.default_rng(42)
    va_sub = np.sort(rng.choice(va_idx, size=3000, replace=False))
    te_sub = np.sort(rng.choice(te_idx, size=5000, replace=False))

    p1_va = predict_spectra_subset(m_f1, va_sub, fp_u8, desc_f32, exact_mw, device)
    p2_va = predict_spectra_subset(m_f2, va_sub, fp_u8, desc_f32, exact_mw, device)
    p1_te = predict_spectra_subset(m_f1, te_sub, fp_u8, desc_f32, exact_mw, device)
    p2_te = predict_spectra_subset(m_f2, te_sub, fp_u8, desc_f32, exact_mw, device)
    del m_f1, m_f2
    torch.cuda.empty_cache()

    # Load EXP-V022/r04 and infer on va_sub & te_sub
    import run_full_feedback_off_experiment as FULL
    from spectral_feedback_support.data import make_graph

    state = torch.load(V022_RUN_DIR / "best_model.pth", map_location="cpu", weights_only=False)
    v022 = FULL.COMPONENT.ComponentModel(**state["model_config"]).to(device)
    v022.load_state_dict(state["model_state_dict"], strict=True)
    v022.eval()
    smiles = meta["smiles"].values

    def infer_v022(indices):
        graphs, valid_pos = [], []
        for pos, gi in enumerate(indices):
            try:
                graphs.append(make_graph(str(smiles[gi]), sample_id=int(gi)))
                valid_pos.append(pos)
            except Exception:
                pass
        out = np.zeros((len(indices), 1000), dtype=np.float32)
        loader = DataLoader(graphs, batch_size=48, shuffle=False)
        ptr = 0
        with torch.no_grad(), FULL.COMPONENT.installed(FULL.RECIPE):
            for batch in loader:
                batch = batch.to(device)
                pred, _, _ = FULL.BASE.forward(v022, batch)
                p = pred.detach().cpu().numpy().astype(np.float32)
                p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
                for row in p:
                    out[valid_pos[ptr]] = row
                    ptr += 1
        return out

    print("Running EXP-V022/r04 (51.96M GATv2) on 3,000 Val + 5,000 Test for heterogeneous blend...")
    pv_va = infer_v022(va_sub)
    pv_te = infer_v022(te_sub)
    del v022
    torch.cuda.empty_cache()

    yt_va = csr_to_dense_batch(indptr, mz, intensity, va_sub)
    yt_va_n = yt_va / (np.linalg.norm(yt_va, axis=1, keepdims=True) + 1e-8)
    yt_te = csr_to_dense_batch(indptr, mz, intensity, te_sub)
    yt_te_n = yt_te / (np.linalg.norm(yt_te, axis=1, keepdims=True) + 1e-8)

    # Optimize blend weights [w_f1, w_f2, w_v022] on Val Cosine
    def neg_val_cos(w):
        w = np.maximum(w, 0.0)
        if w.sum() < 1e-6:
            return 0.0
        p = w[0] * p1_va + w[1] * p2_va + w[2] * pv_va
        pn = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
        return -float(np.mean(np.sum(pn * yt_va_n, axis=1)))

    res_opt = minimize(neg_val_cos, np.array([0.35, 0.35, 0.30]), method="Nelder-Mead")
    w_opt = np.maximum(res_opt.x, 0.0)
    w_opt = w_opt / w_opt.sum()
    print(f"  Val-tuned Heterogeneous Weights (F1_ResNet, F2_SwiGLU, V022_GATv2) = {[round(float(x), 3) for x in w_opt]}")

    def eval_np(p_pred, yt_raw):
        pt = torch.from_numpy(p_pred)
        tt = torch.from_numpy(yt_raw)
        c, r5, r10, r20 = compute_metrics_batch(pt, tt)
        n = len(yt_raw)
        return {"cosine": c / n, "top5": r5 / n, "top10": r10 / n, "top20": r20 / n}

    te_v022_only = eval_np(pv_te, yt_te)
    te_f12_sub = eval_np(0.5 * p1_te + 0.5 * p2_te, yt_te)
    te_het = eval_np(w_opt[0] * p1_te + w_opt[1] * p2_te + w_opt[2] * pv_te, yt_te)

    print("\n=== Final Forward Comparison on 5,000 Strict Independent Test Molecules ===")
    print(f"  EXP-V022/r04 (GATv2 51.96M) Only : Cosine={te_v022_only['cosine']:.5f} | Top5={te_v022_only['top5']:.4f} | Top10={te_v022_only['top10']:.4f} | Top20={te_v022_only['top20']:.4f}")
    print(f"  CountFP BiDir (F1 + F2) Only     : Cosine={te_f12_sub['cosine']:.5f} | Top5={te_f12_sub['top5']:.4f} | Top10={te_f12_sub['top10']:.4f} | Top20={te_f12_sub['top20']:.4f}")
    print(f"  Heterogeneous (F1 + F2 + V022)   : Cosine={te_het['cosine']:.5f} | Top5={te_het['top5']:.4f} | Top10={te_het['top10']:.4f} | Top20={te_het['top20']:.4f}")

    summary = {
        "model_f1_val_cos": val_cos_f1,
        "model_f1_full_test": te_m_f1,
        "model_f2_val_cos": val_cos_f2,
        "model_f2_full_test": te_m_f2,
        "countfp_f1_f2_full_test": te_m_f12,
        "sub5k_v022_only": te_v022_only,
        "sub5k_f1_f2": te_f12_sub,
        "sub5k_heterogeneous_f1_f2_v022": te_het,
        "heterogeneous_weights": [float(x) for x in w_opt],
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    np.savez_compressed(out_dir / "het_weights.npz", weights=w_opt.astype(np.float32))
    out_json = Path("results/inverse_ms/forward_v085_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t_all:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
