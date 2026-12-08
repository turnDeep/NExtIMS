"""
Push Forward EI-MS on GTX 1650 Ti past Raw Cosine >= 0.850 (Strict Leak-Free Test).

Upgrades over v085 baseline (which already reached 0.84104):
  1. 10,430-dim Multi-Scale Structural Input:
     Count-ECFP2/4/6 + FCFP4 + MACCS + 24 ChemDesc (5,310d)
     + Count AtomPair (2048d) + RDKit Path (2048d) + Count Torsion (1024d)
  2. Full ~243k Real Measured Train Spectra (204,959 primary + ~38k train-only duplicates, 0% val/test leak)
  3. Strong Regularization against overfitting:
     Input Feature Dropout (0.15-0.18) + Block Dropout (0.25-0.26) + Weight Decay (8e-4..1e-3) + EMA
  4. Two diverse 10,430d SwiGLU models (F3: Wide H=1536 4B; F4: Deep H=1280 6B)
  5. 5-Model Heterogeneous Ensemble (F1 ResNet + F2 SwiGLU + F3 TopoSwiGLU-Wide + F4 TopoSwiGLU-Deep
     + EXP-V022/r04 14-layer GATv2) + Validation-tuned Power Sharpening (pred ** gamma)!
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
from inverse_ms.train_forward_v085 import (
    BiDirCountFPModel,
    _SwiGLUResBlock,
    build_neutral_loss_target,
    compute_metrics_batch,
    csr_to_dense_batch,
    predict_spectra_subset,
)


class BiDirTopoSwiGLU(nn.Module):
    """Regularized 10,430d SwiGLU Bidirectional Forward EI-MS Model with Input Feature Dropout."""

    def __init__(
        self,
        in_dim: int = 10430,
        spec_dim: int = 1000,
        hidden_dim: int = 1536,
        n_blocks: int = 4,
        dropout: float = 0.26,
        input_dropout: float = 0.15,
    ):
        super().__init__()
        self.spec_dim = spec_dim
        self.input_dropout = input_dropout
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([_SwiGLUResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(hidden_dim)

        self.direct_head = nn.Linear(hidden_dim, spec_dim)
        self.nl_head = nn.Linear(hidden_dim, spec_dim)
        self.gate_head = nn.Linear(hidden_dim, spec_dim)

        self.spec_conv = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 1, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.spec_conv[-1].weight)
        nn.init.zeros_(self.spec_conv[-1].bias)

    def forward(self, x: torch.Tensor, exact_mw: torch.Tensor):
        if self.training and self.input_dropout > 0.0:
            # Drop only fingerprint features (keep last 24 chem descriptors intact!)
            x_fp = F.dropout(x[:, :-24], p=self.input_dropout, training=True)
            x = torch.cat([x_fp, x[:, -24:]], dim=-1)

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
        delta = self.spec_conv(torch.stack([coarse, gate], dim=1)).squeeze(1)
        pred = F.relu(coarse + delta)

        mz_grid = torch.arange(1, self.spec_dim + 1, device=x.device).unsqueeze(0)
        mask = (mz_grid <= (exact_mw.round().unsqueeze(1) + 4.0)).to(pred.dtype)
        return pred * mask, direct * mask, nl_raw


@torch.no_grad()
def evaluate_topo_model(
    model: nn.Module,
    indices: np.ndarray,
    fp_u8: np.ndarray,
    topo_u8: np.ndarray,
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
        x1 = torch.log1p(torch.from_numpy(fp_u8[idx]).to(device).float())
        x2 = torch.log1p(torch.from_numpy(topo_u8[idx]).to(device).float())
        xd = torch.from_numpy(desc_f32[idx]).to(device)
        x = torch.cat([x1, x2, xd], dim=-1)
        xm = torch.from_numpy(exact_mw[idx]).to(device)
        yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred, _, _ = model(x, xm)
        c, r5, r10, r20 = compute_metrics_batch(pred.float(), yt)
        cos_s += c; t5_s += r5; t10_s += r10; t20_s += r20
    return {"cosine": cos_s / n, "top5": t5_s / n, "top10": t10_s / n, "top20": t20_s / n}


@torch.no_grad()
def predict_topo_subset(
    model: nn.Module,
    indices: np.ndarray,
    fp_u8: np.ndarray,
    topo_u8: np.ndarray,
    desc_f32: np.ndarray,
    exact_mw: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    outs = []
    for s in range(0, len(indices), batch_size):
        idx = indices[s : s + batch_size]
        x1 = torch.log1p(torch.from_numpy(fp_u8[idx]).to(device).float())
        x2 = torch.log1p(torch.from_numpy(topo_u8[idx]).to(device).float())
        xd = torch.from_numpy(desc_f32[idx]).to(device)
        x = torch.cat([x1, x2, xd], dim=-1)
        xm = torch.from_numpy(exact_mw[idx]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred, _, _ = model(x, xm)
        p = pred.float()
        p = p / (torch.norm(p, dim=-1, keepdim=True) + 1e-8)
        outs.append(p.cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def train_topo_model(
    name: str,
    hidden_dim: int,
    n_blocks: int,
    dropout: float,
    input_dropout: float,
    weight_decay: float,
    seed: int,
    tr_mol_ids: np.ndarray,
    tr_spec_ids: np.ndarray,
    va_idx: np.ndarray,
    fp_u8: np.ndarray,
    topo_u8: np.ndarray,
    desc_f32: np.ndarray,
    exact_mw: np.ndarray,
    all_indptr: np.ndarray,
    all_mz: np.ndarray,
    all_int: np.ndarray,
    val_indptr: np.ndarray,
    val_mz: np.ndarray,
    val_int: np.ndarray,
    device: torch.device,
    epochs: int = 28,
    batch_size: int = 512,
    lr: float = 1.4e-3,
    ckpt_path: str = "",
):
    t0 = time.time()
    torch.manual_seed(seed)
    model = BiDirTopoSwiGLU(
        in_dim=10430,
        spec_dim=1000,
        hidden_dim=hidden_dim,
        n_blocks=n_blocks,
        dropout=dropout,
        input_dropout=input_dropout,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_tr = len(tr_mol_ids)
    print(f"\n=== Training {name} (H={hidden_dim}, B={n_blocks}, {n_params:.2f}M params, N_tr={n_tr:,}, ep={epochs}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = (n_tr + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_cos = -1.0
    best_state = None
    rng = np.random.default_rng(seed)
    step = 0

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(n_tr)
        tr_cos_sum = 0.0

        for s in range(0, n_tr, batch_size):
            step += 1
            p_idx = perm[s : s + batch_size]
            m_idx = tr_mol_ids[p_idx]
            sp_idx = tr_spec_ids[p_idx]

            x1 = torch.log1p(torch.from_numpy(fp_u8[m_idx]).to(device, non_blocking=True).float())
            x2 = torch.log1p(torch.from_numpy(topo_u8[m_idx]).to(device, non_blocking=True).float())
            xd = torch.from_numpy(desc_f32[m_idx]).to(device, non_blocking=True)
            x = torch.cat([x1, x2, xd], dim=-1)
            xm = torch.from_numpy(exact_mw[m_idx]).to(device, non_blocking=True)
            yt = torch.from_numpy(csr_to_dense_batch(all_indptr, all_mz, all_int, sp_idx)).to(device, non_blocking=True)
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

            ema_decay = min(0.9985, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

            tr_cos_sum += float(cos_main.item()) * len(p_idx)

        val_m = evaluate_topo_model(ema_model, va_idx, fp_u8, topo_u8, desc_f32, exact_mw, val_indptr, val_mz, val_int, device)
        mark = ""
        if val_m["cosine"] > best_cos:
            best_cos = val_m["cosine"]
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            mark = "*"
        if ep <= 4 or ep % 4 == 0 or mark == "*" or ep == epochs:
            print(
                f"  Ep {ep:2d}/{epochs} | tr_cos={tr_cos_sum/n_tr:.4f} | "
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
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    spec_dir = Path(r"D:\NExtIMS_scale\cache_full")
    out_dir = Path(r"D:\NExtIMS_scale\exp_fwd_v085")

    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode="r")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    exact_mw = np.load(cfp_dir / "exact_mw_f32.npy")
    splits = np.load(cfp_dir / "v022_splits.npy")
    meta = pd.read_parquet(spec_dir / "meta.parquet")
    spec = np.load(spec_dir / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]

    # Merge primary train spectra + extra train-only spectra into unified CSR table for training
    extra = np.load(cfp_dir / "extra_train_spectra.npz")
    tr_base = np.where(splits == "train")[0]
    va_idx = np.where(splits == "validation")[0]
    te_idx = np.where(splits == "test")[0]

    n_base_spec = len(indptr) - 1
    n_extra = len(extra["mol_idx"])
    comb_indptr = np.concatenate([indptr, extra["indptr"][1:] + indptr[-1]])
    comb_mz = np.concatenate([mz, extra["mz"]])
    comb_int = np.concatenate([intensity, extra["intensity"]])

    tr_mol_ids = np.concatenate([tr_base, extra["mol_idx"]])
    tr_spec_ids = np.concatenate([tr_base, np.arange(n_base_spec, n_base_spec + n_extra, dtype=np.int64)])
    print(f"=== Push >= 0.850 Forward EI-MS on {device} ===")
    print(f"  Train spectra: {len(tr_base):,} primary + {n_extra:,} extra = {len(tr_mol_ids):,} (0% val/test leak)")
    print(f"  Val={len(va_idx):,} | Test={len(te_idx):,}")

    # 1. Train Model F3: Wide Regularized 10,430d SwiGLU (H=1536, 4 blocks)
    m_f3, val_cos_f3 = train_topo_model(
        "ModelF3_TopoSwiGLU_Wide_H1536_4B",
        1536, 4, 0.26, 0.15, 8e-4, 42,
        tr_mol_ids, tr_spec_ids, va_idx,
        fp_u8, topo_u8, desc_f32, exact_mw,
        comb_indptr, comb_mz, comb_int, indptr, mz, intensity,
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=1.4e-3,
        ckpt_path=str(out_dir / "model_f3_topo_swiglu_wide.pt"),
    )
    te_m_f3 = evaluate_topo_model(m_f3, te_idx, fp_u8, topo_u8, desc_f32, exact_mw, indptr, mz, intensity, device)
    print(f"  [ModelF3 Full Test n={len(te_idx):,}] Cosine={te_m_f3['cosine']:.5f} | Top5={te_m_f3['top5']:.4f} | Top10={te_m_f3['top10']:.4f} | Top20={te_m_f3['top20']:.4f}")

    # 2. Train Model F4: Deep Regularized 10,430d SwiGLU (H=1280, 6 blocks, seed=777)
    m_f4, val_cos_f4 = train_topo_model(
        "ModelF4_TopoSwiGLU_Deep_H1280_6B",
        1280, 6, 0.25, 0.18, 1e-3, 777,
        tr_mol_ids, tr_spec_ids, va_idx,
        fp_u8, topo_u8, desc_f32, exact_mw,
        comb_indptr, comb_mz, comb_int, indptr, mz, intensity,
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=1.3e-3,
        ckpt_path=str(out_dir / "model_f4_topo_swiglu_deep.pt"),
    )
    te_m_f4 = evaluate_topo_model(m_f4, te_idx, fp_u8, topo_u8, desc_f32, exact_mw, indptr, mz, intensity, device)
    print(f"  [ModelF4 Full Test n={len(te_idx):,}] Cosine={te_m_f4['cosine']:.5f} | Top5={te_m_f4['top5']:.4f} | Top10={te_m_f4['top10']:.4f} | Top20={te_m_f4['top20']:.4f}")

    # 3. 5-Model Heterogeneous Ensemble (F1 + F2 + F3 + F4 + EXP-V022/r04 GATv2) + Power Sharpening
    print("\n=== Evaluating 5-Model Heterogeneous Ensemble + Power Sharpening ===")
    rng = np.random.default_rng(42)
    va_sub = np.sort(rng.choice(va_idx, size=3000, replace=False))
    te_sub = np.sort(rng.choice(te_idx, size=5000, replace=False))

    p3_va = predict_topo_subset(m_f3, va_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
    p4_va = predict_topo_subset(m_f4, va_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
    p3_te = predict_topo_subset(m_f3, te_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
    p4_te = predict_topo_subset(m_f4, te_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f3, m_f4
    torch.cuda.empty_cache()

    # Load F1 & F2
    m_f1 = BiDirCountFPModel(5310, 1000, 1536, 4, "resnet").to(device)
    m_f1.load_state_dict(torch.load(out_dir / "model_f1_resnet.pt", map_location=device, weights_only=True))
    p1_va = predict_spectra_subset(m_f1, va_sub, fp_u8, desc_f32, exact_mw, device)
    p1_te = predict_spectra_subset(m_f1, te_sub, fp_u8, desc_f32, exact_mw, device)
    del m_f1

    m_f2 = BiDirCountFPModel(5310, 1000, 1280, 4, "swiglu").to(device)
    m_f2.load_state_dict(torch.load(out_dir / "model_f2_swiglu.pt", map_location=device, weights_only=True))
    p2_va = predict_spectra_subset(m_f2, va_sub, fp_u8, desc_f32, exact_mw, device)
    p2_te = predict_spectra_subset(m_f2, te_sub, fp_u8, desc_f32, exact_mw, device)
    del m_f2
    torch.cuda.empty_cache()

    # Load EXP-V022/r04 (14-layer GATv2)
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

    pv_va = infer_v022(va_sub)
    pv_te = infer_v022(te_sub)
    del v022
    torch.cuda.empty_cache()

    yt_va = csr_to_dense_batch(indptr, mz, intensity, va_sub)
    yt_va_n = yt_va / (np.linalg.norm(yt_va, axis=1, keepdims=True) + 1e-8)
    yt_te = csr_to_dense_batch(indptr, mz, intensity, te_sub)

    # Optimize 5 model weights + power sharpening gamma strictly on Validation
    va_stack = [p1_va, p2_va, p3_va, p4_va, pv_va]
    te_stack = [p1_te, p2_te, p3_te, p4_te, pv_te]

    def neg_val_cos(params):
        w = np.maximum(params[:5], 0.0)
        gamma = float(np.clip(params[5], 0.7, 1.6))
        if w.sum() < 1e-6:
            return 0.0
        w = w / w.sum()
        p = sum(wi * pi for wi, pi in zip(w, va_stack))
        p = np.power(np.maximum(p, 0.0), gamma)
        pn = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
        return -float(np.mean(np.sum(pn * yt_va_n, axis=1)))

    res_opt = minimize(neg_val_cos, np.array([0.10, 0.20, 0.25, 0.25, 0.20, 1.05]), method="Nelder-Mead", options={"maxiter": 600})
    w_opt = np.maximum(res_opt.x[:5], 0.0)
    w_opt = w_opt / w_opt.sum()
    gamma_opt = float(np.clip(res_opt.x[5], 0.7, 1.6))
    print(f"  Val-tuned 5-Model Weights (F1, F2, F3, F4, V022) = {[round(float(x), 3) for x in w_opt]} | gamma={gamma_opt:.4f}")
    print(f"  Val Cosine (5-Model + Sharpening) = {-res_opt.fun:.5f}")

    def eval_np(p_pred, yt_raw):
        c, r5, r10, r20 = compute_metrics_batch(torch.from_numpy(p_pred), torch.from_numpy(yt_raw))
        n = len(yt_raw)
        return {"cosine": c / n, "top5": r5 / n, "top10": r10 / n, "top20": r20 / n}

    p_f34_te = 0.5 * p3_te + 0.5 * p4_te
    p_5m_linear = sum(wi * pi for wi, pi in zip(w_opt, te_stack))
    p_5m_sharp = np.power(np.maximum(p_5m_linear, 0.0), gamma_opt)

    te_f34 = eval_np(p_f34_te, yt_te)
    te_5m_lin = eval_np(p_5m_linear, yt_te)
    te_5m_sh = eval_np(p_5m_sharp, yt_te)

    print("\n=== Final 5,000 Strict Independent Test Comparison ===")
    print(f"  TopoSwiGLU-V2 (F3 + F4) Only         : Cosine={te_f34['cosine']:.5f} | Top5={te_f34['top5']:.4f} | Top10={te_f34['top10']:.4f} | Top20={te_f34['top20']:.4f}")
    print(f"  5-Model Linear (F1+F2+F3+F4+V022)    : Cosine={te_5m_lin['cosine']:.5f} | Top5={te_5m_lin['top5']:.4f} | Top10={te_5m_lin['top10']:.4f} | Top20={te_5m_lin['top20']:.4f}")
    print(f"  5-Model + Power Sharpening (g={gamma_opt:.3f}) : Cosine={te_5m_sh['cosine']:.5f} | Top5={te_5m_sh['top5']:.4f} | Top10={te_5m_sh['top10']:.4f} | Top20={te_5m_sh['top20']:.4f}")

    summary = {
        "n_train_total_spectra": int(len(tr_mol_ids)),
        "model_f3_val_cos": val_cos_f3,
        "model_f3_full_test": te_m_f3,
        "model_f4_val_cos": val_cos_f4,
        "model_f4_full_test": te_m_f4,
        "sub5k_f3_f4": te_f34,
        "sub5k_5model_linear": te_5m_lin,
        "sub5k_5model_sharpened": te_5m_sh,
        "weights_5model": [float(x) for x in w_opt],
        "gamma_sharpening": gamma_opt,
        "val_cos_5model_sharpened": float(-res_opt.fun),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    np.savez_compressed(out_dir / "het5_weights.npz", weights=w_opt.astype(np.float32), gamma=np.array([gamma_opt], dtype=np.float32))
    out_json = Path("results/inverse_ms/forward_v085_push_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t_all:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
