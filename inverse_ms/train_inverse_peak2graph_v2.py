"""
Single Inverse Model v2 — Peak2Graph-LI v2
Addressing the exact 3 root causes of MW / Open-10k gap vs 9-Model Dual:
  1. High-m/z & Tiny-M+• Preservation:
     - Hybrid peak selection: Top-48 by intensity + Top-32 highest-m/z peaks (K=80, deduplicated)
       so tiny M+• and high-m/z isotope/diagnostic peaks are NEVER truncated.
     - Parallel Full-1,000-Bin Spectral Branch (3-channel: log1p(I*100), sqrt(I), Stein-Scott m/z^0.5*sqrt(I))
       fused into the Spectrum Encoder so ZERO information from any of the 1,000 bins is lost.
  2. Multi-Granularity Hard-Negative Batching + Tiered Margins:
     - Packs same-MW groups (mixing same-formula isomers AND same-MW different-formula molecules)
       adjacent to +-14 Da homologs in every batch (B=384).
     - Tiered additive margins: same-formula (+0.8), same-MW diff-formula (+0.6), near-MW/homolog (+0.4).
  3. Anti-Overfitting Regularization & Spectral Augmentation:
     - On-the-fly spectral intensity jitter + tiny-peak dropout during training.
     - Temperature clamping (scale <= 28.0) to stop Ep 15+ scale runaway.
     - Stronger molecular encoder dropout (0.22/0.28), weight decay (5e-4), label smoothing (0.03),
       and Early Stopping (patience=5).

Evaluated strictly on the EXACT same Full 10,000 Test AND Double-Unseen 1,006 Test!
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_feedback_support.data import split_for_smiles
from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.metrics import _binary_tanimoto_1_to_1
from inverse_ms.train_forward_v085 import csr_to_dense_batch
from inverse_ms.train_inverse_peak2graph import RelationalPeakTransformerLayer
from inverse_ms.train_srmgt_forward import SwiGLUBlock


def extract_hybrid_peak_tensors(indptr: np.ndarray, mz: np.ndarray, intensity: np.ndarray, max_peaks: int = 80, top_int: int = 48):
    """
    Hybrid Peak Selection (Fix 1):
      - Always take Top-48 peaks by intensity AND Top-32 highest-m/z peaks (with I >= 0.001 * max_I),
        deduplicated up to K=80 and sorted by m/z ascending.
      - Computes exact local isotope ratios (I[m+1]/I[m], I[m+2]/I[m], I[m-1]/I[m]) from full raw spectrum.
    """
    n = len(indptr) - 1
    peak_mz = np.zeros((n, max_peaks), dtype=np.int16)
    peak_feat = np.zeros((n, max_peaks, 10), dtype=np.float32)
    peak_mask = np.zeros((n, max_peaks), dtype=np.bool_)
    row_buf = np.zeros(1005, dtype=np.float32)

    for i in range(n):
        s, e = int(indptr[i]), int(indptr[i + 1])
        if e <= s:
            continue
        m_arr = mz[s:e]
        in_arr = intensity[s:e].astype(np.float32)
        valid = (m_arr >= 1) & (m_arr <= 1000) & (in_arr > 0)
        if not np.any(valid):
            continue
        m_arr = m_arr[valid].astype(np.int32)
        in_arr = in_arr[valid]
        max_i = float(in_arr.max())
        if max_i <= 0:
            continue
        in_norm = in_arr / max_i
        sum_i = float(in_norm.sum()) + 1e-6
        max_mz = int(m_arr.max())
        row_buf[m_arr] = in_norm

        if len(m_arr) <= max_peaks:
            sel = np.arange(len(m_arr))
        else:
            # 1) Top-48 by intensity
            idx_int = np.argpartition(in_norm, -top_int)[-top_int:]
            chosen = np.zeros(len(m_arr), dtype=np.bool_)
            chosen[idx_int] = True
            # 2) Remaining slots filled by highest-m/z peaks (preserving tiny M+• & high-m/z isotopes!)
            rem_slots = max_peaks - int(chosen.sum())
            rem_idx = np.where((~chosen) & (in_norm >= 0.001))[0]
            if len(rem_idx) > rem_slots:
                high_order = np.argpartition(m_arr[rem_idx], -rem_slots)[-rem_slots:]
                chosen[rem_idx[high_order]] = True
            else:
                chosen[rem_idx] = True
                # If still slots left, fill by intensity
                still = max_peaks - int(chosen.sum())
                if still > 0:
                    rem2 = np.where(~chosen)[0]
                    if len(rem2) > still:
                        top2 = np.argpartition(in_norm[rem2], -still)[-still:]
                        chosen[rem2[top2]] = True
                    else:
                        chosen[rem2] = True
            sel = np.where(chosen)[0]

        m_sel = m_arr[sel]
        i_sel = in_norm[sel]
        order = np.argsort(m_sel)
        m_sel = m_sel[order]
        i_sel = i_sel[order]
        k = len(m_sel)

        peak_mz[i, :k] = m_sel
        peak_mask[i, :k] = True

        iso_p1 = np.clip(row_buf[m_sel + 1] / (i_sel + 1e-6), 0.0, 2.0)
        iso_p2 = np.clip(row_buf[m_sel + 2] / (i_sel + 1e-6), 0.0, 2.0)
        iso_m1 = np.clip(row_buf[np.maximum(m_sel - 1, 0)] / (i_sel + 1e-6), 0.0, 2.0)

        peak_feat[i, :k, 0] = m_sel / 1000.0
        peak_feat[i, :k, 1] = np.log1p(i_sel * 100.0) / 5.0
        peak_feat[i, :k, 2] = np.sqrt(i_sel)
        peak_feat[i, :k, 3] = i_sel / sum_i
        peak_feat[i, :k, 4] = iso_p1
        peak_feat[i, :k, 5] = iso_p2
        peak_feat[i, :k, 6] = iso_m1
        peak_feat[i, :k, 7] = (max_mz - m_sel) / 1000.0
        peak_feat[i, :k, 8] = (m_sel % 2).astype(np.float32)
        peak_feat[i, :k, 9] = (m_sel % 14).astype(np.float32) / 14.0

        row_buf[m_arr] = 0.0

    return peak_mz, peak_feat, peak_mask


class DenseFullSpecBranch(nn.Module):
    """Full 1,000-bin 3-channel (log1p, sqrt, Stein-Scott) spectral encoder branch."""

    def __init__(self, out_dim: int = 512, dropout: float = 0.22):
        super().__init__()
        self.register_buffer("mz_sqrt", torch.sqrt(torch.arange(1, 1001, dtype=torch.float32) / 100.0))
        self.conv = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Conv1d(128, 192, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Conv1d(192, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.SiLU(),
        )
        # Global linear on raw 1,000-bin log1p+sqrt (preserves exact integer m/z positions!)
        self.lin = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2000, 768),
            nn.LayerNorm(768),
            nn.SiLU(),
            SwiGLUBlock(768, 1.5, dropout),
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(768 + 512),
            nn.Linear(768 + 512, out_dim),
            nn.SiLU(),
        )

    def forward(self, dense_raw: torch.Tensor) -> torch.Tensor:
        # dense_raw: (B, 1000) normalized [0..1]
        c_log = torch.log1p(dense_raw * 100.0) / 5.0
        c_sqrt = torch.sqrt(dense_raw.clamp(min=0.0) + 1e-8)
        c_ss = c_sqrt * self.mz_sqrt.unsqueeze(0)
        x3 = torch.stack([c_log, c_sqrt, c_ss], dim=1)  # (B, 3, 1000)
        h_c = self.conv(x3)  # (B, 256, 63)
        h_c_pool = torch.cat([h_c.mean(dim=-1), h_c.max(dim=-1).values], dim=-1)  # (B, 512)
        h_l = self.lin(torch.cat([c_log, c_ss], dim=-1))  # (B, 768)
        return self.fuse(torch.cat([h_l, h_c_pool], dim=-1))


class HybridSpectrumEncoderV2(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, n_layers: int = 4, global_dim: int = 512, m_tok: int = 8, tok_dim: int = 96, dropout: float = 0.16):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.mz_emb = nn.Embedding(1002, d_model // 2)
        self.feat_proj = nn.Linear(10, d_model // 2)
        self.in_norm = nn.LayerNorm(d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.diff_bias = nn.Embedding(502, n_heads)
        self.sum_bias = nn.Embedding(1002, n_heads)
        self.sign_bias = nn.Embedding(2, n_heads)

        self.layers = nn.ModuleList([RelationalPeakTransformerLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.dense_branch = DenseFullSpecBranch(out_dim=512, dropout=0.22)

        self.slot_queries = nn.Parameter(torch.randn(1, m_tok, d_model) * 0.02)
        self.slot_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.slot_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, tok_dim))

        cat_dim = d_model * 3 + 512
        self.global_proj = nn.Sequential(
            nn.LayerNorm(cat_dim),
            nn.Linear(cat_dim, global_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(global_dim * 2, global_dim),
        )
        self.aux_formula_mw = nn.Sequential(
            nn.LayerNorm(cat_dim),
            nn.Linear(cat_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 13),
        )

    def forward(self, peak_mz: torch.Tensor, peak_feat: torch.Tensor, peak_mask: torch.Tensor, dense_raw: torch.Tensor):
        B, K = peak_mz.shape
        device = peak_mz.device

        mz_clamped = peak_mz.long().clamp(0, 1001)
        x_peaks = self.in_norm(torch.cat([self.mz_emb(mz_clamped), self.feat_proj(peak_feat)], dim=-1))
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x_peaks], dim=1)
        valid_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), peak_mask], dim=1)

        diff = torch.abs(mz_clamped.unsqueeze(2) - mz_clamped.unsqueeze(1)).clamp(0, 501)
        msum = (mz_clamped.unsqueeze(2) + mz_clamped.unsqueeze(1)).clamp(0, 1001)
        msign = (mz_clamped.unsqueeze(2) > mz_clamped.unsqueeze(1)).long()
        p_bias = (self.diff_bias(diff) + self.sum_bias(msum) + self.sign_bias(msign)).permute(0, 3, 1, 2)

        full_bias = torch.zeros(B, self.n_heads, K + 1, K + 1, device=device, dtype=p_bias.dtype)
        full_bias[:, :, 1:, 1:] = p_bias

        for layer in self.layers:
            x = layer(x, full_bias, valid_mask)

        h_cls = x[:, 0]
        h_pk = x[:, 1:]
        denom = peak_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h_pk.dtype)
        h_mean = h_pk.sum(dim=1) / denom
        h_max = h_pk.masked_fill(~peak_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_dense = self.dense_branch(dense_raw)

        h_cat = torch.cat([h_cls, h_mean, h_max, h_dense], dim=-1)
        z_global = F.normalize(self.global_proj(h_cat), dim=-1)
        aux_pred = self.aux_formula_mw(h_cat)

        q = self.slot_queries.expand(B, -1, -1)
        slot_out, _ = self.slot_attn(q, h_pk, h_pk, key_padding_mask=(~peak_mask), need_weights=False)
        z_tok = F.normalize(self.slot_proj(slot_out), dim=-1)
        return z_global, z_tok, aux_pred


class RegularizedMolecularEncoderV2(nn.Module):
    def __init__(self, in_dim: int = 10443, hidden_dim: int = 1280, n_blocks: int = 4, global_dim: int = 512, m_tok: int = 8, tok_dim: int = 96, dropout: float = 0.28):
        super().__init__()
        self.m_tok = m_tok
        self.tok_dim = tok_dim
        self.in_proj = nn.Sequential(
            nn.Dropout(0.22),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([SwiGLUBlock(hidden_dim, 1.5, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.global_proj = nn.Linear(hidden_dim, global_dim)
        self.tok_proj = nn.Linear(hidden_dim, m_tok * tok_dim)

    def forward(self, x: torch.Tensor):
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        z_global = F.normalize(self.global_proj(h), dim=-1)
        z_tok = F.normalize(self.tok_proj(h).view(x.size(0), self.m_tok, self.tok_dim), dim=-1)
        return z_global, z_tok


class Peak2GraphLIv2(nn.Module):
    def __init__(self, m_tok: int = 8, tok_dim: int = 96):
        super().__init__()
        self.spec_enc = HybridSpectrumEncoderV2(d_model=256, n_heads=8, n_layers=4, global_dim=512, m_tok=m_tok, tok_dim=tok_dim)
        self.mol_enc = RegularizedMolecularEncoderV2(in_dim=10443, hidden_dim=1280, n_blocks=4, global_dim=512, m_tok=m_tok, tok_dim=tok_dim)
        self.log_scale_g = nn.Parameter(torch.tensor(math.log(14.0)))
        self.log_scale_m = nn.Parameter(torch.tensor(math.log(14.0)))

    def compute_sim_matrix(self, zs_g, zs_t, zm_g, zm_t):
        B, M, D = zs_t.shape
        sim_g = torch.matmul(zs_g, zm_g.T)
        pair_tok = torch.matmul(zs_t.reshape(B * M, D), zm_t.reshape(B * M, D).T).view(B, M, B, M)
        sim_m = pair_tok.max(dim=-1).values.mean(dim=1)
        # Fix 3: Clamp temperature <= 28.0 to prevent Ep 15+ overconfident collapse!
        scale_g = self.log_scale_g.exp().clamp(1.0, 28.0)
        scale_m = self.log_scale_m.exp().clamp(1.0, 28.0)
        return scale_g * sim_g + scale_m * sim_m


def build_multigranular_hard_batches(tr_idx: np.ndarray, formulas: np.ndarray, nom_mws: np.ndarray, batch_size: int, rng: np.random.Generator):
    """
    Fix 2: Multi-Granularity Hard-Negative Batching:
      - Group molecules by nominal MW, mixing 2 same-formula isomers + 2 same-MW diff-formula molecules,
        and pair adjacent MW / MW+14 (homolog) chunks into the same batch!
    """
    mw_to_f: Dict[int, Dict[str, List[int]]] = {}
    for gi in tr_idx:
        m = int(nom_mws[gi])
        f = str(formulas[gi]) if formulas[gi] else f"MW_{m}"
        mw_to_f.setdefault(m, {}).setdefault(f, []).append(int(gi))

    mw_chunks: Dict[int, List[List[int]]] = {}
    for m, fdict in mw_to_f.items():
        # Create 2-item isomer pairs first, then pair different formulas of same MW into 4-item chunks
        pairs = []
        f_keys = list(fdict.keys())
        rng.shuffle(f_keys)
        for fk in f_keys:
            lst = fdict[fk]
            if len(lst) > 1:
                rng.shuffle(lst)
            for s in range(0, len(lst), 2):
                pairs.append(lst[s : s + 2])
        rng.shuffle(pairs)
        chunks_m = []
        for s in range(0, len(pairs), 2):
            merged = pairs[s] + (pairs[s + 1] if s + 1 < len(pairs) else [])
            chunks_m.append(merged)
        mw_chunks[m] = chunks_m

    # Interleave MW and MW+14 homologs so every batch contains Iso + MW + Homolog hard negatives!
    all_mws = sorted(mw_chunks.keys())
    rng.shuffle(all_mws)
    super_chunks = []
    used = {m: 0 for m in all_mws}
    for m in all_mws:
        while used[m] < len(mw_chunks[m]):
            ch = list(mw_chunks[m][used[m]])
            used[m] += 1
            # Try to attach a +14 Da homolog chunk!
            hom = m + 14
            if hom in mw_chunks and used[hom] < len(mw_chunks[hom]):
                ch.extend(mw_chunks[hom][used[hom]])
                used[hom] += 1
            super_chunks.append(ch)

    rng.shuffle(super_chunks)
    flat = [x for ch in super_chunks for x in ch]
    batches = []
    for s in range(0, len(flat) - batch_size + 1, batch_size):
        batches.append(np.asarray(flat[s : s + batch_size], dtype=np.int64))
    return batches


def augment_spectrum_batch(peak_feat: torch.Tensor, peak_mask: torch.Tensor, dense_raw: torch.Tensor):
    """Fix 3: Lightweight on-the-fly EI-MS spectral augmentation (intensity jitter + tiny-peak drop)."""
    B = dense_raw.size(0)
    device = dense_raw.device
    # Multiplicative intensity jitter on dense spectrum
    jitter = torch.exp(torch.randn_like(dense_raw) * 0.12)
    dense_aug = (dense_raw * jitter).clamp(0.0, 1.0)
    # Random dropout of tiny peaks (I < 0.04) with p=0.08
    tiny_drop = (dense_raw < 0.04) & (torch.rand_like(dense_raw) < 0.08)
    dense_aug = dense_aug.masked_fill(tiny_drop, 0.0)

    # Mild jitter on peak_feat intensities & isotope ratios
    pf_aug = peak_feat.clone()
    pf_aug[..., 1:4] = (pf_aug[..., 1:4] * torch.exp(torch.randn(B, peak_feat.size(1), 3, device=device) * 0.08)).clamp(0.0, 2.0)
    pf_aug[..., 4:7] = (pf_aug[..., 4:7] + torch.randn(B, peak_feat.size(1), 3, device=device) * 0.015).clamp(0.0, 2.0)
    # Random drop of tiny peak tokens (sqrt(I) < 0.15) with p=0.06
    pk_drop = peak_mask & (peak_feat[..., 2] < 0.15) & (torch.rand(B, peak_feat.size(1), device=device) < 0.06)
    pm_aug = peak_mask & (~pk_drop)
    # Ensure at least 1 peak stays valid
    empty = ~pm_aug.any(dim=1)
    if empty.any():
        pm_aug[empty] = peak_mask[empty]
    return pf_aug, pm_aug, dense_aug


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=9e-4)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_full = r"D:\NExtIMS_scale\cache_full"
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    srmgt_dir = Path(r"D:\NExtIMS_scale\cache_srmgt")
    out_dir = Path(r"D:\NExtIMS_scale\exp_peak2graph_inverse_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Loading Dataset into RAM & Extracting Hybrid Top-80 Peak Tensors ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_full)
    smiles_arr = meta["smiles"].values
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])

    # Load uint8 FP arrays into RAM (2.5 GB total out of 31.4 GB RAM -> eliminates random mmap page faults!)
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)

    t_pk = time.time()
    peak_mz, peak_feat, peak_mask = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)
    print(f"  Extracted Hybrid Top-80 peak tensors (48 intensity + 32 high-m/z) in {time.time()-t_pk:.1f}s")

    tr_idx = np.where(inv_splits == "train")[0]
    va_idx = np.where(inv_splits == "val")[0]
    te_idx = np.where(inv_splits == "test")[0]
    du_test_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    _, f_int_ids = np.unique(formulas.astype(str), return_inverse=True)

    def fetch_mol_x(indices: np.ndarray) -> torch.Tensor:
        fp1 = torch.from_numpy(fp_u8[indices]).to(device, non_blocking=True)
        fp2 = torch.from_numpy(topo_u8[indices]).to(device, non_blocking=True)
        desc = torch.from_numpy(desc_f32[indices]).to(device, non_blocking=True)
        form = torch.from_numpy(mol_formula[indices] / 20.0).to(device, non_blocking=True)
        m0 = torch.from_numpy((mol_m0[indices] / 500.0)[:, None]).to(device, non_blocking=True)
        return torch.cat([torch.log1p(fp1.float()), torch.log1p(fp2.float()), desc, form, m0], dim=1)

    def fetch_dense_spec(indices: np.ndarray) -> torch.Tensor:
        arr = csr_to_dense_batch(indptr, mz, intensity, indices)
        mx = arr.max(axis=1, keepdims=True)
        arr = arr / np.maximum(mx, 1e-6)
        return torch.from_numpy(arr).to(device, non_blocking=True)

    model = Peak2GraphLIv2(m_tok=8, tok_dim=96).to(device)
    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.992
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [2/4] Training Single Inverse Model Peak2Graph-LI v2 ({n_params/1e6:.2f}M params, bs={args.batch_size}, ep={args.epochs}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    est_steps = len(tr_idx) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * est_steps + 50, pct_start=0.08, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    rng = np.random.default_rng(2028)

    @torch.no_grad()
    def eval_val_open10k(net) -> float:
        net.eval()
        zs_g_l, zs_t_l, zm_g_l, zm_t_l = [], [], [], []
        for s in range(0, len(va_idx), 512):
            idx = va_idx[s : s + 512]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                sg, st, _ = net.spec_enc(
                    torch.from_numpy(peak_mz[idx]).to(device),
                    torch.from_numpy(peak_feat[idx]).to(device),
                    torch.from_numpy(peak_mask[idx]).to(device),
                    fetch_dense_spec(idx),
                )
                mg, mt = net.mol_enc(fetch_mol_x(idx))
            zs_g_l.append(sg.float()); zs_t_l.append(st.float())
            zm_g_l.append(mg.float()); zm_t_l.append(mt.float())
        zs_g = torch.cat(zs_g_l, dim=0); zs_t = torch.cat(zs_t_l, dim=0)
        zm_g = torch.cat(zm_g_l, dim=0); zm_t = torch.cat(zm_t_l, dim=0)
        sg_w = float(net.log_scale_g.exp().clamp(1.0, 28.0).item())
        sm_w = float(net.log_scale_m.exp().clamp(1.0, 28.0).item())

        hits = 0
        for s in range(0, len(va_idx), 256):
            e = min(len(va_idx), s + 256)
            g_sc = torch.matmul(zs_g[s:e], zm_g.T)
            top_c = torch.topk(g_sc, k=64, dim=1).indices
            s_g = (zs_g[s:e].unsqueeze(1) * zm_g[top_c]).sum(dim=-1)
            s_m = torch.einsum("bmd,bknd->bkmn", zs_t[s:e], zm_t[top_c]).max(dim=-1).values.mean(dim=-1)
            tot = sg_w * s_g + sm_w * s_m
            pred = top_c[torch.arange(e - s, device=device), tot.argmax(dim=1)]
            hits += int((pred == torch.arange(s, e, device=device)).sum().item())
        return hits / len(va_idx)

    best_val_top1 = 0.0
    no_imp = 0
    best_path = out_dir / "peak2graph_li_v2_best.pt"

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        batches = build_multigranular_hard_batches(tr_idx, formulas, nom_mws, args.batch_size, rng)
        loss_sum = 0.0
        n_steps = len(batches)

        for step_i, b_idx in enumerate(batches, start=1):
            pmz = torch.from_numpy(peak_mz[b_idx]).to(device, non_blocking=True)
            pft = torch.from_numpy(peak_feat[b_idx]).to(device, non_blocking=True)
            pmk = torch.from_numpy(peak_mask[b_idx]).to(device, non_blocking=True)
            dspec = fetch_dense_spec(b_idx)
            pft, pmk, dspec = augment_spectrum_batch(pft, pmk, dspec)
            mx = fetch_mol_x(b_idx)

            aux_target = torch.cat(
                [torch.from_numpy(mol_formula[b_idx] / 20.0), torch.from_numpy((mol_m0[b_idx] / 500.0)[:, None])],
                dim=1,
            ).to(device, non_blocking=True)

            # Fix 2: Tiered hard-negative margins (Iso +0.8, Same-MW diff-formula +0.6, Near-MW/Homolog +0.4)
            f_ids = torch.from_numpy(f_int_ids[b_idx]).to(device, non_blocking=True)
            mws_t = torch.from_numpy(nom_mws[b_idx]).to(device, non_blocking=True)
            eye = torch.eye(len(b_idx), dtype=torch.bool, device=device)
            same_f = (f_ids.unsqueeze(1) == f_ids.unsqueeze(0)) & (~eye)
            mw_diff = torch.abs(mws_t.unsqueeze(1) - mws_t.unsqueeze(0))
            same_mw_diff_f = (mw_diff == 0) & (~same_f) & (~eye)
            near_hom = ((mw_diff == 1) | (mw_diff == 2) | (mw_diff == 14)) & (~eye)
            margin = same_f.float() * 0.8 + same_mw_diff_f.float() * 0.6 + near_hom.float() * 0.4

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                zs_g, zs_t, aux_pred = model.spec_enc(pmz, pft, pmk, dspec)
                zm_g, zm_t = model.mol_enc(mx)
                sim = model.compute_sim_matrix(zs_g, zs_t, zm_g, zm_t) + margin.to(zs_g.dtype)
                labels = torch.arange(len(b_idx), device=device)
                loss_nce = 0.5 * (
                    F.cross_entropy(sim, labels, label_smoothing=0.03)
                    + F.cross_entropy(sim.T, labels, label_smoothing=0.03)
                )
                loss_aux = F.smooth_l1_loss(aux_pred, aux_target)
                loss = loss_nce + 0.6 * loss_aux

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            if step_i % 10 == 0:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.detach().cpu(), alpha=1.0 - ema_decay)

            loss_sum += float(loss.item())
            if step_i % 200 == 0:
                print(f"    [Ep {ep:2d} step {step_i:3d}/{n_steps}] loss={loss_sum/step_i:.4f} | {time.time()-t_ep:.0f}s")

        if ep >= 5:
            orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            val_open = eval_val_open10k(model)
            sg_val = model.log_scale_g.exp().clamp(1.0, 28.0).item()
            sm_val = model.log_scale_m.exp().clamp(1.0, 28.0).item()
            if val_open > best_val_top1 + 1e-4:
                best_val_top1 = val_open
                torch.save(ema_state, best_path)
                no_imp = 0
                mark = "*"
            else:
                no_imp += 1
                mark = ""
            model.load_state_dict(orig_state)
        else:
            val_open = eval_val_open10k(model)
            sg_val = model.log_scale_g.exp().clamp(1.0, 28.0).item()
            sm_val = model.log_scale_m.exp().clamp(1.0, 28.0).item()
            mark = ""
            if val_open > best_val_top1 + 1e-4:
                best_val_top1 = val_open
                torch.save(model.state_dict(), best_path)
                no_imp = 0
                mark = "*"
        print(
            f"  Ep {ep:2d}/{args.epochs} | tr_loss={loss_sum/n_steps:.4f} | val_Open10k_Top1={val_open*100:.2f}% | "
            f"scale_g={sg_val:.1f}, scale_m={sm_val:.1f} | {time.time()-t_ep:.1f}s {mark}"
        )
        if ep >= 10 and no_imp >= 5:
            print(f"  Early stopping at epoch {ep} (best val_Open10k_Top1={best_val_top1*100:.2f}%)")
            break

    # --- [3/4] Offline Pre-computation of ALL 256,036 Molecule Embeddings ---
    print("\n=== [3/4] Pre-computing Offline Embeddings for ALL 256,036 Molecules ===")
    best_model = copy.deepcopy(model)
    best_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    best_model.eval()
    sg_w = float(best_model.log_scale_g.exp().clamp(1.0, 28.0).item())
    sm_w = float(best_model.log_scale_m.exp().clamp(1.0, 28.0).item())

    t_pre = time.time()
    n_all = len(meta)
    all_mg = np.zeros((n_all, 512), dtype=np.float16)
    all_mt = np.zeros((n_all, 8, 96), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, n_all, 1024):
            e = min(n_all, s + 1024)
            idx = np.arange(s, e, dtype=np.int64)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                mg, mt = best_model.mol_enc(fetch_mol_x(idx))
            all_mg[s:e] = mg.cpu().numpy().astype(np.float16)
            all_mt[s:e] = mt.cpu().numpy().astype(np.float16)
    print(f"  Pre-computed 256,036 molecule embeddings in {time.time()-t_pre:.1f}s")

    # --- [4/4] Strict Evaluation on Full 10,000 Test AND Double-Unseen 1,006 Test ---
    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx_i, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx_i)
        mw_to_idx.setdefault(int(m), []).append(idx_i)

    @torch.no_grad()
    def eval_query_set(name: str, q_indices: np.ndarray):
        q_sg_l, q_st_l = [], []
        for s in range(0, len(q_indices), 512):
            idx = q_indices[s : s + 512]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                sg, st, _ = best_model.spec_enc(
                    torch.from_numpy(peak_mz[idx]).to(device),
                    torch.from_numpy(peak_feat[idx]).to(device),
                    torch.from_numpy(peak_mask[idx]).to(device),
                    fetch_dense_spec(idx),
                )
            q_sg_l.append(sg.float()); q_st_l.append(st.float())
        q_sg = torch.cat(q_sg_l, dim=0); q_st = torch.cat(q_st_l, dim=0)

        def score_pool(li: int, pool_arr: np.ndarray) -> np.ndarray:
            mg = torch.from_numpy(all_mg[pool_arr]).to(device, dtype=torch.float32)
            mt = torch.from_numpy(all_mt[pool_arr]).to(device, dtype=torch.float32)
            s_g = torch.matmul(mg, q_sg[li])
            s_m = torch.einsum("md,knd->kmn", q_st[li], mt).max(dim=-1).values.mean(dim=-1)
            return (sg_w * s_g + sm_w * s_m).cpu().numpy()

        rng_ev = np.random.default_rng(42)
        r_iso, t_iso, r_mw, t_mw = [], [], [], []
        for li, gi in enumerate(q_indices):
            gi = int(gi)
            fp = formula_to_idx.get(formulas[gi], [])
            if len(fp) >= 2:
                pa = np.asarray(fp, dtype=np.int64)
                sc = score_pool(li, pa)
                tp = int(np.where(pa == gi)[0][0])
                r_iso.append(int(np.sum(sc > sc[tp])) + 1)
                t_iso.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(pa[int(np.argmax(sc))])]))

            mp = mw_to_idx.get(int(nom_mws[gi]), [])
            if len(mp) >= 2:
                if len(mp) > 100:
                    others = [x for x in mp if x != gi]
                    pa = np.concatenate([[gi], rng_ev.choice(others, size=99, replace=False)])
                else:
                    pa = np.asarray(mp, dtype=np.int64)
                sc = score_pool(li, pa)
                tp = int(np.where(pa == gi)[0][0])
                r_mw.append(int(np.sum(sc > sc[tp])) + 1)
                t_mw.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(pa[int(np.argmax(sc))])]))

        t_open_start = time.time()
        open_mg = torch.from_numpy(all_mg[te_idx]).to(device, dtype=torch.float32)
        open_mt = torch.from_numpy(all_mt[te_idx]).to(device, dtype=torch.float32)
        te_pos_map = {int(g): i for i, g in enumerate(te_idx)}

        r_open, t_open = [], []
        for s in range(0, len(q_indices), 256):
            e = min(len(q_indices), s + 256)
            g_sc = torch.matmul(q_sg[s:e], open_mg.T)
            top_k = torch.topk(g_sc, k=100, dim=1).indices
            s_g = (q_sg[s:e].unsqueeze(1) * open_mg[top_k]).sum(dim=-1)
            s_m = torch.einsum("bmd,bknd->bkmn", q_st[s:e], open_mt[top_k]).max(dim=-1).values.mean(dim=-1)
            tot = (sg_w * s_g + sm_w * s_m).cpu().numpy()
            top_k_np = top_k.cpu().numpy()
            g_sc_np = g_sc.cpu().numpy()
            for bi in range(e - s):
                gi = int(q_indices[s + bi])
                tp_global = te_pos_map[gi]
                cand_row = top_k_np[bi]
                best_gi = int(te_idx[cand_row[int(np.argmax(tot[bi]))]])
                t_open.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[best_gi]))
                where = np.where(cand_row == tp_global)[0]
                if len(where) > 0:
                    rk = int(np.sum(tot[bi] > tot[bi, int(where[0])])) + 1
                else:
                    rk = int(np.sum(g_sc_np[bi] > g_sc_np[bi, tp_global])) + 1
                r_open.append(rk)
        open_ms_per_q = (time.time() - t_open_start) * 1000.0 / len(q_indices)

        def _agg(ranks, tans):
            ra = np.asarray(ranks, dtype=np.float32)
            return {
                "n": len(ranks),
                "top1": float(np.mean(ra == 1)),
                "top5": float(np.mean(ra <= 5)),
                "top10": float(np.mean(ra <= 10)),
                "mrr": float(np.mean(1.0 / ra)),
                "tan1": float(np.mean(tans)),
            }

        res = {"iso": _agg(r_iso, t_iso), "mw": _agg(r_mw, t_mw), "open10k": _agg(r_open, t_open), "open10k_ms_per_query": round(open_ms_per_q, 3)}
        print(f"\n=== [{name}] (n={len(q_indices):,}, Open-10k latency={open_ms_per_q:.2f} ms/query) ===")
        for k_nm in ("iso", "mw", "open10k"):
            m = res[k_nm]
            print(f"  {k_nm:8s} (n={m['n']:5d}): Top-1={m['top1']*100:5.2f}% | Top-5={m['top5']*100:5.2f}% | Top-10={m['top10']*100:5.2f}% | MRR={m['mrr']:.4f} | Tan@1={m['tan1']:.4f}")
        return res

    res_full10k = eval_query_set("Full 10,000 Unseen Test (Peak2Graph-LI v2)", te_idx)
    res_du1k = eval_query_set("Double-Unseen 1,006 Test (Peak2Graph-LI v2)", du_test_idx)

    summary = {
        "n_params": int(n_params),
        "epochs_max": args.epochs,
        "best_val_open10k_top1": best_val_top1,
        "full_10k_test": res_full10k,
        "double_unseen_1k": res_du1k,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = Path("results/inverse_ms/peak2graph_v2_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
