"""
UniMS: Single Unified Bidirectional EI-MS Foundation Model (1 Checkpoint for Forward + Inverse + Dual!)
100% standalone script (runs seamlessly on Google Colab L4/A100/G4/T4 and local GPU).

Unifies Peak2Graph-LI v3 (Inverse) + SR-MGT (Forward) into ONE single ~92M-param model:
  1. Shared Molecular Backbone:
     - 2L Edge-MPNN + 3L Graphormer (D=256, 8h, GPU Shortest-Path Distance Bias + Bond-Type Bias)
     - 4B SwiGLU Motif Backbone (H=1408) + Bidirectional Atom <-> Motif Cross-Attention
  2. Asymmetric Clean/Masked Dual-Path (cures Forward vs Inverse regularization conflict):
     - Forward Path (100% Clean Stoichiometry): Multi-Head Physics Subgraph Mass-Routing Head
       (1-bond + ring-2-bond cleavages, Stevenson's-Rule charge competition, 7-bin dH rearrangement,
       per-fragment analytical isotope envelope) + Dual Diverse Bidirectional Residual Heads + Mass Mask.
     - Inverse Retrieval Path (Feature-Masked Adapter + Graph Atom Slot Attention):
       Combines masked Count/Topo-FP shortcut + Graphormer atoms + detached/scaled trunk ->
       z_mol_g (512d) + Z_mol_t (8 x 96d) with zero ID-barcode memorization.
  3. Spectrum Encoder (HybridSpectrumEncoderV3):
     - Hybrid Top-80 peaks (48 intensity + 32 high-m/z) -> 4L Relational Δm/Σm Peak-Transition Transformer
     - Parallel Full-1,000-Bin 3ch GroupNorm CNN + SwiGLU Branch
     - Outputs z_spec_g (512d), Z_spec_t (8 x 96d), aux_formula_mw (13d)
  4. Bidirectional Cycle-Consistency Loss:
     - Passes Forward's predicted spectrum S_hat through the differentiable 1,000-bin spectral branch
       and enforces Cycle InfoNCE alignment with z_mol_g, giving the Forward Head direct isomer-discrimination
       gradients from the Inverse Recognizer!
  5. Strict 0%-Leak Split:
     - Trains strictly on (inv_split == 'train') & (v022_split == 'train'), guaranteeing 0% leak on:
       Forward Test 5k, Forward Full Test 25.5k, Inverse Full 10k Test, AND Double-Unseen 1,006 Test!
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize


# ==================== Data & Metric Helpers ====================

def load_full_dataset(cache_dir: str):
    cache = Path(cache_dir)
    meta = pd.read_parquet(cache / "meta.parquet")
    spec = np.load(cache / "spectra.npz")
    fp = np.load(cache / "fingerprints.npz")
    ecfp4 = np.unpackbits(fp["ecfp4"], axis=1)[:, :2048]
    maccs = np.unpackbits(fp["maccs"], axis=1)[:, :166]
    y_all = np.hstack([ecfp4, maccs])
    return meta, spec["indptr"], spec["mz"], spec["intensity"], y_all


def _binary_tanimoto_1_to_1(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.sum((a > 0) & (b > 0)))
    union = float(np.sum((a > 0) | (b > 0)))
    return inter / union if union > 0 else 1.0


def csr_to_dense_batch(indptr: np.ndarray, mz: np.ndarray, intensity: np.ndarray, indices: np.ndarray, max_mz: int = 1000) -> np.ndarray:
    out = np.zeros((len(indices), max_mz), dtype=np.float32)
    for row_i, gi in enumerate(indices):
        s, e = int(indptr[gi]), int(indptr[gi + 1])
        if e <= s:
            continue
        m = mz[s:e]
        v = intensity[s:e]
        ok = (m >= 1) & (m <= max_mz)
        if np.any(ok):
            out[row_i, m[ok] - 1] = v[ok]
    return out


def spectral_similarities(pred: np.ndarray, obs: np.ndarray, mz_sqrt: np.ndarray):
    eps = 1e-8
    pn = pred / (np.linalg.norm(pred) + eps)
    on = obs / (np.linalg.norm(obs) + eps)
    c_raw = float(np.dot(pn, on))

    ps = np.sqrt(np.maximum(pred, 0.0)) * mz_sqrt
    os_ = np.sqrt(np.maximum(obs, 0.0)) * mz_sqrt
    c_ss = float(np.dot(ps / (np.linalg.norm(ps) + eps), os_ / (np.linalg.norm(os_) + eps)))

    pl = np.log1p(np.maximum(pred, 0.0) * 100.0)
    ol = np.log1p(np.maximum(obs, 0.0) * 100.0)
    c_log = float(np.dot(pl / (np.linalg.norm(pl) + eps), ol / (np.linalg.norm(ol) + eps)))
    return c_raw, c_ss, c_log


def compute_metrics_batch(pred: torch.Tensor, target: torch.Tensor):
    eps = 1e-8
    pn = pred / (torch.norm(pred, dim=-1, keepdim=True) + eps)
    tn = target / (torch.norm(target, dim=-1, keepdim=True) + eps)
    cos_sum = float((pn * tn).sum(dim=-1).sum().item())
    r5 = r10 = r20 = 0.0
    p_np, t_np = pred.detach().cpu().numpy(), target.detach().cpu().numpy()
    for i in range(len(p_np)):
        ti, pi = t_np[i], p_np[i]
        nz = int(np.sum(ti > 0))
        if nz == 0:
            continue
        for k in (5, 10, 20):
            kk = min(k, nz)
            rec = len(set(np.argpartition(ti, -kk)[-kk:].tolist()) & set(np.argpartition(pi, -kk)[-kk:].tolist())) / kk
            if k == 5: r5 += rec
            elif k == 10: r10 += rec
            else: r20 += rec
    return cos_sum, r5, r10, r20


def extract_hybrid_peak_tensors(indptr: np.ndarray, mz: np.ndarray, intensity: np.ndarray, max_peaks: int = 80, top_int: int = 48):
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
            idx_int = np.argpartition(in_norm, -top_int)[-top_int:]
            chosen = np.zeros(len(m_arr), dtype=np.bool_)
            chosen[idx_int] = True
            rem_slots = max_peaks - int(chosen.sum())
            rem_idx = np.where((~chosen) & (in_norm >= 0.001))[0]
            if len(rem_idx) > rem_slots:
                chosen[rem_idx[np.argpartition(m_arr[rem_idx], -rem_slots)[-rem_slots:]]] = True
            else:
                chosen[rem_idx] = True
                still = max_peaks - int(chosen.sum())
                if still > 0:
                    rem2 = np.where(~chosen)[0]
                    if len(rem2) > still:
                        chosen[rem2[np.argpartition(in_norm[rem2], -still)[-still:]]] = True
                    else:
                        chosen[rem2] = True
            sel = np.where(chosen)[0]
        m_sel, i_sel = m_arr[sel], in_norm[sel]
        order = np.argsort(m_sel)
        m_sel, i_sel = m_sel[order], i_sel[order]
        k = len(m_sel)
        peak_mz[i, :k] = m_sel
        peak_mask[i, :k] = True
        peak_feat[i, :k, 0] = m_sel / 1000.0
        peak_feat[i, :k, 1] = np.log1p(i_sel * 100.0) / 5.0
        peak_feat[i, :k, 2] = np.sqrt(i_sel)
        peak_feat[i, :k, 3] = i_sel / sum_i
        peak_feat[i, :k, 4] = np.clip(row_buf[m_sel + 1] / (i_sel + 1e-6), 0.0, 2.0)
        peak_feat[i, :k, 5] = np.clip(row_buf[m_sel + 2] / (i_sel + 1e-6), 0.0, 2.0)
        peak_feat[i, :k, 6] = np.clip(row_buf[np.maximum(m_sel - 1, 0)] / (i_sel + 1e-6), 0.0, 2.0)
        peak_feat[i, :k, 7] = (max_mz - m_sel) / 1000.0
        peak_feat[i, :k, 8] = (m_sel % 2).astype(np.float32)
        peak_feat[i, :k, 9] = (m_sel % 14).astype(np.float32) / 14.0
        row_buf[m_arr] = 0.0
    return peak_mz, peak_feat, peak_mask


def build_multigranular_hard_batches(tr_idx: np.ndarray, formulas: np.ndarray, nom_mws: np.ndarray, batch_size: int, rng: np.random.Generator):
    mw_to_f: Dict[int, Dict[str, List[int]]] = {}
    for gi in tr_idx:
        m = int(nom_mws[gi])
        f = str(formulas[gi]) if formulas[gi] else f"MW_{m}"
        mw_to_f.setdefault(m, {}).setdefault(f, []).append(int(gi))
    mw_chunks: Dict[int, List[List[int]]] = {}
    for m, fdict in mw_to_f.items():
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
        mw_chunks[m] = [pairs[s] + (pairs[s + 1] if s + 1 < len(pairs) else []) for s in range(0, len(pairs), 2)]
    all_mws = sorted(mw_chunks.keys())
    rng.shuffle(all_mws)
    super_chunks = []
    used = {m: 0 for m in all_mws}
    for m in all_mws:
        while used[m] < len(mw_chunks[m]):
            ch = list(mw_chunks[m][used[m]])
            used[m] += 1
            hom = m + 14
            if hom in mw_chunks and used[hom] < len(mw_chunks[hom]):
                ch.extend(mw_chunks[hom][used[hom]])
                used[hom] += 1
            super_chunks.append(ch)
    rng.shuffle(super_chunks)
    flat = [x for ch in super_chunks for x in ch]
    return [np.asarray(flat[s : s + batch_size], dtype=np.int64) for s in range(0, len(flat) - batch_size + 1, batch_size)]


def augment_spectrum_batch(peak_feat: torch.Tensor, peak_mask: torch.Tensor, dense_raw: torch.Tensor):
    B = dense_raw.size(0)
    device = dense_raw.device
    dense_aug = (dense_raw * torch.exp(torch.randn_like(dense_raw) * 0.12)).clamp(0.0, 1.0)
    dense_aug = dense_aug.masked_fill((dense_raw < 0.04) & (torch.rand_like(dense_raw) < 0.08), 0.0)
    pf_aug = peak_feat.clone()
    pf_aug[..., 1:4] = (pf_aug[..., 1:4] * torch.exp(torch.randn(B, peak_feat.size(1), 3, device=device) * 0.08)).clamp(0.0, 2.0)
    pf_aug[..., 4:7] = (pf_aug[..., 4:7] + torch.randn(B, peak_feat.size(1), 3, device=device) * 0.015).clamp(0.0, 2.0)
    pk_drop = peak_mask & (peak_feat[..., 2] < 0.15) & (torch.rand(B, peak_feat.size(1), device=device) < 0.06)
    pm_aug = peak_mask & (~pk_drop)
    empty = ~pm_aug.any(dim=1)
    if empty.any():
        pm_aug[empty] = peak_mask[empty]
    return pf_aug, pm_aug, dense_aug


def compute_shortest_path_dist(adj_bin: torch.Tensor, max_dist: int = 8) -> torch.Tensor:
    B, N, _ = adj_bin.shape
    device = adj_bin.device
    eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
    dist = torch.full((B, N, N), max_dist + 1, device=device, dtype=torch.long)
    dist = dist.masked_fill(eye, 0)
    reach = eye.clone()
    cur = adj_bin > 0.5
    for d in range(1, max_dist + 1):
        new_reach = cur & (~reach)
        dist = dist.masked_fill(new_reach, d)
        reach = reach | new_reach
        if d < max_dist:
            cur = torch.bmm(cur.float(), adj_bin) > 0.5
    return dist


# ==================== Unified Bidirectional Architecture (UniMS) ====================

class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 1.5, dropout: float = 0.24):
        super().__init__()
        inner = int(dim * hidden_mult)
        self.norm = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, inner * 2)
        self.w_out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        g, v = self.w_gate(h).chunk(2, dim=-1)
        return x + self.drop(self.w_out(F.silu(g) * v))


class GraphormerLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.12):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.edge_bias = nn.Embedding(9, n_heads)
        self.dist_bias = nn.Embedding(10, n_heads)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout))

    def forward(self, x, adj_code, dist_mat, atom_mask):
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = (scores + (self.edge_bias(adj_code) + self.dist_bias(dist_mat)).permute(0, 3, 1, 2)).masked_fill((~atom_mask).unsqueeze(1).unsqueeze(2), -1e4)
        out = torch.matmul(self.drop(F.softmax(scores, dim=-1)), v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * atom_mask.unsqueeze(-1).to(x.dtype)


class CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.12):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, kv_valid_mask=None):
        kpm = (~kv_valid_mask) if kv_valid_mask is not None else None
        out, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), key_padding_mask=kpm, need_weights=False)
        return q + self.drop(out)


class RelationalPeakTransformerLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.14):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout))

    def forward(self, x, pair_bias, valid_mask):
        B, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + pair_bias).masked_fill((~valid_mask).unsqueeze(1).unsqueeze(2), -1e4)
        out = torch.matmul(self.drop(F.softmax(scores, dim=-1)), v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class DenseFullSpecBranchGN(nn.Module):
    def __init__(self, out_dim: int = 512, dropout: float = 0.24):
        super().__init__()
        self.register_buffer("mz_sqrt", torch.sqrt(torch.arange(1, 1001, dtype=torch.float32) / 100.0))
        self.conv = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=7, stride=2, padding=3), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2), nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv1d(128, 192, kernel_size=5, stride=2, padding=2), nn.GroupNorm(16, 192), nn.SiLU(),
            nn.Conv1d(192, 256, kernel_size=3, stride=2, padding=1), nn.GroupNorm(16, 256), nn.SiLU(),
        )
        self.lin = nn.Sequential(nn.Dropout(dropout), nn.Linear(2000, 768), nn.LayerNorm(768), nn.SiLU(), SwiGLUBlock(768, 1.5, dropout))
        self.fuse = nn.Sequential(nn.LayerNorm(768 + 512), nn.Linear(768 + 512, out_dim), nn.SiLU())

    def forward(self, dense_raw: torch.Tensor) -> torch.Tensor:
        c_log = torch.log1p(dense_raw.clamp(min=0.0) * 100.0) / 5.0
        c_sqrt = torch.sqrt(dense_raw.clamp(min=0.0) + 1e-8)
        c_ss = c_sqrt * self.mz_sqrt.unsqueeze(0)
        h_c = self.conv(torch.stack([c_log, c_sqrt, c_ss], dim=1))
        h_c_pool = torch.cat([h_c.mean(dim=-1), h_c.max(dim=-1).values], dim=-1)
        h_l = self.lin(torch.cat([c_log, c_ss], dim=-1))
        return self.fuse(torch.cat([h_l, h_c_pool], dim=-1))


class HybridSpectrumEncoder(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, n_layers: int = 4, global_dim: int = 512, m_tok: int = 8, tok_dim: int = 96, dropout: float = 0.16):
        super().__init__()
        self.n_heads = n_heads
        self.mz_emb = nn.Embedding(1002, d_model // 2)
        self.feat_proj = nn.Linear(10, d_model // 2)
        self.in_norm = nn.LayerNorm(d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.diff_bias = nn.Embedding(502, n_heads)
        self.sum_bias = nn.Embedding(1002, n_heads)
        self.sign_bias = nn.Embedding(2, n_heads)
        self.layers = nn.ModuleList([RelationalPeakTransformerLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.dense_branch = DenseFullSpecBranchGN(out_dim=512, dropout=0.24)
        self.slot_queries = nn.Parameter(torch.randn(1, m_tok, d_model) * 0.02)
        self.slot_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.slot_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, tok_dim))
        cat_dim = d_model * 3 + 512
        self.global_proj = nn.Sequential(nn.LayerNorm(cat_dim), nn.Linear(cat_dim, global_dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(global_dim * 2, global_dim))
        self.aux_formula_mw = nn.Sequential(nn.LayerNorm(cat_dim), nn.Linear(cat_dim, 256), nn.SiLU(), nn.Linear(256, 13))
        # Differentiable cycle projection from dense_branch alone (for Cycle-Consistency backprop into Forward Head!)
        self.cycle_proj = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, global_dim))

    def forward(self, peak_mz, peak_feat, peak_mask, dense_raw):
        B, K = peak_mz.shape
        device = peak_mz.device
        mz_c = peak_mz.long().clamp(0, 1001)
        x = torch.cat([self.cls_token.expand(B, -1, -1), self.in_norm(torch.cat([self.mz_emb(mz_c), self.feat_proj(peak_feat)], dim=-1))], dim=1)
        valid_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), peak_mask], dim=1)
        diff = torch.abs(mz_c.unsqueeze(2) - mz_c.unsqueeze(1)).clamp(0, 501)
        msum = (mz_c.unsqueeze(2) + mz_c.unsqueeze(1)).clamp(0, 1001)
        msign = (mz_c.unsqueeze(2) > mz_c.unsqueeze(1)).long()
        p_bias = (self.diff_bias(diff) + self.sum_bias(msum) + self.sign_bias(msign)).permute(0, 3, 1, 2)
        full_bias = torch.zeros(B, self.n_heads, K + 1, K + 1, device=device, dtype=p_bias.dtype)
        full_bias[:, :, 1:, 1:] = p_bias
        for layer in self.layers:
            x = layer(x, full_bias, valid_mask)
        h_cls, h_pk = x[:, 0], x[:, 1:]
        h_mean = h_pk.sum(dim=1) / peak_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h_pk.dtype)
        h_max = h_pk.masked_fill(~peak_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_dense = self.dense_branch(dense_raw)
        h_cat = torch.cat([h_cls, h_mean, h_max, h_dense], dim=-1)
        z_global = F.normalize(self.global_proj(h_cat), dim=-1)
        aux_pred = self.aux_formula_mw(h_cat)
        slot_out, _ = self.slot_attn(self.slot_queries.expand(B, -1, -1), h_pk, h_pk, key_padding_mask=(~peak_mask), need_weights=False)
        z_tok = F.normalize(self.slot_proj(slot_out), dim=-1)
        return z_global, z_tok, aux_pred

    def encode_dense_for_cycle(self, pred_spec: torch.Tensor) -> torch.Tensor:
        mx = pred_spec.max(dim=-1, keepdim=True).values.clamp(min=1e-5)
        h_d = self.dense_branch(pred_spec / mx)
        return F.normalize(self.cycle_proj(h_d), dim=-1)


class UniMSBidirectional(nn.Module):
    """Single Unified Bidirectional EI-MS Model (Shared Mol Trunk + Forward Physics Head + Inverse Matcher)."""

    def __init__(
        self,
        fp_dim: int = 10430,
        motif_dim: int = 1408,
        motif_blocks: int = 4,
        graph_dim: int = 256,
        graph_layers: int = 3,
        n_heads: int = 8,
        n_motif_tokens: int = 8,
        global_dim: int = 512,
        m_tok: int = 8,
        tok_dim: int = 96,
        spec_dim: int = 1000,
    ):
        super().__init__()
        self.spec_dim = spec_dim
        self.graph_dim = graph_dim
        self.n_motif_tokens = n_motif_tokens
        self.m_tok = m_tok
        self.tok_dim = tok_dim

        # --- 1. Shared Molecular Trunk (Graphormer + Motif SwiGLU) ---
        self.z_emb = nn.Embedding(16, 48)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.atom_cont_proj = nn.Linear(11, 48)
        self.atom_in = nn.Sequential(nn.Linear(128, graph_dim), nn.LayerNorm(graph_dim), nn.SiLU())
        self.bond_hist_proj = nn.Linear(9, graph_dim)
        self.mpnn_msg = nn.ModuleList([nn.Linear(graph_dim, graph_dim) for _ in range(2)])
        self.mpnn_upd = nn.ModuleList([nn.Sequential(nn.LayerNorm(graph_dim * 2), nn.Linear(graph_dim * 2, graph_dim), nn.SiLU()) for _ in range(2)])
        self.gt_layers = nn.ModuleList([GraphormerLayer(graph_dim, n_heads=n_heads, dropout=0.12) for _ in range(graph_layers)])

        self.fp_in = nn.Sequential(nn.Dropout(0.16), nn.Linear(fp_dim, motif_dim), nn.LayerNorm(motif_dim), nn.SiLU())
        self.motif_blocks = nn.ModuleList([SwiGLUBlock(motif_dim, 1.5, 0.24) for _ in range(motif_blocks)])
        self.motif_to_tokens = nn.Linear(motif_dim, n_motif_tokens * graph_dim)
        self.atom_from_motif = CrossAttnBlock(graph_dim, n_heads=n_heads, dropout=0.12)
        self.motif_from_atom = CrossAttnBlock(graph_dim, n_heads=n_heads, dropout=0.12)

        fused_dim = motif_dim + graph_dim * 2 + n_motif_tokens * graph_dim
        self.fused_proj = nn.Sequential(nn.LayerNorm(fused_dim), nn.Linear(fused_dim, motif_dim), nn.SiLU(), nn.Dropout(0.16))

        # --- 2. Forward Physics Subgraph Mass-Routing + Dual Diverse Residual Heads ---
        self.cut_type_emb = nn.Embedding(2, 16)
        self.cut_bond_emb = nn.Embedding(9, 16)
        self.global_to_g = nn.Linear(motif_dim + graph_dim * 2, graph_dim)
        self.cleave_head = nn.Sequential(nn.Linear(graph_dim * 4 + 32, graph_dim), nn.LayerNorm(graph_dim), nn.SiLU(), nn.Dropout(0.10), nn.Linear(graph_dim, 1))
        self.charge_pot = nn.Sequential(nn.Linear(graph_dim * 2, graph_dim // 2), nn.SiLU(), nn.Linear(graph_dim // 2, 1))
        self.dh_head = nn.Sequential(nn.Linear(graph_dim * 2 + 32, graph_dim // 2), nn.SiLU(), nn.Linear(graph_dim // 2, 7))
        self.route_scale = nn.Parameter(torch.tensor(0.5))

        # Dual diverse bidirectional residual heads (captures v1+v2 internal diversity in 1 model!)
        self.head_d1 = nn.Linear(motif_dim, spec_dim)
        self.head_nl1 = nn.Linear(motif_dim, spec_dim)
        self.nl_gate1 = nn.Sequential(nn.Linear(motif_dim, spec_dim), nn.Sigmoid())

        self.res_branch2 = SwiGLUBlock(motif_dim, 1.25, 0.28)
        self.head_d2 = nn.Linear(motif_dim, spec_dim)
        self.head_nl2 = nn.Linear(motif_dim, spec_dim)
        self.nl_gate2 = nn.Sequential(nn.Linear(motif_dim, spec_dim), nn.Sigmoid())

        self.register_buffer("mz_grid", torch.arange(1, spec_dim + 1, dtype=torch.float32))
        self.register_buffer("dh_offsets", torch.tensor([-3, -2, -1, 0, 1, 2, 3], dtype=torch.long))
        self.register_buffer("iso_shifts", torch.tensor([0, 1, 2], dtype=torch.long))

        # --- 3. Inverse Molecular Retrieval Adapter (Asymmetric Masked Path + Graph Atom Slots!) ---
        self.inv_fp_adapter = nn.Sequential(
            nn.Dropout(0.18),
            nn.Linear(fp_dim + 13, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            SwiGLUBlock(1024, 1.5, 0.30),
            SwiGLUBlock(1024, 1.5, 0.30),
        )
        # Fuse masked FP adapter + shared Graphormer/Motif trunk (with strong dropout to prevent ID memorization)
        self.inv_trunk_proj = nn.Sequential(nn.Dropout(0.30), nn.Linear(motif_dim + graph_dim * 2, 512), nn.LayerNorm(512), nn.SiLU())
        self.inv_mol_global = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, global_dim))
        # Graph-grounded molecular slot tokens: attend directly over Graphormer atoms H_atom + adapter context!
        self.mol_slot_queries = nn.Parameter(torch.randn(1, m_tok, graph_dim) * 0.02)
        self.mol_slot_attn = nn.MultiheadAttention(graph_dim, n_heads, dropout=0.15, batch_first=True)
        self.inv_mol_tok_fuse = nn.Linear(1536, m_tok * tok_dim)
        self.inv_mol_tok_graph = nn.Linear(graph_dim, tok_dim)

        # --- 4. Spectrum Encoder (Inverse) ---
        self.spec_enc = HybridSpectrumEncoder(d_model=256, n_heads=8, n_layers=4, global_dim=global_dim, m_tok=m_tok, tok_dim=tok_dim)
        self.log_scale_g_only = nn.Parameter(torch.tensor(math.log(16.0)))
        self.log_scale_g = nn.Parameter(torch.tensor(math.log(14.0)))
        self.log_scale_m = nn.Parameter(torch.tensor(math.log(14.0)))
        self.log_scale_cyc = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_mol_trunk(self, fp_x_clean, atom_feat, adj_code, atom_mask):
        B, N, _ = atom_feat.shape
        hm = self.fp_in(fp_x_clean)
        for blk in self.motif_blocks:
            hm = blk(hm)
        t_motif = self.motif_to_tokens(hm).view(B, self.n_motif_tokens, self.graph_dim)

        z_idx = atom_feat[..., 0].long().clamp(0, 15)
        hyb_idx = atom_feat[..., 4].long().clamp(0, 7)
        ring_idx = atom_feat[..., 7].long().clamp(0, 15)
        cont = torch.stack(
            [
                atom_feat[..., 1].float() / 4.0, (atom_feat[..., 2].float() - 2.0), atom_feat[..., 3].float() / 4.0,
                atom_feat[..., 5].float(), atom_feat[..., 6].float(), atom_feat[..., 8].float() / 100.0,
                atom_feat[..., 9].float() / 40.0, atom_feat[..., 10].float() / 6.0, atom_feat[..., 11].float(),
                atom_feat[..., 12].float(), (atom_feat[..., 13].float() > 0).float(),
            ],
            dim=-1,
        )
        ha = self.atom_in(torch.cat([self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx), self.atom_cont_proj(cont)], dim=-1))
        ha = ha * atom_mask.unsqueeze(-1).to(ha.dtype)

        adj_bin = (adj_code > 0).to(ha.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        bond_ctx = self.bond_hist_proj(F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(ha.dtype).sum(dim=2))
        for l_idx in range(2):
            nbr = (torch.bmm(adj_bin, self.mpnn_msg[l_idx](ha)) + bond_ctx) / deg
            ha = ha + self.mpnn_upd[l_idx](torch.cat([ha, nbr], dim=-1))
            ha = ha * atom_mask.unsqueeze(-1).to(ha.dtype)

        with torch.no_grad():
            dist_mat = compute_shortest_path_dist(adj_bin.float(), max_dist=8)
        for layer in self.gt_layers:
            ha = layer(ha, adj_code, dist_mat, atom_mask)

        ha = self.atom_from_motif(ha, t_motif) * atom_mask.unsqueeze(-1).to(ha.dtype)
        t_motif = self.motif_from_atom(t_motif, ha, kv_valid_mask=atom_mask)

        h_mean = ha.sum(dim=1) / atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(ha.dtype)
        h_max = ha.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_fused = self.fused_proj(torch.cat([hm, h_mean, h_max, t_motif.reshape(B, -1)], dim=-1))
        return hm, ha, h_mean, h_max, h_fused

    def predict_spectrum_from_trunk(self, hm, ha, h_mean, h_max, h_fused, atom_feat, atom_mask, frag_mask, frag_valid, frag_m1, frag_m2, frag_meta, mol_m0):
        B, N, _ = ha.shape
        device = ha.device
        h_g_ctx = self.global_to_g(torch.cat([hm, h_mean, h_max], dim=-1))

        with torch.amp.autocast("cuda", enabled=False):
            ha32, hg32 = ha.float(), h_g_ctx.float()
            K = frag_mask.size(1)
            m_f = frag_mask.float()
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            h_f = torch.bmm(m_f, ha32) / m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_c = torch.bmm(m_c, ha32) / m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)
            u_idx = frag_meta[..., 0].long().clamp(0, N - 1)
            v_idx = frag_meta[..., 1].long().clamp(0, N - 1)
            h_u = torch.gather(ha32, 1, u_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            h_v = torch.gather(ha32, 1, v_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            c_emb = torch.cat([self.cut_type_emb(frag_meta[..., 2].long().clamp(0, 1)), self.cut_bond_emb(frag_meta[..., 3].long().clamp(0, 8))], dim=-1)
            hg_exp = hg32.unsqueeze(1).expand(-1, K, -1)

            pi_k = F.softplus(self.cleave_head(torch.cat([h_f + h_c, torch.abs(h_f - h_c), h_u + h_v, hg_exp, c_emb], dim=-1)).squeeze(-1)) * frag_valid.float()
            p_f = torch.sigmoid(self.charge_pot(torch.cat([h_f, hg_exp], dim=-1)).squeeze(-1) - self.charge_pot(torch.cat([h_c, hg_exp], dim=-1)).squeeze(-1))
            p_c = 1.0 - p_f
            dh_f = F.softmax(self.dh_head(torch.cat([h_f, hg_exp, c_emb], dim=-1)), dim=-1)
            dh_c = F.softmax(self.dh_head(torch.cat([h_c, hg_exp, c_emb], dim=-1)), dim=-1)

            iso_oh = F.one_hot(atom_feat[..., 13].long().clamp(0, 5), num_classes=6)[..., 1:6].float()
            cnt_f, cnt_c = torch.bmm(m_f, iso_oh), torch.bmm(m_c, iso_oh)

            def _iso(cnt):
                r1 = 0.0108 * cnt[..., 0] + 0.008 * cnt[..., 3] + 0.049 * cnt[..., 4]
                r2 = 0.5 * r1 * r1 + 0.320 * cnt[..., 1] + 0.973 * cnt[..., 2] + 0.044 * cnt[..., 3] + 0.033 * cnt[..., 4]
                env = torch.stack([torch.ones_like(r1), r1, r2], dim=-1)
                return env / env.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            spec_routed = torch.zeros(B, self.spec_dim + 1, device=device, dtype=torch.float32)

            def _scat(bm, inten, dhp, isop):
                w21 = (inten.unsqueeze(-1).unsqueeze(-1) * dhp.unsqueeze(-1) * isop.unsqueeze(-2)).reshape(B, K * 21)
                mz21 = (bm.unsqueeze(-1) + (self.dh_offsets.unsqueeze(-1) + self.iso_shifts.unsqueeze(0)).reshape(1, 1, 21)).reshape(B, K * 21)
                ok = (mz21 >= 12) & (mz21 <= self.spec_dim)
                idx = torch.where(ok, mz21.clamp(1, self.spec_dim) - 1, torch.full_like(mz21, self.spec_dim))
                spec_routed.scatter_add_(1, idx, torch.where(ok, w21, torch.zeros_like(w21)))

            _scat(frag_m1, pi_k * p_f, dh_f, _iso(cnt_f))
            _scat(frag_m2, pi_k * p_c, dh_c, _iso(cnt_c))
            spec_routed = spec_routed[:, : self.spec_dim]

        mw_int = torch.round(mol_m0).long().clamp(1, self.spec_dim)
        nl_idx = mw_int.unsqueeze(1) - torch.arange(1, self.spec_dim + 1, device=device).unsqueeze(0)
        valid_nl = ((nl_idx >= 0) & (nl_idx < self.spec_dim)).to(h_fused.dtype)
        nl_idx_c = nl_idx.clamp(0, self.spec_dim - 1)

        # Sub-Head A
        d1, nl1 = F.softplus(self.head_d1(h_fused)), torch.gather(F.softplus(self.head_nl1(h_fused)), 1, nl_idx_c) * valid_nl
        g1 = self.nl_gate1(h_fused)
        s1 = (1.0 - g1) * d1 + g1 * nl1

        # Sub-Head B (diverse residual head)
        hf2 = self.res_branch2(h_fused)
        d2, nl2 = F.softplus(self.head_d2(hf2)), torch.gather(F.softplus(self.head_nl2(hf2)), 1, nl_idx_c) * valid_nl
        g2 = self.nl_gate2(hf2)
        s2 = (1.0 - g2) * d2 + g2 * nl2

        spec = 0.5 * (s1.float() + s2.float()) + F.softplus(self.route_scale).float() * spec_routed
        phys_mask = (self.mz_grid.unsqueeze(0) >= 12.0) & (self.mz_grid.unsqueeze(0) <= (mol_m0.unsqueeze(1) + 4.5))
        return spec * phys_mask.float()

    def encode_mol_for_retrieval(self, fp_x_masked_plus_form, ha, h_mean, h_max, h_fused, atom_mask):
        B = ha.size(0)
        h_inv_fp = self.inv_fp_adapter(fp_x_masked_plus_form)
        # Share Graphormer + Motif trunk (lightly scaled grad flow via 0.3*x + 0.7*x.detach() so Inverse enriches trunk without corrupting Forward stoichiometry!)
        trunk_cat = torch.cat([h_fused, h_mean, h_max], dim=-1)
        trunk_safe = 0.35 * trunk_cat + 0.65 * trunk_cat.detach()
        h_tr = self.inv_trunk_proj(trunk_safe)
        h_all = torch.cat([h_inv_fp, h_tr], dim=-1)
        zm_g = F.normalize(self.inv_mol_global(h_all), dim=-1)

        # Graph-grounded molecular slot tokens
        ha_safe = 0.35 * ha + 0.65 * ha.detach()
        g_slots, _ = self.mol_slot_attn(self.mol_slot_queries.expand(B, -1, -1), ha_safe, ha_safe, key_padding_mask=(~atom_mask), need_weights=False)
        zm_t = F.normalize(self.inv_mol_tok_fuse(h_all).view(B, self.m_tok, self.tok_dim) + self.inv_mol_tok_graph(g_slots), dim=-1)
        return zm_g, zm_t

    def compute_inv_sims(self, zs_g, zs_t, zm_g, zm_t):
        B, M, D = zs_t.shape
        sim_g = torch.matmul(zs_g, zm_g.T)
        sim_m = torch.matmul(zs_t.reshape(B * M, D), zm_t.reshape(B * M, D).T).view(B, M, B, M).max(dim=-1).values.mean(dim=1)
        return self.log_scale_g_only.exp().clamp(5.0, 28.0) * sim_g, self.log_scale_g.exp().clamp(8.0, 28.0) * sim_g + self.log_scale_m.exp().clamp(8.0, 28.0) * sim_m


class UniMSDataStore:
    def __init__(self, srmgt_dir: Path, cfp_dir: Path, ram_load: bool = True):
        self.mol_m0 = np.load(srmgt_dir / "mol_m0.npy")
        self.mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)
        self.node_ptr = np.load(srmgt_dir / "node_ptr.npy")
        self.nodes = np.load(srmgt_dir / "nodes.npy")
        self.edge_ptr = np.load(srmgt_dir / "edge_ptr.npy")
        self.edges_u = np.load(srmgt_dir / "edges_u.npy")
        self.edges_v = np.load(srmgt_dir / "edges_v.npy")
        self.edges_c = np.load(srmgt_dir / "edges_c.npy")
        self.frag_ptr = np.load(srmgt_dir / "frag_ptr.npy")
        self.frag_mask = np.load(srmgt_dir / "frag_mask.npy")
        self.frag_mass = np.load(srmgt_dir / "frag_mass.npy")
        self.comp_mass = np.load(srmgt_dir / "comp_mass.npy")
        self.frag_meta = np.load(srmgt_dir / "frag_meta.npy")
        mm = None if ram_load else "r"
        self.fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
        self.topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
        self.desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
        self.bit_shifts = np.arange(64, dtype=np.uint64)

    def make_mol_batch(self, mol_ids: np.ndarray, device: torch.device, inv_bit_mask_p: float = 0.0):
        B = len(mol_ids)
        N_max = max(1, int((self.node_ptr[mol_ids + 1] - self.node_ptr[mol_ids]).max()))
        K_max = max(1, int((self.frag_ptr[mol_ids + 1] - self.frag_ptr[mol_ids]).max()))
        atom_feat = np.zeros((B, N_max, 14), dtype=np.uint8)
        adj_code = np.zeros((B, N_max, N_max), dtype=np.uint8)
        atom_mask = np.zeros((B, N_max), dtype=np.bool_)
        frag_mask_u64 = np.zeros((B, K_max), dtype=np.uint64)
        frag_valid = np.zeros((B, K_max), dtype=np.bool_)
        frag_m1 = np.zeros((B, K_max), dtype=np.int32)
        frag_m2 = np.zeros((B, K_max), dtype=np.int32)
        frag_meta = np.zeros((B, K_max, 4), dtype=np.uint8)

        for bi, mid in enumerate(mol_ids):
            ns, ne = int(self.node_ptr[mid]), int(self.node_ptr[mid + 1])
            if ne > ns:
                atom_feat[bi, : ne - ns] = self.nodes[ns:ne]
                atom_mask[bi, : ne - ns] = True
            es, ee = int(self.edge_ptr[mid]), int(self.edge_ptr[mid + 1])
            if ee > es:
                adj_code[bi, self.edges_u[es:ee], self.edges_v[es:ee]] = self.edges_c[es:ee]
            fs, fe = int(self.frag_ptr[mid]), int(self.frag_ptr[mid + 1])
            if fe > fs:
                lf = fe - fs
                frag_mask_u64[bi, :lf] = self.frag_mask[fs:fe]
                frag_valid[bi, :lf] = True
                frag_m1[bi, :lf] = self.frag_mass[fs:fe]
                frag_m2[bi, :lf] = self.comp_mass[fs:fe]
                frag_meta[bi, :lf] = self.frag_meta[fs:fe]

        f_mask_bin = ((frag_mask_u64[..., None] >> self.bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)

        fp1 = torch.from_numpy(np.array(self.fp_u8[mol_ids])).to(device, non_blocking=True)
        fp2 = torch.from_numpy(np.array(self.topo_u8[mol_ids])).to(device, non_blocking=True)
        fp_log = torch.cat([torch.log1p(fp1.float()), torch.log1p(fp2.float())], dim=1)
        desc = torch.from_numpy(self.desc_f32[mol_ids]).to(device, non_blocking=True)
        form = torch.from_numpy(self.mol_formula[mol_ids] / 20.0).to(device, non_blocking=True)
        m0_norm = torch.from_numpy((self.mol_m0[mol_ids].astype(np.float32) / 500.0)[:, None]).to(device, non_blocking=True)

        fp_clean = torch.cat([fp_log, desc], dim=1)
        if inv_bit_mask_p > 0.0:
            keep = (torch.rand_like(fp_log) > inv_bit_mask_p).float()
            fp_inv = fp_log * keep * (1.0 / (1.0 - inv_bit_mask_p)) * torch.exp(torch.randn_like(fp_log) * 0.05)
        else:
            fp_inv = fp_log
        fp_inv_full = torch.cat([fp_inv, desc, form, m0_norm], dim=1)

        return (
            fp_clean, fp_inv_full,
            torch.from_numpy(atom_feat).to(device, non_blocking=True),
            torch.from_numpy(adj_code).long().to(device, non_blocking=True),
            torch.from_numpy(atom_mask).to(device, non_blocking=True),
            torch.from_numpy(f_mask_bin).to(device, non_blocking=True),
            torch.from_numpy(frag_valid).to(device, non_blocking=True),
            torch.from_numpy(frag_m1).long().to(device, non_blocking=True),
            torch.from_numpy(frag_m2).long().to(device, non_blocking=True),
            torch.from_numpy(frag_meta).to(device, non_blocking=True),
            torch.from_numpy(self.mol_m0[mol_ids].astype(np.float32)).to(device, non_blocking=True),
            torch.cat([form, m0_norm], dim=1),
        )


def soft_spectral_ce_loss(logits: torch.Tensor, spec_cos_mat: torch.Tensor, eps: float = 0.06, tau_soft: float = 0.12) -> torch.Tensor:
    B = logits.size(0)
    eye = torch.eye(B, dtype=torch.bool, device=logits.device)
    soft_neg = F.softmax(spec_cos_mat.masked_fill(eye, -1e4) / tau_soft, dim=-1)
    targets = (1.0 - eps) * eye.float() + eps * soft_neg
    return -(targets * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()


def forward_loss(pred: torch.Tensor, target: torch.Tensor, mz_sqrt: torch.Tensor, same_f: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    pn = pred / (torch.norm(pred, dim=-1, keepdim=True) + eps)
    tn = target / (torch.norm(target, dim=-1, keepdim=True) + eps)
    raw_cos = (pn * tn).sum(dim=-1).mean()
    ps = torch.sqrt(pred.clamp(min=0.0) + 1e-8) * mz_sqrt.unsqueeze(0)
    ts = torch.sqrt(target.clamp(min=0.0) + 1e-8) * mz_sqrt.unsqueeze(0)
    ss_cos = ((ps / (torch.norm(ps, dim=-1, keepdim=True) + eps)) * (ts / (torch.norm(ts, dim=-1, keepdim=True) + eps))).sum(dim=-1).mean()
    pl = torch.log1p(pred.clamp(min=0.0) * 100.0)
    tl = torch.log1p(target.clamp(min=0.0) * 100.0)
    pln = pl / (torch.norm(pl, dim=-1, keepdim=True) + eps)
    tln = tl / (torch.norm(tl, dim=-1, keepdim=True) + eps)
    log_cos = (pln * tln).sum(dim=-1).mean()
    sim = (0.5 * torch.matmul(pn, tn.T) + 0.5 * torch.matmul(pln, tln.T)) * 14.0 + same_f.float() * 0.4
    c_loss = F.cross_entropy(sim, torch.arange(pred.size(0), device=pred.device))
    return 0.52 * (1.0 - raw_cos) + 0.22 * (1.0 - ss_cos) + 0.26 * (1.0 - log_cos) + 0.020 * c_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_unims_bidirectional")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float16
    use_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)

    root = Path(args.data_root)
    cache_full, cfp_dir, srmgt_dir = root / "cache_full", root / "cache_fwd_countfp", root / "cache_srmgt"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/4] Loading Dataset for UniMS Bidirectional (device={device}, amp={amp_dtype}) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(str(cache_full))
    formulas = meta["formula"].values
    nom_mws = np.round(meta["mw"].values).astype(np.int32)
    inv_splits = meta["split"].values
    v022_splits = np.load(cfp_dir / "v022_splits.npy")
    _, f_int_ids = np.unique(formulas.astype(str), return_inverse=True)

    store = UniMSDataStore(srmgt_dir, cfp_dir, ram_load=(not args.mmap))
    peak_mz, peak_feat, peak_mask = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)

    # STRICT 0% LEAK INTERSECTION TRAIN SPLIT: unseen by BOTH Forward Test 25.5k AND Inverse Test 10k!
    tr_both = np.where((inv_splits == "train") & (v022_splits == "train"))[0]
    va_inv = np.where(inv_splits == "val")[0]
    te_inv = np.where(inv_splits == "test")[0]
    va_fwd = np.sort(np.random.default_rng(42).choice(np.where(v022_splits == "validation")[0], size=3000, replace=False))
    te_fwd5k = np.sort(np.random.default_rng(42).choice(np.where(v022_splits == "test")[0], size=5000, replace=False))
    du_val_idx = np.where((inv_splits == "val") & (v022_splits == "validation"))[0]
    du_test_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    print(f"  Strict Leak-Free Train_Both={len(tr_both):,} | Fwd_Test5k=5,000 | Inv_Test=10,000 | Double-Unseen Test={len(du_test_idx):,}")

    def fetch_dense_spec(indices):
        arr = csr_to_dense_batch(indptr, mz, intensity, indices)
        arr = arr / np.maximum(arr.max(axis=1, keepdims=True), 1e-6)
        return torch.from_numpy(arr).to(device, non_blocking=True)

    model = UniMSBidirectional().to(device)
    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_decay_target, ema_updates = 0.996, 0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [2/4] Training Single Unified Bidirectional Model UniMS ({n_params/1e6:.2f}M params, bs={args.batch_size}, ep={args.epochs}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=4e-4)
    est_steps = len(tr_both) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * est_steps + 50, pct_start=0.08, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    rng = np.random.default_rng(2031)

    @torch.no_grad()
    def eval_both_val(net):
        net.eval()
        # 1) Forward Val 3k Cosine
        tot_c = 0.0
        for s in range(0, len(va_fwd), 256):
            idx = va_fwd[s : s + 256]
            fp_c, _, af, ac, am, fm, fv, m1, m2, fmeta, m0, _ = store.make_mol_batch(idx, device, 0.0)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                hm, ha, hmn, hmx, hf = net.encode_mol_trunk(fp_c, af, ac, am)
                pred = net.predict_spectrum_from_trunk(hm, ha, hmn, hmx, hf, af, am, fm, fv, m1, m2, fmeta, m0)
            yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device)
            pn = pred.float() / (torch.norm(pred.float(), dim=-1, keepdim=True) + 1e-8)
            tn = yt / (torch.norm(yt, dim=-1, keepdim=True) + 1e-8)
            tot_c += float((pn * tn).sum(dim=-1).sum().item())
        fwd_cos = tot_c / len(va_fwd)

        # 2) Inverse Val Open-10k Top-1
        zsg_l, zst_l, zmg_l, zmt_l = [], [], [], []
        for s in range(0, len(va_inv), 256):
            idx = va_inv[s : s + 256]
            fp_c, fp_i, af, ac, am, _, _, _, _, _, _, _ = store.make_mol_batch(idx, device, 0.0)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, ha, hmn, hmx, hf = net.encode_mol_trunk(fp_c, af, ac, am)
                mg, mt = net.encode_mol_for_retrieval(fp_i, ha, hmn, hmx, hf, am)
                sg, st, _ = net.spec_enc(
                    torch.from_numpy(peak_mz[idx]).to(device),
                    torch.from_numpy(peak_feat[idx]).to(device),
                    torch.from_numpy(peak_mask[idx]).to(device),
                    fetch_dense_spec(idx),
                )
            zsg_l.append(sg.float()); zst_l.append(st.float()); zmg_l.append(mg.float()); zmt_l.append(mt.float())
        zsg, zst = torch.cat(zsg_l, 0), torch.cat(zst_l, 0)
        zmg, zmt = torch.cat(zmg_l, 0), torch.cat(zmt_l, 0)
        sg_w = float(net.log_scale_g.exp().clamp(8.0, 28.0).item())
        sm_w = float(net.log_scale_m.exp().clamp(8.0, 28.0).item())
        hits = 0
        for s in range(0, len(va_inv), 256):
            e = min(len(va_inv), s + 256)
            top_c = torch.topk(torch.matmul(zsg[s:e], zmg.T), k=64, dim=1).indices
            s_g = (zsg[s:e].unsqueeze(1) * zmg[top_c]).sum(dim=-1)
            s_m = torch.einsum("bmd,bknd->bkmn", zst[s:e], zmt[top_c]).max(dim=-1).values.mean(dim=-1)
            pred = top_c[torch.arange(e - s, device=device), (sg_w * s_g + sm_w * s_m).argmax(dim=1)]
            hits += int((pred == torch.arange(s, e, device=device)).sum().item())
        return fwd_cos, hits / len(va_inv)

    best_score = 0.0
    best_path = out_dir / "unims_best.pt"

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        batches = build_multigranular_hard_batches(tr_both, formulas, nom_mws, args.batch_size, rng)
        n_steps = len(batches)
        lf_sum = li_sum = lc_sum = 0.0

        for step_i, b_idx in enumerate(batches, start=1):
            fp_c, fp_i, af, ac, am, fm, fv, m1, m2, fmeta, m0, aux_t = store.make_mol_batch(b_idx, device, inv_bit_mask_p=0.22)
            pmz = torch.from_numpy(peak_mz[b_idx]).to(device, non_blocking=True)
            pft = torch.from_numpy(peak_feat[b_idx]).to(device, non_blocking=True)
            pmk = torch.from_numpy(peak_mask[b_idx]).to(device, non_blocking=True)
            yt_raw = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, b_idx)).to(device, non_blocking=True)
            dspec_clean = yt_raw / yt_raw.max(dim=1, keepdim=True).values.clamp(min=1e-6)

            with torch.no_grad():
                sn = F.normalize(torch.sqrt(dspec_clean.clamp(min=0.0) + 1e-8), dim=-1)
                spec_cos_mat = torch.matmul(sn, sn.T)

            pft_a, pmk_a, dspec_a = augment_spectrum_batch(pft, pmk, dspec_clean)

            f_ids = torch.from_numpy(f_int_ids[b_idx]).to(device, non_blocking=True)
            mws_t = torch.from_numpy(nom_mws[b_idx]).to(device, non_blocking=True)
            eye = torch.eye(len(b_idx), dtype=torch.bool, device=device)
            same_f = (f_ids.unsqueeze(1) == f_ids.unsqueeze(0)) & (~eye)
            mw_diff = torch.abs(mws_t.unsqueeze(1) - mws_t.unsqueeze(0))
            same_mw_diff_f = (mw_diff == 0) & (~same_f) & (~eye)
            near_hom = ((mw_diff == 1) | (mw_diff == 2) | (mw_diff == 14)) & (~eye)
            margin = same_f.float() * 0.50 + same_mw_diff_f.float() * 0.35 + near_hom.float() * 0.20

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                hm, ha, hmn, hmx, hf = model.encode_mol_trunk(fp_c, af, ac, am)
                pred_spec = model.predict_spectrum_from_trunk(hm, ha, hmn, hmx, hf, af, am, fm, fv, m1, m2, fmeta, m0)
                zm_g, zm_t = model.encode_mol_for_retrieval(fp_i, ha, hmn, hmx, hf, am)
                zs_g, zs_t, aux_pred = model.spec_enc(pmz, pft_a, pmk_a, dspec_a)

                # Loss 1: Forward Physics Spectral Loss
                loss_fwd = forward_loss(pred_spec.float(), yt_raw, mz_sqrt, same_f)

                # Loss 2: Inverse Decoupled Contrastive Loss (Soft Spectral Targets)
                sim_g_only, sim_tot = model.compute_inv_sims(zs_g, zs_t, zm_g, zm_t)
                mc = margin.to(sim_tot.dtype)
                loss_ig = 0.5 * (soft_spectral_ce_loss(sim_g_only + mc, spec_cos_mat) + soft_spectral_ce_loss((sim_g_only + mc).T, spec_cos_mat))
                loss_it = 0.5 * (soft_spectral_ce_loss(sim_tot + mc, spec_cos_mat) + soft_spectral_ce_loss((sim_tot + mc).T, spec_cos_mat))
                loss_inv = 0.40 * loss_ig + 0.60 * loss_it + 0.50 * F.smooth_l1_loss(aux_pred.float(), aux_t)

                # Loss 3: Bidirectional Cycle-Consistency (Mol -> PredSpec -> DenseSpecEnc ≈ Mol!)
                z_cyc = model.spec_enc.encode_dense_for_cycle(pred_spec.to(zs_g.dtype))
                cyc_logits = model.log_scale_cyc.exp().clamp(5.0, 24.0) * torch.matmul(z_cyc, zm_g.detach().T)
                loss_cyc = F.cross_entropy(cyc_logits.float(), torch.arange(len(b_idx), device=device))

                loss = 2.0 * loss_fwd + 0.45 * loss_inv + 0.05 * loss_cyc

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if step_i % 5 == 0:
                ema_updates += 1
                eff_d = min(ema_decay_target, (1.0 + ema_updates) / (10.0 + ema_updates))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(eff_d).add_(v.detach().cpu(), alpha=1.0 - eff_d)

            lf_sum += float(loss_fwd.item()); li_sum += float(loss_inv.item()); lc_sum += float(loss_cyc.item())
            if step_i % 200 == 0:
                print(f"    [Ep {ep:2d} step {step_i:3d}/{n_steps}] l_fwd={lf_sum/step_i:.4f} | l_inv={li_sum/step_i:.4f} | l_cyc={lc_sum/step_i:.4f} | {time.time()-t_ep:.0f}s")

        f_live, i_live = eval_both_val(model)
        f_ema, i_ema = 0.0, 0.0
        if ep >= 5:
            orig = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            f_ema, i_ema = eval_both_val(model)
            model.load_state_dict(orig)
            sc_live = f_live + 0.5 * i_live
            sc_ema = f_ema + 0.5 * i_ema
            if sc_ema >= sc_live:
                f_b, i_b, sc_b, st_save = f_ema, i_ema, sc_ema, ema_state
            else:
                f_b, i_b, sc_b, st_save = f_live, i_live, sc_live, model.state_dict()
        else:
            f_b, i_b, sc_b, st_save = f_live, i_live, f_live + 0.5 * i_live, model.state_dict()

        mark = ""
        if sc_b > best_score:
            best_score = sc_b
            torch.save(st_save, best_path)
            mark = "*"
        print(
            f"  Ep {ep:2d}/{args.epochs} | Val_Fwd3k={f_b:.5f} (l={f_live:.5f}, e={f_ema:.5f}) | "
            f"Val_InvOpen10k={i_b*100:.2f}% (l={i_live*100:.2f}%, e={i_ema*100:.2f}%) | {time.time()-t_ep:.1f}s {mark}"
        )

    # ==================== [3/4] Final Comprehensive Evaluation (1 Single Model!) ====================
    print("\n=== [3/4] Evaluating Single Unified Bidirectional Model UniMS ===")
    best_model = copy.deepcopy(model)
    best_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    best_model.eval()
    sg_w = float(best_model.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm_w = float(best_model.log_scale_m.exp().clamp(8.0, 28.0).item())

    # A. Forward Test 5k
    tot_c = tot_r5 = tot_r10 = tot_r20 = 0.0
    with torch.no_grad():
        for s in range(0, len(te_fwd5k), 256):
            idx = te_fwd5k[s : s + 256]
            fp_c, _, af, ac, am, fm, fv, m1, m2, fmeta, m0, _ = store.make_mol_batch(idx, device, 0.0)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                hm, ha, hmn, hmx, hf = best_model.encode_mol_trunk(fp_c, af, ac, am)
                pred = best_model.predict_spectrum_from_trunk(hm, ha, hmn, hmx, hf, af, am, fm, fv, m1, m2, fmeta, m0)
            yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device)
            c, r5, r10, r20 = compute_metrics_batch(pred.float(), yt)
            tot_c += c; tot_r5 += r5; tot_r10 += r10; tot_r20 += r20
    fwd_test5k = {"cosine": tot_c / 5000, "top5": tot_r5 / 5000, "top10": tot_r10 / 5000, "top20": tot_r20 / 5000}
    print(f"  [Forward Test 5k] Cosine={fwd_test5k['cosine']:.5f} | Top5={fwd_test5k['top5']:.4f} | Top10={fwd_test5k['top10']:.4f} | Top20={fwd_test5k['top20']:.4f}")

    # B. Pre-compute Offline Retrieval Embeddings for ALL 256,036 Molecules
    n_all = len(meta)
    all_mg = np.zeros((n_all, 512), dtype=np.float16)
    all_mt = np.zeros((n_all, 8, 96), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, n_all, 512):
            e = min(n_all, s + 512)
            idx = np.arange(s, e, dtype=np.int64)
            fp_c, fp_i, af, ac, am, _, _, _, _, _, _, _ = store.make_mol_batch(idx, device, 0.0)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, ha, hmn, hmx, hf = best_model.encode_mol_trunk(fp_c, af, ac, am)
                mg, mt = best_model.encode_mol_for_retrieval(fp_i, ha, hmn, hmx, hf, am)
            all_mg[s:e] = mg.float().cpu().numpy().astype(np.float16)
            all_mt[s:e] = mt.float().cpu().numpy().astype(np.float16)

    # C. Double-Unseen 1,006 Self-Consistent Dual Verification (BOTH 1-Pass Fast AND Built-In Self-Rerank!)
    both_q = np.concatenate([du_val_idx, du_test_idx])
    q_sg_l, q_st_l = [], []
    with torch.no_grad():
        for s in range(0, len(both_q), 512):
            idx = both_q[s : s + 512]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                sg, st, _ = best_model.spec_enc(
                    torch.from_numpy(peak_mz[idx]).to(device),
                    torch.from_numpy(peak_feat[idx]).to(device),
                    torch.from_numpy(peak_mask[idx]).to(device),
                    fetch_dense_spec(idx),
                )
            q_sg_l.append(sg.float()); q_st_l.append(st.float())
    q_sg_all, q_st_all = torch.cat(q_sg_l, 0), torch.cat(q_st_l, 0)
    q_sg_val, q_st_val = q_sg_all[: len(du_val_idx)], q_st_all[: len(du_val_idx)]
    q_sg_te, q_st_te = q_sg_all[len(du_val_idx) :], q_st_all[len(du_val_idx) :]

    formula_to_idx: Dict[str, List[int]] = {}
    mw_to_idx: Dict[int, List[int]] = {}
    for idx_i, (f, m) in enumerate(zip(formulas, nom_mws)):
        if f:
            formula_to_idx.setdefault(f, []).append(idx_i)
        mw_to_idx.setdefault(int(m), []).append(idx_i)

    open_mg = torch.from_numpy(all_mg[te_inv]).to(device, dtype=torch.float32)
    open_mt = torch.from_numpy(all_mt[te_inv]).to(device, dtype=torch.float32)
    te_pos_map = {int(g): i for i, g in enumerate(te_inv)}

    @torch.no_grad()
    def score_pool(q_sg_v, q_st_m, pa):
        mg = torch.from_numpy(all_mg[pa]).to(device, dtype=torch.float32)
        mt = torch.from_numpy(all_mt[pa]).to(device, dtype=torch.float32)
        return (sg_w * torch.matmul(mg, q_sg_v) + sm_w * torch.einsum("md,knd->kmn", q_st_m, mt).max(dim=-1).values.mean(dim=-1)).cpu().numpy()

    rng_ev = np.random.default_rng(42)

    @torch.no_grad()
    def build_sl(q_idx, q_sg, q_st, inc_open):
        p_iso, p_mw, p_open = [], [], []
        for li, gi in enumerate(q_idx):
            gi = int(gi)
            fp = formula_to_idx.get(formulas[gi], [])
            if len(fp) >= 2:
                pa = np.asarray(fp, dtype=np.int64)
                sc = score_pool(q_sg[li], q_st[li], pa)
                order = np.argsort(-sc)
                p_iso.append((gi, pa[order[:15]], sc[order[:15]], int(np.sum(sc > sc[int(np.where(pa == gi)[0][0])])) + 1))
            mp = mw_to_idx.get(int(nom_mws[gi]), [])
            if len(mp) >= 2:
                pa = np.concatenate([[gi], rng_ev.choice([x for x in mp if x != gi], size=99, replace=False)]) if len(mp) > 100 else np.asarray(mp, dtype=np.int64)
                sc = score_pool(q_sg[li], q_st[li], pa)
                order = np.argsort(-sc)
                p_mw.append((gi, pa[order[:15]], sc[order[:15]], int(np.sum(sc > sc[int(np.where(pa == gi)[0][0])])) + 1))
            if inc_open:
                g_sc = torch.matmul(open_mg, q_sg[li])
                top100 = torch.topk(g_sc, k=100).indices
                sc100 = (sg_w * (q_sg[li].unsqueeze(0) * open_mg[top100]).sum(dim=-1) + sm_w * torch.einsum("md,knd->kmn", q_st[li], open_mt[top100]).max(dim=-1).values.mean(dim=-1)).cpu().numpy()
                top100_np = top100.cpu().numpy()
                order = np.argsort(-sc100)
                tp_g = te_pos_map[gi]
                where = np.where(top100_np == tp_g)[0]
                rk = int(np.sum(sc100 > sc100[int(where[0])])) + 1 if len(where) > 0 else int(np.sum(g_sc.cpu().numpy() > float(g_sc[tp_g]))) + 1
                p_open.append((gi, te_inv[top100_np[order[:20]]], sc100[order[:20]], rk))
        return p_iso, p_mw, p_open

    val_iso, val_mw, _ = build_sl(du_val_idx, q_sg_val, q_st_val, False)
    test_iso, test_mw, test_open = build_sl(du_test_idx, q_sg_te, q_st_te, True)

    unique_cands: Set[int] = set(int(i) for i in both_q)
    for pl in (val_iso, val_mw, test_iso, test_mw, test_open):
        for item in pl:
            unique_cands.update(int(x) for x in item[1])
    cand_arr = np.asarray(sorted(unique_cands), dtype=np.int64)
    cand_pos_map = {int(gi): i for i, gi in enumerate(cand_arr)}

    # Run the EXACT SAME 1 model's Forward Head on shortlisted candidates!
    p_fwd = np.zeros((len(cand_arr), 1000), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(cand_arr), 256):
            e = min(len(cand_arr), s + 256)
            fp_c, _, af, ac, am, fm, fv, m1, m2, fmeta, m0, _ = store.make_mol_batch(cand_arr[s:e], device, 0.0)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                hm, ha, hmn, hmx, hf = best_model.encode_mol_trunk(fp_c, af, ac, am)
                pred = best_model.predict_spectrum_from_trunk(hm, ha, hmn, hmx, hf, af, am, fm, fv, m1, m2, fmeta, m0)
            p_fwd[s:e] = pred.float().cpu().numpy()

    obs_specs = {int(gi): csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0] for gi in both_q}
    mz_sqrt_np = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    san_r, san_s, san_l = [], [], []
    for gi in du_test_idx:
        cr, cs, cl = spectral_similarities(p_fwd[cand_pos_map[int(gi)]], obs_specs[int(gi)], mz_sqrt_np)
        san_r.append(cr); san_s.append(cs); san_l.append(cl)
    print(f"  [Double-Unseen 1k Forward] Raw Cos={np.mean(san_r):.5f} | Stein-Scott={np.mean(san_s):.4f} | LogCos={np.mean(san_l):.4f}")

    def sl_feats(gi, sl_idx, sl_inv):
        obs = obs_specs[gi]
        M = len(sl_idx)
        cr, cs, cl = np.zeros(M, np.float32), np.zeros(M, np.float32), np.zeros(M, np.float32)
        for k, ci in enumerate(sl_idx):
            cr[k], cs[k], cl[k] = spectral_similarities(p_fwd[cand_pos_map[int(ci)]], obs, mz_sqrt_np)
        mat = np.column_stack([sl_inv, cr, cs, cl]).astype(np.float32)
        z = (mat - mat.mean(0, keepdims=True)) / (mat.std(0, keepdims=True) + 1e-6)
        return np.column_stack([z, (sl_inv - sl_inv.max()) / 5.0, (cr - cr.max()) * 10.0, (cs - cs.max()) * 10.0, (cl - cl.max()) * 10.0]).astype(np.float32)

    val_tuples = []
    for pv in (val_iso, val_mw):
        for gi, sl_idx, sl_inv, _br in pv:
            if gi in sl_idx:
                val_tuples.append((sl_feats(gi, sl_idx, sl_inv), int(np.where(sl_idx == gi)[0][0])))

    def nll(w):
        loss = 0.0
        for f, tp in val_tuples:
            sc = f @ w; sc -= sc.max()
            loss += -(sc[tp] - np.log(np.sum(np.exp(sc)) + 1e-12))
        return loss / len(val_tuples) + 0.01 * float(np.sum(w * w))

    w_opt = minimize(nll, np.array([1.5, 1.0, 0.8, 1.0, 0.5, 0.5, 0.5, 0.5]), method="BFGS").x.astype(np.float32)

    def eval_b(name, pools):
        r_inv, r_dual, t_inv, t_dual = [], [], [], []
        for gi, sl_idx, sl_inv, br in pools:
            r_inv.append(br)
            t_inv.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[0])]))
            sc = sl_feats(gi, sl_idx, sl_inv) @ w_opt
            rk = int(np.sum(sc > sc[int(np.where(sl_idx == gi)[0][0])])) + 1 if gi in sl_idx else br
            r_dual.append(rk)
            t_dual.append(_binary_tanimoto_1_to_1(y_all[gi], y_all[int(sl_idx[int(np.argmax(sc))])]))
        def _agg(ra, ta):
            ra = np.asarray(ra, np.float32)
            return {"top1": float(np.mean(ra == 1)), "top5": float(np.mean(ra <= 5)), "top10": float(np.mean(ra <= 10)), "mrr": float(np.mean(1.0 / ra)), "tan1": float(np.mean(ta))}
        ri, rd = _agg(r_inv, t_inv), _agg(r_dual, t_dual)
        print(
            f"  [UniMS 1-Model {name:8s}] Fast 1-Pass: Top-1={ri['top1']*100:5.2f}% (Top-5={ri['top5']*100:5.2f}%) | "
            f"Self-Rerank: Top-1={rd['top1']*100:5.2f}% | Top-5={rd['top5']*100:5.2f}% | MRR={rd['mrr']:.4f} | Tan@1={rd['tan1']:.4f}"
        )
        return {"fast_1pass": ri, "self_rerank": rd}

    res_iso = eval_b("Iso", test_iso)
    res_mw = eval_b("MW", test_mw)
    res_open = eval_b("Open-10k", test_open)

    summary = {
        "n_params": int(n_params),
        "epochs": args.epochs,
        "train_both_n": int(len(tr_both)),
        "fwd_test5k": fwd_test5k,
        "du1k_fwd_raw_cos": float(np.mean(san_r)),
        "du1k_fwd_ss_cos": float(np.mean(san_s)),
        "du1k_fwd_log_cos": float(np.mean(san_l)),
        "du1k_iso": res_iso,
        "du1k_mw": res_mw,
        "du1k_open": res_open,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "unims_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
