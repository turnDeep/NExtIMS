"""
PubChem-Free De Novo Structure Elucidation:
  RAG-Mol-Editor (Residual-Spectrum-Guided Neural Molecular Editor)
  + Dual-Oracle Iterative Refinement (SR-MGT Forward Verifier + Peak2Graph-LI v3 Inverse Verifier)

100% PUBCHEM-FREE & 100% LEAK-FREE:
  - Retrieval seed pool contains ONLY the 236,036 training molecules (inv_splits == 'train').
    NONE of the 10,000 test molecules (and neither d9-THCO nor HHCH) exist in the seed pool!
  - Trains a Neural Molecular Editor:
        pi_theta(G_target | G_seed, S_obs, ΔS = S_obs - S_seed, ΔM = M_obs - M_seed)
    using nearest-neighbor training pairs inside NIST17 (computed in ~8s on GPU via Peak2Graph-LI v3).
  - At test time, runs 2-round Iterative Refinement + Dual-Oracle Scoring (SR-MGT + Peak2Graph-LI v3)
    with Exact-Mass focus, evaluated on:
      (A) Exact same 400 independent unseen test molecules as Spec2Mol-GRPO (38.25% Exact@1)
      (B) The 2 real unseen Shimadzu GC-MS cannabinoid spectra (d9-THCO & HHCH) — ZERO PubChem!
"""

import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ==================== SMILES Tokenizer ====================
SMILES_REGEX = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|se|@@|@|[BCNOPSFIbcnops]|[0-9]|=|#|\(|\)|\.|/|-|\\|\+|%)"
)
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]


class SmilesTokenizer:
    def __init__(self, vocab: Optional[List[str]] = None):
        self.itos = list(SPECIAL_TOKENS) if vocab is None else list(vocab)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3

    def fit(self, smiles_list: List[str], min_freq: int = 5):
        counts: Dict[str, int] = {}
        for s in smiles_list:
            for tok in SMILES_REGEX.findall(s):
                counts[tok] = counts.get(tok, 0) + 1
        for tok, c in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            if c >= min_freq and tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)

    def encode(self, smi: str, max_len: int = 88) -> List[int]:
        return [self.bos_id] + [self.stoi.get(t, self.unk_id) for t in SMILES_REGEX.findall(smi)[: max_len - 2]] + [self.eos_id]

    def decode(self, ids: List[int]) -> str:
        toks = []
        for i in ids:
            if i == self.bos_id or i == self.pad_id:
                continue
            if i == self.eos_id:
                break
            if 0 <= i < len(self.itos):
                toks.append(self.itos[i])
        return "".join(toks)

    def __len__(self):
        return len(self.itos)


# ==================== Spectrum Helpers ====================
def csr_to_dense_batch(indptr, mz, intensity, indices, max_mz: int = 1000) -> np.ndarray:
    out = np.zeros((len(indices), max_mz), dtype=np.float32)
    for ri, gi in enumerate(indices):
        s, e = int(indptr[gi]), int(indptr[gi + 1])
        if e <= s:
            continue
        m, v = mz[s:e], intensity[s:e]
        ok = (m >= 1) & (m <= max_mz)
        if np.any(ok):
            out[ri, m[ok] - 1] = v[ok]
    return out


def extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks: int = 80, top_int: int = 48):
    n = len(indptr) - 1
    peak_mz = np.zeros((n, max_peaks), dtype=np.int16)
    peak_feat = np.zeros((n, max_peaks, 10), dtype=np.float32)
    peak_mask = np.zeros((n, max_peaks), dtype=np.bool_)
    row_buf = np.zeros(1005, dtype=np.float32)
    for i in range(n):
        s, e = int(indptr[i]), int(indptr[i + 1])
        if e <= s:
            continue
        m_arr, in_arr = mz[s:e], intensity[s:e].astype(np.float32)
        valid = (m_arr >= 1) & (m_arr <= 1000) & (in_arr > 0)
        if not np.any(valid):
            continue
        m_arr, in_arr = m_arr[valid].astype(np.int32), in_arr[valid]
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
                    chosen[rem2[np.argpartition(in_norm[rem2], -still)[-still:]] if len(rem2) > still else rem2] = True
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


# ==================== Frozen Dual Oracles (Peak2Graph-LI v3 + SR-MGT v1) ====================
class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 1.5, dropout: float = 0.22):
        super().__init__()
        inner = int(dim * hidden_mult)
        self.norm = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, inner * 2)
        self.w_out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        g, v = self.w_gate(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.w_out(F.silu(g) * v))


class RelationalPeakTransformerLayer(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.12):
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
            nn.Conv1d(3, 64, 7, 2, 3), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv1d(64, 128, 5, 2, 2), nn.GroupNorm(16, 128), nn.SiLU(),
            nn.Conv1d(128, 192, 5, 2, 2), nn.GroupNorm(16, 192), nn.SiLU(),
            nn.Conv1d(192, 256, 3, 2, 1), nn.GroupNorm(16, 256), nn.SiLU(),
        )
        self.lin = nn.Sequential(nn.Dropout(dropout), nn.Linear(2000, 768), nn.LayerNorm(768), nn.SiLU(), SwiGLUBlock(768, 1.5, dropout))
        self.fuse = nn.Sequential(nn.LayerNorm(768 + 512), nn.Linear(768 + 512, out_dim), nn.SiLU())

    def forward(self, dense_raw):
        c_log = torch.log1p(dense_raw.clamp(min=0.0) * 100.0) / 5.0
        c_sqrt = torch.sqrt(dense_raw.clamp(min=0.0) + 1e-8)
        c_ss = c_sqrt * self.mz_sqrt.unsqueeze(0)
        h_c = self.conv(torch.stack([c_log, c_sqrt, c_ss], dim=1))
        return self.fuse(torch.cat([self.lin(torch.cat([c_log, c_ss], dim=-1)), h_c.mean(dim=-1), h_c.max(dim=-1).values], dim=-1))


class HybridSpectrumEncoderV3(nn.Module):
    def __init__(self, d_model=256, n_heads=8, n_layers=4, global_dim=512, m_tok=8, tok_dim=96, dropout=0.16):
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

    def forward(self, peak_mz, peak_feat, peak_mask, dense_raw):
        B, K = peak_mz.shape
        device = peak_mz.device
        mz_c = peak_mz.long().clamp(0, 1001)
        x = torch.cat([self.cls_token.expand(B, -1, -1), self.in_norm(torch.cat([self.mz_emb(mz_c), self.feat_proj(peak_feat)], dim=-1))], dim=1)
        vm = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), peak_mask], dim=1)
        pb = (self.diff_bias(torch.abs(mz_c.unsqueeze(2) - mz_c.unsqueeze(1)).clamp(0, 501)) + self.sum_bias((mz_c.unsqueeze(2) + mz_c.unsqueeze(1)).clamp(0, 1001)) + self.sign_bias((mz_c.unsqueeze(2) > mz_c.unsqueeze(1)).long())).permute(0, 3, 1, 2)
        fb = torch.zeros(B, self.n_heads, K + 1, K + 1, device=device, dtype=pb.dtype)
        fb[:, :, 1:, 1:] = pb
        for layer in self.layers:
            x = layer(x, fb, vm)
        h_cls, h_pk = x[:, 0], x[:, 1:]
        h_cat = torch.cat([h_cls, h_pk.sum(1) / peak_mask.sum(1, keepdim=True).clamp(min=1).to(h_pk.dtype), h_pk.masked_fill(~peak_mask.unsqueeze(-1), -1e4).max(1).values, self.dense_branch(dense_raw)], dim=-1)
        slot_out, _ = self.slot_attn(self.slot_queries.expand(B, -1, -1), h_pk, h_pk, key_padding_mask=(~peak_mask), need_weights=False)
        return F.normalize(self.global_proj(h_cat), dim=-1), F.normalize(self.slot_proj(slot_out), dim=-1), self.aux_formula_mw(h_cat)


class RegularizedMolecularEncoderV3(nn.Module):
    def __init__(self, in_dim=10443, hidden_dim=1280, n_blocks=4, global_dim=512, m_tok=8, tok_dim=96, dropout=0.30):
        super().__init__()
        self.m_tok, self.tok_dim = m_tok, tok_dim
        self.in_proj = nn.Sequential(nn.Dropout(0.18), nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.blocks = nn.ModuleList([SwiGLUBlock(hidden_dim, 1.5, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.global_proj = nn.Linear(hidden_dim, global_dim)
        self.tok_proj = nn.Linear(hidden_dim, m_tok * tok_dim)

    def forward(self, x):
        h = self.in_proj(x)
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        return F.normalize(self.global_proj(h), dim=-1), F.normalize(self.tok_proj(h).view(x.size(0), self.m_tok, self.tok_dim), dim=-1)


class Peak2GraphLIv3(nn.Module):
    def __init__(self, m_tok=8, tok_dim=96):
        super().__init__()
        self.spec_enc = HybridSpectrumEncoderV3(256, 8, 4, 512, m_tok, tok_dim)
        self.mol_enc = RegularizedMolecularEncoderV3(10443, 1280, 4, 512, m_tok, tok_dim)
        self.log_scale_g_only = nn.Parameter(torch.tensor(math.log(16.0)))
        self.log_scale_g = nn.Parameter(torch.tensor(math.log(14.0)))
        self.log_scale_m = nn.Parameter(torch.tensor(math.log(14.0)))


class BatchedGraphTransformerLayer(nn.Module):
    def __init__(self, dim=192, n_heads=6, dropout=0.12):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.edge_bias = nn.Embedding(9, n_heads)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout))

    def forward(self, x, adj_code, atom_mask):
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + self.edge_bias(adj_code).permute(0, 3, 1, 2)).masked_fill((~atom_mask).unsqueeze(1).unsqueeze(2), -1e4)
        out = torch.matmul(self.drop(F.softmax(scores, dim=-1)), v).transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * atom_mask.unsqueeze(-1).to(x.dtype)


class CrossAttnBlock(nn.Module):
    def __init__(self, dim=192, n_heads=6, dropout=0.12):
        super().__init__()
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, kv_valid_mask=None):
        out, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), key_padding_mask=(~kv_valid_mask) if kv_valid_mask is not None else None, need_weights=False)
        return q + self.drop(out)


class SRMGTVerifier(nn.Module):
    def __init__(self, fp_dim=10430, motif_dim=1280, motif_blocks=4, graph_dim=192, graph_layers=2, n_motif_tokens=8, spec_dim=1000, dropout=0.24):
        super().__init__()
        self.spec_dim, self.graph_dim, self.n_motif_tokens = spec_dim, graph_dim, n_motif_tokens
        self.z_emb, self.hyb_emb, self.ring_emb = nn.Embedding(16, 48), nn.Embedding(8, 16), nn.Embedding(16, 16)
        self.atom_cont_proj = nn.Linear(11, 48)
        self.atom_in = nn.Sequential(nn.Linear(128, graph_dim), nn.LayerNorm(graph_dim), nn.SiLU())
        self.bond_hist_proj = nn.Linear(9, graph_dim)
        self.mpnn_msg = nn.ModuleList([nn.Linear(graph_dim, graph_dim) for _ in range(2)])
        self.mpnn_upd = nn.ModuleList([nn.Sequential(nn.LayerNorm(graph_dim * 2), nn.Linear(graph_dim * 2, graph_dim), nn.SiLU()) for _ in range(2)])
        self.gt_layers = nn.ModuleList([BatchedGraphTransformerLayer(graph_dim, 6, 0.12) for _ in range(graph_layers)])
        self.fp_in = nn.Sequential(nn.Dropout(0.18), nn.Linear(fp_dim, motif_dim), nn.LayerNorm(motif_dim), nn.SiLU())
        self.motif_blocks = nn.ModuleList([SwiGLUBlock(motif_dim, 1.5, dropout) for _ in range(motif_blocks)])
        self.motif_to_tokens = nn.Linear(motif_dim, n_motif_tokens * graph_dim)
        self.atom_from_motif, self.motif_from_atom = CrossAttnBlock(graph_dim, 6, 0.12), CrossAttnBlock(graph_dim, 6, 0.12)
        self.cut_type_emb, self.cut_bond_emb = nn.Embedding(2, 16), nn.Embedding(9, 16)
        self.global_to_g = nn.Linear(motif_dim + graph_dim * 2, graph_dim)
        self.cleave_head = nn.Sequential(nn.Linear(graph_dim * 4 + 32, graph_dim), nn.LayerNorm(graph_dim), nn.SiLU(), nn.Dropout(0.10), nn.Linear(graph_dim, 1))
        self.charge_pot = nn.Sequential(nn.Linear(graph_dim * 2, graph_dim // 2), nn.SiLU(), nn.Linear(graph_dim // 2, 1))
        self.dh_head = nn.Sequential(nn.Linear(graph_dim * 2 + 32, graph_dim // 2), nn.SiLU(), nn.Linear(graph_dim // 2, 7))
        self.route_scale = nn.Parameter(torch.tensor(0.5))
        self.fused_proj = nn.Sequential(nn.LayerNorm(motif_dim + graph_dim * 2 + n_motif_tokens * graph_dim), nn.Linear(motif_dim + graph_dim * 2 + n_motif_tokens * graph_dim, motif_dim), nn.SiLU(), nn.Dropout(0.15))
        self.head_direct, self.head_nl = nn.Linear(motif_dim, spec_dim), nn.Linear(motif_dim, spec_dim)
        self.nl_gate = nn.Sequential(nn.Linear(motif_dim, spec_dim), nn.Sigmoid())
        self.register_buffer("mz_grid", torch.arange(1, spec_dim + 1, dtype=torch.float32))
        self.register_buffer("dh_offsets", torch.tensor([-3, -2, -1, 0, 1, 2, 3], dtype=torch.long))
        self.register_buffer("iso_shifts", torch.tensor([0, 1, 2], dtype=torch.long))

    def forward(self, fp_x, atom_feat, adj_code, atom_mask, frag_mask, frag_valid, frag_m1, frag_m2, frag_meta, mol_m0):
        B, N, _ = atom_feat.shape
        device = fp_x.device
        hm = self.fp_in(fp_x)
        for blk in self.motif_blocks:
            hm = blk(hm)
        t_motif = self.motif_to_tokens(hm).view(B, self.n_motif_tokens, self.graph_dim)
        cont = torch.stack([
            atom_feat[..., 1].float() / 4.0, atom_feat[..., 2].float() - 2.0, atom_feat[..., 3].float() / 4.0,
            atom_feat[..., 5].float(), atom_feat[..., 6].float(), atom_feat[..., 8].float() / 100.0,
            atom_feat[..., 9].float() / 40.0, atom_feat[..., 10].float() / 6.0, atom_feat[..., 11].float(),
            atom_feat[..., 12].float(), (atom_feat[..., 13].float() > 0).float(),
        ], dim=-1)
        ha = self.atom_in(torch.cat([self.z_emb(atom_feat[..., 0].long().clamp(0, 15)), self.hyb_emb(atom_feat[..., 4].long().clamp(0, 7)), self.ring_emb(atom_feat[..., 7].long().clamp(0, 15)), self.atom_cont_proj(cont)], dim=-1)) * atom_mask.unsqueeze(-1).to(hm.dtype)
        adj_bin = (adj_code > 0).to(ha.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        bond_hist = F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(ha.dtype)
        bond_hist = (bond_hist * atom_mask[:, None, :, None].to(ha.dtype)).sum(dim=2)
        bond_ctx = self.bond_hist_proj(bond_hist)
        for l_idx in range(2):
            ha = (ha + self.mpnn_upd[l_idx](torch.cat([ha, (torch.bmm(adj_bin, self.mpnn_msg[l_idx](ha)) + bond_ctx) / deg], dim=-1))) * atom_mask.unsqueeze(-1).to(ha.dtype)
        for layer in self.gt_layers:
            ha = layer(ha, adj_code, atom_mask)
        ha = self.atom_from_motif(ha, t_motif) * atom_mask.unsqueeze(-1).to(ha.dtype)
        t_motif = self.motif_from_atom(t_motif, ha, kv_valid_mask=atom_mask)
        h_mean = ha.sum(1) / atom_mask.sum(1, keepdim=True).clamp(min=1).to(ha.dtype)
        h_max = ha.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(1).values
        h_g_ctx = self.global_to_g(torch.cat([hm, h_mean, h_max], dim=-1))
        with torch.amp.autocast("cuda", enabled=False):
            ha32, hg32 = ha.float(), h_g_ctx.float()
            B_, K, _ = frag_mask.shape
            m_f = frag_mask.float()
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            h_f = torch.bmm(m_f, ha32) / m_f.sum(-1, keepdim=True).clamp(min=1.0)
            h_c = torch.bmm(m_c, ha32) / m_c.sum(-1, keepdim=True).clamp(min=1.0)
            h_u = torch.gather(ha32, 1, frag_meta[..., 0].long().clamp(0, N - 1).unsqueeze(-1).expand(-1, -1, self.graph_dim))
            h_v = torch.gather(ha32, 1, frag_meta[..., 1].long().clamp(0, N - 1).unsqueeze(-1).expand(-1, -1, self.graph_dim))
            c_emb = torch.cat([self.cut_type_emb(frag_meta[..., 2].long().clamp(0, 1)), self.cut_bond_emb(frag_meta[..., 3].long().clamp(0, 8))], dim=-1)
            hg_exp = hg32.unsqueeze(1).expand(-1, K, -1)
            pi_k = F.softplus(self.cleave_head(torch.cat([h_f + h_c, torch.abs(h_f - h_c), h_u + h_v, hg_exp, c_emb], dim=-1)).squeeze(-1)) * frag_valid.float()
            p_f = torch.sigmoid(self.charge_pot(torch.cat([h_f, hg_exp], dim=-1)).squeeze(-1) - self.charge_pot(torch.cat([h_c, hg_exp], dim=-1)).squeeze(-1))
            dh_f, dh_c = F.softmax(self.dh_head(torch.cat([h_f, hg_exp, c_emb], dim=-1)), dim=-1), F.softmax(self.dh_head(torch.cat([h_c, hg_exp, c_emb], dim=-1)), dim=-1)
            iso_oh = F.one_hot(atom_feat[..., 13].long().clamp(0, 5), num_classes=6)[..., 1:6].float()
            def _iso(cnt):
                r1 = 0.0108 * cnt[..., 0] + 0.008 * cnt[..., 3] + 0.049 * cnt[..., 4]
                r2 = 0.5 * r1 * r1 + 0.320 * cnt[..., 1] + 0.973 * cnt[..., 2] + 0.044 * cnt[..., 3] + 0.033 * cnt[..., 4]
                env = torch.stack([torch.ones_like(r1), r1, r2], dim=-1)
                return env / env.sum(-1, keepdim=True).clamp(min=1e-6)
            spec_routed = torch.zeros(B_, self.spec_dim + 1, device=device, dtype=torch.float32)
            def _scat(bm, inten, dhp, isop):
                w21 = (inten.unsqueeze(-1).unsqueeze(-1) * dhp.unsqueeze(-1) * isop.unsqueeze(-2)).reshape(B_, K * 21)
                mz21 = (bm.unsqueeze(-1) + (self.dh_offsets.unsqueeze(-1) + self.iso_shifts.unsqueeze(0)).reshape(1, 1, 21)).reshape(B_, K * 21)
                ok = (mz21 >= 12) & (mz21 <= self.spec_dim)
                spec_routed.scatter_add_(1, torch.where(ok, mz21.clamp(1, self.spec_dim) - 1, torch.full_like(mz21, self.spec_dim)), torch.where(ok, w21, torch.zeros_like(w21)))
            _scat(frag_m1, pi_k * p_f, dh_f, _iso(torch.bmm(m_f, iso_oh)))
            _scat(frag_m2, pi_k * (1.0 - p_f), dh_c, _iso(torch.bmm(m_c, iso_oh)))
            spec_routed = spec_routed[:, : self.spec_dim]
        h_fused = self.fused_proj(torch.cat([hm, h_mean, h_max, t_motif.reshape(B, -1)], dim=-1))
        d_raw, nl_raw = F.softplus(self.head_direct(h_fused)), F.softplus(self.head_nl(h_fused))
        nl_idx = torch.round(mol_m0).long().clamp(1, self.spec_dim).unsqueeze(1) - torch.arange(1, self.spec_dim + 1, device=device).unsqueeze(0)
        nl_mapped = torch.gather(nl_raw, 1, nl_idx.clamp(0, self.spec_dim - 1)) * ((nl_idx >= 0) & (nl_idx < self.spec_dim)).to(nl_raw.dtype)
        g_nl = self.nl_gate(h_fused)
        spec = ((1.0 - g_nl) * d_raw + g_nl * nl_mapped).float() + F.softplus(self.route_scale).float() * spec_routed
        return spec * ((self.mz_grid.unsqueeze(0) >= 12.0) & (self.mz_grid.unsqueeze(0) <= (mol_m0.unsqueeze(1) + 4.5))).float()


# ==================== On-The-Fly Dual-Oracle Featurizer & Scorer ====================
ELEMENTS_13 = [6, 1, 7, 8, 9, 15, 16, 17, 35, 53, 14, 5, 0]
ATOM_NUMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 14, 5]
ATOM_TO_IDX = {z: i for i, z in enumerate(ATOM_NUMS)}
MONO_MASS = {1: 1, 5: 11, 6: 12, 7: 14, 8: 16, 9: 19, 14: 28, 15: 31, 16: 32, 17: 35, 35: 79, 53: 127}
ELECTRONEG = {1: 22, 5: 20, 6: 25, 7: 30, 8: 34, 9: 40, 14: 19, 15: 22, 16: 26, 17: 32, 35: 30, 53: 27}
ISO_MAP = {6: 1, 17: 2, 35: 3, 16: 4, 14: 5}

_GEN_ECFP2 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024)
_GEN_ECFP4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_GEN_ECFP6 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
_GEN_FCFP4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())
_GEN_AP = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
_GEN_RDK = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=2048)
_GEN_TT = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024)


def _featurize_mol_dual(smi: str):
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 64:
        return None
    c1 = np.minimum(_GEN_ECFP2.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
    c2 = np.minimum(_GEN_ECFP4.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
    c3 = np.minimum(_GEN_ECFP6.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
    c4 = np.minimum(_GEN_FCFP4.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
    mac = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)[1:167]
    fp5286 = np.concatenate([c1, c2, c3, c4, mac])
    topo5120 = np.concatenate([
        np.minimum(_GEN_AP.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8),
        np.minimum(_GEN_RDK.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8),
        np.minimum(_GEN_TT.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8),
    ])
    ecnt = {z: 0 for z in ELEMENTS_13}
    n_h = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        ecnt[z if z in ecnt else 0] += 1
        n_h += a.GetTotalNumHs()
    ecnt[1] = n_h
    emw = Descriptors.ExactMolWt(mol)
    desc = np.array([
        emw / 500.0, mol.GetNumHeavyAtoms() / 40.0, rdMolDescriptors.CalcNumRings(mol) / 6.0,
        rdMolDescriptors.CalcNumAromaticRings(mol) / 4.0, rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0,
        rdMolDescriptors.CalcFractionCSP3(mol), rdMolDescriptors.CalcTPSA(mol) / 150.0,
        Descriptors.MolLogP(mol) / 6.0, rdMolDescriptors.CalcNumHBD(mol) / 5.0,
        rdMolDescriptors.CalcNumHBA(mol) / 10.0, (2 * ecnt[6] + 2 + ecnt[7] - ecnt[1] - ecnt[9] - ecnt[17] - ecnt[35] - ecnt[53]) / 20.0,
    ] + [ecnt[z] / 20.0 for z in ELEMENTS_13], dtype=np.float32)
    form12 = np.array([ecnt[6], ecnt[1], ecnt[7], ecnt[8], ecnt[9], ecnt[15], ecnt[16], ecnt[17], ecnt[35], ecnt[53], ecnt[14], ecnt[5]], dtype=np.float32)

    n_atoms = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    min_ring = [0] * n_atoms
    for r in ri.AtomRings():
        for ai in r:
            if min_ring[ai] == 0 or len(r) < min_ring[ai]:
                min_ring[ai] = min(len(r), 15)
    nf = np.zeros((n_atoms, 14), dtype=np.uint8)
    am_h = np.zeros(n_atoms, dtype=np.int32)
    m0 = 0
    for ai in range(n_atoms):
        a = mol.GetAtomWithIdx(ai)
        z = a.GetAtomicNum()
        th = min(a.GetTotalNumHs(), 4)
        am = MONO_MASS.get(z, int(round(a.GetMass()))) + th
        am_h[ai] = am; m0 += am
        nf[ai] = [
            ATOM_TO_IDX.get(z, 11), min(a.GetDegree(), 7), int(np.clip(a.GetFormalCharge() + 2, 0, 4)),
            th, min(int(a.GetHybridization()), 7), 1 if a.GetIsAromatic() else 0, 1 if a.IsInRing() else 0,
            min_ring[ai], min(am, 255), ELECTRONEG.get(z, 22), min(a.GetTotalValence(), 7),
            min(a.GetNumRadicalElectrons(), 3), 0 if z == 6 else 1, ISO_MAP.get(z, 0),
        ]
    adj_mat = np.zeros((n_atoms, n_atoms), dtype=np.uint8)
    adj_list = [[] for _ in range(n_atoms)]
    acyclic = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        c = 1 if bt == Chem.BondType.SINGLE else (2 if bt == Chem.BondType.DOUBLE else (3 if bt == Chem.BondType.TRIPLE else 4))
        if b.IsInRing(): c += 4
        adj_mat[u, v] = adj_mat[v, u] = c
        adj_list[u].append(v); adj_list[v].append(u)
        if not b.IsInRing(): acyclic.append((u, v, c))

    def _bfs(start, blocked):
        vis = 1 << start; stk = [start]
        while stk:
            u = stk.pop()
            for v in adj_list[u]:
                if (vis >> v) & 1: continue
                if ((u, v) if u < v else (v, u)) in blocked: continue
                vis |= (1 << v); stk.append(v)
        return vis

    full_mask = (1 << n_atoms) - 1
    seen_m, f_masks, f_m1, f_m2, f_meta = set(), [], [], [], []
    def _add(mask, u, v, ct, bc):
        if mask == 0 or mask == full_mask: return
        comp = full_mask ^ mask
        canon = mask if mask < comp else comp
        if canon in seen_m: return
        seen_m.add(canon)
        ms = 0; tmp = mask
        while tmp:
            lsb = tmp & -tmp; ms += int(am_h[lsb.bit_length() - 1]); tmp ^= lsb
        cs = m0 - ms
        if ms < 12 or cs < 12: return
        f_masks.append(mask); f_m1.append(ms); f_m2.append(cs); f_meta.append((u, v, ct, bc))

    for u, v, bc in acyclic:
        if len(f_masks) >= 48: break
        _add(_bfs(u, {(u, v) if u < v else (v, u)}), u, v, 0, bc)
    if len(f_masks) < 48:
        for br in ri.BondRings():
            if len(f_masks) >= 48 or len(br) > 8: continue
            rb = [((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) if b.GetBeginAtomIdx() < b.GetEndAtomIdx() else (b.GetEndAtomIdx(), b.GetBeginAtomIdx())) for b in [mol.GetBondWithIdx(bi) for bi in br]]
            for i1 in range(len(rb)):
                if len(f_masks) >= 48: break
                for i2 in range(i1 + 1, len(rb)):
                    if len(f_masks) >= 48: break
                    mk = _bfs(rb[i1][0], {rb[i1], rb[i2]})
                    if mk != full_mask: _add(mk, rb[i1][0], rb[i2][0], 1, 5)
    return (fp5286, topo5120, desc, form12, nf, adj_mat, f_masks, f_m1, f_m2, f_meta, m0)


class DualOracleScorer:
    """Scores generated SMILES with BOTH SR-MGT (Forward Physics) AND Peak2Graph-LI v3 (Inverse Matcher)."""

    def __init__(self, srmgt: SRMGTVerifier, inv_model: Peak2GraphLIv3, device: torch.device, amp_dtype):
        self.srmgt = srmgt
        self.inv_model = inv_model
        self.device = device
        self.amp_dtype = amp_dtype
        self.sg_w = float(inv_model.log_scale_g.exp().clamp(8.0, 28.0).item())
        self.sm_w = float(inv_model.log_scale_m.exp().clamp(8.0, 28.0).item())
        self.mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)
        self.bit_shifts = np.arange(64, dtype=np.uint64)
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = {}

    @torch.no_grad()
    def ensure_cached(self, smiles_list: List[str]):
        requested = dict.fromkeys(smiles_list)
        missing = [s for s in requested if s not in self.cache]
        if len(self.cache) + len(missing) > 40000:
            self.cache = {s: self.cache[s] for s in requested if s in self.cache}
        if not missing:
            return
        feats = list(self.pool.map(_featurize_mol_dual, missing))
        valid_items = [(s, f) for s, f in zip(missing, feats) if f is not None]
        for s, f in zip(missing, feats):
            if f is None:
                self.cache[s] = None
        for start in range(0, len(valid_items), 128):
            chunk = valid_items[start : start + 128]
            B = len(chunk)
            N_max = max(f[4].shape[0] for _, f in chunk)
            K_max = max(1, max(len(f[6]) for _, f in chunk))
            fp1, fp2 = np.vstack([f[0] for _, f in chunk]), np.vstack([f[1] for _, f in chunk])
            desc, form12 = np.vstack([f[2] for _, f in chunk]), np.vstack([f[3] for _, f in chunk])
            af, ac = np.zeros((B, N_max, 14), dtype=np.uint8), np.zeros((B, N_max, N_max), dtype=np.uint8)
            am = np.zeros((B, N_max), dtype=np.bool_)
            fm_u64, fv = np.zeros((B, K_max), dtype=np.uint64), np.zeros((B, K_max), dtype=np.bool_)
            m1, m2, fmeta = np.zeros((B, K_max), dtype=np.int32), np.zeros((B, K_max), dtype=np.int32), np.zeros((B, K_max, 4), dtype=np.uint8)
            m0 = np.zeros(B, dtype=np.float32)
            for bi, (_, f) in enumerate(chunk):
                ln = f[4].shape[0]
                af[bi, :ln] = f[4]; ac[bi, :ln, :ln] = f[5]; am[bi, :ln] = True
                lf = len(f[6])
                if lf > 0:
                    fm_u64[bi, :lf] = f[6]; fv[bi, :lf] = True
                    m1[bi, :lf] = f[7]; m2[bi, :lf] = f[8]; fmeta[bi, :lf] = f[9]
                m0[bi] = f[10]
            f_bin = ((fm_u64[..., None] >> self.bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)
            fp_log = torch.cat([torch.log1p(torch.from_numpy(fp1).to(self.device).float()), torch.log1p(torch.from_numpy(fp2).to(self.device).float())], dim=1)
            desc_t = torch.from_numpy(desc).to(self.device)
            fp_fwd = torch.cat([fp_log, desc_t], dim=1)
            fp_inv = torch.cat([fp_log, desc_t, torch.from_numpy(form12 / 20.0).to(self.device), torch.from_numpy((m0 / 500.0)[:, None]).to(self.device)], dim=1)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                preds = self.srmgt(
                    fp_fwd, torch.from_numpy(af).to(self.device), torch.from_numpy(ac).long().to(self.device),
                    torch.from_numpy(am).to(self.device), torch.from_numpy(f_bin).to(self.device),
                    torch.from_numpy(fv).to(self.device), torch.from_numpy(m1).long().to(self.device),
                    torch.from_numpy(m2).long().to(self.device), torch.from_numpy(fmeta).to(self.device),
                    torch.from_numpy(m0).to(self.device),
                ).float().cpu().numpy()
                mg, mt = self.inv_model.mol_enc(fp_inv)
                mg_np, mt_np = mg.float().cpu().numpy(), mt.float().cpu().numpy()
            for bi, (s, _) in enumerate(chunk):
                self.cache[s] = (preds[bi], mg_np[bi], mt_np[bi], float(m0[bi]))

    @torch.no_grad()
    def score_candidates_for_query(self, cand_smis: List[str], obs_dense: np.ndarray, q_sg: np.ndarray, q_st: np.ndarray):
        self.ensure_cached(cand_smis)
        eps = 1e-8
        on = obs_dense / (np.linalg.norm(obs_dense) + eps)
        os_ = np.sqrt(np.maximum(obs_dense, 0.0)) * self.mz_sqrt
        osn = os_ / (np.linalg.norm(os_) + eps)
        ol = np.log1p(np.maximum(obs_dense, 0.0) * 100.0)
        oln = ol / (np.linalg.norm(ol) + eps)

        fwd_scores, inv_scores, pred_specs = [], [], []
        for s in cand_smis:
            val = self.cache.get(s, None)
            if val is None:
                fwd_scores.append(-1.0); inv_scores.append(-10.0); pred_specs.append(None)
                continue
            p, mg, mt, _m0 = val
            pn = p / (np.linalg.norm(p) + eps)
            ps = np.sqrt(np.maximum(p, 0.0)) * self.mz_sqrt
            pl = np.log1p(np.maximum(p, 0.0) * 100.0)
            c_raw = float(np.dot(pn, on))
            c_ss = float(np.dot(ps / (np.linalg.norm(ps) + eps), osn))
            c_log = float(np.dot(pl / (np.linalg.norm(pl) + eps), oln))
            fwd_sc = 0.35 * c_raw + 0.35 * c_ss + 0.30 * c_log
            # Peak2Graph-LI v3 score (normalized to ~[0..1] scale by dividing by sg_w+sm_w)
            s_g = float(np.dot(q_sg, mg))
            s_m = float((q_st @ mt.T).max(axis=-1).mean())
            inv_sc = (self.sg_w * s_g + self.sm_w * s_m) / (self.sg_w + self.sm_w)
            fwd_scores.append(fwd_sc)
            inv_scores.append(inv_sc)
            pred_specs.append(p)
        fwd_arr, inv_arr = np.asarray(fwd_scores, dtype=np.float32), np.asarray(inv_scores, dtype=np.float32)
        dual = 0.65 * fwd_arr + 0.35 * inv_arr
        return dual, fwd_arr, inv_arr, pred_specs


# ==================== RAG-Mol-Editor Transformer (Residual-Spectrum Guided Editor) ====================
class RAGMolEditorTransformer(nn.Module):
    """
    Edits a retrieved NIST17 analog SMILES G_seed into target G_target conditioned on:
      - G_seed tokens (encoded by 3L Transformer Encoder)
      - Observed spectrum S_obs (1000d) + Signed Residual Spectrum ΔS = S_obs - S_seed (1000d)
      - Explicit Mass Delta ΔM = M_obs - M_seed + Target MW M_obs
    """

    def __init__(self, vocab_size: int, d_model: int = 384, n_heads: int = 8, enc_layers: int = 3, dec_layers: int = 6, max_len: int = 88, dropout: float = 0.12):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)

        # Seed SMILES Encoder (3L)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.seed_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)

        # Observed + Residual Spectrum Encoder -> 12 rich spectral-delta memory tokens!
        self.register_buffer("mz_sqrt", torch.sqrt(torch.arange(1, 1001, dtype=torch.float32) / 100.0))
        # Input channels: [log1p(S_obs), SS(S_obs), pos_delta, neg_delta] = 4 x 1000
        self.spec_conv = nn.Sequential(
            nn.Conv1d(4, 96, kernel_size=7, stride=2, padding=3), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv1d(96, 192, kernel_size=5, stride=2, padding=2), nn.GroupNorm(16, 192), nn.SiLU(),
            nn.Conv1d(192, 256, kernel_size=5, stride=2, padding=2), nn.GroupNorm(16, 256), nn.SiLU(),
            nn.Conv1d(256, d_model, kernel_size=3, stride=2, padding=1), nn.GroupNorm(16, d_model), nn.SiLU(),
        )
        # Global exact-m/z residual + mass-delta projection -> 8 tokens
        self.spec_global_proj = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(4000 + 64, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, 8 * d_model),
        )
        # Explicit ΔM embedding (clamped -150..+150 -> 0..300) + continuous mass features
        self.dm_emb = nn.Embedding(302, 48)
        self.mass_cont_proj = nn.Linear(4, 16)

        # Autoregressive Target SMILES Decoder (6L) attending to [8 Global ΔS/ΔM Tokens + 63 Conv ΔS Tokens + Seed SMILES Tokens]
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def encode_context(self, seed_ids: torch.Tensor, obs_dense: torch.Tensor, seed_dense: torch.Tensor, m_obs: torch.Tensor, m_seed: torch.Tensor):
        B, Ls = seed_ids.shape
        device = seed_ids.device

        # 1. Encode Seed SMILES
        pos_s = torch.arange(Ls, device=device).unsqueeze(0)
        seed_kpm = (seed_ids == 0)
        h_seed = self.seed_encoder(self.tok_emb(seed_ids) + self.pos_emb(pos_s), src_key_padding_mask=seed_kpm)

        # 2. Encode Observed + Signed Residual Spectrum ΔS + Mass Delta ΔM
        s_o = obs_dense / obs_dense.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        s_s = seed_dense / seed_dense.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        c_log = torch.log1p(s_o * 100.0) / 5.0
        c_ss = torch.sqrt(s_o.clamp(min=0.0) + 1e-8) * self.mz_sqrt.unsqueeze(0)
        # Signed difference in log-intensity space (highlights missing & extra peaks sharply!)
        diff = c_log - (torch.log1p(s_s * 100.0) / 5.0)
        d_pos = F.relu(diff)
        d_neg = F.relu(-diff)

        x4 = torch.stack([c_log, c_ss, d_pos, d_neg], dim=1)  # (B, 4, 1000)
        h_conv = self.spec_conv(x4).transpose(1, 2)  # (B, 63, D) -> downsample via adaptive avg pool to 16 tokens
        h_conv16 = F.adaptive_avg_pool1d(h_conv.transpose(1, 2), 16).transpose(1, 2)  # (B, 16, D)

        dm = m_obs - m_seed
        dm_idx = torch.round(dm).long().clamp(-150, 150) + 150
        m_cont = torch.stack([m_obs / 500.0, m_seed / 500.0, dm / 100.0, (torch.abs(dm) < 1.5).float()], dim=-1)
        m_feat = torch.cat([self.dm_emb(dm_idx), self.mass_cont_proj(m_cont)], dim=-1)  # (B, 64)
        h_glob8 = self.spec_global_proj(torch.cat([c_log, c_ss, d_pos, d_neg, m_feat], dim=-1)).view(B, 8, self.d_model)

        mem = torch.cat([h_glob8, h_conv16, h_seed], dim=1)  # (B, 24 + Ls, D)
        mem_kpm = torch.cat([torch.zeros(B, 24, dtype=torch.bool, device=device), seed_kpm], dim=1)
        return mem, mem_kpm

    def decode_logits(self, tgt_in: torch.Tensor, mem: torch.Tensor, mem_kpm: torch.Tensor):
        B, L = tgt_in.shape
        device = tgt_in.device
        pos = torch.arange(L, device=device).unsqueeze(0)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(L, device=device, dtype=torch.bool)
        h = self.decoder(self.tok_emb(tgt_in) + self.pos_emb(pos), mem, tgt_mask=causal_mask, tgt_key_padding_mask=(tgt_in == 0), memory_key_padding_mask=mem_kpm)
        return self.lm_head(self.out_norm(h))

    def forward(self, seed_ids, obs_dense, seed_dense, m_obs, m_seed, tgt_in):
        mem, mem_kpm = self.encode_context(seed_ids, obs_dense, seed_dense, m_obs, m_seed)
        return self.decode_logits(tgt_in, mem, mem_kpm)

    @torch.no_grad()
    def sample_edits(self, seed_ids, obs_dense, seed_dense, m_obs, m_seed, bos_id=1, eos_id=2, max_len=84, temperature=0.80, top_p=0.92, greedy=False, n_samples=1):
        self.eval()
        mem, mem_kpm = self.encode_context(seed_ids, obs_dense, seed_dense, m_obs, m_seed)
        if n_samples > 1:
            mem = mem.repeat_interleave(n_samples, dim=0)
            mem_kpm = mem_kpm.repeat_interleave(n_samples, dim=0)
        B_tot = mem.size(0)
        device = mem.device
        ids = torch.full((B_tot, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B_tot, dtype=torch.bool, device=device)
        for _ in range(max_len - 1):
            logits = self.decode_logits(ids, mem, mem_kpm)[:, -1, :].float()
            if greedy:
                nxt = logits.argmax(dim=-1)
            else:
                logits = logits / max(temperature, 1e-4)
                sorted_l, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                rem = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1) > top_p
                rem[..., 1:] = rem[..., :-1].clone(); rem[..., 0] = False
                logits = torch.zeros_like(logits).scatter(1, sorted_idx, sorted_l.masked_fill(rem, -1e9))
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(-1)
            nxt = torch.where(finished, torch.zeros_like(nxt), nxt)
            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == eos_id)
            if finished.all():
                break
        return ids


def estimate_mw_from_dense(obs: np.ndarray, aux_mw: float) -> float:
    mx = float(obs.max())
    if mx <= 0:
        return float(round(aux_mw))
    rel = obs / mx
    sig = np.where(rel >= 0.015)[0] + 1
    if len(sig) == 0:
        return float(round(aux_mw))
    cand_m = int(sig[-1])
    while cand_m > 1 and rel[cand_m - 2] >= 2.0 * rel[cand_m - 1]:
        cand_m -= 1
    return float(cand_m) if abs(cand_m - aux_mw) <= 25.0 else float(round(aux_mw))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-n", type=int, default=400)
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
    cfp_dir, srmgt_dir = root / "cache_fwd_countfp", root / "cache_srmgt"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/4] Loading Dataset & Computing Train-Only Neighbor Pairs via Peak2Graph-LI v3 ({device}, {amp_dtype}) ===")
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    inv_splits = meta["split"].values
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    va_idx = np.where(inv_splits == "val")[0]
    te_eval = np.where(inv_splits == "test")[0][: args.eval_n]

    # Load Frozen Dual Oracles (Peak2Graph-LI v3 + SR-MGT v1)
    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    mm = "r" if args.mmap else None
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")

    # Compute Peak2Graph-LI v3 molecular global embeddings for TRAIN ONLY (0% test leak!)
    t_nn = time.time()
    n_tr = len(tr_idx)
    tr_mg = torch.zeros((n_tr, 512), dtype=torch.float16, device=device)
    with torch.no_grad():
        for s in range(0, n_tr, 1024):
            e = min(n_tr, s + 1024)
            gi = tr_idx[s:e]
            mx = torch.cat([
                torch.log1p(torch.from_numpy(np.array(fp_u8[gi])).to(device).float()),
                torch.log1p(torch.from_numpy(np.array(topo_u8[gi])).to(device).float()),
                torch.from_numpy(desc_f32[gi]).to(device),
                torch.from_numpy(mol_formula[gi] / 20.0).to(device),
                torch.from_numpy((mol_m0[gi] / 500.0)[:, None]).to(device),
            ], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                mg, _ = inv_model.mol_enc(mx)
            tr_mg[s:e] = mg.half()

    # Fast GPU Top-6 nearest DIFFERENT training neighbors for every training molecule!
    tr_nn = np.zeros((n_tr, 6), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, n_tr, 2048):
            e = min(n_tr, s + 2048)
            sim = torch.matmul(tr_mg[s:e].float(), tr_mg.float().T)
            sim[torch.arange(e - s, device=device), torch.arange(s, e, device=device)] = -1e4
            tr_nn[s:e] = torch.topk(sim, k=6, dim=1).indices.cpu().numpy()
    print(f"  Built 6 nearest training analogs for all {n_tr:,} train mols in {time.time()-t_nn:.1f}s (0% test leak!)")
    del fp_u8, topo_u8

    # Tokenizer & pre-encoded SMILES
    tok = SmilesTokenizer()
    tok.fit(smiles_arr[tr_idx].tolist(), min_freq=5)
    max_len = 88
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    tr_len = np.zeros(n_tr, dtype=np.int32)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids
        tr_len[i] = len(ids)

    # Validation pairs (2000 val mols paired with their nearest TRAIN neighbor!)
    va_sub = va_idx[:2000]
    va_pmz, va_pft, va_pmk = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)
    va_seed_tr_loc = np.zeros(len(va_sub), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, len(va_sub), 512):
            e = min(len(va_sub), s + 512)
            gi = va_sub[s:e]
            obs = csr_to_dense_batch(indptr, mz, intensity, gi)
            dspec = torch.from_numpy(obs / np.maximum(obs.max(1, keepdims=True), 1e-6)).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                sg, _, _ = inv_model.spec_enc(torch.from_numpy(va_pmz[gi]).to(device), torch.from_numpy(va_pft[gi]).to(device), torch.from_numpy(va_pmk[gi]).to(device), dspec)
            va_seed_tr_loc[s:e] = torch.matmul(sg.float(), tr_mg.float().T).argmax(dim=1).cpu().numpy()

    va_tgt_tok = np.zeros((len(va_sub), max_len), dtype=np.int16)
    for i, gi in enumerate(va_sub):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        va_tgt_tok[i, : len(ids)] = ids

    # ==================== [2/4] Train RAG-Mol-Editor Transformer ====================
    model = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [2/4] Training RAG-Mol-Editor ({n_params/1e6:.2f}M params, {args.epochs} ep, bs={args.batch_size}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    steps_per_ep = (n_tr + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.06, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(42)
    best_vl = float("inf")
    editor_path = out_dir / "rag_mol_editor_best.pt"

    if editor_path.exists():
        print(f"  Found existing editor checkpoint {editor_path} — skipping training!")
    else:
        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            order = np.argsort(tr_len + rng.uniform(0, 6, size=n_tr))
            batches = [order[s : s + args.batch_size] for s in range(0, n_tr, args.batch_size)]
            rng.shuffle(batches)
            tr_l_sum = 0.0

            for loc in batches:
                # Sample one of Top-6 nearest training neighbors as G_seed (varying edit distance!)
                nn_col = rng.integers(0, 6, size=len(loc))
                seed_loc = tr_nn[loc, nn_col]

                tgt_gi = tr_idx[loc]
                seed_gi = tr_idx[seed_loc]

                L_t = int(tr_len[loc].max())
                L_s = int(tr_len[seed_loc].max())
                tgt_seq = torch.from_numpy(tr_tok[loc, :L_t]).long().to(device, non_blocking=True)
                seed_seq = torch.from_numpy(tr_tok[seed_loc, :L_s]).long().to(device, non_blocking=True)

                obs_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, tgt_gi)).to(device, non_blocking=True)
                seed_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device, non_blocking=True)
                m_o = torch.from_numpy(mol_m0[tgt_gi]).to(device, non_blocking=True)
                m_s = torch.from_numpy(mol_m0[seed_gi]).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(seed_seq, obs_d, seed_d, m_o, m_s, tgt_seq[:, :-1])
                    loss = F.cross_entropy(logits.reshape(-1, len(tok)), tgt_seq[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.02)

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()
                sched.step()
                tr_l_sum += float(loss.item())

            model.eval()
            vl_sum, vb = 0.0, 0
            with torch.no_grad():
                for s in range(0, len(va_sub), 256):
                    e = min(len(va_sub), s + 256)
                    t_gi = va_sub[s:e]
                    s_loc = va_seed_tr_loc[s:e]
                    s_gi = tr_idx[s_loc]
                    t_seq = torch.from_numpy(va_tgt_tok[s:e]).long().to(device)
                    s_seq = torch.from_numpy(tr_tok[s_loc]).long().to(device)
                    obs_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, t_gi)).to(device)
                    seed_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, s_gi)).to(device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits = model(s_seq, obs_d, seed_d, torch.from_numpy(mol_m0[t_gi]).to(device), torch.from_numpy(mol_m0[s_gi]).to(device), t_seq[:, :-1])
                        vl_sum += float(F.cross_entropy(logits.reshape(-1, len(tok)), t_seq[:, 1:].reshape(-1), ignore_index=0).item())
                    vb += 1
            vl = vl_sum / vb
            mark = ""
            if vl < best_vl:
                best_vl = vl
                torch.save({"state_dict": model.state_dict(), "vocab": tok.itos}, editor_path)
                mark = "*"
            print(f"  Editor Ep {ep:2d}/{args.epochs} | tr_loss={tr_l_sum/len(batches):.4f} | val_loss={vl:.4f} | {time.time()-t_ep:.1f}s {mark}")

    # ==================== [3/4] PubChem-Free 2-Round Iterative Refinement Evaluation ====================
    print("\n=== [3/4] Evaluating PubChem-Free RAG-Mol-Editor + Dual-Oracle 2-Round Refinement ===")
    ckpt = torch.load(editor_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    srmgt = SRMGTVerifier().to(device)
    srmgt.load_state_dict(torch.load(args.srmgt_ckpt, map_location=device, weights_only=True))
    srmgt.eval()
    for p in srmgt.parameters():
        p.requires_grad_(False)
    oracle = DualOracleScorer(srmgt, inv_model, device, amp_dtype)

    def run_pubchem_free_denovo_single(obs_dense_1d: np.ndarray, q_pmz_1: np.ndarray, q_pft_1: np.ndarray, q_pmk_1: np.ndarray, true_smi: Optional[str] = None):
        # 1. Encode query spectrum with Peak2Graph-LI v3
        obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            q_sg, q_st, q_aux = inv_model.spec_enc(
                torch.from_numpy(q_pmz_1[None]).to(device),
                torch.from_numpy(q_pft_1[None]).to(device),
                torch.from_numpy(q_pmk_1[None]).to(device),
                torch.from_numpy(obs_norm[None]).to(device),
            )
            # Retrieve Top-4 closest TRAIN-ONLY NIST17 analogs (0% test leak!)
            top_tr_loc = torch.topk(torch.matmul(q_sg.float(), tr_mg.float().T).squeeze(0), k=4).indices.cpu().numpy()
        q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
        aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
        est_mw = estimate_mw_from_dense(obs_dense_1d, aux_mw)

        # Round 1: Neural Editing from Top-4 Train-Only Seeds (1 greedy + 12 sampled per seed = 52 edits)
        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_dense_1d[None], 4, axis=0)).to(device)
        s_den = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device)
        m_o_t = torch.full((4,), est_mw, dtype=torch.float32, device=device)
        m_s_t = torch.from_numpy(mol_m0[seed_gi]).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            r1_g = model.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=True, n_samples=1)
            r1_s = model.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=False, temperature=0.80, top_p=0.92, n_samples=12)

        uniq: Dict[str, str] = {}
        for arr in (r1_g.cpu().numpy(), r1_s.cpu().numpy()):
            for row in arr:
                sm = tok.decode(row.tolist())
                m = Chem.MolFromSmiles(sm)
                if m is not None and m.GetNumAtoms() > 0:
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik not in uniq:
                        uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        cands_r1 = list(uniq.values())
        if not cands_r1:
            return None, [], est_mw
        dual_r1, fwd_r1, inv_r1, pspec_r1 = oracle.score_candidates_for_query(cands_r1, obs_dense_1d, q_sg_np, q_st_np)

        # Round 2: Iterative Self-Refinement! Feed Top-3 generated structures + SR-MGT predicted spectra BACK into Editor!
        top3_r1 = np.argsort(-dual_r1)[: min(3, len(cands_r1))]
        r2_seed_smis = [cands_r1[k] for k in top3_r1 if pspec_r1[k] is not None]
        if r2_seed_smis:
            r2_tok = np.zeros((len(r2_seed_smis), max_len), dtype=np.int16)
            r2_ms = np.zeros(len(r2_seed_smis), dtype=np.float32)
            r2_sden = np.zeros((len(r2_seed_smis), 1000), dtype=np.float32)
            for ri_i, k_idx in enumerate(top3_r1[: len(r2_seed_smis)]):
                ids = tok.encode(cands_r1[k_idx], max_len=max_len)
                r2_tok[ri_i, : len(ids)] = ids
                r2_ms[ri_i] = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(cands_r1[k_idx])))
                r2_sden[ri_i] = pspec_r1[k_idx]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                r2_s = model.sample_edits(
                    torch.from_numpy(r2_tok).long().to(device),
                    torch.from_numpy(np.repeat(obs_dense_1d[None], len(r2_seed_smis), axis=0)).to(device),
                    torch.from_numpy(r2_sden).to(device),
                    torch.full((len(r2_seed_smis),), est_mw, dtype=torch.float32, device=device),
                    torch.from_numpy(r2_ms).to(device),
                    greedy=False, temperature=0.75, top_p=0.90, n_samples=10,
                )
            for row in r2_s.cpu().numpy():
                sm = tok.decode(row.tolist())
                m = Chem.MolFromSmiles(sm)
                if m is not None and m.GetNumAtoms() > 0:
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik not in uniq:
                        uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        cands_all = list(uniq.values())
        dual_all, fwd_all, inv_all, _ = oracle.score_candidates_for_query(cands_all, obs_dense_1d, q_sg_np, q_st_np)
        order = np.argsort(-dual_all)
        ranked = [(cands_all[k], float(dual_all[k]), float(fwd_all[k]), float(inv_all[k])) for k in order[:5]]
        return cands_all[order[0]], ranked, est_mw

    # Benchmark A: Exact same 400 independent unseen test molecules as Spec2Mol-GRPO!
    t_ev = time.time()
    exact_hits = form_hits = valid_hits = 0
    tan_list = []
    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        best_smi, _ranked, _emw = run_pubchem_free_denovo_single(obs, va_pmz[gi], va_pft[gi], va_pmk[gi])
        true_mol = Chem.MolFromSmiles(smiles_arr[gi])
        true_ik = Chem.MolToInchiKey(true_mol)[:14]
        true_form = rdMolDescriptors.CalcMolFormula(true_mol)
        true_mac = MACCSkeys.GenMACCSKeys(true_mol)
        if best_smi is not None:
            m = Chem.MolFromSmiles(best_smi)
            valid_hits += 1
            if Chem.MolToInchiKey(m)[:14] == true_ik:
                exact_hits += 1
            if rdMolDescriptors.CalcMolFormula(m) == true_form:
                form_hits += 1
            tan_list.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(m)))
        else:
            tan_list.append(0.0)
        if (qi + 1) % 100 == 0:
            print(f"  Eval {qi+1}/{len(te_eval)}: Exact@1={exact_hits/(qi+1)*100:.2f}% | Formula@1={form_hits/(qi+1)*100:.2f}% | MACCS={np.mean(tan_list):.4f} | {time.time()-t_ev:.0f}s")

    n_ev = len(te_eval)
    res_400 = {
        "n": n_ev,
        "valid": valid_hits / n_ev,
        "exact_top1": exact_hits / n_ev,
        "formula_top1": form_hits / n_ev,
        "maccs_tan1": float(np.mean(tan_list)),
    }
    print(f"\n=== [Benchmark A] PubChem-Free RAG-Mol-Editor + Dual-Oracle (n={n_ev} Unseen Test) ===")
    print(f"  Valid={res_400['valid']*100:.1f}% | Exact@1={res_400['exact_top1']*100:.2f}% | Formula@1={res_400['formula_top1']*100:.2f}% | MACCS-Tan={res_400['maccs_tan1']:.4f}")

    # Benchmark B: Real Unseen Shimadzu GC-MS Cannabinoids (d9-THCO & HHCH) — 100% PUBCHEM-FREE!
    SPEC1_PEAKS = [
        (39.00, 3.57), (41.00, 20.90), (42.05, 4.01), (43.00, 71.18), (44.00, 1.93), (53.05, 3.89), (55.05, 8.36),
        (65.05, 2.98), (67.05, 6.14), (69.10, 7.98), (77.05, 7.08), (79.10, 6.05), (81.10, 10.72), (91.05, 11.30),
        (93.05, 4.18), (95.10, 6.99), (105.10, 7.38), (107.10, 4.99), (109.10, 2.72), (115.05, 6.81), (119.10, 4.36),
        (121.10, 3.09), (128.10, 6.40), (129.10, 4.80), (131.10, 3.35), (133.10, 3.65), (141.10, 4.44), (145.10, 3.19),
        (147.10, 4.49), (153.10, 3.34), (161.10, 3.31), (165.10, 5.39), (173.10, 3.32), (174.10, 6.46), (175.10, 4.54),
        (187.10, 3.74), (193.10, 4.07), (201.10, 5.74), (213.05, 3.36), (217.10, 2.66), (228.15, 2.45), (231.15, 17.91),
        (232.15, 3.21), (243.15, 13.49), (244.15, 2.94), (257.15, 3.15), (258.20, 4.32), (271.20, 10.40), (272.20, 2.45),
        (285.20, 5.57), (296.25, 2.83), (297.25, 100.00), (298.25, 22.09), (299.25, 20.35), (300.20, 4.13), (313.25, 28.78),
        (314.25, 11.29), (315.25, 2.00), (341.25, 1.71), (356.25, 5.72), (357.25, 1.40),
    ]
    SPEC2_PEAKS = [
        (29.10, 19.08), (39.10, 5.09), (41.10, 40.44), (42.15, 3.79), (43.10, 55.32), (53.10, 5.70), (55.10, 26.32),
        (57.10, 6.21), (65.05, 3.74), (67.10, 12.42), (69.10, 21.81), (77.10, 9.44), (79.10, 10.50), (81.10, 20.27),
        (83.10, 3.64), (91.10, 13.55), (93.10, 11.70), (95.10, 10.77), (105.10, 5.44), (107.10, 14.04), (108.10, 4.22),
        (109.10, 15.01), (115.10, 6.14), (121.15, 19.54), (122.15, 5.10), (123.10, 25.67), (124.10, 9.67), (131.10, 4.56),
        (133.10, 4.53), (135.15, 6.63), (136.10, 29.97), (137.15, 13.87), (145.10, 4.51), (147.10, 9.66), (149.10, 13.53),
        (150.10, 10.28), (160.10, 5.73), (161.10, 10.08), (163.10, 7.93), (173.10, 5.32), (174.10, 7.80), (175.10, 7.30),
        (177.15, 4.10), (178.10, 4.00), (187.10, 4.68), (191.20, 8.74), (203.10, 5.49), (207.10, 60.07), (208.10, 9.13),
        (221.15, 5.59), (231.15, 6.47), (245.15, 22.31), (246.15, 4.58), (247.20, 16.54), (259.25, 10.39), (260.20, 100.00),
        (261.20, 20.74), (273.20, 12.64), (274.25, 7.83), (287.25, 83.59), (288.25, 29.32), (289.25, 4.72), (315.30, 6.59),
        (330.30, 62.95), (331.25, 14.69), (332.25, 1.97),
    ]
    real_cases = [
        ("delta9-THCO (C23H32O3, MW 356)", SPEC1_PEAKS, "CCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)OC(=O)C"),
        ("HHCH (C22H34O2, MW 330)", SPEC2_PEAKS, "CCCCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)O"),
    ]
    real_results = []
    print("\n=== [Benchmark B] 100% PubChem-Free De Novo on Real Unseen Cannabinoids ===")
    for cname, plist, tsmi in real_cases:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        nz = np.where(obs > 0)[0]
        p_ind = np.array([0, len(nz)], dtype=np.int64)
        pmz_r, pft_r, pmk_r = extract_hybrid_peak_tensors(p_ind, (nz + 1).astype(np.int32), obs[nz], max_peaks=80, top_int=48)
        best_smi, ranked, est_mw = run_pubchem_free_denovo_single(obs, pmz_r[0], pft_r[0], pmk_r[0])

        tmol = Chem.MolFromSmiles(tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)
        print(f"\n  Target: {cname} (Est MW={est_mw:.0f})")
        top_list = []
        for rk, (sm, dsc, fsc, isc) in enumerate(ranked, 1):
            m = Chem.MolFromSmiles(sm)
            ik = Chem.MolToInchiKey(m)[:14]
            mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(m))
            etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(m))
            form = rdMolDescriptors.CalcMolFormula(m)
            ex = (ik == tik)
            print(f"    #{rk}: Dual={dsc:.4f} (Fwd={fsc:.4f}, Inv={isc:.4f}) | {form:10s} | MACCS={mtan:.3f} | ECFP4={etan:.3f} | {'EXACT MATCH!' if ex else ''}")
            print(f"         SMILES: {sm}")
            top_list.append({"rank": rk, "smiles": sm, "formula": form, "dual": dsc, "fwd": fsc, "inv": isc, "maccs_tan": mtan, "ecfp4_tan": etan, "exact": ex})
        real_results.append({"target": cname, "top5": top_list})

    summary = {
        "n_params": int(n_params),
        "epochs": args.epochs,
        "benchmark_a_unseen400": res_400,
        "benchmark_b_real_cannabinoids_pubchem_free": real_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "rag_mol_editor_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
