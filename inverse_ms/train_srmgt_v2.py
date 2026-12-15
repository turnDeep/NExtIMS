"""
Single Forward Model v2 — SR-MGT v2 (Full-Scale Graphormer + Subgraph Mass-Routing + Anti-Overfitting)
100% standalone script (runs seamlessly on Colab T4/L4/A100/G4 and local GPU).

Upgrades over local 4GB-constrained SR-MGT v1 (Test 5k 0.8659 / Full Test 0.8669 / Double-Unseen 0.8707):
  1. Full-Scale Graphormer Backbone:
     - 4 Graph Transformer layers, graph_dim=256, 8 attention heads (vs 2L/192/6h in v1)
     - On-the-fly exact Shortest-Path Distance Attention Bias (dist 0..9 computed via batched GPU adjacency powers)
       + Bond-Type Attention Bias (0..8)
  2. Expanded Motif Backbone + Substructure Bit-Masking:
     - motif_dim=1536, 5 SwiGLU blocks (vs 1280/4B in v1)
     - Motif Substructure Bit-Masking (p=0.15) during training to close train/val gap and force
       the Graph + Physics Subgraph Mass-Routing branch to carry stronger physical load
  3. Physics-Constrained Subgraph Mass-Routing Head (1-bond acyclic + 2-bond ring cleavages,
     Stevenson's-Rule charge competition, 7-bin dH rearrangement, per-fragment exact analytical isotope envelope)
     + Bidirectional Residual Rearrangement Head + Exact Molecular Mass Mask
  4. Same-Formula Hard-Isomer Length-Bucketed Batching + Warmup-Corrected Long-Horizon EMA (0.996)
     evaluating BOTH live and EMA every epoch (42 epochs).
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
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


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


def compute_metrics_batch(pred: torch.Tensor, target: torch.Tensor):
    eps = 1e-8
    pn = pred / (torch.norm(pred, dim=-1, keepdim=True) + eps)
    tn = target / (torch.norm(target, dim=-1, keepdim=True) + eps)
    cos_sum = float((pn * tn).sum(dim=-1).sum().item())

    r5 = r10 = r20 = 0.0
    p_np = pred.detach().cpu().numpy()
    t_np = target.detach().cpu().numpy()
    for i in range(len(p_np)):
        ti = t_np[i]
        pi = p_np[i]
        nz = int(np.sum(ti > 0))
        if nz == 0:
            continue
        for k, acc_name in ((5, 5), (10, 10), (20, 20)):
            kk = min(k, nz)
            t_top = set(np.argpartition(ti, -kk)[-kk:].tolist())
            p_top = set(np.argpartition(pi, -kk)[-kk:].tolist())
            rec = len(t_top & p_top) / kk
            if acc_name == 5:
                r5 += rec
            elif acc_name == 10:
                r10 += rec
            else:
                r20 += rec
    return cos_sum, r5, r10, r20


def compute_shortest_path_dist(adj_bin: torch.Tensor, max_dist: int = 8) -> torch.Tensor:
    """
    Fast GPU batched shortest-path distance matrix up to max_dist (0=self, 1..max_dist, max_dist+1=far/unreach).
    adj_bin: (B, N, N) float (0/1)
    """
    B, N, _ = adj_bin.shape
    device = adj_bin.device
    eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
    dist = torch.full((B, N, N), max_dist + 1, device=device, dtype=torch.long)
    dist = dist.masked_fill(eye, 0)
    reach = eye.clone()
    adj_bool = adj_bin > 0.5
    cur = adj_bool
    for d in range(1, max_dist + 1):
        new_reach = cur & (~reach)
        dist = dist.masked_fill(new_reach, d)
        reach = reach | new_reach
        if d < max_dist:
            cur = torch.bmm(cur.float(), adj_bin) > 0.5
    return dist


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


class GraphormerLayerV2(nn.Module):
    """Global Graph Transformer with Shortest-Path Distance Bias + Bond-Type Edge Bias."""

    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.12):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.edge_bias = nn.Embedding(9, n_heads)
        self.dist_bias = nn.Embedding(10, n_heads)  # 0..8 + 9(far)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, adj_code: torch.Tensor, dist_mat: torch.Tensor, atom_mask: torch.Tensor):
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        bias = (self.edge_bias(adj_code) + self.dist_bias(dist_mat)).permute(0, 3, 1, 2)
        scores = (scores + bias).masked_fill((~atom_mask).unsqueeze(1).unsqueeze(2), -1e4)
        attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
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


class SRMGTForwardV2(nn.Module):
    def __init__(
        self,
        fp_dim: int = 10430,
        motif_dim: int = 1536,
        motif_blocks: int = 5,
        graph_dim: int = 256,
        graph_layers: int = 4,
        n_heads: int = 8,
        n_motif_tokens: int = 8,
        spec_dim: int = 1000,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.spec_dim = spec_dim
        self.graph_dim = graph_dim
        self.n_motif_tokens = n_motif_tokens

        # 1. Atom & Local Edge-MPNN + Full 4L Graphormer
        self.z_emb = nn.Embedding(16, 48)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.atom_cont_proj = nn.Linear(11, 48)
        self.atom_in = nn.Sequential(nn.Linear(128, graph_dim), nn.LayerNorm(graph_dim), nn.SiLU())

        self.bond_hist_proj = nn.Linear(9, graph_dim)
        self.mpnn_msg = nn.ModuleList([nn.Linear(graph_dim, graph_dim) for _ in range(2)])
        self.mpnn_upd = nn.ModuleList([nn.Sequential(nn.LayerNorm(graph_dim * 2), nn.Linear(graph_dim * 2, graph_dim), nn.SiLU()) for _ in range(2)])
        self.gt_layers = nn.ModuleList([GraphormerLayerV2(graph_dim, n_heads=n_heads, dropout=0.12) for _ in range(graph_layers)])

        # 2. Expanded Multi-Scale Motif Backbone (5B SwiGLU, H=1536)
        self.fp_in = nn.Sequential(
            nn.Dropout(0.16),
            nn.Linear(fp_dim, motif_dim),
            nn.LayerNorm(motif_dim),
            nn.SiLU(),
        )
        self.motif_blocks = nn.ModuleList([SwiGLUBlock(motif_dim, 1.5, dropout) for _ in range(motif_blocks)])
        self.motif_to_tokens = nn.Linear(motif_dim, n_motif_tokens * graph_dim)

        # 3. Bidirectional Atom <-> Motif Cross-Attention
        self.atom_from_motif = CrossAttnBlock(graph_dim, n_heads=n_heads, dropout=0.12)
        self.motif_from_atom = CrossAttnBlock(graph_dim, n_heads=n_heads, dropout=0.12)

        # 4. Physics-Constrained Subgraph Mass-Routing Head
        self.cut_type_emb = nn.Embedding(2, 16)
        self.cut_bond_emb = nn.Embedding(9, 16)
        self.global_to_g = nn.Linear(motif_dim + graph_dim * 2, graph_dim)
        self.cleave_head = nn.Sequential(
            nn.Linear(graph_dim * 4 + 32, graph_dim),
            nn.LayerNorm(graph_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(graph_dim, 1),
        )
        self.charge_pot = nn.Sequential(
            nn.Linear(graph_dim * 2, graph_dim // 2),
            nn.SiLU(),
            nn.Linear(graph_dim // 2, 1),
        )
        self.dh_head = nn.Sequential(
            nn.Linear(graph_dim * 2 + 32, graph_dim // 2),
            nn.SiLU(),
            nn.Linear(graph_dim // 2, 7),
        )
        self.route_scale = nn.Parameter(torch.tensor(0.5))

        # 5. Bidirectional Residual Rearrangement Head
        fused_dim = motif_dim + graph_dim * 2 + n_motif_tokens * graph_dim
        self.fused_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, motif_dim),
            nn.SiLU(),
            nn.Dropout(0.16),
        )
        self.head_direct = nn.Linear(motif_dim, spec_dim)
        self.head_nl = nn.Linear(motif_dim, spec_dim)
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

        z_idx = atom_feat[..., 0].long().clamp(0, 15)
        hyb_idx = atom_feat[..., 4].long().clamp(0, 7)
        ring_idx = atom_feat[..., 7].long().clamp(0, 15)
        cont = torch.stack(
            [
                atom_feat[..., 1].float() / 4.0,
                (atom_feat[..., 2].float() - 2.0),
                atom_feat[..., 3].float() / 4.0,
                atom_feat[..., 5].float(),
                atom_feat[..., 6].float(),
                atom_feat[..., 8].float() / 100.0,
                atom_feat[..., 9].float() / 40.0,
                atom_feat[..., 10].float() / 6.0,
                atom_feat[..., 11].float(),
                atom_feat[..., 12].float(),
                (atom_feat[..., 13].float() > 0).float(),
            ],
            dim=-1,
        )
        ha = self.atom_in(torch.cat([self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx), self.atom_cont_proj(cont)], dim=-1))
        ha = ha * atom_mask.unsqueeze(-1).to(ha.dtype)

        adj_bin = (adj_code > 0).to(ha.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        bond_hist = F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(ha.dtype)
        bond_hist = (bond_hist * atom_mask[:, None, :, None].to(ha.dtype)).sum(dim=2)
        bond_ctx = self.bond_hist_proj(bond_hist)
        for l_idx in range(2):
            nbr = (torch.bmm(adj_bin, self.mpnn_msg[l_idx](ha)) + bond_ctx) / deg
            ha = ha + self.mpnn_upd[l_idx](torch.cat([ha, nbr], dim=-1))
            ha = ha * atom_mask.unsqueeze(-1).to(ha.dtype)

        # On-the-fly exact shortest-path distance matrix on GPU
        with torch.no_grad():
            dist_mat = compute_shortest_path_dist(adj_bin.float(), max_dist=8)

        for layer in self.gt_layers:
            ha = layer(ha, adj_code, dist_mat, atom_mask)

        ha = self.atom_from_motif(ha, t_motif) * atom_mask.unsqueeze(-1).to(ha.dtype)
        t_motif = self.motif_from_atom(t_motif, ha, kv_valid_mask=atom_mask)

        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(ha.dtype)
        h_mean = ha.sum(dim=1) / denom
        h_max = ha.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_g_ctx = self.global_to_g(torch.cat([hm, h_mean, h_max], dim=-1))

        # Physics-Constrained Subgraph Mass-Routing Head (FP32 for exact scatter)
        with torch.amp.autocast("cuda", enabled=False):
            ha32 = ha.float()
            hg32 = h_g_ctx.float()
            B_, K, _ = frag_mask.shape
            m_f = frag_mask.float()
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            h_f = torch.bmm(m_f, ha32) / m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_c = torch.bmm(m_c, ha32) / m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)

            u_idx = frag_meta[..., 0].long().clamp(0, N - 1)
            v_idx = frag_meta[..., 1].long().clamp(0, N - 1)
            h_u = torch.gather(ha32, 1, u_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            h_v = torch.gather(ha32, 1, v_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            c_emb = torch.cat(
                [self.cut_type_emb(frag_meta[..., 2].long().clamp(0, 1)), self.cut_bond_emb(frag_meta[..., 3].long().clamp(0, 8))],
                dim=-1,
            )
            hg_exp = hg32.unsqueeze(1).expand(-1, K, -1)

            pi_k = F.softplus(self.cleave_head(torch.cat([h_f + h_c, torch.abs(h_f - h_c), h_u + h_v, hg_exp, c_emb], dim=-1)).squeeze(-1))
            pi_k = pi_k * frag_valid.float()

            phi_f = self.charge_pot(torch.cat([h_f, hg_exp], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp], dim=-1)).squeeze(-1)
            p_f = torch.sigmoid(phi_f - phi_c)
            p_c = 1.0 - p_f

            dh_f = F.softmax(self.dh_head(torch.cat([h_f, hg_exp, c_emb], dim=-1)), dim=-1)
            dh_c = F.softmax(self.dh_head(torch.cat([h_c, hg_exp, c_emb], dim=-1)), dim=-1)

            iso_g = atom_feat[..., 13].long()
            iso_oh = F.one_hot(iso_g.clamp(0, 5), num_classes=6)[..., 1:6].float()
            cnt_f = torch.bmm(m_f, iso_oh)
            cnt_c = torch.bmm(m_c, iso_oh)

            def _iso_env(cnt):
                r1 = 0.0108 * cnt[..., 0] + 0.008 * cnt[..., 3] + 0.049 * cnt[..., 4]
                r2 = 0.5 * r1 * r1 + 0.320 * cnt[..., 1] + 0.973 * cnt[..., 2] + 0.044 * cnt[..., 3] + 0.033 * cnt[..., 4]
                env = torch.stack([torch.ones_like(r1), r1, r2], dim=-1)
                return env / env.sum(dim=-1, keepdim=True).clamp(min=1e-6)

            env_f, env_c = _iso_env(cnt_f), _iso_env(cnt_c)
            spec_routed = torch.zeros(B_, self.spec_dim + 1, device=device, dtype=torch.float32)

            def _scatter_side(base_mass, inten_k, dh_prob, iso_prob):
                w21 = (inten_k.unsqueeze(-1).unsqueeze(-1) * dh_prob.unsqueeze(-1) * iso_prob.unsqueeze(-2)).reshape(B_, K * 21)
                shifts21 = (self.dh_offsets.unsqueeze(-1) + self.iso_shifts.unsqueeze(0)).reshape(1, 1, 21)
                mz21 = (base_mass.unsqueeze(-1) + shifts21).reshape(B_, K * 21)
                valid_mz = (mz21 >= 12) & (mz21 <= self.spec_dim)
                idx = mz21.clamp(1, self.spec_dim) - 1
                idx = torch.where(valid_mz, idx, torch.full_like(idx, self.spec_dim))
                spec_routed.scatter_add_(1, idx, torch.where(valid_mz, w21, torch.zeros_like(w21)))

            _scatter_side(frag_m1, pi_k * p_f, dh_f, env_f)
            _scatter_side(frag_m2, pi_k * p_c, dh_c, env_c)
            spec_routed = spec_routed[:, : self.spec_dim]

        h_fused = self.fused_proj(torch.cat([hm, h_mean, h_max, t_motif.reshape(B, -1)], dim=-1))
        d_raw = F.softplus(self.head_direct(h_fused))
        nl_raw = F.softplus(self.head_nl(h_fused))

        mw_int = torch.round(mol_m0).long().clamp(1, self.spec_dim)
        nl_idx = mw_int.unsqueeze(1) - torch.arange(1, self.spec_dim + 1, device=device).unsqueeze(0)
        valid_nl = (nl_idx >= 0) & (nl_idx < self.spec_dim)
        nl_mapped = torch.gather(nl_raw, 1, nl_idx.clamp(0, self.spec_dim - 1)) * valid_nl.to(nl_raw.dtype)

        g_nl = self.nl_gate(h_fused)
        spec_res = (1.0 - g_nl) * d_raw + g_nl * nl_mapped
        spec = spec_res.float() + F.softplus(self.route_scale).float() * spec_routed
        phys_mask = (self.mz_grid.unsqueeze(0) >= 12.0) & (self.mz_grid.unsqueeze(0) <= (mol_m0.unsqueeze(1) + 4.5))
        return spec * phys_mask.float()


class SRMGTDataStoreV2:
    def __init__(self, cache_dir: Path, cfp_dir: Path, ram_load: bool = True):
        self.mol_m0 = np.load(cache_dir / "mol_m0.npy")
        self.node_ptr = np.load(cache_dir / "node_ptr.npy")
        self.nodes = np.load(cache_dir / "nodes.npy")
        self.edge_ptr = np.load(cache_dir / "edge_ptr.npy")
        self.edges_u = np.load(cache_dir / "edges_u.npy")
        self.edges_v = np.load(cache_dir / "edges_v.npy")
        self.edges_c = np.load(cache_dir / "edges_c.npy")
        self.frag_ptr = np.load(cache_dir / "frag_ptr.npy")
        self.frag_mask = np.load(cache_dir / "frag_mask.npy")
        self.frag_mass = np.load(cache_dir / "frag_mass.npy")
        self.comp_mass = np.load(cache_dir / "comp_mass.npy")
        self.frag_meta = np.load(cache_dir / "frag_meta.npy")

        mm = None if ram_load else "r"
        self.fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
        self.topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
        self.desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
        self.bit_shifts = np.arange(64, dtype=np.uint64)

    def make_batch(self, mol_ids: np.ndarray, device: torch.device, bit_mask_p: float = 0.0):
        B = len(mol_ids)
        n_counts = (self.node_ptr[mol_ids + 1] - self.node_ptr[mol_ids]).astype(np.int32)
        f_counts = (self.frag_ptr[mol_ids + 1] - self.frag_ptr[mol_ids]).astype(np.int32)
        N_max = max(1, int(n_counts.max()))
        K_max = max(1, int(f_counts.max()))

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
            ln = ne - ns
            if ln > 0:
                atom_feat[bi, :ln] = self.nodes[ns:ne]
                atom_mask[bi, :ln] = True
            es, ee = int(self.edge_ptr[mid]), int(self.edge_ptr[mid + 1])
            if ee > es:
                adj_code[bi, self.edges_u[es:ee], self.edges_v[es:ee]] = self.edges_c[es:ee]
            fs, fe = int(self.frag_ptr[mid]), int(self.frag_ptr[mid + 1])
            lf = fe - fs
            if lf > 0:
                frag_mask_u64[bi, :lf] = self.frag_mask[fs:fe]
                frag_valid[bi, :lf] = True
                frag_m1[bi, :lf] = self.frag_mass[fs:fe]
                frag_m2[bi, :lf] = self.comp_mass[fs:fe]
                frag_meta[bi, :lf] = self.frag_meta[fs:fe]

        f_mask_bin = ((frag_mask_u64[..., None] >> self.bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)

        fp1 = torch.from_numpy(np.array(self.fp_u8[mol_ids])).to(device, non_blocking=True)
        fp2 = torch.from_numpy(np.array(self.topo_u8[mol_ids])).to(device, non_blocking=True)
        fp_log = torch.cat([torch.log1p(fp1.float()), torch.log1p(fp2.float())], dim=1)
        if bit_mask_p > 0.0:
            keep = (torch.rand_like(fp_log) > bit_mask_p).float()
            fp_log = fp_log * keep * (1.0 / (1.0 - bit_mask_p))
        desc = torch.from_numpy(self.desc_f32[mol_ids]).to(device, non_blocking=True)
        fp_x = torch.cat([fp_log, desc], dim=1)

        return (
            fp_x,
            torch.from_numpy(atom_feat).to(device, non_blocking=True),
            torch.from_numpy(adj_code).long().to(device, non_blocking=True),
            torch.from_numpy(atom_mask).to(device, non_blocking=True),
            torch.from_numpy(f_mask_bin).to(device, non_blocking=True),
            torch.from_numpy(frag_valid).to(device, non_blocking=True),
            torch.from_numpy(frag_m1).long().to(device, non_blocking=True),
            torch.from_numpy(frag_m2).long().to(device, non_blocking=True),
            torch.from_numpy(frag_meta).to(device, non_blocking=True),
            torch.from_numpy(self.mol_m0[mol_ids].astype(np.float32)).to(device, non_blocking=True),
        )


def srmgt_v2_loss(pred: torch.Tensor, target: torch.Tensor, mz_sqrt: torch.Tensor, same_formula_mask: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    pn = pred / (torch.norm(pred, dim=-1, keepdim=True) + eps)
    tn = target / (torch.norm(target, dim=-1, keepdim=True) + eps)
    raw_cos = (pn * tn).sum(dim=-1).mean()

    ps = torch.sqrt(pred.clamp(min=0.0) + 1e-8) * mz_sqrt.unsqueeze(0)
    ts = torch.sqrt(target.clamp(min=0.0) + 1e-8) * mz_sqrt.unsqueeze(0)
    psn = ps / (torch.norm(ps, dim=-1, keepdim=True) + eps)
    tsn = ts / (torch.norm(ts, dim=-1, keepdim=True) + eps)
    ss_cos = (psn * tsn).sum(dim=-1).mean()

    pl = torch.log1p(pred.clamp(min=0.0) * 100.0)
    tl = torch.log1p(target.clamp(min=0.0) * 100.0)
    pln = pl / (torch.norm(pl, dim=-1, keepdim=True) + eps)
    tln = tl / (torch.norm(tl, dim=-1, keepdim=True) + eps)
    log_cos = (pln * tln).sum(dim=-1).mean()

    # In-batch spectral contrastive loss with extra emphasis on same-formula isomers
    sim_mat = (0.5 * torch.matmul(pn, tn.T) + 0.5 * torch.matmul(pln, tln.T)) * 14.0
    sim_mat = sim_mat + same_formula_mask.float() * 0.4
    labels = torch.arange(pred.size(0), device=pred.device)
    contrast_loss = F.cross_entropy(sim_mat, labels)

    return 0.52 * (1.0 - raw_cos) + 0.22 * (1.0 - ss_cos) + 0.26 * (1.0 - log_cos) + 0.020 * contrast_loss


@torch.no_grad()
def evaluate_srmgt_v2(model, store: SRMGTDataStoreV2, indices: np.ndarray, indptr, mz, intensity, device, amp_dtype, batch_size=256):
    model.eval()
    tot_c = tot_r5 = tot_r10 = tot_r20 = 0.0
    n = len(indices)
    for s in range(0, n, batch_size):
        b_idx = indices[s : s + batch_size]
        inputs = store.make_batch(b_idx, device, bit_mask_p=0.0)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred = model(*inputs)
        yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, b_idx)).to(device)
        c, r5, r10, r20 = compute_metrics_batch(pred.float(), yt)
        tot_c += c; tot_r5 += r5; tot_r10 += r10; tot_r20 += r20
    return {"cosine": tot_c / n, "top5": tot_r5 / n, "top10": tot_r10 / n, "top20": tot_r20 / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v2_forward")
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.1e-3)
    parser.add_argument("--bit-mask-p", type=float, default=0.15)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true", help="Use mmap instead of loading 2.5GB FP into RAM (for 12GB Colab T4)")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float16
    use_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)

    root = Path(args.data_root)
    cache_srmgt = root / "cache_srmgt"
    cfp_dir = root / "cache_fwd_countfp"
    spec_dir = root / "cache_full"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    store = SRMGTDataStoreV2(cache_srmgt, cfp_dir, ram_load=(not args.mmap))
    splits = np.load(cfp_dir / "v022_splits.npy")
    meta = pd.read_parquet(spec_dir / "meta.parquet")
    spec = np.load(spec_dir / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    _, f_int_ids = np.unique(meta["formula"].astype(str).values, return_inverse=True)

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

    rng_eval = np.random.default_rng(42)
    va_sub = np.sort(rng_eval.choice(va_idx, size=3000, replace=False))
    te_sub = np.sort(rng_eval.choice(te_idx, size=5000, replace=False))
    inv_splits = meta["split"].values
    du_test_idx = np.where((inv_splits == "test") & (splits == "test"))[0]

    model = SRMGTForwardV2(
        fp_dim=10430, motif_dim=1536, motif_blocks=5, graph_dim=256, graph_layers=4, n_heads=8, n_motif_tokens=8, dropout=0.25
    ).to(device)
    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_decay_target = 0.996
    ema_updates = 0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Training Single Forward Model SR-MGT v2 ({n_params/1e6:.2f}M params, N_tr={len(tr_mol_ids):,}, bs={args.batch_size}, ep={args.epochs}, amp={amp_dtype}, mmap={args.mmap}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    steps_per_ep = (len(tr_mol_ids) + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.07, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    tr_n_atoms = (store.node_ptr[tr_mol_ids + 1] - store.node_ptr[tr_mol_ids]).astype(np.float32)
    tr_f_ids = f_int_ids[tr_mol_ids]

    best_val = 0.0
    best_path = out_dir / "srmgt_v2_best.pt"
    rng = np.random.default_rng(2030)

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        # Length-bucketed + formula-clustered batching (packs same-formula isomers & similar sizes together!)
        sort_key = tr_n_atoms * 1e6 + (tr_f_ids % 99991) + rng.uniform(0.0, 2.5e6, size=len(tr_mol_ids))
        order = np.argsort(sort_key)
        batches = [order[s : s + args.batch_size] for s in range(0, len(order), args.batch_size)]
        rng.shuffle(batches)

        tr_cos_sum = 0.0
        n_seen = 0

        for step_i, p in enumerate(batches, start=1):
            m_ids = tr_mol_ids[p]
            s_ids = tr_spec_ids[p]
            inputs = store.make_batch(m_ids, device, bit_mask_p=args.bit_mask_p)
            yt = torch.from_numpy(csr_to_dense_batch(comb_indptr, comb_mz, comb_int, s_ids)).to(device, non_blocking=True)

            f_b = torch.from_numpy(f_int_ids[m_ids]).to(device, non_blocking=True)
            eye = torch.eye(len(m_ids), dtype=torch.bool, device=device)
            same_f = (f_b.unsqueeze(1) == f_b.unsqueeze(0)) & (~eye)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(*inputs)
            loss = srmgt_v2_loss(pred.float(), yt, mz_sqrt, same_f)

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
                eff_decay = min(ema_decay_target, (1.0 + ema_updates) / (10.0 + ema_updates))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(eff_decay).add_(v.detach().cpu(), alpha=1.0 - eff_decay)

            with torch.no_grad():
                pn = pred.float() / (torch.norm(pred.float(), dim=-1, keepdim=True) + 1e-8)
                tn = yt / (torch.norm(yt, dim=-1, keepdim=True) + 1e-8)
                tr_cos_sum += float((pn * tn).sum(dim=-1).sum().item())
                n_seen += len(m_ids)

            if step_i % 300 == 0:
                print(f"    [Ep {ep:2d} step {step_i:4d}/{steps_per_ep}] running_tr_cos={tr_cos_sum/n_seen:.4f} | {time.time()-t_ep:.0f}s")

        # Evaluate BOTH live and EMA (from Ep 5+), save whichever is higher
        va_live = evaluate_srmgt_v2(model, store, va_sub, indptr, mz, intensity, device, amp_dtype)
        va_ema_cos = 0.0
        if ep >= 5:
            orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            va_ema = evaluate_srmgt_v2(model, store, va_sub, indptr, mz, intensity, device, amp_dtype)
            model.load_state_dict(orig_state)
            va_ema_cos = va_ema["cosine"]
            if va_ema["cosine"] >= va_live["cosine"]:
                va_best = va_ema
                state_to_save = ema_state
            else:
                va_best = va_live
                state_to_save = model.state_dict()
        else:
            va_best = va_live
            state_to_save = model.state_dict()

        mark = ""
        if va_best["cosine"] > best_val:
            best_val = va_best["cosine"]
            torch.save(state_to_save, best_path)
            mark = "*"
        print(
            f"  Ep {ep:2d}/{args.epochs} | tr_cos={tr_cos_sum/n_seen:.4f} | val3k={va_best['cosine']:.5f} "
            f"(live={va_live['cosine']:.5f}, ema={va_ema_cos:.5f}) | top5={va_best['top5']:.4f} | top10={va_best['top10']:.4f} | {time.time()-t_ep:.1f}s {mark}"
        )

    best_model = copy.deepcopy(model)
    best_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    m_va3k = evaluate_srmgt_v2(best_model, store, va_sub, indptr, mz, intensity, device, amp_dtype)
    m_te5k = evaluate_srmgt_v2(best_model, store, te_sub, indptr, mz, intensity, device, amp_dtype)
    m_tefull = evaluate_srmgt_v2(best_model, store, te_idx, indptr, mz, intensity, device, amp_dtype)
    m_du1k = evaluate_srmgt_v2(best_model, store, du_test_idx, indptr, mz, intensity, device, amp_dtype)

    print("\n=== Single Forward Model SR-MGT v2 Final Verification ===")
    print(f"  Val 3k          : Cosine={m_va3k['cosine']:.5f} | Top5={m_va3k['top5']:.4f} | Top10={m_va3k['top10']:.4f}")
    print(f"  Test 5k         : Cosine={m_te5k['cosine']:.5f} | Top5={m_te5k['top5']:.4f} | Top10={m_te5k['top10']:.4f} | Top20={m_te5k['top20']:.4f}")
    print(f"  Full Test 25.5k : Cosine={m_tefull['cosine']:.5f} | Top5={m_tefull['top5']:.4f} | Top10={m_tefull['top10']:.4f} | Top20={m_tefull['top20']:.4f}")
    print(f"  Double-Unseen 1k: Cosine={m_du1k['cosine']:.5f} | Top5={m_du1k['top5']:.4f} | Top10={m_du1k['top10']:.4f}")

    summary = {
        "n_params": int(n_params),
        "epochs": args.epochs,
        "val3k": m_va3k,
        "test5k": m_te5k,
        "full_test_25k": m_tefull,
        "double_unseen_1k": m_du1k,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "srmgt_v2_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
