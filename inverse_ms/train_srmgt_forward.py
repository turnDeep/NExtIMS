"""
Zero-Build Step 2: Single Forward Model — SR-MGT
(Subgraph-Routed Molecular Graph + Motif Transformer)

A single unified forward EI-MS model designed from first principles to surpass the
6-model Forward Ensemble (Val 0.85640 / Test5k 0.85247 / Double-Unseen 1k 0.85596):
  1. Unified Molecular Backbone:
     - Batched Edge-Conditioned MPNN + Global Graph Transformer (with Adjacency/Bond Attention Bias)
     - Multi-Scale Motif Virtual Tokens (log1p Count-ECFP2/4/6 + FCFP4 + MACCS + AtomPair + Path + Torsion)
     - Bidirectional Atom <-> Motif Cross-Attention Fusion
  2. Physics-Constrained Subgraph Mass-Routing Head:
     - Pools all 1-bond acyclic & 2-bond ring cleavage subgraphs (S_k, comp_k) via fused GPU matmul
     - Predicts cleavage propensity pi_k, Stevenson's-Rule charge competition p_charge = sigmoid(phi(S)-phi(comp)),
       and 7-bin Hydrogen Rearrangement distribution (dH in {-3..+3})
     - Applies exact per-fragment analytical isotope envelope (+0, +1, +2 Da from exact fragment [C, Cl, Br, S, Si])
       and scatters directly onto integer m/z 1..1000
  3. Bidirectional Residual Rearrangement Head (Direct m + Neutral-Loss M-m) + Hard Mass Upper-Bound Mask
  4. Composite Spectral Loss (Raw Cos + Stein-Scott Cos + Sqrt Cos + In-Batch Spectral Contrastive) + EMA.

Evaluated strictly on the EXACT same v022_splits (Val3k, Test5k, Full Test 25.5k, and Double-Unseen 1,006).
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
_THIS_DIR_MIO = str(Path(__file__).resolve().parent)
if _THIS_DIR_MIO not in sys.path:
    sys.path.insert(0, _THIS_DIR_MIO)
from meta_io import load_meta
import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_feedback_support.data import split_for_smiles
from inverse_ms.train_forward_v085 import compute_metrics_batch, csr_to_dense_batch


class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 1.5, dropout: float = 0.22):
        super().__init__()
        inner = int(dim * hidden_mult)
        self.norm = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, inner * 2)
        self.w_out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        g, v = self.w_gate(h).chunk(2, dim=-1)
        h = F.silu(g) * v
        return x + self.drop(self.w_out(h))


class BatchedGraphTransformerLayer(nn.Module):
    """Global Graph Self-Attention with Edge/Bond-Type Bias + FFN."""

    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.12):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.edge_bias = nn.Embedding(9, n_heads)  # 0=no bond, 1..8=bond codes
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, adj_code: torch.Tensor, atom_mask: torch.Tensor):
        # x: (B, N, D), adj_code: (B, N, N) long, atom_mask: (B, N) bool (True=valid)
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, hd)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + self.edge_bias(adj_code).permute(0, 3, 1, 2)  # (B, H, N, N)
        key_mask = (~atom_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        scores = scores.masked_fill(key_mask, -1e4)
        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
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
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        kpm = (~kv_valid_mask) if kv_valid_mask is not None else None
        out, _ = self.attn(qn, kvn, kvn, key_padding_mask=kpm, need_weights=False)
        return q + self.drop(out)


class SRMGTForward(nn.Module):
    """Single-Model Subgraph-Routed Molecular Graph + Motif Transformer."""

    def __init__(
        self,
        fp_dim: int = 10430,
        motif_dim: int = 1536,
        motif_blocks: int = 4,
        graph_dim: int = 256,
        graph_layers: int = 3,
        n_motif_tokens: int = 8,
        spec_dim: int = 1000,
        dropout: float = 0.24,
    ):
        super().__init__()
        self.spec_dim = spec_dim
        self.graph_dim = graph_dim
        self.n_motif_tokens = n_motif_tokens

        # 1. Atom & Local Edge-MPNN Encoder
        self.z_emb = nn.Embedding(16, 48)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.atom_cont_proj = nn.Linear(11, 48)
        self.atom_in = nn.Sequential(nn.Linear(128, graph_dim), nn.LayerNorm(graph_dim), nn.SiLU())

        self.bond_hist_proj = nn.Linear(9, graph_dim)
        self.mpnn_msg = nn.ModuleList([nn.Linear(graph_dim, graph_dim) for _ in range(2)])
        self.mpnn_upd = nn.ModuleList([nn.Sequential(nn.LayerNorm(graph_dim * 2), nn.Linear(graph_dim * 2, graph_dim), nn.SiLU()) for _ in range(2)])

        self.gt_layers = nn.ModuleList([BatchedGraphTransformerLayer(graph_dim, n_heads=6, dropout=0.12) for _ in range(graph_layers)])

        # 2. Multi-Scale Motif Backbone (SwiGLU)
        self.fp_in = nn.Sequential(
            nn.Dropout(0.18),
            nn.Linear(fp_dim, motif_dim),
            nn.LayerNorm(motif_dim),
            nn.SiLU(),
        )
        self.motif_blocks = nn.ModuleList([SwiGLUBlock(motif_dim, 1.5, dropout) for _ in range(motif_blocks)])
        self.motif_to_tokens = nn.Linear(motif_dim, n_motif_tokens * graph_dim)

        # 3. Bidirectional Atom <-> Motif Cross-Attention
        self.atom_from_motif = CrossAttnBlock(graph_dim, n_heads=6, dropout=0.12)
        self.motif_from_atom = CrossAttnBlock(graph_dim, n_heads=6, dropout=0.12)

        # 4. Physics-Constrained Subgraph Mass-Routing Head
        self.cut_type_emb = nn.Embedding(2, 16)
        self.cut_bond_emb = nn.Embedding(9, 16)
        self.global_to_g = nn.Linear(motif_dim + graph_dim * 2, graph_dim)

        # Cleavage propensity pi_k (symmetric in frag/comp)
        self.cleave_head = nn.Sequential(
            nn.Linear(graph_dim * 4 + 32, graph_dim),
            nn.LayerNorm(graph_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(graph_dim, 1),
        )
        # Stevenson's rule charge potential phi(S)
        self.charge_pot = nn.Sequential(
            nn.Linear(graph_dim * 2, graph_dim // 2),
            nn.SiLU(),
            nn.Linear(graph_dim // 2, 1),
        )
        # Hydrogen rearrangement distribution dH in {-3, -2, -1, 0, +1, +2, +3}
        self.dh_head = nn.Sequential(
            nn.Linear(graph_dim * 2 + 32, graph_dim // 2),
            nn.SiLU(),
            nn.Linear(graph_dim // 2, 7),
        )
        # Learnable scale for routed spectrum vs residual
        self.route_scale = nn.Parameter(torch.tensor(0.5))

        # 5. Bidirectional Residual Rearrangement Head (Direct m + Neutral-Loss M-m)
        fused_dim = motif_dim + graph_dim * 2 + n_motif_tokens * graph_dim
        self.fused_proj = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, motif_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head_direct = nn.Linear(motif_dim, spec_dim)
        self.head_nl = nn.Linear(motif_dim, spec_dim)
        self.nl_gate = nn.Sequential(nn.Linear(motif_dim, spec_dim), nn.Sigmoid())
        self.register_buffer("mz_grid", torch.arange(1, spec_dim + 1, dtype=torch.float32))
        self.register_buffer("dh_offsets", torch.tensor([-3, -2, -1, 0, 1, 2, 3], dtype=torch.long))
        self.register_buffer("iso_shifts", torch.tensor([0, 1, 2], dtype=torch.long))

    def forward(
        self,
        fp_x: torch.Tensor,         # (B, 10430) float
        atom_feat: torch.Tensor,    # (B, N, 14) long/float
        adj_code: torch.Tensor,     # (B, N, N) long
        atom_mask: torch.Tensor,    # (B, N) bool
        frag_mask: torch.Tensor,    # (B, K, N) float (0/1)
        frag_valid: torch.Tensor,   # (B, K) bool
        frag_m1: torch.Tensor,      # (B, K) long
        frag_m2: torch.Tensor,      # (B, K) long
        frag_meta: torch.Tensor,    # (B, K, 4) long (u, v, ctype, bcode)
        mol_m0: torch.Tensor,       # (B,) float
    ) -> torch.Tensor:
        B, N, _ = atom_feat.shape
        device = fp_x.device

        # --- A. Motif Stem ---
        hm = self.fp_in(fp_x)
        for blk in self.motif_blocks:
            hm = blk(hm)
        t_motif = self.motif_to_tokens(hm).view(B, self.n_motif_tokens, self.graph_dim)

        # --- B. Local Edge-MPNN + Global Graph Transformer ---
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

        adj_bin = (adj_code > 0).to(ha.dtype)  # (B, N, N)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        # Lightweight per-atom bond-type histogram (B, N, 9) instead of 4D (B, N, N, D) tensor
        bond_hist = F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(ha.dtype).sum(dim=2)
        bond_ctx = self.bond_hist_proj(bond_hist)
        for l_idx in range(2):
            nbr = (torch.bmm(adj_bin, self.mpnn_msg[l_idx](ha)) + bond_ctx) / deg
            ha = ha + self.mpnn_upd[l_idx](torch.cat([ha, nbr], dim=-1))
            ha = ha * atom_mask.unsqueeze(-1).to(ha.dtype)

        for layer in self.gt_layers:
            ha = layer(ha, adj_code, atom_mask)

        # --- C. Bidirectional Atom <-> Motif Cross-Attention ---
        ha = self.atom_from_motif(ha, t_motif) * atom_mask.unsqueeze(-1).to(ha.dtype)
        t_motif = self.motif_from_atom(t_motif, ha, kv_valid_mask=atom_mask)

        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(ha.dtype)
        h_mean = ha.sum(dim=1) / denom
        h_max = ha.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_g_ctx = self.global_to_g(torch.cat([hm, h_mean, h_max], dim=-1))  # (B, D_g)

        # --- D. Physics-Constrained Subgraph Mass-Routing Head (in FP32 for exact scatter) ---
        with torch.amp.autocast("cuda", enabled=False):
            ha32 = ha.float()
            hg32 = h_g_ctx.float()
            B_, K, _ = frag_mask.shape
            m_f = frag_mask.float()  # (B, K, N)
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            sz_f = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            sz_c = m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)

            h_f = torch.bmm(m_f, ha32) / sz_f  # (B, K, D_g)
            h_c = torch.bmm(m_c, ha32) / sz_c  # (B, K, D_g)

            # Gather cut-atom embeddings
            u_idx = frag_meta[..., 0].long().clamp(0, N - 1)
            v_idx = frag_meta[..., 1].long().clamp(0, N - 1)
            h_u = torch.gather(ha32, 1, u_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            h_v = torch.gather(ha32, 1, v_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            c_emb = torch.cat(
                [self.cut_type_emb(frag_meta[..., 2].long().clamp(0, 1)), self.cut_bond_emb(frag_meta[..., 3].long().clamp(0, 8))],
                dim=-1,
            )
            hg_exp = hg32.unsqueeze(1).expand(-1, K, -1)

            # Symmetric cleavage intensity pi_k
            h_sum = h_f + h_c
            h_diff = torch.abs(h_f - h_c)
            pi_k = F.softplus(self.cleave_head(torch.cat([h_sum, h_diff, h_u + h_v, hg_exp, c_emb], dim=-1)).squeeze(-1))
            pi_k = pi_k * frag_valid.float()

            # Stevenson's rule charge competition
            phi_f = self.charge_pot(torch.cat([h_f, hg_exp], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp], dim=-1)).squeeze(-1)
            p_f = torch.sigmoid(phi_f - phi_c)
            p_c = 1.0 - p_f

            # Hydrogen rearrangement distribution (7 bins: -3..+3)
            dh_f = F.softmax(self.dh_head(torch.cat([h_f, hg_exp, c_emb], dim=-1)), dim=-1)  # (B, K, 7)
            dh_c = F.softmax(self.dh_head(torch.cat([h_c, hg_exp, c_emb], dim=-1)), dim=-1)  # (B, K, 7)

            # Per-fragment exact analytical isotope counts [C, Cl, Br, S, Si]
            iso_g = atom_feat[..., 13].long()  # (B, N): 1=C, 2=Cl, 3=Br, 4=S, 5=Si
            iso_oh = F.one_hot(iso_g.clamp(0, 5), num_classes=6)[..., 1:6].float()  # (B, N, 5)
            cnt_f = torch.bmm(m_f, iso_oh)  # (B, K, 5) -> [nC, nCl, nBr, nS, nSi]
            cnt_c = torch.bmm(m_c, iso_oh)

            def _iso_env(cnt):
                r1 = 0.0108 * cnt[..., 0] + 0.008 * cnt[..., 3] + 0.049 * cnt[..., 4]
                r2 = 0.5 * r1 * r1 + 0.320 * cnt[..., 1] + 0.973 * cnt[..., 2] + 0.044 * cnt[..., 3] + 0.033 * cnt[..., 4]
                env = torch.stack([torch.ones_like(r1), r1, r2], dim=-1)
                return env / env.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, K, 3)

            env_f = _iso_env(cnt_f)
            env_c = _iso_env(cnt_c)

            # Scatter both frag and comp with dH & isotope shifts onto m/z 1..1000
            spec_routed = torch.zeros(B_, self.spec_dim + 1, device=device, dtype=torch.float32)

            def _scatter_side(base_mass, inten_k, dh_prob, iso_prob):
                # inten_k: (B, K), dh_prob: (B, K, 7), iso_prob: (B, K, 3)
                # Combine (7 dH x 3 iso) = 21 shifts
                w21 = (inten_k.unsqueeze(-1).unsqueeze(-1) * dh_prob.unsqueeze(-1) * iso_prob.unsqueeze(-2)).reshape(B_, K * 21)
                shifts21 = (self.dh_offsets.unsqueeze(-1) + self.iso_shifts.unsqueeze(0)).reshape(1, 1, 21)
                mz21 = (base_mass.unsqueeze(-1) + shifts21).reshape(B_, K * 21)
                valid_mz = (mz21 >= 12) & (mz21 <= self.spec_dim)
                idx = mz21.clamp(1, self.spec_dim) - 1
                idx = torch.where(valid_mz, idx, torch.full_like(idx, self.spec_dim))
                spec_routed.scatter_add_(1, idx, torch.where(valid_mz, w21, torch.zeros_like(w21)))

            _scatter_side(frag_m1, pi_k * p_f, dh_f, env_f)
            _scatter_side(frag_m2, pi_k * p_c, dh_c, env_c)
            spec_routed = spec_routed[:, : self.spec_dim]  # (B, 1000)

        # --- E. Bidirectional Residual Rearrangement Head ---
        h_fused = self.fused_proj(torch.cat([hm, h_mean, h_max, t_motif.reshape(B, -1)], dim=-1))
        d_raw = F.softplus(self.head_direct(h_fused))
        nl_raw = F.softplus(self.head_nl(h_fused))

        # Shift NL head by M0 - m
        mw_int = torch.round(mol_m0).long().clamp(1, self.spec_dim)
        nl_idx = mw_int.unsqueeze(1) - torch.arange(1, self.spec_dim + 1, device=device).unsqueeze(0)
        valid_nl = (nl_idx >= 0) & (nl_idx < self.spec_dim)
        nl_mapped = torch.gather(nl_raw, 1, nl_idx.clamp(0, self.spec_dim - 1)) * valid_nl.to(nl_raw.dtype)

        g_nl = self.nl_gate(h_fused)
        spec_res = (1.0 - g_nl) * d_raw + g_nl * nl_mapped

        # Combine physics-routed + residual rearrangement, apply exact physical mass mask
        spec = spec_res.float() + F.softplus(self.route_scale).float() * spec_routed
        phys_mask = (self.mz_grid.unsqueeze(0) >= 12.0) & (self.mz_grid.unsqueeze(0) <= (mol_m0.unsqueeze(1) + 4.5))
        return spec * phys_mask.float()


class SRMGTDataStore:
    """Fast memory-mapped/in-RAM batcher for SR-MGT (pure NumPy -> dense GPU tensors)."""

    def __init__(self, cache_dir: Path, cfp_dir: Path):
        self.mol_m0 = np.load(cache_dir / "mol_m0.npy")
        self.mol_valid = np.load(cache_dir / "mol_valid.npy")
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

        self.fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
        self.topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode="r")
        self.desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
        self.bit_shifts = np.arange(64, dtype=np.uint64)

    def make_batch(self, mol_ids: np.ndarray, device: torch.device):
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

        # Unpack uint64 bitmasks -> (B, K_max, N_max) float32 on CPU fast via numpy broadcasting
        f_mask_bin = ((frag_mask_u64[..., None] >> self.bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)

        fp1 = torch.from_numpy(np.array(self.fp_u8[mol_ids])).to(device, non_blocking=True)
        fp2 = torch.from_numpy(np.array(self.topo_u8[mol_ids])).to(device, non_blocking=True)
        desc = torch.from_numpy(self.desc_f32[mol_ids]).to(device, non_blocking=True)
        fp_x = torch.cat([torch.log1p(fp1.float()), torch.log1p(fp2.float()), desc], dim=1)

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


def srmgt_loss(pred: torch.Tensor, target: torch.Tensor, mz_sqrt: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    pn = pred / (torch.norm(pred, dim=-1, keepdim=True) + eps)
    tn = target / (torch.norm(target, dim=-1, keepdim=True) + eps)
    raw_cos = (pn * tn).sum(dim=-1).mean()

    # Stein-Scott (m/z^0.5 * I^0.5) cosine
    ps = torch.sqrt(pred.clamp(min=0.0) + 1e-8) * mz_sqrt.unsqueeze(0)
    ts = torch.sqrt(target.clamp(min=0.0) + 1e-8) * mz_sqrt.unsqueeze(0)
    psn = ps / (torch.norm(ps, dim=-1, keepdim=True) + eps)
    tsn = ts / (torch.norm(ts, dim=-1, keepdim=True) + eps)
    ss_cos = (psn * tsn).sum(dim=-1).mean()

    # Log1p intensity cosine
    pl = torch.log1p(pred.clamp(min=0.0) * 100.0)
    tl = torch.log1p(target.clamp(min=0.0) * 100.0)
    pln = pl / (torch.norm(pl, dim=-1, keepdim=True) + eps)
    tln = tl / (torch.norm(tl, dim=-1, keepdim=True) + eps)
    log_cos = (pln * tln).sum(dim=-1).mean()

    # Gentle in-batch contrastive spectral discrimination
    sim_mat = torch.matmul(pn, tn.T) * 12.0
    labels = torch.arange(pred.size(0), device=pred.device)
    contrast_loss = F.cross_entropy(sim_mat, labels)

    return 0.55 * (1.0 - raw_cos) + 0.20 * (1.0 - ss_cos) + 0.25 * (1.0 - log_cos) + 0.015 * contrast_loss


@torch.no_grad()
def evaluate_srmgt(model, store: SRMGTDataStore, indices: np.ndarray, indptr, mz, intensity, device, batch_size=256):
    model.eval()
    tot_c = tot_r5 = tot_r10 = tot_r20 = 0.0
    n = len(indices)
    for s in range(0, n, batch_size):
        b_idx = indices[s : s + batch_size]
        inputs = store.make_batch(b_idx, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = model(*inputs)
        yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, b_idx)).to(device)
        c, r5, r10, r20 = compute_metrics_batch(pred.float(), yt)
        tot_c += c; tot_r5 += r5; tot_r10 += r10; tot_r20 += r20
    return {"cosine": tot_c / n, "top5": tot_r5 / n, "top10": tot_r10 / n, "top20": tot_r20 / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(args.data_root)
    cache_srmgt = root / "cache_srmgt"
    cfp_dir = root / "cache_fwd_countfp"
    spec_dir = root / "cache_full"
    out_dir = Path(args.out_dir) if args.out_dir else (root / "exp_srmgt_forward")
    out_dir.mkdir(parents=True, exist_ok=True)

    store = SRMGTDataStore(cache_srmgt, cfp_dir)
    splits = np.load(cfp_dir / "v022_splits.npy")
    meta = load_meta(spec_dir)
    spec = np.load(spec_dir / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]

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

    # Exact same Val3k, Test5k, and Double-Unseen 1,006 indices
    rng_eval = np.random.default_rng(42)
    va_sub = np.sort(rng_eval.choice(va_idx, size=3000, replace=False))
    te_sub = np.sort(rng_eval.choice(te_idx, size=5000, replace=False))
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in meta["smiles"].values])
    du_test_idx = np.where((inv_splits == "test") & (v022_splits == "test"))[0]

    model = SRMGTForward(
        fp_dim=10430, motif_dim=1280, motif_blocks=4, graph_dim=192, graph_layers=2, n_motif_tokens=8, dropout=0.24
    ).to(device)
    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.992
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== Training Single Forward Model SR-MGT ({n_params/1e6:.2f}M params, N_tr={len(tr_mol_ids):,}, bs={args.batch_size}, ep={args.epochs}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-4)
    steps_per_ep = (len(tr_mol_ids) + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.08, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    tr_n_atoms = (store.node_ptr[tr_mol_ids + 1] - store.node_ptr[tr_mol_ids]).astype(np.float32)

    best_val = 0.0
    best_path = out_dir / "srmgt_forward_best.pt"
    rng = np.random.default_rng(2027)

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        # Length-bucketed batching (avoids padding 20-atom mols to 60 atoms!)
        noisy_len = tr_n_atoms + rng.uniform(0.0, 4.0, size=len(tr_mol_ids))
        order = np.argsort(noisy_len)
        batches = [order[s : s + args.batch_size] for s in range(0, len(order), args.batch_size)]
        rng.shuffle(batches)

        tr_cos_sum = 0.0
        n_seen = 0

        for step_i, p in enumerate(batches, start=1):
            m_ids = tr_mol_ids[p]
            s_ids = tr_spec_ids[p]
            inputs = store.make_batch(m_ids, device)
            yt = torch.from_numpy(csr_to_dense_batch(comb_indptr, comb_mz, comb_int, s_ids)).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                pred = model(*inputs)
            loss = srmgt_loss(pred.float(), yt, mz_sqrt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            # Update CPU EMA every 10 steps (zero extra VRAM!)
            if step_i % 10 == 0:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.detach().cpu(), alpha=1.0 - ema_decay)

            with torch.no_grad():
                pn = pred.float() / (torch.norm(pred.float(), dim=-1, keepdim=True) + 1e-8)
                tn = yt / (torch.norm(yt, dim=-1, keepdim=True) + 1e-8)
                tr_cos_sum += float((pn * tn).sum(dim=-1).sum().item())
                n_seen += len(m_ids)

            if step_i % 250 == 0:
                print(f"    [Ep {ep:2d} step {step_i:4d}/{steps_per_ep}] running_tr_cos={tr_cos_sum/n_seen:.4f} | {time.time()-t_ep:.0f}s")

        if ep >= 6:
            orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
            va_m = evaluate_srmgt(model, store, va_sub, indptr, mz, intensity, device)
            if va_m["cosine"] > best_val:
                best_val = va_m["cosine"]
                torch.save(ema_state, best_path)
                mark = "*"
            else:
                mark = ""
            model.load_state_dict(orig_state)
        else:
            va_m = evaluate_srmgt(model, store, va_sub, indptr, mz, intensity, device)
            mark = ""
            if va_m["cosine"] > best_val:
                best_val = va_m["cosine"]
                torch.save(model.state_dict(), best_path)
                mark = "*"
        print(
            f"  Ep {ep:2d}/{args.epochs} | tr_cos={tr_cos_sum/n_seen:.4f} | val3k_cos={va_m['cosine']:.5f} | "
            f"top5={va_m['top5']:.4f} | top10={va_m['top10']:.4f} | {time.time()-t_ep:.1f}s {mark}"
        )

    # Final strict evaluation on Val3k, Test5k, Full Test 25.5k, and Double-Unseen 1,006
    best_model = copy.deepcopy(model)
    best_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    m_va3k = evaluate_srmgt(best_model, store, va_sub, indptr, mz, intensity, device)
    m_te5k = evaluate_srmgt(best_model, store, te_sub, indptr, mz, intensity, device)
    m_tefull = evaluate_srmgt(best_model, store, te_idx, indptr, mz, intensity, device)
    m_du1k = evaluate_srmgt(best_model, store, du_test_idx, indptr, mz, intensity, device)

    print("\n=== Single Forward Model SR-MGT Final Verification ===")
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
    out_json = Path("results/inverse_ms/srmgt_single_forward_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
