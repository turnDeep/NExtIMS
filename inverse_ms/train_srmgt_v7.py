"""
SR-MGT v7: From-Scratch Independent Quantum-Graph Transformer
  Breakthroughs over v3/v4/v5/v6:
    1. ZERO warm-start from v1/v2/v3 (100% independent random initialization + 0.30 Motif FP Dropout
       to eliminate 2D-memorization shortcuts and maximize ensemble orthogonality!)
    2. Layer-1 Atom-Level Quantum Feature Injection DIRECTLY into the 4-layer Atom Graph Transformer:
         [11 atomic features + q0 + dq_hole (M+.) + min_xh_dwbo + cat_de_ev (H-abstraction) + atom_xh_bde (DFT)]
       so multi-hop Graph Attention directly links every cleavage bond to any carbocation sink / hole within 1..6 hops!
    3. First-class (non-residual, trained from scratch) Quantum Fragment/Bond inputs to ALL 5 physical heads:
       charge_pot (Stevenson), cleave_head, dh_head, surv_head, mol_ion_head
    4. Exact budget-conserved valid-path-masked routing (v4core.route_step) + 3-way competitive gating
       + 1-Query Isomer Retrieval Loss (tau=0.04) + Soft Base-Peak Loss
    5. 100% offline-compatible at inference (0.78M BDE-Teacher + 0.81M RC+Cat-Teacher, zero xTB at inference!)
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
import torch.nn.functional as F

import srmgt_v4_core as v4core
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_srmgt_forward import BatchedGraphTransformerLayer, CrossAttnBlock, SwiGLUBlock
from train_srmgt_v3 import csr_to_dense_batch, srmgt_v3_loss
from train_srmgt_v6 import SRMGTv6DataStore, evaluate_v6_diagnostics, predict_smiles_v6


class SRMGTForwardV7(nn.Module):
    """
    From-Scratch Quantum-Graph Subgraph-Routed Molecular Transformer (~58M params).
    Quantum electronic & thermochemical descriptors enter at Layer-1 of the 4-layer Graph Transformer
    AND directly into all 5 physical fragmentation heads.
    """

    def __init__(
        self,
        fp_dim: int = 10430,
        motif_dim: int = 1280,
        graph_dim: int = 192,
        n_motif_tok: int = 8,
        spec_dim: int = 1000,
        dropout: float = 0.16,
    ):
        super().__init__()
        self.spec_dim = spec_dim
        self.graph_dim = graph_dim
        self.n_motif_tok = n_motif_tok

        # A. Global Motif Branch (stronger 0.30 input dropout to prevent 2D-shortcut laziness!)
        self.fp_in = nn.Sequential(nn.Dropout(0.30), nn.Linear(fp_dim, motif_dim), nn.LayerNorm(motif_dim), nn.SiLU())
        self.motif_blocks = nn.ModuleList([SwiGLUBlock(motif_dim, 1.5, dropout) for _ in range(4)])
        self.motif_to_tokens = nn.Linear(motif_dim, n_motif_tok * graph_dim)

        # B. Layer-1 Quantum-Enriched Atom Graphormer (16 continuous atom features: 11 topo + 5 quantum!)
        self.z_emb = nn.Embedding(16, 48)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.atom_cont_proj = nn.Linear(16, 48)
        self.atom_in = nn.Sequential(nn.Linear(128, graph_dim), nn.LayerNorm(graph_dim), nn.SiLU())

        self.bond_hist_proj = nn.Linear(9, graph_dim)
        self.mpnn_msg = nn.ModuleList([nn.Linear(graph_dim, graph_dim) for _ in range(2)])
        self.mpnn_upd = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(graph_dim * 2), nn.Linear(graph_dim * 2, graph_dim), nn.SiLU())
            for _ in range(2)
        ])
        # Upgraded to 4 Graph Transformer layers for long-range 1..6 hop cleavage <-> carbocation attention!
        self.gt_layers = nn.ModuleList([BatchedGraphTransformerLayer(graph_dim, n_heads=6, dropout=0.12) for _ in range(4)])

        # C. Bidirectional Atom <-> Motif Cross-Attention
        self.atom_from_motif = CrossAttnBlock(graph_dim, 6, 0.12)
        self.motif_from_atom = CrossAttnBlock(graph_dim, 6, 0.12)
        self.global_to_g = nn.Linear(motif_dim + graph_dim * 2, graph_dim)

        # D. First-Class Quantum-Physics Fragmentation Heads (trained from scratch!)
        self.cut_type_emb = nn.Embedding(2, 16)
        self.cut_bond_emb = nn.Embedding(9, 16)
        self.cleave_head = nn.Sequential(
            nn.Linear(graph_dim * 4 + 32 + 6, graph_dim),
            nn.LayerNorm(graph_dim),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(graph_dim, 1),
        )
        self.charge_pot = nn.Sequential(
            nn.Linear(graph_dim * 2 + 4, graph_dim // 2),
            nn.SiLU(),
            nn.Linear(graph_dim // 2, 1),
        )
        self.dh_head = nn.Sequential(
            nn.Linear(graph_dim * 2 + 32 + 4, graph_dim // 2),
            nn.SiLU(),
            nn.Linear(graph_dim // 2, 7),
        )
        self.surv_head = nn.Sequential(
            nn.Linear(graph_dim * 2 + 1 + 4, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.sec_q = nn.Linear(graph_dim, 64)
        self.sec_k = nn.Linear(graph_dim, 64)
        self.sec_nl_head = nn.Sequential(nn.Linear(graph_dim * 2, 128), nn.SiLU(), nn.Linear(128, 65))
        self.mol_ion_head = nn.Sequential(nn.Linear(graph_dim + 1 + 4, 64), nn.SiLU(), nn.Linear(64, 1))

        # E. Competitive 3-Way Pathway Gating (g_route + g_nl + g_direct == 1)
        fused_in = motif_dim + graph_dim * 2 + n_motif_tok * graph_dim
        self.fused_proj = nn.Sequential(nn.LayerNorm(fused_in), nn.Linear(fused_in, motif_dim), nn.SiLU(), nn.Dropout(0.18))
        self.head_direct = nn.Linear(motif_dim, spec_dim)
        self.head_nl = nn.Linear(motif_dim, spec_dim)
        self.pathway_gate = nn.Linear(motif_dim, spec_dim * 3)
        self.route_gain = nn.Parameter(torch.tensor(0.5))

        self.register_buffer("dh_offsets", torch.arange(-3, 4, dtype=torch.long))
        self.register_buffer("iso_shifts", torch.arange(0, 3, dtype=torch.long))
        self.register_buffer("mz_grid", torch.arange(1, spec_dim + 1, dtype=torch.float32))

    def _iso_env(self, cnt: torch.Tensor) -> torch.Tensor:
        r1 = 0.0108 * cnt[..., 0] + 0.008 * cnt[..., 3] + 0.049 * cnt[..., 4]
        r2 = 0.5 * r1 * r1 + 0.320 * cnt[..., 1] + 0.973 * cnt[..., 2] + 0.044 * cnt[..., 3] + 0.033 * cnt[..., 4]
        env = torch.stack([torch.ones_like(r1), r1, r2], dim=-1)
        return env / env.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    def forward(
        self,
        fp_x,
        atom_feat,
        adj_code,
        atom_mask,
        frag_mask,
        frag_valid,
        frag_m1,
        frag_m2,
        frag_meta,
        mol_m0,
        atom_xh_bde=None,
        frag_cut_bde=None,
        mol_ie=None,
        atom_rc=None,
        frag_rc=None,
    ):
        B, N, _ = atom_feat.shape
        device = fp_x.device
        K = frag_mask.shape[1]
        if atom_xh_bde is None:
            atom_xh_bde = torch.full((B, N), 100.0, device=device, dtype=torch.float32)
        if frag_cut_bde is None:
            frag_cut_bde = torch.full((B, K), 90.0, device=device, dtype=torch.float32)
        if mol_ie is None:
            mol_ie = torch.full((B,), 12.0, device=device, dtype=torch.float32)
        if atom_rc is None:
            atom_rc = torch.zeros((B, N, 4), device=device, dtype=torch.float32)
            atom_rc[..., 3] = 40.0
        if frag_rc is None:
            frag_rc = torch.zeros((B, K, 2), device=device, dtype=torch.float32)
            frag_rc[..., 0] = 1.0

        # --- A. Motif Branch ---
        hm = self.fp_in(fp_x)
        for blk in self.motif_blocks:
            hm = blk(hm)
        t_motif = self.motif_to_tokens(hm).view(B, self.n_motif_tok, self.graph_dim)

        # --- B. Layer-1 Quantum-Enriched Atom Graphormer (padding-invariant!) ---
        z_idx = atom_feat[..., 0].long().clamp(0, 15)
        hyb_idx = atom_feat[..., 4].long().clamp(0, 7)
        ring_idx = atom_feat[..., 7].long().clamp(0, 15)

        has_h_a = (atom_feat[..., 3] > 0) & atom_mask
        q0_a = atom_rc[..., 0].float() * atom_mask.float()
        dq_a = atom_rc[..., 1].float() * atom_mask.float()
        xh_dw_a = atom_rc[..., 2].float().masked_fill(~atom_mask, 0.0)
        cat_de_raw = atom_rc[..., 3].float()
        # For Layer-1 atom feature: centered cat_de for H-bearing atoms, 0.0 for non-H atoms
        cat_de_atom_n = torch.where(has_h_a, (cat_de_raw - 27.5) / 2.0, torch.zeros_like(cat_de_raw)).clamp(-4.0, 4.0)
        xh_bde_atom_n = torch.where(has_h_a, (atom_xh_bde.float() - 95.0) / 20.0, torch.zeros_like(atom_xh_bde.float())).clamp(-4.0, 4.0)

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
                # 5 Universal Quantum Electronic & Thermochemical Atom Channels at Layer 1!
                (q0_a * 3.0).clamp(-4.0, 4.0),
                (dq_a * 8.0).clamp(-4.0, 4.0),
                (xh_dw_a * 25.0).clamp(-4.0, 4.0),
                cat_de_atom_n,
                xh_bde_atom_n,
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
            ha = (ha + self.mpnn_upd[l_idx](torch.cat([ha, nbr], dim=-1))) * atom_mask.unsqueeze(-1).to(ha.dtype)

        for layer in self.gt_layers:
            ha = layer(ha, adj_code, atom_mask)

        # --- C. Bidirectional Atom <-> Motif Cross-Attention ---
        ha = self.atom_from_motif(ha, t_motif) * atom_mask.unsqueeze(-1).to(ha.dtype)
        t_motif = self.motif_from_atom(t_motif, ha, kv_valid_mask=atom_mask)

        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(ha.dtype)
        h_mean = ha.sum(dim=1) / denom
        h_max = ha.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(dim=1).values
        h_g_ctx = self.global_to_g(torch.cat([hm, h_mean, h_max], dim=-1))

        # --- D. First-Class Quantum Budget-Conserved Routing (FP32) ---
        with torch.amp.autocast("cuda", enabled=False):
            ha32 = ha.float()
            hg32 = h_g_ctx.float()
            B_, K_, _ = frag_mask.shape
            m_f = frag_mask.float()
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            sz_f = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            sz_c = m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)

            h_f = torch.bmm(m_f, ha32) / sz_f
            h_c = torch.bmm(m_c, ha32) / sz_c

            cat_de_a = cat_de_raw.masked_fill(~has_h_a, 40.0)
            axh_bde = atom_xh_bde.float().masked_fill(~has_h_a, 125.0)

            f_dq_sum = torch.bmm(m_f, dq_a.unsqueeze(-1)).squeeze(-1)
            c_dq_sum = torch.bmm(m_c, dq_a.unsqueeze(-1)).squeeze(-1)
            f_dq_max = dq_a.unsqueeze(1).masked_fill(m_f < 0.5, -1.0).amax(dim=-1)
            c_dq_max = dq_a.unsqueeze(1).masked_fill(m_c < 0.5, -1.0).amax(dim=-1)
            f_q0_mean = torch.bmm(m_f, q0_a.unsqueeze(-1)).squeeze(-1) / sz_f.squeeze(-1)
            c_q0_mean = torch.bmm(m_c, q0_a.unsqueeze(-1)).squeeze(-1) / sz_c.squeeze(-1)
            f_cat_min = ((cat_de_a.unsqueeze(1).masked_fill(m_f < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0).clamp(-4.0, 4.0)
            c_cat_min = ((cat_de_a.unsqueeze(1).masked_fill(m_c < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0).clamp(-4.0, 4.0)

            f_xh_dw = (xh_dw_a.unsqueeze(1).masked_fill(m_f < 0.5, 0.0).amin(dim=-1) * 20.0).clamp(-4.0, 4.0)
            c_xh_dw = (xh_dw_a.unsqueeze(1).masked_fill(m_c < 0.5, 0.0).amin(dim=-1) * 20.0).clamp(-4.0, 4.0)
            f_xh_n = ((axh_bde.unsqueeze(1).masked_fill(m_f < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0).clamp(-4.0, 4.0)
            c_xh_n = ((axh_bde.unsqueeze(1).masked_fill(m_c < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0).clamp(-4.0, 4.0)

            cut_wbo0 = ((frag_rc[..., 0].float() - 1.0) * 2.0).clamp(-4.0, 4.0)
            cut_dwbo = (frag_rc[..., 1].float() * 15.0).clamp(-4.0, 4.0)
            cut_bde_n = ((frag_cut_bde.float() - 90.0) / 25.0).clamp(-4.0, 4.0)

            mol_ie_n = ((mol_ie.float() - 12.0) / 3.0).clamp(-4.0, 4.0)
            mol_min_dwbo = (frag_rc[..., 1].float().masked_fill(~frag_valid, 0.0).amin(dim=-1) * 15.0).clamp(-4.0, 4.0)
            mol_max_dq = (dq_a.masked_fill(~atom_mask, -1.0).amax(dim=-1) * 5.0).clamp(-4.0, 4.0)
            mol_min_cat = ((cat_de_a.amin(dim=-1) - 27.5) / 2.0).clamp(-4.0, 4.0)

            u_idx = frag_meta[..., 0].long().clamp(0, N - 1)
            v_idx = frag_meta[..., 1].long().clamp(0, N - 1)
            h_u = torch.gather(ha32, 1, u_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            h_v = torch.gather(ha32, 1, v_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
            c_emb = torch.cat(
                [self.cut_type_emb(frag_meta[..., 2].long().clamp(0, 1)), self.cut_bond_emb(frag_meta[..., 3].long().clamp(0, 8))],
                dim=-1,
            )
            hg_exp = hg32.unsqueeze(1).expand(-1, K_, -1)

            cleave_q = torch.stack([cut_wbo0, cut_dwbo, torch.abs(f_dq_sum - c_dq_sum), torch.minimum(f_cat_min, c_cat_min), cut_bde_n, torch.minimum(f_xh_n, c_xh_n)], dim=-1)
            raw_pi = F.softplus(self.cleave_head(torch.cat([h_f + h_c, torch.abs(h_f - h_c), h_u + h_v, hg_exp, c_emb, cleave_q], dim=-1)).squeeze(-1)) * frag_valid.float()

            mol_q = torch.stack([mol_ie_n, mol_min_dwbo, mol_max_dq, mol_min_cat], dim=-1)
            raw_mol = F.softplus(self.mol_ion_head(torch.cat([hg32, mol_m0.float().unsqueeze(-1) / 500.0, mol_q], dim=-1)).squeeze(-1))

            total_prim = raw_mol + raw_pi.sum(dim=-1) + 1e-6
            mol_flux = raw_mol / total_prim
            pi_k = raw_pi / total_prim.unsqueeze(-1)

            qf_ch = torch.stack([f_dq_sum, f_dq_max * 5.0, f_q0_mean * 3.0, f_cat_min], dim=-1)
            qc_ch = torch.stack([c_dq_sum, c_dq_max * 5.0, c_q0_mean * 3.0, c_cat_min], dim=-1)
            phi_f = self.charge_pot(torch.cat([h_f, hg_exp, qf_ch], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp, qc_ch], dim=-1)).squeeze(-1)
            p_f = torch.sigmoid(phi_f - phi_c)
            p_c = 1.0 - p_f

            m_all = torch.cat([m_f, m_c], dim=1)
            h_all = torch.cat([h_f, h_c], dim=1)
            mass_all = torch.cat([frag_m1, frag_m2], dim=1).long()
            sz_all = m_all.sum(dim=-1)
            valid_all = torch.cat([frag_valid, frag_valid], dim=1) & (sz_all >= 1.0) & (mass_all >= 12) & (mass_all <= self.spec_dim)
            flow_all = torch.cat([pi_k * p_f, pi_k * p_c], dim=1) * valid_all.float()

            self_dq_2k = torch.cat([f_dq_sum, c_dq_sum], dim=1)
            self_xhdw_2k = torch.cat([f_xh_dw, c_xh_dw], dim=1)
            part_xhdw_2k = torch.cat([c_xh_dw, f_xh_dw], dim=1)
            self_xhb_2k = torch.cat([f_xh_n, c_xh_n], dim=1)
            cut_dw_2k = torch.cat([cut_dwbo, cut_dwbo], dim=1)

            hg_2k = hg32.unsqueeze(1).expand(-1, 2 * K_, -1)
            surv_q = torch.stack([self_dq_2k, self_xhdw_2k, cut_dw_2k, self_xhb_2k], dim=-1)
            stop_logits = self.surv_head(torch.cat([h_all, hg_2k, mass_all.float().unsqueeze(-1) / 500.0, surv_q], dim=-1)).squeeze(-1)
            sec_nl_logits = self.sec_nl_head(torch.cat([h_all, hg_2k], dim=-1))

            overlap = torch.bmm(m_all, m_all.transpose(1, 2))
            edge_mask = (overlap >= (sz_all.unsqueeze(1) - 0.5)) & (sz_all.unsqueeze(2) > sz_all.unsqueeze(1))
            edge_logits = torch.bmm(self.sec_q(h_all), self.sec_k(h_all).transpose(1, 2)) / math.sqrt(64.0)

            retained, children, nl_losses, nl_dest = v4core.route_step(
                mass=mass_all, valid=valid_all, flow=flow_all,
                stop_logits=stop_logits, edge_logits=edge_logits,
                edge_mask=edge_mask, secondary_logits=sec_nl_logits,
                lo=12, hi=self.spec_dim,
            )
            final_all = retained + children

            elem_oh = torch.stack(
                [(z_idx == 0).float(), (z_idx == 6).float(), (z_idx == 7).float(), (z_idx == 5).float(), (z_idx == 9).float()],
                dim=-1,
            ) * atom_mask.unsqueeze(-1).float()
            iso_all = self._iso_env(torch.bmm(m_all, elem_oh))

            c_emb_2k = torch.cat([c_emb, c_emb], dim=1)
            dh_q = torch.stack([self_xhdw_2k, part_xhdw_2k, self_dq_2k, self_xhb_2k], dim=-1)
            dh_all = F.softmax(self.dh_head(torch.cat([h_all, hg_2k, c_emb_2k, dh_q], dim=-1)), dim=-1)

            routed = torch.zeros((B_, self.spec_dim), device=device, dtype=torch.float32)
            w_all = final_all.unsqueeze(-1).unsqueeze(-1) * dh_all.unsqueeze(-1) * iso_all.unsqueeze(-2)
            mz_all = mass_all.unsqueeze(-1).unsqueeze(-1) + self.dh_offsets.view(1, 1, 7, 1) + self.iso_shifts.view(1, 1, 1, 3)
            ok_all = (mz_all >= 1) & (mz_all <= self.spec_dim)
            routed.scatter_add_(1, (mz_all - 1).clamp(0, self.spec_dim - 1).reshape(B_, -1), (w_all * ok_all.float()).reshape(B_, -1))
            routed.scatter_add_(1, (nl_dest - 1).clamp(0, self.spec_dim - 1).reshape(B_, -1), nl_losses.reshape(B_, -1))

            mol_iso = self._iso_env(elem_oh.sum(dim=1))
            m0_mz = mol_m0.round().long().unsqueeze(-1) + self.iso_shifts.view(1, 3)
            ok_m0 = (m0_mz >= 1) & (m0_mz <= self.spec_dim)
            routed.scatter_add_(1, (m0_mz - 1).clamp(0, self.spec_dim - 1), mol_flux.unsqueeze(-1) * mol_iso * ok_m0.float())

            routed_norm = routed / routed.amax(dim=-1, keepdim=True).clamp(min=1e-6)

        # --- E. Competitive 3-Way Pathway Gating ---
        h_fused = self.fused_proj(torch.cat([hm, h_mean, h_max, t_motif.reshape(B, -1)], dim=-1))
        y_direct = F.softplus(self.head_direct(h_fused)).float()
        y_nl_raw = F.softplus(self.head_nl(h_fused)).float()

        m0_f = mol_m0.float().unsqueeze(1)
        idx_nl = (m0_f - self.mz_grid.unsqueeze(0)).round().long()
        valid_nl = (idx_nl >= 1) & (idx_nl <= self.spec_dim)
        y_nl = torch.gather(y_nl_raw, 1, (idx_nl - 1).clamp(0, self.spec_dim - 1)) * valid_nl.float()

        gates = F.softmax(self.pathway_gate(h_fused).float().view(B, self.spec_dim, 3), dim=-1)
        routed_eff = F.softplus(self.route_gain).float() * routed_norm

        pred = gates[..., 0] * routed_eff + gates[..., 1] * y_nl + gates[..., 2] * y_direct
        valid_mass = (self.mz_grid.unsqueeze(0) <= (m0_f + 4.5)).float()
        return pred * valid_mass


def main():
    parser = argparse.ArgumentParser(description="Train SR-MGT v7 (From-Scratch Quantum-Graph Transformer)")
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v7")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=7.0e-4)
    parser.add_argument("--w-query", type=float, default=0.025)
    parser.add_argument("--w-base", type=float, default=0.003)
    parser.add_argument("--tau-query", type=float, default=0.04)
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "srmgt_v7_best.pt"
    resume_ckpt = out_dir / "srmgt_v7_resume.pt"

    print(f"=== [SR-MGT v7] From-Scratch Layer-1 Quantum-Graph Transformer (ZERO v3 warm-start!) ({device}) ===", flush=True)
    store = SRMGTv6DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=args.mmap)
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]

    tr_idx = np.where((splits == "train") & (store.mol_valid > 0))[0]
    va_idx = np.where((splits == "validation") & (store.mol_valid > 0))[0]
    te_idx = np.where((splits == "test") & (store.mol_valid > 0))[0]

    form_buckets: Dict[Tuple[int, ...], List[int]] = {}
    mw_buckets: Dict[int, List[int]] = {}
    for gi in tr_idx:
        ft = tuple(int(round(x)) for x in store.mol_formula[gi][:12])
        form_buckets.setdefault(ft, []).append(int(gi))
        mw_buckets.setdefault(int(round(float(store.mol_m0[gi]))), []).append(int(gi))
    iso_buckets = [np.asarray(v, dtype=np.int64) for v in form_buckets.values() if len(v) >= 2]
    iso_mws = [int(round(float(store.mol_m0[b[0]]))) for b in iso_buckets]
    mw_arr = {k: np.asarray(v, dtype=np.int64) for k, v in mw_buckets.items()}
    b_probs = np.array([len(b) for b in iso_buckets], dtype=np.float64)
    b_probs /= b_probs.sum()

    model = SRMGTForwardV7().to(device)
    print(f"  SR-MGT v7 params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M (100% independent random init!)", flush=True)

    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    bs = max(16, (args.batch_size // 8) * 8)
    n_groups = bs // 8
    n_micro_per_ep = max(100, len(tr_idx) // bs)
    steps_per_ep = (n_micro_per_ep + args.grad_accum - 1) // args.grad_accum
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.08, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(2026)

    start_ep = 1
    best_score = -1.0
    if resume_ckpt.exists():
        rck = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(rck["state_dict"])
        opt.load_state_dict(rck["opt"])
        sched.load_state_dict(rck["sched"])
        best_score = float(rck.get("best_score", -1.0))
        start_ep = int(rck.get("epoch", 0)) + 1
        print(f"  [Resume] Resuming SR-MGT v7 from Ep {start_ep}/{args.epochs} (best_score={best_score:.5f})", flush=True)

    eye_bs = torch.eye(bs, dtype=torch.bool, device=device)

    if not (best_ckpt.exists() and not resume_ckpt.exists()):
        for ep in range(start_ep, args.epochs + 1):
            t_ep = time.time()
            model.train()
            opt.zero_grad(set_to_none=True)
            m_acc = {"rec": 0.0, "diff": 0.0, "qry": 0.0, "base": 0.0}

            for bi in range(n_micro_per_ep):
                mids = np.empty(bs, dtype=np.int64)
                is_pair = np.zeros(bs // 2, dtype=np.bool_)
                chosen_bs = rng.choice(len(iso_buckets), size=n_groups, replace=True, p=b_probs)
                for g_i in range(n_groups):
                    off = g_i * 8
                    if g_i == n_groups - 1 and rng.random() < 0.35:
                        mids[off : off + 8] = rng.choice(tr_idx, size=8, replace=False)
                        continue
                    b_id = int(chosen_bs[g_i])
                    b_mols = iso_buckets[b_id]
                    k_iso = min(6, len(b_mols))
                    iso_picks = rng.choice(b_mols, size=k_iso, replace=False)
                    for p_i in range(k_iso // 2):
                        is_pair[(off // 2) + p_i] = True
                    group = list(iso_picks)
                    need = 8 - len(group)
                    if need > 0:
                        mw_pool = mw_arr.get(iso_mws[b_id])
                        if mw_pool is not None and len(mw_pool) > len(group):
                            cand = mw_pool[~np.isin(mw_pool, group)]
                            if len(cand) >= need:
                                group.extend(rng.choice(cand, size=need, replace=False).tolist())
                            else:
                                group.extend(cand.tolist())
                        while len(group) < 8:
                            r_pick = int(rng.choice(tr_idx))
                            if r_pick not in group:
                                group.append(r_pick)
                    mids[off : off + 8] = group

                same_id = (mids[:, None] == mids[None, :])
                eligible = torch.from_numpy((~same_id) | np.eye(bs, dtype=np.bool_)).to(device)
                batch = store.make_batch_v6(mids, device)
                obs = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, mids)).to(device, non_blocking=True)
                obs = obs / obs.amax(dim=1, keepdim=True).clamp(min=1e-6)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pred = model(*batch)
                pred_f = pred.float()
                loss_v3, met_v3 = srmgt_v3_loss(pred_f, obs, mz_sqrt, torch.from_numpy(is_pair).to(device))
                loss_qry = v4core.retrieval_loss(obs, pred_f, positive=eye_bs, eligible=eligible, temperature=args.tau_query)
                loss_base = v4core.dominant_peak_loss(pred_f, obs, temperature=0.20, relative_band=0.90)
                loss = (loss_v3 + args.w_query * loss_qry + args.w_base * loss_base) / args.grad_accum

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    if torch.isfinite(loss):
                        loss.backward()

                if ((bi + 1) % args.grad_accum == 0) or (bi + 1 == n_micro_per_ep):
                    if use_scaler:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        if torch.isfinite(gn):
                            opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()

                m_acc["rec"] += met_v3["rec"]
                m_acc["diff"] += met_v3["diff"]
                m_acc["qry"] += float(loss_qry.item())
                m_acc["base"] += float(loss_base.item())

            va = evaluate_v6_diagnostics(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
            sel_sc = 0.45 * va["mean_cosine"] + 0.55 * va["single_query_isomer_top1"]
            mark = ""
            if sel_sc > best_score:
                best_score = sel_sc
                torch.save(model.state_dict(), best_ckpt)
                mark = "*"
            torch.save({"epoch": ep, "best_score": best_score, "state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, resume_ckpt)
            inv_n = 1.0 / n_micro_per_ep
            print(
                f"  SR-MGT v7 Ep {ep:2d}/{args.epochs} | rec={m_acc['rec']*inv_n:.4f} diff={m_acc['diff']*inv_n:.4f} "
                f"qry={m_acc['qry']*inv_n:.3f} base={m_acc['base']*inv_n:.3f} | "
                f"ValCos={va['mean_cosine']:.5f} | 1Q-IsoTop1={va['single_query_isomer_top1']*100:.2f}% | "
                f"DiffRatio={va['hard_diff_ratio_med']:.3f} | {time.time()-t_ep:.1f}s {mark}",
                flush=True,
            )

        if resume_ckpt.exists():
            resume_ckpt.unlink()

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    te = evaluate_v6_diagnostics(model, store, te_idx, indptr, mz, intensity, device, amp_dtype, max_eval=5000)
    print(f"\n=== [SR-MGT v7 Test 5k] MeanCos={te['mean_cosine']:.5f} | 1Q-IsomerTop1={te['single_query_isomer_top1']*100:.2f}% (n={te['single_query_isomer_n']}) | DiffRatio={te['hard_diff_ratio_med']:.3f} ===", flush=True)

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"
    preds_real = predict_smiles_v6(model, bde_t, rc_t, [d9_smi, d8_smi], device, amp_dtype)
    real_diag = {
        "delta9_297_314_ratio": round(float(preds_real[d9_smi][296] / max(preds_real[d9_smi][313], 1e-8)), 4),
        "delta8_297_314_ratio": round(float(preds_real[d8_smi][296] / max(preds_real[d8_smi][313], 1e-8)), 4),
        "delta9_peaks_rel100": {str(m): round(float(preds_real[d9_smi][m - 1] * 100.0), 1) for m in (43, 231, 271, 297, 313, 314, 356)},
        "delta8_peaks_rel100": {str(m): round(float(preds_real[d8_smi][m - 1] * 100.0), 1) for m in (43, 231, 271, 297, 313, 314, 356)},
    }
    print(f"  [Real v7 d9 vs d8] {json.dumps(real_diag)}", flush=True)

    report = {
        "model": "SR-MGT v7 (From-Scratch Layer-1 Quantum-Graph Transformer, 0% v3 warm-start)",
        "epochs": args.epochs,
        "elapsed_sec": round(time.time() - t0, 1),
        "test_5k": te,
        "real_d9_vs_d8": real_diag,
    }
    with open(out_dir / "srmgt_v7_verification.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved SR-MGT v7 verification report to {out_dir / 'srmgt_v7_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
