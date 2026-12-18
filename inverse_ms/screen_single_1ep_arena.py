"""
1-Epoch Rapid Screening Arena for Zero-FP PureGraph-RSE-Single (11.93M):
  Fairly benchmarks 6 bold physical/algorithmic ideas against an identical 1-epoch Control baseline:
    0_Control            : Exact baseline PureGraphRSESingle + original loss (48,000 mols, 1 ep)
    A_HardIsomerBatch    : 50% mined HARD near-isomer pairs (struct_cos >= 0.65) in every batch + stronger retrieval
    B_PeakRatio_FPPen    : Top-16 peak-pair log-ratio loss + asymmetric false-positive peak penalty (obs == 0)
    C_P2G_Perceptual     : Frozen Peak2Graph-LI v3 dense_branch differentiable perceptual distillation loss
    D_Depth3_Cascade     : Zero-init 3-stage fragmentation cascade (Primary -> Secondary -> Tertiary DAG)
    E_AlphaBeta_Resonance: Zero-init alpha-heteroatom (O/N/S lone pair) & beta-pi (C=C/aromatic) endpoint stabilization
    F_AtomPeakDecoder    : Zero-init direct Atom-to-Peak residual decoder (bypassing 512-dim global bottleneck)

  Evaluation (STRICTLY ZERO Test-400 touch!):
    - Val 2,500: ValCos, 1Q-IsoTop1, DiffRatio
    - Hard Near-Isomer Val (2,000 pairs = 4,000 queries, struct_cos >= 0.65): exact composite EI-MS HardIsoTop1
    - Real delta9-THCO vs delta8-THCO 297/314 ratio & contrast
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

import cut_edges
import rank_v31
import srmgt_v4_core as v4core
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_inverse_peak2graph_v3 import Peak2GraphLIv3
from train_srmgt_v3 import csr_to_dense_batch, srmgt_v3_loss
from train_srmgt_v8 import SRMGTv8DataStore
from train_puregraph_spd_quantum import compute_spd_batch, make_puregraph_batch, predict_smiles_puregraph
from train_puregraph_rse_single import PureGraphRSESingle, evaluate_single_diag
from train_pair_delta_hard import mine_hard_isomer_pairs


class PureGraphArenaModel(PureGraphRSESingle):
    """PureGraphRSESingle with optional zero-init architectural ideas D, E, F."""

    def __init__(self, idea: str = "0_Control", **kwargs):
        super().__init__(**kwargs)
        self.idea = idea
        # Idea D: Depth-3 Tertiary Fragmentation Cascade (zero-init residual gate)
        if idea == "D_Depth3_Cascade":
            self.d3_gate = nn.Parameter(torch.tensor(-3.5))  # sigmoid(-3.5) = 0.029 smooth start
            self.d3_stop_shift = nn.Parameter(torch.tensor(0.5))
        # Idea E: Alpha-Heteroatom & Beta-Pi Resonance Stabilization at cleavage endpoints
        if idea == "E_AlphaBeta_Resonance":
            self.ab_charge_proj = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 1))
            self.ab_cleave_proj = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 1))
            for h in (self.ab_charge_proj, self.ab_cleave_proj):
                nn.init.zeros_(h[-1].weight)
                nn.init.zeros_(h[-1].bias)
        # Idea F: Direct Atom-to-Peak Residual Decoder (bypasses 512-dim global bottleneck!)
        if idea == "F_AtomPeakDecoder":
            self.atom_to_pk_q = nn.Sequential(nn.Linear(self.d_model, 64), nn.SiLU(), nn.Linear(64, 64))
            self.mz_bank = nn.Parameter(torch.randn(self.spec_dim, 64) * 0.02)
            self.atom_pk_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        atom_feat, adj_code, atom_mask, frag_mask, frag_valid, frag_m1, frag_m2,
        mol_m0, mol_formula, atom_xh_bde, mol_ie, atom_rc, frag_exact_cuts, frag_exact_q,
    ) -> torch.Tensor:
        if self.idea not in ("D_Depth3_Cascade", "E_AlphaBeta_Resonance", "F_AtomPeakDecoder"):
            return super().forward(
                atom_feat, adj_code, atom_mask, frag_mask, frag_valid, frag_m1, frag_m2,
                mol_m0, mol_formula, atom_xh_bde, mol_ie, atom_rc, frag_exact_cuts, frag_exact_q,
            )

        B, N, _ = atom_feat.shape
        K = frag_mask.shape[1]
        device = atom_feat.device
        spd = compute_spd_batch(adj_code, atom_mask, max_dist=15)

        z_idx = atom_feat[..., 0].long().clamp(0, 15)
        deg_idx = atom_feat[..., 1].long().clamp(0, 7)
        h_idx = atom_feat[..., 3].long().clamp(0, 4)
        hyb_idx = atom_feat[..., 4].long().clamp(0, 7)
        ring_idx = atom_feat[..., 7].long().clamp(0, 15)

        has_h_a = (atom_feat[..., 3] > 0) & atom_mask
        q0_a = atom_rc[..., 0].float() * atom_mask.float()
        dq_a = atom_rc[..., 1].float() * atom_mask.float()
        xh_dw_a = atom_rc[..., 2].float().masked_fill(~atom_mask, 0.0)
        cat_de_raw = atom_rc[..., 3].float().masked_fill(~has_h_a, 40.0)
        cat_de_n = ((cat_de_raw - 27.5) / 2.0).clamp(-4.0, 6.0)
        axh_bde = atom_xh_bde.float().masked_fill(~atom_mask, 125.0)
        axh_bde_n = ((axh_bde - 95.0) / 20.0).clamp(-3.0, 2.0)

        cont = torch.stack(
            [
                atom_feat[..., 1].float() / 4.0, (atom_feat[..., 2].float() - 2.0),
                atom_feat[..., 3].float() / 4.0, atom_feat[..., 5].float(),
                atom_feat[..., 6].float(), atom_feat[..., 8].float() / 100.0,
                atom_feat[..., 9].float() / 40.0, atom_feat[..., 10].float() / 6.0,
                atom_feat[..., 11].float(), atom_feat[..., 12].float(),
                (atom_feat[..., 13].float() > 0).float(),
                q0_a * 3.0, dq_a * 5.0, xh_dw_a * 20.0, cat_de_n, axh_bde_n,
            ],
            dim=-1,
        )
        ha = self.atom_in(
            torch.cat(
                [self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx), self.deg_emb(deg_idx), self.h_emb(h_idx), self.atom_cont_proj(cont)],
                dim=-1,
            )
        )
        ha = ha * atom_mask.unsqueeze(-1).to(ha.dtype)

        adj_bin = (adj_code > 0).to(ha.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        bond_hist = F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(ha.dtype)
        bond_hist = (bond_hist * atom_mask[:, None, :, None].to(ha.dtype)).sum(dim=2)
        bond_ctx = self.bond_hist_proj(bond_hist)
        for l_idx in range(2):
            nbr = (torch.bmm(adj_bin, self.mpnn_msg[l_idx](ha)) + bond_ctx) / deg
            ha = (ha + self.mpnn_upd[l_idx](torch.cat([ha, nbr], dim=-1))) * atom_mask.unsqueeze(-1).to(ha.dtype)

        for layer in self.layers:
            ha = layer(ha, spd, adj_code, atom_mask)

        q_tok = self.readout(ha, atom_mask).reshape(B, -1)
        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(ha.dtype)
        h_mean = ha.sum(dim=1) / denom
        h_max = ha.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(dim=1).values
        mol_ie_n = ((mol_ie.float() - 12.0) / 3.0).clamp(-4.0, 4.0)
        mol_meta = torch.cat([mol_formula.float() / 20.0, mol_ie_n.unsqueeze(-1), mol_m0.float().unsqueeze(-1) / 500.0], dim=-1).to(ha.dtype)
        h_fused = self.global_proj(torch.cat([q_tok, h_mean, h_max, mol_meta], dim=-1))
        hg = self.g_ctx_proj(h_fused)

        with torch.amp.autocast("cuda", enabled=False):
            ha32 = ha.float()
            hg32 = hg.float()
            m_f = frag_mask.float()
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            sz_f = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            sz_c = m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_f = torch.bmm(m_f, ha32) / sz_f
            h_c = torch.bmm(m_c, ha32) / sz_c

            f_dq_sum = torch.bmm(m_f, dq_a.unsqueeze(-1)).squeeze(-1)
            c_dq_sum = torch.bmm(m_c, dq_a.unsqueeze(-1)).squeeze(-1)
            f_dq_max = dq_a.unsqueeze(1).masked_fill(m_f < 0.5, -1.0).amax(dim=-1)
            c_dq_max = dq_a.unsqueeze(1).masked_fill(m_c < 0.5, -1.0).amax(dim=-1)
            f_q0_mean = torch.bmm(m_f, q0_a.unsqueeze(-1)).squeeze(-1) / sz_f.squeeze(-1)
            c_q0_mean = torch.bmm(m_c, q0_a.unsqueeze(-1)).squeeze(-1) / sz_c.squeeze(-1)
            f_cat_min = (cat_de_raw.unsqueeze(1).masked_fill(m_f < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0
            c_cat_min = (cat_de_raw.unsqueeze(1).masked_fill(m_c < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0
            f_xh_dw = xh_dw_a.unsqueeze(1).masked_fill(m_f < 0.5, 0.0).amin(dim=-1) * 20.0
            c_xh_dw = xh_dw_a.unsqueeze(1).masked_fill(m_c < 0.5, 0.0).amin(dim=-1) * 20.0
            f_xh_n = (axh_bde.unsqueeze(1).masked_fill(m_f < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0
            c_xh_n = (axh_bde.unsqueeze(1).masked_fill(m_c < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0

            cu = torch.stack([frag_exact_cuts[..., 0], frag_exact_cuts[..., 2]], dim=-1).long().clamp(0, N - 1)
            cv = torch.stack([frag_exact_cuts[..., 1], frag_exact_cuts[..., 3]], dim=-1).long().clamp(0, N - 1)
            nc = frag_exact_cuts[..., 4].long()
            cval = torch.stack([nc >= 1, nc >= 2], dim=-1) & frag_valid.unsqueeze(-1)

            bi = torch.arange(B, device=device).view(B, 1, 1)
            ki = torch.arange(K, device=device).view(1, K, 1)
            bc = adj_code[bi, cu, cv].long().clamp(0, 8)
            bo = F.one_hot(bc, num_classes=9).float()
            ha_u, ha_v = ha32[bi, cu], ha32[bi, cv]
            bde2 = (frag_exact_q[..., 0:2].float() - 90.0) / 25.0
            wbo2 = (frag_exact_q[..., 2:4].float() - 1.0) * 2.0
            dwbo2 = frag_exact_q[..., 4:6].float() * 15.0

            e_in = torch.cat([ha_u + ha_v, (ha_u - ha_v).abs(), bo, bde2.unsqueeze(-1), wbo2.unsqueeze(-1), dwbo2.unsqueeze(-1)], dim=-1)
            e_pool = cut_edges.pool_edges(self.cut_edge_mlp(e_in), cval)

            u_in_f = m_f[bi, ki, cu] > 0.5
            f_end = torch.where(u_in_f, cu, cv)
            c_end = torch.where(u_in_f, cv, cu)

            f_end_rse = cut_edges.masked_min(axh_bde_n[bi, f_end], cval, -1)
            c_end_rse = cut_edges.masked_min(axh_bde_n[bi, c_end], cval, -1)
            f_end_cat = cut_edges.masked_min(cat_de_n[bi, f_end], cval, -1)
            c_end_cat = cut_edges.masked_min(cat_de_n[bi, c_end], cval, -1)
            f_end_dq = -cut_edges.masked_min(-dq_a[bi, f_end] * 5.0, cval, -1)
            c_end_dq = -cut_edges.masked_min(-dq_a[bi, c_end] * 5.0, cval, -1)
            f_end_xhdw = cut_edges.masked_min(xh_dw_a[bi, f_end] * 20.0, cval, -1)
            c_end_xhdw = cut_edges.masked_min(xh_dw_a[bi, c_end] * 20.0, cval, -1)

            cut_wbo0 = cut_edges.masked_min(wbo2, cval, -1)
            cut_dwbo = cut_edges.masked_min(dwbo2, cval, -1)
            cut_bde_n = cut_edges.masked_min(bde2, cval, -1)
            hg_exp = hg32.unsqueeze(1).expand(-1, K, -1)

            cleave_q = torch.stack([cut_wbo0, cut_dwbo, (f_dq_sum - c_dq_sum).abs(), (f_cat_min - c_cat_min).abs(), cut_bde_n, (f_xh_n - c_xh_n).abs()], dim=-1)
            cleave_logit = self.cleave_head(torch.cat([h_f + h_c, (h_f - h_c).abs(), hg_exp, e_pool, cleave_q], dim=-1)).squeeze(-1)
            rse_cleave_in = torch.stack(
                [
                    torch.minimum(f_end_cat, c_end_cat), torch.minimum(f_end_rse, c_end_rse),
                    f_end_rse + c_end_rse, f_end_cat + c_end_cat,
                    (f_end_cat - c_end_cat).abs(), (f_end_rse - c_end_rse).abs(),
                    torch.maximum(f_end_dq, c_end_dq), torch.minimum(f_end_xhdw, c_end_xhdw),
                ],
                dim=-1,
            )
            cleave_logit = cleave_logit + self.rse_cleave_proj(rse_cleave_in).squeeze(-1)

            # Idea E: Alpha-Heteroatom (O/N/S lone pair) & Beta-Pi (double/aromatic) stabilization!
            if self.idea == "E_AlphaBeta_Resonance":
                # Heteroatom indicator (N=1, O=2, S=5 in ATOM_TO_IDX) & pi-bond/aromatic indicator per atom
                is_het = ((z_idx == 1) | (z_idx == 2) | (z_idx == 5)).float() * atom_mask.float()
                is_pi = ((atom_feat[..., 5] > 0) | ((adj_code == 2) | (adj_code == 3) | (adj_code == 4) | (adj_code == 6) | (adj_code == 7) | (adj_code == 8)).any(dim=-1)).float() * atom_mask.float()
                adj1 = (spd == 1).float()
                adj2 = (spd == 2).float()
                alpha_het = torch.bmm(adj1, is_het.unsqueeze(-1)).squeeze(-1).clamp(0.0, 3.0) / 2.0
                alpha_pi = torch.bmm(adj1, is_pi.unsqueeze(-1)).squeeze(-1).clamp(0.0, 3.0) / 2.0
                beta_pi = torch.bmm(adj2, is_pi.unsqueeze(-1)).squeeze(-1).clamp(0.0, 4.0) / 3.0

                f_ahet = -cut_edges.masked_min(-alpha_het[bi, f_end], cval, -1)
                c_ahet = -cut_edges.masked_min(-alpha_het[bi, c_end], cval, -1)
                f_api = -cut_edges.masked_min(-alpha_pi[bi, f_end], cval, -1)
                c_api = -cut_edges.masked_min(-alpha_pi[bi, c_end], cval, -1)
                f_bpi = -cut_edges.masked_min(-beta_pi[bi, f_end], cval, -1)
                c_bpi = -cut_edges.masked_min(-beta_pi[bi, c_end], cval, -1)

                ab_cl = torch.stack([f_ahet + c_ahet, f_api + c_api, f_bpi + c_bpi, (f_ahet - c_ahet).abs(), (f_api - c_api).abs(), (f_bpi - c_bpi).abs()], dim=-1)
                cleave_logit = cleave_logit + self.ab_cleave_proj(ab_cl).squeeze(-1)

            raw_pi = F.softplus(cleave_logit) * frag_valid.float()

            mol_min_dwbo = cut_edges.masked_min(cut_dwbo, frag_valid, -1)
            mol_max_dq = dq_a.masked_fill(~atom_mask, -1.0).amax(dim=-1) * 5.0
            mol_min_xh = (axh_bde.amin(dim=-1) - 95.0) / 20.0
            mol_logit = self.mol_ion_head(torch.cat([hg32, mol_m0.float().unsqueeze(-1) / 500.0, mol_ie_n.unsqueeze(-1), mol_min_dwbo.unsqueeze(-1), mol_max_dq.unsqueeze(-1), mol_min_xh.unsqueeze(-1)], dim=-1)).squeeze(-1)
            raw_mol = F.softplus(mol_logit)

            total_prim = raw_mol + raw_pi.sum(dim=-1) + 1e-6
            mol_flux = raw_mol / total_prim
            pi_k = raw_pi / total_prim.unsqueeze(-1)

            phi_f = self.charge_pot(torch.cat([h_f, hg_exp, torch.stack([f_dq_sum, f_dq_max * 5.0, f_q0_mean * 3.0, f_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp, torch.stack([c_dq_sum, c_dq_max * 5.0, c_q0_mean * 3.0, c_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            phi_f = phi_f + self.rse_charge_proj(torch.stack([f_end_cat, f_end_dq, c_end_rse, f_end_rse, f_end_xhdw, c_end_xhdw], dim=-1)).squeeze(-1)
            phi_c = phi_c + self.rse_charge_proj(torch.stack([c_end_cat, c_end_dq, f_end_rse, c_end_rse, c_end_xhdw, f_end_xhdw], dim=-1)).squeeze(-1)
            if self.idea == "E_AlphaBeta_Resonance":
                phi_f = phi_f + self.ab_charge_proj(torch.stack([f_ahet, f_api, f_bpi, c_ahet, c_api, c_bpi], dim=-1)).squeeze(-1)
                phi_c = phi_c + self.ab_charge_proj(torch.stack([c_ahet, c_api, c_bpi, f_ahet, f_api, f_bpi], dim=-1)).squeeze(-1)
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
            e_pool_2k = torch.cat([e_pool, e_pool], dim=1)
            hg_2k = hg32.unsqueeze(1).expand(-1, 2 * K, -1)

            stop_logits = self.surv_head(
                torch.cat([h_all, hg_2k, e_pool_2k, mass_all.float().unsqueeze(-1) / 500.0, torch.stack([self_dq_2k, self_xhdw_2k, cut_dw_2k, self_xhb_2k], dim=-1)], dim=-1)
            ).squeeze(-1)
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

            # Idea D: Depth-3 Tertiary Fragmentation Cascade (Secondary -> Tertiary hop!)
            if self.idea == "D_Depth3_Cascade":
                ret3, ch3, nl3, nld3 = v4core.route_step(
                    mass=mass_all, valid=valid_all, flow=children,
                    stop_logits=stop_logits + self.d3_stop_shift, edge_logits=edge_logits,
                    edge_mask=edge_mask, secondary_logits=sec_nl_logits,
                    lo=12, hi=self.spec_dim,
                )
                g3 = torch.sigmoid(self.d3_gate)
                final_all = retained + (1.0 - g3) * children + g3 * (ret3 + ch3)
                nl_losses_extra = g3 * nl3
            else:
                nl_losses_extra = None

            elem_oh = torch.stack(
                [(z_idx == 0).float(), (z_idx == 6).float(), (z_idx == 7).float(), (z_idx == 5).float(), (z_idx == 9).float()],
                dim=-1,
            ) * atom_mask.unsqueeze(-1).float()
            iso_all = self._iso_env(torch.bmm(m_all, elem_oh))
            dh_all = F.softmax(self.dh_head(torch.cat([h_all, hg_2k, torch.stack([self_xhdw_2k, part_xhdw_2k, self_dq_2k, self_xhb_2k], dim=-1)], dim=-1)), dim=-1)

            routed = torch.zeros((B, self.spec_dim), device=device, dtype=torch.float32)
            w_all = final_all.unsqueeze(-1).unsqueeze(-1) * dh_all.unsqueeze(-1) * iso_all.unsqueeze(-2)
            mz_all = mass_all.unsqueeze(-1).unsqueeze(-1) + self.dh_offsets.view(1, 1, 7, 1) + self.iso_shifts.view(1, 1, 1, 3)
            ok_all = (mz_all >= 1) & (mz_all <= self.spec_dim)
            routed.scatter_add_(1, (mz_all - 1).clamp(0, self.spec_dim - 1).reshape(B, -1), (w_all * ok_all.float()).reshape(B, -1))
            routed.scatter_add_(1, (nl_dest - 1).clamp(0, self.spec_dim - 1).reshape(B, -1), nl_losses.reshape(B, -1))
            if nl_losses_extra is not None:
                routed.scatter_add_(1, (nld3 - 1).clamp(0, self.spec_dim - 1).reshape(B, -1), nl_losses_extra.reshape(B, -1))

            mol_iso = self._iso_env(elem_oh.sum(dim=1))
            m0_mz = mol_m0.round().long().unsqueeze(-1) + self.iso_shifts.view(1, 3)
            ok_m0 = (m0_mz >= 1) & (m0_mz <= self.spec_dim)
            routed.scatter_add_(1, (m0_mz - 1).clamp(0, self.spec_dim - 1), mol_flux.unsqueeze(-1) * mol_iso * ok_m0.float())
            routed_norm = routed / routed.amax(dim=-1, keepdim=True).clamp(min=1e-6)

        hf32 = h_fused.float()
        y_direct = F.softplus(self.head_direct(hf32))
        if self.idea == "F_AtomPeakDecoder":
            # Direct atom-to-m/z attention residual bypassing 512-dim bottleneck!
            aq = self.atom_to_pk_q(ha.float())  # (B, N, 64)
            logits_ap = torch.einsum("bnd,md->bnm", aq, self.mz_bank.float()) / 8.0
            logits_ap = logits_ap.masked_fill(~atom_mask.unsqueeze(-1), -1e4)
            y_ap = F.softplus(logits_ap.amax(dim=1))
            y_direct = y_direct + torch.tanh(self.atom_pk_gate).float() * y_ap

        y_nl_raw = F.softplus(self.head_nl(hf32))
        m0_f = mol_m0.float().unsqueeze(1)
        idx_nl = (m0_f - self.mz_grid.unsqueeze(0)).round().long()
        valid_nl = (idx_nl >= 1) & (idx_nl <= self.spec_dim)
        y_nl = torch.gather(y_nl_raw, 1, (idx_nl - 1).clamp(0, self.spec_dim - 1)) * valid_nl.float()

        gates = F.softmax(self.pathway_gate(hf32).view(B, self.spec_dim, 3), dim=-1)
        routed_eff = F.softplus(self.route_gain).float() * routed_norm
        pred = gates[..., 0] * routed_eff + gates[..., 1] * y_nl + gates[..., 2] * y_direct
        return pred * (self.mz_grid.unsqueeze(0) <= (m0_f + 4.5)).float()


def peak_ratio_and_fp_loss(pred: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Idea B: Top-16 peak-pair log-intensity ratio loss + asymmetric false-positive peak penalty."""
    p_n = pred / pred.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    o_n = obs / obs.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    # 1. Top-16 observed peaks pairwise log-ratio consistency
    vals, idx = torch.topk(o_n, k=16, dim=-1)  # (B, 16)
    lp = torch.log(torch.gather(p_n, 1, idx) + 0.01)
    lo = torch.log(vals + 0.01)
    valid_pk = (vals > 0.02).float()
    pair_w = valid_pk.unsqueeze(2) * valid_pk.unsqueeze(1)
    diff_p = lp.unsqueeze(2) - lp.unsqueeze(1)
    diff_o = lo.unsqueeze(2) - lo.unsqueeze(1)
    l_ratio = (torch.abs(diff_p - diff_o) * pair_w).sum(dim=(1, 2)) / pair_w.sum(dim=(1, 2)).clamp(min=1.0)
    # 2. Asymmetric false-positive penalty where obs == 0
    zero_mask = (o_n < 1e-4).float()
    l_fp = (F.relu(p_n - 0.015) * zero_mask).sum(dim=-1) / zero_mask.sum(dim=-1).clamp(min=1.0)
    return 0.08 * l_ratio.mean() + 2.5 * l_fp.mean()


@torch.no_grad()
def eval_hard_val_pairs(model, store, hard_val_pairs: np.ndarray, indptr, mz, intensity, device, amp_dtype) -> float:
    """Evaluate exact composite EI-MS single-query Top-1 on 2,000 HARD near-isomer Val pairs (4,000 queries!)."""
    model.eval()
    uniq = np.unique(hard_val_pairs.ravel())
    id_to_pos = {int(u): i for i, u in enumerate(uniq)}
    preds = np.zeros((len(uniq), 1000), dtype=np.float32)
    trues = np.zeros((len(uniq), 1000), dtype=np.float32)
    for st in range(0, len(uniq), 96):
        ed = min(len(uniq), st + 96)
        b = make_puregraph_batch(store, uniq[st:ed], device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            p = model(*b)
        pf = p.float().cpu().numpy()
        preds[st:ed] = pf / np.maximum(pf.max(axis=1, keepdims=True), 1e-8)
        tr = csr_to_dense_batch(indptr, mz, intensity, uniq[st:ed])
        trues[st:ed] = tr / np.maximum(tr.max(axis=1, keepdims=True), 1e-8)

    w_v = np.array([0.35, 0.35, 0.30])
    hits, tot = 0, 0
    for a, b_id in hard_val_pairs:
        pa, pb = id_to_pos[int(a)], id_to_pos[int(b_id)]
        pair_p = np.stack([preds[pa], preds[pb]], axis=0)
        sc_a = rank_v31.views(trues[pa], pair_p) @ w_v
        sc_b = rank_v31.views(trues[pb], pair_p) @ w_v
        hits += int(sc_a[0] > sc_a[1]) + int(sc_b[1] > sc_b[0])
        tot += 2
    return round(hits / max(tot, 1), 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--base-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_1ep_arena")
    parser.add_argument("--n-micro", type=int, default=500, help="500 micro-batches x 96 = 48,000 mols (~3.5-4 min/idea)")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"
    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [NExtIMS 1-Epoch Rapid Screening Arena (Zero-FP Single Model)] ({device}) ===", flush=True)
    store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]

    tr_idx = np.where((splits == "train") & (store.mol_valid > 0))[0]
    va_idx = np.where((splits == "validation") & (store.mol_valid > 0))[0]

    # Mine HARD near-isomer pairs (struct_cos >= 0.65) for Train (Idea A) & Val (Benchmark!)
    hard_tr_pairs = mine_hard_isomer_pairs(store, tr_idx, min_struct_sim=0.65, max_pairs=80000)
    hard_va_pairs = mine_hard_isomer_pairs(store, va_idx, min_struct_sim=0.65, max_pairs=2000)
    print(f"  Hard pairs ready: Train={len(hard_tr_pairs):,} | Val={len(hard_va_pairs):,} (4,000 hard isomer queries!)", flush=True)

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

    # Load frozen teachers for real d9/d8 diagnostic & frozen Peak2Graph dense branch for Idea C
    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()

    p2g = Peak2GraphLIv3().to(device)
    p2g.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    p2g.eval()
    p2g_dense = p2g.spec_enc.dense_branch
    for p in p2g_dense.parameters():
        p.requires_grad_(False)

    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"
    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    bs = 96
    grad_accum = 2
    n_groups = bs // 8
    eye_bs = torch.eye(bs, dtype=torch.bool, device=device)
    base_sd = torch.load(args.base_ckpt, map_location=device, weights_only=True)

    # First evaluate Ep 0 (Base checkpoint before any 1-ep fine-tuning)
    m0 = PureGraphArenaModel("0_Control").to(device)
    m0.load_state_dict(base_sd, strict=True)
    va0 = evaluate_single_diag(m0, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
    hv0 = eval_hard_val_pairs(m0, store, hard_va_pairs, indptr, mz, intensity, device, amp_dtype)
    p0 = predict_smiles_puregraph(m0, bde_t, rc_t, [d9_smi, d8_smi], device, amp_dtype)
    r9_0 = float(p0[d9_smi][296] / max(p0[d9_smi][313], 1e-8))
    r8_0 = float(p0[d8_smi][296] / max(p0[d8_smi][313], 1e-8))
    print(f"  [Ep 0 Base         ] ValCos={va0['mean_cosine']:.5f} | 1Q-Iso={va0['single_query_isomer_top1']*100:.2f}% | HardIso={hv0*100:.2f}% | d9/d8={r9_0:.3f}/{r8_0:.3f} ({r9_0/max(r8_0,1e-6):.2f}x)", flush=True)
    del m0
    torch.cuda.empty_cache()

    ideas = [
        "0_Control",
        "A_HardIsomerBatch",
        "B_PeakRatio_FPPen",
        "C_P2G_Perceptual",
        "D_Depth3_Cascade",
        "E_AlphaBeta_Resonance",
        "F_AtomPeakDecoder",
    ]
    results = {
        "Ep0_Base": {
            **va0,
            "hard_val_iso_top1": hv0,
            "d9_297_314": round(r9_0, 4),
            "d8_297_314": round(r8_0, 4),
            "d9_d8_contrast": round(r9_0 / max(r8_0, 1e-6), 2),
        }
    }

    for idea in ideas:
        t_i = time.time()
        torch.manual_seed(2028)
        rng = np.random.default_rng(2028)
        model = PureGraphArenaModel(idea=idea).to(device)
        model.load_state_dict(base_sd, strict=False)
        model.train()

        steps = (args.n_micro + grad_accum - 1) // grad_accum
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps + 2, pct_start=0.10, anneal_strategy="cos")
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        opt.zero_grad(set_to_none=True)

        for bi in range(args.n_micro):
            mids = np.empty(bs, dtype=np.int64)
            is_pair = np.zeros(bs // 2, dtype=np.bool_)

            if idea == "A_HardIsomerBatch":
                # First half (48 mols = 24 pairs) strictly from HARD near-isomers (struct_cos >= 0.65)!
                hp_idx = rng.integers(0, len(hard_tr_pairs), size=24)
                for pi, hpi in enumerate(hp_idx):
                    mids[2 * pi] = hard_tr_pairs[hpi, 0]
                    mids[2 * pi + 1] = hard_tr_pairs[hpi, 1]
                    is_pair[pi] = True
                start_g = 6
            else:
                start_g = 0

            chosen_bs = rng.choice(len(iso_buckets), size=n_groups, replace=True, p=b_probs)
            for g_i in range(start_g, n_groups):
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
            batch = make_puregraph_batch(store, mids, device)
            obs = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, mids)).to(device, non_blocking=True)
            obs = obs / obs.amax(dim=1, keepdim=True).clamp(min=1e-6)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(*batch)
            pred_f = pred.float()
            loss_v3, _ = srmgt_v3_loss(pred_f, obs, mz_sqrt, torch.from_numpy(is_pair).to(device))
            tau_q = 0.035 if idea == "A_HardIsomerBatch" else 0.04
            w_q = 0.05 if idea == "A_HardIsomerBatch" else 0.025
            loss_qry = v4core.retrieval_loss(obs, pred_f, positive=eye_bs, eligible=eligible, temperature=tau_q)
            loss_base = v4core.dominant_peak_loss(pred_f, obs, temperature=0.20, relative_band=0.90)
            loss = loss_v3 + w_q * loss_qry + 0.003 * loss_base

            if idea == "B_PeakRatio_FPPen":
                loss = loss + peak_ratio_and_fp_loss(pred_f, obs)
            elif idea == "C_P2G_Perceptual":
                p_n = pred_f / pred_f.amax(dim=-1, keepdim=True).clamp(min=1e-6)
                with torch.no_grad():
                    h_obs = F.normalize(p2g_dense(obs), dim=-1)
                h_pred = F.normalize(p2g_dense(p_n), dim=-1)
                loss = loss + 0.12 * (1.0 - (h_pred * h_obs).sum(dim=-1)).mean()

            loss = loss / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                if torch.isfinite(loss):
                    loss.backward()

            if ((bi + 1) % grad_accum == 0) or (bi + 1 == args.n_micro):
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

        va = evaluate_single_diag(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
        hv = eval_hard_val_pairs(model, store, hard_va_pairs, indptr, mz, intensity, device, amp_dtype)
        pr = predict_smiles_puregraph(model, bde_t, rc_t, [d9_smi, d8_smi], device, amp_dtype)
        r9 = float(pr[d9_smi][296] / max(pr[d9_smi][313], 1e-8))
        r8 = float(pr[d8_smi][296] / max(pr[d8_smi][313], 1e-8))
        dt = time.time() - t_i

        torch.save(model.state_dict(), out_dir / f"{idea}.pt")
        results[idea] = {
            **va,
            "hard_val_iso_top1": hv,
            "d9_297_314": round(r9, 4),
            "d8_297_314": round(r8, 4),
            "d9_d8_contrast": round(r9 / max(r8, 1e-6), 2),
            "elapsed_sec": round(dt, 1),
        }
        c_hv = results["0_Control"]["hard_val_iso_top1"] if "0_Control" in results else hv0
        c_vc = results["0_Control"]["mean_cosine"] if "0_Control" in results else va0["mean_cosine"]
        print(
            f"  [{idea:21s}] ValCos={va['mean_cosine']:.5f} ({va['mean_cosine']-c_vc:+.5f}) | "
            f"1Q-Iso={va['single_query_isomer_top1']*100:.2f}% | "
            f"HardIso={hv*100:.2f}% ({(hv-c_hv)*100:+.2f}pt) | "
            f"d9/d8={r9:.3f}/{r8:.3f} ({r9/max(r8,1e-6):.2f}x) | {dt:.1f}s",
            flush=True,
        )
        del model, opt, sched, scaler
        torch.cuda.empty_cache()

    rep = {"total_elapsed_sec": round(time.time() - t_all, 1), "results": results}
    out_json = out_dir / "arena_1ep_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"\nSaved 1-Epoch Screening Arena results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
