"""
NExtIMS PureGraph-QET-Single:
  Universal Even-Electron (EE: F+ + R.) vs Odd-Electron (OE: [M-NL]+. + NL) QET-Boltzmann Competition!
  Zero compound-specific rules, Zero 10,430-dim Fingerprints, 100% Single Model (11.9M):
    1. Exact Hess's-Law Even-Electron Cleavage Energy DeltaE_EE(k, side) in eV:
         DeltaE_EE = BDE_cut(eV) + (Cat_dE_min_{SPD<=3}(side) - 27.5)
                     + 0.5 * (XH_BDE_min_{SPD<=3}(side) - 95.0) / 23.0605
                     - (IE(M) - 12.0)
       (Measures whether a cleaved fragment has a thermodynamically favorable carbocation sink &
        labile H-shift donor within 3 bonds of the cleaved atom!)
    2. Monotone QET-Boltzmann Physical Competition (beta = softplus(w_beta) > 0, universal across all 205k mols!):
         - Even-electron (dh == 0) cleavage flux receives -beta_ee * DeltaE_EE
         - Odd-electron H-rearrangement (dh != 0) & neutral-loss (y_nl) do NOT receive Cat_dE stabilization;
           instead, they compete directly against the molecule's best EE pathway via a monotone Boltzmann gate!
    3. Combines the 3 verified winners from the 1-epoch Arena:
         A (Hard Near-Isomer Batching) + B (Top-16 Peak-Ratio + FP Penalty) + F (AtomPeakDecoder).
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
import srmgt_v4_core as v4core
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_srmgt_v3 import csr_to_dense_batch, srmgt_v3_loss
from train_srmgt_v8 import SRMGTv8DataStore
from train_puregraph_spd_quantum import compute_spd_batch, make_puregraph_batch, predict_smiles_puregraph
from train_puregraph_rse_single import PureGraphRSESingle, evaluate_single_diag
from train_pair_delta_hard import mine_hard_isomer_pairs
from screen_single_1ep_arena import peak_ratio_and_fp_loss, eval_hard_val_pairs


class PureGraphQETSingle(PureGraphRSESingle):
    """Zero-FP Single Model with Universal Even-Electron vs Odd-Electron QET-Boltzmann Physics."""

    def __init__(self, d_model: int = 256, n_layers: int = 6, n_heads: int = 8, spec_dim: int = 1000, dropout: float = 0.10):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads, spec_dim=spec_dim, dropout=dropout)

        # Smooth warm-start positive inverse temperatures beta = softplus(w) > 0 (QET/RRKM monotone physics!)
        self.qet_beta_cleave = nn.Parameter(torch.tensor(-2.5))  # softplus(-2.5) = 0.079 smooth start
        self.qet_beta_dh = nn.Parameter(torch.tensor(-2.5))      # eV^-1: lower DeltaE_EE -> favors dh=0 (EE)
        self.qet_beta_nl = nn.Parameter(torch.tensor(-2.5))      # eV^-1: lower min DeltaE_EE -> suppresses y_nl
        self.qet_ee_ref = nn.Parameter(torch.tensor(3.5))        # universal reference threshold in eV

        # Winner F from 1-epoch Arena: Direct Atom-to-Peak Residual Decoder
        self.atom_to_pk_q = nn.Sequential(nn.Linear(self.d_model, 64), nn.SiLU(), nn.Linear(64, 64))
        self.mz_bank = nn.Parameter(torch.randn(self.spec_dim, 64) * 0.02)
        self.atom_pk_gate = nn.Parameter(torch.zeros(1))

        self.use_qet = True  # Toggle for 1-to-1 causal ablation!

    def forward(
        self,
        atom_feat, adj_code, atom_mask, frag_mask, frag_valid, frag_m1, frag_m2,
        mol_m0, mol_formula, atom_xh_bde, mol_ie, atom_rc, frag_exact_cuts, frag_exact_q,
    ) -> torch.Tensor:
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
            bde_raw2 = frag_exact_q[..., 0:2].float()  # kcal/mol
            bde2 = (bde_raw2 - 90.0) / 25.0
            wbo2 = (frag_exact_q[..., 2:4].float() - 1.0) * 2.0
            dwbo2 = frag_exact_q[..., 4:6].float() * 15.0

            e_in = torch.cat([ha_u + ha_v, (ha_u - ha_v).abs(), bo, bde2.unsqueeze(-1), wbo2.unsqueeze(-1), dwbo2.unsqueeze(-1)], dim=-1)
            e_pool = cut_edges.pool_edges(self.cut_edge_mlp(e_in), cval)

            u_in_f = m_f[bi, ki, cu] > 0.5
            f_end = torch.where(u_in_f, cu, cv)  # (B, K, 2)
            c_end = torch.where(u_in_f, cv, cu)  # (B, K, 2)

            # === UNIVERSAL HESS'S-LAW EVEN-ELECTRON REACTION ENERGY DeltaE_EE (in eV!) ===
            # For every atom i, find the best carbocation sink & weakest X-H bond within SPD <= 3 (1,4-H-shift reach!)
            near3 = (spd <= 3) & atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)  # (B, N, N)
            loc_cat3 = cat_de_raw.unsqueeze(1).masked_fill(~near3, 40.0).amin(dim=-1)  # (B, N) in eV
            loc_xh3 = axh_bde.unsqueeze(1).masked_fill(~near3, 125.0).amin(dim=-1)     # (B, N) in kcal/mol

            # Evaluate at the exact cleaved endpoints f_end (Fragment F) and c_end (Complement C)
            f_loc_cat = cut_edges.masked_min(loc_cat3[bi, f_end], cval, -1).clamp(24.0, 32.0)  # (B, K) eV
            c_loc_cat = cut_edges.masked_min(loc_cat3[bi, c_end], cval, -1).clamp(24.0, 32.0)  # (B, K) eV
            f_loc_xh = cut_edges.masked_min(loc_xh3[bi, f_end], cval, -1).clamp(75.0, 115.0)   # (B, K) kcal
            c_loc_xh = cut_edges.masked_min(loc_xh3[bi, c_end], cval, -1).clamp(75.0, 115.0)   # (B, K) kcal

            bde_sum_ev = (bde_raw2 * cval.float()).sum(dim=-1) / 23.0605  # total cut bond energy in eV!
            ie_shift = (mol_ie.float() - 12.0).unsqueeze(1)  # (B, 1) eV
            # DeltaE_EE (eV): lower = thermodynamically MORE favorable even-electron carbocation cleavage!
            dE_ee_f = torch.nan_to_num(bde_sum_ev + (f_loc_cat - 27.5) + 0.5 * (f_loc_xh - 95.0) / 23.0605 - ie_shift, nan=3.5).clamp(0.0, 10.0)
            dE_ee_c = torch.nan_to_num(bde_sum_ev + (c_loc_cat - 27.5) + 0.5 * (c_loc_xh - 95.0) / 23.0605 - ie_shift, nan=3.5).clamp(0.0, 10.0)
            dE_ee_min_k = torch.minimum(dE_ee_f, dE_ee_c)  # (B, K)
            # Best single-bond EE cleavage energy in the molecule (competes directly with OE neutral losses!)
            is_single_cut = frag_valid & (nc == 1)
            mol_best_ee = dE_ee_min_k.masked_fill(~is_single_cut, 20.0).amin(dim=-1)  # (B,)
            mol_best_ee = torch.where(is_single_cut.any(dim=-1), mol_best_ee, torch.full_like(mol_best_ee, 3.5))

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
            if self.use_qet:
                beta_cl = F.softplus(self.qet_beta_cleave).clamp(0.0, 6.0)
                # Monotone QET-Boltzmann term: lower DeltaE_EE -> strictly higher cleavage logit!
                cleave_logit = cleave_logit - beta_cl * (dE_ee_min_k - self.qet_ee_ref).clamp(-4.0, 4.0)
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
            if self.use_qet:
                beta_cl = F.softplus(self.qet_beta_cleave).clamp(0.0, 6.0)
                phi_f = phi_f - beta_cl * (dE_ee_f - self.qet_ee_ref).clamp(-4.0, 4.0)
                phi_c = phi_c - beta_cl * (dE_ee_c - self.qet_ee_ref).clamp(-4.0, 4.0)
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
            dE_ee_2k = torch.cat([dE_ee_f, dE_ee_c], dim=1)  # (B, 2K)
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

            elem_oh = torch.stack(
                [(z_idx == 0).float(), (z_idx == 6).float(), (z_idx == 7).float(), (z_idx == 5).float(), (z_idx == 9).float()],
                dim=-1,
            ) * atom_mask.unsqueeze(-1).float()
            iso_all = self._iso_env(torch.bmm(m_all, elem_oh))
            dh_logits = self.dh_head(torch.cat([h_all, hg_2k, torch.stack([self_xhdw_2k, part_xhdw_2k, self_dq_2k, self_xhb_2k], dim=-1)], dim=-1))
            if self.use_qet:
                # Monotone EE vs OE rule: lower DeltaE_EE strictly boosts dh=0 (index 3, even-electron ion!)
                # relative to dh=±1 (odd-electron H-rearrangement)!
                beta_dh = F.softplus(self.qet_beta_dh).clamp(0.0, 6.0)
                ee_bonus = -beta_dh * (dE_ee_2k - self.qet_ee_ref).clamp(-4.0, 4.0)
                dh_logits = dh_logits.clone()
                dh_logits[..., 3] = dh_logits[..., 3] + ee_bonus
            dh_all = F.softmax(dh_logits, dim=-1)

            routed = torch.zeros((B, self.spec_dim), device=device, dtype=torch.float32)
            w_all = final_all.unsqueeze(-1).unsqueeze(-1) * dh_all.unsqueeze(-1) * iso_all.unsqueeze(-2)
            mz_all = mass_all.unsqueeze(-1).unsqueeze(-1) + self.dh_offsets.view(1, 1, 7, 1) + self.iso_shifts.view(1, 1, 1, 3)
            ok_all = (mz_all >= 1) & (mz_all <= self.spec_dim)
            routed.scatter_add_(1, (mz_all - 1).clamp(0, self.spec_dim - 1).reshape(B, -1), (w_all * ok_all.float()).reshape(B, -1))
            routed.scatter_add_(1, (nl_dest - 1).clamp(0, self.spec_dim - 1).reshape(B, -1), nl_losses.reshape(B, -1))

            mol_iso = self._iso_env(elem_oh.sum(dim=1))
            m0_mz = mol_m0.round().long().unsqueeze(-1) + self.iso_shifts.view(1, 3)
            ok_m0 = (m0_mz >= 1) & (m0_mz <= self.spec_dim)
            routed.scatter_add_(1, (m0_mz - 1).clamp(0, self.spec_dim - 1), mol_flux.unsqueeze(-1) * mol_iso * ok_m0.float())
            routed_norm = routed / routed.amax(dim=-1, keepdim=True).clamp(min=1e-6)

        hf32 = h_fused.float()
        y_direct = F.softplus(self.head_direct(hf32))
        aq = self.atom_to_pk_q(ha.float())
        logits_ap = torch.einsum("bnd,md->bnm", aq, self.mz_bank.float()) / 8.0
        logits_ap = logits_ap.masked_fill(~atom_mask.unsqueeze(-1), -1e4)
        y_direct = (y_direct + torch.tanh(self.atom_pk_gate).float() * F.softplus(logits_ap.amax(dim=1))).clamp(min=0.0)

        y_nl_raw = F.softplus(self.head_nl(hf32))
        m0_f = mol_m0.float().unsqueeze(1)
        idx_nl = (m0_f - self.mz_grid.unsqueeze(0)).round().long()
        valid_nl = (idx_nl >= 1) & (idx_nl <= self.spec_dim)
        y_nl = torch.gather(y_nl_raw, 1, (idx_nl - 1).clamp(0, self.spec_dim - 1)) * valid_nl.float()

        gate_logits = self.pathway_gate(hf32).view(B, self.spec_dim, 3)
        if self.use_qet:
            # Universal QET-Boltzmann competition between EE routed cleavage & OE black-box neutral-loss!
            # When a molecule has a very favorable EE cleavage (lower mol_best_ee), routed gets boosted & y_nl suppressed!
            beta_nl = F.softplus(self.qet_beta_nl).clamp(0.0, 6.0)
            ee_adv = (-beta_nl * (mol_best_ee - self.qet_ee_ref).clamp(-4.0, 4.0)).view(B, 1)
            gate_logits = gate_logits.clone()
            gate_logits[..., 0] = gate_logits[..., 0] + ee_adv
            gate_logits[..., 1] = gate_logits[..., 1] - ee_adv
        gates = F.softmax(gate_logits, dim=-1)
        routed_eff = F.softplus(self.route_gain).float() * routed_norm
        pred = (gates[..., 0] * routed_eff + gates[..., 1] * y_nl + gates[..., 2] * y_direct).clamp(min=0.0)
        return pred * (self.mz_grid.unsqueeze(0) <= (m0_f + 4.5)).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--base-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_puregraph_qet")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(2029)
    np.random.seed(2029)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "puregraph_qet_single_best.pt"

    print(f"=== [PureGraph-QET-Single] Universal EE vs OE QET-Boltzmann Competition ({device}) ===", flush=True)
    store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]

    tr_idx = np.where((splits == "train") & (store.mol_valid > 0))[0]
    va_idx = np.where((splits == "validation") & (store.mol_valid > 0))[0]
    te_idx = np.where((splits == "test") & (store.mol_valid > 0))[0]

    hard_tr_pairs = mine_hard_isomer_pairs(store, tr_idx, min_struct_sim=0.65, max_pairs=80000)
    hard_va_pairs = mine_hard_isomer_pairs(store, va_idx, min_struct_sim=0.65, max_pairs=2000)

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

    model = PureGraphQETSingle(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    sd = torch.load(args.base_ckpt, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"  Loaded PureGraph-RSE-Single ({len(sd)-len(unexpected)}/{len(sd)} matched, {len(missing)} new QET+AtomPeak params)", flush=True)

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()
    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"

    bs = 96
    grad_accum = 2
    n_groups = bs // 8
    n_micro_per_ep = len(tr_idx) // bs
    steps_per_ep = (n_micro_per_ep + grad_accum - 1) // grad_accum
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.10, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    eye_bs = torch.eye(bs, dtype=torch.bool, device=device)
    rng = np.random.default_rng(2029)

    best_score = -1.0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        for bi in range(n_micro_per_ep):
            mids = np.empty(bs, dtype=np.int64)
            is_pair = np.zeros(bs // 2, dtype=np.bool_)
            # Winner A: 50% HARD near-isomer pairs (struct_cos >= 0.65)!
            hp_idx = rng.integers(0, len(hard_tr_pairs), size=24)
            for pi, hpi in enumerate(hp_idx):
                mids[2 * pi] = hard_tr_pairs[hpi, 0]
                mids[2 * pi + 1] = hard_tr_pairs[hpi, 1]
                is_pair[pi] = True
            chosen_bs = rng.choice(len(iso_buckets), size=n_groups, replace=True, p=b_probs)
            for g_i in range(6, n_groups):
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
                        group.extend(rng.choice(cand, size=min(need, len(cand)), replace=False).tolist())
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
            loss_qry = v4core.retrieval_loss(obs, pred_f, positive=eye_bs, eligible=eligible, temperature=0.035)
            loss_base = v4core.dominant_peak_loss(pred_f, obs, temperature=0.20, relative_band=0.90)
            # Winner B: Peak-Ratio + FP penalty
            loss = (loss_v3 + 0.045 * loss_qry + 0.003 * loss_base + peak_ratio_and_fp_loss(pred_f, obs)) / grad_accum

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                if torch.isfinite(loss):
                    loss.backward()

            if ((bi + 1) % grad_accum == 0) or (bi + 1 == n_micro_per_ep):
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
        bc_v = float(F.softplus(model.qet_beta_cleave).item())
        bd_v = float(F.softplus(model.qet_beta_dh).item())
        bn_v = float(F.softplus(model.qet_beta_nl).item())
        sel = 0.45 * va["mean_cosine"] + 0.55 * hv
        mark = ""
        if sel > best_score:
            best_score = sel
            torch.save(model.state_dict(), best_ckpt)
            mark = "*"
        print(
            f"  QET-Single Ep {ep}/{args.epochs} | ValCos={va['mean_cosine']:.5f} | 1Q-Iso={va['single_query_isomer_top1']*100:.2f}% | "
            f"HardIso={hv*100:.2f}% | d9/d8={r9:.3f}/{r8:.3f} ({r9/max(r8,1e-6):.2f}x) | "
            f"betas=({bc_v:.2f},{bd_v:.2f},{bn_v:.2f}) | {time.time()-t_ep:.1f}s {mark}",
            flush=True,
        )

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    te = evaluate_single_diag(model, store, te_idx, indptr, mz, intensity, device, amp_dtype, max_eval=5000)
    pr = predict_smiles_puregraph(model, bde_t, rc_t, [d9_smi, d8_smi], device, amp_dtype)
    r9 = float(pr[d9_smi][296] / max(pr[d9_smi][313], 1e-8))
    r8 = float(pr[d8_smi][296] / max(pr[d8_smi][313], 1e-8))
    d9_pks = {str(m): round(float(pr[d9_smi][m - 1] * 100.0), 1) for m in (43, 231, 271, 297, 313, 314, 356)}
    d8_pks = {str(m): round(float(pr[d8_smi][m - 1] * 100.0), 1) for m in (43, 231, 271, 297, 313, 314, 356)}
    print(f"\n=== [PureGraph-QET-Single Test 5k] MeanCos={te['mean_cosine']:.5f} | 1Q-IsoTop1={te['single_query_isomer_top1']*100:.2f}% ===", flush=True)
    print(f"  [Real d9 vs d8] d9_297/314={r9:.4f} | d8_297/314={r8:.4f} ({r9/max(r8,1e-6):.2f}x)", flush=True)
    print(f"  d9 peaks: {d9_pks} | d8 peaks: {d8_pks}", flush=True)

    rep = {
        "model": "PureGraph-QET-Single (Universal EE vs OE QET-Boltzmann + A+B+F)",
        "elapsed_sec": round(time.time() - t0, 1),
        "learned_betas": {
            "beta_cleave": round(float(F.softplus(model.qet_beta_cleave).item()), 4),
            "beta_dh": round(float(F.softplus(model.qet_beta_dh).item()), 4),
            "beta_nl": round(float(F.softplus(model.qet_beta_nl).item()), 4),
            "ee_ref_ev": round(float(model.qet_ee_ref.item()), 4),
        },
        "test_5k": te,
        "real_d9_vs_d8": {
            "delta9_297_314_ratio": round(r9, 4),
            "delta8_297_314_ratio": round(r8, 4),
            "d9_d8_contrast": round(r9 / max(r8, 1e-6), 2),
            "delta9_peaks_rel100": d9_pks,
            "delta8_peaks_rel100": d8_pks,
        },
    }
    with open(out_dir / "puregraph_qet_single_verification.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"Saved PureGraph-QET-Single report to {out_dir / 'puregraph_qet_single_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
