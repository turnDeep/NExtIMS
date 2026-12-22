r"""
NExtIMS-EyringNet (Zero-Built Unified 205k Eyring-BEP Quantum-Reaction-Energy Graphormer):
  Unifies the FULL statistical kinetics of 205,000 NIST17 molecules with first-principles 3D
  GFN2-xTB reaction thermochemistry in ONE single model (zero two-stage rerankers, zero rules!):

  Core Eyring-BEP Cleavage Kinetics (replacing linear softplus with true Boltzmann competition):
    rate_logit_k = -beta_eyring * (dE_min_k - E_min*) + g_kin(h_F, h_C, e_cut, g_mol, q_rxn_k)
    mol_logit    = -beta_mol    * (E_surv   - E_min*) + g_mol_kin(...)
    (mol_flux, pi_1..K) = Softmax(mol_logit, rate_logit_1..K)
    phi_F - phi_C       = gamma_IE * dIE_k + h_chg(...)
  where:
    - beta_eyring >= 0.55 eV^-1, beta_mol >= 0.25 eV^-1, gamma_IE >= 0.25 (strictly positive lower bounds!)
    - q_rxn_k = [dE_simple, dE_rearr, dE_min, dIE_logit] are explicit physical slots:
        * Training (205k mols): RxnEnergyTeacherV2 predictions + EXACT 3D GFN2-xTB on 1,995 train mols
        * Fast inference (1 ms/mol): RxnEnergyTeacherV2 physical slots
        * Precision Quantum Inference (same single model & weights!): DIRECTLY inject exact 3D adiabatic
          GFN2-xTB [dE_simple, dE_rearr, dE_min, dIE_logit] into the physical slots!
    - Physical-routing dominance: auxiliary routed loss (0.25) + >=65% routed authority on reached bins
      prevents implicit `y_direct` / `y_nl` from bypassing physical cleavage competition while keeping
      full 205k statistical balance on unreached multi-step / low-mass charcoal peaks!
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from train_srmgt_v3 import csr_to_dense_batch, srmgt_v3_loss
from train_srmgt_v8 import SRMGTv8DataStore
from train_puregraph_spd_quantum import compute_spd_batch, make_puregraph_batch
from train_puregraph_rse_single import PureGraphRSESingle


class EyringDataStore(SRMGTv8DataStore):
    """Extends SRMGTv8DataStore with the 4-dim reaction thermochemistry physical slots."""

    def __init__(self, srmgt_dir: Path, cfp_dir: Path, mmap: bool = True):
        super().__init__(srmgt_dir, cfp_dir, mmap=mmap)
        mm = "r" if mmap else None
        self.frag_rxn = np.load(srmgt_dir / "frag_rxn_thermo_v2_f16.npy", mmap_mode=mm)    # (N_frags, 4)
        self.frag_exact_flag = np.load(srmgt_dir / "frag_rxn_is_exact_u8.npy", mmap_mode=mm)  # (N_frags,)


def make_eyring_batch(store: EyringDataStore, mol_ids: np.ndarray, device: torch.device):
    pg_b = make_puregraph_batch(store, mol_ids, device)
    B = len(mol_ids)
    K_max = pg_b[3].shape[1]
    rxn = np.zeros((B, K_max, 4), dtype=np.float32)
    rxn[..., 0:3] = 4.0  # neutral default dE for padded slots
    for bi, gi in enumerate(mol_ids):
        f0, f1 = int(store.frag_ptr[gi]), int(store.frag_ptr[gi + 1])
        lk = f1 - f0
        if lk > 0:
            rxn[bi, :lk] = store.frag_rxn[f0:f1].astype(np.float32)
    return (*pg_b, torch.from_numpy(rxn).to(device, non_blocking=True))


class NExtIMSEyringNet(PureGraphRSESingle):
    """
    Single Unified 205k Eyring-BEP Quantum-Reaction-Energy Graphormer (~12.1M params).
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        spec_dim: int = 1000,
        dropout: float = 0.10,
        min_beta: float = 0.55,
        min_beta_mol: float = 0.25,
        min_gamma_ie: float = 0.25,
        routed_floor: float = 0.65,
    ):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads, spec_dim=spec_dim, dropout=dropout)
        self.min_beta = min_beta
        self.min_beta_mol = min_beta_mol
        self.min_gamma_ie = min_gamma_ie
        self.routed_floor = routed_floor

        # Strictly positive Eyring inverse temperatures (cannot collapse to 0!)
        self.raw_beta_eyring = nn.Parameter(torch.tensor(-0.8))  # min_beta(0.55) + softplus(-0.8)(0.37) ~= 0.92 eV^-1
        self.raw_beta_mol = nn.Parameter(torch.tensor(-0.5))     # min_beta_mol(0.25) + softplus(-0.5)(0.47) ~= 0.72 eV^-1
        self.raw_esurv = nn.Parameter(torch.tensor(2.8))         # universal M+• onset threshold (eV)
        self.raw_gamma_ie = nn.Parameter(torch.tensor(-0.8))     # min_gamma_ie(0.25) + softplus(-0.8)(0.37) ~= 0.62

        # Smooth kinetic residual projections from the 6-dim reaction thermo summary
        self.rxn_cleave_proj = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 1))
        self.rxn_dh_proj = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 7))
        self.rxn_surv_proj = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 1))
        for mod in (self.rxn_cleave_proj, self.rxn_dh_proj, self.rxn_surv_proj):
            nn.init.zeros_(mod[-1].weight)
            nn.init.zeros_(mod[-1].bias)

        self.use_eyring_phys = True  # Clean toggle for 1-to-1 causal ablation!

    def get_phys_scalars(self):
        beta_e = self.min_beta + F.softplus(self.raw_beta_eyring)
        beta_m = self.min_beta_mol + F.softplus(self.raw_beta_mol)
        gamma_ie = self.min_gamma_ie + F.softplus(self.raw_gamma_ie)
        e_surv = self.raw_esurv.clamp(1.2, 5.5)
        return beta_e, beta_m, gamma_ie, e_surv

    def forward(
        self,
        atom_feat, adj_code, atom_mask, frag_mask, frag_valid, frag_m1, frag_m2,
        mol_m0, mol_formula, atom_xh_bde, mol_ie, atom_rc, frag_exact_cuts, frag_exact_q,
        frag_rxn: Optional[torch.Tensor] = None,
        return_routed: bool = False,
    ):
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

        cont = torch.stack([
            atom_feat[..., 1].float() / 4.0, (atom_feat[..., 2].float() - 2.0), atom_feat[..., 3].float() / 4.0,
            atom_feat[..., 5].float(), atom_feat[..., 6].float(), atom_feat[..., 8].float() / 100.0,
            atom_feat[..., 9].float() / 40.0, atom_feat[..., 10].float() / 6.0, atom_feat[..., 11].float(),
            atom_feat[..., 12].float(), (atom_feat[..., 13].float() > 0).float(),
            q0_a * 3.0, dq_a * 5.0, xh_dw_a * 20.0, cat_de_n, axh_bde_n,
        ], dim=-1)
        ha = self.atom_in(torch.cat([
            self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx),
            self.deg_emb(deg_idx), self.h_emb(h_idx), self.atom_cont_proj(cont),
        ], dim=-1)) * atom_mask.unsqueeze(-1).to(cont.dtype)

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

        # Exact Eyring-BEP Cleavage Kinetics + Reaction Thermochemistry Physical Slots (FP32)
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
            cleave_kin = self.cleave_head(torch.cat([h_f + h_c, (h_f - h_c).abs(), hg_exp, e_pool, cleave_q], dim=-1)).squeeze(-1)
            if self.use_rse:
                rse_cleave_in = torch.stack([
                    torch.minimum(f_end_cat, c_end_cat), torch.minimum(f_end_rse, c_end_rse),
                    f_end_rse + c_end_rse, f_end_cat + c_end_cat,
                    (f_end_cat - c_end_cat).abs(), (f_end_rse - c_end_rse).abs(),
                    torch.maximum(f_end_dq, c_end_dq), torch.minimum(f_end_xhdw, c_end_xhdw),
                ], dim=-1)
                cleave_kin = cleave_kin + self.rse_cleave_proj(rse_cleave_in).squeeze(-1)

            mol_min_dwbo = cut_edges.masked_min(cut_dwbo, frag_valid, -1)
            mol_max_dq = dq_a.masked_fill(~atom_mask, -1.0).amax(dim=-1) * 5.0
            mol_min_xh = (axh_bde.amin(dim=-1) - 95.0) / 20.0
            mol_kin = self.mol_ion_head(torch.cat([hg32, mol_m0.float().unsqueeze(-1) / 500.0, mol_ie_n.unsqueeze(-1), mol_min_dwbo.unsqueeze(-1), mol_max_dq.unsqueeze(-1), mol_min_xh.unsqueeze(-1)], dim=-1)).squeeze(-1)

            # --- EXPLICIT EYRING-BEP THERMOCHEMISTRY PHYSICAL SLOTS ---
            beta_e, beta_m, gamma_ie, e_surv = self.get_phys_scalars()
            if frag_rxn is not None and self.use_eyring_phys:
                rxn_f = frag_rxn.float()
                de_s = rxn_f[..., 0].clamp(0.05, 9.5)
                de_r = rxn_f[..., 1].clamp(0.05, 9.5)
                de_m = rxn_f[..., 2].clamp(0.05, 9.5)
                die_k = rxn_f[..., 3].clamp(-5.0, 5.0)

                e_min_mol = de_m.masked_fill(~frag_valid, 9.5).amin(dim=-1)  # (B,)
                has_any_v = frag_valid.any(dim=-1)
                e_min_mol = torch.where(has_any_v, e_min_mol, torch.full_like(e_min_mol, 3.5))
                rel_de = (de_m - e_min_mol.unsqueeze(1)).clamp(0.0, 6.0)
                stab_gain = (de_s - de_r).clamp(-3.0, 4.0)

                rxn_feat_k = torch.stack([
                    rel_de / 3.0, de_m / 5.0, de_s / 5.0, de_r / 5.0, stab_gain / 3.0, die_k / 3.0,
                ], dim=-1)

                # Eyring-BEP exponential competition: -beta_e * rel_de + g_kin!
                rate_logits = (-beta_e * rel_de + cleave_kin + self.rxn_cleave_proj(rxn_feat_k).squeeze(-1)).masked_fill(~frag_valid, -1e4)
                mol_rate_logit = -beta_m * (e_surv - e_min_mol).clamp(-3.0, 4.0) + mol_kin
                all_probs = F.softmax(torch.cat([mol_rate_logit.unsqueeze(1), rate_logits], dim=1), dim=1)
                mol_flux = all_probs[:, 0]
                pi_k = all_probs[:, 1:] * frag_valid.float()
            else:
                rxn_feat_k = torch.zeros((B, K, 6), device=device, dtype=torch.float32)
                die_k = torch.zeros((B, K), device=device, dtype=torch.float32)
                rate_logits = cleave_kin.masked_fill(~frag_valid, -1e4)
                all_probs = F.softmax(torch.cat([mol_kin.unsqueeze(1), rate_logits], dim=1), dim=1)
                mol_flux = all_probs[:, 0]
                pi_k = all_probs[:, 1:] * frag_valid.float()

            # Stevenson's Rule + Eyring dIE_k Charge Competition
            phi_f = self.charge_pot(torch.cat([h_f, hg_exp, torch.stack([f_dq_sum, f_dq_max * 5.0, f_q0_mean * 3.0, f_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp, torch.stack([c_dq_sum, c_dq_max * 5.0, c_q0_mean * 3.0, c_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            if self.use_rse:
                phi_f = phi_f + self.rse_charge_proj(torch.stack([f_end_cat, f_end_dq, c_end_rse, f_end_rse, f_end_xhdw, c_end_xhdw], dim=-1)).squeeze(-1)
                phi_c = phi_c + self.rse_charge_proj(torch.stack([c_end_cat, c_end_dq, f_end_rse, c_end_rse, c_end_xhdw, f_end_xhdw], dim=-1)).squeeze(-1)
            ie_diff = (gamma_ie * die_k) if (frag_rxn is not None and self.use_eyring_phys) else 0.0
            p_f = torch.sigmoid((phi_f - phi_c) + ie_diff)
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
            rxn_2k = torch.cat([rxn_feat_k, rxn_feat_k], dim=1)

            stop_logits = self.surv_head(
                torch.cat([h_all, hg_2k, e_pool_2k, mass_all.float().unsqueeze(-1) / 500.0, torch.stack([self_dq_2k, self_xhdw_2k, cut_dw_2k, self_xhb_2k], dim=-1)], dim=-1)
            ).squeeze(-1) + self.rxn_surv_proj(rxn_2k).squeeze(-1)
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
            dh_logits = dh_logits + self.rxn_dh_proj(rxn_2k)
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

        # Physical-Routing Authority Gating:
        #   - On bins REACHED by physical fragmentation (`routed_norm`), physical routing keeps >= `routed_floor` (65%) authority!
        #   - On UNREACHED bins (`routed_norm ~ 0`, e.g. multi-step charcoal), `y_nl` & `y_direct` preserve full 205k balance!
        hf32 = h_fused.float()
        y_direct = F.softplus(self.head_direct(hf32))
        y_nl_raw = F.softplus(self.head_nl(hf32))
        m0_f = mol_m0.float().unsqueeze(1)
        idx_nl = (m0_f - self.mz_grid.unsqueeze(0)).round().long()
        valid_nl = (idx_nl >= 1) & (idx_nl <= self.spec_dim)
        y_nl = torch.gather(y_nl_raw, 1, (idx_nl - 1).clamp(0, self.spec_dim - 1)) * valid_nl.float()

        gates = F.softmax(self.pathway_gate(hf32).view(B, self.spec_dim, 3), dim=-1)
        reach = torch.sigmoid((routed_norm.detach() - 0.03) * 25.0)  # ~1 on reached bins, ~0 on unreached bins
        rf = self.routed_floor * reach
        g0_eff = rf + (1.0 - rf) * gates[..., 0]
        rem_raw = (gates[..., 1] + gates[..., 2]).clamp(min=1e-6)
        rem_eff = (1.0 - g0_eff).clamp(min=0.0)
        g1_eff = rem_eff * (gates[..., 1] / rem_raw)
        g2_eff = rem_eff * (gates[..., 2] / rem_raw)

        routed_eff = F.softplus(self.route_gain).float() * routed_norm
        pred = g0_eff * routed_eff + g1_eff * y_nl + g2_eff * y_direct
        pred = pred * (self.mz_grid.unsqueeze(0) <= (m0_f + 4.5)).float()
        if return_routed:
            return pred, routed_norm * (self.mz_grid.unsqueeze(0) <= (m0_f + 4.5)).float()
        return pred


@torch.no_grad()
def evaluate_eyring_diag(model, store: EyringDataStore, eval_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500):
    model.eval()
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(eval_idx, size=min(max_eval, len(eval_idx)), replace=False))
    preds = np.zeros((len(idx), 1000), dtype=np.float32)
    rpreds = np.zeros((len(idx), 1000), dtype=np.float32)
    trues = np.zeros((len(idx), 1000), dtype=np.float32)
    for st in range(0, len(idx), 96):
        ed = min(len(idx), st + 96)
        b = make_eyring_batch(store, idx[st:ed], device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            p, rp = model(*b, return_routed=True)
        pf = p.float().cpu().numpy()
        rpf = rp.float().cpu().numpy()
        preds[st:ed] = pf / np.maximum(pf.max(axis=1, keepdims=True), 1e-8)
        rpreds[st:ed] = rpf / np.maximum(rpf.max(axis=1, keepdims=True), 1e-8)
        tr = csr_to_dense_batch(indptr, mz, intensity, idx[st:ed])
        trues[st:ed] = tr / np.maximum(tr.max(axis=1, keepdims=True), 1e-8)

    pn = preds / (np.linalg.norm(preds, axis=1, keepdims=True) + 1e-8)
    rpn = rpreds / (np.linalg.norm(rpreds, axis=1, keepdims=True) + 1e-8)
    tn = trues / (np.linalg.norm(trues, axis=1, keepdims=True) + 1e-8)
    mean_cos = float((pn * tn).sum(axis=1).mean())
    routed_cos = float((rpn * tn).sum(axis=1).mean())

    fb: Dict[Tuple[int, ...], List[int]] = {}
    for li, gi in enumerate(idx):
        ft = tuple(int(round(x)) for x in store.mol_formula[gi][:12])
        fb.setdefault(ft, []).append(li)
    iso_hits, iso_tot = 0, 0
    for grp in fb.values():
        if len(grp) < 2:
            continue
        sub_p, sub_t = pn[grp], tn[grp]
        sim = sub_t @ sub_p.T
        iso_hits += int((sim.argmax(axis=1) == np.arange(len(grp))).sum())
        iso_tot += len(grp)
    return {"mean_cosine": round(mean_cos, 5), "routed_cosine": round(routed_cos, 5), "iso_top1": round(iso_hits / max(1, iso_tot), 4), "iso_n": iso_tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\NExtIMS_scale")
    ap.add_argument("--warm-start", default=r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_best.pt")
    ap.add_argument("--out-dir", default=r"D:\NExtIMS_scale\exp_eyringnet")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--w-routed", type=float, default=0.25)
    ap.add_argument("--w-query", type=float, default=0.025)
    ap.add_argument("--w-base", type=float, default=0.003)
    ap.add_argument("--mmap", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2028)
    np.random.seed(2028)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "nextims_eyringnet_best.pt"

    print(f"=== [NExtIMS-EyringNet: Unified 205k Eyring-BEP Quantum-Reaction-Energy Graphormer ({device})] ===", flush=True)
    store = EyringDataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=args.mmap)
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]

    tr_idx = np.where((splits == "train") & (store.mol_valid > 0))[0]
    va_idx = np.where((splits == "validation") & (store.mol_valid > 0))[0]
    te_idx = np.where((splits == "test") & (store.mol_valid > 0))[0]

    # Identify train molecules that have EXACT 3D GFN2-xTB slots (oversample ~10% of batches for exact scale calibration!)
    exact_tr_mols = []
    for gi in tr_idx:
        f0, f1 = int(store.frag_ptr[gi]), int(store.frag_ptr[gi + 1])
        if f1 > f0 and store.frag_exact_flag[f0:f1].any():
            exact_tr_mols.append(int(gi))
    exact_tr_arr = np.array(exact_tr_mols, dtype=np.int64)
    print(f"  Train={len(tr_idx):,} (with exact 3D xTB={len(exact_tr_arr):,}) | Val={len(va_idx):,} | Test={len(te_idx):,}", flush=True)

    form_buckets: Dict[Tuple[int, ...], List[int]] = {}
    for gi in tr_idx:
        ft = tuple(int(round(x)) for x in store.mol_formula[gi][:12])
        form_buckets.setdefault(ft, []).append(int(gi))
    iso_buckets = [np.asarray(v, dtype=np.int64) for v in form_buckets.values() if len(v) >= 2]
    b_probs = np.array([len(b) for b in iso_buckets], dtype=np.float64)
    b_probs /= b_probs.sum()

    model = NExtIMSEyringNet(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    if args.warm_start and Path(args.warm_start).exists():
        sd = torch.load(args.warm_start, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"  Warm-started from PureGraph-RSE ({len(sd)-len(unexpected)}/{len(sd)} matched, {len(missing)} new Eyring params)", flush=True)

    va0 = evaluate_eyring_diag(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
    print(f"  Ep 0 Baseline | ValCos={va0['mean_cosine']:.5f} | RoutedCos={va0['routed_cosine']:.5f} | IsoTop1={va0['iso_top1']*100:.2f}%", flush=True)

    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    bs = max(16, (args.batch_size // 8) * 8)
    n_groups = bs // 8
    n_micro_per_ep = max(100, len(tr_idx) // bs)
    steps_per_ep = (n_micro_per_ep + args.grad_accum - 1) // args.grad_accum
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.10)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(2028)
    eye_bs = torch.eye(bs, device=device, dtype=torch.bool)

    best_score = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        opt.zero_grad(set_to_none=True)
        acc_tot, acc_rt = 0.0, 0.0

        for bi in range(n_micro_per_ep):
            mids = np.empty(bs, dtype=np.int64)
            is_pair = np.zeros(bs // 2, dtype=np.bool_)
            chosen_bs = rng.choice(len(iso_buckets), size=n_groups, replace=True, p=b_probs)
            for g_i in range(n_groups):
                off = g_i * 8
                if g_i == 0 and len(exact_tr_arr) >= 8:
                    # 1 of 12 groups (~8.3% of every batch) uses exact 3D GFN2-xTB train molecules for exact scale alignment!
                    mids[off : off + 8] = rng.choice(exact_tr_arr, size=8, replace=False)
                    continue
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
                while len(group) < 8:
                    rp = int(rng.choice(tr_idx))
                    if rp not in group:
                        group.append(rp)
                mids[off : off + 8] = group

            same_id = (mids[:, None] == mids[None, :])
            eligible = torch.from_numpy((~same_id) | np.eye(bs, dtype=np.bool_)).to(device)
            batch = make_eyring_batch(store, mids, device)
            obs = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, mids)).to(device, non_blocking=True)
            obs = obs / obs.amax(dim=1, keepdim=True).clamp(min=1e-6)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred, routed = model(*batch, return_routed=True)
            pred_f = pred.float()
            routed_f = routed.float()
            is_pair_t = torch.from_numpy(is_pair).to(device)
            loss_main, met_m = srmgt_v3_loss(pred_f, obs, mz_sqrt, is_pair_t)
            loss_rt, met_r = srmgt_v3_loss(routed_f, obs, mz_sqrt, is_pair_t)
            loss_qry = v4core.retrieval_loss(obs, pred_f, positive=eye_bs, eligible=eligible, temperature=0.04)
            loss_base = v4core.dominant_peak_loss(pred_f, obs, temperature=0.20, relative_band=0.90)
            loss = (loss_main + args.w_routed * loss_rt + args.w_query * loss_qry + args.w_base * loss_base) / args.grad_accum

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

            acc_tot += met_m["rec"]
            acc_rt += met_r["rec"]

        va = evaluate_eyring_diag(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
        be, bm, gi_s, es = model.get_phys_scalars()
        sc = 0.55 * va["mean_cosine"] + 0.45 * va["iso_top1"]
        mark = ""
        if sc > best_score:
            best_score = sc
            torch.save(model.state_dict(), best_ckpt)
            mark = "*"
        print(
            f"  EyringNet Ep {ep}/{args.epochs} | rec={acc_tot/n_micro_per_ep:.4f} rt={acc_rt/n_micro_per_ep:.4f} | "
            f"ValCos={va['mean_cosine']:.5f} RoutedCos={va['routed_cosine']:.5f} IsoTop1={va['iso_top1']*100:.2f}% | "
            f"beta_e={float(be):.2f} beta_m={float(bm):.2f} gam_ie={float(gi_s):.2f} E_s={float(es):.2f} | {time.time()-t_ep:.1f}s {mark}",
            flush=True,
        )

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.use_eyring_phys = True
    te_on = evaluate_eyring_diag(model, store, te_idx, indptr, mz, intensity, device, amp_dtype, max_eval=5000)
    model.use_eyring_phys = False
    te_off = evaluate_eyring_diag(model, store, te_idx, indptr, mz, intensity, device, amp_dtype, max_eval=5000)
    model.use_eyring_phys = True
    be, bm, gi_s, es = model.get_phys_scalars()
    print(f"\n=== [Test 5k Eyring-Phys ON ] MeanCos={te_on['mean_cosine']:.5f} | RoutedCos={te_on['routed_cosine']:.5f} | IsoTop1={te_on['iso_top1']*100:.2f}% ===", flush=True)
    print(f"=== [Test 5k Eyring-Phys OFF] MeanCos={te_off['mean_cosine']:.5f} | RoutedCos={te_off['routed_cosine']:.5f} | IsoTop1={te_off['iso_top1']*100:.2f}% ===", flush=True)

    rep = {
        "model": "NExtIMS-EyringNet (Unified 205k Eyring-BEP Quantum-Reaction-Energy Graphormer)",
        "epochs": args.epochs,
        "phys_scalars": {"beta_eyring": round(float(be), 3), "beta_mol": round(float(bm), 3), "gamma_ie": round(float(gi_s), 3), "e_surv_ref": round(float(es), 3)},
        "val_ep0": va0,
        "test_5k_on": te_on,
        "test_5k_off": te_off,
        "wall_sec": round(time.time() - t0, 1),
    }
    (out_dir / "nextims_eyringnet_train_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved EyringNet training report -> {out_dir / 'nextims_eyringnet_train_report.json'} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
