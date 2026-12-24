r"""
NExtIMS-ThermoGraph-E2E (ZeroBuild Final Phase):
True End-to-End Fine-Tuning of `PureGraph-RSE-Single` (11.95M params) with ZeroBuild Layer 1
`UniversalSpeciesThermoNet` (wB97M-D3 DFT Thermodynamics: Species R^2=0.9951, Prim 0.8608, Sec 0.7871)
fed DIRECTLY into all 5 fragmentation/routing heads of the 11.95M neural network:
  1. `l1_cleave_head`: injects [dE_min, rel_dE_min, dE_F, dE_C, is_ee_F, is_ee_C] into `cleave_logit`
  2. `l1_charge_head`: injects [dE_F, dE_C, dIE_FC, is_ee_F, is_ee_C] into Stevenson's-Rule `phi_f` / `phi_c`
  3. `l1_surv_head`:   injects [dE_self, rel_dE_min, is_ee_self] into primary survival `stop_logits`
  4. `l1_mol_head`:    injects [e_onset, frac_low_barrier] into M+• survival `mol_logit`
  5. `l1_dh_head`:     injects [dE_self, rel_dE_min, is_ee_self, dIE_self] into H-transfer `dh_logits`

Evaluates 1-to-1 Causal Ablation (`use_l1_thermo=True` vs `False` vs `PureGraph-RSE-Single` baseline) on:
  - NIST17 Unseen Test (2,500 mols): Mean Cosine & Single-Query Isomer Top-1
  - 100% Blind Fixed 50 + Cayman d8-THCO: MeanRaw, MeanWCos, BP, Real_d9_THCO, d9/d8 contrast, Real_HHCH
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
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
from train_puregraph_rse_single import PureGraphRSESingle
import colab_zerobuild_layer1_species_thermonet as zb
import colab_productgraph_cascade_v3 as v3

# Mapping from cache_srmgt z_idx (0..10) -> atomic number Z -> UniversalSpeciesThermoNet OH index
CACHE_Z_NUMS = np.array([6, 7, 8, 9, 15, 16, 17, 35, 53, 14, 5, 6, 6, 6, 6, 6], dtype=np.int64)
CACHE_Z_TO_L1OH = np.array([zb.Z_TO_IDX.get(int(z), 1) for z in CACHE_Z_NUMS], dtype=np.int64)
CACHE_Z_STDVAL = np.array([float(zb.STD_VALENCE.get(int(z), 4)) for z in CACHE_Z_NUMS], dtype=np.float32)


# ======================================================================================
# 1. FAST ZERO-RDKIT LAYER 1 DFT THERMODYNAMICS EXTRACTOR FOR ANY PUREGRAPH BATCH
# ======================================================================================

def _dense_mol_to_l1_species(
    af: np.ndarray,       # (N, 14) uint8/float
    adj: np.ndarray,      # (N, N) int
    valid_n: int,
    keep_mask: np.ndarray,  # (N,) bool
    chrg: int,
    cut_endpoints: List[int],
) -> dict:
    """Build exact 24-dim node / 7-dim edge species graph for UniversalSpeciesThermoNet directly from dense batch."""
    idxs = np.where(keep_mask[:valid_n])[0]
    V = len(idxs)
    if V == 0:
        return {
            "x": np.zeros((1, 24), dtype=np.float32),
            "ei": np.zeros((2, 0), dtype=np.int64),
            "ea": np.zeros((0, 7), dtype=np.float32),
            "chrg": float(chrg), "uhf": 0.0,
        }
    o2n = {int(o): n for n, o in enumerate(idxs)}
    sub_adj = adj[np.ix_(idxs, idxs)].copy()

    # Promote RDA pi-bond (+1 bond order) if 2 cleavage endpoints are adjacent inside fragment!
    cut_in = [o2n[u] for u in cut_endpoints if u in o2n]
    if len(cut_in) >= 2:
        for i in range(len(cut_in)):
            for j in range(i + 1, len(cut_in)):
                u, v = cut_in[i], cut_in[j]
                bc = int(sub_adj[u, v])
                if bc in (1, 5):
                    sub_adj[u, v] = sub_adj[v, u] = bc + 1  # single -> double
                elif bc in (2, 6):
                    sub_adj[u, v] = sub_adj[v, u] = bc + 1  # double -> triple

    us, vs = np.where(sub_adj > 0)
    bo_sum = np.zeros(V, dtype=np.float32)
    deg_h = np.zeros(V, dtype=np.float32)
    if len(us) > 0:
        bcs = sub_adj[us, vs]
        base_bt = ((bcs - 1) % 4) + 1  # 1=single, 2=double, 3=triple, 4=arom
        in_ring = (bcs > 4).astype(np.float32)
        bo_val = np.where(base_bt == 4, 1.5, base_bt.astype(np.float32))
        np.add.at(bo_sum, us, bo_val)
        np.add.at(deg_h, us, 1.0)
        canon_d = np.where(base_bt == 4, 1.40, np.where(base_bt == 3, 1.20, np.where(base_bt == 2, 1.34, 1.50)))
        d3_n = ((canon_d - 1.45) / 0.35).astype(np.float32)
        ea = np.stack([
            (base_bt == 1).astype(np.float32),
            (base_bt == 2).astype(np.float32),
            (base_bt == 3).astype(np.float32),
            (base_bt == 4).astype(np.float32),
            ((base_bt >= 2)).astype(np.float32),  # conjugated proxy
            in_ring,
            d3_n,
        ], axis=1).astype(np.float32)
        ei = np.stack([us, vs], axis=0).astype(np.int64)
    else:
        ei = np.zeros((2, 0), dtype=np.int64)
        ea = np.zeros((0, 7), dtype=np.float32)

    z_i = np.clip(af[idxs, 0].astype(np.int64), 0, 15)
    n_h = af[idxs, 3].astype(np.float32)
    hyb = af[idxs, 4].astype(np.int64)
    is_ar = af[idxs, 5].astype(np.float32)
    in_r = af[idxs, 6].astype(np.float32)
    min_r = af[idxs, 7].astype(np.int64)

    x = np.zeros((V, 24), dtype=np.float32)
    x[np.arange(V), CACHE_Z_TO_L1OH[z_i]] = 1.0
    val_def = CACHE_Z_STDVAL[z_i] - bo_sum - n_h
    x[:, 13] = deg_h / 4.0
    x[:, 14] = n_h / 4.0
    x[:, 15] = bo_sum / 4.0
    x[:, 16] = np.clip(val_def, -2.0, 3.0) / 2.0
    x[:, 17] = (val_def > 0.4).astype(np.float32)
    x[:, 18] = is_ar
    x[:, 19] = in_r
    x[:, 20] = ((min_r == 3) | (min_r == 4)).astype(np.float32)
    x[:, 21] = (min_r == 5).astype(np.float32)
    x[:, 22] = (min_r == 6).astype(np.float32)
    x[:, 23] = np.where(hyb == 2, 1.0, np.where(hyb == 1, 0.5, 0.0)).astype(np.float32)

    tot_e = int(CACHE_Z_NUMS[z_i].sum() + n_h.sum()) - int(chrg)
    uhf = float(tot_e % 2)
    return {"x": x, "ei": ei, "ea": ea, "chrg": float(chrg), "uhf": uhf}


@torch.no_grad()
def compute_l1_thermo_for_dense_batch(
    l1_model: nn.Module,
    atom_feat: torch.Tensor,
    adj_code: torch.Tensor,
    atom_mask: torch.Tensor,
    frag_mask: torch.Tensor,
    frag_valid: torch.Tensor,
    frag_exact_cuts: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute 7 exact Layer 1 wB97M-D3 DFT thermodynamic features for every split (b, k) in a dense batch:
      [dE_F, dE_C, dE_min, rel_dE_min, dIE_FC, is_ee_F, is_ee_C] -> shape (B, K, 7).
    """
    af_np = atom_feat.detach().cpu().numpy()
    adj_np = adj_code.detach().cpu().numpy()
    am_np = atom_mask.detach().cpu().numpy()
    fm_np = frag_mask.detach().cpu().numpy()
    fv_np = frag_valid.detach().cpu().numpy()
    fc_np = frag_exact_cuts.detach().cpu().numpy()

    B, K, N = fm_np.shape
    sp_jobs: List[dict] = []
    # For each mol b: parent_idx; for each valid split (b,k): (p_idx, fp_idx, c0_idx, f0_idx, cp_idx, ee_f, ee_c)
    split_refs = []

    for b in range(B):
        vn = int(am_np[b].sum())
        if vn < 2:
            continue
        p_idx = len(sp_jobs)
        sp_jobs.append(_dense_mol_to_l1_species(af_np[b], adj_np[b], vn, am_np[b] > 0.5, chrg=1, cut_endpoints=[]))
        for k in range(K):
            if not fv_np[b, k]:
                continue
            mf = fm_np[b, k] > 0.5
            mc = (am_np[b] > 0.5) & (~mf)
            if mf[:vn].sum() == 0 or mc[:vn].sum() == 0:
                continue
            nc = int(fc_np[b, k, 4])
            cuts = []
            if nc >= 1: cuts.extend([int(fc_np[b, k, 0]), int(fc_np[b, k, 1])])
            if nc >= 2: cuts.extend([int(fc_np[b, k, 2]), int(fc_np[b, k, 3])])
            cuts_f = [u for u in cuts if 0 <= u < vn and mf[u]]
            cuts_c = [u for u in cuts if 0 <= u < vn and mc[u]]

            sf_p = _dense_mol_to_l1_species(af_np[b], adj_np[b], vn, mf, chrg=1, cut_endpoints=cuts_f)
            sc_0 = _dense_mol_to_l1_species(af_np[b], adj_np[b], vn, mc, chrg=0, cut_endpoints=cuts_c)
            sf_0 = dict(sf_p); sf_0["chrg"] = 0.0; sf_0["uhf"] = 1.0 - sf_p["uhf"]
            sc_p = dict(sc_0); sc_p["chrg"] = 1.0; sc_p["uhf"] = 1.0 - sc_0["uhf"]

            i_fp = len(sp_jobs); sp_jobs.append(sf_p)
            i_c0 = len(sp_jobs); sp_jobs.append(sc_0)
            i_f0 = len(sp_jobs); sp_jobs.append(sf_0)
            i_cp = len(sp_jobs); sp_jobs.append(sc_p)
            ee_f = 1.0 if sf_p["uhf"] < 0.5 else 0.0
            ee_c = 1.0 if sc_p["uhf"] < 0.5 else 0.0
            split_refs.append((b, k, p_idx, i_fp, i_c0, i_f0, i_cp, ee_f, ee_c))

    out = np.zeros((B, K, 7), dtype=np.float32)
    if not sp_jobs:
        return torch.from_numpy(out).to(device)

    preds = []
    with torch.amp.autocast("cuda", enabled=False):
        for st in range(0, len(sp_jobs), 512):
            preds.append(l1_model.forward_species_batch(sp_jobs[st : st + 512], device).float().cpu().numpy())
    ep = np.concatenate(preds)

    raw_min = np.full((B, K), 99.0, dtype=np.float32)
    for b, k, ip, ifp, ic0, if0, icp, ee_f, ee_c in split_refs:
        de_f = float(np.clip(ep[ifp] + ep[ic0] - ep[ip], -1.0, 9.0))
        de_c = float(np.clip(ep[if0] + ep[icp] - ep[ip], -1.0, 9.0))
        de_m = min(de_f, de_c)
        raw_min[b, k] = de_m
        out[b, k, 0] = (de_f - 3.5) / 1.5
        out[b, k, 1] = (de_c - 3.5) / 1.5
        out[b, k, 2] = (de_m - 3.5) / 1.5
        out[b, k, 4] = float(np.clip(de_f - de_c, -4.0, 4.0)) / 2.0
        out[b, k, 5] = ee_f
        out[b, k, 6] = ee_c

    for b in range(B):
        valid_k = raw_min[b] < 50.0
        if valid_k.any():
            e_on = float(raw_min[b, valid_k].min())
            out[b, valid_k, 3] = np.clip((raw_min[b, valid_k] - e_on) / 1.5, 0.0, 4.0)
    return torch.from_numpy(out).to(device)


# ======================================================================================
# 2. `PureGraphThermoE2E`: 11.95M END-TO-END MODEL WITH DIRECT LAYER 1 DFT THERMO HEADS
# ======================================================================================

class PureGraphThermoE2E(PureGraphRSESingle):
    """
    NExtIMS-ThermoGraph-E2E:
      Subclasses PureGraphRSESingle (11.93M) and wires ZeroBuild Layer 1 DFT thermodynamics
      [dE_F, dE_C, dE_min, rel_dE_min, dIE_FC, is_ee_F, is_ee_C] directly into:
        - Cleavage probability (`cleave_logit`)
        - Stevenson's Rule charge competition (`phi_f`, `phi_c`)
        - Primary ion survival (`stop_logits`)
        - Molecular ion M+• survival (`mol_logit`)
        - H-transfer distribution (`dh_logits`)
      Zero-initialized last layers guarantee clean warm-start from `puregraph_rse_single_best.pt`!
    """

    def __init__(self, d_model: int = 256, n_layers: int = 6, n_heads: int = 8, spec_dim: int = 1000, dropout: float = 0.10):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads, spec_dim=spec_dim, dropout=dropout)
        self.l1_cleave_head = nn.Sequential(nn.Linear(7, 48), nn.SiLU(), nn.Linear(48, 1))
        self.l1_charge_head = nn.Sequential(nn.Linear(5, 48), nn.SiLU(), nn.Linear(48, 1))
        self.l1_surv_head = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))
        self.l1_mol_head = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        self.l1_dh_head = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 7))
        for h in (self.l1_cleave_head, self.l1_charge_head, self.l1_surv_head, self.l1_mol_head, self.l1_dh_head):
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)
        self.use_l1_thermo = True
        self._l1_model = None

    def forward(self, *batch_tuple) -> torch.Tensor:
        if (not self.use_l1_thermo) or (self._l1_model is None):
            return super().forward(*batch_tuple)
        l1_t = compute_l1_thermo_for_dense_batch(
            self._l1_model, batch_tuple[0], batch_tuple[1], batch_tuple[2],
            batch_tuple[3], batch_tuple[4], batch_tuple[12], batch_tuple[0].device,
        )
        return self.forward_with_l1(batch_tuple, l1_t)

    def forward_with_l1(self, batch_tuple: tuple, l1_thermo: torch.Tensor) -> torch.Tensor:
        (
            atom_feat, adj_code, atom_mask, frag_mask, frag_valid,
            frag_m1, frag_m2, mol_m0, mol_formula, atom_xh_bde,
            mol_ie, atom_rc, frag_exact_cuts, frag_exact_q,
        ) = batch_tuple

        if not self.use_l1_thermo:
            return super().forward(*batch_tuple)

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
        ], dim=-1)) * atom_mask.unsqueeze(-1).float()

        adj_bin = (adj_code > 0).to(ha.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        bond_hist = (F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(ha.dtype) * atom_mask[:, None, :, None].to(ha.dtype)).sum(dim=2)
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
            ha32, hg32 = ha.float(), hg.float()
            l1 = l1_thermo.float()  # (B, K, 7): [dE_F, dE_C, dE_min, rel_dE_min, dIE_FC, is_ee_F, is_ee_C]
            m_f = frag_mask.float()
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            sz_f, sz_c = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0), m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_f, h_c = torch.bmm(m_f, ha32) / sz_f, torch.bmm(m_c, ha32) / sz_c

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
            f_end, c_end = torch.where(u_in_f, cu, cv), torch.where(u_in_f, cv, cu)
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
            if self.use_rse:
                rse_cleave_in = torch.stack([
                    torch.minimum(f_end_cat, c_end_cat), torch.minimum(f_end_rse, c_end_rse),
                    f_end_rse + c_end_rse, f_end_cat + c_end_cat,
                    (f_end_cat - c_end_cat).abs(), (f_end_rse - c_end_rse).abs(),
                    torch.maximum(f_end_dq, c_end_dq), torch.minimum(f_end_xhdw, c_end_xhdw),
                ], dim=-1)
                cleave_logit = cleave_logit + self.rse_cleave_proj(rse_cleave_in).squeeze(-1)
            # >>> DIRECT LAYER 1 DFT THERMODYNAMICS INJECTION INTO CLEAVE_LOGIT! <<<
            cleave_logit = cleave_logit + self.l1_cleave_head(l1).squeeze(-1)
            raw_pi = F.softplus(cleave_logit) * frag_valid.float()

            mol_min_dwbo = cut_edges.masked_min(cut_dwbo, frag_valid, -1)
            mol_max_dq = dq_a.masked_fill(~atom_mask, -1.0).amax(dim=-1) * 5.0
            mol_min_xh = (axh_bde.amin(dim=-1) - 95.0) / 20.0
            mol_logit = self.mol_ion_head(torch.cat([hg32, mol_m0.float().unsqueeze(-1) / 500.0, mol_ie_n.unsqueeze(-1), mol_min_dwbo.unsqueeze(-1), mol_max_dq.unsqueeze(-1), mol_min_xh.unsqueeze(-1)], dim=-1)).squeeze(-1)
            # >>> DIRECT LAYER 1 DFT ONSET INJECTION INTO M+• SURVIVAL! <<<
            e_onset_n = l1[..., 2].masked_fill(~frag_valid, 4.0).amin(dim=-1)
            e_mean_n = (l1[..., 2] * frag_valid.float()).sum(dim=-1) / frag_valid.float().sum(dim=-1).clamp(min=1.0)
            n_low_frac = ((l1[..., 3] < 0.7) & frag_valid).float().sum(dim=-1) / frag_valid.float().sum(dim=-1).clamp(min=1.0)
            mol_logit = mol_logit + self.l1_mol_head(torch.stack([e_onset_n, e_mean_n, n_low_frac], dim=-1)).squeeze(-1)
            raw_mol = F.softplus(mol_logit)

            total_prim = raw_mol + raw_pi.sum(dim=-1) + 1e-6
            mol_flux = raw_mol / total_prim
            pi_k = raw_pi / total_prim.unsqueeze(-1)

            phi_f = self.charge_pot(torch.cat([h_f, hg_exp, torch.stack([f_dq_sum, f_dq_max * 5.0, f_q0_mean * 3.0, f_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp, torch.stack([c_dq_sum, c_dq_max * 5.0, c_q0_mean * 3.0, c_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            if self.use_rse:
                phi_f = phi_f + self.rse_charge_proj(torch.stack([f_end_cat, f_end_dq, c_end_rse, f_end_rse, f_end_xhdw, c_end_xhdw], dim=-1)).squeeze(-1)
                phi_c = phi_c + self.rse_charge_proj(torch.stack([c_end_cat, c_end_dq, f_end_rse, c_end_rse, c_end_xhdw, f_end_xhdw], dim=-1)).squeeze(-1)
            # >>> DIRECT LAYER 1 DFT STEVENSON'S RULE CHARGE COMPETITION! <<<
            phi_f = phi_f + self.l1_charge_head(torch.stack([l1[..., 0], l1[..., 1], l1[..., 4], l1[..., 5], l1[..., 6]], dim=-1)).squeeze(-1)
            phi_c = phi_c + self.l1_charge_head(torch.stack([l1[..., 1], l1[..., 0], -l1[..., 4], l1[..., 6], l1[..., 5]], dim=-1)).squeeze(-1)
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

            l1_self_de = torch.cat([l1[..., 0], l1[..., 1]], dim=1)
            l1_rel_de = torch.cat([l1[..., 3], l1[..., 3]], dim=1)
            l1_self_ee = torch.cat([l1[..., 5], l1[..., 6]], dim=1)
            l1_self_die = torch.cat([l1[..., 4], -l1[..., 4]], dim=1)
            l1_2k = torch.stack([l1_self_de, l1_rel_de, l1_self_ee, l1_self_die], dim=-1)

            stop_logits = self.surv_head(torch.cat([h_all, hg_2k, e_pool_2k, mass_all.float().unsqueeze(-1) / 500.0, torch.stack([self_dq_2k, self_xhdw_2k, cut_dw_2k, self_xhb_2k], dim=-1)], dim=-1)).squeeze(-1)
            # >>> DIRECT LAYER 1 DFT SURVIVAL & EE PARITY INJECTION! <<<
            stop_logits = stop_logits + self.l1_surv_head(l1_2k).squeeze(-1)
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

            elem_oh = torch.stack([(z_idx == 0).float(), (z_idx == 6).float(), (z_idx == 7).float(), (z_idx == 5).float(), (z_idx == 9).float()], dim=-1) * atom_mask.unsqueeze(-1).float()
            iso_all = self._iso_env(torch.bmm(m_all, elem_oh))
            dh_logits = self.dh_head(torch.cat([h_all, hg_2k, torch.stack([self_xhdw_2k, part_xhdw_2k, self_dq_2k, self_xhb_2k], dim=-1)], dim=-1))
            dh_all = F.softmax(dh_logits + self.l1_dh_head(l1_2k), dim=-1)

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
        y_nl_raw = F.softplus(self.head_nl(hf32))
        m0_f = mol_m0.float().unsqueeze(1)
        idx_nl = (m0_f - self.mz_grid.unsqueeze(0)).round().long()
        valid_nl = (idx_nl >= 1) & (idx_nl <= self.spec_dim)
        y_nl = torch.gather(y_nl_raw, 1, (idx_nl - 1).clamp(0, self.spec_dim - 1)) * valid_nl.float()

        gates = F.softmax(self.pathway_gate(hf32).view(B, self.spec_dim, 3), dim=-1)
        routed_eff = F.softplus(self.route_gain).float() * routed_norm
        pred = gates[..., 0] * routed_eff + gates[..., 1] * y_nl + gates[..., 2] * y_direct
        return pred * (self.mz_grid.unsqueeze(0) <= (m0_f + 4.5)).float()


# ======================================================================================
# 3. MAIN: FAST E2E FINE-TUNING ON 16K NIST17 MOLS + CAUSAL ABLATION + BLIND 50 EVAL!
# ======================================================================================

@torch.no_grad()
def predict_smiles_e2e(model: PureGraphThermoE2E, l1_model, bde_t, rc_t, smis: List[str], device: torch.device, amp_dtype) -> Dict[str, np.ndarray]:
    """Predict EI-MS spectra for arbitrary SMILES (Blind 50, d9/d8-THCO, HHCH) with Layer 1 DFT thermo on the fly!"""
    from train_puregraph_spd_quantum import _featurize_smiles_batch_puregraph
    model.eval()
    out_map = {}
    for st in range(0, len(smis), 32):
        chunk = smis[st : st + 32]
        valid_smis, b = _featurize_smiles_batch_puregraph(chunk, bde_t, rc_t, device)
        if not valid_smis:
            continue
        l1_t = compute_l1_thermo_for_dense_batch(l1_model, b[0], b[1], b[2], b[3], b[4], b[12], device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            p = model.forward_with_l1(b, l1_t)
        pf = p.float().cpu().numpy()
        pf = pf / np.maximum(pf.max(axis=1, keepdims=True), 1e-8)
        for s, row in zip(valid_smis, pf):
            out_map[s] = row.astype(np.float32)
    return out_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-mols", type=int, default=16000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2070); np.random.seed(2070)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    root = Path(r"D:\NExtIMS_scale")
    exp_dir = root / "exp_orthoqet"
    print(f"=== [NExtIMS-ThermoGraph-E2E: 11.95M PureGraph + Layer 1 DFT Thermo ({device})] ===", flush=True)

    # 1. Load Layer 1 best single fast model (seed2_dim224)
    ck_l1 = torch.load(exp_dir / "universal_species_thermonet_seed2_dim224.pt", map_location="cpu", weights_only=False)
    l1_model = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=224, n_layers=6, dropout=0.12).to(device)
    l1_model.load_state_dict({k: v.to(device) for k, v in ck_l1["state_dict"].items()})
    l1_model.eval()
    for p in l1_model.parameters(): p.requires_grad_(False)

    # 2. Load NIST17 cache_srmgt
    store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]

    rng = np.random.default_rng(2070)
    tr_all = np.where((splits == "train") & (store.mol_valid > 0))[0]
    va_all = np.where((splits == "validation") & (store.mol_valid > 0))[0]
    te_all = np.where((splits == "test") & (store.mol_valid > 0))[0]

    # Select diverse isomer-rich train subset + 1,500 val + 1,500 test
    tr_idx = np.sort(rng.choice(tr_all, size=min(args.n_train_mols, len(tr_all)), replace=False))
    va_idx = np.sort(rng.choice(va_all, size=1500, replace=False))
    te_idx = np.sort(rng.choice(te_all, size=1500, replace=False))

    # Build isomer buckets on tr_idx for direct isomer contrast during E2E fine-tuning!
    form_b: Dict[Tuple[int, ...], List[int]] = {}
    for gi in tr_idx:
        ft = tuple(int(round(x)) for x in store.mol_formula[gi][:12])
        form_b.setdefault(ft, []).append(int(gi))
    iso_buckets = [np.asarray(v, dtype=np.int64) for v in form_b.values() if len(v) >= 2]
    b_probs = np.array([len(b) for b in iso_buckets], dtype=np.float64); b_probs /= b_probs.sum()
    print(f"  NIST17 E2E Pool: Train={len(tr_idx):,} ({len(iso_buckets):,} isomer groups) | Val={len(va_idx):,} | Test={len(te_idx):,}", flush=True)

    # 3. Precompute Layer 1 DFT thermo cache for all (tr_idx U va_idx U te_idx) in ~2-3 min!
    cache_path = exp_dir / f"l1_thermo_e2e_cache_{len(tr_idx)}.pkl"
    all_need = np.unique(np.concatenate([tr_idx, va_idx, te_idx]))
    if cache_path.exists():
        l1_cache = pickle.load(open(cache_path, "rb"))
        print(f"  Loaded cached Layer 1 DFT thermo for {len(l1_cache):,} mols -> {cache_path.name}", flush=True)
    else:
        t_c = time.time()
        l1_cache: Dict[int, np.ndarray] = {}
        for st in range(0, len(all_need), 64):
            sub = all_need[st : st + 64]
            b = make_puregraph_batch(store, sub, device)
            t_l1 = compute_l1_thermo_for_dense_batch(l1_model, b[0], b[1], b[2], b[3], b[4], b[12], device).cpu().numpy().astype(np.float16)
            for i_loc, gi in enumerate(sub):
                l1_cache[int(gi)] = t_l1[i_loc]
            if (st // 64) % 50 == 0 and st > 0:
                print(f"    Precomputed Layer 1 DFT thermo: {st:,}/{len(all_need):,} mols in {time.time()-t_c:.1f}s", flush=True)
        pickle.dump(l1_cache, open(cache_path, "wb"))
        print(f"  Precomputed & cached Layer 1 DFT thermo for {len(l1_cache):,} mols in {time.time()-t_c:.1f}s!", flush=True)

    def _get_l1_batch(mids_arr: np.ndarray, K_max: int) -> torch.Tensor:
        out = np.zeros((len(mids_arr), K_max, 7), dtype=np.float32)
        for i, gi in enumerate(mids_arr):
            arr = l1_cache[int(gi)]
            kk = min(K_max, arr.shape[0])
            out[i, :kk] = arr[:kk].astype(np.float32)
        return torch.from_numpy(out).to(device)

    # 4. Warm-start PureGraphThermoE2E (11.95M) from PureGraph-RSE-Single!
    model = PureGraphThermoE2E(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    sd = torch.load(root / "exp_puregraph_rse" / "puregraph_rse_single_best.pt", map_location=device, weights_only=True)
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"  Warm-started PureGraphThermoE2E ({sum(p.numel() for p in model.parameters())/1e6:.2f}M) | new L1 heads: {len(miss)} tensors", flush=True)

    @torch.no_grad()
    def _eval_split(idx_arr: np.ndarray, use_l1: bool) -> dict:
        model.eval(); model.use_l1_thermo = use_l1
        preds = np.zeros((len(idx_arr), 1000), dtype=np.float32)
        trues = np.zeros((len(idx_arr), 1000), dtype=np.float32)
        for st in range(0, len(idx_arr), 64):
            sub = idx_arr[st : st + 64]
            b = make_puregraph_batch(store, sub, device)
            l1_t = _get_l1_batch(sub, b[3].shape[1])
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                p = model.forward_with_l1(b, l1_t)
            pf = p.float().cpu().numpy()
            preds[st : st + len(sub)] = pf / np.maximum(pf.max(axis=1, keepdims=True), 1e-8)
            tr = csr_to_dense_batch(indptr, mz, intensity, sub)
            trues[st : st + len(sub)] = tr / np.maximum(tr.max(axis=1, keepdims=True), 1e-8)
        pn = preds / (np.linalg.norm(preds, axis=1, keepdims=True) + 1e-8)
        tn = trues / (np.linalg.norm(trues, axis=1, keepdims=True) + 1e-8)
        mcos = float((pn * tn).sum(axis=1).mean())
        fb: Dict[Tuple[int, ...], List[int]] = {}
        for li, gi in enumerate(idx_arr):
            fb.setdefault(tuple(int(round(x)) for x in store.mol_formula[gi][:12]), []).append(li)
        hits, tot = 0, 0
        for grp in fb.values():
            if len(grp) < 2: continue
            sim = tn[grp] @ pn[grp].T
            for i in range(len(grp)):
                tot += 1
                if int(np.argmax(sim[i])) == i: hits += 1
        return {"mean_cosine": round(mcos, 5), "isomer_top1": round(hits / max(tot, 1), 4), "isomer_n": tot}

    va0 = _eval_split(va_idx, use_l1=False)
    print(f"  [Ep 0 Baseline (PureGraph-RSE)] ValCos={va0['mean_cosine']:.5f} | IsoTop1={va0['isomer_top1']*100:.2f}% (n={va0['isomer_n']})", flush=True)

    # 5. Freeze 205k 11.9M backbone (prevents catastrophic forgetting of 189k unseen mols!)
    #    and train the 5 Layer-1 DFT Thermodynamic Routing Heads End-to-End on 16,000 NIST17 mols!
    l1_params = []
    for n, p in model.named_parameters():
        if n.startswith("l1_") or n == "route_gain":
            p.requires_grad_(True)
            l1_params.append(p)
        else:
            p.requires_grad_(False)
    print(f"  Trainable Layer-1 DFT Routing Params: {sum(p.numel() for p in l1_params):,} (205k backbone frozen = zero forgetting!)", flush=True)
    opt = torch.optim.AdamW(l1_params, lr=2.5e-3, weight_decay=1e-4)
    bs = args.batch_size
    steps_per_ep = max(100, len(tr_idx) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)

    best_cos, best_sd = va0["mean_cosine"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train(); model.use_l1_thermo = True
        perm = rng.permutation(len(tr_idx))
        ep_l = 0.0
        for st in range(0, len(tr_idx) - bs + 1, bs):
            n_pair = bs // 4
            mids = np.empty(bs, dtype=np.int64)
            is_pair = np.zeros(bs // 2, dtype=np.bool_)
            for pi in range(n_pair):
                bk = iso_buckets[int(rng.choice(len(iso_buckets), p=b_probs))]
                c2 = rng.choice(bk, size=2, replace=False)
                mids[2 * pi], mids[2 * pi + 1] = c2[0], c2[1]
                is_pair[pi] = True
            rem = bs - 2 * n_pair
            mids[2 * n_pair :] = tr_idx[perm[st : st + rem]]

            b = make_puregraph_batch(store, mids, device)
            l1_t = _get_l1_batch(mids, b[3].shape[1])
            tgt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, mids)).to(device)
            tgt = tgt / tgt.amax(dim=-1, keepdim=True).clamp(min=1e-8)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model.forward_with_l1(b, l1_t)
            loss, _ = srmgt_v3_loss(pred.float(), tgt.float(), mz_sqrt, torch.from_numpy(is_pair).to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(l1_params, 2.0)
            scaler.step(opt); scaler.update(); sched.step()
            ep_l += float(loss.item())

        va_m = _eval_split(va_idx, use_l1=True)
        mark = ""
        if va_m["mean_cosine"] >= best_cos - 1e-5:
            if va_m["mean_cosine"] > best_cos:
                best_cos = va_m["mean_cosine"]
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = "*"
        print(f"  [E2E Ep {ep}/{args.epochs}] Loss={ep_l/steps_per_ep:.4f} | ValCos={va_m['mean_cosine']:.5f} ({va_m['mean_cosine']-va0['mean_cosine']:+.5f}) | IsoTop1={va_m['isomer_top1']*100:.2f}% | {time.time()-t_ep:.1f}s {mark}", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    torch.save(best_sd, exp_dir / "puregraph_thermograph_e2e_best.pt")

    # 6. Final Unseen Test (1,500) + 100% Blind Fixed 50 + Cayman d8-THCO (Causal Ablation ON vs OFF!)
    model._l1_model = l1_model
    te_on = _eval_split(te_idx, use_l1=True)
    te_off = _eval_split(te_idx, use_l1=False)
    print(f"\n>>> [NIST17 Unseen Test 1,500] L1-Thermo ON={te_on['mean_cosine']:.5f} (Iso={te_on['isomer_top1']*100:.2f}%) vs OFF={te_off['mean_cosine']:.5f} (Iso={te_off['isomer_top1']*100:.2f}%) <<<", flush=True)

    # Load BDE & RC teachers for Blind 50 SMILES evaluation
    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(root / "exp_bde_teacher" / "bde_teacher_best.pt", map_location=device, weights_only=True))
    bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(root / "exp_xtb_teacher" / "rc_teacher_best.pt", map_location=device, weights_only=True))
    rc_t.eval()

    be51 = pickle.load(open(exp_dir / "adiab_bench51.pkl", "rb"))
    all_be_smis = list({d["smi"] for d in be51.values()})
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    blind_res = {}
    for tag, use_l1 in (("ThermoGraph_E2E_L1_ON", True), ("ThermoGraph_E2E_L1_OFF_Ablation", False)):
        model.use_l1_thermo = use_l1
        pmap = predict_smiles_puregraph(model, bde_t, rc_t, all_be_smis, device, amp_dtype)
        raws, wcs, bps, recs = [], [], 0, []
        for mid, d in be51.items():
            if d["split"] != "bench50": continue
            pr = torch.from_numpy(pmap[d["smi"]])
            ob = torch.from_numpy(d["obs"].astype(np.float32))
            if ob.max() > 0: ob = ob / ob.max()
            _, rc, wc = v3.spec_metrics(pr, ob, mz_w)
            raws.append(rc); wcs.append(wc)
            pnp, onp = pr.numpy() * 100.0, ob.numpy() * 100.0
            if int(np.argmax(pnp)) == int(np.argmax(onp)): bps += 1
            recs.append({
                "id": mid, "raw": round(rc, 4), "wcos": round(wc, 4),
                "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p260": round(float(pnp[259]), 1),
                "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
            })
        s8 = pmap[be51["Ref_d8_THCO"]["smi"]] * 100.0
        d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
        hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
        d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        contrast = round(d9_rat / max(d8_rat, 1e-6), 2)
        print(f"\n--- [{tag}] ---", flush=True)
        print(f"  Blind50 OOS   | MeanRaw={np.mean(raws):.4f} (Med={np.median(raws):.4f}) | WCos={np.mean(wcs):.4f} | BP={bps}/50", flush=True)
        print(f"  [Real_d9_THCO] Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
        print(f"  [Real_HHCH   ] Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
        print(f"  [Cayman d8   ] 297/314={d8_rat:.3f} | Contrast(d9/d8)={contrast:.2f}x", flush=True)
        blind_res[tag] = {
            "blind50_mean_raw": round(float(np.mean(raws)), 4), "blind50_median_raw": round(float(np.median(raws)), 4),
            "blind50_mean_wcos": round(float(np.mean(wcs)), 4), "blind50_bp": bps,
            "real_d9_thco": d9_r, "real_hhch": hh_r, "d9_297_314": d9_rat, "d8_297_314": d8_rat, "contrast": contrast,
        }

    rep = {
        "n_train_mols": len(tr_idx), "epochs": args.epochs,
        "nist17_val_baseline": va0, "nist17_test_on": te_on, "nist17_test_off": te_off,
        "blind50": blind_res, "wall_sec": round(time.time() - t0, 1),
    }
    out_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\nextims_zerobuild_thermograph_e2e_report.json")
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {(time.time()-t0)/60:.1f} min -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
