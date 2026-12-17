"""
NExtIMS PureGraph-RSE-Single (Zero-FP Single Model with Direct Cleavage-Endpoint RSE & Cation Stability):
  Built directly on PureGraphSPDQuantum (11.9M, ZERO 10,430-dim Morgan/RDK/AP/TT fingerprints):
    - Uses frag_mask to identify WHICH endpoint atom of each exact 1/2-bond cut (u, v) belongs to
      Fragment F (f_end) vs Complement C (c_end).
    - Reads exact endpoint quantum/radical descriptors right at the newly formed radical/cation center:
        * Endpoint Radical Stabilization Energy proxy (RSE): atom_xh_bde at cleaved endpoint (lower = more stable radical!)
        * Endpoint Carbocation Stability: cat_de_ev at cleaved endpoint (lower = more stable carbocation!)
        * Endpoint M+. Hole Density: dq_hole at cleaved endpoint
        * Endpoint Ionization-Induced X-H Weakening: min_xh_dwbo at cleaved endpoint
    - Directly injects Stevenson's Rule + Leaving-Radical RSE into:
        1. rse_charge_proj (charge competition phi_F vs phi_C: F+ stability + leaving C. RSE!)
        2. rse_cleave_proj (cleavage probability: joint thermodynamic product stability!)
    - Warm-starts from puregraph_spd_best.pt (16 ep) and trains 14 more epochs (total 30 ep) to convergence.
    - Supports toggle `use_rse=True/False` for exact 1-to-1 causal ablation at evaluation time!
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
from precompute_exact_cut_quantum_cache import safe_boundaries
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_srmgt_v3 import csr_to_dense_batch, srmgt_v3_loss
from train_srmgt_v8 import SRMGTv8DataStore
from train_puregraph_spd_quantum import (
    PureGraphSPDQuantum,
    compute_spd_batch,
    make_puregraph_batch,
)
from train_rag_mol_editor import _featurize_mol_dual


class PureGraphRSESingle(PureGraphSPDQuantum):
    """Zero-FP Single Model with Direct Cleavage-Endpoint RSE + Carbocation Stability (Stevenson's Rule)."""

    def __init__(self, d_model: int = 256, n_layers: int = 6, n_heads: int = 8, spec_dim: int = 1000, dropout: float = 0.10):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads, spec_dim=spec_dim, dropout=dropout)
        # Zero-init residual physics heads so warm-start begins cleanly at PureGraphSPDQuantum state
        self.rse_charge_proj = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 1))
        self.rse_cleave_proj = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 1))
        for head in (self.rse_charge_proj, self.rse_cleave_proj):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.use_rse = True  # Toggle for exact 1-to-1 causal ablation!

    def forward(
        self,
        atom_feat: torch.Tensor,
        adj_code: torch.Tensor,
        atom_mask: torch.Tensor,
        frag_mask: torch.Tensor,
        frag_valid: torch.Tensor,
        frag_m1: torch.Tensor,
        frag_m2: torch.Tensor,
        mol_m0: torch.Tensor,
        mol_formula: torch.Tensor,
        atom_xh_bde: torch.Tensor,
        mol_ie: torch.Tensor,
        atom_rc: torch.Tensor,
        frag_exact_cuts: torch.Tensor,
        frag_exact_q: torch.Tensor,
    ) -> torch.Tensor:
        B, N, _ = atom_feat.shape
        K = frag_mask.shape[1]
        device = atom_feat.device

        # 1. Exact Shortest-Path Distance Matrix SPD[b, i, j] on GPU
        spd = compute_spd_batch(adj_code, atom_mask, max_dist=15)

        # 2. Layer-1 Quantum + Topological Atom Representation (ZERO FP!)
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
                q0_a * 3.0,
                dq_a * 5.0,
                xh_dw_a * 20.0,
                cat_de_n,
                axh_bde_n,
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

        # 3. 2-Layer Local Bond-Aware MPNN
        adj_bin = (adj_code > 0).to(ha.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        bond_hist = F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(ha.dtype)
        bond_hist = (bond_hist * atom_mask[:, None, :, None].to(ha.dtype)).sum(dim=2)
        bond_ctx = self.bond_hist_proj(bond_hist)
        for l_idx in range(2):
            nbr = (torch.bmm(adj_bin, self.mpnn_msg[l_idx](ha)) + bond_ctx) / deg
            ha = (ha + self.mpnn_upd[l_idx](torch.cat([ha, nbr], dim=-1))) * atom_mask.unsqueeze(-1).to(ha.dtype)

        # 4. 6-Layer Graphormer with Exact SPD[i, j] Spatial Bias
        for layer in self.layers:
            ha = layer(ha, spd, adj_code, atom_mask)

        # 5. Pure-Graph Multi-Query Readout
        q_tok = self.readout(ha, atom_mask).reshape(B, -1)
        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(ha.dtype)
        h_mean = ha.sum(dim=1) / denom
        h_max = ha.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(dim=1).values
        mol_ie_n = ((mol_ie.float() - 12.0) / 3.0).clamp(-4.0, 4.0)
        mol_meta = torch.cat([mol_formula.float() / 20.0, mol_ie_n.unsqueeze(-1), mol_m0.float().unsqueeze(-1) / 500.0], dim=-1).to(ha.dtype)
        h_fused = self.global_proj(torch.cat([q_tok, h_mean, h_max, mol_meta], dim=-1))
        hg = self.g_ctx_proj(h_fused)

        # 6. Exact 2-Bond Cut-Edge + Cleavage-Endpoint RSE & Cation Stability Routing (FP32)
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

            # --- EXACT CLEAVAGE-ENDPOINT RSE & CATION STABILITY (F side vs C side!) ---
            u_in_f = m_f[bi, ki, cu] > 0.5  # (B, K, 2)
            f_end = torch.where(u_in_f, cu, cv)  # exact cleaved atom(s) belonging to Fragment F
            c_end = torch.where(u_in_f, cv, cu)  # exact cleaved atom(s) belonging to Complement C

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
                rse_cleave_in = torch.stack(
                    [
                        torch.minimum(f_end_cat, c_end_cat),
                        torch.minimum(f_end_rse, c_end_rse),
                        f_end_rse + c_end_rse,
                        f_end_cat + c_end_cat,
                        (f_end_cat - c_end_cat).abs(),
                        (f_end_rse - c_end_rse).abs(),
                        torch.maximum(f_end_dq, c_end_dq),
                        torch.minimum(f_end_xhdw, c_end_xhdw),
                    ],
                    dim=-1,
                )
                cleave_logit = cleave_logit + self.rse_cleave_proj(rse_cleave_in).squeeze(-1)
            raw_pi = F.softplus(cleave_logit) * frag_valid.float()

            mol_min_dwbo = cut_edges.masked_min(cut_dwbo, frag_valid, -1)
            mol_max_dq = dq_a.masked_fill(~atom_mask, -1.0).amax(dim=-1) * 5.0
            mol_min_xh = (axh_bde.amin(dim=-1) - 95.0) / 20.0
            mol_logit = self.mol_ion_head(torch.cat([hg32, mol_m0.float().unsqueeze(-1) / 500.0, mol_ie_n.unsqueeze(-1), mol_min_dwbo.unsqueeze(-1), mol_max_dq.unsqueeze(-1), mol_min_xh.unsqueeze(-1)], dim=-1)).squeeze(-1)
            raw_mol = F.softplus(mol_logit)

            total_prim = raw_mol + raw_pi.sum(dim=-1) + 1e-6
            mol_flux = raw_mol / total_prim
            pi_k = raw_pi / total_prim.unsqueeze(-1)

            # Stevenson's Rule + Leaving-Radical RSE Charge Competition!
            phi_f = self.charge_pot(torch.cat([h_f, hg_exp, torch.stack([f_dq_sum, f_dq_max * 5.0, f_q0_mean * 3.0, f_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp, torch.stack([c_dq_sum, c_dq_max * 5.0, c_q0_mean * 3.0, c_cat_min], dim=-1)], dim=-1)).squeeze(-1)
            if self.use_rse:
                # F+ + C. stability depends on F_end cation stability + C_end radical stabilization!
                phi_f = phi_f + self.rse_charge_proj(torch.stack([f_end_cat, f_end_dq, c_end_rse, f_end_rse, f_end_xhdw, c_end_xhdw], dim=-1)).squeeze(-1)
                phi_c = phi_c + self.rse_charge_proj(torch.stack([c_end_cat, c_end_dq, f_end_rse, c_end_rse, c_end_xhdw, f_end_xhdw], dim=-1)).squeeze(-1)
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

            mol_iso = self._iso_env(elem_oh.sum(dim=1))
            m0_mz = mol_m0.round().long().unsqueeze(-1) + self.iso_shifts.view(1, 3)
            ok_m0 = (m0_mz >= 1) & (m0_mz <= self.spec_dim)
            routed.scatter_add_(1, (m0_mz - 1).clamp(0, self.spec_dim - 1), mol_flux.unsqueeze(-1) * mol_iso * ok_m0.float())
            routed_norm = routed / routed.amax(dim=-1, keepdim=True).clamp(min=1e-6)

        # 7. Pure-Graph 3-Way Competitive Pathway Gating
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


@torch.no_grad()
def evaluate_single_diag(model, store, eval_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500):
    model.eval()
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(eval_idx, size=min(max_eval, len(eval_idx)), replace=False))
    preds = np.zeros((len(idx), 1000), dtype=np.float32)
    trues = np.zeros((len(idx), 1000), dtype=np.float32)
    for st in range(0, len(idx), 96):
        ed = min(len(idx), st + 96)
        b = make_puregraph_batch(store, idx[st:ed], device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            p = model(*b)
        pf = p.float().cpu().numpy()
        preds[st:ed] = pf / np.maximum(pf.max(axis=1, keepdims=True), 1e-8)
        tr = csr_to_dense_batch(indptr, mz, intensity, idx[st:ed])
        trues[st:ed] = tr / np.maximum(tr.max(axis=1, keepdims=True), 1e-8)

    pn = preds / (np.linalg.norm(preds, axis=1, keepdims=True) + 1e-8)
    tn = trues / (np.linalg.norm(trues, axis=1, keepdims=True) + 1e-8)
    mean_cos = float((pn * tn).sum(axis=1).mean())

    fb: Dict[Tuple[int, ...], List[int]] = {}
    for li, gi in enumerate(idx):
        ft = tuple(int(round(x)) for x in store.mol_formula[gi][:12])
        fb.setdefault(ft, []).append(li)
    iso_hits, iso_tot = 0, 0
    diff_ratios = []
    for grp in fb.values():
        if len(grp) < 2:
            continue
        sub_p, sub_t = pn[grp], tn[grp]
        sim = sub_t @ sub_p.T
        for i in range(len(grp)):
            iso_tot += 1
            if int(np.argmax(sim[i])) == i:
                iso_hits += 1
        d_t = np.abs(sub_t[0] - sub_t[1]).sum()
        d_p = np.abs(sub_p[0] - sub_p[1]).sum()
        if d_t > 0.05:
            diff_ratios.append(float(d_p / d_t))
    return {
        "mean_cosine": round(mean_cos, 6),
        "single_query_isomer_top1": round(iso_hits / max(iso_tot, 1), 6),
        "single_query_isomer_n": iso_tot,
        "hard_diff_ratio_med": round(float(np.median(diff_ratios)) if diff_ratios else 0.0, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--warm-start-pg", type=str, default=r"D:\NExtIMS_scale\exp_puregraph_spd\puregraph_spd_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_puregraph_rse")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--w-query", type=float, default=0.025)
    parser.add_argument("--w-base", type=float, default=0.003)
    parser.add_argument("--tau-query", type=float, default=0.04)
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(2027)
    np.random.seed(2027)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "puregraph_rse_single_best.pt"
    resume_ckpt = out_dir / "puregraph_rse_single_resume.pt"

    print(f"=== [PureGraph-RSE-Single] Zero-FP Single Model + Endpoint RSE & Cation Stability ({device}) ===", flush=True)
    store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=args.mmap)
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

    model = PureGraphRSESingle(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    print(f"  PureGraph-RSE-Single params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M (ZERO Morgan FP!)", flush=True)

    if args.warm_start_pg and Path(args.warm_start_pg).exists() and not resume_ckpt.exists() and not best_ckpt.exists():
        sd = torch.load(args.warm_start_pg, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"  Warm-started from PureGraph-SPD-Quantum ({len(sd)-len(unexpected)}/{len(sd)} matched, {len(missing)} new RSE/Cat endpoint params)", flush=True)

    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    bs = max(16, (args.batch_size // 8) * 8)
    n_groups = bs // 8
    n_micro_per_ep = max(100, len(tr_idx) // bs)
    steps_per_ep = (n_micro_per_ep + args.grad_accum - 1) // args.grad_accum
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.08, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(2027)

    start_ep = 1
    best_score = -1.0
    if resume_ckpt.exists():
        rck = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(rck["state_dict"])
        opt.load_state_dict(rck["opt"])
        sched.load_state_dict(rck["sched"])
        best_score = float(rck.get("best_score", -1.0))
        start_ep = int(rck.get("epoch", 0)) + 1

    va0 = evaluate_single_diag(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
    print(f"  [Initial State] ValCos={va0['mean_cosine']:.5f} | 1Q-IsoTop1={va0['single_query_isomer_top1']*100:.2f}% | DiffRatio={va0['hard_diff_ratio_med']:.3f}", flush=True)

    eye_bs = torch.eye(bs, dtype=torch.bool, device=device)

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
            batch = make_puregraph_batch(store, mids, device)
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

        va = evaluate_single_diag(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
        sel_sc = 0.45 * va["mean_cosine"] + 0.55 * va["single_query_isomer_top1"]
        mark = ""
        if sel_sc > best_score:
            best_score = sel_sc
            torch.save(model.state_dict(), best_ckpt)
            mark = "*"
        torch.save({"epoch": ep, "best_score": best_score, "state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, resume_ckpt)
        inv_n = 1.0 / n_micro_per_ep
        print(
            f"  PureGraph-RSE Ep {ep:2d}/{args.epochs} | rec={m_acc['rec']*inv_n:.4f} diff={m_acc['diff']*inv_n:.4f} "
            f"qry={m_acc['qry']*inv_n:.3f} | ValCos={va['mean_cosine']:.5f} | 1Q-IsoTop1={va['single_query_isomer_top1']*100:.2f}% | "
            f"DiffRatio={va['hard_diff_ratio_med']:.3f} | {time.time()-t_ep:.1f}s {mark}",
            flush=True,
        )

    if resume_ckpt.exists():
        resume_ckpt.unlink()

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.use_rse = True
    te_on = evaluate_single_diag(model, store, te_idx, indptr, mz, intensity, device, amp_dtype, max_eval=5000)
    model.use_rse = False
    te_off = evaluate_single_diag(model, store, te_idx, indptr, mz, intensity, device, amp_dtype, max_eval=5000)
    model.use_rse = True
    print(f"\n=== [Test 5k RSE ON ] MeanCos={te_on['mean_cosine']:.5f} | 1Q-IsoTop1={te_on['single_query_isomer_top1']*100:.2f}% | DiffRatio={te_on['hard_diff_ratio_med']:.3f} ===", flush=True)
    print(f"=== [Test 5k RSE OFF] MeanCos={te_off['mean_cosine']:.5f} | 1Q-IsoTop1={te_off['single_query_isomer_top1']*100:.2f}% | DiffRatio={te_off['hard_diff_ratio_med']:.3f} ===", flush=True)

    report = {
        "model": "PureGraph-RSE-Single (Zero-FP 11.9M Single Model + Cleavage-Endpoint RSE & Cation Stability)",
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "epochs_additional": args.epochs,
        "elapsed_sec": round(time.time() - t0, 1),
        "val_ep0_baseline": va0,
        "test_5k_rse_on": te_on,
        "test_5k_rse_off_ablation": te_off,
    }
    with open(out_dir / "puregraph_rse_single_verification.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved PureGraph-RSE-Single verification report to {out_dir / 'puregraph_rse_single_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
