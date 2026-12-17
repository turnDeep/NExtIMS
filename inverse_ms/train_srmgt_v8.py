"""
SR-MGT v8: Exact Cut-Edge 2-Bond Quantum Fragmentation Transformer (Built on SR-MGT v6)
  Fixes BOTH architectural bugs identified in the v7 audit:
    1. Exact 1-bond (acyclic) & 2-bond (ring) cut representation via cut_edges.boundaries()
       (eliminating the 70.93% ring-cut mismatch where frag_meta passed non-bonded (e1[0], e2[0])!)
       Each true cut bond passes through a shared edge MLP:
         [h_u + h_v, |h_u - h_v|, one_hot(bond_code, 9), (bde-90)/25, (wbo0-1)*2, dwbo*15]
       and is aggregated via cut_edges.pool_edges() (sum, masked_min, masked_max, n_cuts)
       with zero assumption of additive energies!
    2. Replaces molecule-global constant min(f_cat_min, c_cat_min) & min(f_xh_n, c_xh_n) in cleave_in
       with asymmetric cut-specific |f_cat_min - c_cat_min| & |f_xh_n - c_xh_n|.
  Warm-starts from SR-MGT v6 (45.75% single-model record) with zero-init exact-cut residual heads.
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
from train_srmgt_v6 import SRMGTForwardV6, SRMGTv6DataStore
from train_rag_mol_editor import _featurize_mol_dual


class SRMGTv8DataStore(SRMGTv6DataStore):
    """Extends SRMGTv6DataStore with exact 2-bond cut indices & per-bond quantum features."""

    def __init__(self, srmgt_dir: Path, cfp_dir: Path, mmap: bool = True):
        super().__init__(srmgt_dir, cfp_dir, mmap=mmap)
        mm = "r" if mmap else None
        self.frag_exact_cuts = np.load(srmgt_dir / "frag_exact_cuts_u8.npy", mmap_mode=mm)     # (N_frags, 5)
        self.frag_exact_q = np.load(srmgt_dir / "frag_exact_quantum_f16.npy", mmap_mode=mm)    # (N_frags, 6)

    def make_batch_v8(self, mol_ids: np.ndarray, device: torch.device):
        v6_b = self.make_batch_v6(mol_ids, device)
        B = len(mol_ids)
        K_max = v6_b[4].shape[1]

        ecuts = np.zeros((B, K_max, 5), dtype=np.int64)
        eq = np.zeros((B, K_max, 6), dtype=np.float32)
        eq[..., 0:2] = 90.0
        eq[..., 2:4] = 1.0

        for bi, gi in enumerate(mol_ids):
            f0, f1 = int(self.frag_ptr[gi]), int(self.frag_ptr[gi + 1])
            lk = f1 - f0
            if lk > 0:
                ecuts[bi, :lk] = self.frag_exact_cuts[f0:f1]
                eq[bi, :lk] = self.frag_exact_q[f0:f1].astype(np.float32)

        return (
            *v6_b,
            torch.from_numpy(ecuts).to(device, non_blocking=True),
            torch.from_numpy(eq).to(device, non_blocking=True),
        )


class SRMGTForwardV8(SRMGTForwardV6):
    """SR-MGT v8: Exact 1/2-bond cut_edges quantum edge-MLP + pool_edges on top of SR-MGT v6."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        edge_in = 2 * self.graph_dim + 9 + 3  # [h_u+h_v, |h_u-h_v|, bond_oh(9), bde_n, wbo0_n, dwbo_n]
        self.cut_edge_mlp = nn.Sequential(
            nn.Linear(edge_in, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        pool_dim = 32 * 3 + 1  # sum, masked_min, masked_max, n_cuts
        self.exact_cleave_proj = nn.Sequential(nn.Linear(pool_dim, 48), nn.SiLU(), nn.Linear(48, 1))
        self.exact_surv_proj = nn.Sequential(nn.Linear(pool_dim, 32), nn.SiLU(), nn.Linear(32, 1))
        for head in (self.exact_cleave_proj, self.exact_surv_proj):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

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
        frag_exact_cuts=None,
        frag_exact_q=None,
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

        # --- B. Padding-Invariant Atom Graphormer ---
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

        # --- D. v8 Exact Cut-Edge 2-Bond Quantum Fragmentation Routing (FP32) ---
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

            q0_a = atom_rc[..., 0].float() * atom_mask.float()
            dq_a = atom_rc[..., 1].float() * atom_mask.float()
            xh_dw_a = atom_rc[..., 2].float().masked_fill(~atom_mask, 0.0)
            has_h_a = (atom_feat[..., 3] > 0) & atom_mask
            cat_de_a = atom_rc[..., 3].float().masked_fill(~has_h_a, 40.0)
            axh_bde = atom_xh_bde.float().masked_fill(~atom_mask, 125.0)

            f_dq_sum = torch.bmm(m_f, dq_a.unsqueeze(-1)).squeeze(-1)
            c_dq_sum = torch.bmm(m_c, dq_a.unsqueeze(-1)).squeeze(-1)
            f_dq_max = dq_a.unsqueeze(1).masked_fill(m_f < 0.5, -1.0).amax(dim=-1)
            c_dq_max = dq_a.unsqueeze(1).masked_fill(m_c < 0.5, -1.0).amax(dim=-1)
            f_q0_mean = torch.bmm(m_f, q0_a.unsqueeze(-1)).squeeze(-1) / sz_f.squeeze(-1)
            c_q0_mean = torch.bmm(m_c, q0_a.unsqueeze(-1)).squeeze(-1) / sz_c.squeeze(-1)
            f_cat_min = (cat_de_a.unsqueeze(1).masked_fill(m_f < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0
            c_cat_min = (cat_de_a.unsqueeze(1).masked_fill(m_c < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0

            f_xh_dw = xh_dw_a.unsqueeze(1).masked_fill(m_f < 0.5, 0.0).amin(dim=-1) * 20.0
            c_xh_dw = xh_dw_a.unsqueeze(1).masked_fill(m_c < 0.5, 0.0).amin(dim=-1) * 20.0
            f_xh_n = (axh_bde.unsqueeze(1).masked_fill(m_f < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0
            c_xh_n = (axh_bde.unsqueeze(1).masked_fill(m_c < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0

            # Exact 1/2-bond cut_edges representation (NO 70.93% ring-cut mismatch!)
            if frag_exact_cuts is not None and frag_exact_q is not None:
                cu = torch.stack([frag_exact_cuts[..., 0], frag_exact_cuts[..., 2]], dim=-1).long().clamp(0, N - 1)  # (B, K, 2)
                cv = torch.stack([frag_exact_cuts[..., 1], frag_exact_cuts[..., 3]], dim=-1).long().clamp(0, N - 1)  # (B, K, 2)
                nc = frag_exact_cuts[..., 4].long()  # (B, K) in {0, 1, 2}
                cval = torch.stack([nc >= 1, nc >= 2], dim=-1) & frag_valid.unsqueeze(-1)  # (B, K, 2)

                bi = torch.arange(B_, device=device).view(B_, 1, 1)
                bc = adj_code[bi, cu, cv].long().clamp(0, 8)
                bo = F.one_hot(bc, num_classes=9).float()
                ha_u = ha32[bi, cu]
                ha_v = ha32[bi, cv]

                bde2 = (frag_exact_q[..., 0:2].float() - 90.0) / 25.0
                wbo2 = (frag_exact_q[..., 2:4].float() - 1.0) * 2.0
                dwbo2 = frag_exact_q[..., 4:6].float() * 15.0

                e_in = torch.cat([ha_u + ha_v, (ha_u - ha_v).abs(), bo, bde2.unsqueeze(-1), wbo2.unsqueeze(-1), dwbo2.unsqueeze(-1)], dim=-1)
                e_hid = self.cut_edge_mlp(e_in)  # (B, K, 2, 32)
                e_pool = cut_edges.pool_edges(e_hid, cval)  # (B, K, 97)

                # Use exact cut features for legacy v6 scalar slots too (zero mismatch!)
                cut_wbo0 = cut_edges.masked_min(wbo2, cval, -1)
                cut_dwbo = cut_edges.masked_min(dwbo2, cval, -1)
                cut_bde_n = cut_edges.masked_min(bde2, cval, -1)
                h_u = ha_u[:, :, 0, :]
                h_v = ha_v[:, :, 0, :]
            else:
                e_pool = torch.zeros((B_, K_, 97), device=device, dtype=torch.float32)
                cut_wbo0 = (frag_rc[..., 0].float() - 1.0) * 2.0
                cut_dwbo = frag_rc[..., 1].float() * 15.0
                cut_bde_n = (frag_cut_bde.float() - 90.0) / 25.0
                u_idx = frag_meta[..., 0].long().clamp(0, N - 1)
                v_idx = frag_meta[..., 1].long().clamp(0, N - 1)
                h_u = torch.gather(ha32, 1, u_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))
                h_v = torch.gather(ha32, 1, v_idx.unsqueeze(-1).expand(-1, -1, self.graph_dim))

            mol_ie_n = (mol_ie.float() - 12.0) / 3.0
            mol_min_dwbo = cut_edges.masked_min(cut_dwbo, frag_valid, -1)
            mol_max_dq = dq_a.masked_fill(~atom_mask, -1.0).amax(dim=-1) * 5.0
            mol_min_xh = (axh_bde.amin(dim=-1) - 95.0) / 20.0

            c_emb = torch.cat(
                [self.cut_type_emb(frag_meta[..., 2].long().clamp(0, 1)), self.cut_bond_emb(frag_meta[..., 3].long().clamp(0, 8))],
                dim=-1,
            )
            hg_exp = hg32.unsqueeze(1).expand(-1, K_, -1)

            # 1. Cleavage & Molecular-Ion Competition (FIXED: asymmetric |f - c| + exact 2-bond e_pool!)
            cleave_in = torch.stack(
                [cut_wbo0, cut_dwbo, torch.abs(f_dq_sum - c_dq_sum), torch.abs(f_cat_min - c_cat_min), cut_bde_n, torch.abs(f_xh_n - c_xh_n)],
                dim=-1,
            )
            cleave_logit = self.cleave_head(torch.cat([h_f + h_c, torch.abs(h_f - h_c), h_u + h_v, hg_exp, c_emb], dim=-1)).squeeze(-1)
            cleave_logit = cleave_logit + self.rc_cleave_proj(cleave_in).squeeze(-1) + self.exact_cleave_proj(e_pool).squeeze(-1)
            raw_pi = F.softplus(cleave_logit) * frag_valid.float()

            mol_in = torch.stack([mol_ie_n, mol_min_dwbo, mol_max_dq, mol_min_xh], dim=-1)
            mol_logit = self.mol_ion_head(torch.cat([hg32, mol_m0.float().unsqueeze(-1) / 500.0], dim=-1)).squeeze(-1)
            mol_logit = mol_logit + self.rc_mol_proj(mol_in).squeeze(-1)
            raw_mol = F.softplus(mol_logit)

            total_prim = raw_mol + raw_pi.sum(dim=-1) + 1e-6
            mol_flux = raw_mol / total_prim
            pi_k = raw_pi / total_prim.unsqueeze(-1)

            # 2. Stevenson's Rule Charge Competition
            phi_f = self.charge_pot(torch.cat([h_f, hg_exp], dim=-1)).squeeze(-1) + self.rc_charge_proj(torch.stack([f_dq_sum, f_dq_max * 5.0, f_q0_mean * 3.0, f_cat_min], dim=-1)).squeeze(-1)
            phi_c = self.charge_pot(torch.cat([h_c, hg_exp], dim=-1)).squeeze(-1) + self.rc_charge_proj(torch.stack([c_dq_sum, c_dq_max * 5.0, c_q0_mean * 3.0, c_cat_min], dim=-1)).squeeze(-1)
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

            hg_2k = hg32.unsqueeze(1).expand(-1, 2 * K_, -1)
            stop_logits = self.surv_head(torch.cat([h_all, hg_2k, mass_all.float().unsqueeze(-1) / 500.0], dim=-1)).squeeze(-1)
            stop_logits = stop_logits + self.rc_surv_proj(torch.stack([self_dq_2k, self_xhdw_2k, cut_dw_2k, self_xhb_2k], dim=-1)).squeeze(-1)
            stop_logits = stop_logits + self.exact_surv_proj(e_pool_2k).squeeze(-1)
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
            dh_logits = self.dh_head(torch.cat([h_all, hg_2k, c_emb_2k], dim=-1))
            dh_logits = dh_logits + self.rc_dh_proj(torch.stack([self_xhdw_2k, part_xhdw_2k, self_dq_2k, self_xhb_2k], dim=-1))
            dh_all = F.softmax(dh_logits, dim=-1)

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


@torch.no_grad()
def predict_smiles_v8(
    model: SRMGTForwardV8,
    bde_t: BDETeacherGNN,
    rc_t: RadicalCationTeacherGNN,
    smiles_list: List[str],
    device: torch.device,
    amp_dtype,
) -> Dict[str, np.ndarray]:
    """Live inference with exact cut_edges.boundaries() parity."""
    model.eval()
    bde_t.eval()
    rc_t.eval()
    bit_shifts = np.arange(64, dtype=np.uint64)
    valid = [(s, f) for s in smiles_list if (f := _featurize_mol_dual(s)) is not None]
    out = {}
    for st in range(0, len(valid), 64):
        chunk = valid[st : st + 64]
        B = len(chunk)
        N_max = max(f[4].shape[0] for _, f in chunk)
        K_max = max(1, max(len(f[6]) for _, f in chunk))

        fp1, fp2 = np.vstack([f[0] for _, f in chunk]), np.vstack([f[1] for _, f in chunk])
        desc = np.vstack([f[2] for _, f in chunk])
        fp_x = np.hstack([np.log1p(fp1.astype(np.float32)), np.log1p(fp2.astype(np.float32)), desc.astype(np.float32)])

        af = np.zeros((B, N_max, 14), dtype=np.uint8)
        ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        fm_u64 = np.zeros((B, K_max), dtype=np.uint64)
        fv = np.zeros((B, K_max), dtype=np.bool_)
        m1 = np.zeros((B, K_max), dtype=np.int32)
        m2 = np.zeros((B, K_max), dtype=np.int32)
        fmeta = np.zeros((B, K_max, 4), dtype=np.int32)
        m0 = np.array([f[10] for _, f in chunk], dtype=np.int32)
        ecuts = np.zeros((B, K_max, 5), dtype=np.int64)
        cu = np.zeros((B, K_max, 2), dtype=np.int64)
        cv = np.zeros((B, K_max, 2), dtype=np.int64)

        for bi, (_, f) in enumerate(chunk):
            ln = f[4].shape[0]
            af[bi, :ln] = f[4]
            ac[bi, :ln, :ln] = f[5]
            am[bi, :ln] = True
            lf = len(f[6])
            if lf > 0:
                fm_u64[bi, :lf] = f[6]
                fv[bi, :lf] = True
                m1[bi, :lf] = f[7]
                m2[bi, :lf] = f[8]
                fmeta[bi, :lf] = f[9]
                u_k, v_k, val_k, _ = safe_boundaries(f[5], np.array(f[6], dtype=np.uint64))
                cu[bi, :lf] = u_k
                cv[bi, :lf] = v_k
                ecuts[bi, :lf, 0] = u_k[:, 0]
                ecuts[bi, :lf, 1] = v_k[:, 0]
                ecuts[bi, :lf, 2] = u_k[:, 1]
                ecuts[bi, :lf, 3] = v_k[:, 1]
                ecuts[bi, :lf, 4] = val_k.sum(axis=1)

        f_bin = ((fm_u64[..., None] >> bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)
        af_t = torch.from_numpy(af).to(device)
        ac_t = torch.from_numpy(ac).long().to(device)
        am_t = torch.from_numpy(am).to(device)
        u_flat = torch.from_numpy(cu.reshape(B, K_max * 2)).to(device)
        v_flat = torch.from_numpy(cv.reshape(B, K_max * 2)).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            hb, hgb = bde_t.encode_atoms(af_t, ac_t, am_t)
            axh = bde_t.predict_xh(hb, hgb).float()
            bde2 = bde_t.predict_bonds(hb, hgb, ac_t, u_flat, v_flat).float().view(B, K_max, 2)

            hr, hrm, hrx = rc_t.encode_atoms(af_t, ac_t, am_t)
            ie_p, arc_p = rc_t.predict_mol_and_atoms(hr, hrm, hrx, am_t)
            rc2 = rc_t.predict_bonds(hr, hrm, ac_t, u_flat, v_flat).float().view(B, K_max, 2, 2)

            eq = torch.cat([bde2, rc2[..., 0], rc2[..., 1]], dim=-1)  # (B, K, 6)
            pred = model(
                torch.from_numpy(fp_x).to(device),
                af_t,
                ac_t,
                am_t,
                torch.from_numpy(f_bin).to(device),
                torch.from_numpy(fv).to(device),
                torch.from_numpy(m1).long().to(device),
                torch.from_numpy(m2).long().to(device),
                torch.from_numpy(fmeta).long().to(device),
                torch.from_numpy(m0).long().to(device),
                atom_xh_bde=axh,
                frag_cut_bde=bde2[..., 0],
                mol_ie=ie_p.float(),
                atom_rc=arc_p.float(),
                frag_rc=rc2[:, :, 0, :],
                frag_exact_cuts=torch.from_numpy(ecuts).to(device),
                frag_exact_q=eq,
            )
        p = pred.float().cpu().numpy()
        mx = np.maximum(p.max(axis=1, keepdims=True), 1e-8)
        p = p / mx
        for bi, (s, _) in enumerate(chunk):
            out[s] = p[bi]
    return out


@torch.no_grad()
def evaluate_v8_diagnostics(model, store, eval_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500):
    model.eval()
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(eval_idx, size=min(max_eval, len(eval_idx)), replace=False))
    preds = np.zeros((len(idx), 1000), dtype=np.float32)
    trues = np.zeros((len(idx), 1000), dtype=np.float32)
    for st in range(0, len(idx), 64):
        ed = min(len(idx), st + 64)
        batch = store.make_batch_v8(idx[st:ed], device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            p = model(*batch)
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
        sub_p = pn[grp]
        sub_t = tn[grp]
        sim = sub_t @ sub_p.T
        for i in range(len(grp)):
            iso_tot += 1
            if int(np.argmax(sim[i])) == i:
                iso_hits += 1
        if len(grp) >= 2:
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
    parser.add_argument("--warm-start-v6", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v6\srmgt_v6_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v8")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--w-query", type=float, default=0.025)
    parser.add_argument("--w-base", type=float, default=0.003)
    parser.add_argument("--tau-query", type=float, default=0.04)
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(1337)
    np.random.seed(1337)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "srmgt_v8_best.pt"
    resume_ckpt = out_dir / "srmgt_v8_resume.pt"

    print(f"=== [SR-MGT v8] Exact Cut-Edge 2-Bond Quantum Fragmentation Transformer ({device}) ===", flush=True)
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

    model = SRMGTForwardV8().to(device)
    print(f"  SR-MGT v8 params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    if args.warm_start_v6 and Path(args.warm_start_v6).exists() and not resume_ckpt.exists() and not best_ckpt.exists():
        sd6 = torch.load(args.warm_start_v6, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(sd6, strict=False)
        print(f"  Warm-started from SR-MGT v6 ({len(sd6)-len(unexpected)}/{len(sd6)} matched, {len(missing)} new exact-cut params)", flush=True)

    if resume_ckpt.exists():
        model.load_state_dict(torch.load(resume_ckpt, map_location=device, weights_only=False)["state_dict"])
    elif best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))

    va0 = evaluate_v8_diagnostics(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
    print(f"  [Initial State] ValCos={va0['mean_cosine']:.5f} | 1Q-IsoTop1={va0['single_query_isomer_top1']*100:.2f}% | DiffRatio={va0['hard_diff_ratio_med']:.3f}", flush=True)

    mz_sqrt = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)
    bs = max(16, (args.batch_size // 8) * 8)
    n_groups = bs // 8
    n_micro_per_ep = max(100, len(tr_idx) // bs)
    steps_per_ep = (n_micro_per_ep + args.grad_accum - 1) // args.grad_accum
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.08, anneal_strategy="cos")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(1337)

    start_ep = 1
    best_score = -1.0
    if resume_ckpt.exists():
        rck = torch.load(resume_ckpt, map_location=device, weights_only=False)
        opt.load_state_dict(rck["opt"])
        sched.load_state_dict(rck["sched"])
        best_score = float(rck.get("best_score", -1.0))
        start_ep = int(rck.get("epoch", 0)) + 1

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
                batch = store.make_batch_v8(mids, device)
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

            va = evaluate_v8_diagnostics(model, store, va_idx, indptr, mz, intensity, device, amp_dtype, max_eval=2500)
            sel_sc = 0.45 * va["mean_cosine"] + 0.55 * va["single_query_isomer_top1"]
            mark = ""
            if sel_sc > best_score:
                best_score = sel_sc
                torch.save(model.state_dict(), best_ckpt)
                mark = "*"
            torch.save({"epoch": ep, "best_score": best_score, "state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, resume_ckpt)
            inv_n = 1.0 / n_micro_per_ep
            print(
                f"  SR-MGT v8 Ep {ep:2d}/{args.epochs} | rec={m_acc['rec']*inv_n:.4f} diff={m_acc['diff']*inv_n:.4f} "
                f"qry={m_acc['qry']*inv_n:.3f} base={m_acc['base']*inv_n:.3f} | "
                f"ValCos={va['mean_cosine']:.5f} | 1Q-IsoTop1={va['single_query_isomer_top1']*100:.2f}% | "
                f"DiffRatio={va['hard_diff_ratio_med']:.3f} | {time.time()-t_ep:.1f}s {mark}",
                flush=True,
            )

        if resume_ckpt.exists():
            resume_ckpt.unlink()

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    te = evaluate_v8_diagnostics(model, store, te_idx, indptr, mz, intensity, device, amp_dtype, max_eval=5000)
    print(f"\n=== [SR-MGT v8 Test 5k] MeanCos={te['mean_cosine']:.5f} | 1Q-IsomerTop1={te['single_query_isomer_top1']*100:.2f}% (n={te['single_query_isomer_n']}) | DiffRatio={te['hard_diff_ratio_med']:.3f} ===", flush=True)

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"
    preds_real = predict_smiles_v8(model, bde_t, rc_t, [d9_smi, d8_smi], device, amp_dtype)
    real_diag = {
        "delta9_297_314_ratio": round(float(preds_real[d9_smi][296] / max(preds_real[d9_smi][313], 1e-8)), 4),
        "delta8_297_314_ratio": round(float(preds_real[d8_smi][296] / max(preds_real[d8_smi][313], 1e-8)), 4),
        "delta9_peaks_rel100": {str(m): round(float(preds_real[d9_smi][m - 1] * 100.0), 1) for m in (43, 231, 271, 297, 313, 314, 356)},
        "delta8_peaks_rel100": {str(m): round(float(preds_real[d8_smi][m - 1] * 100.0), 1) for m in (43, 231, 271, 297, 313, 314, 356)},
    }
    print(f"  [Real v8 d9 vs d8] {json.dumps(real_diag)}", flush=True)

    report = {
        "model": "SR-MGT v8 (Exact 2-Bond Cut-Edge Quantum Transformer)",
        "epochs": args.epochs,
        "elapsed_sec": round(time.time() - t0, 1),
        "val_ep0_baseline": va0,
        "test_5k": te,
        "real_d9_vs_d8": real_diag,
    }
    with open(out_dir / "srmgt_v8_verification.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved SR-MGT v8 verification report to {out_dir / 'srmgt_v8_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
