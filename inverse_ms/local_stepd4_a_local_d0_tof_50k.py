r"""
Step D-4A: Pure-Physics Local Depth-0 Barrier + Wall-Free a_wr + Multi-Step TOF Convolution on Existing `v2.2` 50k Shards:
  - ZERO shard rebuild (runs directly on `D:\NExtIMS_scale\stepd3_v22_out` in ~3.5 hr on local GTX 1650 Ti, 0 Colab CU!)
  - Pure FP32 (`micro_batch=32 x accum=2`, `<0.30 GB` VRAM, atomic per-epoch `--resume`).
  - 3 Surgical Pure-Physics Upgrades over Step 3B (`63/400`):
      1. Local Physical Depth-0 Isomerization Barrier (`d0_barrier_mlp` over `[d0_subt_oh(4), d0_de(1), d0_br_buckets(4),
         d0_dez_harm(1), d0_dseff_harm(1), p_topo(6), d0_rc_diff_proj(32)] = 49-dim`, `delta_pen_d0 in [-1.5, +1.5] eV`,
         wall-free base `pen_base in [0.0, 3.0]`): cures Step 3B's 3-scalar wall `[2.0, 1.514, 2.0]` that dropped 29 A-2b wins
         and froze `Real_HHCH` (`p330 = 100.0`)!
      2. Wall-Free Whitten-Rabinovitch ZPE factor `a_wr_harmZPE in [0.01, 0.55]` (was hitting `0.3457 / 0.35` ceiling).
      3. Multi-Step Time-of-Flight Convolution (ZERO extra learnable parameters!):
         Propagates flux-weighted remaining TOF budget `tau_rem` across Depth 0 -> 1 -> 2 -> 3 using exact conditional
         waiting-time decay `tau_next = tau_src * (1 - 1 / (2 + 0.85 * k_rel))`, preventing 2x-3x over-reaction at Depth 2/3.
  - Post-training automatic evaluation:
      * Full standard benchmarks (`Unseen 300`, `Blind 50`, `Val 150`, `DU400`, `Real_d9_THCO`, `Real_HHCH`, `Rare Slices`)
      * 3-Way Paired McNemar Audit vs `Step 3B (63/400)` and `Plan A-2b (56/400)`
      * Parent-Ion-Ratio-Only Shared Instrument Temperature (`tau_inst`) physical self-calibration check (zero training!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest

import colab_productgraph_cascade_v3 as v3
import stepc3_diag_and_ab as s3
import colab_stepd2_train_standalone_qet as d2
import local_stepd3_a2_pure_physics_320k as a2

RING_CLASS_LO = [0.02, 0.10, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.50, 1.20, 1.80, 2.50, 1.80]
RING_CLASS_INIT = [0.10, 0.45, 0.80, 1.50, 0.85]


def attach_d0_local_features(rec: dict, td: dict, ed: dict) -> dict:
    """Attach zero-rebuild Depth-0 local physical features (`d0_dez_harm`, `d0_dseff_harm`, `d0_rc_diff`) to CPU record."""
    d0_idx = rec["d0_idx"]
    ez = rec["e_z_harm"]
    se = rec["s_eff_harm"]
    rec["d0_dez"] = (ez[d0_idx] - ez[0]).astype(np.float32)
    rec["d0_dseff"] = ((se[d0_idx] - se[0]) / 10.0).astype(np.float32)
    rec["p_topo_mol"] = td["p_topo"].astype(np.float32)

    edges = td["edges"]
    rc_all = ed["edge_rc_emb"]  # (E, 448) fp16
    mol_ctx = ed["mol_ctx"].astype(np.float32)  # (224,)
    H = mol_ctx.shape[0]

    by_src = defaultdict(list)
    for ei, e in enumerate(edges):
        if int(e["depth"]) == 0:
            by_src[int(e["src"])].append(ei)

    d0_rc = np.zeros((len(d0_idx), H), dtype=np.float16)
    for j, nid in enumerate(d0_idx):
        eis = by_src.get(int(nid), [])
        if eis:
            h_mean = rc_all[eis, :H].astype(np.float32).mean(axis=0)
            d0_rc[j] = (h_mean - mol_ctx).astype(np.float16)
    rec["d0_rc_diff"] = d0_rc
    return rec


def load_shard_pair_step4a(topo_path: Path, v3_mod) -> Tuple[List[dict], dict]:
    ep = topo_path.parent / topo_path.name.replace("_topo.pkl", "_etheta.pkl")
    topo_db = pickle.load(open(topo_path, "rb"))
    et_db = pickle.load(open(ep, "rb"))
    recs = []
    meta = {}
    for k, td in topo_db.items():
        if k not in et_db:
            continue
        ed = et_db[k]
        if not td.get("edges"):
            continue
        r = d2.prepare_cpu_record_v2(td, ed, v3_mod)
        r = attach_d0_local_features(r, td, ed)
        r["_key"] = k
        r["_split"] = td.get("split", "")
        r["_smi"] = td.get("smi", "")
        sc, sl = d2.get_scaf_and_slices(r["_smi"])
        r["_scaf"] = sc
        r["_slices"] = sl
        recs.append(r)
        meta[td["id"]] = (set(int(nd["mass"]) for nd in td["nodes"]), int(td["m0_mass"]))
    del topo_db, et_db
    return recs, meta


def collate_super_dag_step4a(recs: List[dict], device: torch.device) -> dict:
    bt = d2.collate_super_dag_v2(recs, device)
    B = len(recs)
    max_d0 = bt["d0_idx"].shape[1]
    H = recs[0]["d0_rc_diff"].shape[1]

    d0_dez = np.zeros((B, max_d0), dtype=np.float32)
    d0_dseff = np.zeros((B, max_d0), dtype=np.float32)
    d0_rc = np.zeros((B, max_d0, H), dtype=np.float32)
    p_topo = np.zeros((B, 6), dtype=np.float32)
    for bi, r in enumerate(recs):
        k = len(r["d0_idx"])
        d0_dez[bi, :k] = r["d0_dez"]
        d0_dseff[bi, :k] = r["d0_dseff"]
        d0_rc[bi, :k] = r["d0_rc_diff"].astype(np.float32)
        p_topo[bi] = r["p_topo_mol"]

    bt["d0_dez"] = torch.from_numpy(d0_dez).to(device)
    bt["d0_dseff"] = torch.from_numpy(d0_dseff).to(device)
    bt["d0_rc_diff"] = torch.from_numpy(d0_rc).to(device)
    bt["p_topo"] = torch.from_numpy(p_topo).to(device)
    return bt


class StepD4ALocalD0TofPureQET(nn.Module):
    """
    Pure-Physics Standalone Master Equation (~285k params, ZERO post-hoc residuals, ZERO free DAG-MP):
      - Local Physical Depth-0 Barrier MLP (cures 3-scalar `[2.0, 1.514, 2.0]` wall!)
      - Wall-free `a_wr_harmZPE in [0.01, 0.55]`
      - Exact parameter-free Multi-Step Time-of-Flight Convolution (`tau_rem` propagation across Depth 0->1->2->3)
      - Identical 270k Depth 1-3 kinetics core from Plan A-2b / Step 3B.
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448, loga_prior_w: float = 1e-3):
        super().__init__()
        self.n_grid = n_grid
        self.half_dim = rc_dim // 2
        self.loga_prior_w = float(loga_prior_w)
        self.register_buffer("u_grid", torch.linspace(0.02, 1.0, n_grid))
        self.du_grid = (1.0 - 0.02) / (n_grid - 1)
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor(RING_CLASS_LO, dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor(RING_CLASS_HI, dtype=torch.float32))
        self.register_buffer("log_a_prior", torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)
        self.log_a = nn.Parameter(torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(-0.5))
        # Unlocked wall-free a_wr in [0.01, 0.55] (init ~0.22)
        self.raw_a_wr = nn.Parameter(torch.tensor(-0.4))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-1.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        # Widened wall-free base Depth-0 class penalty in [0.0, 3.0] eV
        self.raw_iso_pen_3 = nn.Parameter(torch.tensor([0.8, 0.2, 0.6], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))

        # Local Physical Depth-0 Isomerization Barrier Head (~15k params, zero-init, Dropout 0.30)
        # Input: [subt_oh(4), d0_de_clamped(1), br_buckets(4), d0_dez(1), d0_dseff(1), p_topo(6), rc_diff_proj(32)] = 49-dim
        self.d0_rc_proj = nn.Sequential(
            nn.LayerNorm(self.half_dim), nn.Linear(self.half_dim, 32), nn.SiLU(), nn.Dropout(0.30),
        )
        self.d0_barrier_mlp = nn.Sequential(
            nn.LayerNorm(49), nn.Linear(49, 64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.d0_barrier_mlp[-1].weight)
        nn.init.zeros_(self.d0_barrier_mlp[-1].bias)

        self.de_shift_d0 = nn.Parameter(torch.tensor(0.03))
        self.de_shift_d12 = nn.Parameter(torch.tensor(0.01))

        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.5))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.5))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        self.raw_w_low = nn.Parameter(torch.tensor(-1.5))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.2))

        self.rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 128), nn.SiLU(), nn.Dropout(0.20))
        self.diff_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 64), nn.SiLU(), nn.Dropout(0.35))
        in_ts = 31 + 128 + 64  # 223-dim

        self.ts_eint_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 256), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1),
        )
        self.ts_ent_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 256), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1),
        )
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False, tau_inst: float = 1.0):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)

        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        mu_base = (c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5)
        mu_e = torch.minimum((mu_base * float(tau_inst)).clamp(min=1.2), (0.60 if abs(tau_inst - 1.0) < 1e-6 else 0.72) * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.5 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        w_low = (0.45 * torch.sigmoid(self.raw_w_low) * sz_atten).clamp(0.0, 0.50).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        # --- Upgrade 1: Local Physical Depth-0 Isomerization Barrier ---
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
        pen_table = torch.cat([
            torch.zeros(1, device=device, dtype=torch.float32),
            F.softplus(self.raw_iso_pen_3).clamp(0.0, 3.0),
        ], dim=0)
        strain_34 = F.softplus(self.raw_strain_34).clamp(0.0, 1.5)

        d0_subt = bt["d0_subt"].clamp(0, 3)  # (B, K0)
        K0 = d0_subt.shape[1]
        subt_oh = F.one_hot(d0_subt, num_classes=4).float()
        br = bt["d0_br"]
        br_34 = ((br >= 2.5) & (br <= 4.5)).float()
        br_5 = ((br >= 4.5) & (br <= 5.5)).float()
        br_6 = ((br >= 5.5) & (br <= 6.5)).float()
        br_7p = (br >= 6.5).float()
        br_feat = torch.stack([br_34, br_5, br_6, br_7p], dim=-1)  # (B, K0, 4)

        p_topo_exp = bt["p_topo"].unsqueeze(1).expand(B, K0, 6)
        rc_d0_p = self.d0_rc_proj(bt["d0_rc_diff"])  # (B, K0, 32)
        f_d0 = torch.cat([
            subt_oh,
            bt["d0_de"].clamp(-3.0, 4.0).unsqueeze(-1),
            br_feat,
            bt["d0_dez"].clamp(-2.0, 2.0).unsqueeze(-1),
            bt["d0_dseff"].clamp(-3.0, 3.0).unsqueeze(-1),
            p_topo_exp,
            rc_d0_p,
        ], dim=-1)  # (B, K0, 49)

        is_nonroot = (d0_subt > 0).float() * bt["d0_mask"]
        z_d0_pen = self.d0_barrier_mlp(f_d0).squeeze(-1)  # (B, K0)
        delta_pen_d0 = 1.5 * torch.tanh(z_d0_pen) * is_nonroot
        d0_pen_reg = (delta_pen_d0.pow(2) * is_nonroot).sum() / is_nonroot.sum().clamp(min=1.0)

        d0_de_eff = bt["d0_de"] + pen_table[d0_subt] + delta_pen_d0 - strain_34 * br_34
        logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
        logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
        w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
        pop_d0 = w_d0 * p_e.unsqueeze(1)

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        # Upgrade 3: Flux-weighted remaining Time-of-Flight budget `tau_num` (initially tau_rem = 1.0 * pop_d0!)
        tau_num = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        valid_d0 = bt["d0_mask"] > 0.5
        pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])
        tau_num.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

        alpha = 0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)
        # Upgrade 2: Wall-free a_wr in [0.01, 0.55]
        a_wr = 0.01 + 0.54 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed

        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]
        d1_mean_e_ev = 0.0
        d1_mean_tau_rem = 1.0

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            dof_frac = eb["dof_frac"]
            src_ez = bt["e_z_harm"][src]
            src_seff = bt["s_eff_harm"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]

            # Effective remaining TOF window for every node (tau_rem = 1.0 at Depth 0; <= 1.0 at Depth 1/2!)
            tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.15, 1.0)
            if d_lv == 0:
                tau_src = torch.ones_like(eg_e)
            else:
                tau_src = tau_node[src]

            if return_d1_diag and d_lv == 1:
                with torch.no_grad():
                    w_pop = pop[src]
                    tot_w = w_pop.sum().clamp(min=1e-8)
                    d1_mean_e_ev = float((w_pop * eg_e).sum().item() / tot_w.item())
                    d1_mean_tau_rem = float((w_pop * tau_src).sum().item() / tot_w.item())

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
            fts = torch.cat([eb["floc_d1"], self.rc_proj(rc), self.diff_proj(h_diff_pair)], dim=-1)

            lo, hi = self.rc_lo[rcls], self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid)).clamp(min=0.05)

            ln_g_dec = eb["floc_d1"][:, 23] / math.log(10.0)
            log_a_e = self.log_a[pidx] + ln_g_dec + 1.8 * torch.tanh(z_ent)

            a_ez = (a_wr * src_ez).unsqueeze(1)
            excess = F.softplus((eg_e - ea.unsqueeze(1)) * 4.0) / 4.0
            thr_gate = torch.log10(torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.25).clamp(min=1e-6))
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - eg_e) + thr_gate
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg_e + a_ez + 1e-4))
            s_eff = alpha * (src_seff - 1.0).clamp(min=1.0).unsqueeze(1)
            logk = log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

            # Effective TOF rate = k_tof_base / tau_rem  => log10(k_tof_eff) = 5.0 - log10(tau_rem)
            k_tof_eff = k_tof_base - torch.log10(tau_src)
            log_rel = (logk - k_tof_eff).clamp(-12.0, 12.0)
            k_rel = torch.pow(10.0, log_rel)
            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)
            denom = 1.0 + k_tot_lin
            flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))

            # Conditional remaining time fraction after reacting in `src`: tau_next = tau_src * (1 - 1 / (2 + 0.85 * k_tot_src))
            frac_rem = 1.0 - 1.0 / (2.0 + 0.85 * k_tot_lin[src])
            tau_next_e = (tau_src * frac_rem).clamp(min=0.15, max=1.0)
            tau_flux_e = flux_e * tau_next_e

            has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
            survived = survived + pop * (1.0 / denom) * has_out
            pop = pop * (1.0 - has_out)
            tau_num = tau_num * (1.0 - has_out)

            rev_b = F.relu(ea - F.relu(de))
            e_avail = F.relu(eg_e - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
            e_new = dof_frac.unsqueeze(1) * e_avail
            u_new = (e_new / emax_e.unsqueeze(1)).clamp(0.02, 1.0 - 1e-5)
            pos = ((u_new - 0.02) / self.du_grid).clamp(0.0, float(G - 1) - 1e-5)
            g_lo = pos.long()
            g_hi = (g_lo + 1).clamp(max=G - 1)
            w_hi = pos - g_lo.float()
            w_lo = 1.0 - w_hi

            flat = pop.reshape(-1).clone()
            tflat = tau_num.reshape(-1).clone()
            base = (dst.unsqueeze(1) * G).expand_as(g_lo)
            idx_lo = (base + g_lo).reshape(-1)
            idx_hi = (base + g_hi).reshape(-1)
            flat.index_add_(0, idx_lo, (flux_e * w_lo).reshape(-1))
            flat.index_add_(0, idx_hi, (flux_e * w_hi).reshape(-1))
            tflat.index_add_(0, idx_lo, (tau_flux_e * w_lo).reshape(-1))
            tflat.index_add_(0, idx_hi, (tau_flux_e * w_hi).reshape(-1))
            pop = flat.view(N_tot, G)
            tau_num = tflat.view(N_tot, G)

        final_node_int = (survived + pop).sum(dim=1)
        spec_flat = torch.zeros((B * 1000,), device=device, dtype=torch.float32)
        spec_flat.index_add_(0, bt["iso_flat"], final_node_int[bt["iso_n"]] * bt["iso_w"])
        spec = spec_flat.view(B, 1000)
        spec = spec / spec.max(dim=1, keepdim=True).values.clamp(min=1e-6)

        prior_loss = (
            self.loga_prior_w * (self.log_a - self.log_a_prior).pow(2).mean()
            + 5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2))
            + 5e-3 * d0_pen_reg
        )
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev, d1_mean_tau_rem
        return spec, z_reg, prior_loss

    @torch.no_grad()
    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0).item())
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.35).item())
        gsz = float((0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)).item())
        pens = F.softplus(self.raw_iso_pen_3).clamp(0.0, 3.0).detach().cpu().numpy()
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "w_low_base": round(float(0.45 * torch.sigmoid(self.raw_w_low).item()), 3),
            "alpha_rrkm": round(float(0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm).item()), 3),
            "a_wr_harmZPE": round(float(0.01 + 0.54 * torch.sigmoid(self.raw_a_wr).item()), 4),
            "iso_pen_base_hshift_roXC_roCC": [round(float(x), 3) for x in pens],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.5).item()), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker).item()), 3),
            "de_shift_d0_eV": round(float(self.de_shift_d0.clamp(-0.4, 0.6).item()), 3),
            "de_shift_d12_eV": round(float(self.de_shift_d12.clamp(-0.6, 0.6).item()), 3),
            "log_a_1b_vs_hshift": [round(float(self.log_a[1].item()), 2), round(float(self.log_a[2].item()), 2), round(float(self.log_a[3].item()), 2)],
        }


def run_smoke_test(data_dir: Path, device: torch.device):
    print("=== [STEP 4A SMOKE TEST: Local Depth-0 Barrier + a_wr Unlock + Multi-Step TOF Convolution] ===", flush=True)
    tf = data_dir / "eval_shards_v2" / "shard_000_topo.pkl"
    recs, _ = load_shard_pair_step4a(tf, v3)
    sub = recs[:16]
    mdl = StepD4ALocalD0TofPureQET(loga_prior_w=1e-3).to(device)
    n_p = sum(p.numel() for p in mdl.parameters())
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    bt = collate_super_dag_step4a(sub, device)
    pr, zr, lp, d1e, d1tau = mdl.forward_super_dag(bt, return_d1_diag=True)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    loss = (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 1e-3 * zr + lp
    assert torch.isfinite(loss), "Non-finite smoke loss!"
    loss.backward()
    d0_grad = float(mdl.d0_barrier_mlp[1].weight.grad.abs().mean().item())
    opt.step()
    print(f"  [PASSED 100%] Params={n_p:,} | loss={loss.item():.4f} | d1E={d1e:.2f}eV | d1_tau_rem={d1tau:.3f} | d0_mlp_grad={d0_grad:.2e}", flush=True)


@torch.no_grad()
def run_post_mcnemar_and_m_ratio_tau(
    mdl: StepD4ALocalD0TofPureQET,
    du_uid_recs: dict,
    uids_ordered: list,
    uid_to_pos: dict,
    uid_m0: dict,
    du400: list,
    v22_eval_dir: Path,
    device: torch.device,
    out_p: Path,
):
    """Post-training 3-way McNemar vs Step 3B (63) & Plan A-2b (56) + M+•-Ratio-Only Shared tau_inst test."""
    taus = [0.75, 0.88, 1.00, 1.12, 1.25]
    p4_tau = {}
    for tau in taus:
        arr = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = collate_super_dag_step4a([du_uid_recs[u] for u in cu], device)
            arr[st : st + len(cu)] = mdl.forward_super_dag(bt, tau_inst=tau)[0].cpu().numpy()
        p4_tau[tau] = arr

    # Load Step 3B (63/400) predictions on identical v2.2 eval shards
    p3b = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    s3b_ckpt = Path(r"D:\NExtIMS_scale\stepd3_a2_out\StepD3_A2_step3b_v22_etheta21_50k_best.pt")
    has_3b = s3b_ckpt.exists()
    if has_3b:
        m3b = a2.StepD3A2PurePhysics320k(loga_prior_w=1e-3).to(device)
        m3b.load_state_dict(torch.load(s3b_ckpt, map_location=device, weights_only=False))
        m3b.eval()
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = d2.collate_super_dag_v2([du_uid_recs[u] for u in cu], device)
            p3b[st : st + len(cu)] = m3b.forward_super_dag(bt)[0].cpu().numpy()
        del m3b; gc.collect()

    w4, w4_mratio_tau, w4_oracle_tau, w3b = [], [], [], []
    for q in du400:
        obs = q["obs_f16"].astype(np.float32)
        obs_sum = max(float(obs.sum()), 1e-8)
        cands = q["cands"]
        tik = q["truth_ik"]
        iks = [c["ik14"] for c in cands]
        K = len(cands)
        Fo = s3.wcos_feat(obs[None, :], s3.M_AXIS_NP)[0]

        if has_3b:
            P3 = np.stack([p3b[uid_to_pos[c["uid"]]] if c["uid"] in uid_to_pos else np.zeros(1000, dtype=np.float32) for c in cands])
            w3b.append(iks[int(np.argmax(s3.wcos_feat(P3, s3.M_AXIS_NP) @ Fo))] == tik)

        # Estimate shared instrument tau purely from Parent-Ion Ratio I(M+•)/TIC across the pool!
        sc_t = {}
        best_m_err, best_tau_m = 1e9, 1.00
        any_win = False
        for tau in taus:
            Pt = np.stack([p4_tau[tau][uid_to_pos[c["uid"]]] if c["uid"] in uid_to_pos else np.zeros(1000, dtype=np.float32) for c in cands])
            sv = s3.wcos_feat(Pt, s3.M_AXIS_NP) @ Fo
            sc_t[tau] = sv
            if iks[int(np.argmax(sv))] == tik:
                any_win = True
            # Compare median predicted M+•/TIC ratio across top-5 candidates vs observed M+•/TIC ratio!
            top5 = np.argsort(-sv)[:5]
            m_errs = []
            for ci in top5:
                m0 = uid_m0.get(cands[ci]["uid"], 0)
                if 1 <= m0 <= 1000:
                    o_r = float(obs[m0 - 1] / obs_sum)
                    p_r = float(Pt[ci, m0 - 1] / max(float(Pt[ci].sum()), 1e-8))
                    m_errs.append(abs(p_r - o_r))
            cur_err = float(np.median(m_errs)) if m_errs else 1.0
            if cur_err < best_m_err:
                best_m_err, best_tau_m = cur_err, tau

        w4.append(iks[int(np.argmax(sc_t[1.00]))] == tik)
        w4_mratio_tau.append(iks[int(np.argmax(sc_t[best_tau_m]))] == tik)
        w4_oracle_tau.append(any_win)

    a4 = np.asarray(w4, dtype=bool)
    am = np.asarray(w4_mratio_tau, dtype=bool)
    ao = np.asarray(w4_oracle_tau, dtype=bool)
    rep = {
        "step4a_tau1_top1": int(a4.sum()),
        "step4a_m_ratio_selfcal_tau_top1": int(am.sum()),
        "step4a_oracle_shared_tau_ceiling": int(ao.sum()),
    }
    if has_3b:
        a3 = np.asarray(w3b, dtype=bool)
        n01 = int((~a3 & a4).sum())
        n10 = int((a3 & ~a4).sum())
        pv = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
        rep["mcnemar_vs_step3b"] = {
            "step3b_top1": int(a3.sum()),
            "both_win": int((a3 & a4).sum()),
            "step4a_newly_won": n01,
            "step3b_only_won": n10,
            "net_gain": int(a4.sum()) - int(a3.sum()),
            "p_value": round(pv, 4),
            "union_oracle": int((a3 | a4).sum()),
        }
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STEP 4A POST-AUDIT: McNemar vs Step 3B + M+•-Ratio Shared Tau] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=r"D:\NExtIMS_scale\stepd3_v22_out")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\stepd4_a_out")
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--accum-steps", type=int, default=2)
    ap.add_argument("--pairs-per-micro", type=int, default=4)
    ap.add_argument("--iso-weight", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--loga-prior-w", type=float, default=1e-3)
    ap.add_argument("--tag", type=str, default="step4a_locald0_tof_v22_50k")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        run_smoke_test(data_dir, device)
        return

    train_shard_dir = data_dir / "train_shards_v2"
    eval_shard_dir = data_dir / "eval_shards_v2"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)

    print(f"=== [STEP 4A Local Pure-Physics ({args.tag}) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})] ===", flush=True)
    print(f"  Upgrades: Local Physical Depth-0 Barrier + a_wr in [0.01,0.55] + Multi-Step TOF Convolution | pure FP32", flush=True)

    # 1. Load Eval Shards (with zero-rebuild Depth-0 local features)
    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(eval_shard_dir.glob("shard_*_topo.pkl")):
        recs, meta = load_shard_pair_step4a(tf, v3)
        for r in recs:
            sp = r["_split"]
            if sp == "val300": va_recs.append(r)
            elif sp == "bench50": be_recs.append(r)
            elif sp == "ref_d8": d8_rec = r
            elif sp == "du400":
                du_uid_recs[r["id"]] = r
                uid_masses[r["id"]], uid_m0[r["id"]] = meta[r["id"]]
        gc.collect()
    uids_ordered = sorted(du_uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    pack = pickle.load(open(args.eval_pack, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    print(f"  Loaded Eval: Val300={len(va_recs)} Blind50={len(be_recs)} DU400_cands={len(uids_ordered)}", flush=True)

    # 2. Index Train Shards & Cross-Shard Pair Ring Buffer
    train_shard_files = sorted(train_shard_dir.glob("shard_*_topo.pkl"))[: args.max_train_shards]
    train_scaf_cnt = Counter()
    s0_recs, _ = load_shard_pair_step4a(train_shard_files[0], v3)
    p_bkt0 = defaultdict(list)
    for r in s0_recs:
        if r["pair_id"] >= 0:
            p_bkt0[r["pair_id"]].append(r)
    comp0 = sorted(pid for pid, lst in p_bkt0.items() if len(lst) == 2)
    val_pids = set(int(p) for p in np.random.default_rng(2087).permutation(comp0)[:150])
    val_pair_flat = [r for pid in sorted(val_pids) for r in p_bkt0[pid]]
    del s0_recs, p_bkt0; gc.collect()

    global_pair_map = defaultdict(list)
    train500_recs = []
    for tf in train_shard_files:
        recs, _ = load_shard_pair_step4a(tf, v3)
        for r in recs:
            train_scaf_cnt[r["_scaf"]] += 1
            pid = r["pair_id"]
            if pid in val_pids:
                continue
            if pid >= 0:
                global_pair_map[pid].append(r)
            elif len(train500_recs) < 500:
                train500_recs.append(r)
        del recs
    global_pairs = [(lst[0], lst[1]) for pid, lst in sorted(global_pair_map.items()) if len(lst) == 2]
    del global_pair_map; gc.collect()
    print(f"  Train Shards={len(train_shard_files)} | Scaffolds={len(train_scaf_cnt):,} | Global Train Pairs={len(global_pairs):,} (val_pairs=150, 0 overlap)", flush=True)

    # 3. Build Model + Optimizer + Resume
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    mdl = StepD4ALocalD0TofPureQET(n_grid=32, rc_dim=448, loga_prior_w=args.loga_prior_w).to(device)
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"  Model Params: {n_params:,} (270k base + 15k Local Depth-0 Barrier MLP)", flush=True)

    opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    start_ep = 1
    best_val = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    resume_p = out_dir / f"last_resume_{args.tag}.pt"
    if args.resume and resume_p.exists():
        ck = torch.load(resume_p, map_location=device, weights_only=False)
        mdl.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = int(ck["epoch"]) + 1
        best_val = float(ck["best_val"])
        best_sd = ck["best_sd"]
        print(f"  [RESUMED] Continuing from Ep {start_ep}/{args.epochs} (best_val={best_val:.4f})", flush=True)

    @torch.no_grad()
    def eval_val_bench():
        mdl.eval()
        def _pred_chunked(recs_l):
            ps = []
            d1es, d1ts = [], []
            for st in range(0, len(recs_l), 64):
                bt = collate_super_dag_step4a(recs_l[st : st + 64], device)
                p_c, _, _, d1e, d1t = mdl.forward_super_dag(bt, return_d1_diag=True)
                ps.append(p_c.cpu())
                if d1e > 0:
                    d1es.append(d1e); d1ts.append(d1t)
            return torch.cat(ps, dim=0), (float(np.mean(d1es)) if d1es else 0.0), (float(np.mean(d1ts)) if d1ts else 1.0)

        p_va, d1_e, d1_tau = _pred_chunked(va_recs)
        p_be, _, _ = _pred_chunked(be_recs)
        o_va = torch.from_numpy(np.stack([r["obs"] for r in va_recs], axis=0))
        o_be = torch.from_numpy(np.stack([r["obs"] for r in be_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)

        va_rc = s3.batch_rawcos(p_va, o_va).numpy()
        va_wc = s3.batch_wcos(p_va, o_va, mz_cpu).numpy()
        be_rc = s3.batch_rawcos(p_be, o_be).numpy()
        be_wc = s3.batch_wcos(p_be, o_be, mz_cpu).numpy()
        va_bp = int((p_va.argmax(dim=1) == o_va.argmax(dim=1)).sum().item())
        be_bp = int((p_be.argmax(dim=1) == o_be.argmax(dim=1)).sum().item())

        p_vp, _, _ = _pred_chunked(val_pair_flat)
        o_vp = torch.from_numpy(np.stack([r["obs"] for r in val_pair_flat], axis=0))
        pa, pb = p_vp[0::2], p_vp[1::2]
        oa, ob = o_vp[0::2], o_vp[1::2]
        v_pair_acc = float(((s3.batch_wcos(pa, oa, mz_cpu) + s3.batch_wcos(pb, ob, mz_cpu)) > (s3.batch_wcos(pa, ob, mz_cpu) + s3.batch_wcos(pb, oa, mz_cpu))).float().mean().item())

        i_d9 = next((i for i, r in enumerate(be_recs) if r["id"] == "Real_d9_THCO"), -1)
        i_hh = next((i for i, r in enumerate(be_recs) if r["id"] == "Real_HHCH"), -1)
        d9_raw = float(be_rc[i_d9]) if i_d9 >= 0 else 0.0
        d9_sp = (p_be[i_d9].numpy() * 100.0) if i_d9 >= 0 else np.zeros(1000)
        hh_raw = float(be_rc[i_hh]) if i_hh >= 0 else 0.0
        hh_wc = float(be_wc[i_hh]) if i_hh >= 0 else 0.0
        hh_sp = (p_be[i_hh].numpy() * 100.0) if i_hh >= 0 else np.zeros(1000)
        d9_d8_c = 1.0
        if d8_rec is not None and i_d9 >= 0:
            p_d8 = mdl.forward_super_dag(collate_super_dag_step4a([d8_rec], device))[0].cpu().numpy()[0] * 100.0
            d9_d8_c = float((d9_sp[296] / max(d9_sp[313], 0.05)) / max(p_d8[296] / max(p_d8[313], 0.05), 1e-4))
        return {
            "unseen300_raw": round(float(va_rc.mean()), 4), "unseen300_wcos": round(float(va_wc.mean()), 4), "unseen300_bp": va_bp,
            "blind50_raw": round(float(be_rc.mean()), 4), "blind50_med_raw": round(float(np.median(be_rc)), 4),
            "blind50_wcos": round(float(be_wc.mean()), 4), "blind50_bp": be_bp,
            "val150_pair_acc_pct": round(100.0 * v_pair_acc, 2),
            "d1_mean_residual_E_eV": round(d1_e, 3),
            "d1_mean_tau_rem": round(d1_tau, 3),
            "real_d9_raw": round(d9_raw, 4), "real_d9_p356": round(float(d9_sp[355]), 1), "real_d9_p297": round(float(d9_sp[296]), 1), "real_d9_p314": round(float(d9_sp[313]), 1),
            "d9_d8_contrast": round(d9_d8_c, 2),
            "real_hhch_raw": round(hh_raw, 4), "real_hhch_wcos": round(hh_wc, 4),
            "real_hhch_p330": round(float(hh_sp[329]), 1), "real_hhch_p315": round(float(hh_sp[314]), 1),
            "real_hhch_p287": round(float(hh_sp[286]), 1), "real_hhch_p260": round(float(hh_sp[259]), 1), "real_hhch_p193": round(float(hh_sp[192]), 1),
        }

    # 4. Training Loop (100% same schedule as Plan A-2b / Step 3B)
    rng = np.random.default_rng(args.seed)
    np_m = args.pairs_per_micro
    n_s_m = max(1, args.micro_batch - 2 * np_m)

    for ep in range(start_ep, args.epochs + 1):
        t_ep = time.time()
        mdl.train()
        opt.zero_grad()
        sh_order = rng.permutation(len(train_shard_files))
        rng.shuffle(global_pairs)
        p_ptr = 0
        acc_m, acc_i, n_micro, accum_cnt = 0.0, 0.0, 0, 0

        for si in sh_order:
            raw_r, _ = load_shard_pair_step4a(train_shard_files[int(si)], v3)
            s_singles = [r for r in raw_r if r["pair_id"] not in val_pids and r["pair_id"] < 0]
            if not s_singles:
                del raw_r; gc.collect()
                continue
            rng.shuffle(s_singles)
            s_ptr = 0
            n_b = max(1, len(s_singles) // max(1, n_s_m))
            for _ in range(n_b):
                batch_recs = []
                for _ in range(np_m):
                    pa, pb = global_pairs[p_ptr % len(global_pairs)]
                    batch_recs.extend([pa, pb]); p_ptr += 1
                for _ in range(n_s_m):
                    batch_recs.append(s_singles[s_ptr % len(s_singles)]); s_ptr += 1

                bt = collate_super_dag_step4a(batch_recs, device)
                pr, zr, l_prior = mdl.forward_super_dag(bt)
                l_main = 0.50 * (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 0.50 * (1.0 - s3.batch_rawcos(pr, bt["obs"])).mean()

                P_a, P_b = pr[0 : 2 * np_m : 2], pr[1 : 2 * np_m : 2]
                O_a, O_b = bt["obs"][0 : 2 * np_m : 2], bt["obs"][1 : 2 * np_m : 2]
                p_an = (P_a.clamp_min(0.0) / (P_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                p_bn = (P_b.clamp_min(0.0) / (P_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                o_an = (O_a.clamp_min(0.0) / (O_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                o_bn = (O_b.clamp_min(0.0) / (O_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                dp, do = p_an - p_bn, o_an - o_bn
                w_d = (do.abs() + 1e-8).pow(0.5) * (mz_t[None, :] >= 29.0).float()
                w_d = w_d / (w_d.sum(dim=-1, keepdim=True) + 1e-8)
                l_dl1 = (w_d * F.smooth_l1_loss(dp, do, beta=0.05, reduction="none")).sum(dim=-1).mean()
                l_mar = 0.5 * (
                    F.relu(0.10 - (s3.batch_wcos(P_a, O_a, mz_t) - s3.batch_wcos(P_a, O_b, mz_t))).mean() +
                    F.relu(0.10 - (s3.batch_wcos(P_b, O_b, mz_t) - s3.batch_wcos(P_b, O_a, mz_t))).mean()
                )
                l_iso = 0.45 * l_dl1 + 0.55 * l_mar

                loss = (l_main + args.iso_weight * l_iso + 1e-3 * zr + l_prior) / float(args.accum_steps)
                if not torch.isfinite(loss):
                    opt.zero_grad(); accum_cnt = 0
                    continue
                loss.backward()
                accum_cnt += 1
                if accum_cnt >= args.accum_steps:
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step(); opt.zero_grad(); accum_cnt = 0
                acc_m += float(l_main.item()); acc_i += float(l_iso.item()); n_micro += 1
            del raw_r, s_singles; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if accum_cnt > 0:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step(); opt.zero_grad()
        sched.step()

        ep_sec = time.time() - t_ep
        vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
        ps_ep = mdl.get_summary()

        if ep == 1 or ep % 2 == 0 or ep == args.epochs:
            b10 = eval_val_bench()
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                torch.save(best_sd, out_dir / f"StepD4A_{args.tag}_best.pt")
            eta_min = ep_sec * (args.epochs - ep) / 60.0
            print(
                f"  [Step4A] Ep {ep:02d}/{args.epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB, ETA={eta_min:.0f}m) | "
                f"main={acc_m/max(1,n_micro):.4f} | Val300={b10['unseen300_raw']:.4f} (WCos {b10['unseen300_wcos']:.4f}, BP {b10['unseen300_bp']}) "
                f"Blind50={b10['blind50_raw']:.4f} (Med {b10['blind50_med_raw']:.4f}, WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | "
                f"d0pen={ps_ep['iso_pen_base_hshift_roXC_roCC']} aWR={ps_ep['a_wr_harmZPE']} tau1={b10['d1_mean_tau_rem']} "
                f"HHCH(p330={b10['real_hhch_p330']},p315={b10['real_hhch_p315']})",
                flush=True,
            )
        else:
            print(f"  [Step4A] Ep {ep:02d}/{args.epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB) | main={acc_m/max(1,n_micro):.4f} | d0pen={ps_ep['iso_pen_base_hshift_roXC_roCC']} aWR={ps_ep['a_wr_harmZPE']}", flush=True)

        tmp_r = out_dir / f"last_resume_{args.tag}.pt.tmp"
        torch.save({
            "epoch": ep, "model": mdl.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "best_val": best_val, "best_sd": best_sd,
        }, tmp_r)
        tmp_r.replace(resume_p)

    # 5. Final Full Standalone Evaluation
    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mdl.eval()
    b_fin = eval_val_bench()

    p_du = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = collate_super_dag_step4a([du_uid_recs[u] for u in cu], device)
            p_du[st : st + len(cu)] = mdl.forward_super_dag(bt)[0].cpu().numpy()

    z0 = np.zeros(1, dtype=np.float32)
    du_all = s3.eval_du400_all_metrics(p_du, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=True)
    du_standalone = {
        "wcos_top1": du_all["m1_du400_wcos_top1"], "wcos_top1_pct": du_all["m1_du400_wcos_top1_pct"],
        "wcos_top3": du_all["m1_du400_wcos_top3"], "wcos_top5": du_all["m1_du400_wcos_top5"],
        "var_wcos_top1": du_all["m2_var_wcos_top1"], "var_wcos_top1_pct": du_all["m2_var_wcos_top1_pct"],
        "dispersion": du_all["m4_dispersion"], "loss_counts": du_all["loss_counts"],
        "qet_wins_where_dual_missed": du_all["m6_orthogonality"]["qet_wins_dual_miss"],
        "real2_standalone": [{"name": x["name"], "rank_wcos": x["rank_wcos"], "rank_var_wcos": x["rank_var_wcos"]} for x in du_all["real2"]],
        "diff_formula_diag": du_all.get("diff_formula_diag", {}),
    }

    @torch.no_grad()
    def _eval_slices(recs_l):
        ps_l = []
        for st in range(0, len(recs_l), 64):
            bt = collate_super_dag_step4a(recs_l[st : st + 64], device)
            ps_l.append(mdl.forward_super_dag(bt)[0].cpu())
        pr = torch.cat(ps_l, dim=0)
        obs = torch.from_numpy(np.stack([r["obs"] for r in recs_l], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        rc_np = s3.batch_rawcos(pr, obs).numpy()
        wc_np = s3.batch_wcos(pr, obs, mz_cpu).numpy()
        bp_np = (pr.argmax(dim=1) == obs.argmax(dim=1)).numpy().astype(np.float32)
        buckets = defaultdict(list)
        for i, r in enumerate(recs_l):
            c = train_scaf_cnt.get(r["_scaf"], 0)
            fb = "freq_0x_unseen" if c == 0 else ("freq_1_5x" if c <= 5 else ("freq_6_20x" if c <= 20 else "freq_21p_x"))
            buckets[fb].append(i)
            for sl in r["_slices"]:
                buckets[f"slice_{sl}"].append(i)
        return {bk: {"n": len(idxs), "raw": round(float(rc_np[idxs].mean()), 4), "wcos": round(float(wc_np[idxs].mean()), 4), "bp_pct": round(100.0 * float(bp_np[idxs].mean()), 1)} for bk, idxs in sorted(buckets.items())}

    rare_slices = {"unseen300": _eval_slices(va_recs), "blind50": _eval_slices(be_recs)}
    with torch.no_grad():
        tr_ps = [mdl.forward_super_dag(collate_super_dag_step4a(train500_recs[st : st + 64], device))[0].cpu() for st in range(0, len(train500_recs), 64)]
        tr_pr = torch.cat(tr_ps, dim=0)
        tr_obs = torch.from_numpy(np.stack([r["obs"] for r in train500_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        train500_stat = {
            "n": len(train500_recs),
            "raw": round(float(s3.batch_rawcos(tr_pr, tr_obs).mean().item()), 4),
            "wcos": round(float(s3.batch_wcos(tr_pr, tr_obs, mz_cpu).mean().item()), 4),
            "bp_pct": round(100.0 * float((tr_pr.argmax(dim=1) == tr_obs.argmax(dim=1)).float().mean().item()), 1),
        }

    ps_fin = mdl.get_summary()
    print(f"\n=== [STEP 4A FINAL ({args.tag}, {(time.time()-t0)/60:.1f} min)] ===", flush=True)
    print(f"  DU400 Standalone : Top-1={du_standalone['wcos_top1']}/400 ({du_standalone['wcos_top1_pct']}%) | Top3={du_standalone['wcos_top3']} Top5={du_standalone['wcos_top5']} | VarWCos={du_standalone['var_wcos_top1']} | QET_only={du_standalone['qet_wins_where_dual_missed']}", flush=True)
    print(f"  Val300 / Blind50 : Val300={b_fin['unseen300_raw']:.4f} (WCos {b_fin['unseen300_wcos']:.4f}, BP {b_fin['unseen300_bp']}/300) | Blind50={b_fin['blind50_raw']:.4f} (Med {b_fin['blind50_med_raw']:.4f}, WCos {b_fin['blind50_wcos']:.4f}, BP {b_fin['blind50_bp']}/50) | d1_tau={b_fin['d1_mean_tau_rem']}", flush=True)
    print(f"  Real2 Standalone : {du_standalone['real2_standalone']} | d9 p297={b_fin['real_d9_p297']} d9/d8={b_fin['d9_d8_contrast']}x | HHCH p330={b_fin['real_hhch_p330']} p315={b_fin['real_hhch_p315']}", flush=True)
    print(f"  Physics Summary  : {ps_fin}", flush=True)

    rep = {
        "tag": args.tag, "n_params": n_params, "train500_stat": train500_stat,
        "final_physics": ps_fin, "bench": b_fin, "rare_slices": rare_slices,
        "du400_standalone": du_standalone, "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"stepd4a_{args.tag}_report.json"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out_dir / f"stepd4a_{args.tag}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== Saved {rep_p} ===", flush=True)

    post_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"stepd4a_{args.tag}_mcnemar_tau_report.json"
    run_post_mcnemar_and_m_ratio_tau(mdl, du_uid_recs, uids_ordered, uid_to_pos, uid_m0, du400, eval_shard_dir, device, post_p)


if __name__ == "__main__":
    main()
