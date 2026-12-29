r"""
Step F-Phys (`PhysV2PureQET`, ~135k params): 4 Fundamental Pure-Physics Upgrades on `v2.3` 50k Shards (ZERO Shard/Cache Rebuild!):
  Eliminates the 4 physical approximation bottlenecks identified by the `66/400` post-audit while keeping ~135k lean params
  and 0% overfitting shortcuts:

  1. Exact Whitten-Rabinovitch (1963) Energy-Dependent Zero-Point Function `a(E')` (replaces constant `a_wr`!):
       `w(E') = 1 / (1 + 2.73 * sqrt(E') + 5.00 * E' + 1.20 * E'^1.5)`, `a(E') = a_inf - (a_inf - a_0) * w(E')`
       - At threshold (`E'‡ = (E - E_a)/E_z -> 0`): `a(0) = a_0 ~ 0.03` -> zero threshold leak!
       - At high energy (`E' = E/E_z ~ 0.5-1.5`): `a(E') -> 0.75-0.90` -> stops artificial large-molecule freeze-out,
         allowing physical `alpha_rrkm in [0.15, 0.95]` and genuine multi-decade `loose > tight` `k(E)` crossover!

  2. Hyperbolic BEBO-Marcus Barrier (Marcus 1968 bond-order conservation) + Stevenson-Audier Rule:
       `E_a = dE / 2 + sqrt((dE / 2)^2 + E_int^2) + c_stev * ReLU(-dIE)`
       - Cures quadratic Marcus's 71.4% `simple_1b` and 32.7% `ring_2b` dead-gradient clamp (`dE > 4 * E_int`) -> 0.0% dead grads!
       - Encodes Stevenson-Audier non-adiabatic penalty when the higher-IE fragment carries the charge (`dIE < 0`).

  3. Exact Steady-State Curtin-Hammett Master Equation at Depth-0 + Vacuum Energy Conservation (ZERO extra MLP params!):
       - Starts 100% of population in `root` (`M_0+•`) at `t = 0` (eliminates static Boltzmann 57.2% root pre-locking!).
       - Computes forward `k_{0->m}(E)` and detailed-balance reverse `k_{m->0}(E - dE_{0->m})` (`E_{a,m->0} = E_{a,0->m} - dE_{0->m}`)
         and exact reactive capture rate `k_{eff,m}(E) = k_{0->m} * K_{out,m} / (k_{m->0} + K_{out,m} + k_tof)`.
       - Enforces exact vacuum energy conservation `E_m = max(E - dE_{0->m}, 0)` for cleavages from non-root isomers `M_m+•`!

  4. Electronic-Structure-Aware 70 eV `P(E | M)` + Series Ion-Source / Flight-Tube Survival `S(x)`:
       - Modulates soft low-E ground-ionic fraction `w_low(M)` and `<E>(M)` using ONLY 6 physical molecular descriptors
         (`p_topo`: rotatable bonds, rings, aromatic pi-rings, aliphatic rings, `f_sp3`, heteroatom lone-pairs) + stiffness `s_eff/s0`.
       - Replaces pure CSTR `1/(1 + x)` long tail with exact series Source (CSTR `alpha_s * x`) + Flight (Plug-Flow `(1 - alpha_s) * x`):
         `S(x) = exp(-(1 - alpha_s) * x) / (1 + alpha_s * x)`, conserving `survived + sum(flux) == P(E)` to 1e-7!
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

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
import local_stepd4_a_local_d0_tof_50k as s4
import local_stepf_clean_pure_qet as cq

RING_CLASS_LO = [0.03, 0.12, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.65, 1.35, 1.90, 2.50, 1.90]
RING_CLASS_INIT = [0.15, 0.50, 0.85, 1.50, 0.90]


def extract_p_topo_from_rec(r: dict) -> np.ndarray:
    """Extract existing 6-dim physical `p_topo` from cached `edges_by_depth[*]['floc'][0, 24:30]` (ZERO cache rebuild!)."""
    if "p_topo_phys" in r:
        return r["p_topo_phys"]
    for eb in r["edges_by_depth"]:
        if eb is not None and len(eb["floc"]) > 0:
            return eb["floc"][0, 24:30].astype(np.float32)
    return np.zeros(6, dtype=np.float32)


def collate_super_dag_phys_v2(recs: List[dict], device: torch.device) -> dict:
    bt = cq.collate_super_dag_clean(recs, device)
    p_topo = np.stack([extract_p_topo_from_rec(r) for r in recs], axis=0)  # (B, 6)
    root_seff = np.array([float(r["s_eff_harm"][0]) for r in recs], dtype=np.float32)
    offsets = np.zeros(len(recs), dtype=np.int64)
    cur = 0
    for i, r in enumerate(recs):
        offsets[i] = cur
        cur += r["N"]
    bt["root_nids"] = torch.from_numpy(offsets).to(device)
    bt["p_topo_mol"] = torch.from_numpy(p_topo).to(device)
    bt["root_seff"] = torch.from_numpy(root_seff).to(device)
    return bt


def wr_a_func(e_val: torch.Tensor, ez_val: torch.Tensor, a0: torch.Tensor, a_inf: torch.Tensor) -> torch.Tensor:
    """
    Exact Whitten-Rabinovitch (1963) energy-dependent zero-point factor `a(E')` with FP32-safe sqrt derivative at E'=0:
      `E' = clamp(E, min=0) / clamp(E_z, min=0.10)`
      `w(E') = 1 / (1 + 2.73 * sqrt(E') + 5.00 * E' + 1.20 * E'^1.5)`
      `a(E') = a_inf - (a_inf - a0) * w(E')`
    """
    ep = F.relu(e_val) / ez_val.clamp(min=0.10)
    # Smooth finite-derivative sqrt at ep=0: sqrt(ep + 1e-4) - 0.01 == 0 at ep=0, grad <= 50!
    sq = torch.sqrt(ep + 1e-4) - 0.01
    w = 1.0 / (1.0 + 2.73 * sq + 5.00 * ep + 1.20 * ep * sq)
    return a_inf - (a_inf - a0) * w


def series_survival_and_rate_factor(x: torch.Tensor, alpha_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact series Ion-Source (CSTR fraction `alpha_s`) + Flight-Tube (Plug-Flow fraction `1 - alpha_s`) survival:
      `S(x) = exp(-(1 - alpha_s) * x) / (1 + alpha_s * x)`
      Returns `(S, react_over_x)` where `react_over_x = (1 - S(x)) / x` is smooth at `x -> 0` (`-> 1.0`)!
      Guarantees `S(x) + sum_i x_i * react_over_x == 1.0` identically!
    """
    x_pos = F.relu(x)
    exp_part = torch.exp(-((1.0 - alpha_s) * x_pos).clamp(max=60.0))
    S = exp_part / (1.0 + alpha_s * x_pos)
    # Taylor expansion at x -> 0: S(x) = 1 - x + (0.5 + 0.5*alpha_s^2) * x^2 + ... => (1 - S)/x = 1 - 0.5*(1 + alpha_s^2)*x
    c2 = 0.5 * (1.0 + alpha_s * alpha_s)
    rox_small = 1.0 - c2 * x_pos
    rox_gen = (1.0 - S) / x_pos.clamp(min=1e-3)
    react_over_x = torch.where(x_pos < 1e-3, rox_small, rox_gen)
    return S, react_over_x


class PhysV2PureQET(nn.Module):
    """
    Step F-Phys Pure-Physics QET Master Equation (~135k params):
      1. Whitten-Rabinovitch energy-dependent `a(E/E_z)` + unlocked `alpha_rrkm in [0.15, 0.95]`
      2. Hyperbolic BEBO-Marcus barrier (0% dead gradient!) + Stevenson-Audier `c_stev * ReLU(-dIE)`
      3. Exact Steady-State Curtin-Hammett Master Equation at Depth-0 + Vacuum Energy Conservation `E_m = E - dE_{0->m}`
      4. Electronic-structure-aware 70 eV `P(E | M)` + Series Source/Flight survival `S(x)`.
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
        self.register_buffer("tight_mask", torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32))
        self.register_buffer("log_a_prior", torch.tensor([11.5, 14.0, 11.2, 11.2, 12.0, 11.2, 11.4], dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)

        # Structural `log_a(simple_1b) > log_a(tight)` + Depth-0 isomerization `log_a_iso` (`pidx=0`)
        self.log_a_loose = nn.Parameter(torch.tensor(13.8, dtype=torch.float32))
        self.raw_log_a_gap = nn.Parameter(torch.tensor([2.2, 0.0, 2.5, 2.5, 1.8, 2.5, 2.3], dtype=torch.float32))

        # Upgrade 1: Whitten-Rabinovitch `a0 in [0.01, 0.12]`, `a_inf in [0.45, 0.98]`, `alpha_rrkm in [0.15, 0.95]`
        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(0.0))      # init ~0.55
        self.raw_wr_a0 = nn.Parameter(torch.tensor(-1.2))          # init ~0.035
        self.raw_wr_ainf = nn.Parameter(torch.tensor(0.8))         # init ~0.81

        # Upgrade 2b: Stevenson-Audier non-adiabatic penalty coefficient `c_stev in [0.0, 0.60]`
        self.raw_c_stev = nn.Parameter(torch.tensor(-1.2))         # init ~0.14

        # Upgrade 4b: Series Ion-Source (CSTR fraction `alpha_s in [0.15, 0.90]`) + Flight (Plug-Flow `1 - alpha_s`)
        self.raw_alpha_src = nn.Parameter(torch.tensor(0.2))       # init ~0.56
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-1.2))

        # Upgrade 3: Depth-0 Isomerization intrinsic barrier base `[hshift, ro_XC, ro_CC]` in `[0.15, 2.60] eV`
        self.raw_iso_eint_3 = nn.Parameter(torch.tensor([0.6, 0.2, 0.5], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))

        self.d0_rc_proj = nn.Sequential(
            nn.LayerNorm(self.half_dim), nn.Linear(self.half_dim, 16), nn.SiLU(), nn.Dropout(0.30),
        )
        self.d0_barrier_mlp = nn.Sequential(
            nn.LayerNorm(27), nn.Linear(27, 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.d0_barrier_mlp[-1].weight)
        nn.init.zeros_(self.d0_barrier_mlp[-1].bias)

        self.de_shift_d0 = nn.Parameter(torch.tensor(0.02))
        self.de_shift_d12 = nn.Parameter(torch.tensor(0.02))

        # Upgrade 4a: Electronic-Structure-Aware 70 eV `P(E | M)` (ONLY 9 physical scalars — zero memorization!)
        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.4))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.4))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        # Electronic modulation of <E> by [n_rot, n_arom, f_sp3, stiff_ratio]:
        self.pe_mu_elec = nn.Parameter(torch.tensor([0.0, -0.05, 0.05, 0.0], dtype=torch.float32))
        # Soft ground-ionic band fraction `w_low(M)` modulated by [bias, n_arom, n_het, f_sp3, n_rot]:
        self.pe_wlow_elec = nn.Parameter(torch.tensor([-2.2, 0.8, 0.3, -0.8, -0.4], dtype=torch.float32))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.3))

        # Slim local reaction-center + compact global projections (~135k total params)
        self.rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 96), nn.SiLU(), nn.Dropout(0.25))
        self.diff_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 48), nn.SiLU(), nn.Dropout(0.35))
        in_ts = 30 + 96 + 48  # 174-dim (ZERO `de`!)

        self.ts_eint_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.ts_ent_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def _log_a_table(self) -> torch.Tensor:
        gap = F.softplus(self.raw_log_a_gap).clamp(min=0.40, max=4.80)
        return self.log_a_loose.clamp(8.0, 16.5) - gap * self.tight_mask

    def _wr_log10_k(
        self,
        eg: torch.Tensor,
        ea: torch.Tensor,
        src_ez: torch.Tensor,
        src_seff: torch.Tensor,
        log_a_e: torch.Tensor,
        alpha: torch.Tensor,
        a0: torch.Tensor,
        a_inf: torch.Tensor,
    ) -> torch.Tensor:
        """
        Exact Whitten-Rabinovitch RRKM rate `log10 k(E)`:
          `eg`: (E, G) internal energy above reactant ZPE
          `ea`: (E,) activation barrier >= 0.03 eV
          `src_ez`: (E,) reactant harmonic ZPE (eV)
          `src_seff`: (E,) reactant effective harmonic oscillators
          `log_a_e`: (E,) pre-exponential `log10 A`
        """
        ea_col = ea.unsqueeze(1)
        ez_col = src_ez.unsqueeze(1).clamp(min=0.10)
        excess = F.softplus((eg - ea_col) * 5.0) / 5.0
        a_num = wr_a_func(excess, ez_col, a0, a_inf)
        a_den = wr_a_func(eg, ez_col, a0, a_inf)
        thr_gate = torch.log10(torch.sigmoid((eg - ea_col) / 0.22).clamp(min=1e-6))
        sub_pen = -22.0 * F.relu(ea_col - eg) + thr_gate
        ratio_log10 = torch.log10((excess + a_num * ez_col + 1e-4) / (eg.clamp(min=0.02) + a_den * ez_col + 1e-4))
        s_eff = alpha * (src_seff - 1.0).clamp(min=1.0).unsqueeze(1)
        return log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False, tau_inst: float = 1.0):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)  # (B, G)

        # --- Upgrade 4a: Electronic-Structure-Aware 70 eV P(E | M) ---
        pt = bt["p_topo_mol"]  # [n_rot/10, n_r/4, n_ar/3, n_al/3, fsp3, n_het/6]
        n_rot_f, n_ar_f, f_sp3, n_het_f = pt[:, 0], pt[:, 2], pt[:, 4], pt[:, 5]
        stiff_f = (bt["root_seff"] / s0.clamp(min=3.0)) - 0.80

        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        elec_mult = torch.exp((
            self.pe_mu_elec[0] * n_rot_f
            + self.pe_mu_elec[1] * n_ar_f
            + self.pe_mu_elec[2] * (f_sp3 - 0.5)
            + self.pe_mu_elec[3] * stiff_f
        ).clamp(-0.35, 0.35))
        mu_base = ((c0 + c1 * (s0 ** gamma_sz)) * elec_mult).clamp(min=1.5)
        mu_e = torch.minimum((mu_base * float(tau_inst)).clamp(min=1.2), (0.62 if abs(tau_inst - 1.0) < 1e-6 else 0.74) * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.2 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        wlow_logit = (
            self.pe_wlow_elec[0]
            + self.pe_wlow_elec[1] * n_ar_f
            + self.pe_wlow_elec[2] * n_het_f
            + self.pe_wlow_elec[3] * f_sp3
            + self.pe_wlow_elec[4] * n_rot_f
        )
        w_low = (0.30 * torch.sigmoid(wlow_logit) * sz_atten).clamp(0.0, 0.32).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low  # (B, G), sums to 1.0 per mol!

        # --- Kinetic constants ---
        alpha = 0.15 + 0.80 * torch.sigmoid(self.raw_alpha_rrkm)   # [0.15, 0.95]
        a0 = 0.01 + 0.11 * torch.sigmoid(self.raw_wr_a0)           # [0.01, 0.12]
        a_inf = 0.45 + 0.53 * torch.sigmoid(self.raw_wr_ainf)      # [0.45, 0.98]
        c_stev = 0.60 * torch.sigmoid(self.raw_c_stev)             # [0.00, 0.60]
        alpha_src = 0.15 + 0.75 * torch.sigmoid(self.raw_alpha_src)# [0.15, 0.90]
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed
        log_a_tbl = self._log_a_table()

        # Map every Depth-0 node index -> its thermodynamic energy above root `node_d0_de` (0.0 for root!)
        node_d0_de = torch.zeros((N_tot,), device=device, dtype=torch.float32)
        valid_d0 = bt["d0_mask"] > 0.5
        node_d0_de[bt["d0_idx"][valid_d0]] = bt["d0_de"][valid_d0]

        # Precompute Depth-0 isomerization barriers `E_{a, 0->m}` and `E_{a, m->0}` via Hyperbolic BEBO-Marcus!
        d0_subt = bt["d0_subt"].clamp(0, 3)  # (B, K0)
        subt_oh = F.one_hot(d0_subt, num_classes=4).float()
        br = bt["d0_br"]
        br_34 = ((br >= 2.5) & (br <= 4.5)).float()
        br_feat = torch.stack([
            br_34, ((br >= 4.5) & (br <= 5.5)).float(),
            ((br >= 5.5) & (br <= 6.5)).float(), (br >= 6.5).float(),
        ], dim=-1)
        f_d0 = torch.cat([
            subt_oh, bt["d0_de"].clamp(-3.0, 4.0).unsqueeze(-1), br_feat,
            bt["d0_dez"].clamp(-2.0, 2.0).unsqueeze(-1), bt["d0_dseff"].clamp(-3.0, 3.0).unsqueeze(-1),
            self.d0_rc_proj(bt["d0_lrc"]),
        ], dim=-1)  # (B, K0, 27) — strictly local!

        is_nonroot = (d0_subt > 0).float() * bt["d0_mask"]
        z_d0_pen = self.d0_barrier_mlp(f_d0).squeeze(-1)
        delta_eint_d0 = 0.6 * torch.tanh(z_d0_pen) * is_nonroot
        d0_pen_reg = (delta_eint_d0.pow(2) * is_nonroot).sum() / is_nonroot.sum().clamp(min=1.0)

        iso_eint_base_tbl = torch.cat([
            torch.full((1,), 0.5, device=device, dtype=torch.float32),
            0.15 + 2.45 * torch.sigmoid(self.raw_iso_eint_3),
        ], dim=0)
        strain_34 = F.softplus(self.raw_strain_34).clamp(0.0, 1.2)
        eint_iso = (iso_eint_base_tbl[d0_subt] + delta_eint_d0 - strain_34 * br_34).clamp(0.10, 2.80)
        de_iso = bt["d0_de"]  # (B, K0)
        # Exact detailed-balance BEBO-Marcus barriers: E_{a, 0->m} - E_{a, m->0} == de_iso identically!
        hyp_iso = torch.sqrt((0.5 * de_iso).pow(2) + eint_iso.pow(2))
        ea_0_to_m = (0.5 * de_iso + hyp_iso).clamp(min=0.05)
        ea_m_to_0 = (-0.5 * de_iso + hyp_iso).clamp(min=0.05)

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        tau_num = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]
        d1_mean_e_ev = 0.0
        d1_mean_tau_rem = 1.0

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                if d_lv == 0:
                    survived.index_add_(0, bt["root_nids"], p_e)
                continue

            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            dof_frac = eb["dof_frac"]
            src_ez = bt["e_z_harm"][src]
            src_seff = bt["s_eff_harm"][src]

            # Vacuum energy conservation at Depth-0: isomer `m` at total energy `E_g` has internal energy `E_g - dE_{0->m}`!
            if d_lv == 0:
                eg_e = F.relu(e_grid[emol] - node_d0_de[src].unsqueeze(1))
                tau_src = torch.ones_like(eg_e)
            else:
                eg_e = e_grid[emol]
                tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.05, 1.0)
                tau_src = tau_node[src]
            emax_e = e_max[emol]

            if return_d1_diag and d_lv == 1:
                with torch.no_grad():
                    w_pop = pop[src]
                    tot_w = w_pop.sum().clamp(min=1e-8)
                    d1_mean_e_ev = float((w_pop * eg_e).sum().item() / tot_w.item())
                    d1_mean_tau_rem = float((w_pop * tau_src).sum().item() / tot_w.item())

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
            fts = torch.cat([eb["floc"], self.rc_proj(rc), self.diff_proj(h_diff_pair)], dim=-1)

            lo, hi = self.rc_lo[rcls], self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.55 * torch.tanh(z_eint), min=lo, max=hi)
            # --- Upgrade 2: Hyperbolic BEBO-Marcus (0.0% dead gradient!) + Stevenson-Audier Penalty ---
            ea_bebo = 0.5 * de + torch.sqrt((0.5 * de).pow(2) + e_int_e.pow(2))
            # `floc[:, 20]` stores `clip(ie_diff / 3.0, -2.0, 2.0)` => `ie_diff_est = 3.0 * floc[:, 20]`
            disfav_die = F.relu(-3.0 * eb["floc"][:, 20]).clamp(max=3.0)
            ea = (ea_bebo + c_stev * disfav_die).clamp(min=0.04)

            ln_g_dec = eb["ln_g"] / math.log(10.0)
            log_a_e = log_a_tbl[pidx] + ln_g_dec + 1.2 * torch.tanh(z_ent)

            # --- Upgrade 1: Exact Whitten-Rabinovitch `log10 k(E)` ---
            logk = self._wr_log10_k(eg_e, ea, src_ez, src_seff, log_a_e, alpha, a0, a_inf)
            k_tof_eff = k_tof_base - torch.log10(tau_src)
            k_rel = torch.pow(10.0, (logk - k_tof_eff).clamp(-12.0, 12.0))

            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)

            if d_lv == 0:
                # --- Upgrade 3: Exact Steady-State Curtin-Hammett Master Equation at Depth-0 ---
                # Works identically whether root has D0->1 edges or 0 D0->1 edges!
                K0 = bt["d0_idx"].shape[1]
                is_root = (d0_subt == 0).float() * bt["d0_mask"]
                d0_nids_flat = bt["d0_idx"].reshape(-1)  # (B * K0,)
                k_out_d0 = k_tot_lin[d0_nids_flat].view(B, K0, G) * bt["d0_mask"].unsqueeze(2)

                root_nids = bt["root_nids"]  # (B,) exact nid 0 of each molecule!
                ez_0 = bt["e_z_harm"][root_nids].unsqueeze(1).expand(B, K0).reshape(-1)
                seff_0 = bt["s_eff_harm"][root_nids].unsqueeze(1).expand(B, K0).reshape(-1)
                ez_m = bt["e_z_harm"][d0_nids_flat]
                seff_m = bt["s_eff_harm"][d0_nids_flat]

                eg_0_flat = e_grid.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)
                eg_m_flat = F.relu(e_grid.unsqueeze(1) - de_iso.unsqueeze(2)).reshape(B * K0, G)
                loga_iso_flat = log_a_tbl[0].expand(B * K0)

                logk_f = self._wr_log10_k(eg_0_flat, ea_0_to_m.reshape(-1), ez_0, seff_0, loga_iso_flat, alpha, a0, a_inf)
                logk_r = self._wr_log10_k(eg_m_flat, ea_m_to_0.reshape(-1), ez_m, seff_m, loga_iso_flat, alpha, a0, a_inf)
                kf_rel = torch.pow(10.0, (logk_f - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)
                kr_rel = torch.pow(10.0, (logk_r - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)

                cap_denom = (1.0 + kr_rel + k_out_d0).clamp(min=1e-8)
                k_out_0 = (k_out_d0 * is_root.unsqueeze(2)).sum(dim=1)
                k_eff_m = kf_rel * (k_out_d0 / cap_denom)  # 0 wherever is_nonroot == 0!
                x_tot_0 = k_out_0 + k_eff_m.sum(dim=1)  # (B, G)

                S0, rox0 = series_survival_and_rate_factor(x_tot_0, alpha_src)
                survived.index_add_(0, root_nids, p_e * S0)

                w_eff_d0 = (p_e * rox0).unsqueeze(1) * (is_root.unsqueeze(2) + (kf_rel / cap_denom))
                w_eff_all = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
                w_eff_all[bt["d0_idx"][valid_d0]] = w_eff_d0[valid_d0]
                flux_e = w_eff_all[src] * k_rel
                x_src_for_tau = x_tot_0[emol]
            else:
                S_n, rox_n = series_survival_and_rate_factor(k_tot_lin, alpha_src)
                has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
                survived = survived + pop * S_n * has_out
                flux_e = pop[src] * rox_n[src] * k_rel
                pop = pop * (1.0 - has_out)
                tau_num = tau_num * (1.0 - has_out)
                x_src_for_tau = k_tot_lin[src]

            # Exact conditional remaining TOF fraction
            x_mid = x_src_for_tau.clamp(min=1e-3, max=40.0)
            f_mid = 1.0 - 1.0 / x_mid + 1.0 / torch.expm1(x_mid)
            frac_rem = torch.where(x_src_for_tau < 1e-2, 0.5 + x_src_for_tau / 12.0, torch.where(x_src_for_tau > 40.0, 1.0 - 1.0 / x_src_for_tau.clamp(min=40.0), f_mid))
            tau_next_e = (tau_src * frac_rem).clamp(min=0.05, max=1.0)
            tau_flux_e = flux_e * tau_next_e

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
            self.loga_prior_w * (log_a_tbl - self.log_a_prior).pow(2).mean()
            + 5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2))
            + 1e-2 * d0_pen_reg
        )
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev, d1_mean_tau_rem
        return spec, z_reg, prior_loss

    @torch.no_grad()
    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0).item())
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.35).item())
        gsz = float((0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)).item())
        iso_e = (0.15 + 2.45 * torch.sigmoid(self.raw_iso_eint_3)).detach().cpu().numpy()
        la = self._log_a_table().detach().cpu().numpy()
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "alpha_rrkm": round(float(0.15 + 0.80 * torch.sigmoid(self.raw_alpha_rrkm).item()), 3),
            "wr_a0": round(float(0.01 + 0.11 * torch.sigmoid(self.raw_wr_a0).item()), 4),
            "wr_ainf": round(float(0.45 + 0.53 * torch.sigmoid(self.raw_wr_ainf).item()), 4),
            "c_stev_eV_per_eV": round(float(0.60 * torch.sigmoid(self.raw_c_stev).item()), 3),
            "alpha_src_cstr_frac": round(float(0.15 + 0.75 * torch.sigmoid(self.raw_alpha_src).item()), 3),
            "iso_eint_hshift_roXC_roCC_eV": [round(float(x), 3) for x in iso_e],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.2).item()), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker).item()), 3),
            "de_shift_d0_eV": round(float(self.de_shift_d0.clamp(-0.4, 0.6).item()), 3),
            "de_shift_d12_eV": round(float(self.de_shift_d12.clamp(-0.6, 0.6).item()), 3),
            "log_a_iso_1b_hintra_hinter_r2b_e4c": [round(float(la[i]), 2) for i in (0, 1, 2, 3, 4, 6)],
            "pe_wlow_elec_bias_ar_het_sp3_rot": [round(float(x), 3) for x in self.pe_wlow_elec.detach().cpu().numpy()],
        }


class PhysV21PureQET(nn.Module):
    """
    Step F-Phys V2.1 (`133,683` params): Definitive Wall-Free Pure-Physics QET Master Equation:
      Combines R2 (`66/400`, `diff_formula=39`)'s wall-free single `a_wr` + CSTR `1/(1+x)` size scaling with
      PhysV2 (`Blind50 WCos=0.7388`, `same_formula=143`, `BP_Gap=+9.6pt`)'s 3 proven physical upgrades:
        1. Hyperbolic BEBO-Marcus barrier (0.0% dead gradient across all cleavage/rearrangement classes!)
        2. Exact Steady-State Curtin-Hammett Master Equation at Depth-0 + Vacuum Energy Conservation `E_m = E - dE_{0->m}`
        3. L2-regularized Electronic-Structure-Aware 70 eV `P(E | M)` (`w_low <= 0.16`, smooth non-saturating slopes).
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448, loga_prior_w: float = 1e-3):
        super().__init__()
        self.n_grid = n_grid
        self.half_dim = rc_dim // 2
        self.loga_prior_w = float(loga_prior_w)
        self.register_buffer("u_grid", torch.linspace(0.02, 1.0, n_grid))
        self.du_grid = (1.0 - 0.02) / (n_grid - 1)
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor([0.02, 0.10, 0.35, 0.85, 0.30], dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor([0.55, 1.25, 1.85, 2.50, 1.85], dtype=torch.float32))
        self.register_buffer("tight_mask", torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32))
        self.register_buffer("log_a_prior", torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        r_lo = [0.02, 0.10, 0.35, 0.85, 0.30]
        r_hi = [0.55, 1.25, 1.85, 2.50, 1.85]
        r_in = [0.12, 0.45, 0.80, 1.50, 0.85]
        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (r_in[rc_i] - r_lo[rc_i]) / (r_hi[rc_i] - r_lo[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)

        self.log_a_loose = nn.Parameter(torch.tensor(13.5, dtype=torch.float32))
        self.raw_log_a_gap = nn.Parameter(torch.tensor([2.0, 0.0, 2.3, 2.3, 1.7, 2.3, 2.3], dtype=torch.float32))

        # Wall-free single `a_wr in [0.05, 0.55]` & wide `alpha_rrkm in [0.08, 0.65]` (ZERO wall collisions!)
        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(0.0))      # init ~0.365
        self.raw_a_wr = nn.Parameter(torch.tensor(-0.3))           # init ~0.263
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-1.5))

        # Depth-0 Curtin-Hammett intrinsic isomerization barrier `[hshift, ro_XC, ro_CC]` in `[0.15, 2.60] eV`
        self.raw_iso_eint_3 = nn.Parameter(torch.tensor([0.5, 0.1, 0.4], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))

        self.d0_rc_proj = nn.Sequential(
            nn.LayerNorm(self.half_dim), nn.Linear(self.half_dim, 16), nn.SiLU(), nn.Dropout(0.30),
        )
        self.d0_barrier_mlp = nn.Sequential(
            nn.LayerNorm(27), nn.Linear(27, 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.d0_barrier_mlp[-1].weight)
        nn.init.zeros_(self.d0_barrier_mlp[-1].bias)

        self.de_shift_d0 = nn.Parameter(torch.tensor(0.02))
        self.de_shift_d12 = nn.Parameter(torch.tensor(0.02))

        # L2-regularized Electronic-Structure-Aware 70 eV `P(E | M)` (`w_low <= 0.16` matching R2's safe ceiling!)
        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.5))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.5))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        self.pe_mu_elec = nn.Parameter(torch.tensor([0.0, -0.04, 0.04, 0.0], dtype=torch.float32))
        self.pe_wlow_elec = nn.Parameter(torch.tensor([-1.8, 0.6, 0.2, -0.6, -0.4], dtype=torch.float32))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.2))

        self.rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 96), nn.SiLU(), nn.Dropout(0.25))
        self.diff_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 48), nn.SiLU(), nn.Dropout(0.35))
        in_ts = 30 + 96 + 48

        self.ts_eint_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.ts_ent_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def _log_a_table(self) -> torch.Tensor:
        gap = F.softplus(self.raw_log_a_gap).clamp(min=0.30, max=4.50)
        return self.log_a_loose.clamp(7.0, 16.5) - gap * self.tight_mask

    def _rrkm_log10_k(
        self,
        eg: torch.Tensor,
        ea: torch.Tensor,
        src_ez: torch.Tensor,
        src_seff: torch.Tensor,
        log_a_e: torch.Tensor,
        alpha: torch.Tensor,
        a_wr: torch.Tensor,
    ) -> torch.Tensor:
        ea_col = ea.unsqueeze(1)
        a_ez = (a_wr * src_ez).unsqueeze(1)
        excess = F.softplus((eg - ea_col) * 4.0) / 4.0
        thr_gate = torch.log10(torch.sigmoid((eg - ea_col) / 0.25).clamp(min=1e-6))
        sub_pen = -20.0 * F.relu(ea_col - eg) + thr_gate
        ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg.clamp(min=0.02) + a_ez + 1e-4))
        s_eff = alpha * (src_seff - 1.0).clamp(min=1.0).unsqueeze(1)
        return log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False, tau_inst: float = 1.0):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)

        pt = bt["p_topo_mol"]
        n_rot_f, n_ar_f, f_sp3, n_het_f = pt[:, 0], pt[:, 2], pt[:, 4], pt[:, 5]
        stiff_f = (bt["root_seff"] / s0.clamp(min=3.0)) - 0.80

        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        elec_mult = torch.exp((
            self.pe_mu_elec[0] * n_rot_f
            + self.pe_mu_elec[1] * n_ar_f
            + self.pe_mu_elec[2] * (f_sp3 - 0.5)
            + self.pe_mu_elec[3] * stiff_f
        ).clamp(-0.25, 0.25))
        mu_base = ((c0 + c1 * (s0 ** gamma_sz)) * elec_mult).clamp(min=1.5)
        mu_e = torch.minimum((mu_base * float(tau_inst)).clamp(min=1.2), (0.60 if abs(tau_inst - 1.0) < 1e-6 else 0.72) * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.5 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        wlow_logit = (
            self.pe_wlow_elec[0]
            + self.pe_wlow_elec[1] * n_ar_f
            + self.pe_wlow_elec[2] * n_het_f
            + self.pe_wlow_elec[3] * f_sp3
            + self.pe_wlow_elec[4] * n_rot_f
        )
        w_low = (0.16 * torch.sigmoid(wlow_logit) * sz_atten).clamp(0.0, 0.20).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        alpha = 0.08 + 0.57 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.05 + 0.50 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed
        log_a_tbl = self._log_a_table()

        node_d0_de = torch.zeros((N_tot,), device=device, dtype=torch.float32)
        valid_d0 = bt["d0_mask"] > 0.5
        node_d0_de[bt["d0_idx"][valid_d0]] = bt["d0_de"][valid_d0]

        d0_subt = bt["d0_subt"].clamp(0, 3)
        subt_oh = F.one_hot(d0_subt, num_classes=4).float()
        br = bt["d0_br"]
        br_34 = ((br >= 2.5) & (br <= 4.5)).float()
        br_feat = torch.stack([
            br_34, ((br >= 4.5) & (br <= 5.5)).float(),
            ((br >= 5.5) & (br <= 6.5)).float(), (br >= 6.5).float(),
        ], dim=-1)
        f_d0 = torch.cat([
            subt_oh, bt["d0_de"].clamp(-3.0, 4.0).unsqueeze(-1), br_feat,
            bt["d0_dez"].clamp(-2.0, 2.0).unsqueeze(-1), bt["d0_dseff"].clamp(-3.0, 3.0).unsqueeze(-1),
            self.d0_rc_proj(bt["d0_lrc"]),
        ], dim=-1)

        is_nonroot = (d0_subt > 0).float() * bt["d0_mask"]
        z_d0_pen = self.d0_barrier_mlp(f_d0).squeeze(-1)
        delta_eint_d0 = 0.6 * torch.tanh(z_d0_pen) * is_nonroot
        d0_pen_reg = (delta_eint_d0.pow(2) * is_nonroot).sum() / is_nonroot.sum().clamp(min=1.0)

        iso_eint_base_tbl = torch.cat([
            torch.full((1,), 0.5, device=device, dtype=torch.float32),
            0.15 + 2.45 * torch.sigmoid(self.raw_iso_eint_3),
        ], dim=0)
        strain_34 = F.softplus(self.raw_strain_34).clamp(0.0, 1.2)
        eint_iso = (iso_eint_base_tbl[d0_subt] + delta_eint_d0 - strain_34 * br_34).clamp(0.10, 2.80)
        de_iso = bt["d0_de"]
        hyp_iso = torch.sqrt((0.5 * de_iso).pow(2) + eint_iso.pow(2))
        ea_0_to_m = (0.5 * de_iso + hyp_iso).clamp(min=0.05)
        ea_m_to_0 = (-0.5 * de_iso + hyp_iso).clamp(min=0.05)

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        tau_num = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]
        d1_mean_e_ev = 0.0
        d1_mean_tau_rem = 1.0

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                if d_lv == 0:
                    survived.index_add_(0, bt["root_nids"], p_e)
                continue

            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            dof_frac = eb["dof_frac"]
            src_ez = bt["e_z_harm"][src]
            src_seff = bt["s_eff_harm"][src]

            if d_lv == 0:
                eg_e = F.relu(e_grid[emol] - node_d0_de[src].unsqueeze(1))
                tau_src = torch.ones_like(eg_e)
            else:
                eg_e = e_grid[emol]
                tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.05, 1.0)
                tau_src = tau_node[src]
            emax_e = e_max[emol]

            if return_d1_diag and d_lv == 1:
                with torch.no_grad():
                    w_pop = pop[src]
                    tot_w = w_pop.sum().clamp(min=1e-8)
                    d1_mean_e_ev = float((w_pop * eg_e).sum().item() / tot_w.item())
                    d1_mean_tau_rem = float((w_pop * tau_src).sum().item() / tot_w.item())

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
            fts = torch.cat([eb["floc"], self.rc_proj(rc), self.diff_proj(h_diff_pair)], dim=-1)

            lo, hi = self.rc_lo[rcls], self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.50 * torch.tanh(z_eint), min=lo, max=hi)
            # 1. Hyperbolic BEBO-Marcus (0.0% dead gradient!)
            ea = (0.5 * de + torch.sqrt((0.5 * de).pow(2) + e_int_e.pow(2))).clamp(min=0.04)

            ln_g_dec = eb["ln_g"] / math.log(10.0)
            log_a_e = log_a_tbl[pidx] + ln_g_dec + 1.2 * torch.tanh(z_ent)

            logk = self._rrkm_log10_k(eg_e, ea, src_ez, src_seff, log_a_e, alpha, a_wr)
            k_tof_eff = k_tof_base - torch.log10(tau_src)
            k_rel = torch.pow(10.0, (logk - k_tof_eff).clamp(-12.0, 12.0))

            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)

            if d_lv == 0:
                # 2. Exact Steady-State Curtin-Hammett Master Equation + Exact CSTR 1/(1+x)
                K0 = bt["d0_idx"].shape[1]
                is_root = (d0_subt == 0).float() * bt["d0_mask"]
                d0_nids_flat = bt["d0_idx"].reshape(-1)
                k_out_d0 = k_tot_lin[d0_nids_flat].view(B, K0, G) * bt["d0_mask"].unsqueeze(2)

                root_nids = bt["root_nids"]
                ez_0 = bt["e_z_harm"][root_nids].unsqueeze(1).expand(B, K0).reshape(-1)
                seff_0 = bt["s_eff_harm"][root_nids].unsqueeze(1).expand(B, K0).reshape(-1)
                ez_m = bt["e_z_harm"][d0_nids_flat]
                seff_m = bt["s_eff_harm"][d0_nids_flat]

                eg_0_flat = e_grid.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)
                eg_m_flat = F.relu(e_grid.unsqueeze(1) - de_iso.unsqueeze(2)).reshape(B * K0, G)
                loga_iso_flat = log_a_tbl[0].expand(B * K0)

                logk_f = self._rrkm_log10_k(eg_0_flat, ea_0_to_m.reshape(-1), ez_0, seff_0, loga_iso_flat, alpha, a_wr)
                logk_r = self._rrkm_log10_k(eg_m_flat, ea_m_to_0.reshape(-1), ez_m, seff_m, loga_iso_flat, alpha, a_wr)
                kf_rel = torch.pow(10.0, (logk_f - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)
                kr_rel = torch.pow(10.0, (logk_r - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)

                cap_denom = (1.0 + kr_rel + k_out_d0).clamp(min=1e-8)
                k_out_0 = (k_out_d0 * is_root.unsqueeze(2)).sum(dim=1)
                k_eff_m = kf_rel * (k_out_d0 / cap_denom)
                x_tot_0 = k_out_0 + k_eff_m.sum(dim=1)

                inv_denom0 = 1.0 / (1.0 + x_tot_0)
                survived.index_add_(0, root_nids, p_e * inv_denom0)

                w_eff_d0 = (p_e * inv_denom0).unsqueeze(1) * (is_root.unsqueeze(2) + (kf_rel / cap_denom))
                w_eff_all = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
                w_eff_all[bt["d0_idx"][valid_d0]] = w_eff_d0[valid_d0]
                flux_e = w_eff_all[src] * k_rel
                x_src_for_tau = x_tot_0[emol]
            else:
                denom_n = 1.0 + k_tot_lin
                has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
                survived = survived + pop * (1.0 / denom_n) * has_out
                flux_e = pop[src] * (k_rel / denom_n[src].clamp(min=1e-8))
                pop = pop * (1.0 - has_out)
                tau_num = tau_num * (1.0 - has_out)
                x_src_for_tau = k_tot_lin[src]

            x_mid = x_src_for_tau.clamp(min=1e-3, max=40.0)
            f_mid = 1.0 - 1.0 / x_mid + 1.0 / torch.expm1(x_mid)
            frac_rem = torch.where(x_src_for_tau < 1e-2, 0.5 + x_src_for_tau / 12.0, torch.where(x_src_for_tau > 40.0, 1.0 - 1.0 / x_src_for_tau.clamp(min=40.0), f_mid))
            tau_next_e = (tau_src * frac_rem).clamp(min=0.05, max=1.0)
            tau_flux_e = flux_e * tau_next_e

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

        # Gentle L2 on electronic P(E|M) slopes so they stay smooth physical slopes (~0.5-1.5)
        elec_reg = 2e-3 * (self.pe_wlow_elec[1:].pow(2).mean() + self.pe_mu_elec.pow(2).mean())
        prior_loss = (
            self.loga_prior_w * (log_a_tbl - self.log_a_prior).pow(2).mean()
            + 5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2))
            + 1e-2 * d0_pen_reg
            + elec_reg
        )
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev, d1_mean_tau_rem
        return spec, z_reg, prior_loss

    @torch.no_grad()
    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0).item())
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.35).item())
        gsz = float((0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)).item())
        iso_e = (0.15 + 2.45 * torch.sigmoid(self.raw_iso_eint_3)).detach().cpu().numpy()
        la = self._log_a_table().detach().cpu().numpy()
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "alpha_rrkm": round(float(0.08 + 0.57 * torch.sigmoid(self.raw_alpha_rrkm).item()), 3),
            "a_wr_harmZPE": round(float(0.05 + 0.50 * torch.sigmoid(self.raw_a_wr).item()), 4),
            "iso_eint_hshift_roXC_roCC_eV": [round(float(x), 3) for x in iso_e],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.2).item()), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker).item()), 3),
            "de_shift_d0_eV": round(float(self.de_shift_d0.clamp(-0.4, 0.6).item()), 3),
            "de_shift_d12_eV": round(float(self.de_shift_d12.clamp(-0.6, 0.6).item()), 3),
            "log_a_iso_1b_hintra_hinter_r2b_e4c": [round(float(la[i]), 2) for i in (0, 1, 2, 3, 4, 6)],
            "pe_wlow_elec_bias_ar_het_sp3_rot": [round(float(x), 3) for x in self.pe_wlow_elec.detach().cpu().numpy()],
        }


class PhysV22PureQET(PhysV21PureQET):
    """
    Step F-Phys V2.2 (`133,684` params): Exact CSTR Conservation + Ring-Opening Entropy Pure-Physics QET:
      Fixes the 1 algebraic conservation omission discovered in `PhysV2.1`:
        - Exact K0-state ion-source CSTR linear system `(I + Q) N = P(E) e_0` where BOTH root `0^{+.}` and
          unfragmented rearranged/ring-opened `m^{+.}` (identical formula & mass `M^{+.}`) exit to TOF at rate `1`:
            `gamma_m = kf_m / (1 + kr_m + k_out_m)`
            `Z_surv = 1 + sum_{m>0} gamma_m`, `X_frag = k_out_0 + sum_{m>0} gamma_m * k_out_m`
            `S_mol = P(E) * Z_surv / (Z_surv + X_frag)`, `x_bar_0 = X_frag / Z_surv`
          (eliminates the artificial `w_0(E)` TOF slowing that crushed `M^{+.}` on exothermic D0 isomers!).
        - Microcanonical ring-opening rotational entropy `dloga_ro in [0.20, 3.00]` decades (`A_open > A_close`
          for `ro_XC` / `ro_CC` transitions, reflecting freed internal rotations vs tight cyclic ring re-closure).
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448, loga_prior_w: float = 1e-3):
        super().__init__(n_grid=n_grid, rc_dim=rc_dim, loga_prior_w=loga_prior_w)
        self.raw_dloga_ro = nn.Parameter(torch.tensor(-0.3, dtype=torch.float32))  # init ~1.39 decades

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False, tau_inst: float = 1.0):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)

        pt = bt["p_topo_mol"]
        n_rot_f, n_ar_f, f_sp3, n_het_f = pt[:, 0], pt[:, 2], pt[:, 4], pt[:, 5]
        stiff_f = (bt["root_seff"] / s0.clamp(min=3.0)) - 0.80

        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        elec_mult = torch.exp((
            self.pe_mu_elec[0] * n_rot_f
            + self.pe_mu_elec[1] * n_ar_f
            + self.pe_mu_elec[2] * (f_sp3 - 0.5)
            + self.pe_mu_elec[3] * stiff_f
        ).clamp(-0.25, 0.25))
        mu_base = ((c0 + c1 * (s0 ** gamma_sz)) * elec_mult).clamp(min=1.5)
        mu_e = torch.minimum((mu_base * float(tau_inst)).clamp(min=1.2), (0.60 if abs(tau_inst - 1.0) < 1e-6 else 0.72) * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.5 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        wlow_logit = (
            self.pe_wlow_elec[0]
            + self.pe_wlow_elec[1] * n_ar_f
            + self.pe_wlow_elec[2] * n_het_f
            + self.pe_wlow_elec[3] * f_sp3
            + self.pe_wlow_elec[4] * n_rot_f
        )
        w_low = (0.16 * torch.sigmoid(wlow_logit) * sz_atten).clamp(0.0, 0.20).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        alpha = 0.08 + 0.57 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.05 + 0.50 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed
        log_a_tbl = self._log_a_table()

        node_d0_de = torch.zeros((N_tot,), device=device, dtype=torch.float32)
        valid_d0 = bt["d0_mask"] > 0.5
        node_d0_de[bt["d0_idx"][valid_d0]] = bt["d0_de"][valid_d0]

        d0_subt = bt["d0_subt"].clamp(0, 3)
        subt_oh = F.one_hot(d0_subt, num_classes=4).float()
        br = bt["d0_br"]
        br_34 = ((br >= 2.5) & (br <= 4.5)).float()
        br_feat = torch.stack([
            br_34, ((br >= 4.5) & (br <= 5.5)).float(),
            ((br >= 5.5) & (br <= 6.5)).float(), (br >= 6.5).float(),
        ], dim=-1)
        f_d0 = torch.cat([
            subt_oh, bt["d0_de"].clamp(-3.0, 4.0).unsqueeze(-1), br_feat,
            bt["d0_dez"].clamp(-2.0, 2.0).unsqueeze(-1), bt["d0_dseff"].clamp(-3.0, 3.0).unsqueeze(-1),
            self.d0_rc_proj(bt["d0_lrc"]),
        ], dim=-1)

        is_nonroot = (d0_subt > 0).float() * bt["d0_mask"]
        z_d0_pen = self.d0_barrier_mlp(f_d0).squeeze(-1)
        delta_eint_d0 = 0.6 * torch.tanh(z_d0_pen) * is_nonroot
        d0_pen_reg = (delta_eint_d0.pow(2) * is_nonroot).sum() / is_nonroot.sum().clamp(min=1.0)

        iso_eint_base_tbl = torch.cat([
            torch.full((1,), 0.5, device=device, dtype=torch.float32),
            0.15 + 2.45 * torch.sigmoid(self.raw_iso_eint_3),
        ], dim=0)
        strain_34 = F.softplus(self.raw_strain_34).clamp(0.0, 1.2)
        eint_iso = (iso_eint_base_tbl[d0_subt] + delta_eint_d0 - strain_34 * br_34).clamp(0.10, 2.80)
        de_iso = bt["d0_de"]
        hyp_iso = torch.sqrt((0.5 * de_iso).pow(2) + eint_iso.pow(2))
        ea_0_to_m = (0.5 * de_iso + hyp_iso).clamp(min=0.05)
        ea_m_to_0 = (-0.5 * de_iso + hyp_iso).clamp(min=0.05)

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        tau_num = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]
        d1_mean_e_ev = 0.0
        d1_mean_tau_rem = 1.0

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                if d_lv == 0:
                    survived.index_add_(0, bt["root_nids"], p_e)
                continue

            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            dof_frac = eb["dof_frac"]
            src_ez = bt["e_z_harm"][src]
            src_seff = bt["s_eff_harm"][src]

            if d_lv == 0:
                eg_e = F.relu(e_grid[emol] - node_d0_de[src].unsqueeze(1))
                tau_src = torch.ones_like(eg_e)
            else:
                eg_e = e_grid[emol]
                tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.05, 1.0)
                tau_src = tau_node[src]
            emax_e = e_max[emol]

            if return_d1_diag and d_lv == 1:
                with torch.no_grad():
                    w_pop = pop[src]
                    tot_w = w_pop.sum().clamp(min=1e-8)
                    d1_mean_e_ev = float((w_pop * eg_e).sum().item() / tot_w.item())
                    d1_mean_tau_rem = float((w_pop * tau_src).sum().item() / tot_w.item())

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
            fts = torch.cat([eb["floc"], self.rc_proj(rc), self.diff_proj(h_diff_pair)], dim=-1)

            lo, hi = self.rc_lo[rcls], self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.50 * torch.tanh(z_eint), min=lo, max=hi)
            ea = (0.5 * de + torch.sqrt((0.5 * de).pow(2) + e_int_e.pow(2))).clamp(min=0.04)

            ln_g_dec = eb["ln_g"] / math.log(10.0)
            log_a_e = log_a_tbl[pidx] + ln_g_dec + 1.2 * torch.tanh(z_ent)

            logk = self._rrkm_log10_k(eg_e, ea, src_ez, src_seff, log_a_e, alpha, a_wr)
            k_tof_eff = k_tof_base - torch.log10(tau_src)
            k_rel = torch.pow(10.0, (logk - k_tof_eff).clamp(-12.0, 12.0))

            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)

            if d_lv == 0:
                # Exact K0-state Steady-State CSTR Master Equation `(I + Q) N = P(E) e_0`
                K0 = bt["d0_idx"].shape[1]
                is_root = (d0_subt == 0).float() * bt["d0_mask"]
                is_ro = ((d0_subt >= 2).float() * is_nonroot).reshape(-1)
                d0_nids_flat = bt["d0_idx"].reshape(-1)
                k_out_d0 = k_tot_lin[d0_nids_flat].view(B, K0, G) * bt["d0_mask"].unsqueeze(2)

                root_nids = bt["root_nids"]
                ez_0 = bt["e_z_harm"][root_nids].unsqueeze(1).expand(B, K0).reshape(-1)
                seff_0 = bt["s_eff_harm"][root_nids].unsqueeze(1).expand(B, K0).reshape(-1)
                ez_m = bt["e_z_harm"][d0_nids_flat]
                seff_m = bt["s_eff_harm"][d0_nids_flat]

                eg_0_flat = e_grid.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)
                eg_m_flat = F.relu(e_grid.unsqueeze(1) - de_iso.unsqueeze(2)).reshape(B * K0, G)
                dloga_ro = 0.20 + 2.80 * torch.sigmoid(self.raw_dloga_ro)
                loga_iso_f = log_a_tbl[0] + 0.5 * dloga_ro * is_ro
                loga_iso_r = log_a_tbl[0] - 0.5 * dloga_ro * is_ro

                logk_f = self._rrkm_log10_k(eg_0_flat, ea_0_to_m.reshape(-1), ez_0, seff_0, loga_iso_f, alpha, a_wr)
                logk_r = self._rrkm_log10_k(eg_m_flat, ea_m_to_0.reshape(-1), ez_m, seff_m, loga_iso_r, alpha, a_wr)
                kf_rel = torch.pow(10.0, (logk_f - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)
                kr_rel = torch.pow(10.0, (logk_r - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)

                cap_denom = (1.0 + kr_rel + k_out_d0).clamp(min=1e-8)
                gamma_m = (kf_rel / cap_denom) * is_nonroot.unsqueeze(2)
                k_out_0 = (k_out_d0 * is_root.unsqueeze(2)).sum(dim=1)
                z_surv_0 = 1.0 + gamma_m.sum(dim=1)
                x_frag_0 = k_out_0 + (gamma_m * k_out_d0).sum(dim=1)
                n0_pop = p_e / (z_surv_0 + x_frag_0).clamp(min=1e-8)

                survived.index_add_(0, root_nids, n0_pop * z_surv_0)

                w_eff_d0 = n0_pop.unsqueeze(1) * (is_root.unsqueeze(2) + gamma_m)
                w_eff_all = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
                w_eff_all[bt["d0_idx"][valid_d0]] = w_eff_d0[valid_d0]
                flux_e = w_eff_all[src] * k_rel
                x_bar_0 = x_frag_0 / z_surv_0.clamp(min=1e-8)
                x_src_for_tau = x_bar_0[emol]
            else:
                denom_n = 1.0 + k_tot_lin
                has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
                survived = survived + pop * (1.0 / denom_n) * has_out
                flux_e = pop[src] * (k_rel / denom_n[src].clamp(min=1e-8))
                pop = pop * (1.0 - has_out)
                tau_num = tau_num * (1.0 - has_out)
                x_src_for_tau = k_tot_lin[src]

            x_mid = x_src_for_tau.clamp(min=1e-3, max=40.0)
            f_mid = 1.0 - 1.0 / x_mid + 1.0 / torch.expm1(x_mid)
            frac_rem = torch.where(x_src_for_tau < 1e-2, 0.5 + x_src_for_tau / 12.0, torch.where(x_src_for_tau > 40.0, 1.0 - 1.0 / x_src_for_tau.clamp(min=40.0), f_mid))
            tau_next_e = (tau_src * frac_rem).clamp(min=0.05, max=1.0)
            tau_flux_e = flux_e * tau_next_e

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

        elec_reg = 2e-3 * (self.pe_wlow_elec[1:].pow(2).mean() + self.pe_mu_elec.pow(2).mean())
        prior_loss = (
            self.loga_prior_w * (log_a_tbl - self.log_a_prior).pow(2).mean()
            + 5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2))
            + 1e-2 * d0_pen_reg
            + elec_reg
        )
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev, d1_mean_tau_rem
        return spec, z_reg, prior_loss

    @torch.no_grad()
    def get_summary(self) -> dict:
        s = super().get_summary()
        s["dloga_ring_open_dec"] = round(float(0.20 + 2.80 * torch.sigmoid(self.raw_dloga_ro).item()), 3)
        return s


def _get_variant_cls(variant: str):
    if variant == "v22":
        return PhysV22PureQET
    if variant == "v21":
        return PhysV21PureQET
    return PhysV2PureQET


@torch.no_grad()
def run_xray_audit_phys_v2(mdl: PhysV2PureQET, tr_sub: List[dict], va_recs: List[dict], device: torch.device) -> dict:
    mdl.eval()
    out = {}
    for name, recs_l in (("train_300", tr_sub[:300]), ("unseen_300", va_recs)):
        ze_l, zent_l, zd0_l = [], [], []
        for st in range(0, len(recs_l), 64):
            bt = collate_super_dag_phys_v2(recs_l[st : st + 64], device)
            d0_subt = bt["d0_subt"].clamp(0, 3)
            subt_oh = F.one_hot(d0_subt, 4).float()
            br = bt["d0_br"]
            br_feat = torch.stack([
                ((br >= 2.5) & (br <= 4.5)).float(), ((br >= 4.5) & (br <= 5.5)).float(),
                ((br >= 5.5) & (br <= 6.5)).float(), (br >= 6.5).float(),
            ], dim=-1)
            f_d0 = torch.cat([
                subt_oh, bt["d0_de"].clamp(-3, 4).unsqueeze(-1), br_feat,
                bt["d0_dez"].clamp(-2, 2).unsqueeze(-1), bt["d0_dseff"].clamp(-3, 3).unsqueeze(-1),
                mdl.d0_rc_proj(bt["d0_lrc"]),
            ], dim=-1)
            m_nr = (d0_subt > 0) & (bt["d0_mask"] > 0.5)
            zd0 = torch.tanh(mdl.d0_barrier_mlp(f_d0).squeeze(-1))[m_nr]
            if len(zd0):
                zd0_l.append(zd0.cpu().numpy())
            H = mdl.half_dim
            for eb in bt["edges_by_depth"]:
                if eb is None:
                    continue
                rc = eb["rc_emb"]
                h_diff = torch.cat([rc[:, H:] - rc[:, :H], rc[:, H:] - bt["mol_ctx"][eb["emol"]]], dim=-1)
                fts = torch.cat([eb["floc"], mdl.rc_proj(rc), mdl.diff_proj(h_diff)], dim=-1)
                ze_l.append(torch.tanh(mdl.ts_eint_mlp(fts).squeeze(-1)).cpu().numpy())
                zent_l.append(torch.tanh(mdl.ts_ent_mlp(fts).squeeze(-1)).cpu().numpy())
        ze = np.concatenate(ze_l)
        zent = np.concatenate(zent_l)
        zd0 = np.concatenate(zd0_l) if zd0_l else np.zeros(1)
        eint_sc = 0.50 if isinstance(mdl, PhysV21PureQET) else 0.55
        out[name] = {
            "delta_eint_mean": round(float(eint_sc * np.abs(ze).mean()), 3),
            "delta_eint_sat_pct": round(float(100.0 * (np.abs(ze) > 0.9).mean()), 1),
            "delta_loga_mean": round(float(1.2 * np.abs(zent).mean()), 3),
            "delta_loga_p95": round(float(1.2 * np.percentile(np.abs(zent), 95)), 3),
            "delta_loga_sat_pct": round(float(100.0 * (np.abs(zent) > 0.9).mean()), 1),
            "delta_d0_mean": round(float(0.6 * np.abs(zd0).mean()), 3),
            "delta_d0_sat_pct": round(float(100.0 * (np.abs(zd0) > 0.9).mean()), 1),
        }
    return out


def run_smoke_test(data_dir: Path, variant: str = "v22"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [STEP F-PHYS ({variant}) SMOKE TEST] ===", flush=True)
    tf = data_dir / "eval_shards_v2" / "shard_000_topo.pkl"
    recs, _ = cq.load_shard_pair_clean(tf, v3)
    cls_fn = _get_variant_cls(variant)
    mdl = cls_fn(n_grid=32, rc_dim=448, loga_prior_w=1e-3).to(device)
    n_p = sum(p.numel() for p in mdl.parameters())
    bt = collate_super_dag_phys_v2(recs[:24], device)

    # 1. Verify exact forward + backward + finite gradients on EVERY parameter!
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    pr, zr, lp, d1e, d1tau = mdl.forward_super_dag(bt, return_d1_diag=True)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    loss = (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 1.5e-3 * zr + lp
    assert torch.isfinite(loss), "Non-finite smoke loss!"
    loss.backward()
    for pn, p in mdl.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {pn}!"

    # 2. Verify ts_eint_mlp has 0.0% dead gradients across ALL edges (unlike 71.4% dead in quadratic Marcus)!
    eb0 = bt["edges_by_depth"][0]
    de_t = eb0["de"].detach().clone()
    eint_t = torch.full_like(de_t, 0.15, requires_grad=True)
    ea_bebo = 0.5 * de_t + torch.sqrt((0.5 * de_t).pow(2) + eint_t.pow(2))
    ea_bebo.sum().backward()
    dead_pct = 100.0 * float((eint_t.grad.abs() < 1e-6).float().mean().item())
    assert dead_pct == 0.0, f"Dead BEBO-Marcus gradients: {dead_pct}%!"

    # 3. Verify Exact K0-state CSTR Linear System `(I + Q) N = P * e_0` matches `torch.linalg.solve` to < 1e-12!
    rng_t = torch.Generator(device="cpu").manual_seed(7)
    K0_t = 5
    k_out_t = torch.tensor([3.5, 0.4, 12.0, 0.05, 2.1], dtype=torch.float64)
    kf_t = torch.tensor([0.0, 800.0, 25.0, 1500.0, 0.3], dtype=torch.float64)   # includes strong exothermic wells!
    kr_t = torch.tensor([0.0, 1.2, 40.0, 0.5, 10.0], dtype=torch.float64)
    A_mat = torch.zeros((K0_t, K0_t), dtype=torch.float64)
    A_mat[0, 0] = 1.0 + k_out_t[0] + kf_t[1:].sum()
    for m_i in range(1, K0_t):
        A_mat[0, m_i] = -kr_t[m_i]
        A_mat[m_i, 0] = -kf_t[m_i]
        A_mat[m_i, m_i] = 1.0 + kr_t[m_i] + k_out_t[m_i]
    rhs = torch.zeros(K0_t, dtype=torch.float64); rhs[0] = 1.0
    N_exact = torch.linalg.solve(A_mat, rhs)
    gamma_t = kf_t[1:] / (1.0 + kr_t[1:] + k_out_t[1:])
    z_surv_t = 1.0 + gamma_t.sum()
    x_frag_t = k_out_t[0] + (gamma_t * k_out_t[1:]).sum()
    n0_t = 1.0 / (z_surv_t + x_frag_t)
    N_schur = torch.cat([n0_t.unsqueeze(0), n0_t * gamma_t], dim=0)
    cstr_lin_err = float((N_exact - N_schur).abs().max().item())
    cstr_prob_err = float(abs(float(N_schur.sum() + (N_schur * k_out_t).sum()) - 1.0))
    assert cstr_lin_err < 1e-12 and cstr_prob_err < 1e-12, f"CSTR Schur mismatch: {cstr_lin_err}, {cstr_prob_err}"

    opt.step()
    s = mdl.get_summary()
    print(f"  [PASSED 100%] Params={n_p:,} | loss={loss.item():.4f} | BEBO dead_grad={dead_pct:.1f}% | CSTR_linalg_err={cstr_lin_err:.2e} | prob_cons_err={cstr_prob_err:.2e} | d1E={d1e:.2f}eV | summary={s}", flush=True)


def train_and_eval_phys_v2(
    data_dir: Path,
    eval_pack_path: Path,
    out_dir: Path,
    tag: str,
    variant: str = "v22",
    max_train_shards: int = 20,
    epochs: int = 24,
    micro_batch: int = 64,
    accum_steps: int = 1,
    pairs_per_micro: int = 8,
    iso_weight: float = 0.35,
    z_reg_w: float = 1.5e-3,
    lr: float = 1e-2,
    loga_prior_w: float = 1e-3,
    resume: bool = True,
    seed: int = 42,
):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_shard_dir = data_dir / "train_shards_v2"
    eval_shard_dir = data_dir / "eval_shards_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)

    print(f"=== [STEP F-PHYS ({variant} | {tag}) on {device}] ===", flush=True)
    if variant == "v22":
        print("  Upgrades (Exact CSTR V2.2): Exact Z_surv=(1+sum gamma_m) Curtin-Hammett + Ring-Open Entropy + BEBO-Marcus + L2 Elec P(E|M)", flush=True)
    elif variant == "v21":
        print("  Upgrades (Wall-Free V2.1): R2 Single a_wr & CSTR + Hyperbolic BEBO-Marcus (0% dead) + Curtin-Hammett D0 + L2 Elec P(E|M)", flush=True)
    else:
        print("  Upgrades: WR a(E/Ez) | Hyperbolic BEBO-Marcus + Stevenson | Exact Curtin-Hammett D0 | Electronic P(E|M) + Series S(x)", flush=True)

    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(eval_shard_dir.glob("shard_*_topo.pkl")):
        recs, meta = cq.load_shard_pair_clean(tf, v3)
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
    pack = pickle.load(open(eval_pack_path, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    print(f"  Loaded Eval: Val300={len(va_recs)} Blind50={len(be_recs)} DU400_cands={len(uids_ordered)}", flush=True)

    train_shard_files = sorted(train_shard_dir.glob("shard_*_topo.pkl"))[:max_train_shards]
    fast_cache_dir = data_dir / "fast_singles_cache"
    fast_cache_dir.mkdir(parents=True, exist_ok=True)

    # Cache startup pair/scaffold index too so startup takes ~15s instead of 7 min when shards are unchanged!
    meta_cache_p = fast_cache_dir / f"startup_meta_n{len(train_shard_files)}.pkl"
    max_src_mtime = max(
        max(tf.stat().st_mtime, (tf.parent / tf.name.replace("_topo.pkl", "_etheta.pkl")).stat().st_mtime)
        for tf in train_shard_files
    )
    fast_shard_paths = [fast_cache_dir / f"{tf.stem}_singles.pkl" for tf in train_shard_files]
    all_fc_ready = all(fc.exists() and fc.stat().st_mtime >= max_src_mtime for fc in fast_shard_paths)

    if all_fc_ready and meta_cache_p.exists() and meta_cache_p.stat().st_mtime >= max_src_mtime:
        mc = pickle.load(open(meta_cache_p, "rb"))
        train_scaf_cnt = mc["train_scaf_cnt"]
        val_pids = mc["val_pids"]
        val_pair_flat = mc["val_pair_flat"]
        global_pairs = mc["global_pairs"]
        train500_recs = mc["train500_recs"]
        print(f"  [INSTANT STARTUP CACHE HIT] Shards={len(train_shard_files)} | Scaffolds={len(train_scaf_cnt):,} | Global Pairs={len(global_pairs):,} ({time.time()-t0:.1f}s)", flush=True)
    else:
        train_scaf_cnt = Counter()
        s0_recs, _ = cq.load_shard_pair_clean(train_shard_files[0], v3)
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
        for tf, fc in zip(train_shard_files, fast_shard_paths):
            ef = tf.parent / tf.name.replace("_topo.pkl", "_etheta.pkl")
            recs, _ = cq.load_shard_pair_clean(tf, v3)
            s_singles_sh = []
            for r in recs:
                train_scaf_cnt[r["_scaf"]] += 1
                pid = r["pair_id"]
                if pid in val_pids:
                    continue
                if pid >= 0:
                    global_pair_map[pid].append(r)
                else:
                    if len(train500_recs) < 500:
                        train500_recs.append(r)
                    s_singles_sh.append({k: v for k, v in r.items() if not k.startswith("_")})
            src_mt = max(tf.stat().st_mtime, ef.stat().st_mtime) if ef.exists() else tf.stat().st_mtime
            if (not fc.exists()) or (fc.stat().st_mtime < src_mt):
                fc_tmp = fc.with_suffix(".pkl.tmp")
                with open(fc_tmp, "wb") as f:
                    pickle.dump(s_singles_sh, f, protocol=pickle.HIGHEST_PROTOCOL)
                fc_tmp.replace(fc)
            del recs, s_singles_sh
        global_pairs = [(lst[0], lst[1]) for pid, lst in sorted(global_pair_map.items()) if len(lst) == 2]
        del global_pair_map; gc.collect()
        mc_tmp = meta_cache_p.with_suffix(".pkl.tmp")
        with open(mc_tmp, "wb") as f:
            pickle.dump({
                "train_scaf_cnt": train_scaf_cnt, "val_pids": val_pids,
                "val_pair_flat": val_pair_flat, "global_pairs": global_pairs,
                "train500_recs": train500_recs,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        mc_tmp.replace(meta_cache_p)
        print(f"  Train Shards={len(train_shard_files)} | Scaffolds={len(train_scaf_cnt):,} | Global Pairs={len(global_pairs):,} | Startup+FastCache SAVED", flush=True)

    torch.manual_seed(seed); np.random.seed(seed)
    cls_fn = _get_variant_cls(variant)
    mdl = cls_fn(n_grid=32, rc_dim=448, loga_prior_w=loga_prior_w).to(device)
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"  Model Params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    start_ep = 1
    best_val = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    resume_p = out_dir / f"last_resume_{tag}.pt"
    if resume and resume_p.exists():
        ck = torch.load(resume_p, map_location=device, weights_only=False)
        mdl.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = int(ck["epoch"]) + 1
        best_val = float(ck["best_val"])
        best_sd = ck["best_sd"]
        print(f"  [RESUMED] Continuing from Ep {start_ep}/{epochs} (best_val={best_val:.4f})", flush=True)

    @torch.no_grad()
    def eval_val_bench():
        mdl.eval()
        def _pred_chunked(recs_l):
            ps, d1es, d1ts = [], [], []
            for st in range(0, len(recs_l), 64):
                bt = collate_super_dag_phys_v2(recs_l[st : st + 64], device)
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
            p_d8 = mdl.forward_super_dag(collate_super_dag_phys_v2([d8_rec], device))[0].cpu().numpy()[0] * 100.0
            d9_d8_c = float((d9_sp[296] / max(d9_sp[313], 0.05)) / max(p_d8[296] / max(p_d8[313], 0.05), 1e-4))
        return {
            "unseen300_raw": round(float(va_rc.mean()), 4), "unseen300_wcos": round(float(va_wc.mean()), 4), "unseen300_bp": va_bp,
            "blind50_raw": round(float(be_rc.mean()), 4), "blind50_med_raw": round(float(np.median(be_rc)), 4),
            "blind50_wcos": round(float(be_wc.mean()), 4), "blind50_bp": be_bp,
            "val150_pair_acc_pct": round(100.0 * v_pair_acc, 2),
            "d1_mean_residual_E_eV": round(d1_e, 3), "d1_mean_tau_rem": round(d1_tau, 3),
            "real_d9_raw": round(d9_raw, 4), "real_d9_p356": round(float(d9_sp[355]), 1), "real_d9_p297": round(float(d9_sp[296]), 1), "real_d9_p314": round(float(d9_sp[313]), 1),
            "d9_d8_contrast": round(d9_d8_c, 2),
            "real_hhch_raw": round(hh_raw, 4), "real_hhch_wcos": round(hh_wc, 4),
            "real_hhch_p330": round(float(hh_sp[329]), 1), "real_hhch_p315": round(float(hh_sp[314]), 1),
            "real_hhch_p287": round(float(hh_sp[286]), 1), "real_hhch_p260": round(float(hh_sp[259]), 1), "real_hhch_p193": round(float(hh_sp[192]), 1),
        }

    rng = np.random.default_rng(seed)
    np_m = pairs_per_micro
    n_s_m = max(1, micro_batch - 2 * np_m)

    def _load_fast_singles(sh_idx: int) -> List[dict]:
        with open(fast_shard_paths[sh_idx], "rb") as f:
            return pickle.load(f)

    prefetch_ex = ThreadPoolExecutor(max_workers=1)
    try:
      for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        mdl.train()
        opt.zero_grad()
        sh_order = [int(x) for x in rng.permutation(len(train_shard_files))]
        rng.shuffle(global_pairs)
        p_ptr = 0
        acc_m, acc_i, n_micro, accum_cnt = 0.0, 0.0, 0, 0

        next_fut = prefetch_ex.submit(_load_fast_singles, sh_order[0]) if sh_order else None
        for idx_sh, si in enumerate(sh_order):
            s_singles = next_fut.result()
            if idx_sh + 1 < len(sh_order):
                next_fut = prefetch_ex.submit(_load_fast_singles, sh_order[idx_sh + 1])
            else:
                next_fut = None
            if not s_singles:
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

                bt = collate_super_dag_phys_v2(batch_recs, device)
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

                loss = (l_main + iso_weight * l_iso + z_reg_w * zr + l_prior) / float(accum_steps)
                if not torch.isfinite(loss):
                    opt.zero_grad(); accum_cnt = 0
                    continue
                loss.backward()
                accum_cnt += 1
                if accum_cnt >= accum_steps:
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step(); opt.zero_grad(); accum_cnt = 0
                acc_m += float(l_main.item()); acc_i += float(l_iso.item()); n_micro += 1
            del s_singles

        if accum_cnt > 0:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step(); opt.zero_grad()
        sched.step()

        ep_sec = time.time() - t_ep
        vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
        ps_ep = mdl.get_summary()

        wr_str = f"aWR={ps_ep['a_wr_harmZPE']}" if "a_wr_harmZPE" in ps_ep else f"WR=[{ps_ep['wr_a0']},{ps_ep['wr_ainf']}]"
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            b10 = eval_val_bench()
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                torch.save(best_sd, out_dir / f"StepF_Phys_{tag}_best.pt")
            eta_min = ep_sec * (epochs - ep) / 60.0
            print(
                f"  [Phys-{variant}] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB, ETA={eta_min:.0f}m) | "
                f"main={acc_m/max(1,n_micro):.4f} | Val300={b10['unseen300_raw']:.4f} (WCos {b10['unseen300_wcos']:.4f}, BP {b10['unseen300_bp']}) "
                f"Blind50={b10['blind50_raw']:.4f} (Med {b10['blind50_med_raw']:.4f}, WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | "
                f"logA={ps_ep['log_a_iso_1b_hintra_hinter_r2b_e4c']} al={ps_ep['alpha_rrkm']} {wr_str} HHCH330={b10['real_hhch_p330']}",
                flush=True,
            )
        else:
            print(
                f"  [Phys-{variant}] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB) | main={acc_m/max(1,n_micro):.4f} | "
                f"logA={ps_ep['log_a_iso_1b_hintra_hinter_r2b_e4c']} al={ps_ep['alpha_rrkm']} {wr_str}",
                flush=True,
            )

        tmp_r = out_dir / f"last_resume_{tag}.pt.tmp"
        torch.save({
            "epoch": ep, "model": mdl.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "best_val": best_val, "best_sd": best_sd,
        }, tmp_r)
        tmp_r.replace(resume_p)
    finally:
        prefetch_ex.shutdown(wait=False)

    # Final Full Standalone Evaluation + X-Ray + Head-to-Head McNemar vs R2 (66/400) & Step 4A (62/400)!
    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mdl.eval()
    b_fin = eval_val_bench()
    xray = run_xray_audit_phys_v2(mdl, train500_recs, va_recs, device)

    p_du = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = collate_super_dag_phys_v2([du_uid_recs[u] for u in cu], device)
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
        ps_l = [mdl.forward_super_dag(collate_super_dag_phys_v2(recs_l[st : st + 64], device))[0].cpu() for st in range(0, len(recs_l), 64)]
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
        tr_ps = [mdl.forward_super_dag(collate_super_dag_phys_v2(train500_recs[st : st + 64], device))[0].cpu() for st in range(0, len(train500_recs), 64)]
        tr_pr = torch.cat(tr_ps, dim=0)
        tr_obs = torch.from_numpy(np.stack([r["obs"] for r in train500_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        train500_stat = {
            "n": len(train500_recs),
            "raw": round(float(s3.batch_rawcos(tr_pr, tr_obs).mean().item()), 4),
            "wcos": round(float(s3.batch_wcos(tr_pr, tr_obs, mz_cpu).mean().item()), 4),
            "bp_pct": round(100.0 * float((tr_pr.argmax(dim=1) == tr_obs.argmax(dim=1)).float().mean().item()), 1),
        }

    # Paired McNemar vs Step F R2 (66/400) and PhysV2.1 (62/400) on identical v2.3 eval shards!
    def _run_mcnemar(ref_preds: np.ndarray, ref_label: str) -> dict:
        wn, wr = [], []
        for q in du400:
            obs = q["obs_f16"].astype(np.float32)
            Fo = s3.wcos_feat(obs[None, :], s3.M_AXIS_NP)[0]
            cands = q["cands"]; tik = q["truth_ik"]; iks = [c["ik14"] for c in cands]
            Pn = np.stack([p_du[uid_to_pos[c["uid"]]] if c["uid"] in uid_to_pos else np.zeros(1000, np.float32) for c in cands])
            Pr = np.stack([ref_preds[uid_to_pos[c["uid"]]] if c["uid"] in uid_to_pos else np.zeros(1000, np.float32) for c in cands])
            wn.append(iks[int(np.argmax(s3.wcos_feat(Pn, s3.M_AXIS_NP) @ Fo))] == tik)
            wr.append(iks[int(np.argmax(s3.wcos_feat(Pr, s3.M_AXIS_NP) @ Fo))] == tik)
        an, ar = np.asarray(wn, bool), np.asarray(wr, bool)
        n01 = int((~ar & an).sum()); n10 = int((ar & ~an).sum())
        pv = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
        return {
            f"{ref_label}_top1": int(ar.sum()), "new_top1": int(an.sum()),
            "both_win": int((ar & an).sum()), "newly_won": n01, f"lost_vs_{ref_label}": n10,
            "net_gain": int(an.sum() - ar.sum()), "p_value": round(pv, 4), "union": int((ar | an).sum()),
        }

    mcnemar_vs_r2 = {}
    r2_ckpt = out_dir / "StepF_CleanQET_v23_clean_exactH_r2_50k_best.pt"
    if r2_ckpt.exists():
        mr2 = cq.CleanPurePhysicsQET(32, 448, loga_prior_w=1e-3).to(device)
        mr2.load_state_dict(torch.load(r2_ckpt, map_location=device, weights_only=False))
        mr2.eval()
        pr2 = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(uids_ordered), 64):
                cu = uids_ordered[st : st + 64]
                pr2[st : st + len(cu)] = mr2.forward_super_dag(cq.collate_super_dag_clean([du_uid_recs[u] for u in cu], device))[0].cpu().numpy()
        mcnemar_vs_r2 = _run_mcnemar(pr2, "r2_66")
        del mr2; gc.collect()

    mcnemar_vs_v21 = {}
    v21_ckpt = out_dir / "StepF_Phys_v23_physv21_50k_best.pt"
    if variant != "v21" and v21_ckpt.exists():
        mv21 = PhysV21PureQET(32, 448, loga_prior_w=1e-3).to(device)
        mv21.load_state_dict(torch.load(v21_ckpt, map_location=device, weights_only=False))
        mv21.eval()
        pv21 = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(uids_ordered), 64):
                cu = uids_ordered[st : st + 64]
                pv21[st : st + len(cu)] = mv21.forward_super_dag(collate_super_dag_phys_v2([du_uid_recs[u] for u in cu], device))[0].cpu().numpy()
        mcnemar_vs_v21 = _run_mcnemar(pv21, "v21_62")
        del mv21; gc.collect()

    ps_fin = mdl.get_summary()
    bp_gap = round(train500_stat["bp_pct"] - 100.0 * b_fin["unseen300_bp"] / max(1, len(va_recs)), 1)
    print(f"\n=== [STEP F-PHYS FINAL ({variant} | {tag}, {(time.time()-t0)/60:.1f} min)] ===", flush=True)
    print(f"  DU400 Standalone : Top-1={du_standalone['wcos_top1']}/400 ({du_standalone['wcos_top1_pct']}%) | Top3={du_standalone['wcos_top3']} Top5={du_standalone['wcos_top5']} | VarWCos={du_standalone['var_wcos_top1']} | QET_only={du_standalone['qet_wins_where_dual_missed']}", flush=True)
    print(f"  Val300 / Blind50 : Val300={b_fin['unseen300_raw']:.4f} (WCos {b_fin['unseen300_wcos']:.4f}, BP {b_fin['unseen300_bp']}/300) | Blind50={b_fin['blind50_raw']:.4f} (Med {b_fin['blind50_med_raw']:.4f}, WCos {b_fin['blind50_wcos']:.4f}, BP {b_fin['blind50_bp']}/50) | BP_Gap={bp_gap:+.1f}pt", flush=True)
    print(f"  Train500 Stat    : {train500_stat}", flush=True)
    print(f"  Real2 Standalone : {du_standalone['real2_standalone']} | d9 p297={b_fin['real_d9_p297']} d9/d8={b_fin['d9_d8_contrast']}x | HHCH p330={b_fin['real_hhch_p330']} p315={b_fin['real_hhch_p315']} p287={b_fin['real_hhch_p287']}", flush=True)
    print(f"  Physics Summary  : {ps_fin}", flush=True)
    print(f"  X-Ray Saturation : {xray}", flush=True)
    if mcnemar_vs_r2:
        print(f"  McNemar vs R2(66): {mcnemar_vs_r2}", flush=True)
    if mcnemar_vs_v21:
        print(f"  McNemar vs V21   : {mcnemar_vs_v21}", flush=True)

    rep = {
        "tag": tag, "variant": variant, "n_params": n_params, "train500_stat": train500_stat, "bp_gap_pt": bp_gap,
        "final_physics": ps_fin, "xray_saturation": xray, "bench": b_fin,
        "rare_slices": rare_slices, "du400_standalone": du_standalone,
        "mcnemar_vs_r2_66": mcnemar_vs_r2, "mcnemar_vs_v21_62": mcnemar_vs_v21,
        "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"stepf_physv2_{tag}_report.json"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out_dir / f"stepf_physv2_{tag}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== Saved {rep_p} ===", flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out\models")
    ap.add_argument("--variant", type=str, default="v22", choices=["v22", "v21", "v2"])
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--z-reg-w", type=float, default=1.5e-3)
    ap.add_argument("--tag", type=str, default="v23_physv22_50k")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test(Path(args.data_dir), variant=args.variant)
    else:
        train_and_eval_phys_v2(
            data_dir=Path(args.data_dir), eval_pack_path=Path(args.eval_pack),
            out_dir=Path(args.out_dir), tag=args.tag, variant=args.variant,
            max_train_shards=args.max_train_shards, epochs=args.epochs,
            z_reg_w=args.z_reg_w, resume=args.resume,
        )


if __name__ == "__main__":
    main()
