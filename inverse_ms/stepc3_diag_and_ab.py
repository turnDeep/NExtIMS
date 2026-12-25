r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Step C-3 Diagnostic + A/B Ablation:
  Step 1 (`--mode diag`, ~30s, ZERO training):
    1. Label-free `v3.1`-style variance-weighted re-scoring (Var-WCos & Var-Cauchy across EPS_GRID)
    2. Exact 4-band additive WCos decomposition of all different-formula losses (`low`, `mid`, `high_loss`, `mol_iso_above`)
    3. `Real_d9_THCO` (C23H32O3 isomers) & `Real_HHCH` diagnostic peak DAG coverage & intensity-range table
  Step 2 (`--mode arm_a` / `arm_b` / `all`, ~9-12 min on L4):
    - Identical init from `StepB_10k_Base.pt` (`Phase25_10k_2hopEtheta_RingTS.pt`), identical seed & `PairBatchSampler`
    - Arm A: `res_l2 = 0.003` (`|delta_Ea| <= 0.50 eV`), `delta_logA = OFF`, `0.75 WCos + 0.25 RawCos + Isomer-Diff`
    - Arm B: Arm A + bounded `|delta_logA| <= 0.80` (`log10` units, `loga_l2 = 0.01`)
    - Optional `--include-a0`: `res_l2 = 0.003` with old 50:50 + margin loss
    - Full 6 mandatory metrics + Zero-Residual Degradation on DU400 + residual saturation stats -> `stepc3_ab_report.json`!
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

EPS_GRID = (1e-5, 1e-4, 1e-3, 1e-2)
M_AXIS_NP = np.arange(1, 1001, dtype=np.float32)  # 1-indexed m/z bins: idx = mz - 1


# ======================================================================================
# 1. STEP 1 DIAGNOSTIC FUNCTIONS (VARIANCE-WEIGHTED, 4-BAND DIFF-FORMULA, ISOMER PEAKS)
# ======================================================================================

def zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-6 else 1.0)


def wcos_feat(spec: np.ndarray, m_axis: np.ndarray = M_AXIS_NP,
              m_exp: float = 0.5, i_exp: float = 0.5, eps: float = 1e-8) -> np.ndarray:
    s = np.clip(spec, 0.0, None)
    f = (m_axis ** m_exp) * np.power(s + eps, i_exp)
    # Zero out truly zero bins so +eps doesn't create floor noise in zero-mass bins
    f = np.where(s > 0.0, f, 0.0)
    nrm = np.linalg.norm(f, axis=-1, keepdims=True)
    return f / np.maximum(nrm, eps)


def score_pool_variance_weighted(
    P_raw: np.ndarray,
    o_raw: np.ndarray,
    m_axis: np.ndarray = M_AXIS_NP,
    eps_var: float = 1e-3,
    cauchy_sigma: float = 0.05,
) -> dict:
    P_l1 = P_raw / np.maximum(P_raw.sum(axis=1, keepdims=True), 1e-8)
    o_l1 = o_raw / max(float(o_raw.sum()), 1e-8)

    V_m = P_l1.var(axis=0, ddof=0)
    w_m = V_m / (V_m + eps_var)
    sw = np.sqrt(w_m)

    F_p = wcos_feat(P_raw, m_axis)
    F_o = wcos_feat(o_raw[None, :], m_axis)[0]
    s_wcos = F_p @ F_o

    F_pw = F_p * sw[None, :]
    F_pw /= np.maximum(np.linalg.norm(F_pw, axis=1, keepdims=True), 1e-8)
    F_ow = F_o * sw
    F_ow /= max(float(np.linalg.norm(F_ow)), 1e-8)
    s_var_wcos = F_pw @ F_ow

    diff = (P_l1 - o_l1[None, :]) / cauchy_sigma
    s_var_cauchy = -(w_m[None, :] * np.log1p(diff * diff)).sum(axis=1)

    active = P_l1.sum(axis=0) > 1e-4
    mean_var_V = float(V_m[active].mean()) if active.any() else 0.0
    if P_raw.shape[0] >= 2:
        sim_mat = F_p @ F_p.T
        iu = np.triu_indices(P_raw.shape[0], k=1)
        mean_pair_cos_dist = float((1.0 - sim_mat[iu]).mean())
        top2 = np.sort(s_wcos)[-2:]
        top12_margin = float(top2[1] - top2[0])
    else:
        mean_pair_cos_dist, top12_margin = 0.0, 0.0

    return {
        "s_wcos": s_wcos,
        "s_var_wcos": s_var_wcos,
        "s_var_cauchy": s_var_cauchy,
        "mean_var_V": mean_var_V,
        "mean_pair_cos_dist": mean_pair_cos_dist,
        "top12_margin": top12_margin,
    }


def diagnose_diff_formula_losses(pools_out: list, m_axis: np.ndarray = M_AXIS_NP) -> dict:
    rows = []
    for r in pools_out:
        if not r["in_pool"]:
            continue
        ti, wi = r["true_idx"], r["win_idx"]
        if ti == wi or r["formulas"][ti] == r["formulas"][wi]:
            continue

        M_t = float(r["mol_wts"][ti])
        M_w = float(r["mol_wts"][wi])
        o_raw = np.clip(r["o_raw"], 0.0, None)
        o_bp = o_raw / max(float(o_raw.max()), 1e-8)
        p_t_bp = r["P_raw"][ti] / max(float(r["P_raw"][ti].max()), 1e-8)
        p_w_bp = r["P_raw"][wi] / max(float(r["P_raw"][wi].max()), 1e-8)

        F_t = wcos_feat(r["P_raw"][ti : ti + 1], m_axis)[0]
        F_w = wcos_feat(r["P_raw"][wi : wi + 1], m_axis)[0]
        F_o = wcos_feat(o_raw[None, :], m_axis)[0]
        contrib = (F_w - F_t) * F_o

        b_low = m_axis < 0.45 * M_t
        b_mid = (m_axis >= 0.45 * M_t) & (m_axis < 0.85 * M_t)
        b_high = (m_axis >= 0.85 * M_t) & (m_axis < M_t - 0.5)
        b_mol = m_axis >= (M_t - 0.5)

        idx_mt = int(np.argmin(np.abs(m_axis - round(M_t))))
        idx_m1 = min(idx_mt + 1, len(m_axis) - 1)
        idx_m2 = min(idx_mt + 2, len(m_axis) - 1)

        o_sum = max(float(o_raw.sum()), 1e-8)
        t_bins = [m - 1 for m in r["dag_mz_sets"][ti] if 1 <= m <= 1000]
        w_bins = [m - 1 for m in r["dag_mz_sets"][wi] if 1 <= m <= 1000]
        tic_t = float(o_raw[t_bins].sum() / o_sum) if t_bins else 0.0
        tic_w = float(o_raw[w_bins].sum() / o_sum) if w_bins else 0.0

        rows.append({
            "dM": M_w - M_t,
            "is_heavier_win": int(M_w > M_t + 0.5),
            "obs_M_true_bp": float(o_bp[idx_mt]),
            "true_M_err": float(abs(p_t_bp[idx_mt] - o_bp[idx_mt])),
            "win_M_err": float(abs(p_w_bp[idx_mt] - o_bp[idx_mt])),
            "true_iso_err": float(abs(p_t_bp[idx_m1] - o_bp[idx_m1]) + abs(p_t_bp[idx_m2] - o_bp[idx_m2])),
            "win_iso_err": float(abs(p_w_bp[idx_m1] - o_bp[idx_m1]) + abs(p_w_bp[idx_m2] - o_bp[idx_m2])),
            "tic_gap_w_minus_t": float(tic_w - tic_t),
            "wcos_gap_low": float(contrib[b_low].sum()),
            "wcos_gap_mid": float(contrib[b_mid].sum()),
            "wcos_gap_high": float(contrib[b_high].sum()),
            "wcos_gap_mol_iso": float(contrib[b_mol].sum()),
            "wcos_gap_total": float(contrib.sum()),
        })

    if not rows:
        return {"n": 0}
    keys = list(rows[0].keys())
    return {
        "n": len(rows),
        "heavier_win_rate": round(float(np.mean([x["is_heavier_win"] for x in rows])), 4),
        "mean": {k: round(float(np.mean([x[k] for x in rows])), 4) for k in keys},
        "median": {k: round(float(np.median([x[k] for x in rows])), 4) for k in keys},
        "obs_M_near_zero_rate": round(float(np.mean([x["obs_M_true_bp"] < 0.05 for x in rows])), 4),
        "true_M_overpred_win_better_rate": round(float(np.mean([x["true_M_err"] > x["win_M_err"] + 0.05 for x in rows])), 4),
        "tic_win_higher_rate": round(float(np.mean([x["tic_gap_w_minus_t"] > 0.05 for x in rows])), 4),
    }


def diagnose_isomer_peaks(
    P_raw: np.ndarray, o_raw: np.ndarray, formulas: list,
    true_idx: int, dag_mz_sets: list, m_axis: np.ndarray = M_AXIS_NP,
    must_mz=(356, 314, 297, 296, 281, 231, 193, 57, 43), top_n: int = 10,
) -> list:
    target_f = formulas[true_idx]
    iso_idxs = [i for i, f in enumerate(formulas) if f == target_f]
    decoy_idxs = [i for i in iso_idxs if i != true_idx]

    o_bp = 100.0 * o_raw / max(float(o_raw.max()), 1e-8)
    P_bp = 100.0 * P_raw / np.maximum(P_raw.max(axis=1, keepdims=True), 1e-8)

    top_obs_mz = [int(round(m_axis[i])) for i in np.argsort(-o_bp)[:top_n]]
    probe_mz = sorted(set(must_mz) | set(top_obs_mz), reverse=True)

    table = []
    for mz in probe_mz:
        bi = int(np.argmin(np.abs(m_axis - mz)))
        obs_v = float(o_bp[bi])
        in_true = mz in dag_mz_sets[true_idx]
        dec_hits = sum(mz in dag_mz_sets[j] for j in decoy_idxs)
        dec_rate = dec_hits / max(len(decoy_idxs), 1)

        p_t = float(P_bp[true_idx, bi])
        p_d = P_bp[decoy_idxs, bi] if decoy_idxs else np.zeros(1)
        d_mean, d_std = float(p_d.mean()), float(p_d.std())

        if obs_v >= 5.0 and not in_true:
            status = "DAG_MISSING_TRUE"
        elif obs_v >= 5.0 and dec_rate <= 0.35 and p_t < 5.0:
            status = "UNIQUE_SUPPRESSED"
        elif obs_v >= 5.0 and dec_rate <= 0.35 and p_t >= 5.0:
            status = "UNIQUE_EXPRESSED"
        elif obs_v >= 5.0 and dec_rate > 0.35 and p_t < 5.0:
            status = "SHARED_CRUSHED"
        elif obs_v < 2.0 and (p_t >= 10.0 or d_mean >= 10.0):
            status = "OVERPRED_FALSE_POS"
        else:
            status = "OTHER"

        table.append({
            "mz": mz, "obs": round(obs_v, 1), "in_true_dag": in_true,
            "decoy_dag_rate": f"{dec_hits}/{len(decoy_idxs)}",
            "pred_true": round(p_t, 1), "decoy_mean": round(d_mean, 1),
            "decoy_range": [round(float(p_d.min()), 1), round(float(p_d.max()), 1)],
            "decoy_std": round(d_std, 1), "delta_t_minus_d": round(p_t - d_mean, 1),
            "status": status,
        })
    return table


# ======================================================================================
# 2. STEP 2 MODEL (BOUNDED dEa + OPTIONAL BOUNDED dlogA IN LOG10 UNITS) & LOSS
# ======================================================================================

class BoundedResidualHeads(nn.Module):
    """Zero-initialized local 2-hop residual heads for dEa (±0.5 eV) and optional dlogA (±0.8 log10)."""

    def __init__(self, rc_dim: int = 448, scalar_dim: int = 23, proj_dim: int = 32, hidden: int = 48,
                 ea_bound: float = 0.50, loga_bound: float = 0.80, enable_loga: bool = False):
        super().__init__()
        self.ea_bound = ea_bound
        self.loga_bound = loga_bound
        self.enable_loga = enable_loga
        self.disable_residual = False

        self.rc_proj = nn.Sequential(
            nn.LayerNorm(rc_dim),
            nn.Linear(rc_dim, proj_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        in_d = scalar_dim + proj_dim
        self.net_e = nn.Sequential(nn.LayerNorm(in_d), nn.Linear(in_d, hidden), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net_e[-1].weight)
        nn.init.zeros_(self.net_e[-1].bias)

        if enable_loga:
            self.net_a = nn.Sequential(nn.LayerNorm(in_d), nn.Linear(in_d, hidden), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden, 1))
            nn.init.zeros_(self.net_a[-1].weight)
            nn.init.zeros_(self.net_a[-1].bias)
        else:
            self.net_a = None

    def forward(self, floc: torch.Tensor, rc_emb: torch.Tensor):
        if self.disable_residual:
            z = torch.zeros(floc.size(0), device=floc.device, dtype=floc.dtype)
            return z, z
        h = torch.cat([floc, self.rc_proj(rc_emb)], dim=-1)
        d_ea = self.ea_bound * torch.tanh(self.net_e(h).squeeze(-1))
        if self.net_a is not None:
            d_loga = self.loga_bound * torch.tanh(self.net_a(h).squeeze(-1))
        else:
            d_loga = torch.zeros_like(d_ea)
        return d_ea, d_loga

    def reg_loss(self, d_ea: torch.Tensor, d_loga: torch.Tensor, res_l2: float = 0.003, loga_l2: float = 0.01) -> torch.Tensor:
        loss = res_l2 * (d_ea * d_ea).mean()
        if self.enable_loga:
            loss = loss + loga_l2 * (d_loga * d_loga).mean()
        return loss


class Phase3ABMasterEq(nn.Module):
    """Wraps Step B RingAwarePhase25MasterEq + BoundedResidualHeads (dEa & optional dlogA in log10 units)."""

    def __init__(self, base_model: nn.Module, rc_dim: int = 448, ea_bound: float = 0.50,
                 loga_bound: float = 0.80, enable_loga: bool = False):
        super().__init__()
        self.base = base_model
        self.res_heads = BoundedResidualHeads(
            rc_dim=rc_dim, scalar_dim=23, proj_dim=32, hidden=48,
            ea_bound=ea_bound, loga_bound=loga_bound, enable_loga=enable_loga,
        )

    def forward_super_dag(self, bt: dict, return_res_tensors: bool = False):
        m = self.base
        B, N_tot, G = bt["B"], bt["N_tot"], m.n_grid
        device = m.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * m.u_grid.unsqueeze(0)

        c0 = F.softplus(m.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(m.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(m.raw_gamma_sz)
        mu_e = torch.minimum((c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5), 0.60 * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(m.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.5 * torch.sigmoid(m.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        w_low = (0.45 * torch.sigmoid(m.raw_w_low) * sz_atten).clamp(0.0, 0.50).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(m.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
        iso_pen = F.softplus(m.raw_iso_pen).clamp(0.15, 2.0)
        d0_de_eff = bt["d0_de"].clone()
        if d0_de_eff.shape[1] > 1:
            d0_de_eff[:, 1:] = d0_de_eff[:, 1:] + iso_pen
        logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
        logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
        w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
        pop_d0 = w_d0 * p_e.unsqueeze(1)
        valid_d0 = bt["d0_mask"] > 0.5
        pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

        alpha = 0.12 + 0.43 * torch.sigmoid(m.raw_alpha_rrkm)
        a_wr = 0.02 + 0.12 * torch.sigmoid(m.raw_a_wr)
        gamma_ker = torch.sigmoid(m.raw_gamma_ker)
        de_off = m.de_shift.clamp(-0.3, 0.8)
        k_tof = m.log_k_tof_fixed

        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        dea_list, dloga_list = [], []

        for eb in bt["edges_by_depth"]:
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + de_off
            dof_frac, floc = eb["dof_frac"], eb["floc"]
            src_dof = bt["dof"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]

            fts = torch.cat([floc, m.rc_proj(eb["rc_emb"])], dim=-1)
            lo, hi = m.rc_lo[rcls], m.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(m.eint_logit[pidx, rcls])
            z_eint = m.ts_eint_mlp(fts).squeeze(-1)
            z_ent = m.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea_phys = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid))
            log_a_phys = m.log_a[pidx] + 1.0 * torch.tanh(z_ent)

            d_ea, d_loga = self.res_heads(floc, eb["rc_emb"])
            dea_list.append(d_ea); dloga_list.append(d_loga)
            ea = (ea_phys + d_ea).clamp(min=0.05)
            log_a_e = log_a_phys + d_loga  # Both in log10 units!

            e_z = 0.05 * src_dof
            a_ez = (a_wr * e_z).unsqueeze(1)
            excess = F.softplus((eg_e - ea.unsqueeze(1)) * 4.0) / 4.0
            thr_gate = torch.log10(torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.25).clamp(min=1e-6))
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - eg_e) + thr_gate
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg_e + a_ez + 1e-4))
            s_eff = alpha * (src_dof - 1.0).clamp(min=1.0).unsqueeze(1)
            logk = log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

            log_rel = (logk - k_tof).clamp(-12.0, 12.0)
            k_rel = torch.pow(10.0, log_rel)
            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)
            denom = 1.0 + k_tot_lin
            flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))

            has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
            survived = survived + pop * (1.0 / denom) * has_out
            pop = pop * (1.0 - has_out)

            rev_b = F.relu(ea - F.relu(de))
            e_avail = F.relu(eg_e - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
            e_new = dof_frac.unsqueeze(1) * e_avail
            u_new = (e_new / emax_e.unsqueeze(1)).clamp(0.02, 1.0 - 1e-5)
            pos = ((u_new - 0.02) / m.du_grid).clamp(0.0, float(G - 1) - 1e-5)
            g_lo = pos.long()
            g_hi = (g_lo + 1).clamp(max=G - 1)
            w_hi = pos - g_lo.float()
            w_lo = 1.0 - w_hi

            flat = pop.reshape(-1).clone()
            base = (dst.unsqueeze(1) * G).expand_as(g_lo)
            flat.index_add_(0, (base + g_lo).reshape(-1), (flux_e * w_lo).reshape(-1))
            flat.index_add_(0, (base + g_hi).reshape(-1), (flux_e * w_hi).reshape(-1))
            pop = flat.view(N_tot, G)

        final_node_int = (survived + pop).sum(dim=1)
        spec_flat = torch.zeros((B * 1000,), device=device, dtype=torch.float32)
        spec_flat.index_add_(0, bt["iso_flat"], final_node_int[bt["iso_n"]] * bt["iso_w"])
        spec = spec_flat.view(B, 1000)
        spec = spec / spec.max(dim=1, keepdim=True).values.clamp(min=1e-6)

        d_ea_all = torch.cat(dea_list) if dea_list else torch.zeros(1, device=device)
        d_loga_all = torch.cat(dloga_list) if dloga_list else torch.zeros(1, device=device)
        if return_res_tensors:
            return spec, z_reg, d_ea_all, d_loga_all
        return spec, z_reg


def batch_wcos(P: torch.Tensor, O: torch.Tensor, m_axis: torch.Tensor) -> torch.Tensor:
    Fp = m_axis.sqrt() * (P.clamp_min(0.0) + 1e-8).sqrt()
    Fo = m_axis.sqrt() * (O.clamp_min(0.0) + 1e-8).sqrt()
    return (F.normalize(Fp, dim=-1, eps=1e-8) * F.normalize(Fo, dim=-1, eps=1e-8)).sum(dim=-1)


def batch_rawcos(P: torch.Tensor, O: torch.Tensor) -> torch.Tensor:
    return (F.normalize(P.clamp_min(0.0), dim=-1, eps=1e-8) * F.normalize(O.clamp_min(0.0), dim=-1, eps=1e-8)).sum(dim=-1)


def compute_step2_loss(
    P_all: torch.Tensor, O_all: torch.Tensor, m_axis: torch.Tensor,
    n_pairs: int, d_ea: torch.Tensor, d_loga: torch.Tensor, z_reg: torch.Tensor,
    res_heads: BoundedResidualHeads, res_l2: float, loga_l2: float,
    iso_weight: float, diff_gamma: float, margin: float, use_old_loss: bool = False,
):
    l_wcos = (1.0 - batch_wcos(P_all, O_all, m_axis)).mean()
    l_raw = (1.0 - batch_rawcos(P_all, O_all)).mean()
    loss_main = (0.50 * l_wcos + 0.50 * l_raw) if use_old_loss else (0.75 * l_wcos + 0.25 * l_raw)

    if n_pairs > 0 and iso_weight > 0.0:
        P_a, P_b = P_all[0 : 2 * n_pairs : 2], P_all[1 : 2 * n_pairs : 2]
        O_a, O_b = O_all[0 : 2 * n_pairs : 2], O_all[1 : 2 * n_pairs : 2]

        pos_a = batch_wcos(P_a, O_a, m_axis)
        neg_a = batch_wcos(P_a, O_b, m_axis)
        pos_b = batch_wcos(P_b, O_b, m_axis)
        neg_b = batch_wcos(P_b, O_a, m_axis)
        l_margin = 0.5 * (F.relu(margin - (pos_a - neg_a)).mean() + F.relu(margin - (pos_b - neg_b)).mean())

        if use_old_loss:
            loss_iso = l_margin
        else:
            p_an = (P_a.clamp_min(0.0) / (P_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
            p_bn = (P_b.clamp_min(0.0) / (P_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
            o_an = (O_a.clamp_min(0.0) / (O_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
            o_bn = (O_b.clamp_min(0.0) / (O_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()

            dp = p_an - p_bn
            do = o_an - o_bn
            w_diff = (do.abs() + 1e-8).pow(diff_gamma) * (m_axis[None, :] >= 29.0).float()
            w_diff = w_diff / (w_diff.sum(dim=-1, keepdim=True) + 1e-8)

            l_diff_l1 = (w_diff * F.smooth_l1_loss(dp, do, beta=0.05, reduction="none")).sum(dim=-1).mean()
            sw_d = w_diff.sqrt()
            l_diff_cos = (1.0 - (F.normalize(dp * sw_d, dim=-1, eps=1e-8) * F.normalize(do * sw_d, dim=-1, eps=1e-8)).sum(dim=-1)).mean()
            loss_iso = 0.35 * l_diff_l1 + 0.15 * l_diff_cos + 0.50 * l_margin
    else:
        loss_iso = torch.zeros_like(loss_main)

    loss_reg = res_heads.reg_loss(d_ea, d_loga, res_l2=res_l2, loga_l2=loga_l2) + 1e-3 * z_reg
    loss_total = loss_main + iso_weight * loss_iso + loss_reg
    return loss_total, {
        "main": float(loss_main.detach()), "iso": float(loss_iso.detach()),
        "reg": float(loss_reg.detach()), "reg_ratio": float((loss_reg / (loss_main + 1e-8)).detach()),
        "mean_abs_dea": float(d_ea.abs().mean().detach()),
        "mean_abs_dloga": float(d_loga.abs().mean().detach()),
    }


class PairBatchSampler:
    """Packs `pairs_per_batch` complete (A, B) isomer pairs at the front of each mini-batch."""

    def __init__(self, train_pairs: list, singleton_idxs: list, pairs_per_batch: int = 8, batch_size: int = 64, seed: int = 42):
        self.train_pairs = list(train_pairs)
        self.singleton_idxs = list(singleton_idxs)
        self.pairs_per_batch = pairs_per_batch
        self.n_single = max(1, batch_size - 2 * pairs_per_batch)
        self.rng = random.Random(seed)

    def make_epoch_batches(self) -> List[List[int]]:
        pairs = self.train_pairs[:]
        singles = self.singleton_idxs[:]
        self.rng.shuffle(pairs)
        self.rng.shuffle(singles)
        n_batches = max(1, (len(singles) + self.n_single - 1) // self.n_single)
        p_ptr = 0
        batches = []
        for b in range(n_batches):
            batch = []
            for _ in range(self.pairs_per_batch):
                if p_ptr >= len(pairs):
                    self.rng.shuffle(pairs)
                    p_ptr = 0
                a, c = pairs[p_ptr]
                batch.extend([a, c])
                p_ptr += 1
            s0 = b * self.n_single
            batch.extend(singles[s0 : s0 + self.n_single])
            batches.append(batch)
        return batches


# ======================================================================================
# 3. UNIFIED EVALUATION ENGINE (STEP 1 + ALL 6 MANDATORY STEP 2 METRICS)
# ======================================================================================

@torch.no_grad()
def predict_uid_spectra(mdl, uids_ordered: list, uid_recs: dict, fast_mod, device: torch.device, disable_res: bool = False):
    mdl.eval()
    if hasattr(mdl, "res_heads"):
        mdl.res_heads.disable_residual = disable_res
    out = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    dea_all, dloga_all = [], []
    for st in range(0, len(uids_ordered), 128):
        chunk_u = uids_ordered[st : st + 128]
        bt = fast_mod.collate_super_dag([uid_recs[u] for u in chunk_u], device)
        if hasattr(mdl, "res_heads"):
            pr, _, dea, dloga = mdl.forward_super_dag(bt, return_res_tensors=True)
            dea_all.append(dea.cpu().numpy()); dloga_all.append(dloga.cpu().numpy())
        else:
            pr, _, _, rv = mdl.forward_super_dag(bt, disable_residual=disable_res, return_res_vals=True)
            dea_all.append(rv); dloga_all.append(np.zeros_like(rv))
        out[st : st + len(chunk_u)] = pr.cpu().numpy()
    if hasattr(mdl, "res_heads"):
        mdl.res_heads.disable_residual = False
    return out, np.concatenate(dea_all), np.concatenate(dloga_all)


def eval_du400_all_metrics(
    all_preds: np.ndarray, dea_np: np.ndarray, dloga_np: np.ndarray,
    du400: list, real2: list, uid_to_pos: dict, uid_masses: dict, uid_m0: dict,
    fixed_var_eps: float = 1e-3, run_eps_grid: bool = False, run_diff_diag: bool = False,
) -> dict:
    wcos_top1, wcos_top3, wcos_top5 = 0, 0, 0
    var_wcos_top1, var_cauchy_top1 = 0, 0
    eq_blend_top1 = 0
    qet_wins_dual_miss, dual_wins_qet_miss = 0, 0
    diff_form_losses, same_form_losses = 0, 0
    spearmans, mean_vars, mean_cdists, top12_margins = [], [], [], []
    pools_out = []

    eps_grid_hits = {str(e): {"var_wcos": 0, "var_cauchy": 0} for e in EPS_GRID} if run_eps_grid else {}

    for r in du400:
        obs = r["obs_f16"].astype(np.float32)
        cands = r["cands"]
        K = len(cands)
        P_raw = np.zeros((K, 1000), dtype=np.float32)
        for ci, c in enumerate(cands):
            if c["uid"] in uid_to_pos:
                P_raw[ci] = all_preds[uid_to_pos[c["uid"]]]

        res = score_pool_variance_weighted(P_raw, obs, M_AXIS_NP, eps_var=fixed_var_eps)
        s_wc = res["s_wcos"]
        s_vw = res["s_var_wcos"]
        s_vc = res["s_var_cauchy"]
        s_dw = np.array([c["dual_wcos"] for c in cands], dtype=np.float32)

        tik = r["truth_ik"]
        iks = [c["ik14"] for c in cands]
        t_idxs = [i for i, ik in enumerate(iks) if ik == tik]
        in_pool = len(t_idxs) > 0
        ti = t_idxs[0] if in_pool else -1

        wi = int(np.argmax(s_wc))
        ord_wc = np.argsort(-s_wc)
        i_vw = int(np.argmax(s_vw))
        i_vc = int(np.argmax(s_vc))
        i_dw = int(np.argmax(s_dw))
        i_eq = int(np.argmax(0.5 * zscore(s_dw) + 0.5 * zscore(s_wc)))

        if iks[wi] == tik: wcos_top1 += 1
        if any(iks[j] == tik for j in ord_wc[:3]): wcos_top3 += 1
        if any(iks[j] == tik for j in ord_wc[:5]): wcos_top5 += 1
        if iks[i_vw] == tik: var_wcos_top1 += 1
        if iks[i_vc] == tik: var_cauchy_top1 += 1
        if iks[i_eq] == tik: eq_blend_top1 += 1

        q_ok, d_ok = (iks[wi] == tik), (iks[i_dw] == tik)
        if q_ok and not d_ok: qet_wins_dual_miss += 1
        if d_ok and not q_ok: dual_wins_qet_miss += 1

        if in_pool and not q_ok:
            if cands[wi]["formula"] == cands[ti]["formula"]:
                same_form_losses += 1
            else:
                diff_form_losses += 1

        rho = spearmanr(s_wc, s_dw).statistic
        if np.isfinite(rho): spearmans.append(float(rho))
        mean_vars.append(res["mean_var_V"])
        mean_cdists.append(res["mean_pair_cos_dist"])
        top12_margins.append(res["top12_margin"])

        if run_eps_grid:
            for e in EPS_GRID:
                re_g = score_pool_variance_weighted(P_raw, obs, M_AXIS_NP, eps_var=e)
                if iks[int(np.argmax(re_g["s_var_wcos"]))] == tik:
                    eps_grid_hits[str(e)]["var_wcos"] += 1
                if iks[int(np.argmax(re_g["s_var_cauchy"]))] == tik:
                    eps_grid_hits[str(e)]["var_cauchy"] += 1

        if run_diff_diag:
            pools_out.append({
                "true_idx": ti, "win_idx": wi, "in_pool": in_pool,
                "P_raw": P_raw, "o_raw": obs,
                "formulas": [c["formula"] for c in cands],
                "mol_wts": [uid_m0.get(c["uid"], 250) for c in cands],
                "dag_mz_sets": [uid_masses.get(c["uid"], set()) for c in cands],
            })

    # Real 2 (Real_d9_THCO & Real_HHCH) ranks + isomer dispersion + optional peak table
    real_out = []
    for ri, r in enumerate(real2):
        obs = r["obs_f16"].astype(np.float32)
        cands = r["cands"]
        P_raw = np.zeros((len(cands), 1000), dtype=np.float32)
        for ci, c in enumerate(cands):
            if c["uid"] in uid_to_pos:
                P_raw[ci] = all_preds[uid_to_pos[c["uid"]]]
        res = score_pool_variance_weighted(P_raw, obs, M_AXIS_NP, eps_var=fixed_var_eps)
        s_dw = np.array([c["dual_wcos"] for c in cands], dtype=np.float32)
        tik = r["truth_ik"]
        ti = next((i for i, c in enumerate(cands) if c["ik14"] == tik), -1)

        def _rk(arr):
            for rk, idx in enumerate(np.argsort(-arr), 1):
                if cands[idx]["ik14"] == tik:
                    return rk
            return -1

        entry = {
            "name": "Real_d9_THCO" if ri == 0 else "Real_HHCH",
            "truth_ik": tik, "pool_size": len(cands),
            "rank_wcos": _rk(res["s_wcos"]), "rank_var_wcos": _rk(res["s_var_wcos"]),
            "rank_var_cauchy": _rk(res["s_var_cauchy"]), "rank_dual_wcos": _rk(s_dw),
            "rank_eq_blend": _rk(0.5 * zscore(s_dw) + 0.5 * zscore(res["s_wcos"])),
            "dispersion": {
                "mean_var_V": round(res["mean_var_V"], 6),
                "mean_pair_cos_dist": round(res["mean_pair_cos_dist"], 4),
                "top12_margin": round(res["top12_margin"], 4),
            },
        }
        if run_diff_diag and ti >= 0:
            must = (356, 314, 297, 296, 281, 231, 193, 57, 43) if ri == 0 else (330, 315, 273, 260, 259, 193, 57, 43)
            entry["diag_peak_table"] = diagnose_isomer_peaks(
                P_raw, obs, [c["formula"] for c in cands], ti,
                [uid_masses.get(c["uid"], set()) for c in cands], M_AXIS_NP, must_mz=must,
            )
        real_out.append(entry)

    abs_e = np.abs(dea_np)
    abs_a = np.abs(dloga_np)
    out = {
        "m1_du400_wcos_top1": wcos_top1, "m1_du400_wcos_top1_pct": round(wcos_top1 / 4.0, 2),
        "m1_du400_wcos_top3": wcos_top3, "m1_du400_wcos_top5": wcos_top5,
        "m2_var_wcos_top1": var_wcos_top1, "m2_var_wcos_top1_pct": round(var_wcos_top1 / 4.0, 2),
        "m2_var_cauchy_top1": var_cauchy_top1, "m2_var_cauchy_top1_pct": round(var_cauchy_top1 / 4.0, 2),
        "m4_dispersion": {
            "mean_var_V": round(float(np.mean(mean_vars)), 6),
            "mean_pair_cos_dist": round(float(np.mean(mean_cdists)), 4),
            "top12_margin": round(float(np.mean(top12_margins)), 4),
        },
        "m6_orthogonality": {
            "spearman_vs_dual": round(float(np.mean(spearmans)), 4),
            "qet_wins_dual_miss": qet_wins_dual_miss,
            "dual_wins_qet_miss": dual_wins_qet_miss,
            "eq_blend_5050_top1": eq_blend_top1,
            "eq_blend_5050_pct": round(eq_blend_top1 / 4.0, 2),
        },
        "loss_counts": {"same_formula": same_form_losses, "diff_formula": diff_form_losses},
        "res_stats": {
            "dea_mean_abs": round(float(abs_e.mean()), 4),
            "dea_p95_abs": round(float(np.percentile(abs_e, 95)), 4),
            "dea_sat_gt_045_pct": round(float((abs_e > 0.45).mean() * 100.0), 2),
            "dloga_mean_abs": round(float(abs_a.mean()), 4),
            "dloga_p95_abs": round(float(np.percentile(abs_a, 95)), 4),
            "dloga_sat_gt_072_pct": round(float((abs_a > 0.72).mean() * 100.0), 2),
        },
        "real2": real_out,
    }
    if run_eps_grid:
        out["eps_grid_sensitivity"] = eps_grid_hits
    if run_diff_diag:
        out["diff_formula_diag"] = diagnose_diff_formula_losses(pools_out, M_AXIS_NP)
    return out


@torch.no_grad()
def eval_10k_benchmarks(mdl: Phase3ABMasterEq, va_batch: dict, be_batch: dict, be_recs: list,
                        d8_batch: dict, val_pair_batch: dict, mz_t: torch.Tensor, disable_res: bool = False) -> dict:
    mdl.eval()
    mdl.res_heads.disable_residual = disable_res

    vp, _ = mdl.forward_super_dag(va_batch)
    vr = batch_rawcos(vp, va_batch["obs"]).cpu().numpy()
    vw = batch_wcos(vp, va_batch["obs"], mz_t).cpu().numpy()
    vbp = int((vp.argmax(dim=1) == va_batch["obs"].argmax(dim=1)).sum().item())

    bp, _ = mdl.forward_super_dag(be_batch)
    br = batch_rawcos(bp, be_batch["obs"]).cpu().numpy()
    bw = batch_wcos(bp, be_batch["obs"], mz_t).cpu().numpy()
    bbp = int((bp.argmax(dim=1) == be_batch["obs"].argmax(dim=1)).sum().item())
    bp_np = bp.cpu().numpy() * 100.0

    s8 = mdl.forward_super_dag(d8_batch)[0][0].cpu().numpy() * 100.0

    pp, _ = mdl.forward_super_dag(val_pair_batch)
    pA, pB = pp[0::2], pp[1::2]
    oA, oB = val_pair_batch["obs"][0::2], val_pair_batch["obs"][1::2]
    sAA = 0.5 * (batch_rawcos(pA, oA) + batch_wcos(pA, oA, mz_t))
    sAB = 0.5 * (batch_rawcos(pA, oB) + batch_wcos(pA, oB, mz_t))
    sBB = 0.5 * (batch_rawcos(pB, oB) + batch_wcos(pB, oB, mz_t))
    sBA = 0.5 * (batch_rawcos(pB, oA) + batch_wcos(pB, oA, mz_t))
    margins = 0.5 * ((sAA - sAB) + (sBB - sBA))
    p_acc = float((margins > 0.0).float().mean().item()) * 100.0
    p_mar = float(margins.mean().item())

    d9_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_d9_THCO")
    hh_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_HHCH")
    p9, ph = bp_np[d9_i], bp_np[hh_i]
    d9_rat = round(float(p9[296] / max(p9[313], 1e-6)), 3)
    d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)

    mdl.res_heads.disable_residual = False
    ps = mdl.base.get_summary()
    la_gap = round(float(mdl.base.log_a[1] - 0.5 * (mdl.base.log_a[2] + mdl.base.log_a[3])), 3)
    return {
        "unseen300_raw": round(float(vr.mean()), 4), "unseen300_wcos": round(float(vw.mean()), 4), "unseen300_bp": vbp,
        "blind50_raw": round(float(br.mean()), 4), "blind50_med_raw": round(float(np.median(br)), 4),
        "blind50_wcos": round(float(bw.mean()), 4), "blind50_bp": bbp,
        "val150_pair_acc_pct": round(p_acc, 2), "val150_pair_margin": round(p_mar, 4),
        "real_d9_raw": round(float(br[d9_i]), 4), "real_d9_wcos": round(float(bw[d9_i]), 4),
        "real_d9_p356": round(float(p9[355]), 1), "real_d9_p297": round(float(p9[296]), 1), "real_d9_p314": round(float(p9[313]), 1),
        "d9_297_314": d9_rat, "d8_297_314": d8_rat, "d9_d8_contrast": round(d9_rat / max(d8_rat, 1e-6), 2),
        "real_hhch_raw": round(float(br[hh_i]), 4), "real_hhch_wcos": round(float(bw[hh_i]), 4), "real_hhch_p315": round(float(ph[314]), 1),
        "log_a_gap": la_gap, "ke_crossover": bool(la_gap > 0.0 and ps["e_int_base_eV"]["loose_1b"] < ps["e_int_base_eV"]["ring56"]),
        "iso_pen_eV": ps["iso_pen_eV"], "a_wr_ZPE": ps["a_wr_ZPE"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diag", "arm_a", "arm_b", "all"], default="all")
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--shard-dir", type=str, required=True)
    ap.add_argument("--du400-shard-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--stepb-ckpt", type=str, required=True)
    ap.add_argument("--stepc2-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pairs-per-batch", type=int, default=8)
    ap.add_argument("--res-l2", type=float, default=0.003)
    ap.add_argument("--loga-bound", type=float, default=0.80)
    ap.add_argument("--loga-l2", type=float, default=0.01)
    ap.add_argument("--iso-weight", type=float, default=1.0)
    ap.add_argument("--diff-gamma", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--fixed-var-eps", type=float, default=1e-3)
    ap.add_argument("--include-a0", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (str(work_dir), str(work_dir / "inverse_ms")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import colab_productgraph_cascade_v3 as v3
    import colab_phase25_scaled_dag_and_train as fast
    import colab_stepc12_phase3_residual_contrast as sc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    print(f"=== [Step C-3 Diagnostic + A/B Ablation (mode={args.mode}, device={device})] ===", flush=True)

    # Load DU400 eval pack & shards
    pack = pickle.load(open(args.eval_pack, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    # Startup sanity check: verify 1-indexed m/z bins on Real_d9_THCO (m/z 297 -> idx 296)
    d9_obs = real2[0]["obs_f16"].astype(np.float32)
    assert d9_obs[296] > d9_obs[295] and d9_obs[296] > d9_obs[297], "m/z 1-index alignment check failed!"
    recall15 = sum(1 for r in du400 if any(c["ik14"] == r["truth_ik"] for c in r["cands"]))
    dual_top1 = sum(1 for r in du400 if r["cands"][int(np.argmax([c["dual_wcos"] for c in r["cands"]]))]["ik14"] == r["truth_ik"])
    print(f"  [Startup Assert OK] 1-indexed m/z verified | PoolRecall@15={recall15}/400 ({recall15/4:.2f}%) | Dual_SRMGT_WCos={dual_top1}/400 ({dual_top1/4:.2f}%)", flush=True)

    uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for sf in sorted(Path(args.du400_shard_dir).glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for k, d in part.items():
            uid = d["id"]
            if uid in uid_recs or not d.get("dag_edges"):
                continue
            uid_recs[uid] = fast.prepare_cpu_dag_record(d, v3)
            uid_masses[uid] = set(int(nd["mass"]) for nd in d["nodes"])
            uid_m0[uid] = int(d["m0_mass"])
        del part; gc.collect()
    uids_ordered = sorted(uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    rc_dim = int(next(r["edges_by_depth"][0]["rc_emb"].shape[1] for r in uid_recs.values() if r["edges_by_depth"][0] is not None))
    print(f"  Loaded {len(uids_ordered):,} DU400+Real2 candidate DAGs (rc_dim={rc_dim})", flush=True)

    report = {
        "pool_recall_at_15": recall15, "pool_recall_at_15_pct": round(recall15 / 4.0, 2),
        "dual_srmgt_wcos_top1": dual_top1, "dual_srmgt_wcos_top1_pct": round(dual_top1 / 4.0, 2),
        "fixed_var_eps": args.fixed_var_eps,
        "step1_diag_ref_c2": {},
        "step2_arms": {},
    }

    # ==================================================================================
    # STEP 1: ~30-SECOND FREE DIAGNOSTIC ON EXISTING Ref_C2 (ZERO TRAINING!)
    # ==================================================================================
    if args.mode in ("diag", "all"):
        t_d = time.time()
        m_c2 = sc.Phase3BoundedResidualMasterEq(fast.RingAwarePhase25MasterEq(32, True, rc_dim), rc_dim, 0.50).to(device)
        m_c2.load_state_dict(torch.load(args.stepc2_ckpt, map_location=device, weights_only=True), strict=True)
        preds_c2, dea_c2, dloga_c2 = predict_uid_spectra(m_c2, uids_ordered, uid_recs, fast, device, disable_res=False)
        diag_res = eval_du400_all_metrics(
            preds_c2, dea_c2, dloga_c2, du400, real2, uid_to_pos, uid_masses, uid_m0,
            fixed_var_eps=args.fixed_var_eps, run_eps_grid=True, run_diff_diag=True,
        )
        report["step1_diag_ref_c2"] = diag_res
        print(f"\n=== [STEP 1: 30s FREE DIAGNOSTIC ON Ref_C2 ({time.time()-t_d:.1f}s)] ===", flush=True)
        print(f"  DU400 WCos Top-1     : {diag_res['m1_du400_wcos_top1']}/400 ({diag_res['m1_du400_wcos_top1_pct']}%)", flush=True)
        print(f"  Var-Weighted EPS Grid: {diag_res['eps_grid_sensitivity']}", flush=True)
        print(f"  Candidate Dispersion : {diag_res['m4_dispersion']}", flush=True)
        print(f"  Diff-Formula 4-Band  : {diag_res['diff_formula_diag']}", flush=True)
        for rr in diag_res["real2"]:
            print(f"  [{rr['name']}] ranks: WCos={rr['rank_wcos']} VarWCos={rr['rank_var_wcos']} VarCauchy={rr['rank_var_cauchy']} Dual={rr['rank_dual_wcos']} | disp={rr['dispersion']}", flush=True)
            for row in rr.get("diag_peak_table", [])[:10]:
                print(f"    m/z {row['mz']:3d} | obs={row['obs']:5.1f} | inTrue={str(row['in_true_dag']):5s} dec={row['decoy_dag_rate']:5s} | true={row['pred_true']:5.1f} vs dec={row['decoy_mean']:5.1f} {row['decoy_range']} | {row['status']}", flush=True)
        del m_c2; torch.cuda.empty_cache()

    # ==================================================================================
    # STEP 2: ADJUSTED A/B ABLATION FROM IDENTICAL StepB_10k_Base.pt
    # ==================================================================================
    if args.mode in ("arm_a", "arm_b", "all"):
        print("\n=== [Loading 10k Training Shards for Step 2 A/B Ablation] ===", flush=True)
        t_s = time.time()
        all_tr_recs, va_recs, be_recs, d8_rec = [], [], [], None
        pair_buckets = defaultdict(list)
        seen = set()
        for sf in sorted(Path(args.shard_dir).glob("shard_*.pkl")):
            part = pickle.load(open(sf, "rb"))
            for k, d in part.items():
                if k in seen or not d.get("dag_edges"):
                    continue
                seen.add(k)
                rec = fast.prepare_cpu_dag_record(d, v3)
                rec["pair_id"] = int(d.get("pair_id", -1))
                sp = d["split"]
                if sp == "train":
                    all_tr_recs.append(rec)
                    if rec["pair_id"] >= 0:
                        pair_buckets[rec["pair_id"]].append(rec)
                elif sp == "val300":
                    va_recs.append(rec)
                elif sp == "bench50":
                    be_recs.append(rec)
                elif k == "ref_d8:Ref_d8_THCO":
                    d8_rec = rec
            del part; gc.collect()

        # Exact same 850 Train / 150 Held-Out Val Isomer Pair split as Step C-1/C-2!
        complete_pids = sorted(pid for pid, lst in pair_buckets.items() if len(lst) == 2)
        rng_sp = np.random.default_rng(2087)
        perm_pids = rng_sp.permutation(complete_pids)
        val_pids = set(int(p) for p in perm_pids[:150])
        tr_pids = set(int(p) for p in perm_pids[150:])

        val_pair_flat = []
        for pid in sorted(val_pids):
            val_pair_flat.extend(pair_buckets[pid])

        # Build index-based tr_recs (excluding held-out 150 val pairs!)
        tr_recs = [r for r in all_tr_recs if r["pair_id"] not in val_pids]
        pid_to_idxs = defaultdict(list)
        single_idxs = []
        for idx, r in enumerate(tr_recs):
            if r["pair_id"] in tr_pids:
                pid_to_idxs[r["pair_id"]].append(idx)
            else:
                single_idxs.append(idx)
        train_pairs = [tuple(v) for v in pid_to_idxs.values() if len(v) == 2]
        print(f"  Streamed in {time.time()-t_s:.1f}s | Train={len(tr_recs)} (pairs={len(train_pairs)}, singles={len(single_idxs)}) | ValPairs={len(val_pids)}", flush=True)

        va_batch = fast.collate_super_dag(va_recs, device)
        be_batch = fast.collate_super_dag(be_recs, device)
        d8_batch = fast.collate_super_dag([d8_rec], device)
        val_pair_batch = fast.collate_super_dag(val_pair_flat, device)
        stepb_sd = torch.load(args.stepb_ckpt, map_location="cpu", weights_only=True)

        arms = []
        if args.include_a0:
            arms.append(("ArmA0_ResL2_OldLoss", False, True))
        if args.mode in ("arm_a", "all"):
            arms.append(("ArmA_ResL2_IsoDiff", False, False))
        if args.mode in ("arm_b", "all"):
            arms.append(("ArmB_ResL2_dLogA08_IsoDiff", True, False))

        for arm_name, enable_loga, use_old_loss in arms:
            t_a = time.time()
            torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
            base = fast.RingAwarePhase25MasterEq(32, True, rc_dim)
            base.load_state_dict(stepb_sd, strict=True)
            mdl = Phase3ABMasterEq(base, rc_dim=rc_dim, ea_bound=0.50, loga_bound=args.loga_bound, enable_loga=enable_loga).to(device)

            # Differential LR: global physics scalars 0.1x, backbone local TS 0.2x, residual heads 1.0x
            scalar_params, ts_params = [], []
            for n, p in mdl.base.named_parameters():
                if any(k in n for k in ("rc_proj", "ts_eint_mlp", "ts_ent_mlp")):
                    ts_params.append(p)
                else:
                    scalar_params.append(p)
            opt = torch.optim.AdamW([
                {"params": scalar_params, "lr": 1.0e-3, "weight_decay": 5e-3},
                {"params": ts_params, "lr": 2.0e-3, "weight_decay": 5e-3},
                {"params": mdl.res_heads.parameters(), "lr": 1.0e-2, "weight_decay": 1e-3},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-4)
            sampler = PairBatchSampler(train_pairs, single_idxs, pairs_per_batch=args.pairs_per_batch, batch_size=args.batch_size, seed=args.seed)

            best_val, best_sd = -1.0, None
            ep1_diag = {}
            for ep in range(1, args.epochs + 1):
                mdl.train()
                batches = sampler.make_epoch_batches()
                acc = defaultdict(float)
                for b_idxs in batches:
                    bt = fast.collate_super_dag([tr_recs[i] for i in b_idxs], device)
                    opt.zero_grad()
                    pr, zr, dea, dloga = mdl.forward_super_dag(bt, return_res_tensors=True)
                    loss, info = compute_step2_loss(
                        pr, bt["obs"], mz_t, args.pairs_per_batch, dea, dloga, zr, mdl.res_heads,
                        res_l2=args.res_l2, loga_l2=args.loga_l2, iso_weight=args.iso_weight,
                        diff_gamma=args.diff_gamma, margin=args.margin, use_old_loss=use_old_loss,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                    for k, v in info.items():
                        acc[k] += v
                sched.step()
                nb = len(batches)
                if ep == 1:
                    ep1_diag = {k: round(v / nb, 5) for k, v in acc.items()}
                    print(f"  [{arm_name}] Ep 01 HEALTH: {ep1_diag}", flush=True)
                if ep % 4 == 0 or ep == args.epochs:
                    b10 = eval_10k_benchmarks(mdl, va_batch, be_batch, be_recs, d8_batch, val_pair_batch, mz_t, disable_res=False)
                    vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
                    if vsc > best_val:
                        best_val = vsc
                        best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                    print(f"  [{arm_name}] Ep {ep:02d}/{args.epochs} | main={acc['main']/nb:.4f} iso={acc['iso']/nb:.4f} reg_r={acc['reg_ratio']/nb:.4f} | |dEa|={acc['mean_abs_dea']/nb:.3f} |dLogA|={acc['mean_abs_dloga']/nb:.3f} | Val300={b10['unseen300_raw']:.4f} Blind50={b10['blind50_raw']:.4f} Val150={b10['val150_pair_acc_pct']:.1f}% ({time.time()-t_a:.0f}s)", flush=True)

            mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
            torch.save(best_sd, out_dir / f"{arm_name}.pt")

            # Evaluate ALL 6 mandatory metrics (Residual ON + Zero-Residual Degradation OFF!)
            p_on, dea_on, dloga_on = predict_uid_spectra(mdl, uids_ordered, uid_recs, fast, device, disable_res=False)
            du_on = eval_du400_all_metrics(p_on, dea_on, dloga_on, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=args.fixed_var_eps)

            p_off, dea_off, dloga_off = predict_uid_spectra(mdl, uids_ordered, uid_recs, fast, device, disable_res=True)
            du_off = eval_du400_all_metrics(p_off, dea_off, dloga_off, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=args.fixed_var_eps)

            b10_on = eval_10k_benchmarks(mdl, va_batch, be_batch, be_recs, d8_batch, val_pair_batch, mz_t, disable_res=False)
            b10_off = eval_10k_benchmarks(mdl, va_batch, be_batch, be_recs, d8_batch, val_pair_batch, mz_t, disable_res=True)

            print(f"\n=== [{arm_name}] FINAL 6-METRIC SUMMARY ({time.time()-t_a:.1f}s) ===", flush=True)
            print(f"  #1 DU400 WCos Top-1 : {du_on['m1_du400_wcos_top1']}/400 ({du_on['m1_du400_wcos_top1_pct']}%) | Top3={du_on['m1_du400_wcos_top3']} Top5={du_on['m1_du400_wcos_top5']}", flush=True)
            print(f"  #2 Var-Weighted     : VarWCos={du_on['m2_var_wcos_top1']}/400 ({du_on['m2_var_wcos_top1_pct']}%) | VarCauchy={du_on['m2_var_cauchy_top1']}/400 ({du_on['m2_var_cauchy_top1_pct']}%)", flush=True)
            print(f"  #3 Zero-Res DU400   : WCos={du_off['m1_du400_wcos_top1']}/400 ({du_off['m1_du400_wcos_top1_pct']}%) | Blind50={b10_off['blind50_raw']:.4f}", flush=True)
            print(f"  #4 Dispersion       : {du_on['m4_dispersion']} | d9_disp={du_on['real2'][0]['dispersion']}", flush=True)
            print(f"  #5 Blind50/Unseen300: Blind50 Raw={b10_on['blind50_raw']:.4f} (Med {b10_on['blind50_med_raw']:.4f}, WCos {b10_on['blind50_wcos']:.4f}, BP {b10_on['blind50_bp']}/50) | Val300={b10_on['unseen300_raw']:.4f} | Val150={b10_on['val150_pair_acc_pct']:.1f}%", flush=True)
            print(f"  #6 Orthogonality    : {du_on['m6_orthogonality']} | LossCounts={du_on['loss_counts']}", flush=True)
            print(f"  Residuals & Physics : {du_on['res_stats']} | d9/d8={b10_on['d9_d8_contrast']}x (p297={b10_on['real_d9_p297']}) | HHCH={b10_on['real_hhch_raw']} (p315={b10_on['real_hhch_p315']}) | logA_gap={b10_on['log_a_gap']} kE={b10_on['ke_crossover']}", flush=True)
            print(f"  Real2 Ranks         : {[(x['name'], x['rank_wcos'], x['rank_var_wcos'], x['rank_eq_blend']) for x in du_on['real2']]}", flush=True)

            report["step2_arms"][arm_name] = {
                "ep1_health": ep1_diag,
                "du400_on": du_on,
                "du400_zero_res": {
                    "wcos_top1": du_off["m1_du400_wcos_top1"], "wcos_top1_pct": du_off["m1_du400_wcos_top1_pct"],
                    "var_wcos_top1": du_off["m2_var_wcos_top1"],
                },
                "bench_10k_on": b10_on,
                "bench_10k_zero_res": {
                    "unseen300_raw": b10_off["unseen300_raw"], "blind50_raw": b10_off["blind50_raw"], "blind50_bp": b10_off["blind50_bp"],
                },
            }

    report["wall_sec"] = round(time.time() - t0, 1)
    rep_p = out_dir / "stepc3_ab_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== ALL DONE in {report['wall_sec']:.1f}s -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
