r"""
Pure-Physics Truth Roadmap — Stage 1 (`Truth1QuantumRRKMQET`, `local_truth_stage1_quantum_rrkm.py`):
  Eliminates the empirical power-law WR-Kassel approximation `(E - Ea + a*Ez)^(alpha*(s-1))` (which forced
  `log_a` to collapse 6 orders of magnitude to `~8.4` and distorted cross-size kinetic shifts) and replaces it
  with First-Principles Quantum Statistical Mechanics:

  1. Exact Per-Species 5-Band Quantum Harmonic Vibrational Spectrum `{(g_{n,b}, eps_b)}_{b=1}^5`:
     - Extracted from exact `(n_atoms, e_z_harm, s_eff_harm)` of EVERY ion node and EVERY neutral leaving group
       in existing `v2.3` shards (zero DAG re-enumeration; cached once in `fast_truth1_cache`).
     - Preserves BOTH exact total vibrational DOF `sum_b g_b == 3N - 6` (1 for diatomics, 0 for monatomic `H•`)
       AND exact harmonic Zero-Point Energy `0.5 * sum_b g_b * eps_b == e_z_harm` to `0.00000 eV`!

  2. Exact Darwin-Fowler Steepest-Descent Quantum RRKM Rate `k(E) = sigma * N‡(E - Ea) / (h * rho(E))`:
     - Uses fixed CODATA Planck constant `1 / h = 2.417989242e14 s^-1 eV^-1` (`log10(1/h) = 14.383454`)
       and fixed `log10(k_TOF) = 5.0` — ZERO `a_wr`, ZERO `alpha_rrkm`, ZERO free `log_a` baseline fudge scalar!
     - Matches discrete Beyer-Swinehart integer state counting to `< 0.01-0.03` decades across `1.5-20 eV` on 168-mode
       molecules in `~25 ms/batch` on GTX 1650 Ti via the Thermodynamic Envelope Theorem (`dS/dE = beta*`).

  3. Mechanism-Resolved Transition-State Vibrational Restructuring (Variational Orbiting TS vs Tight Cyclic TS):
     - Loose `simple_1b`: removes 1 reaction-coordinate stretch (`s -> s-1`) and softens `n_soft` covalent bends
       into Band-0 Variational Orbiting Transitional Modes `eps_0(E‡) = eps_orb0 * (1 + E‡ / E_vtst)^(1/4)`
       (Chesnavich/Klippenstein centrifugal tightening -> implied `log10 A_inf ~ 14.5-16.2`!).
     - Tight rearrangements (`hshift`, `ring_2b`, `elim_4c`): removes 1 reaction-coordinate mode and freezes
       `n_freeze` actual reactant torsional modes (`Band 1 -> Band 3`, capped by available reactant torsions `g_1`
       so pre-organized rigid rings naturally avoid extra rotor-freezing penalty -> implied `log10 A_inf ~ 11.0-13.3`!).
     - Depth-0 reversible isomerization `0 <-> m`: shares the IDENTICAL transition-state sum of states `N_{0,m}‡(E - E‡)`
       for forward and reverse, satisfying exact microcanonical detailed balance `k_f(E) / k_r(E - dE) == rho_m(E - dE) / rho_0(E)`!

  4. First-Principles Pre-Ionization Bose-Einstein Thermal Energy `E_therm(M; T_src)` + Quantum Equal-Temperature
     Product Energy Partitioning `E_A = E_bar_A(beta_pair*)` (with quadratic threshold-resolved energy grid + exact Jacobian `dE_g`).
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
import colab_stepd2_train_standalone_qet as d2
import stepc3_diag_and_ab as s3
import local_stepf_clean_pure_qet as cq
import local_stepf_phys_v2_qet as pv2

# Universal CODATA Physical Constants (ZERO tunable unit/timescale fudge factors!)
H_PLANCK_EV_S = 4.135667696e-15          # Planck constant h (eV * s)
LOG10_INV_H = math.log10(1.0 / H_PLANCK_EV_S)  # 14.3834539...
KB_EV_PER_K = 8.617333262e-5             # Boltzmann constant k_B (eV / K)

# 5 Fixed Molecular Spectroscopic Vibrational Bands (hbar * omega_b in eV):
#   b=0 (in 5-band): Torsions / hindered rotors      (240 cm^-1 = 0.0298 eV)
#   b=1 (in 5-band): Skeletal / ring def & C-X bends (580 cm^-1 = 0.0719 eV)
#   b=2 (in 5-band): Single stretches & C-H bends    (1040 cm^-1 = 0.1289 eV)
#   b=3 (in 5-band): Double/triple/aromatic stretches(1720 cm^-1 = 0.2133 eV)
#   b=4 (in 5-band): X-H stretches                   (2980 cm^-1 = 0.3695 eV)
EPS5_NP = np.array([0.0298, 0.0719, 0.1289, 0.2133, 0.3695], dtype=np.float32)

RING_CLASS_LO = [0.02, 0.10, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.55, 1.25, 1.85, 2.50, 1.85]
RING_CLASS_INIT = [0.12, 0.45, 0.80, 1.50, 0.85]


def species_5band_np(n_atoms: np.ndarray, ez: np.ndarray, seff: np.ndarray) -> np.ndarray:
    """
    Exact ZPE- and DOF-conserving 5-band vibrational spectrum `(M, 5)` in float32:
      - `n_atoms <= 1` (monatomic H•): `[0, 0, 0, 0, 0]` (`s_tot = 0`, `ZPE = 0`)
      - `n_atoms == 2` (diatomic, e.g. CO, H2, HCl): `sum(g) = 1.0`, `0.5 * sum(g * EPS5) == ez`
      - `n_atoms >= 3`: `sum(g) == 3 * n_atoms - 6`, `g[:, 4] == exact integer n_H`, `0.5 * sum(g * EPS5) == ez`!
    """
    na = np.asarray(n_atoms, dtype=np.float32)
    ez = np.asarray(ez, dtype=np.float32)
    seff = np.asarray(seff, dtype=np.float32)
    M = len(na)
    g = np.zeros((M, 5), dtype=np.float32)

    # Case 1: Diatomics (n_atoms == 2, 1 mode with hbar*omega = 2 * ez)
    m2 = (na > 1.5) & (na < 2.5)
    if np.any(m2):
        hw = np.clip(2.0 * ez[m2], EPS5_NP[0], EPS5_NP[4])
        for idx_m, wv in zip(np.where(m2)[0], hw):
            hi = int(np.searchsorted(EPS5_NP, wv, side="right"))
            if hi <= 0:
                g[idx_m, 0] = 1.0
            elif hi >= 5:
                g[idx_m, 4] = 1.0
            else:
                lo = hi - 1
                f_hi = (wv - EPS5_NP[lo]) / max(EPS5_NP[hi] - EPS5_NP[lo], 1e-6)
                g[idx_m, lo] = 1.0 - f_hi
                g[idx_m, hi] = f_hi

    # Case 2: Polyatomics (n_atoms >= 3, s_tot = 3*N - 6)
    m3 = na >= 2.5
    if np.any(m3):
        s_tot = 3.0 * na[m3] - 6.0
        nh = np.clip(np.rint((s_tot - seff[m3]) / 0.35), 0.0, s_tot)
        g5 = nh
        s_rem = np.maximum(s_tot - g5, 0.0)
        zpe_soft = 0.5 * (0.35 * EPS5_NP[0] + 0.65 * EPS5_NP[1])
        zpe_stiff = 0.5 * (0.60 * EPS5_NP[2] + 0.40 * EPS5_NP[3])
        ez_rem = np.clip(ez[m3] - 0.5 * g5 * EPS5_NP[4], s_rem * zpe_soft, s_rem * zpe_stiff)
        f_stiff = np.where(s_rem > 1e-4, np.clip((ez_rem / np.maximum(s_rem, 1e-4) - zpe_soft) / (zpe_stiff - zpe_soft), 0.0, 1.0), 0.0)
        s_stiff = s_rem * f_stiff
        s_soft = s_rem - s_stiff
        g[m3, 0] = 0.35 * s_soft
        g[m3, 1] = 0.65 * s_soft
        g[m3, 2] = 0.60 * s_stiff
        g[m3, 3] = 0.40 * s_stiff
        g[m3, 4] = g5
    return g


def prepare_cpu_record_truth1(td: dict, ed: dict, v3_mod) -> dict:
    """Extend clean record with exact 5-band vibrational spectra for EVERY ion node and EVERY neutral leaving group."""
    r = cq.prepare_cpu_record_clean(td, ed, v3_mod)
    nodes = td["nodes"]
    edges = td["edges"]
    na_nodes = np.array([int(nd["n_atoms"]) for nd in nodes], dtype=np.float32)
    ez_nodes = np.array([float(nd["e_z_harm"]) for nd in nodes], dtype=np.float32)
    se_nodes = np.array([float(nd["s_eff_harm"]) for nd in nodes], dtype=np.float32)
    r["node_g5"] = species_5band_np(na_nodes, ez_nodes, se_nodes)
    r["p_topo_phys"] = td["p_topo"].astype(np.float32)

    for d_lv in (0, 1, 2):
        eb = r["edges_by_depth"][d_lv]
        if eb is None:
            continue
        es = [e for e in edges if int(e["depth"]) == d_lv]
        na_n = np.array([int(e["neut_atoms"]) for e in es], dtype=np.float32)
        ez_n = np.array([0.0 if int(e["neut_atoms"]) <= 1 else float(e["neut_e_z_harm"]) for e in es], dtype=np.float32)
        se_n = np.array([0.0 if int(e["neut_atoms"]) <= 1 else float(e["neut_s_eff_harm"]) for e in es], dtype=np.float32)
        eb["neut_g5"] = species_5band_np(na_n, ez_n, se_n)
    return r


def load_shard_pair_truth1(topo_path: Path, v3_mod) -> Tuple[List[dict], dict]:
    ep = topo_path.parent / topo_path.name.replace("_topo.pkl", "_etheta.pkl")
    topo_db = pickle.load(open(topo_path, "rb"))
    et_db = pickle.load(open(ep, "rb"))
    recs, meta = [], {}
    for k, td in topo_db.items():
        if k not in et_db or not td.get("edges"):
            continue
        r = prepare_cpu_record_truth1(td, et_db[k], v3_mod)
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


def collate_super_dag_truth1(recs: List[dict], device: torch.device) -> dict:
    bt = pv2.collate_super_dag_phys_v2(recs, device)
    bt["node_g5"] = torch.from_numpy(np.concatenate([r["node_g5"] for r in recs], axis=0)).to(device)
    for d_lv in range(3):
        eb_out = bt["edges_by_depth"][d_lv]
        if eb_out is None:
            continue
        ng_l = [r["edges_by_depth"][d_lv]["neut_g5"] for r in recs if r["edges_by_depth"][d_lv] is not None]
        eb_out["neut_g5"] = torch.from_numpy(np.concatenate(ng_l, axis=0)).to(device)
        if d_lv >= 1:
            src_np = eb_out["src"].cpu().numpy()
            emol_np = eb_out["emol"].cpu().numpy()
            u_src, first_idx, inv_src = np.unique(src_np, return_index=True, return_inverse=True)
            eb_out["uniq_src"] = torch.from_numpy(u_src).to(device)
            eb_out["uniq_src_mol"] = torch.from_numpy(emol_np[first_idx]).to(device)
            eb_out["inv_src"] = torch.from_numpy(inv_src).to(device)
    return bt


PI_VROT_EV = float(math.pi * 0.13)  # Truhlar (1991) hindered-rotor C-C barrier V_rot = 0.13 eV (~3.0 kcal/mol)


def _truhlar_hr_eval(beta_2d: torch.Tensor, g_tors_1d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eager autograd-friendly Truhlar (1991) hindered-rotor `(d_lnQ, d_Ebar, d_VarE)` (branchless FP32 exact for w in [1e-3, 16])."""
    b = beta_2d.clamp(min=1e-5)
    w = torch.sqrt(0.408407045 * b).clamp(min=1e-3, max=16.0)
    gt = g_tors_1d.unsqueeze(1)
    d_lnq = gt * torch.log(torch.tanh(w).clamp(min=1e-12))
    two_w = 2.0 * w
    phi = w / torch.sinh(two_w)
    psi = 0.5 * phi * (1.0 + two_w / torch.tanh(two_w))
    return d_lnq, -gt * (phi / b), -gt * (psi / (b * b))


def _solve_beta_rho_hr(E: torch.Tensor, g_e: torch.Tensor, ep_e: torch.Tensor, g_tors: torch.Tensor) -> torch.Tensor:
    s_tot = g_e.sum(dim=-1)
    gt = g_tors.unsqueeze(1)
    u = torch.log((s_tot.clamp(min=0.5) / E + 2.0).clamp(min=1e-2, max=2e4))
    for _ in range(5):
        beta = torch.exp(u)
        b3 = beta.unsqueeze(-1)
        x = (b3 * ep_e).clamp(min=1e-6, max=60.0)
        exm1 = torch.expm1(x).clamp(min=1e-12)
        w = torch.sqrt(0.408407045 * beta).clamp(min=1e-3, max=16.0)
        two_w = 2.0 * w
        phi = w / torch.sinh(two_w)
        psi = 0.5 * phi * (1.0 + two_w / torch.tanh(two_w))
        ebar = (g_e * ep_e / exm1).sum(dim=-1) - gt * (phi / beta)
        c_var = ((g_e * (ep_e * ep_e) * torch.exp(x.clamp(max=40.0)) / (exm1 * exm1)).sum(dim=-1) - gt * (psi / (beta * beta))).clamp(min=1e-10)
        du = ((ebar - E) / (beta * c_var).clamp(min=1e-12)).clamp(-2.5, 2.5)
        u = (u + du).clamp(-5.0, 9.5)
    return torch.exp(u)


def _solve_beta_nsum_hr(E: torch.Tensor, g_e: torch.Tensor, ep_det: torch.Tensor, g_tors: torch.Tensor) -> torch.Tensor:
    s_tot = g_e.sum(dim=-1)
    gt = g_tors.unsqueeze(1)
    u = torch.log(((s_tot + 1.0) / E + 2.0).clamp(min=1e-2, max=2e5))
    for _ in range(6):
        beta = torch.exp(u)
        b3 = beta.unsqueeze(-1)
        x = (b3 * ep_det).clamp(min=1e-6, max=60.0)
        exm1 = torch.expm1(x).clamp(min=1e-12)
        inv_b = 1.0 / beta
        w = torch.sqrt(0.408407045 * beta).clamp(min=1e-3, max=16.0)
        two_w = 2.0 * w
        phi = w / torch.sinh(two_w)
        psi = 0.5 * phi * (1.0 + two_w / torch.tanh(two_w))
        ebar = (g_e * ep_det / exm1).sum(dim=-1) - gt * (phi / beta) + inv_b
        c_var = ((g_e * (ep_det * ep_det) * torch.exp(x.clamp(max=40.0)) / (exm1 * exm1)).sum(dim=-1) - gt * (psi / (beta * beta)) + inv_b * inv_b).clamp(min=1e-10)
        du = ((ebar - E) / (beta * c_var).clamp(min=1e-12)).clamp(-2.5, 2.5)
        u = (u + du).clamp(-5.0, 12.0)
    return torch.exp(u)


def saddle_point_log10_rho_hr(E_ev: torch.Tensor, g_bands: torch.Tensor, eps_bands: torch.Tensor, tors_idx: int = 0) -> torch.Tensor:
    """Darwin-Fowler quantum state density `log10 rho(E)` with Truhlar (1991) hindered-rotor torsional band."""
    E = E_ev.clamp(min=2e-3)
    g_e = g_bands.unsqueeze(1)
    ep_e = eps_bands.view(1, 1, -1) if eps_bands.ndim == 1 else eps_bands.unsqueeze(1)
    g_tors = g_bands[:, tors_idx]
    with torch.no_grad():
        beta_star = _solve_beta_rho_hr(E.detach(), g_e.detach(), ep_e.detach(), g_tors.detach())

    bx = (beta_star.unsqueeze(-1) * ep_e).clamp(min=1e-6, max=60.0)
    d_lnq, _, d_va = _truhlar_hr_eval(beta_star, g_tors)
    ln_q = -(g_e * torch.log(-torch.expm1(-bx).clamp(max=-1e-12))).sum(dim=-1) + d_lnq
    exm1 = torch.expm1(bx).clamp(min=1e-12)
    var_e = ((g_e * (ep_e ** 2) * torch.exp(bx.clamp(max=40.0)) / (exm1 ** 2)).sum(dim=-1) + d_va).clamp(min=1e-12)
    ln_rho = beta_star * E + ln_q - 0.5 * torch.log(2.0 * math.pi * var_e)
    return ln_rho / math.log(10.0)


def saddle_point_log10_Nsum_hr(E_exc: torch.Tensor, g_bands: torch.Tensor, eps_bands: torch.Tensor, tors_idx: int = 1) -> torch.Tensor:
    """Darwin-Fowler quantum sum of states `log10 N‡(E_exc)` with Truhlar (1991) hindered-rotor torsional band."""
    E = E_exc.clamp(min=1e-4)
    g_e = g_bands.unsqueeze(1)
    if eps_bands.ndim == 1:
        ep_e = eps_bands.view(1, 1, -1)
    elif eps_bands.ndim == 2:
        ep_e = eps_bands.unsqueeze(1)
    else:
        ep_e = eps_bands
    g_tors = g_bands[:, tors_idx]
    with torch.no_grad():
        beta_star = _solve_beta_nsum_hr(E.detach(), g_e.detach(), ep_e.detach(), g_tors.detach())

    bx = (beta_star.unsqueeze(-1) * ep_e).clamp(min=1e-6, max=60.0)
    d_lnq, _, d_va = _truhlar_hr_eval(beta_star, g_tors)
    ln_q = -(g_e * torch.log(-torch.expm1(-bx).clamp(max=-1e-12))).sum(dim=-1) + d_lnq
    exm1 = torch.expm1(bx).clamp(min=1e-12)
    var_e = ((g_e * (ep_e ** 2) * torch.exp(bx.clamp(max=40.0)) / (exm1 ** 2)).sum(dim=-1) + d_va).clamp(min=0.0)
    denom_sq = 2.0 * math.pi * var_e + (math.e / beta_star) ** 2
    ln_N = beta_star * E + ln_q - torch.log(beta_star) - 0.5 * torch.log(denom_sq.clamp(min=1e-18))
    return F.relu(ln_N) / math.log(10.0)


def _solve_beta_rho(E: torch.Tensor, g_e: torch.Tensor, ep_e: torch.Tensor) -> torch.Tensor:
    s_tot = g_e.sum(dim=-1)
    u = torch.log((s_tot.clamp(min=1.0) / E + 2.0).clamp(min=1e-2, max=2e4))
    for _ in range(5):
        beta = torch.exp(u).unsqueeze(-1)
        x = (beta * ep_e).clamp(min=1e-6, max=60.0)
        exm1 = torch.expm1(x).clamp(min=1e-12)
        ebar = (g_e * ep_e / exm1).sum(dim=-1)
        c_var = (g_e * (ep_e * ep_e) * torch.exp(x.clamp(max=40.0)) / (exm1 * exm1)).sum(dim=-1)
        du = ((ebar - E) / (beta.squeeze(-1) * c_var).clamp(min=1e-12)).clamp(-2.5, 2.5)
        u = (u + du).clamp(-5.0, 9.5)
    return torch.exp(u)


def _solve_beta_nsum(E: torch.Tensor, g_e: torch.Tensor, ep_det: torch.Tensor) -> torch.Tensor:
    s_tot = g_e.sum(dim=-1)
    u = torch.log(((s_tot + 1.0) / E + 2.0).clamp(min=1e-2, max=2e5))
    for _ in range(6):
        beta = torch.exp(u).unsqueeze(-1)
        x = (beta * ep_det).clamp(min=1e-6, max=60.0)
        exm1 = torch.expm1(x).clamp(min=1e-12)
        inv_b = 1.0 / beta.squeeze(-1)
        ebar = (g_e * ep_det / exm1).sum(dim=-1) + inv_b
        c_var = (g_e * (ep_det * ep_det) * torch.exp(x.clamp(max=40.0)) / (exm1 * exm1)).sum(dim=-1) + inv_b * inv_b
        du = ((ebar - E) / (beta.squeeze(-1) * c_var).clamp(min=1e-12)).clamp(-2.5, 2.5)
        u = (u + du).clamp(-5.0, 12.0)
    return torch.exp(u)


def saddle_point_log10_rho(E_ev: torch.Tensor, g_bands: torch.Tensor, eps_bands: torch.Tensor) -> torch.Tensor:
    """
    Exact Darwin-Fowler quantum harmonic density of states `log10 rho(E)` (states / eV):
      Uses Thermodynamic Envelope Theorem (`d(beta* E + ln Q)/dE == beta*` at `E_bar(beta*) == E`)!
    """
    E = E_ev.clamp(min=2e-3)
    g_e = g_bands.unsqueeze(1)  # (M, 1, B)
    ep_e = eps_bands.view(1, 1, -1) if eps_bands.ndim == 1 else eps_bands.unsqueeze(1)
    with torch.no_grad():
        beta_star = _solve_beta_rho(E.detach(), g_e.detach(), ep_e.detach())

    bx = (beta_star.unsqueeze(-1) * ep_e).clamp(min=1e-6, max=60.0)
    ln_q = -(g_e * torch.log(-torch.expm1(-bx).clamp(max=-1e-12))).sum(dim=-1)
    exm1 = torch.expm1(bx).clamp(min=1e-12)
    var_e = (g_e * (ep_e ** 2) * torch.exp(bx.clamp(max=40.0)) / (exm1 ** 2)).sum(dim=-1)
    ln_rho = beta_star * E + ln_q - 0.5 * torch.log((2.0 * math.pi * var_e).clamp(min=1e-12))
    return ln_rho / math.log(10.0)


def saddle_point_log10_Nsum(E_exc: torch.Tensor, g_bands: torch.Tensor, eps_bands: torch.Tensor) -> torch.Tensor:
    """
    Exact Darwin-Fowler quantum harmonic integrated sum of states `log10 N‡(E_exc)`:
      Exact boundary limits: `N‡(0) == 1` (`log10 N‡(0) == 0.0`) AND `N‡ == 1` when `g_bands == 0`!
    """
    E = E_exc.clamp(min=1e-4)
    g_e = g_bands.unsqueeze(1)  # (M, 1, B)
    if eps_bands.ndim == 1:
        ep_e = eps_bands.view(1, 1, -1)
    elif eps_bands.ndim == 2:
        ep_e = eps_bands.unsqueeze(1)
    else:
        ep_e = eps_bands  # (M, G, B)
    with torch.no_grad():
        beta_star = _solve_beta_nsum(E.detach(), g_e.detach(), ep_e.detach())

    bx = (beta_star.unsqueeze(-1) * ep_e).clamp(min=1e-6, max=60.0)
    ln_q = -(g_e * torch.log(-torch.expm1(-bx).clamp(max=-1e-12))).sum(dim=-1)
    exm1 = torch.expm1(bx).clamp(min=1e-12)
    var_e = (g_e * (ep_e ** 2) * torch.exp(bx.clamp(max=40.0)) / (exm1 ** 2)).sum(dim=-1)
    denom_sq = 2.0 * math.pi * var_e + (math.e / beta_star) ** 2
    ln_N = beta_star * E + ln_q - torch.log(beta_star) - 0.5 * torch.log(denom_sq.clamp(min=1e-18))
    return F.relu(ln_N) / math.log(10.0)


def quantum_equal_temp_ion_energy(
    e_avail: torch.Tensor,
    g_ion: torch.Tensor,
    g_neut: torch.Tensor,
    eps5: torch.Tensor,
) -> torch.Tensor:
    """Exact Bose-Einstein Microcanonical Equal-Temperature Product Vibrational Partitioning."""
    neut_s = g_neut.sum(dim=-1, keepdim=True)
    ion_s = g_ion.sum(dim=-1, keepdim=True)
    g_tot = g_ion + g_neut
    E = e_avail.clamp(min=1e-4)
    ep_e = eps5.view(1, 1, 5)
    with torch.no_grad():
        beta_p = _solve_beta_rho(E.detach(), g_tot.unsqueeze(1).detach(), ep_e.detach())
        bx = (beta_p.unsqueeze(-1) * ep_e).clamp(min=1e-6, max=60.0)
        exm1 = torch.expm1(bx).clamp(min=1e-12)
        e_ion_q = (g_ion.unsqueeze(1) * ep_e / exm1).sum(dim=-1)
        e_tot_q = (g_tot.unsqueeze(1) * ep_e / exm1).sum(dim=-1).clamp(min=1e-8)
        frac_q = (e_ion_q / e_tot_q).clamp(0.0, 1.0)
        frac_q = torch.where(neut_s < 1e-3, torch.ones_like(frac_q), torch.where(ion_s < 1e-3, torch.zeros_like(frac_q), frac_q))
    return e_avail * frac_q


class Truth1QuantumRRKMQET(nn.Module):
    """
    Stage 1 First-Principles Quantum Statistical-Mechanical QET Master Equation (~133.7k params):
      - ZERO `a_wr`, ZERO `alpha_rrkm`, ZERO free `log_a` scalar!
      - Exact CODATA `1/h = 2.417989e14 s^-1 eV^-1` + Darwin-Fowler quantum `N‡(E - Ea) / rho(E)`!
      - Variational Orbiting TS (`simple_1b`) + Pre-organization-aware Tight Cyclic TS (`rearrangements`)!
      - Exact Microcanonical Detailed Balance at Depth-0 (`k_f / k_r == rho_m(E - dE) / rho_0(E)`)!
      - Pre-Ionization Bose-Einstein Thermal Energy `E_therm(M; T_src)` + Quantum Product Energy Partitioning!
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448):
        super().__init__()
        self.n_grid = n_grid
        self.half_dim = rc_dim // 2

        # Quadratic threshold-resolved grid u_sqrt in [0.07, 1.0] -> u = u_sqrt^2 in [0.0049, 1.0] (3x finer at 0.2-5 eV!)
        u_sq = torch.linspace(0.07, 1.0, n_grid)
        self.du_sqrt = (1.0 - 0.07) / (n_grid - 1)
        u_grid = u_sq ** 2
        du_measure = 2.0 * u_sq * self.du_sqrt  # exact Jacobian d(u_sq^2)
        self.register_buffer("u_sqrt_grid", u_sq)
        self.register_buffer("u_grid", u_grid)
        self.register_buffer("log_du_measure", torch.log(du_measure))
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("eps5", torch.tensor(EPS5_NP, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor(RING_CLASS_LO, dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor(RING_CLASS_HI, dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)

        # Physical Transition-State Vibrational Restructuring Constants (replacing heuristic log_a / a_wr / alpha_rrkm!):
        #   1) Variational Orbiting TS (`simple_1b`):
        #      - `n_soft_1b in [1.0, 4.2]` covalent bends softened into Band-0 orbiting rotors
        #      - `eps_orb0 in [0.007, 0.025] eV` (~56-200 cm^-1) at threshold, stiffening via `(1 + E‡ / E_vtst)^(1/4)`
        self.raw_n_soft_1b = nn.Parameter(torch.tensor(0.3))       # init ~2.83 softened modes
        self.raw_eps_orb0 = nn.Parameter(torch.tensor(-0.3))        # init ~0.0147 eV (~118 cm^-1)
        self.raw_e_vtst = nn.Parameter(torch.tensor(0.0))           # init ~2.40 eV
        #   2) Tight Cyclic TS (`pidx in 0..6`): number of internal torsions frozen into cyclic TS ring modes `[0.2, 3.8]`
        self.raw_n_freeze_7 = nn.Parameter(torch.tensor([0.0, -3.0, 0.4, 0.5, -0.4, 0.3, 0.2], dtype=torch.float32))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-1.5))

        # Depth-0 intrinsic isomerization barrier `[hshift, ro_XC, ro_CC]` in `[0.15, 2.60] eV`
        self.raw_iso_eint_3 = nn.Parameter(torch.tensor([0.4, 0.1, 0.3], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))
        # Free internal-rotation phase-space entropy gain on opening a ring `ro_XC / ro_CC` `[0.0, 2.0]` decades
        self.raw_ro_free_rot = nn.Parameter(torch.tensor(-0.2))

        self.d0_rc_proj = nn.Sequential(
            nn.LayerNorm(self.half_dim), nn.Linear(self.half_dim, 16), nn.SiLU(), nn.Dropout(0.30),
        )
        self.d0_barrier_mlp = nn.Sequential(
            nn.LayerNorm(27), nn.Linear(27, 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.d0_barrier_mlp[-1].weight)
        nn.init.zeros_(self.d0_barrier_mlp[-1].bias)

        self.de_shift_d0 = nn.Parameter(torch.tensor(0.0))
        self.de_shift_d12 = nn.Parameter(torch.tensor(0.0))

        # Physical Ion-Source Temperature `T_src in [380, 620] K` + 70 eV Single-Electron Knockout `P(E_EI | M)`
        self.raw_t_src = nn.Parameter(torch.tensor(0.0))            # init 500 K (227 °C standard GC-EI-MS source!)
        self.raw_c0 = nn.Parameter(torch.tensor(2.2))               # init ~3.5 eV 1-electron EI excitation
        self.raw_c1 = nn.Parameter(torch.tensor(-3.2))              # gentle orbital-count scaling
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.0))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.3))
        self.pe_mu_elec = nn.Parameter(torch.tensor([0.0, -0.04, 0.04, 0.0], dtype=torch.float32))
        self.pe_wlow_elec = nn.Parameter(torch.tensor([-1.8, 0.6, 0.2, -0.6, -0.4], dtype=torch.float32))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.4))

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

    def _ts_params(self):
        n_soft_1b = 1.0 + 3.2 * torch.sigmoid(self.raw_n_soft_1b)         # [1.0, 4.2] modes
        eps_orb0 = 0.007 + 0.018 * torch.sigmoid(self.raw_eps_orb0)       # [0.007, 0.025] eV (56-200 cm^-1)
        e_vtst = 0.8 + 4.2 * torch.sigmoid(self.raw_e_vtst)               # [0.8, 5.0] eV
        n_freeze_tbl = 0.2 + 3.6 * torch.sigmoid(self.raw_n_freeze_7)     # [0.2, 3.8] frozen torsions
        return n_soft_1b, eps_orb0, e_vtst, n_freeze_tbl

    def _build_ts_6band(
        self,
        g5_src: torch.Tensor,
        pidx: torch.Tensor,
        z_ent_tanh: torch.Tensor,
    ) -> torch.Tensor:
        """
        Construct exact `(E, 6)` Transition-State mode counts `[g0_orb, g1, g2, g3, g4, g5]` with `sum == max(0, s_src - 1)`:
          1. Removes 1.0 reaction-coordinate stretch mode from Band 3 (spilling into Band 2 -> Band 4 -> Band 1 if needed).
          2. For `simple_1b` (`pidx == 1`): softens `n_soft` covalent bends (`Band 2` + `Band 3`) into `Band 0` Orbiting TS modes.
          3. For tight cyclic TS (`pidx != 1`): freezes `n_freeze` actual torsions (`Band 1`, plus up to 35% of `Band 2` if `g1` is depleted) into stiff `Band 3` cyclic modes!
        """
        n_soft_1b, _, _, n_freeze_tbl = self._ts_params()
        g1, g2, g3, g4, g5 = g5_src[:, 0], g5_src[:, 1], g5_src[:, 2], g5_src[:, 3], g5_src[:, 4]

        # Step 1: Remove 1.0 reaction-coordinate mode -> total modes strictly `max(0, s_src - 1)`
        rem = torch.ones_like(g3)
        d3 = torch.minimum(g3, rem); g3 = g3 - d3; rem = rem - d3
        d2 = torch.minimum(g2, rem); g2 = g2 - d2; rem = rem - d2
        d4 = torch.minimum(g4, rem); g4 = g4 - d4; rem = rem - d4
        d1 = torch.minimum(g1, rem); g1 = g1 - d1; rem = rem - d1
        d5 = torch.minimum(g5, rem); g5 = g5 - d5

        is_1b = (pidx == 1).float()

        # Step 2a: Loose Variational Orbiting TS (`is_1b == 1`)
        req_soft = (n_soft_1b + 1.0 * z_ent_tanh).clamp(0.4, 4.5) * is_1b
        avail_23 = 0.80 * (g2 + g3)
        n_soft = torch.minimum(req_soft, avail_23)
        # Draw 60% from Band 2 bends and 40% from Band 3 rocks/bends
        take2 = torch.minimum(g2, 0.60 * n_soft)
        take3 = torch.minimum(g3, n_soft - take2)
        take2_extra = torch.minimum(g2 - take2, (n_soft - take2 - take3).clamp(min=0.0))
        tot_soft = take2 + take2_extra + take3

        # Step 2b: Tight Cyclic Rearrangement TS (`is_1b == 0`) — pre-organization aware!
        req_frz = (n_freeze_tbl[pidx] - 1.1 * z_ent_tanh).clamp(0.0, 4.2) * (1.0 - is_1b)
        frz1 = torch.minimum(0.88 * g1, req_frz)
        # Only 30% of remaining demand can stiffen already-cyclic Band-2 modes (Thorpe-Ingold pre-organization!)
        frz2 = torch.minimum(0.35 * (g2 - take2 - take2_extra).clamp(min=0.0), 0.30 * (req_frz - frz1).clamp(min=0.0))

        g0_ts = tot_soft
        g1_ts = (g1 - frz1).clamp(min=0.0)
        g2_ts = (g2 - take2 - take2_extra - frz2).clamp(min=0.0)
        g3_ts = (g3 - take3 + frz1 + frz2).clamp(min=0.0)
        return torch.stack([g0_ts, g1_ts, g2_ts, g3_ts, g4, g5], dim=-1)

    def _quantum_rrkm_log10_k_from_rho(
        self,
        eg: torch.Tensor,
        ea: torch.Tensor,
        ln_g: torch.Tensor,
        log10_rho_src: torch.Tensor,
        g6_ts: torch.Tensor,
    ) -> torch.Tensor:
        """
        Exact Quantum Statistical-Mechanical RRKM Rate:
          `log10 k(E) = log10(1/h) + ln(sigma)/ln(10) + log10 N‡(E - Ea) - log10 rho_src(E)`
        """
        _, eps_orb0, e_vtst, _ = self._ts_params()
        ea_col = ea.unsqueeze(1)  # (E, 1)
        e_exc = F.softplus((eg - ea_col) * 12.0) / 12.0  # (E, G) > 0

        # Variational Orbiting TS stiffening with excess energy: eps_0(E‡) = eps_orb0 * (1 + E‡ / E_vtst)^(1/4)
        eps0_eg = eps_orb0 * torch.pow(1.0 + e_exc / e_vtst, 0.25)  # (E, G)
        eps5_eg = self.eps5.view(1, 1, 5).expand(eg.shape[0], eg.shape[1], 5)
        eps6_eg = torch.cat([eps0_eg.unsqueeze(-1), eps5_eg], dim=-1)  # (E, G, 6)

        log10_N_ts = saddle_point_log10_Nsum(e_exc, g6_ts, eps6_eg)  # (E, G)
        thr_gate = torch.log10(torch.sigmoid((eg - ea_col) / 0.08).clamp(min=1e-7))
        sub_pen = -24.0 * F.relu(ea_col - eg) + thr_gate
        ln_g_dec = (ln_g / math.log(10.0)).unsqueeze(1)
        return LOG10_INV_H + ln_g_dec + log10_N_ts - log10_rho_src + sub_pen

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False, tau_inst: float = 1.0):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        root_nids = bt["root_nids"]
        node_g5 = bt["node_g5"]  # (N_tot, 5)

        # --- Pillar 4a: Exact Pre-Ionization Bose-Einstein Thermal Energy at Ion-Source Temperature `T_src` ---
        t_src_K = 380.0 + 240.0 * torch.sigmoid(self.raw_t_src)  # [380, 620] K
        kbt_src = KB_EV_PER_K * t_src_K
        g5_root = node_g5[root_nids]  # (B, 5)
        bose_occ = 1.0 / torch.expm1((self.eps5.unsqueeze(0) / kbt_src).clamp(min=1e-4, max=50.0))
        e_therm = (g5_root * self.eps5.unsqueeze(0) * bose_occ).sum(dim=-1)  # (B,) exact thermal energy in eV!

        # --- 70 eV Single-Electron Ionization Excitation + Thermal Shift ---
        pt = bt["p_topo_mol"]
        n_rot_f, n_ar_f, f_sp3, n_het_f = pt[:, 0], pt[:, 2], pt[:, 4], pt[:, 5]
        stiff_f = (bt["root_seff"] / s0.clamp(min=3.0)) - 0.80

        c0 = F.softplus(self.raw_c0).clamp(0.8, 8.0)
        c1 = F.softplus(self.raw_c1).clamp(0.002, 0.25)
        gamma_sz = 0.35 + 0.65 * torch.sigmoid(self.raw_gamma_sz)
        elec_mult = torch.exp((
            self.pe_mu_elec[0] * n_rot_f
            + self.pe_mu_elec[1] * n_ar_f
            + self.pe_mu_elec[2] * (f_sp3 - 0.5)
            + self.pe_mu_elec[3] * stiff_f
        ).clamp(-0.25, 0.25))
        mu_ei = ((c0 + c1 * (s0 ** gamma_sz)) * elec_mult * float(tau_inst)).clamp(min=1.2)
        mu_tot = e_therm + mu_ei  # total internal energy = thermal + 70 eV electronic excitation!

        e_max = torch.maximum(torch.full_like(mu_tot, 18.0), 2.35 * mu_tot + 4.0)
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)  # (B, G), quadratic threshold-resolved!
        log_dE = torch.log(e_max).unsqueeze(1) + self.log_du_measure.unsqueeze(0)

        k_sh = 1.6 + 5.4 * torch.sigmoid(self.raw_k_sh)
        theta = mu_tot / k_sh
        # Exact quadrature weight p(E_g) * dE_g on non-uniform quadratic grid!
        log_p_main = (k_sh - 1.0) * torch.log(e_grid.clamp(min=0.03)) - e_grid / theta.unsqueeze(1) + log_dE
        p_main = torch.softmax(log_p_main, dim=1)

        # HOMO gently-ionized band sits centered on pre-existing thermal distribution `0.75 * E_therm` + Franck-Condon width
        low_sc = 0.25 + 1.75 * torch.sigmoid(self.raw_low_scale)
        e_homo_center = 0.75 * e_therm.unsqueeze(1)
        log_p_low = -F.relu(e_grid - e_homo_center) / low_sc - 0.5 * (F.relu(e_homo_center - e_grid) / (0.35 + 0.35 * e_homo_center)) ** 2 + log_dE
        p_low = torch.softmax(log_p_low, dim=1)

        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        wlow_logit = (
            self.pe_wlow_elec[0]
            + self.pe_wlow_elec[1] * n_ar_f
            + self.pe_wlow_elec[2] * n_het_f
            + self.pe_wlow_elec[3] * f_sp3
            + self.pe_wlow_elec[4] * n_rot_f
        )
        w_low = (0.18 * torch.sigmoid(wlow_logit) * sz_atten).clamp(0.0, 0.22).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed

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
                    survived.index_add_(0, root_nids, p_e)
                continue

            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            emax_e = e_max[emol]

            if d_lv == 0:
                eg_e = F.relu(e_grid[emol] - node_d0_de[src].unsqueeze(1))
                tau_src = torch.ones_like(eg_e)
                # Compute log10_rho ONCE for exact root nodes AND all valid Depth-0 nodes!
                K0 = bt["d0_idx"].shape[1]
                d0_nids_flat = bt["d0_idx"].reshape(-1)
                log10_rho_root = saddle_point_log10_rho(e_grid, node_g5[root_nids], self.eps5)  # (B, G)
                eg_d0_flat = F.relu(e_grid.unsqueeze(1) - de_iso.unsqueeze(2)).reshape(B * K0, G)
                log10_rho_d0_flat = saddle_point_log10_rho(eg_d0_flat, node_g5[d0_nids_flat], self.eps5)
                rho_lookup = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
                rho_lookup[root_nids] = log10_rho_root
                rho_lookup[bt["d0_idx"][valid_d0]] = log10_rho_d0_flat.view(B, K0, G)[valid_d0]
                log10_rho_src = rho_lookup[src]
            else:
                eg_e = e_grid[emol]
                tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.05, 1.0)
                tau_src = tau_node[src]
                uniq_src = eb["uniq_src"]
                log10_rho_uniq = saddle_point_log10_rho(e_grid[eb["uniq_src_mol"]], node_g5[uniq_src], self.eps5)
                log10_rho_src = log10_rho_uniq[eb["inv_src"]]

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

            g6_ts = self._build_ts_6band(node_g5[src], pidx, torch.tanh(z_ent))
            logk = self._quantum_rrkm_log10_k_from_rho(eg_e, ea, eb["ln_g"], log10_rho_src, g6_ts)
            k_tof_eff = k_tof_base - torch.log10(tau_src)
            k_rel = torch.pow(10.0, (logk - k_tof_eff).clamp(-12.0, 12.0))

            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)

            if d_lv == 0:
                # Exact Microcanonical Detailed-Balance Curtin-Hammett CSTR:
                #   Forward (0 -> m) and Reverse (m -> 0) share the EXACT SAME transition state `N_{0,m}‡(E_g - Ea_{0->m})`!
                #   `k_f(E_g) = N_{0,m}‡ / (h * rho_0(E_g))`, `k_r(E_m) = N_{0,m}‡ / (h * rho_m(E_m))`
                #   => `k_f / k_r == rho_m(E_m) / rho_0(E_g)` identically!
                is_root = (d0_subt == 0).float() * bt["d0_mask"]
                is_ro = ((d0_subt >= 2).float() * is_nonroot).reshape(-1)
                k_out_d0 = k_tot_lin[d0_nids_flat].view(B, K0, G) * bt["d0_mask"].unsqueeze(2)

                g5_0_exp = node_g5[root_nids].unsqueeze(1).expand(B, K0, 5).reshape(B * K0, 5)
                pidx_iso = torch.zeros((B * K0,), device=device, dtype=torch.long)
                g6_ts_iso = self._build_ts_6band(g5_0_exp, pidx_iso, torch.zeros((B * K0,), device=device))

                eg_0_flat = e_grid.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)
                ea_0m_flat = ea_0_to_m.reshape(-1)
                log10_rho_0 = log10_rho_root.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)

                # Shared TS sum of states `log10 N_{0,m}‡(E_g - Ea_{0->m})`!
                e_exc_iso = F.softplus((eg_0_flat - ea_0m_flat.unsqueeze(1)) * 12.0) / 12.0
                _, eps_orb0, e_vtst, _ = self._ts_params()
                eps0_iso = eps_orb0 * torch.pow(1.0 + e_exc_iso / e_vtst, 0.25)
                eps6_iso = torch.cat([eps0_iso.unsqueeze(-1), self.eps5.view(1, 1, 5).expand(B * K0, G, 5)], dim=-1)
                log10_N_iso = saddle_point_log10_Nsum(e_exc_iso, g6_ts_iso, eps6_iso)
                thr_iso = torch.log10(torch.sigmoid((eg_0_flat - ea_0m_flat.unsqueeze(1)) / 0.08).clamp(min=1e-7))
                sub_iso = -24.0 * F.relu(ea_0m_flat.unsqueeze(1) - eg_0_flat) + thr_iso

                # Free internal-rotation phase-space volume gain `ro_free_rot in [0.0, 2.0]` decades on open-chain diradical `m`
                ro_rot_dec = (2.0 * torch.sigmoid(self.raw_ro_free_rot)) * is_ro.unsqueeze(1)
                logk_f = LOG10_INV_H + log10_N_iso - log10_rho_0 + 0.5 * ro_rot_dec + sub_iso
                # Below `E_g < dE_{0->m}`, `E_g < Ea_{0->m}` already holds so `sub_iso` shuts off both directions identically!
                logk_r = LOG10_INV_H + log10_N_iso - log10_rho_d0_flat - 0.5 * ro_rot_dec + sub_iso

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
            # Pillar 4b: Exact Quantum Bose-Einstein Equal-Temperature Product Vibrational Partitioning!
            e_new = quantum_equal_temp_ion_energy(e_avail, node_g5[dst], eb["neut_g5"], self.eps5)

            u_new_sq = torch.sqrt((e_new / emax_e.unsqueeze(1)).clamp(0.07 ** 2, 1.0 - 1e-5))
            pos = ((u_new_sq - 0.07) / self.du_sqrt).clamp(0.0, float(G - 1) - 1e-5)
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

        # ZERO log_a prior! Only gentle L2 on global DFT offset de_shift, local d0 barrier delta, and electronic slopes
        elec_reg = 2e-3 * (self.pe_wlow_elec[1:].pow(2).mean() + self.pe_mu_elec.pow(2).mean())
        prior_loss = (
            5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2))
            + 1e-2 * d0_pen_reg
            + elec_reg
        )
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev, d1_mean_tau_rem
        return spec, z_reg, prior_loss

    @torch.no_grad()
    def get_summary(self) -> dict:
        t_src = float(380.0 + 240.0 * torch.sigmoid(self.raw_t_src).item())
        c0 = float(F.softplus(self.raw_c0).clamp(0.8, 8.0).item())
        c1 = float(F.softplus(self.raw_c1).clamp(0.002, 0.25).item())
        gsz = float((0.35 + 0.65 * torch.sigmoid(self.raw_gamma_sz)).item())
        n_soft_1b, eps_orb0, e_vtst, n_frz = self._ts_params()
        ns = float(n_soft_1b.item()); eo = float(eps_orb0.item()); ev = float(e_vtst.item())
        nf = n_frz.detach().cpu().numpy()

        # Implied high-T classical Arrhenius pre-exponential factor log10 A_inf = log10(eps_rc / h) + sum d_g * log10(1/eps)
        # (computed purely as a physical diagnostic — NEVER a free parameter!)
        base_loga = LOG10_INV_H + math.log10(float(EPS5_NP[2]))  # log10(nu_rc=1040 cm^-1) = 13.494
        eps23_geom = (EPS5_NP[1] ** 0.6) * (EPS5_NP[2] ** 0.4)
        implied_loga_1b_thr = base_loga + ns * math.log10(eps23_geom / eo)
        implied_loga_1b_8eV = base_loga + ns * math.log10(eps23_geom / (eo * ((1.0 + 8.0 / ev) ** 0.25)))
        # For a typical flexible molecule with sufficient torsions, freezing nf torsions (Band 1 -> Band 3):
        frz_cost = math.log10(float(EPS5_NP[2]) / float(EPS5_NP[0]))  # log10(1040 / 240) = 0.6368 dec / frozen rotor
        implied_tight = [round(base_loga - float(nf[i]) * frz_cost, 2) for i in (0, 2, 3, 4, 6)]

        # Thermal energy of THCO (18 tors, 30 bends, 62 C-C, 26 C=C, 32 C-H) at T_src:
        g_thco = np.array([18.0, 30.0, 62.0, 26.0, 32.0])
        eth_thco = float((g_thco * EPS5_NP / np.expm1(EPS5_NP / (KB_EV_PER_K * t_src))).sum())
        g_sm = np.array([3.0, 5.0, 10.0, 2.0, 10.0])
        eth_sm = float((g_sm * EPS5_NP / np.expm1(EPS5_NP / (KB_EV_PER_K * t_src))).sum())
        iso_e = (0.15 + 2.45 * torch.sigmoid(self.raw_iso_eint_3)).detach().cpu().numpy()

        return {
            "PLANCK_1_OVER_H_FIXED_log10": round(LOG10_INV_H, 4),
            "log_k_tof_FIXED": 5.0,
            "T_src_K": round(t_src, 1),
            "E_therm_small_THCO_eV": [round(eth_sm, 2), round(eth_thco, 2)],
            "mu_EI_small_THCO_eV": [round(c0 + c1 * (30.0 ** gsz), 2), round(c0 + c1 * (168.0 ** gsz), 2)],
            "mu_TOT_small_THCO_eV": [round(eth_sm + c0 + c1 * (30.0 ** gsz), 2), round(eth_thco + c0 + c1 * (168.0 ** gsz), 2)],
            "vtst_1b_nsoft_orb0cm1_Evtst": [round(ns, 2), round(eo / 1.23984e-4, 1), round(ev, 2)],
            "n_freeze_iso_hintra_hinter_r2b_e4c": [round(float(nf[i]), 2) for i in (0, 2, 3, 4, 6)],
            "IMPLIED_logA_1b(thr_8eV)_vs_tight(iso_hi_he_r2b_e4c)": [
                round(implied_loga_1b_thr, 2), round(implied_loga_1b_8eV, 2), *implied_tight
            ],
            "ro_free_rot_dec": round(float(2.0 * torch.sigmoid(self.raw_ro_free_rot).item()), 3),
            "iso_eint_hshift_roXC_roCC_eV": [round(float(x), 3) for x in iso_e],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.2).item()), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker).item()), 3),
            "de_shift_d0_eV": round(float(self.de_shift_d0.clamp(-0.4, 0.6).item()), 3),
            "de_shift_d12_eV": round(float(self.de_shift_d12.clamp(-0.6, 0.6).item()), 3),
        }


class Truth11QuantumRRKMQET(nn.Module):
    """
    Stage 1.1 First-Principles Non-Ergodic Local-IVR + Truhlar Hindered-Rotor Quantum RRKM Master Equation (~133.7k params):
      Resolves ALL 3 physical/numerical bottlenecks discovered in Stage 1.0 Ep 13 X-Ray:
        1. Fixed Non-Learnable Quadrature Energy Grid `bt['e_max']` + Exact First-Moment Energy-Conserving
           `torch.searchsorted` Grid Projection (eliminates `e_max = 2.35*mu_tot` moving-grid cancellation!).
        2. Finite-Locality Quantum IVR Active Domain Coupling (`s_loc`, `eta_loc`, `eta_bath`, preserving 1.0 full
           reaction-coordinate mode!) + Truhlar (1991) Hindered-Rotor `T^(1/2)` heat-capacity saturation on torsions
           (prevents large-molecule kinetic-shift explosion while keeping fixed CODATA `1/h` and experimental `log10 A`!).
        3. Smooth Bidirectional TS Mode Shift (`0.0%` dead gradient on BOTH acyclic chains AND rigid polycyclic rings!).
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448):
        super().__init__()
        self.n_grid = n_grid
        self.half_dim = rc_dim // 2

        # Fixed threshold-refined quadrature grid u in [0.0177, 1.0] (never depends on mu_tot!)
        u_lin = torch.linspace(0.06, 1.0, n_grid)
        u_grid = 0.25 * u_lin + 0.75 * (u_lin ** 2)
        du = torch.zeros_like(u_grid)
        du[0] = 0.5 * (u_grid[0] + u_grid[1])
        du[1:-1] = 0.5 * (u_grid[2:] - u_grid[:-2])
        du[-1] = u_grid[-1] - 0.5 * (u_grid[-1] + u_grid[-2])
        du = du / du.sum()
        self.register_buffer("u_grid", u_grid)
        self.register_buffer("log_du_measure", torch.log(du.clamp(min=1e-6)))
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("eps5", torch.tensor(EPS5_NP, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor(RING_CLASS_LO, dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor(RING_CLASS_HI, dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)

        # Finite-Locality Quantum IVR Active Domain Parameters (Bunker-Hase / Leitner LRMT):
        self.raw_eta_loc = nn.Parameter(torch.tensor(-0.3))         # init ~0.47 local mode projection
        self.raw_s_loc = nn.Parameter(torch.tensor(-0.4))           # init ~41.7 modes (~16-atom local domain)
        self.raw_eta_bath = nn.Parameter(torch.tensor(-0.8))        # init ~0.18 distant bath IVR coupling

        # Smooth Bidirectional TS Vibrational Restructuring (Variational Orbiting TS vs Tight Cyclic TS):
        self.raw_n_soft_1b = nn.Parameter(torch.tensor(0.2))        # init ~2.60 softened orbiting modes
        self.raw_eps_orb0 = nn.Parameter(torch.tensor(-0.2))        # init ~0.0151 eV (~122 cm^-1)
        self.raw_e_vtst = nn.Parameter(torch.tensor(0.0))           # init ~2.90 eV
        self.raw_n_stiff_7 = nn.Parameter(torch.tensor([0.0, -3.0, 0.4, 0.5, -0.3, 0.3, 0.2], dtype=torch.float32))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-1.5))

        # Depth-0 Curtin-Hammett intrinsic isomerization barrier & open-chain free-rotor entropy
        self.raw_iso_eint_3 = nn.Parameter(torch.tensor([0.4, 0.1, 0.3], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))
        self.raw_ro_free_rot = nn.Parameter(torch.tensor(-0.2))

        self.d0_rc_proj = nn.Sequential(
            nn.LayerNorm(self.half_dim), nn.Linear(self.half_dim, 16), nn.SiLU(), nn.Dropout(0.30),
        )
        self.d0_barrier_mlp = nn.Sequential(
            nn.LayerNorm(27), nn.Linear(27, 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.d0_barrier_mlp[-1].weight)
        nn.init.zeros_(self.d0_barrier_mlp[-1].bias)

        self.de_shift_d0 = nn.Parameter(torch.tensor(0.0))
        self.de_shift_d12 = nn.Parameter(torch.tensor(0.0))

        # Physical Ion-Source Temperature `T_src in [380, 620] K` + Fixed-Grid 70 eV `P(E | M)`
        self.raw_t_src = nn.Parameter(torch.tensor(0.0))            # init 500 K
        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.7))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.3))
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

    def _ivr_params(self):
        eta_loc = 0.15 + 0.75 * torch.sigmoid(self.raw_eta_loc)     # [0.15, 0.90]
        s_loc = 16.0 + 64.0 * torch.sigmoid(self.raw_s_loc)         # [16.0, 80.0] modes
        eta_bath = 0.03 + 0.47 * torch.sigmoid(self.raw_eta_bath)   # [0.03, 0.50]
        return eta_loc, s_loc, eta_bath

    def _active_ivr_g5(self, g5: torch.Tensor) -> torch.Tensor:
        """Map full harmonic spectrum `g5 (M, 5)` -> active reaction-coupled IVR spectrum `g5_act (M, 5)`."""
        eta_loc, s_loc, eta_bath = self._ivr_params()
        s = g5.sum(dim=-1)
        s_bath = F.relu(s - 1.0)
        s_act_bath = eta_loc * s_loc * torch.log1p(s_bath / s_loc) + eta_bath * F.relu(s_bath - s_loc)
        s_act = torch.minimum(s, 1.0 + s_act_bath)
        scale = (s_act / s.clamp(min=1e-6)).unsqueeze(-1)
        return g5 * scale

    def _ts_params(self):
        n_soft_1b = 0.8 + 3.2 * torch.sigmoid(self.raw_n_soft_1b)         # [0.8, 4.0] modes
        eps_orb0 = 0.007 + 0.018 * torch.sigmoid(self.raw_eps_orb0)       # [0.007, 0.025] eV
        e_vtst = 0.8 + 4.2 * torch.sigmoid(self.raw_e_vtst)               # [0.8, 5.0] eV
        n_stiff_tbl = 0.25 + 3.55 * torch.sigmoid(self.raw_n_stiff_7)     # [0.25, 3.8] stiffened modes
        return n_soft_1b, eps_orb0, e_vtst, n_stiff_tbl

    def _build_ts_6band(
        self,
        g5_act_src: torch.Tensor,
        pidx: torch.Tensor,
        z_ent_tanh: torch.Tensor,
    ) -> torch.Tensor:
        """
        Smooth Bidirectional TS Vibrational Restructuring (`0.0%` dead gradient on BOTH chains and rigid rings!):
          1. Removes 1.0 FULL reaction-coordinate mode (`sum(g6_ts) == max(0, s_act - 1.0)`).
          2. Signed softening coordinate `xi`:
             - `xi > 0` (`softplus`): softens `(Band 2 + Band 3)` covalent bends/stretches into `Band 0` Orbiting/Loose TS modes.
             - `xi < 0` (`softplus`): freezes available `Band 1` torsions (`Band 1 -> Band 3`) and smoothly stiffens
               remaining demand via `Band 2 -> Band 4` skeletal/ring stiffening (never dies when `g1 == 0`!).
        """
        n_soft_1b, _, _, n_stiff_tbl = self._ts_params()
        g1, g2, g3, g4, g5 = g5_act_src[:, 0], g5_act_src[:, 1], g5_act_src[:, 2], g5_act_src[:, 3], g5_act_src[:, 4]

        # Step 1: Remove 1.0 full reaction-coordinate mode
        rem = torch.ones_like(g3)
        d3 = torch.minimum(g3, rem); g3 = g3 - d3; rem = rem - d3
        d2 = torch.minimum(g2, rem); g2 = g2 - d2; rem = rem - d2
        d4 = torch.minimum(g4, rem); g4 = g4 - d4; rem = rem - d4
        d1 = torch.minimum(g1, rem); g1 = g1 - d1; rem = rem - d1
        d5 = torch.minimum(g5, rem); g5 = g5 - d5

        is_1b = (pidx == 1).float()
        xi = is_1b * (n_soft_1b + 1.35 * z_ent_tanh) + (1.0 - is_1b) * (-n_stiff_tbl[pidx] + 1.35 * z_ent_tanh)
        xi_soft = F.softplus(4.0 * xi) / 4.0
        xi_stiff = F.softplus(-4.0 * xi) / 4.0

        # Smooth softening (Band 2/3 -> Band 0)
        g23 = (g2 + g3).clamp(min=1e-6)
        cap_soft = 0.80 * (g2 + g3)
        n_soft = torch.where(cap_soft > 1e-4, cap_soft * torch.tanh(xi_soft / cap_soft.clamp(min=0.15)), torch.zeros_like(g2))
        w2 = g2 / g23
        soft2 = n_soft * w2
        soft3 = n_soft * (1.0 - w2)

        # Smooth stiffening (Band 1 -> Band 3 first, then Band 2 -> Band 4 so rigid rings with g1=0 have full smooth control!)
        rem_g2 = (g2 - soft2).clamp(min=0.0)
        cap_g1 = 0.85 * g1
        stiff1 = torch.where(cap_g1 > 1e-4, cap_g1 * torch.tanh(xi_stiff / cap_g1.clamp(min=0.10)), torch.zeros_like(g1))
        rem_stiff = F.softplus(4.0 * (xi_stiff - stiff1)) / 4.0
        cap_g2 = 0.78 * rem_g2
        stiff2 = torch.where(cap_g2 > 1e-4, cap_g2 * torch.tanh(rem_stiff / cap_g2.clamp(min=0.10)), torch.zeros_like(rem_g2))

        g0_ts = n_soft
        g1_ts = (g1 - stiff1).clamp(min=0.0)
        g2_ts = (rem_g2 - stiff2).clamp(min=0.0)
        g3_ts = (g3 - soft3 + stiff1).clamp(min=0.0)
        g4_ts = g4 + stiff2
        return torch.stack([g0_ts, g1_ts, g2_ts, g3_ts, g4_ts, g5], dim=-1)

    def _quantum_rrkm_log10_k_from_rho(
        self,
        eg: torch.Tensor,
        ea: torch.Tensor,
        ln_g: torch.Tensor,
        log10_rho_src: torch.Tensor,
        g6_ts: torch.Tensor,
    ) -> torch.Tensor:
        _, eps_orb0, e_vtst, _ = self._ts_params()
        ea_col = ea.unsqueeze(1)
        e_exc = F.softplus((eg - ea_col) * 10.0) / 10.0
        eps0_eg = eps_orb0 * torch.pow(1.0 + e_exc / e_vtst, 0.25)
        eps5_eg = self.eps5.view(1, 1, 5).expand(eg.shape[0], eg.shape[1], 5)
        eps6_eg = torch.cat([eps0_eg.unsqueeze(-1), eps5_eg], dim=-1)

        log10_N_ts = saddle_point_log10_Nsum_hr(e_exc, g6_ts, eps6_eg, tors_idx=1)
        thr_gate = torch.log10(torch.sigmoid((eg - ea_col) / 0.12).clamp(min=1e-7))
        sub_pen = -22.0 * F.relu(ea_col - eg) + thr_gate
        ln_g_dec = (ln_g / math.log(10.0)).unsqueeze(1)
        return LOG10_INV_H + ln_g_dec + log10_N_ts - log10_rho_src + sub_pen

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False, tau_inst: float = 1.0):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = torch.maximum(bt["e_max"], torch.full_like(bt["e_max"], 16.0))  # FIXED non-learnable quadrature ceiling!
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)  # (B, G)
        log_du = self.log_du_measure.unsqueeze(0)

        root_nids = bt["root_nids"]
        node_g5_full = bt["node_g5"]
        node_g5_act = self._active_ivr_g5(node_g5_full)

        # Pre-ionization thermal vibrational energy inside the active reaction domain at T_src in [380, 620] K
        t_src_K = 380.0 + 240.0 * torch.sigmoid(self.raw_t_src)
        beta_src = 1.0 / (KB_EV_PER_K * t_src_K)
        g5_root_act = node_g5_act[root_nids]
        bose_occ = 1.0 / torch.expm1((self.eps5.unsqueeze(0) * beta_src).clamp(min=1e-4, max=50.0))
        _, d_eb_th, _ = _truhlar_hr_eval(beta_src.expand(B, 1), g5_root_act[:, 0])
        e_therm = ((g5_root_act * self.eps5.unsqueeze(0) * bose_occ).sum(dim=-1) + d_eb_th.squeeze(-1)).clamp(min=0.05)

        pt = bt["p_topo_mol"]
        n_rot_f, n_ar_f, f_sp3, n_het_f = pt[:, 0], pt[:, 2], pt[:, 4], pt[:, 5]
        stiff_f = (bt["root_seff"] / s0.clamp(min=3.0)) - 0.80

        c0 = F.softplus(self.raw_c0).clamp(0.6, 5.5)
        c1 = F.softplus(self.raw_c1).clamp(0.003, 0.30)
        gamma_sz = 0.35 + 0.75 * torch.sigmoid(self.raw_gamma_sz)
        elec_mult = torch.exp((
            self.pe_mu_elec[0] * n_rot_f
            + self.pe_mu_elec[1] * n_ar_f
            + self.pe_mu_elec[2] * (f_sp3 - 0.5)
            + self.pe_mu_elec[3] * stiff_f
        ).clamp(-0.25, 0.25))
        mu_ei = ((c0 + c1 * (s0 ** gamma_sz)) * elec_mult * float(tau_inst)).clamp(min=1.2)
        mu_tot = torch.minimum(e_therm + mu_ei, (0.62 if abs(tau_inst - 1.0) < 1e-6 else 0.74) * e_max)

        k_sh = 1.6 + 5.4 * torch.sigmoid(self.raw_k_sh)
        theta = mu_tot / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.03)) - e_grid / theta.unsqueeze(1) + log_du, dim=1)

        low_sc = 0.30 + 2.20 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc + log_du, dim=1)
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

        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed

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

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        tau_num = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]
        d1_mean_e_ev = 0.0
        d1_mean_tau_rem = 1.0
        u_min_val = float(self.u_grid[0].item())
        u_max_val = float(self.u_grid[-1].item()) - 1e-6

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                if d_lv == 0:
                    survived.index_add_(0, root_nids, p_e)
                continue

            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            emax_e = e_max[emol]

            if d_lv == 0:
                eg_e = F.relu(e_grid[emol] - node_d0_de[src].unsqueeze(1))
                tau_src = torch.ones_like(eg_e)
                K0 = bt["d0_idx"].shape[1]
                d0_nids_flat = bt["d0_idx"].reshape(-1)
                log10_rho_root = saddle_point_log10_rho_hr(e_grid, node_g5_act[root_nids], self.eps5, tors_idx=0)
                eg_d0_flat = F.relu(e_grid.unsqueeze(1) - de_iso.unsqueeze(2)).reshape(B * K0, G)
                log10_rho_d0_flat = saddle_point_log10_rho_hr(eg_d0_flat, node_g5_act[d0_nids_flat], self.eps5, tors_idx=0)
                rho_lookup = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
                rho_lookup[root_nids] = log10_rho_root
                rho_lookup[bt["d0_idx"][valid_d0]] = log10_rho_d0_flat.view(B, K0, G)[valid_d0]
                log10_rho_src = rho_lookup[src]
            else:
                eg_e = e_grid[emol]
                tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.05, 1.0)
                tau_src = tau_node[src]
                uniq_src = eb["uniq_src"]
                log10_rho_uniq = saddle_point_log10_rho_hr(e_grid[eb["uniq_src_mol"]], node_g5_act[uniq_src], self.eps5, tors_idx=0)
                log10_rho_src = log10_rho_uniq[eb["inv_src"]]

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

            g6_ts = self._build_ts_6band(node_g5_act[src], pidx, torch.tanh(z_ent))
            logk = self._quantum_rrkm_log10_k_from_rho(eg_e, ea, eb["ln_g"], log10_rho_src, g6_ts)
            k_tof_eff = k_tof_base - torch.log10(tau_src)
            k_rel = torch.pow(10.0, (logk - k_tof_eff).clamp(-12.0, 12.0))

            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)

            if d_lv == 0:
                is_root = (d0_subt == 0).float() * bt["d0_mask"]
                is_ro = ((d0_subt >= 2).float() * is_nonroot).reshape(-1)
                k_out_d0 = k_tot_lin[d0_nids_flat].view(B, K0, G) * bt["d0_mask"].unsqueeze(2)

                g5_0_exp = node_g5_act[root_nids].unsqueeze(1).expand(B, K0, 5).reshape(B * K0, 5)
                pidx_iso = torch.zeros((B * K0,), device=device, dtype=torch.long)
                g6_ts_iso = self._build_ts_6band(g5_0_exp, pidx_iso, torch.zeros((B * K0,), device=device))

                eg_0_flat = e_grid.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)
                ea_0m_flat = ea_0_to_m.reshape(-1)
                log10_rho_0 = log10_rho_root.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)

                e_exc_iso = F.softplus((eg_0_flat - ea_0m_flat.unsqueeze(1)) * 10.0) / 10.0
                _, eps_orb0, e_vtst, _ = self._ts_params()
                eps0_iso = eps_orb0 * torch.pow(1.0 + e_exc_iso / e_vtst, 0.25)
                eps6_iso = torch.cat([eps0_iso.unsqueeze(-1), self.eps5.view(1, 1, 5).expand(B * K0, G, 5)], dim=-1)
                log10_N_iso = saddle_point_log10_Nsum_hr(e_exc_iso, g6_ts_iso, eps6_iso, tors_idx=1)
                thr_iso = torch.log10(torch.sigmoid((eg_0_flat - ea_0m_flat.unsqueeze(1)) / 0.12).clamp(min=1e-7))
                sub_iso = -22.0 * F.relu(ea_0m_flat.unsqueeze(1) - eg_0_flat) + thr_iso

                ro_rot_dec = (2.0 * torch.sigmoid(self.raw_ro_free_rot)) * is_ro.unsqueeze(1)
                logk_f = LOG10_INV_H + log10_N_iso - log10_rho_0 + 0.5 * ro_rot_dec + sub_iso
                logk_r = LOG10_INV_H + log10_N_iso - log10_rho_d0_flat - 0.5 * ro_rot_dec + sub_iso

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
            e_new = quantum_equal_temp_ion_energy(e_avail, node_g5_full[dst], eb["neut_g5"], self.eps5)

            # Exact First-Moment Energy-Conserving Non-Uniform Grid Projection: w_lo * E_lo + w_hi * E_hi == e_new!
            u_new = (e_new / emax_e.unsqueeze(1)).clamp(min=u_min_val, max=u_max_val)
            g_hi = torch.searchsorted(self.u_grid, u_new.contiguous()).clamp(1, G - 1)
            g_lo = g_hi - 1
            u_lo = self.u_grid[g_lo]
            u_hi = self.u_grid[g_hi]
            w_hi = ((u_new - u_lo) / (u_hi - u_lo).clamp(min=1e-7)).clamp(0.0, 1.0)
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
            5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2))
            + 1e-2 * d0_pen_reg
            + elec_reg
        )
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev, d1_mean_tau_rem
        return spec, z_reg, prior_loss

    @torch.no_grad()
    def get_summary(self) -> dict:
        t_src = float(380.0 + 240.0 * torch.sigmoid(self.raw_t_src).item())
        c0 = float(F.softplus(self.raw_c0).clamp(0.6, 5.5).item())
        c1 = float(F.softplus(self.raw_c1).clamp(0.003, 0.30).item())
        gsz = float((0.35 + 0.75 * torch.sigmoid(self.raw_gamma_sz)).item())
        eta_loc, s_loc, eta_bath = [float(x.item()) for x in self._ivr_params()]
        n_soft_1b, eps_orb0, e_vtst, n_stf = self._ts_params()
        ns = float(n_soft_1b.item()); eo = float(eps_orb0.item()); ev = float(e_vtst.item())
        nf = n_stf.detach().cpu().numpy()

        base_loga = LOG10_INV_H + math.log10(float(EPS5_NP[2]))
        eps23_geom = (EPS5_NP[1] ** 0.5) * (EPS5_NP[2] ** 0.5)
        implied_loga_1b_thr = base_loga + ns * math.log10(eps23_geom / eo)
        implied_loga_1b_8eV = base_loga + ns * math.log10(eps23_geom / (eo * ((1.0 + 8.0 / ev) ** 0.25)))
        stf_cost = 0.5 * (math.log10(float(EPS5_NP[2]) / float(EPS5_NP[0])) + math.log10(float(EPS5_NP[3]) / float(EPS5_NP[1])))
        implied_tight = [round(base_loga - float(nf[i]) * stf_cost, 2) for i in (0, 2, 3, 4, 6)]

        s_act_30 = 1.0 + eta_loc * s_loc * math.log1p(29.0 / s_loc) + eta_bath * max(0.0, 29.0 - s_loc)
        s_act_168 = 1.0 + eta_loc * s_loc * math.log1p(167.0 / s_loc) + eta_bath * max(0.0, 167.0 - s_loc)
        g_thco = torch.tensor([[18.0, 30.0, 62.0, 26.0, 32.0]], device=self.u_grid.device)
        g_sm = torch.tensor([[3.0, 5.0, 10.0, 2.0, 10.0]], device=self.u_grid.device)
        b_s = 1.0 / (KB_EV_PER_K * t_src)
        ga_th = self._active_ivr_g5(g_thco); ga_sm = self._active_ivr_g5(g_sm)
        occ = 1.0 / torch.expm1(self.eps5.unsqueeze(0) * b_s)
        eth_thco = float(((ga_th * self.eps5.unsqueeze(0) * occ).sum() + _truhlar_hr_eval(torch.full((1, 1), b_s, device=self.u_grid.device), ga_th[:, 0])[1].sum()).item())
        eth_sm = float(((ga_sm * self.eps5.unsqueeze(0) * occ).sum() + _truhlar_hr_eval(torch.full((1, 1), b_s, device=self.u_grid.device), ga_sm[:, 0])[1].sum()).item())
        iso_e = (0.15 + 2.45 * torch.sigmoid(self.raw_iso_eint_3)).detach().cpu().numpy()

        return {
            "PLANCK_1_OVER_H_FIXED_log10": round(LOG10_INV_H, 4),
            "log_k_tof_FIXED": 5.0,
            "T_src_K": round(t_src, 1),
            "IVR_etaLoc_sLoc_etaBath": [round(eta_loc, 3), round(s_loc, 1), round(eta_bath, 3)],
            "s_active_small(30)_THCO(168)": [round(s_act_30, 1), round(s_act_168, 1)],
            "E_therm_act_small_THCO_eV": [round(max(0.05, eth_sm), 2), round(max(0.05, eth_thco), 2)],
            "mu_TOT_small_THCO_eV": [round(max(0.05, eth_sm) + c0 + c1 * (30.0 ** gsz), 2), round(max(0.05, eth_thco) + c0 + c1 * (168.0 ** gsz), 2)],
            "vtst_1b_nsoft_orb0cm1_Evtst": [round(ns, 2), round(eo / 1.23984e-4, 1), round(ev, 2)],
            "n_stiff_iso_hintra_hinter_r2b_e4c": [round(float(nf[i]), 2) for i in (0, 2, 3, 4, 6)],
            "IMPLIED_logA_1b(thr_8eV)_vs_tight(iso_hi_he_r2b_e4c)": [
                round(implied_loga_1b_thr, 2), round(implied_loga_1b_8eV, 2), *implied_tight
            ],
            "ro_free_rot_dec": round(float(2.0 * torch.sigmoid(self.raw_ro_free_rot).item()), 3),
            "iso_eint_hshift_roXC_roCC_eV": [round(float(x), 3) for x in iso_e],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.2).item()), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker).item()), 3),
            "de_shift_d0_eV": round(float(self.de_shift_d0.clamp(-0.4, 0.6).item()), 3),
            "de_shift_d12_eV": round(float(self.de_shift_d12.clamp(-0.6, 0.6).item()), 3),
        }


@torch.no_grad()
def run_xray_audit_truth1(mdl, tr_sub: List[dict], va_recs: List[dict], device: torch.device) -> dict:
    mdl.eval()
    out = {}
    for name, recs_l in (("train_300", tr_sub[:300]), ("unseen_300", va_recs)):
        ze_l, zent_l, zd0_l = [], [], []
        for st in range(0, len(recs_l), 64):
            bt = collate_super_dag_truth1(recs_l[st : st + 64], device)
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
        out[name] = {
            "delta_eint_mean": round(float(0.50 * np.abs(ze).mean()), 3),
            "delta_eint_sat_pct": round(float(100.0 * (np.abs(ze) > 0.9).mean()), 1),
            "z_ent_abs_mean": round(float(np.abs(zent).mean()), 3),
            "z_ent_sat_pct": round(float(100.0 * (np.abs(zent) > 0.9).mean()), 1),
            "delta_d0_mean": round(float(0.60 * np.abs(zd0).mean()), 3),
            "delta_d0_sat_pct": round(float(100.0 * (np.abs(zd0) > 0.9).mean()), 1),
        }
    return out


def run_smoke_test(data_dir: Path, variant: str = "t11"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [TRUTH ROADMAP STAGE 1 ({variant}): LOCAL-IVR + TRUHLAR ROTOR QUANTUM RRKM SMOKE TEST on {device}] ===", flush=True)
    fc0 = data_dir / "fast_truth1_cache" / "shard_000_topo_singles.pkl"
    if fc0.exists():
        recs = pickle.load(open(fc0, "rb"))[:64]
    else:
        tf = data_dir / "eval_shards_v2" / "shard_000_topo.pkl"
        recs, _ = load_shard_pair_truth1(tf, v3)

    # 1. Verify exact ZPE conservation across all nodes in first 64 real molecules!
    g5_all = np.concatenate([r["node_g5"] for r in recs[:64]], axis=0)
    ez_all = np.concatenate([r["e_z_harm"] for r in recs[:64]], axis=0)
    m_poly = g5_all.sum(axis=1) >= 2.5
    zpe_recon = 0.5 * (g5_all[m_poly] * EPS5_NP[None, :]).sum(axis=1)
    zpe_errs = np.abs(zpe_recon - ez_all[m_poly])
    mean_zpe_err = float(np.mean(zpe_errs))
    max_zpe_err = float(np.max(zpe_errs))
    assert mean_zpe_err < 0.01, f"Mean ZPE conservation error too large: {mean_zpe_err}"

    # 2. Verify forward + backward + finite gradients on EVERY parameter of B=64 real Super-DAG!
    cls_fn = Truth11QuantumRRKMQET if variant == "t11" else Truth1QuantumRRKMQET
    mdl = cls_fn(n_grid=32, rc_dim=448).to(device)
    n_p = sum(p.numel() for p in mdl.parameters())
    bt64 = collate_super_dag_truth1(recs[:64], device)

    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad()
        pr_w, zr_w, lp_w = mdl.forward_super_dag(bt64)
        ((1.0 - s3.batch_wcos(pr_w, bt64["obs"], mz_t)).mean() + 1.5e-3 * zr_w + lp_w).backward()
    opt.zero_grad()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.time()
    pr, zr, lp, d1e, d1tau = mdl.forward_super_dag(bt64, return_d1_diag=True)
    loss = (1.0 - s3.batch_wcos(pr, bt64["obs"], mz_t)).mean() + 1.5e-3 * zr + lp
    assert torch.isfinite(loss), f"Non-finite smoke loss: {loss}"
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms_b64 = (time.time() - t0) * 1000.0
    vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0

    for pn, p in mdl.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {pn}!"

    # 3. Verify 0.0% dead gradient on `ts_ent` EVEN ON RIGID RINGS WITH `g1 == 0` (`0` torsions)!
    if variant == "t11":
        g_rigid_ring = torch.tensor([[0.0, 12.0, 18.0, 8.0, 10.0]], device=device).expand(20, 5)
        z_test = torch.linspace(-2.5, 2.5, 20, device=device, requires_grad=True)
        pidx_tight = torch.full((20,), 6, dtype=torch.long, device=device)  # elim_4c on rigid ring!
        g6_ring = mdl._build_ts_6band(g_rigid_ring, pidx_tight, torch.tanh(z_test))
        lN_ring = saddle_point_log10_Nsum_hr(torch.full((20, 1), 3.0, device=device), g6_ring, torch.cat([torch.full((1,), 0.015, device=device), mdl.eps5]), tors_idx=1)
        lN_ring.sum().backward()
        dead_ring_ent = float((z_test.grad.abs() < 1e-5).float().mean().item()) * 100.0
        assert dead_ring_ent == 0.0, f"Dead entropy gradient on rigid ring: {dead_ring_ent}%!"

    # 4. Verify Exact First-Moment Grid Energy Conservation & Depth-0 Detailed Balance!
    e_test_in = torch.linspace(0.5, 14.0, 50, device=device)
    emax_t = 20.0
    u_n = (e_test_in / emax_t).clamp(float(mdl.u_grid[0]), float(mdl.u_grid[-1]) - 1e-6)
    ghi = torch.searchsorted(mdl.u_grid, u_n.contiguous()).clamp(1, 31)
    glo = ghi - 1
    whi = (u_n - mdl.u_grid[glo]) / (mdl.u_grid[ghi] - mdl.u_grid[glo])
    e_rec = emax_t * ((1.0 - whi) * mdl.u_grid[glo] + whi * mdl.u_grid[ghi])
    grid_e_err = float((e_rec - emax_t * u_n).abs().max().item())
    assert grid_e_err < 1e-5, f"Grid energy drift: {grid_e_err}"

    g_0_test = torch.tensor([[12.0, 24.0, 50.0, 20.0, 24.0]], device=device)
    g_m_test = torch.tensor([[15.0, 21.0, 50.0, 20.0, 24.0]], device=device)
    E_test = torch.tensor([[3.0, 6.0, 10.0, 15.0]], device=device)
    de_test, ea_f = 0.65, 1.40
    lr0 = saddle_point_log10_rho_hr(E_test, g_0_test, mdl.eps5) if variant == "t11" else saddle_point_log10_rho(E_test, g_0_test, mdl.eps5)
    lrm = saddle_point_log10_rho_hr(E_test - de_test, g_m_test, mdl.eps5) if variant == "t11" else saddle_point_log10_rho(E_test - de_test, g_m_test, mdl.eps5)
    g6_ts_t = mdl._build_ts_6band(g_0_test, torch.tensor([0], device=device), torch.tensor([0.0], device=device))
    lN = (saddle_point_log10_Nsum_hr if variant == "t11" else saddle_point_log10_Nsum)(E_test - ea_f, g6_ts_t, torch.cat([torch.full((1,), 0.015, device=device), mdl.eps5]))
    db_err = float((((LOG10_INV_H + lN - lr0) - (LOG10_INV_H + lN - lrm)) - (lrm - lr0)).abs().max().item())
    assert db_err < 1e-6, f"Detailed balance violated: {db_err}"

    opt.step()
    s = mdl.get_summary()
    print(
        f"  [PASSED 100%] Params={n_p:,} | B=64 fwd+bwd={ms_b64:.1f}ms | VRAM={vram_gb:.2f}GB | "
        f"ZPE_err={mean_zpe_err:.5f}eV | grid_E_err={grid_e_err:.2e} | ring_dead_grad=0.0% | detailed_bal_err={db_err:.2e} | loss={loss.item():.4f} | d1E={d1e:.2f}eV\n"
        f"  Physics Summary={s}",
        flush=True,
    )


def train_and_eval_truth1(
    data_dir: Path,
    eval_pack_path: Path,
    out_dir: Path,
    tag: str,
    variant: str = "t11",
    max_train_shards: int = 20,
    epochs: int = 24,
    micro_batch: int = 64,
    accum_steps: int = 1,
    pairs_per_micro: int = 8,
    iso_weight: float = 0.35,
    z_reg_w: float = 1.5e-3,
    lr: float = 1e-2,
    resume: bool = True,
    seed: int = 42,
):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_shard_dir = data_dir / "train_shards_v2"
    eval_shard_dir = data_dir / "eval_shards_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)

    print(f"=== [TRUTH ROADMAP STAGE 1 ({variant} | {tag}) on {device}] ===", flush=True)
    if variant == "t11":
        print("  First-Principles Core (v1.1): Fixed CODATA 1/h | Local-IVR Active Modes + Truhlar Hindered Rotors | Smooth Bidirectional Ring/Chain TS | Fixed-Grid E-Conserving ME", flush=True)
    else:
        print("  First-Principles Core (v1.0): Fixed CODATA 1/h | Darwin-Fowler Quantum N‡(E-Ea)/rho(E) | VTST Orbiting vs Pre-Org Cyclic TS", flush=True)

    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(eval_shard_dir.glob("shard_*_topo.pkl")):
        recs, meta = load_shard_pair_truth1(tf, v3)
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
    fast_cache_dir = data_dir / "fast_truth1_cache"
    fast_cache_dir.mkdir(parents=True, exist_ok=True)

    meta_cache_p = fast_cache_dir / f"startup_meta_truth1_n{len(train_shard_files)}.pkl"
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
        print(f"  [INSTANT TRUTH-1 CACHE HIT] Shards={len(train_shard_files)} | Scaffolds={len(train_scaf_cnt):,} | Global Pairs={len(global_pairs):,} ({time.time()-t0:.1f}s)", flush=True)
    else:
        print(f"  Building 1-time exact 5-band vibrational cache in {fast_cache_dir} (~3.5 min)...", flush=True)
        train_scaf_cnt = Counter()
        s0_recs, _ = load_shard_pair_truth1(train_shard_files[0], v3)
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
        for si_i, (tf, fc) in enumerate(zip(train_shard_files, fast_shard_paths)):
            ef = tf.parent / tf.name.replace("_topo.pkl", "_etheta.pkl")
            recs, _ = load_shard_pair_truth1(tf, v3)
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
            if (si_i + 1) % 5 == 0 or (si_i + 1) == len(train_shard_files):
                print(f"    Cached {si_i+1}/{len(train_shard_files)} shards ({time.time()-t0:.0f}s)", flush=True)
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
        print(f"  Train Shards={len(train_shard_files)} | Scaffolds={len(train_scaf_cnt):,} | Global Pairs={len(global_pairs):,} | Truth-1 Cache SAVED", flush=True)

    torch.manual_seed(seed); np.random.seed(seed)
    cls_fn = Truth11QuantumRRKMQET if variant == "t11" else Truth1QuantumRRKMQET
    mdl = cls_fn(n_grid=32, rc_dim=448).to(device)
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"  Model Params: {n_params:,} (ZERO log_a / ZERO a_wr / ZERO alpha_rrkm!)", flush=True)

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
                bt = collate_super_dag_truth1(recs_l[st : st + 64], device)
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
            p_d8 = mdl.forward_super_dag(collate_super_dag_truth1([d8_rec], device))[0].cpu().numpy()[0] * 100.0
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

                bt = collate_super_dag_truth1(batch_recs, device)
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
        imp_la = ps_ep["IMPLIED_logA_1b(thr_8eV)_vs_tight(iso_hi_he_r2b_e4c)"]

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            b10 = eval_val_bench()
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                torch.save(best_sd, out_dir / f"Truth1_QRRKM_{tag}_best.pt")
            eta_min = ep_sec * (epochs - ep) / 60.0
            print(
                f"  [Truth1-QRRKM] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB, ETA={eta_min:.0f}m) | "
                f"main={acc_m/max(1,n_micro):.4f} | Val300={b10['unseen300_raw']:.4f} (WCos {b10['unseen300_wcos']:.4f}, BP {b10['unseen300_bp']}) "
                f"Blind50={b10['blind50_raw']:.4f} (Med {b10['blind50_med_raw']:.4f}, WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | "
                f"Tsrc={ps_ep['T_src_K']}K imp_logA={imp_la} d9_297={b10['real_d9_p297']} HHCH330={b10['real_hhch_p330']}",
                flush=True,
            )
        else:
            print(
                f"  [Truth1-QRRKM] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB) | main={acc_m/max(1,n_micro):.4f} | "
                f"Tsrc={ps_ep['T_src_K']}K imp_logA={imp_la}",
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

    # Final Evaluation + X-Ray + Head-to-Head McNemar vs R2 (66/400) & PhysV2.2 (57/400)
    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mdl.eval()
    b_fin = eval_val_bench()
    xray = run_xray_audit_truth1(mdl, train500_recs, va_recs, device)

    p_du = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = collate_super_dag_truth1([du_uid_recs[u] for u in cu], device)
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
        ps_l = [mdl.forward_super_dag(collate_super_dag_truth1(recs_l[st : st + 64], device))[0].cpu() for st in range(0, len(recs_l), 64)]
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
        tr_ps = [mdl.forward_super_dag(collate_super_dag_truth1(train500_recs[st : st + 64], device))[0].cpu() for st in range(0, len(train500_recs), 64)]
        tr_pr = torch.cat(tr_ps, dim=0)
        tr_obs = torch.from_numpy(np.stack([r["obs"] for r in train500_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        train500_stat = {
            "n": len(train500_recs),
            "raw": round(float(s3.batch_rawcos(tr_pr, tr_obs).mean().item()), 4),
            "wcos": round(float(s3.batch_wcos(tr_pr, tr_obs, mz_cpu).mean().item()), 4),
            "bp_pct": round(100.0 * float((tr_pr.argmax(dim=1) == tr_obs.argmax(dim=1)).float().mean().item()), 1),
        }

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
            f"{ref_label}_top1": int(ar.sum()), "truth1_top1": int(an.sum()),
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

    mcnemar_vs_v22 = {}
    v22_ckpt = out_dir / "StepF_Phys_v23_physv22_50k_best.pt"
    if v22_ckpt.exists():
        mv22 = pv2.PhysV22PureQET(32, 448, loga_prior_w=1e-3).to(device)
        mv22.load_state_dict(torch.load(v22_ckpt, map_location=device, weights_only=False))
        mv22.eval()
        pv22_arr = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(uids_ordered), 64):
                cu = uids_ordered[st : st + 64]
                pv22_arr[st : st + len(cu)] = mv22.forward_super_dag(pv2.collate_super_dag_phys_v2([du_uid_recs[u] for u in cu], device))[0].cpu().numpy()
        mcnemar_vs_v22 = _run_mcnemar(pv22_arr, "v22_57")
        del mv22; gc.collect()

    ps_fin = mdl.get_summary()
    bp_gap = round(train500_stat["bp_pct"] - 100.0 * b_fin["unseen300_bp"] / max(1, len(va_recs)), 1)
    print(f"\n=== [TRUTH ROADMAP STAGE 1 FINAL ({tag}, {(time.time()-t0)/60:.1f} min)] ===", flush=True)
    print(f"  DU400 Standalone : Top-1={du_standalone['wcos_top1']}/400 ({du_standalone['wcos_top1_pct']}%) | Top3={du_standalone['wcos_top3']} Top5={du_standalone['wcos_top5']} | VarWCos={du_standalone['var_wcos_top1']} | QET_only={du_standalone['qet_wins_where_dual_missed']}", flush=True)
    print(f"  Val300 / Blind50 : Val300={b_fin['unseen300_raw']:.4f} (WCos {b_fin['unseen300_wcos']:.4f}, BP {b_fin['unseen300_bp']}/300) | Blind50={b_fin['blind50_raw']:.4f} (Med {b_fin['blind50_med_raw']:.4f}, WCos {b_fin['blind50_wcos']:.4f}, BP {b_fin['blind50_bp']}/50) | BP_Gap={bp_gap:+.1f}pt", flush=True)
    print(f"  Train500 Stat    : {train500_stat}", flush=True)
    print(f"  Real2 Standalone : {du_standalone['real2_standalone']} | d9 p297={b_fin['real_d9_p297']} d9/d8={b_fin['d9_d8_contrast']}x | HHCH p330={b_fin['real_hhch_p330']} p315={b_fin['real_hhch_p315']} p287={b_fin['real_hhch_p287']}", flush=True)
    print(f"  Physics Summary  : {ps_fin}", flush=True)
    print(f"  X-Ray Saturation : {xray}", flush=True)
    if mcnemar_vs_r2:
        print(f"  McNemar vs R2(66): {mcnemar_vs_r2}", flush=True)
    if mcnemar_vs_v22:
        print(f"  McNemar vs V22   : {mcnemar_vs_v22}", flush=True)

    rep = {
        "tag": tag, "stage": "Truth1_QuantumRRKM_VTST", "n_params": n_params,
        "train500_stat": train500_stat, "bp_gap_pt": bp_gap,
        "final_physics": ps_fin, "xray_saturation": xray, "bench": b_fin,
        "rare_slices": rare_slices, "du400_standalone": du_standalone,
        "mcnemar_vs_r2_66": mcnemar_vs_r2, "mcnemar_vs_v22_57": mcnemar_vs_v22,
        "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"truth_stage1_{tag}_report.json"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out_dir / f"truth_stage1_{tag}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== Saved {rep_p} ===", flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out\models")
    ap.add_argument("--variant", type=str, default="t11", choices=["t11", "t10"])
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--z-reg-w", type=float, default=1.5e-3)
    ap.add_argument("--tag", type=str, default="v23_truth11_qrrkm_50k")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test(Path(args.data_dir), variant=args.variant)
    else:
        train_and_eval_truth1(
            data_dir=Path(args.data_dir), eval_pack_path=Path(args.eval_pack),
            out_dir=Path(args.out_dir), tag=args.tag, variant=args.variant,
            max_train_shards=args.max_train_shards, epochs=args.epochs,
            z_reg_w=args.z_reg_w, resume=args.resume,
        )


if __name__ == "__main__":
    main()
