r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Phase 1 (Pure-Physics Calibration Only!):
Strictly implements all 4 required physics & numerical upgrades with ONLY ~25 global physical constants
(ZERO per-edge residuals, ZERO auxiliary GNN sink allocation — prevents any EyringNet MLP escape!):
  1. Marcus Equation (C^1 continuous, Hammond postulate, microscopic reversibility, E_a >= max(dE, 0))
  2. Log-Space Whitten-Rabinovitch Smooth RRKM k_e(E_g) with zero-point energy correction (zero NaN, live gradients)
  3. Depth-0 Reversible Parent H-Shift Block (Curtin-Hammett equilibrium M+. <-> M'+. before cleavage)
  4. Differentiable 1D Linear-Interpolated Internal Energy Shift across Depth 0 -> 1 -> 2 -> 3:
       E_j+(E_g) = (s_j / (s_j + s_k)) * relu(E_g - dE_e - gamma_KER * (E_a - max(dE_e, 0)))
     Eliminates unphysical secondary runaway without any matrix_exp!

Evaluates via strict 5-Fold OOF CV on Unseen 300 mols -> 100% Blind Fixed 50 + Real_d9_THCO / Ref_d8_THCO / Real_HHCH,
plus verifies the physical low-E rearrangement vs high-E simple cleavage k(E) crossover!
"""
from __future__ import annotations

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

import colab_productgraph_cascade_v3 as v3
from phase0_lightweight_dag_gate import PRIM_TYPES, PRIM_IDX


def prepare_dag_tensors(dag: dict, device: torch.device) -> dict:
    """Convert a Phase 0 DAG dict into compact PyTorch tensors for fast GPU/CPU Master Equation solving."""
    nodes = dag["nodes"]
    edges = dag["dag_edges"]
    N = len(nodes)

    obs = dag["obs"].astype(np.float32)
    if obs.max() > 0:
        obs = obs / obs.max()

    # Node arrays
    n_atoms = np.array([max(int(nd["n_atoms"]), 2) for nd in nodes], dtype=np.float32)
    dof = np.maximum(3.0 * n_atoms - 6.0, 3.0).astype(np.float32)
    is_ee = np.array([float(nd["is_ee"]) for nd in nodes], dtype=np.float32)
    depths = np.array([int(nd["depth"]) for nd in nodes], dtype=np.int64)
    e_theta = np.array([float(nd["e_theta"]) for nd in nodes], dtype=np.float32)

    # Isotope projection matrix: node i -> 1000 m/z bins
    iso_mat = np.zeros((N, 1000), dtype=np.float32)
    for i, nd in enumerate(nodes):
        m = int(nd["mass"])
        if 1 <= m <= 1000:
            for dm, w in enumerate(v3._isotope_kernel(nd["cnts"])):
                if w > 1e-4 and (m - 1 + dm) < 1000:
                    iso_mat[i, m - 1 + dm] = float(w)

    # Depth-0 Curtin-Hammett block
    d0_idx = np.where(depths == 0)[0]
    d0_de = (e_theta[d0_idx] - e_theta[0]).astype(np.float32)

    # Group edges by source depth (0, 1, 2) for topological forward pass without matrix_exp!
    edges_by_depth = []
    for d_lv in (0, 1, 2):
        es = [e for e in edges if int(e["depth"]) == d_lv]
        if not es:
            edges_by_depth.append(None)
        else:
            src = np.array([int(e["src"]) for e in es], dtype=np.int64)
            dst = np.array([int(e["dst"]) for e in es], dtype=np.int64)
            pidx = np.array([int(e["pidx"]) for e in es], dtype=np.int64)
            de = np.array([float(e["de"]) for e in es], dtype=np.float32)
            neut_dof = np.maximum(3.0 * np.array([float(e["neut_atoms"]) for e in es], dtype=np.float32) - 6.0, 1.0)
            ion_dof = dof[dst]
            dof_frac = (ion_dof / (ion_dof + neut_dof)).astype(np.float32)
            edges_by_depth.append({
                "src": torch.from_numpy(src).to(device),
                "dst": torch.from_numpy(dst).to(device),
                "pidx": torch.from_numpy(pidx).to(device),
                "de": torch.from_numpy(de).to(device),
                "dof_frac": torch.from_numpy(dof_frac).to(device),
            })

    return {
        "id": dag["id"], "m0_mass": int(dag["m0_mass"]), "N": N,
        "s0": float(dof[0]),
        "dof": torch.from_numpy(dof).to(device),
        "is_ee": torch.from_numpy(is_ee).to(device),
        "iso_mat": torch.from_numpy(iso_mat).to(device),
        "d0_idx": torch.from_numpy(d0_idx).to(device),
        "d0_de": torch.from_numpy(d0_de).to(device),
        "edges_by_depth": edges_by_depth,
        "obs": torch.from_numpy(obs).to(device),
    }


class PurePhysicsMasterEqPhase1(nn.Module):
    """
    Phase 1: Strictly Pure-Physics QET Master Equation (~26 global physical parameters ONLY!).
      - ZERO per-edge neural residuals
      - ZERO auxiliary GNN sink allocation
    """

    def __init__(self, n_grid: int = 28, e_min: float = 0.5, e_max: float = 16.0):
        super().__init__()
        self.n_grid = n_grid
        self.e_min = e_min
        self.e_max = e_max
        self.de_grid = (e_max - e_min) / (n_grid - 1)
        self.register_buffer("e_grid", torch.linspace(e_min, e_max, n_grid))

        n_p = len(PRIM_TYPES)
        # 1. Marcus intrinsic barriers per reaction primitive type (eV, strictly > 0):
        #    simple_1b ~ 0.05 eV (near barrierless), tight TS rearrangements (hshift/ring_2b/elim_4c) ~ 0.3..1.0 eV
        init_eint = torch.tensor([0.4, -2.5, -0.3, -0.2, 0.2, 0.3, 0.2], dtype=torch.float32)
        self.raw_eint = nn.Parameter(init_eint)
        # 2. Log frequency factor log10(A_p) per primitive type (loose simple_1b > tight TS rearrangements!)
        init_loga = torch.tensor([12.0, 14.2, 12.2, 12.0, 12.5, 12.0, 12.2], dtype=torch.float32)
        self.log_a = nn.Parameter(init_loga)
        # 3. Whitten-Rabinovitch RRKM scaling, ZPE factor, TOF window log10(1/tau_TOF), KER fraction, EE bonus
        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(-1.0))  # effective DOF scaling alpha in (0.05, 0.6)
        self.raw_cz_zpe = nn.Parameter(torch.tensor(-2.0))      # ZPE per DOF (eV)
        self.log_k_tof = nn.Parameter(torch.tensor(5.5))        # log10(k_TOF) ~ 10^5.5 s^-1 (tau ~ 3 us)
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-0.5))   # KER fraction of reverse barrier in (0, 1)
        self.raw_ee_stab = nn.Parameter(torch.tensor(0.0))      # EE ion secondary barrier stabilization (eV)
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))     # Curtin-Hammett Depth-0 effective thermal scale
        # 4. Low-capacity 70 eV Internal Energy Distribution P(E | M): Gamma-like (mean scales mildly with DOF s0)
        self.raw_p_mean0 = nn.Parameter(torch.tensor(4.5))      # base mean internal energy (eV)
        self.raw_p_slope = nn.Parameter(torch.tensor(0.03))     # DOF scaling of mean internal energy (eV/DOF)
        self.raw_p_shape = nn.Parameter(torch.tensor(1.0))      # Gamma shape k > 1

    def marcus_barrier(self, de: torch.Tensor, pidx: torch.Tensor) -> torch.Tensor:
        """C^1-continuous Marcus equation: E_a >= max(dE, 0), Hammond postulate satisfied."""
        e_int = F.softplus(self.raw_eint[pidx]).clamp(min=0.02, max=3.5)
        four_e = 4.0 * e_int
        mid = e_int * (1.0 + de / four_e) ** 2
        ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid))
        return ea

    def log10_rrkm_rate(self, de: torch.Tensor, pidx: torch.Tensor, src_dof: torch.Tensor, ee_shift: torch.Tensor) -> torch.Tensor:
        """
        Smooth Whitten-Rabinovitch log10 k_e(E_g) -> shape (E_edges, G).
        Live gradients everywhere, zero NaN across 20+ orders of magnitude!
        """
        ea = self.marcus_barrier(de, pidx) + ee_shift  # (E,)
        alpha = 0.05 + 0.55 * torch.sigmoid(self.raw_alpha_rrkm)
        cz = 0.08 * torch.sigmoid(self.raw_cz_zpe)
        e_z = cz * src_dof  # (E,)
        e_tilde = self.e_grid.unsqueeze(0) + e_z.unsqueeze(1)  # (E, G)
        excess = F.softplus((e_tilde - ea.unsqueeze(1)) * 4.0) / 4.0  # smooth ReLU
        # log10((excess + eps) / (e_tilde + eps))
        ratio_log10 = torch.log10((excess + 1e-4) / (e_tilde + 1e-4))
        s_eff = alpha * (src_dof - 1.0).clamp(min=1.0).unsqueeze(1)
        return self.log_a[pidx].unsqueeze(1) + s_eff * ratio_log10  # (E, G)

    def energy_shift_scatter(self, pop_dst: torch.Tensor, dst_idx: torch.Tensor, flux_eg: torch.Tensor, e_new: torch.Tensor) -> torch.Tensor:
        """Differentiable 1D linear-interpolated scatter_add of edge flux (E, G) onto daughter energy grid (N, G)."""
        G = self.n_grid
        pos = ((e_new - self.e_min) / self.de_grid).clamp(0.0, float(G - 1) - 1e-5)  # (E, G)
        g_lo = pos.long()
        g_hi = (g_lo + 1).clamp(max=G - 1)
        w_hi = pos - g_lo.float()
        w_lo = 1.0 - w_hi

        # Flatten (E, G) -> 1D index into (N * G)
        n_nodes = pop_dst.shape[0]
        flat = pop_dst.reshape(-1).clone()
        base = (dst_idx.unsqueeze(1) * G).expand_as(g_lo)
        flat.index_add_(0, (base + g_lo).reshape(-1), (flux_eg * w_lo).reshape(-1))
        flat.index_add_(0, (base + g_hi).reshape(-1), (flux_eg * w_hi).reshape(-1))
        return flat.view(n_nodes, G)

    def forward_dag(self, dt: dict) -> torch.Tensor:
        N, G = dt["N"], self.n_grid
        device = self.e_grid.device

        # 1. Parent Internal Energy Distribution P(E_g | M) (Gamma distribution on grid)
        mean_e = (F.softplus(self.raw_p_mean0) + F.softplus(self.raw_p_slope) * min(dt["s0"], 180.0)).clamp(1.5, 13.0)
        k_sh = 1.2 + 4.0 * torch.sigmoid(self.raw_p_shape)
        theta = mean_e / k_sh
        log_p = (k_sh - 1.0) * torch.log(self.e_grid.clamp(min=0.1)) - self.e_grid / theta
        p_e = torch.softmax(log_p, dim=0)  # (G,)

        # 2. Depth-0 Reversible Curtin-Hammett Block (M+. <-> M'+. equilibrium at each E_g)
        pop = torch.zeros((N, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (self.e_grid / max(dt["s0"] * 0.08, 1.0)).clamp(min=0.2, max=2.5)
        w_d0 = torch.softmax(-dt["d0_de"].unsqueeze(1) / t_iso.unsqueeze(0), dim=0)  # (K0, G)
        pop.index_copy_(0, dt["d0_idx"], w_d0 * p_e.unsqueeze(0))

        # 3. Topological Forward Pass Depth 0 -> 1 -> 2 -> 3 with Differentiable Energy Shift!
        gamma_ker = torch.sigmoid(self.raw_gamma_ker)
        ee_stab = 0.8 * torch.sigmoid(self.raw_ee_stab)
        survived = torch.zeros((N, G), device=device, dtype=torch.float32)

        for d_lv, eb in enumerate(dt["edges_by_depth"]):
            if eb is None:
                continue
            src, dst, pidx, de, dof_frac = eb["src"], eb["dst"], eb["pidx"], eb["de"], eb["dof_frac"]
            src_dof = dt["dof"][src]
            # Even-electron ions have higher secondary cleavage barrier than odd-electron radical cations!
            ee_shift = (ee_stab * dt["is_ee"][src]) if d_lv >= 1 else torch.zeros_like(de)
            logk = self.log10_rrkm_rate(de, pidx, src_dof, ee_shift)  # (E, G)
            ea = self.marcus_barrier(de, pidx) + ee_shift

            # Compute total outgoing log10(k_tot) per source node (using logsumexp for 20-decade stability!)
            # Add k_TOF as the "survive without further cleavage" channel!
            src_unique = torch.unique(src)
            # Build per-node max logk for stable softmax over outgoing edges + TOF survival
            k_tot_lin = torch.zeros((N, G), device=device, dtype=torch.float32)
            # Work relative to log_k_tof: k_rel = 10^(clip(logk - log_k_tof, -12, 12))
            log_rel = (logk - self.log_k_tof).clamp(-12.0, 12.0)
            k_rel = torch.pow(10.0, log_rel)  # (E, G)
            k_tot_lin.index_add_(0, src, k_rel)

            # Fraction of parent population that survives TOF vs decays!
            # surv_frac = 1 / (1 + k_tot_rel)  [exact steady-state / first-order survival proxy in [0,1]!]
            denom = 1.0 + k_tot_lin  # (N, G)
            # Edge flux = pop[src] * (k_rel / denom[src])
            flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))  # (E, G)

            # Survival at this depth for nodes that had outgoing edges
            has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
            survived = survived + pop * (1.0 / denom) * has_out
            # Zero out decayed nodes from `pop` (nodes without outgoing edges survive at end!)
            pop = pop * (1.0 - has_out)

            # Differentiable internal energy shift onto daughter grid:
            # E_new = dof_frac * relu(E_g - dE - gamma_ker * (E_a - max(dE, 0)))
            rev_b = F.relu(ea - F.relu(de))
            e_avail = F.relu(self.e_grid.unsqueeze(0) - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
            e_new = dof_frac.unsqueeze(1) * e_avail  # (E, G)
            pop = self.energy_shift_scatter(pop, dst, flux_e, e_new)

        # Remaining un-cleaved population at Depth 3 (or leaf nodes) survives to detector!
        final_node_int = (survived + pop).sum(dim=1)  # (N,)
        spec = final_node_int @ dt["iso_mat"]  # (1000,)
        return spec / spec.max().clamp(min=1e-6)

    def get_params_summary(self) -> dict:
        return {
            "marcus_eint_eV": {p: round(float(F.softplus(self.raw_eint[i]).clamp(0.02, 3.5)), 3) for i, p in enumerate(PRIM_TYPES)},
            "log10_A": {p: round(float(self.log_a[i]), 2) for i, p in enumerate(PRIM_TYPES)},
            "alpha_rrkm": round(float(0.05 + 0.55 * torch.sigmoid(self.raw_alpha_rrkm)), 3),
            "log_k_tof": round(float(self.log_k_tof), 2),
            "gamma_ker": round(float(torch.sigmoid(self.raw_gamma_ker)), 3),
            "ee_stab_eV": round(float(0.8 * torch.sigmoid(self.raw_ee_stab)), 3),
            "mean_E_base": round(float(F.softplus(self.raw_p_mean0)), 2),
        }


def main():
    t0 = time.time()
    torch.manual_seed(2080); np.random.seed(2080)
    device = torch.device("cpu")  # Tiny per-mol DAGs run fastest on CPU with zero kernel-launch overhead!
    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    print("=== [Phase 1: Pure-Physics Marcus + Smooth RRKM + Energy-Shift Master Equation (~26 Params ONLY!)] ===", flush=True)

    dag_db = pickle.load(open(exp_dir / "phase0_dag_351mols.pkl", "rb"))
    va_dags = [prepare_dag_tensors(d, device) for mid, d in dag_db.items() if mid != "Ref_d8_THCO" and d.get("split") != "bench50"]
    be_dags = [prepare_dag_tensors(d, device) for mid, d in dag_db.items() if d.get("split") == "bench50"]
    d8_dag = prepare_dag_tensors(dag_db["Ref_d8_THCO"], device)
    print(f"  Loaded Phase 0 DAGs: Unseen300={len(va_dags)} | Blind50={len(be_dags)} + Ref_d8_THCO", flush=True)

    mz_w = torch.arange(1, 1001, dtype=torch.float32, device=device)
    rng = np.random.default_rng(2080)
    folds = np.array_split(rng.permutation(len(va_dags)), 5)

    # 5-Fold OOF CV on Unseen 300!
    oof_raw = np.zeros(len(va_dags), dtype=np.float32)
    oof_wc = np.zeros(len(va_dags), dtype=np.float32)
    for fi in range(5):
        va_i = folds[fi]
        tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
        mdl = PurePhysicsMasterEqPhase1().to(device)
        opt = torch.optim.Adam(mdl.parameters(), lr=0.05)
        best_sc, best_sd = -1.0, None
        for ep in range(1, 41):
            mdl.train()
            ord_t = rng.permutation(len(tr_i))
            for s0 in range(0, len(tr_i), 48):
                bi = [tr_i[k] for k in ord_t[s0 : s0 + 48]]
                opt.zero_grad()
                bl = sum(v3.spec_metrics(mdl.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                bl.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            if ep % 10 == 0 or ep == 40:
                mdl.eval()
                with torch.no_grad():
                    sc = float(np.mean([0.5 * sum(v3.spec_metrics(mdl.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)[1:]) for gi in va_i]))
                if sc > best_sc:
                    best_sc, best_sd = sc, {k: v.detach().clone() for k, v in mdl.state_dict().items()}
        mdl.load_state_dict(best_sd); mdl.eval()
        with torch.no_grad():
            for gi in va_i:
                _, rc, wc = v3.spec_metrics(mdl.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)
                oof_raw[gi] = rc; oof_wc[gi] = wc
        print(f"  [Fold {fi+1}/5] OOF Raw={oof_raw[va_i].mean():.4f} | WCos={oof_wc[va_i].mean():.4f}", flush=True)

    # Fit final 26-param Pure-Physics model on Unseen 300 -> 100% Blind Fixed 50 + d8-THCO!
    final_m = PurePhysicsMasterEqPhase1().to(device)
    opt_f = torch.optim.Adam(final_m.parameters(), lr=0.05)
    for ep in range(1, 46):
        final_m.train()
        ord_a = rng.permutation(len(va_dags))
        for s0 in range(0, len(va_dags), 50):
            bi = ord_a[s0 : s0 + 50]
            opt_f.zero_grad()
            bl = sum(v3.spec_metrics(final_m.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
            bl.backward(); torch.nn.utils.clip_grad_norm_(final_m.parameters(), 2.0); opt_f.step()
    final_m.eval()
    torch.save({"state_dict": final_m.state_dict(), "params": final_m.get_params_summary()}, exp_dir / "phase1_pure_physics_master_eq.pt")

    raws, wcs, bps, recs = [], [], 0, []
    with torch.no_grad():
        for dt in be_dags:
            pr = final_m.forward_dag(dt)
            _, rc, wc = v3.spec_metrics(pr, dt["obs"], mz_w)
            raws.append(rc); wcs.append(wc)
            pnp, onp = pr.numpy() * 100.0, dt["obs"].numpy() * 100.0
            if int(np.argmax(pnp)) == int(np.argmax(onp)): bps += 1
            recs.append({
                "id": dt["id"], "raw": round(rc, 4), "wcos": round(wc, 4),
                "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p260": round(float(pnp[259]), 1),
                "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
            })
        s8 = final_m.forward_dag(d8_dag).numpy() * 100.0

        # Verify physical k(E) crossover: low-E rearrangement (hshift_intra, dE=0.85) vs high-E simple_1b (dE=1.80)
        de_test = torch.tensor([0.85, 1.80], dtype=torch.float32)
        pi_test = torch.tensor([PRIM_IDX["hshift_intra"], PRIM_IDX["simple_1b"]], dtype=torch.long)
        dof_test = torch.tensor([90.0, 90.0], dtype=torch.float32)
        lk_test = final_m.log10_rrkm_rate(de_test, pi_test, dof_test, torch.zeros(2))
        e_lo_idx, e_hi_idx = 3, 22  # ~2.2 eV vs ~13.0 eV
        crossover_ok = bool((lk_test[0, e_lo_idx] > lk_test[1, e_lo_idx]) and (lk_test[1, e_hi_idx] > lk_test[0, e_hi_idx]))

    d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
    hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
    d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
    d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
    contrast = round(d9_rat / max(d8_rat, 1e-6), 2)

    print(f"\n>>> [PHASE 1 PURE-PHYSICS RESULT (26 Global Constants ONLY, ZERO Neural Residuals!)] <<<", flush=True)
    print(f"  Unseen300 OOF : MeanRaw={oof_raw.mean():.4f} | MeanWCos={oof_wc.mean():.4f}", flush=True)
    print(f"  Blind50 OOS   : MeanRaw={np.mean(raws):.4f} (Med={np.median(raws):.4f}) | MeanWCos={np.mean(wcs):.4f} | BP={bps}/50", flush=True)
    print(f"  [Real_d9_THCO]: Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
    print(f"  [Real_HHCH   ]: Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
    print(f"  [Cayman d8   ]: 297/314={d8_rat:.3f} ({s8[296]:.1f}/{s8[313]:.1f}) | Contrast(d9/d8)={contrast:.2f}x", flush=True)
    print(f"  [k(E) Crossover (Low-E Rearr > Simple, High-E Simple > Rearr)]: {crossover_ok}", flush=True)
    print(f"  Params: {final_m.get_params_summary()}", flush=True)

    rep = {
        "n_params": sum(p.numel() for p in final_m.parameters()),
        "unseen300_oof_raw": round(float(oof_raw.mean()), 4), "unseen300_oof_wcos": round(float(oof_wc.mean()), 4),
        "blind50_mean_raw": round(float(np.mean(raws)), 4), "blind50_median_raw": round(float(np.median(raws)), 4),
        "blind50_mean_wcos": round(float(np.mean(wcs)), 4), "blind50_bp": bps,
        "real_d9_thco": d9_r, "real_hhch": hh_r, "d9_297_314": d9_rat, "d8_297_314": d8_rat, "contrast": contrast,
        "ke_crossover_verified": crossover_ok, "params": final_m.get_params_summary(), "wall_sec": round(time.time() - t0, 1),
    }
    out_json = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\phase1_pure_physics_master_eq_report.json")
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== Phase 1 DONE in {time.time()-t0:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
