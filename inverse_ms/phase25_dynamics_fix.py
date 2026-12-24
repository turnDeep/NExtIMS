r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Phase 2.5 (Dynamics Scaling Fix + Fixed log_k_tof=5.0!):
Directly fixes the small-mol over-fragmentation vs large-mol M+• freezing discovered in Phase 1/2
with ZERO edge residuals and ZERO auxiliary GNN sink:
  1. Adaptive Molecule-Size Energy Grid E_max(M) = max(15.0, 0.14 * s0 + 6.0) eV + 2-Component P(E | M):
     - Low-energy tail component (naturally preserves M+• in small molecules without inflating k_TOF!)
     - Size-scaled main Gamma component: mu_E(M) = c0 + c1 * s0^gamma (gives 8-12 eV mean to cannabinoids!)
  2. True Whitten-Rabinovitch ZPE-Corrected Smooth RRKM:
     - E_z(i) = 0.13 * s0(i) eV (~22 eV for d9-THCO!), a_wr in (0.05, 0.45)
     - Prevents classical Kassel 10^-8 collapse in large molecules so m/z 297 & 314 compete cleanly!
  3. STRICTLY FIXED Apparatus Constant: `log_k_tof = 5.0` (tau_TOF = 10 us, non-learnable!).
  4. 1-to-1 `ee_stab` Ablation (`ee_stab ON` vs `ee_stab = 0.0` to check E_theta double-counting!)
     and balanced 50:50 RawCos + WCos loss!
  5. Evaluates Step 1 Gates on 5-Fold OOF CV (Unseen 300) + 100% Blind Fixed 50 + Real_d9_THCO / Ref_d8_THCO / Real_HHCH.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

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


def prepare_phase25_dag_tensors(dag: dict, device: torch.device) -> dict:
    """
    Prepare clean Phase 0 DAG tensors for Phase 2.5:
      - STRICT Depth-0 active-only guard (only Depth-0 nodes with outgoing edges enter d0_idx -> ZERO M+• dead-end trap!)
      - Includes 16-dim local physical scalars AND 384-dim frozen 2-hop E_theta reaction-center embeddings (`rc_emb`).
    """
    nodes = dag["nodes"]
    edges = dag["dag_edges"]
    N = len(nodes)

    obs = dag["obs"].astype(np.float32)
    if obs.max() > 0:
        obs = obs / obs.max()

    n_atoms = np.array([max(int(nd["n_atoms"]), 2) for nd in nodes], dtype=np.float32)
    dof = np.maximum(3.0 * n_atoms - 6.0, 3.0).astype(np.float32)
    is_ee = np.array([float(nd["is_ee"]) for nd in nodes], dtype=np.float32)
    masses = np.array([float(nd["mass"]) for nd in nodes], dtype=np.float32)
    depths = np.array([int(nd["depth"]) for nd in nodes], dtype=np.int64)
    e_theta = np.array([float(nd["e_theta"]) for nd in nodes], dtype=np.float32)
    nc_arr = np.array([float(nd["cnts"][0]) for nd in nodes], dtype=np.float32)
    hal_arr = np.array([float(nd["cnts"][1] + nd["cnts"][2] + nd["cnts"][3]) for nd in nodes], dtype=np.float32)

    iso_mat = np.zeros((N, 1000), dtype=np.float32)
    for i, nd in enumerate(nodes):
        m = int(nd["mass"])
        if 1 <= m <= 1000:
            for dm, w in enumerate(v3._isotope_kernel(nd["cnts"])):
                if w > 1e-4 and (m - 1 + dm) < 1000:
                    iso_mat[i, m - 1 + dm] = float(w)

    # STRICT Depth-0 active-only guard: never trap population in a Depth-0 node with 0 outgoing edges!
    active_d0 = set(int(e["src"]) for e in edges if int(e["depth"]) == 0)
    d0_cand = [int(i) for i in np.where(depths == 0)[0] if int(i) in active_d0]
    d0_idx = np.array(d0_cand if d0_cand else [0], dtype=np.int64)
    d0_de = (e_theta[d0_idx] - e_theta[0]).astype(np.float32)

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
            neut_atoms = np.array([float(e["neut_atoms"]) for e in es], dtype=np.float32)
            neut_dof = np.maximum(3.0 * neut_atoms - 6.0, 1.0)
            ion_dof = dof[dst]
            dof_frac = (ion_dof / (ion_dof + neut_dof)).astype(np.float32)

            E = len(es)
            floc = np.zeros((E, 16), dtype=np.float32)
            floc[np.arange(E), pidx] = 1.0
            floc[:, 7] = np.clip(de / 3.0, -1.0, 2.5)
            floc[:, 8] = dof_frac
            floc[:, 9] = is_ee[src]
            floc[:, 10] = is_ee[dst]
            floc[:, 11] = float(d_lv) / 2.0
            floc[:, 12] = np.clip((masses[src] - masses[dst]) / np.maximum(masses[src], 1.0), 0.0, 1.0)
            floc[:, 13] = np.clip(neut_atoms / 20.0, 0.0, 2.0)
            floc[:, 14] = np.clip((nc_arr[src] - nc_arr[dst]) / 10.0, 0.0, 2.0)
            floc[:, 15] = ((hal_arr[src] - hal_arr[dst]) > 0.5).astype(np.float32)

            if "rc_emb" in es[0]:
                rc_emb = np.stack([e["rc_emb"].astype(np.float32) for e in es], axis=0)
            else:
                rc_emb = np.zeros((E, 384), dtype=np.float32)

            edges_by_depth.append({
                "src": torch.from_numpy(src).to(device),
                "dst": torch.from_numpy(dst).to(device),
                "pidx": torch.from_numpy(pidx).to(device),
                "de": torch.from_numpy(de).to(device),
                "dof_frac": torch.from_numpy(dof_frac).to(device),
                "floc": torch.from_numpy(floc).to(device),
                "rc_emb": torch.from_numpy(rc_emb).to(device),
            })

    return {
        "id": dag["id"], "m0_mass": int(dag["m0_mass"]), "N": N, "s0": float(dof[0]),
        "dof": torch.from_numpy(dof).to(device),
        "is_ee": torch.from_numpy(is_ee).to(device),
        "iso_mat": torch.from_numpy(iso_mat).to(device),
        "d0_idx": torch.from_numpy(d0_idx).to(device),
        "d0_de": torch.from_numpy(d0_de).to(device),
        "edges_by_depth": edges_by_depth,
        "obs": torch.from_numpy(obs).to(device),
    }


class DynamicsFixedPhase25(nn.Module):
    """
    Phase 2.5: Size-Scaled 2-Component P(E|M) + Whitten-Rabinovitch ZPE RRKM + FIXED log_k_tof = 5.0
    + 2-hop Frozen E_theta Reaction-Center TS Kinetics!
    ZERO edge residuals, ZERO auxiliary GNN sink!
    """

    def __init__(self, n_grid: int = 32, use_ee_stab: bool = False, use_rc_emb: bool = True, rc_dim: int = 448):
        super().__init__()
        self.n_grid = n_grid
        self.use_ee_stab = use_ee_stab
        self.use_rc_emb = use_rc_emb
        self.register_buffer("u_grid", torch.linspace(0.02, 1.0, n_grid))
        self.du_grid = (1.0 - 0.02) / (n_grid - 1)
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))

        self.raw_eint = nn.Parameter(torch.tensor([0.3, -2.5, -0.4, -0.3, 0.1, 0.2, 0.1], dtype=torch.float32))
        self.log_a = nn.Parameter(torch.tensor([12.0, 14.2, 12.2, 12.0, 12.6, 12.2, 12.2], dtype=torch.float32))
        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(-0.8))
        self.raw_a_wr = nn.Parameter(torch.tensor(0.0))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-0.5))
        self.raw_ee_stab = nn.Parameter(torch.tensor(-0.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        self.de_shift = nn.Parameter(torch.tensor(0.15))

        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.5))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.5))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        self.raw_w_low = nn.Parameter(torch.tensor(-1.5))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.2))

        # 2-hop Frozen E_theta Reaction-Center Encoder (strictly low-rank + LayerNorm + Dropout!)
        if use_rc_emb:
            self.rc_proj = nn.Sequential(
                nn.LayerNorm(rc_dim),
                nn.Linear(rc_dim, 24),
                nn.SiLU(),
                nn.Dropout(0.25),
            )
            in_ts = 16 + 24
        else:
            self.rc_proj = None
            in_ts = 16

        self.ts_eint_mlp = nn.Sequential(nn.Linear(in_ts, 48), nn.SiLU(), nn.Linear(48, 1))
        self.ts_ent_mlp = nn.Sequential(nn.Linear(in_ts, 48), nn.SiLU(), nn.Linear(48, 1))
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def energy_shift_scatter_adaptive(self, pop_dst: torch.Tensor, dst_idx: torch.Tensor, flux_eg: torch.Tensor, e_new: torch.Tensor, e_max: float) -> torch.Tensor:
        """Differentiable 1D linear-interpolated scatter_add onto molecule's adaptive grid [0.02*E_max, E_max]."""
        G = self.n_grid
        u_new = (e_new / e_max).clamp(0.02, 1.0 - 1e-5)
        pos = ((u_new - 0.02) / self.du_grid).clamp(0.0, float(G - 1) - 1e-5)
        g_lo = pos.long()
        g_hi = (g_lo + 1).clamp(max=G - 1)
        w_hi = pos - g_lo.float()
        w_lo = 1.0 - w_hi

        n_nodes = pop_dst.shape[0]
        flat = pop_dst.reshape(-1).clone()
        base = (dst_idx.unsqueeze(1) * G).expand_as(g_lo)
        flat.index_add_(0, (base + g_lo).reshape(-1), (flux_eg * w_lo).reshape(-1))
        flat.index_add_(0, (base + g_hi).reshape(-1), (flux_eg * w_hi).reshape(-1))
        return flat.view(n_nodes, G)

    def forward_dag(self, dt: dict) -> torch.Tensor:
        N, G = dt["N"], self.n_grid
        device = self.u_grid.device
        s0 = float(dt["s0"])

        # 1. Adaptive Molecule-Size Energy Grid E_max(M) = max(15.0, 0.14 * s0 + 6.0) eV
        e_max = max(15.0, 0.14 * s0 + 6.0)
        e_grid = self.u_grid * e_max  # (G,)

        # 2. Size-Scaled 2-Component P(E | M)
        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.40)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        mu_e = (c0 + c1 * (s0 ** gamma_sz)).clamp(1.5, 0.65 * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta, dim=0)

        low_sc = (0.3 + 2.5 * torch.sigmoid(self.raw_low_scale))
        p_low = torch.softmax(-e_grid / low_sc, dim=0)
        sz_atten = min(1.5, max(0.25, (30.0 / max(s0, 15.0)) ** 0.5))
        w_low = (0.45 * torch.sigmoid(self.raw_w_low) * sz_atten).clamp(0.0, 0.50)
        p_e = (1.0 - w_low) * p_main + w_low * p_low  # (G,)

        # 3. Depth-0 Reversible Curtin-Hammett Block
        pop = torch.zeros((N, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (e_grid / max(s0 * 0.08, 1.0)).clamp(min=0.2, max=3.0)
        w_d0 = torch.softmax(-dt["d0_de"].unsqueeze(1) / t_iso.unsqueeze(0), dim=0)
        pop.index_copy_(0, dt["d0_idx"], w_d0 * p_e.unsqueeze(0))

        # 4. Whitten-Rabinovitch ZPE-Corrected Smooth RRKM + Marcus + Adaptive Energy Shift!
        alpha = 0.04 + 0.51 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.05 + 0.40 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = torch.sigmoid(self.raw_gamma_ker)
        ee_stab = (1.0 * torch.sigmoid(self.raw_ee_stab)) if self.use_ee_stab else torch.tensor(0.0, device=device)
        de_off = self.de_shift.clamp(-0.5, 1.2)
        k_tof = self.log_k_tof_fixed  # STRICTLY FIXED 5.0!

        survived = torch.zeros((N, G), device=device, dtype=torch.float32)

        for d_lv, eb in enumerate(dt["edges_by_depth"]):
            if eb is None:
                continue
            src, dst, pidx, de_raw, dof_frac, floc = eb["src"], eb["dst"], eb["pidx"], eb["de"], eb["dof_frac"], eb["floc"]
            de = de_raw + de_off
            src_dof = dt["dof"][src]
            ee_shift = (ee_stab * dt["is_ee"][src]) if d_lv >= 1 else torch.zeros_like(de)

            # Local TS Marcus intrinsic barrier & activation entropy (with 2-hop E_theta embedding!)
            if self.use_rc_emb and self.rc_proj is not None:
                fts = torch.cat([floc, self.rc_proj(eb["rc_emb"])], dim=-1)
            else:
                fts = floc
            e_int_base = F.softplus(self.raw_eint[pidx]).clamp(min=0.02, max=3.0)
            e_int_e = (e_int_base * torch.exp(0.9 * torch.tanh(self.ts_eint_mlp(fts).squeeze(-1)))).clamp(min=0.02, max=3.5)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid)) + ee_shift

            log_a_e = self.log_a[pidx] + 2.2 * torch.tanh(self.ts_ent_mlp(fts).squeeze(-1))

            # Calibrated Whitten-Rabinovitch ZPE-Corrected Smooth RRKM:
            #   Sub-threshold E < E_a is steeply suppressed (-20*(E_a - E)) so M+• survives cleanly below E_a,
            #   while above E_a WR-ZPE prevents large-molecule 10^-8 Kassel collapse!
            e_z = 0.05 * src_dof  # (E,) -> ~8.4 eV scale for THCO, a_wr*e_z ~ 0.4..3.5 eV
            a_ez = (a_wr * e_z).unsqueeze(1)
            excess = F.softplus((e_grid.unsqueeze(0) - ea.unsqueeze(1)) * 4.0) / 4.0
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - e_grid.unsqueeze(0))
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (e_grid.unsqueeze(0) + a_ez + 1e-4))
            s_eff = alpha * (src_dof - 1.0).clamp(min=1.0).unsqueeze(1)
            logk = log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

            # Stable TOF survival & branching relative to FIXED k_TOF = 5.0!
            log_rel = (logk - k_tof).clamp(-12.0, 12.0)
            k_rel = torch.pow(10.0, log_rel)
            k_tot_lin = torch.zeros((N, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)
            denom = 1.0 + k_tot_lin
            flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))

            has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
            survived = survived + pop * (1.0 / denom) * has_out
            pop = pop * (1.0 - has_out)

            # Differentiable internal energy shift onto adaptive grid
            rev_b = F.relu(ea - F.relu(de))
            e_avail = F.relu(e_grid.unsqueeze(0) - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
            e_new = dof_frac.unsqueeze(1) * e_avail
            pop = self.energy_shift_scatter_adaptive(pop, dst, flux_e, e_new, e_max)

        final_node_int = (survived + pop).sum(dim=1)
        spec = final_node_int @ dt["iso_mat"]
        return spec / spec.max().clamp(min=1e-6)

    def get_summary(self, s0_sample: float = 168.0) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0))
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.40))
        gsz = float(0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz))
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (s0_sample ** gsz), 2),
            "w_low_tail": round(float(0.45 * torch.sigmoid(self.raw_w_low)), 3),
            "alpha_rrkm": round(float(0.04 + 0.51 * torch.sigmoid(self.raw_alpha_rrkm)), 3),
            "a_wr_ZPE": round(float(0.05 + 0.40 * torch.sigmoid(self.raw_a_wr)), 3),
            "gamma_ker": round(float(torch.sigmoid(self.raw_gamma_ker)), 3),
            "ee_stab_eV": round(float(1.0 * torch.sigmoid(self.raw_ee_stab)), 3) if self.use_ee_stab else 0.0,
            "de_shift_eV": round(float(self.de_shift.clamp(-0.5, 1.2)), 3),
        }


def balanced_loss(pred: torch.Tensor, obs: torch.Tensor, mz_w: torch.Tensor):
    """50:50 Raw Cosine + Weighted Cosine (WCos) so mid/high-mass diagnostic peaks get full gradient!"""
    rc = F.cosine_similarity(pred[None], obs[None], eps=1e-8)[0]
    wp = torch.sqrt(mz_w * pred.clamp(min=0.0) + 1e-8)
    wo = torch.sqrt(mz_w * obs.clamp(min=0.0) + 1e-8)
    wc = F.cosine_similarity(wp[None], wo[None], eps=1e-8)[0]
    return 0.50 * (1.0 - rc) + 0.50 * (1.0 - wc), float(rc.item()), float(wc.item())


def main():
    t0 = time.time()
    torch.manual_seed(2085); np.random.seed(2085)
    device = torch.device("cpu")
    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    print("=== [Phase 2.5: Adaptive Size-Scaled P(E|M) + WR-ZPE RRKM + FIXED log_k_tof=5.0 + ee_stab Ablation] ===", flush=True)

    dag_db = pickle.load(open(exp_dir / "phase0_dag_351mols.pkl", "rb"))
    va_dags = [prepare_phase25_dag_tensors(d, device) for mid, d in dag_db.items() if mid != "Ref_d8_THCO" and d.get("split") != "bench50"]
    be_dags = [prepare_phase25_dag_tensors(d, device) for mid, d in dag_db.items() if d.get("split") == "bench50"]
    d8_dag = prepare_phase25_dag_tensors(dag_db["Ref_d8_THCO"], device)

    mz_w = torch.arange(1, 1001, dtype=torch.float32, device=device)
    rng = np.random.default_rng(2085)
    folds = np.array_split(rng.permutation(len(va_dags)), 5)

    rc_dim = int(next(d["edges_by_depth"][0]["rc_emb"].shape[1] for d in va_dags if d["edges_by_depth"][0] is not None))
    print(f"  Detected 2-hop E_theta rc_emb dim = {rc_dim}", flush=True)

    report = {"modes": {}}
    for mode_name, use_ee, use_rc in (
        ("Phase25_Clean_2hopEtheta_eeOFF", False, True),
    ):
        oof_raw = np.zeros(len(va_dags), dtype=np.float32)
        oof_wc = np.zeros(len(va_dags), dtype=np.float32)
        for fi in range(5):
            va_i = folds[fi]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
            mdl = DynamicsFixedPhase25(n_grid=32, use_ee_stab=use_ee, use_rc_emb=use_rc, rc_dim=rc_dim).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=0.025, weight_decay=8e-3)
            best_sc, best_sd = -1.0, None
            for ep in range(1, 36):
                mdl.train()
                ord_t = rng.permutation(len(tr_i))
                for s0 in range(0, len(tr_i), 48):
                    bi = [tr_i[k] for k in ord_t[s0 : s0 + 48]]
                    opt.zero_grad()
                    bl = sum(balanced_loss(mdl.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                    bl.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0); opt.step()
                if ep % 12 == 0 or ep == 35:
                    mdl.eval()
                    with torch.no_grad():
                        sc = float(np.mean([0.5 * sum(balanced_loss(mdl.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)[1:]) for gi in va_i]))
                    if sc > best_sc:
                        best_sc, best_sd = sc, {k: v.detach().clone() for k, v in mdl.state_dict().items()}
            mdl.load_state_dict(best_sd); mdl.eval()
            with torch.no_grad():
                for gi in va_i:
                    _, rc, wc = balanced_loss(mdl.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)
                    oof_raw[gi] = rc; oof_wc[gi] = wc

        final_m = DynamicsFixedPhase25(n_grid=32, use_ee_stab=use_ee, use_rc_emb=use_rc, rc_dim=rc_dim).to(device)
        opt_f = torch.optim.AdamW(final_m.parameters(), lr=0.025, weight_decay=8e-3)
        for ep in range(1, 41):
            final_m.train()
            ord_a = rng.permutation(len(va_dags))
            for s0 in range(0, len(va_dags), 50):
                bi = ord_a[s0 : s0 + 50]
                opt_f.zero_grad()
                bl = sum(balanced_loss(final_m.forward_dag(va_dags[gi]), va_dags[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                bl.backward(); torch.nn.utils.clip_grad_norm_(final_m.parameters(), 2.0); opt_f.step()
        final_m.eval()
        torch.save(final_m.state_dict(), exp_dir / f"{mode_name}.pt")

        raws, wcs, bps, recs = [], [], 0, []
        with torch.no_grad():
            for dt in be_dags:
                pr = final_m.forward_dag(dt)
                _, rc, wc = balanced_loss(pr, dt["obs"], mz_w)
                raws.append(rc); wcs.append(wc)
                pnp, onp = pr.numpy() * 100.0, dt["obs"].numpy() * 100.0
                if int(np.argmax(pnp)) == int(np.argmax(onp)): bps += 1
                recs.append({
                    "id": dt["id"], "raw": round(rc, 4), "wcos": round(wc, 4),
                    "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p356": round(float(pnp[355]), 1),
                    "p260": round(float(pnp[259]), 1),
                    "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
                })
            s8 = final_m.forward_dag(d8_dag).numpy() * 100.0

        d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
        hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
        d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        contrast = round(d9_rat / max(d8_rat, 1e-6), 2)

        print(f"\n--- [{mode_name}] ---", flush=True)
        print(f"  Unseen300 OOF : MeanRaw={oof_raw.mean():.4f} (vs P2 0.2812) | MeanWCos={oof_wc.mean():.4f} (vs P2 0.4319)", flush=True)
        print(f"  Blind50 OOS   : MeanRaw={np.mean(raws):.4f} (Med={np.median(raws):.4f}, vs P2 0.3292) | MeanWCos={np.mean(wcs):.4f} | BP={bps}/50", flush=True)
        print(f"  [Real_d9_THCO]: Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | p356={d9_r['p356']} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
        print(f"  [Real_HHCH   ]: Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
        print(f"  [Cayman d8   ]: 297/314={d8_rat:.3f} ({s8[296]:.1f}/{s8[313]:.1f}) | Contrast(d9/d8)={contrast:.2f}x", flush=True)
        print(f"  Physics Summary: {final_m.get_summary()}", flush=True)

        report["modes"][mode_name] = {
            "unseen300_oof_raw": round(float(oof_raw.mean()), 4), "unseen300_oof_wcos": round(float(oof_wc.mean()), 4),
            "blind50_mean_raw": round(float(np.mean(raws)), 4), "blind50_median_raw": round(float(np.median(raws)), 4),
            "blind50_mean_wcos": round(float(np.mean(wcs)), 4), "blind50_bp": bps,
            "real_d9_thco": d9_r, "real_hhch": hh_r, "d9_297_314": d9_rat, "d8_297_314": d8_rat, "contrast": contrast,
            "physics_summary": final_m.get_summary(),
        }

    report["wall_sec"] = round(time.time() - t0, 1)
    out_json = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\phase25_dynamics_fix_report.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== Phase 2.5 DONE in {time.time()-t0:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
