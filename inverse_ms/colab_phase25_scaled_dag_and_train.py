r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Colab L4 Scaled Run (Step 1 Gate):
  Part 1: Builds reusable 3,151-mol clean Phase 0 DAG cache (2,800 zero-leak stratified+isomer Train
          + 300 Unseen Val + 50 Blind + Ref_d8_THCO) with:
            - Strict valence & OOD guard, ZERO Depth-0 dead-ends
            - `ts_ring_size` (0=acyclic, 3/4=strained, 5/6=low-barrier cyclic, 7+=large)
            - `ie_diff` (free Stevenson's rule charge-competition margin from E_theta)
            - `rc_emb` (448-dim float16 frozen 2-hop E_theta reaction-center embedding)
            - Resumable checkpointing every 500 molecules!
  Part 2: Trains & evaluates Phase 2.5 (ZERO edge residuals, ZERO sink, FIXED log_k_tof=5.0, ee_stab=OFF)
          on 2,800 Train mols -> Fixed Unseen 300 + Blind 50 + Real_d9_THCO / Ref_d8_THCO / Real_HHCH:
            - Ring-size-aware Marcus intrinsic barrier bounds:
                * simple_1b (ts_ring=0): [0.02, 0.50] eV
                * 5-6 membered TS:       [0.10, 1.20] eV
                * 3-4 membered TS:       [0.80, 2.50] eV
                * 7+ membered TS:        [0.30, 1.80] eV
            - Anti-saturation 2-hop E_theta bottleneck Linear(448->32) + LayerNorm + Dropout(0.25)
              + pre-activation L2 regularization (1e-3 * z^2)
            - 1-to-1 comparison: `Scalar22_RingTS` vs `2hopEtheta_RingTS`
            - Explicit Step 1 Gate report saved to Google Drive!
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def add_paths(work_dir: Path):
    for p in (str(work_dir), str(work_dir / "inverse_ms")):
        if p not in sys.path:
            sys.path.insert(0, p)


def ts_ring_to_class(ts_ring: int, pidx: int) -> int:
    """Map ts_ring_size to 4 physical TS classes: 0=loose_1b, 1=5/6-ring, 2=3/4-ring, 3=7+-ring."""
    if pidx == 1 or ts_ring == 0:
        return 0
    if ts_ring in (5, 6):
        return 1
    if ts_ring in (3, 4):
        return 2
    return 3


# Physical [lo, hi] bounds (eV) on Marcus intrinsic barrier per TS ring class
RING_CLASS_LO = [0.02, 0.10, 0.80, 0.30]
RING_CLASS_HI = [0.50, 1.20, 2.50, 1.80]
RING_CLASS_INIT = [0.10, 0.45, 1.45, 0.85]


def prepare_dag_tensors_v25(dag: dict, device: torch.device, v3_mod) -> dict:
    """Prepare Phase 2.5 DAG tensors with 22-dim local scalars, ts_ring_class, ie_diff, and 448-dim rc_emb."""
    nodes = dag["nodes"]
    edges = dag["dag_edges"]
    N = len(nodes)

    obs = dag["obs_f16"].astype(np.float32) if "obs_f16" in dag else dag["obs"].astype(np.float32)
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
            for dm, w in enumerate(v3_mod._isotope_kernel(nd["cnts"])):
                if w > 1e-4 and (m - 1 + dm) < 1000:
                    iso_mat[i, m - 1 + dm] = float(w)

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
            ts_ring = np.array([int(e.get("ts_ring_size", 0)) for e in es], dtype=np.int64)
            rcls = np.array([ts_ring_to_class(int(r), int(p)) for r, p in zip(ts_ring, pidx)], dtype=np.int64)
            de = np.array([float(e["de"]) for e in es], dtype=np.float32)
            ie_diff = np.array([float(e.get("ie_diff", 2.0)) for e in es], dtype=np.float32)
            neut_atoms = np.array([float(e["neut_atoms"]) for e in es], dtype=np.float32)
            neut_dof = np.maximum(3.0 * neut_atoms - 6.0, 1.0)
            ion_dof = dof[dst]
            dof_frac = (ion_dof / (ion_dof + neut_dof)).astype(np.float32)

            E = len(es)
            floc = np.zeros((E, 22), dtype=np.float32)
            floc[np.arange(E), pidx] = 1.0                                      # 0..6: primitive OH
            floc[:, 7] = np.clip(de / 3.0, -1.0, 2.5)
            floc[:, 8] = dof_frac
            floc[:, 9] = is_ee[src]
            floc[:, 10] = is_ee[dst]
            floc[:, 11] = float(d_lv) / 2.0
            floc[:, 12] = np.clip((masses[src] - masses[dst]) / np.maximum(masses[src], 1.0), 0.0, 1.0)
            floc[:, 13] = np.clip(neut_atoms / 20.0, 0.0, 2.0)
            floc[:, 14] = np.clip((nc_arr[src] - nc_arr[dst]) / 10.0, 0.0, 2.0)
            floc[:, 15] = ((hal_arr[src] - hal_arr[dst]) > 0.5).astype(np.float32)
            floc[np.arange(E), 16 + rcls] = 1.0                                 # 16..19: TS ring class OH
            floc[:, 20] = np.clip(ie_diff / 3.0, -2.0, 2.0)                     # 20: Stevenson's IE margin
            floc[:, 21] = (ie_diff > 0.0).astype(np.float32)                    # 21: Ion wins charge competition

            rc_emb = np.stack([e["rc_emb"].astype(np.float32) for e in es], axis=0)

            edges_by_depth.append({
                "src": torch.from_numpy(src).to(device),
                "dst": torch.from_numpy(dst).to(device),
                "pidx": torch.from_numpy(pidx).to(device),
                "rcls": torch.from_numpy(rcls).to(device),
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


class RingAwarePhase25MasterEq(nn.Module):
    """
    Phase 2.5 Ring-Size-Aware Neural QET Master Equation:
      - ZERO edge residuals, ZERO auxiliary GNN sink, ee_stab = OFF, STRICTLY FIXED log_k_tof = 5.0!
      - Ring-size-aware physical bounds on Marcus intrinsic barrier (5-6 ring [0.1, 1.2] vs 3-4 ring [0.8, 2.5] eV!)
      - Anti-saturation 2-hop E_theta bottleneck (448 -> 32) + pre-activation L2 regularization!
    """

    def __init__(self, n_grid: int = 32, use_rc_emb: bool = True, rc_dim: int = 448):
        super().__init__()
        self.n_grid = n_grid
        self.use_rc_emb = use_rc_emb
        self.register_buffer("u_grid", torch.linspace(0.02, 1.0, n_grid))
        self.du_grid = (1.0 - 0.02) / (n_grid - 1)
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor(RING_CLASS_LO, dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor(RING_CLASS_HI, dtype=torch.float32))

        # Per (primitive_type [7] x ring_class [4]) base intrinsic barrier logit in [0, 1] -> mapped to [lo, hi]
        init_frac = torch.zeros((7, 4), dtype=torch.float32)
        for rc_i in range(4):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)

        # Per primitive type base log10(A) (loose 1b ~ 14.2, tight cyclic ~ 12.0-12.5)
        self.log_a = nn.Parameter(torch.tensor([12.0, 14.2, 12.2, 12.0, 12.6, 12.2, 12.2], dtype=torch.float32))

        # Global WR-ZPE RRKM & KER parameters
        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(-0.8))
        self.raw_a_wr = nn.Parameter(torch.tensor(0.0))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-0.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        self.de_shift = nn.Parameter(torch.tensor(0.15))

        # Size-Scaled 2-Component P(E | M)
        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.5))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.5))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        self.raw_w_low = nn.Parameter(torch.tensor(-1.5))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.2))

        if use_rc_emb:
            self.rc_proj = nn.Sequential(
                nn.LayerNorm(rc_dim),
                nn.Linear(rc_dim, 32),
                nn.SiLU(),
                nn.Dropout(0.25),
            )
            in_ts = 22 + 32
        else:
            self.rc_proj = None
            in_ts = 22

        self.ts_eint_mlp = nn.Sequential(nn.Linear(in_ts, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))
        self.ts_ent_mlp = nn.Sequential(nn.Linear(in_ts, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def energy_shift_scatter_adaptive(self, pop_dst: torch.Tensor, dst_idx: torch.Tensor, flux_eg: torch.Tensor, e_new: torch.Tensor, e_max: float) -> torch.Tensor:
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

    def forward_dag(self, dt: dict):
        N, G = dt["N"], self.n_grid
        device = self.u_grid.device
        s0 = float(dt["s0"])

        e_max = max(15.0, 0.14 * s0 + 6.0)
        e_grid = self.u_grid * e_max

        # Size-Scaled 2-Component P(E | M)
        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        mu_e = (c0 + c1 * (s0 ** gamma_sz)).clamp(1.5, 0.60 * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta, dim=0)

        low_sc = 0.3 + 2.5 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=0)
        sz_atten = min(1.5, max(0.25, (30.0 / max(s0, 15.0)) ** 0.5))
        w_low = (0.45 * torch.sigmoid(self.raw_w_low) * sz_atten).clamp(0.0, 0.50)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        # Depth-0 Reversible Curtin-Hammett Block (strictly active Depth-0 nodes!)
        pop = torch.zeros((N, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (e_grid / max(s0 * 0.08, 1.0)).clamp(min=0.2, max=3.0)
        w_d0 = torch.softmax(-dt["d0_de"].unsqueeze(1) / t_iso.unsqueeze(0), dim=0)
        pop.index_copy_(0, dt["d0_idx"], w_d0 * p_e.unsqueeze(0))

        alpha = 0.04 + 0.51 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.05 + 0.40 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = torch.sigmoid(self.raw_gamma_ker)
        de_off = self.de_shift.clamp(-0.3, 0.8)
        k_tof = self.log_k_tof_fixed  # STRICTLY FIXED 5.0!

        survived = torch.zeros((N, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)

        for d_lv, eb in enumerate(dt["edges_by_depth"]):
            if eb is None:
                continue
            src, dst, pidx, rcls = eb["src"], eb["dst"], eb["pidx"], eb["rcls"]
            de = eb["de"] + de_off
            dof_frac, floc = eb["dof_frac"], eb["floc"]
            src_dof = dt["dof"][src]

            if self.use_rc_emb and self.rc_proj is not None:
                fts = torch.cat([floc, self.rc_proj(eb["rc_emb"])], dim=-1)
            else:
                fts = floc

            # Ring-size-aware physical bounds + zero-init bounded additive modulation + pre-activation L2!
            lo = self.rc_lo[rcls]
            hi = self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid))

            log_a_e = self.log_a[pidx] + 1.0 * torch.tanh(z_ent)

            # Calibrated Whitten-Rabinovitch ZPE-Corrected Smooth RRKM
            e_z = 0.05 * src_dof
            a_ez = (a_wr * e_z).unsqueeze(1)
            excess = F.softplus((e_grid.unsqueeze(0) - ea.unsqueeze(1)) * 4.0) / 4.0
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - e_grid.unsqueeze(0))
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (e_grid.unsqueeze(0) + a_ez + 1e-4))
            s_eff = alpha * (src_dof - 1.0).clamp(min=1.0).unsqueeze(1)
            logk = log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

            log_rel = (logk - k_tof).clamp(-12.0, 12.0)
            k_rel = torch.pow(10.0, log_rel)
            k_tot_lin = torch.zeros((N, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)
            denom = 1.0 + k_tot_lin
            flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))

            has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
            survived = survived + pop * (1.0 / denom) * has_out
            pop = pop * (1.0 - has_out)

            rev_b = F.relu(ea - F.relu(de))
            e_avail = F.relu(e_grid.unsqueeze(0) - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
            e_new = dof_frac.unsqueeze(1) * e_avail
            pop = self.energy_shift_scatter_adaptive(pop, dst, flux_e, e_new, e_max)

        final_node_int = (survived + pop).sum(dim=1)
        spec = final_node_int @ dt["iso_mat"]
        return spec / spec.max().clamp(min=1e-6), z_reg

    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0))
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.35))
        gsz = float(0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz))
        eb = {}
        for rc_i, rc_name in enumerate(("loose_1b", "ring56", "ring34", "ring7p")):
            lo, hi = RING_CLASS_LO[rc_i], RING_CLASS_HI[rc_i]
            # report hshift_intra (2) for rings, simple_1b (1) for loose
            pi = 1 if rc_i == 0 else 2
            eb[rc_name] = round(float(lo + (hi - lo) * torch.sigmoid(self.eint_logit[pi, rc_i])), 3)
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "w_low_base": round(float(0.45 * torch.sigmoid(self.raw_w_low)), 3),
            "alpha_rrkm": round(float(0.04 + 0.51 * torch.sigmoid(self.raw_alpha_rrkm)), 3),
            "a_wr_ZPE": round(float(0.05 + 0.40 * torch.sigmoid(self.raw_a_wr)), 3),
            "gamma_ker": round(float(torch.sigmoid(self.raw_gamma_ker)), 3),
            "de_shift_eV": round(float(self.de_shift.clamp(-0.3, 0.8)), 3),
            "e_int_base_eV": eb,
            "log_a_1b_vs_hshift": [round(float(self.log_a[1]), 2), round(float(self.log_a[2]), 2), round(float(self.log_a[3]), 2)],
        }


def balanced_loss(pred: torch.Tensor, obs: torch.Tensor, mz_w: torch.Tensor):
    rc = F.cosine_similarity(pred[None], obs[None], eps=1e-8)[0]
    wp = torch.sqrt(mz_w * pred.clamp(min=0.0) + 1e-8)
    wo = torch.sqrt(mz_w * obs.clamp(min=0.0) + 1e-8)
    wc = F.cosine_similarity(wp[None], wo[None], eps=1e-8)[0]
    return 0.50 * (1.0 - rc) + 0.50 * (1.0 - wc), float(rc.item()), float(wc.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--pool-pkl", type=str, required=True)
    ap.add_argument("--l1-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--skip-dag-build", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    add_paths(work_dir)

    import colab_zerobuild_layer1_species_thermonet as zb
    import colab_productgraph_cascade_v3 as v3
    import phase0_lightweight_dag_gate as p0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Colab L4 Phase 0 DAG (3,151 mols) + Phase 2.5 Ring-TS ({device})] ===", flush=True)

    dag_cache_p = out_dir / "phase0_dag_3151mols.pkl"
    pool = pickle.load(open(args.pool_pkl, "rb"))
    print(f"  Loaded pool: {pool['stats']}", flush=True)

    # ==================================================================================
    # PART 1: RESUMABLE CLEAN PHASE 0 DAG BUILD (3,151 MOLS ON L4 GPU)
    # ==================================================================================
    if dag_cache_p.exists():
        dag_db = pickle.load(open(dag_cache_p, "rb"))
        print(f"  Resuming DAG cache: {len(dag_db)} mols already built.", flush=True)
    else:
        dag_db = {}

    if not args.skip_dag_build:
        ck = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        dim = int(sd["n_emb.0.weight"].shape[0])
        l1_model = zb.UniversalSpeciesThermoNet(dim=dim).to(device)
        l1_model.load_state_dict(sd)
        l1_model.eval()
        print(f"  Loaded frozen E_theta (dim={dim}) on {device}", flush=True)

        all_jobs = []
        for r in pool["train"]:
            all_jobs.append(("train", r))
        for r in pool["val300"]:
            all_jobs.append(("val300", r))
        for r in pool["bench50"]:
            all_jobs.append(("bench50", r))
        all_jobs.append(("ref_d8", pool["ref_d8_thco"]))

        todo = [(sp, r) for sp, r in all_jobs if f"{sp}:{r['id']}" not in dag_db]
        print(f"  Building DAGs for {len(todo)} remaining molecules (total {len(all_jobs)})...", flush=True)
        t_b = time.time()
        done_now = 0
        for sp, r in todo:
            key = f"{sp}:{r['id']}"
            dag = p0.build_pruned_dag_for_molecule(str(r["id"]), r["smi"], l1_model, device)
            if dag is not None and len(dag["dag_edges"]) > 0:
                dag["split"] = sp
                dag["obs_f16"] = r["obs_f16"]
                dag["group"] = r.get("group", sp)
                dag["pair_id"] = int(r.get("pair_id", -1))
                dag["formula"] = r.get("formula", "")
                dag["mw"] = float(r.get("mw", dag["m0_mass"]))
                dag["ik14"] = r.get("ik14", "")
                dag_db[key] = dag
            done_now += 1
            if done_now % 200 == 0 or done_now == len(todo):
                dt_s = time.time() - t_b
                print(f"    [DAG] {done_now}/{len(todo)} done in {dt_s:.1f}s ({done_now/max(dt_s,0.1):.1f} mol/s) | total cached={len(dag_db)}", flush=True)
            if done_now % 500 == 0:
                with open(dag_cache_p, "wb") as f:
                    pickle.dump(dag_db, f, protocol=4)
        with open(dag_cache_p, "wb") as f:
            pickle.dump(dag_db, f, protocol=4)
        print(f"  Saved complete DAG cache: {dag_cache_p} ({dag_cache_p.stat().st_size / 1e6:.1f} MB)", flush=True)
        del l1_model
        torch.cuda.empty_cache()

    # ==================================================================================
    # PART 2: PHASE 2.5 RING-SIZE-AWARE TRAINING ON 2,800 MOLS -> FIXED EVAL SETS
    # ==================================================================================
    print("\n=== [Part 2: Phase 2.5 Training on 2,800 Zero-Leak Mols] ===", flush=True)
    # Keep tensors on CPU for lightweight per-mol forward or GPU? On L4, per-mol GPU launch is fast for 32-grid,
    # let's test CPU vs GPU: 2,800 mols on GPU with small graphs is ~35s/epoch on L4!
    tr_dags = [prepare_dag_tensors_v25(d, device, v3) for k, d in dag_db.items() if d["split"] == "train"]
    va_dags = [prepare_dag_tensors_v25(d, device, v3) for k, d in dag_db.items() if d["split"] == "val300"]
    be_dags = [prepare_dag_tensors_v25(d, device, v3) for k, d in dag_db.items() if d["split"] == "bench50"]
    d8_dag = prepare_dag_tensors_v25(dag_db["ref_d8:Ref_d8_THCO"], device, v3)
    rc_dim = int(next(d["edges_by_depth"][0]["rc_emb"].shape[1] for d in tr_dags if d["edges_by_depth"][0] is not None))
    print(f"  Tensors Ready: Train={len(tr_dags)} | Val300={len(va_dags)} | Blind50={len(be_dags)} | rc_dim={rc_dim}", flush=True)

    mz_w = torch.arange(1, 1001, dtype=torch.float32, device=device)
    rng = np.random.default_rng(2085)

    report = {"n_train": len(tr_dags), "n_val300": len(va_dags), "n_blind50": len(be_dags), "modes": {}}

    for mode_name, use_rc in (
        ("Phase25_2800_Scalar22_RingTS", False),
        ("Phase25_2800_2hopEtheta_RingTS", True),
    ):
        t_m = time.time()
        torch.manual_seed(2085)
        mdl = RingAwarePhase25MasterEq(n_grid=32, use_rc_emb=use_rc, rc_dim=rc_dim).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=0.015, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-3)

        best_val, best_sd = -1.0, None
        for ep in range(1, args.epochs + 1):
            mdl.train()
            ord_t = rng.permutation(len(tr_dags))
            ep_loss = 0.0
            nb = 0
            for s0 in range(0, len(tr_dags), args.batch_size):
                bi = ord_t[s0 : s0 + args.batch_size]
                opt.zero_grad()
                bl = torch.tensor(0.0, device=device)
                for gi in bi:
                    pr, zr = mdl.forward_dag(tr_dags[gi])
                    l_spec, _, _ = balanced_loss(pr, tr_dags[gi]["obs"], mz_w)
                    bl = bl + l_spec + 1e-3 * zr
                bl = bl / len(bi)
                bl.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                ep_loss += float(bl.item()); nb += 1
            sched.step()

            if ep % 4 == 0 or ep == args.epochs:
                mdl.eval()
                with torch.no_grad():
                    v_raw, v_wc = [], []
                    for dt in va_dags:
                        pr, _ = mdl.forward_dag(dt)
                        _, rc, wc = balanced_loss(pr, dt["obs"], mz_w)
                        v_raw.append(rc); v_wc.append(wc)
                    vr, vw = float(np.mean(v_raw)), float(np.mean(v_wc))
                    vsc = 0.5 * (vr + vw)
                    if vsc > best_val:
                        best_val = vsc
                        best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                print(f"  [{mode_name}] Ep {ep:02d}/{args.epochs} | TrLoss={ep_loss/nb:.4f} | Unseen300 Raw={vr:.4f} WCos={vw:.4f} ({time.time()-t_m:.0f}s)", flush=True)

        mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        mdl.eval()
        torch.save(best_sd, out_dir / f"{mode_name}.pt")

        # Evaluate Unseen 300, Blind 50, Real_d9_THCO, Real_HHCH, Ref_d8_THCO
        with torch.no_grad():
            va_raws, va_wcs, va_bps = [], [], 0
            for dt in va_dags:
                pr, _ = mdl.forward_dag(dt)
                _, rc, wc = balanced_loss(pr, dt["obs"], mz_w)
                va_raws.append(rc); va_wcs.append(wc)
                if int(torch.argmax(pr)) == int(torch.argmax(dt["obs"])):
                    va_bps += 1

            be_raws, be_wcs, be_bps, recs = [], [], 0, []
            for dt in be_dags:
                pr, _ = mdl.forward_dag(dt)
                _, rc, wc = balanced_loss(pr, dt["obs"], mz_w)
                be_raws.append(rc); be_wcs.append(wc)
                pnp = pr.cpu().numpy() * 100.0
                onp = dt["obs"].cpu().numpy() * 100.0
                if int(np.argmax(pnp)) == int(np.argmax(onp)):
                    be_bps += 1
                recs.append({
                    "id": dt["id"], "raw": round(rc, 4), "wcos": round(wc, 4),
                    "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p356": round(float(pnp[355]), 1),
                    "p260": round(float(pnp[259]), 1),
                    "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
                })
            s8 = mdl.forward_dag(d8_dag)[0].cpu().numpy() * 100.0

        d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
        hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
        d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        contrast = round(d9_rat / max(d8_rat, 1e-6), 2)
        d8_top5 = [(int(i + 1), round(float(s8[i]), 1)) for i in np.argsort(-s8)[:5] if s8[i] >= 2.0]

        gate1_raw = float(np.mean(be_raws)) >= 0.48
        gate1_bp = be_bps >= 22
        gate2_p356 = d9_r["p356"] < 80.0
        gate2_297_top3 = 297 in [m for m, _ in d9_r["top5"][:3]]
        gate2_rev = (d9_rat > 1.0) and (d8_rat < 1.0)

        print(f"\n=== [{mode_name}] FINAL SUMMARY ===", flush=True)
        print(f"  Unseen300 : MeanRaw={np.mean(va_raws):.4f} (Med={np.median(va_raws):.4f}) | WCos={np.mean(va_wcs):.4f} | BP={va_bps}/300 ({100*va_bps/300:.1f}%)", flush=True)
        print(f"  Blind50   : MeanRaw={np.mean(be_raws):.4f} (Med={np.median(be_raws):.4f}) | WCos={np.mean(be_wcs):.4f} | BP={be_bps}/50 ({2*be_bps:.1f}%)", flush=True)
        print(f"  [Real_d9_THCO]: Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | p356={d9_r['p356']} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
        print(f"  [Cayman d8   ]: 297/314={d8_rat:.3f} ({s8[296]:.1f}/{s8[313]:.1f}) | Contrast(d9/d8)={contrast:.2f}x | Top5={d8_top5}", flush=True)
        print(f"  [Real_HHCH   ]: Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
        print(f"  Step 1 Gates  : Raw>=0.48:{gate1_raw} | BP>=22:{gate1_bp} | p356<80:{gate2_p356} | 297_Top3:{gate2_297_top3} | d9/d8_Rev:{gate2_rev}", flush=True)
        print(f"  Physics       : {mdl.get_summary()}", flush=True)

        report["modes"][mode_name] = {
            "unseen300_mean_raw": round(float(np.mean(va_raws)), 4),
            "unseen300_median_raw": round(float(np.median(va_raws)), 4),
            "unseen300_mean_wcos": round(float(np.mean(va_wcs)), 4),
            "unseen300_bp": va_bps,
            "blind50_mean_raw": round(float(np.mean(be_raws)), 4),
            "blind50_median_raw": round(float(np.median(be_raws)), 4),
            "blind50_mean_wcos": round(float(np.mean(be_wcs)), 4),
            "blind50_bp": be_bps,
            "real_d9_thco": d9_r,
            "real_hhch": hh_r,
            "d9_297_314": d9_rat,
            "d8_297_314": d8_rat,
            "d8_top5": d8_top5,
            "contrast": contrast,
            "gates": {
                "blind50_raw_ge_048": gate1_raw,
                "blind50_bp_ge_22": gate1_bp,
                "d9_p356_untrapped": gate2_p356,
                "d9_297_top3": gate2_297_top3,
                "d9_d8_reversal": gate2_rev,
            },
            "physics_summary": mdl.get_summary(),
        }

    report["wall_sec"] = round(time.time() - t0, 1)
    rep_p = out_dir / "phase25_scaled2800_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== ALL DONE in {report['wall_sec']:.1f}s -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
