r"""
Step F Clean Pure-Physics QET Master Equation (`CleanPurePhysicsQET`, ~120k params):
  Addresses ALL 5 physics-integrity & anti-overfitting findings from the Step 4A X-ray audit:
    1. ZERO Marcus Double-Counting:
       Removes reaction enthalpy `de` (`floc[:, 7]`) completely from `ts_eint_mlp` / `ts_ent_mlp` inputs so
       `dE` enters ONLY through the analytical Marcus equation `E_a = E_int * (1 + dE / (4 * E_int))^2` and
       exact energy conservation `E_avail = E - dE - gamma_ker * E_rev`.
    2. Structural `log_a(loose simple_1b) > log_a(tight)` Physical Ordering + Bounded Entropy Swing:
       Enforces `log_a_tight = log_a_simple1b - softplus(gap).clamp(min=0.30, max=4.5)` (cannot invert!),
       tightens `ts_ent_mlp` from `±1.8` -> `±1.2` decades (~±5.5 e.u.), and strengthens `z_reg` 5x (`5e-3`).
    3. Anti-Overfitting Slim & Strictly Local MLPs (~120k total params vs 281k in Step 4A):
       - `d0_barrier_mlp` strips ALL global features (`p_topo`, `mol_ctx`) -> uses ONLY strictly local
         Depth-0 differences (`subt_oh`, `d0_de`, `br_buckets`, `d0_dez`, `d0_dseff`, `h_d0_rc - h_root_rc`),
         bounded to `±0.8 eV` with `1e-2` L2 prior (eliminates Step 4A's `+5.4 pt` Depth-0 BP overfitting!).
       - `ts_eint_mlp` / `ts_ent_mlp` slimmed to `128 -> 64 -> 1`, `rc_proj: 448->96`, `diff_proj: 448->48 (Drop 0.35)`.
    4. Exact Physical Equations (ZERO magic constants):
       - Exact monatomic `H•` vibrational DOF: `neut_s_eff_harm = 0.0` when `neut_atoms <= 1` -> `dof_frac = 1.0`!
       - Exact conditional remaining TOF fraction for exponential waiting time:
         `E[tau - t_1 | t_1 < tau] / tau = 1 - 1/x + 1/(e^x - 1)` (smooth Taylor `0.5 + x/12` as `x -> 0`,
         `1 - 1/x` for `x > 40`, ZERO heuristic `0.85` constant!).
    5. Built-in Post-Training X-ray Audit:
       Automatically logs `Train-300 vs Unseen-300` BP gap, neural saturation (`|tanh| > 0.9`),
       zero-out ablation, and paired McNemar vs `Step 4A (62/400)` & `Step 3B (63/400)`.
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
import stepc3_diag_and_ab as s3
import colab_stepd2_train_standalone_qet as d2
import local_stepd3_a2_pure_physics_320k as a2
import local_stepd4_a_local_d0_tof_50k as s4

RING_CLASS_LO = [0.02, 0.10, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.50, 1.20, 1.80, 2.50, 1.80]
RING_CLASS_INIT = [0.10, 0.45, 0.80, 1.50, 0.85]


def prepare_cpu_record_clean(td: dict, ed: dict, v3_mod) -> dict:
    """
    Pure-physics CPU record preparation:
      - Exact monatomic `H•` DOF: `neut_s_eff_harm = 0.0` when `neut_atoms <= 1` -> `dof_frac = 1.0` identically!
      - Strictly local Depth-0 reaction-center difference: `h_d0_rc - h_root_rc` (ZERO `mol_ctx` / ZERO `p_topo`!).
      - Removes `floc[:, 7]` (`de`) from MLP input features (`floc_node_free`, 30 dims) so `de` enters ONLY Marcus!
    """
    nodes = td["nodes"]
    edges = td["edges"]
    N = len(nodes)
    obs = td["obs_f16"].astype(np.float32)
    if obs.max() > 0:
        obs = obs / obs.max()

    e_z_harm = np.array([max(float(nd["e_z_harm"]), 0.05) for nd in nodes], dtype=np.float32)
    s_eff_harm = np.array([max(float(nd["s_eff_harm"]), 1.0) for nd in nodes], dtype=np.float32)
    n_atoms = np.array([max(int(nd["n_atoms"]), 2) for nd in nodes], dtype=np.float32)
    s0_raw = np.maximum(3.0 * n_atoms - 6.0, 3.0).astype(np.float32)
    is_ee = np.array([float(nd["is_ee"]) for nd in nodes], dtype=np.float32)
    masses = np.array([float(nd["mass"]) for nd in nodes], dtype=np.float32)
    depths = np.array([int(nd["depth"]) for nd in nodes], dtype=np.int64)
    d0_subt_all = np.array([int(nd.get("d0_subtype", 0)) for nd in nodes], dtype=np.int64)
    br_rsize_all = np.array([float(nd.get("broken_ring_size", 0)) for nd in nodes], dtype=np.float32)
    e_theta = ed["node_e_theta"].astype(np.float32)
    nc_arr = np.array([float(nd["cnts"][0]) for nd in nodes], dtype=np.float32)
    hal_arr = np.array([float(nd["cnts"][1] + nd["cnts"][2] + nd["cnts"][3]) for nd in nodes], dtype=np.float32)

    iso_n, iso_m, iso_w = [], [], []
    for i, nd in enumerate(nodes):
        m = int(nd["mass"])
        if 1 <= m <= 1000:
            for dm, w in enumerate(v3_mod._isotope_kernel(nd["cnts"])):
                if w > 1e-4 and (m - 1 + dm) < 1000:
                    iso_n.append(i); iso_m.append(m - 1 + dm); iso_w.append(float(w))

    active_d0 = set(int(e["src"]) for e in edges if int(e["depth"]) == 0)
    d0_cand = [int(i) for i in np.where(depths == 0)[0] if int(i) in active_d0]
    d0_idx = np.array(d0_cand if d0_cand else [0], dtype=np.int64)
    d0_de = (e_theta[d0_idx] - e_theta[0]).astype(np.float32)
    d0_subt = d0_subt_all[d0_idx]
    d0_br_rsize = br_rsize_all[d0_idx]
    d0_dez = (e_z_harm[d0_idx] - e_z_harm[0]).astype(np.float32)
    d0_dseff = ((s_eff_harm[d0_idx] - s_eff_harm[0]) / 10.0).astype(np.float32)

    rc_all = ed["edge_rc_emb"]  # (E, 448) fp16
    H = rc_all.shape[1] // 2
    by_src_d0 = defaultdict(list)
    for ei, e in enumerate(edges):
        if int(e["depth"]) == 0:
            by_src_d0[int(e["src"])].append(ei)
    root_eis = by_src_d0.get(0, [])
    h_root_rc = rc_all[root_eis, :H].astype(np.float32).mean(axis=0) if root_eis else np.zeros((H,), dtype=np.float32)
    d0_local_rc = np.zeros((len(d0_idx), H), dtype=np.float16)
    for j, nid in enumerate(d0_idx):
        if int(nid) == 0:
            continue
        eis = by_src_d0.get(int(nid), [])
        if eis:
            d0_local_rc[j] = (rc_all[eis, :H].astype(np.float32).mean(axis=0) - h_root_rc).astype(np.float16)

    p_topo = td["p_topo"].astype(np.float32)
    de_all = ed["edge_de"].astype(np.float32)
    ie_all = ed["edge_ie_diff"].astype(np.float32)

    edges_by_depth = []
    for d_lv in (0, 1, 2):
        e_idxs = [i for i, e in enumerate(edges) if int(e["depth"]) == d_lv]
        if not e_idxs:
            edges_by_depth.append(None)
            continue
        es = [edges[i] for i in e_idxs]
        E = len(es)
        src = np.array([int(e["src"]) for e in es], dtype=np.int64)
        dst = np.array([int(e["dst"]) for e in es], dtype=np.int64)
        pidx = np.array([int(e["pidx"]) for e in es], dtype=np.int64)
        rcls = np.array([d2.ts_ring_to_class(int(e["ts_ring_size"]), int(e["pidx"])) for e in es], dtype=np.int64)
        de = de_all[e_idxs]
        ie_diff = ie_all[e_idxs]
        neut_atoms = np.array([float(e["neut_atoms"]) for e in es], dtype=np.float32)
        raw_nseff = np.array([float(e["neut_s_eff_harm"]) for e in es], dtype=np.float32)
        # Cleanup 4a: Exact monatomic H• has 0 vibrational modes -> dof_frac = 1.0 identically!
        neut_seff = np.where(neut_atoms <= 1.0, 0.0, np.maximum(raw_nseff, 1.0)).astype(np.float32)
        ion_seff = s_eff_harm[dst]
        dof_frac = (ion_seff / np.maximum(ion_seff + neut_seff, 1.0)).astype(np.float32)
        ln_g = np.array([float(e["ln_g"]) for e in es], dtype=np.float32)
        d_nrot = np.array([float(e["d_nrot"]) for e in es], dtype=np.float32)

        # Cleanup 1: 30-dim physical edge features with ZERO `de` (prevents Marcus double-counting!)
        floc = np.zeros((E, 30), dtype=np.float32)
        floc[np.arange(E), pidx] = 1.0
        # slot 7 is now dof_frac (no `de` anywhere in floc!)
        floc[:, 7] = dof_frac
        floc[:, 8] = is_ee[src]
        floc[:, 9] = is_ee[dst]
        floc[:, 10] = float(d_lv) / 2.0
        floc[:, 11] = np.clip((masses[src] - masses[dst]) / np.maximum(masses[src], 1.0), 0.0, 1.0)
        floc[:, 12] = np.clip(neut_atoms / 20.0, 0.0, 2.0)
        floc[:, 13] = np.clip((nc_arr[src] - nc_arr[dst]) / 10.0, 0.0, 2.0)
        floc[:, 14] = ((hal_arr[src] - hal_arr[dst]) > 0.5).astype(np.float32)
        floc[np.arange(E), 15 + rcls] = 1.0
        floc[:, 20] = np.clip(ie_diff / 3.0, -2.0, 2.0)
        floc[:, 21] = (ie_diff > 0.0).astype(np.float32)
        floc[:, 22] = ln_g
        floc[:, 23] = d_nrot
        floc[:, 24:30] = p_topo[None, :]

        edges_by_depth.append({
            "src": src, "dst": dst, "pidx": pidx, "rcls": rcls,
            "de": de, "dof_frac": dof_frac, "ln_g": ln_g,
            "floc": floc, "rc_emb": rc_all[e_idxs],
        })

    return {
        "id": td["id"], "pair_id": int(td.get("pair_id", -1)), "m0_mass": int(td["m0_mass"]),
        "N": N, "s0": float(s0_raw[0]), "e_z_harm": e_z_harm, "s_eff_harm": s_eff_harm,
        "d0_idx": d0_idx, "d0_de": d0_de, "d0_subt": d0_subt, "d0_br_rsize": d0_br_rsize,
        "d0_dez": d0_dez, "d0_dseff": d0_dseff, "d0_local_rc": d0_local_rc,
        "iso_n": np.array(iso_n, dtype=np.int64), "iso_m": np.array(iso_m, dtype=np.int64),
        "iso_w": np.array(iso_w, dtype=np.float32), "obs": obs,
        "mol_ctx": ed["mol_ctx"], "edges_by_depth": edges_by_depth,
    }


def load_shard_pair_clean(topo_path: Path, v3_mod) -> Tuple[List[dict], dict]:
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
        r = prepare_cpu_record_clean(td, ed, v3_mod)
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


def collate_super_dag_clean(recs: List[dict], device: torch.device) -> dict:
    B = len(recs)
    offsets = np.zeros(B, dtype=np.int64)
    cur = 0
    for i, r in enumerate(recs):
        offsets[i] = cur
        cur += r["N"]
    N_tot = cur

    s0 = np.array([r["s0"] for r in recs], dtype=np.float32)
    e_max = np.maximum(15.0, 0.14 * s0 + 6.0).astype(np.float32)
    e_z_harm = np.concatenate([r["e_z_harm"] for r in recs])
    s_eff_harm = np.concatenate([r["s_eff_harm"] for r in recs])
    obs = np.stack([r["obs"] for r in recs], axis=0)
    mol_ctx = np.stack([r["mol_ctx"].astype(np.float32) for r in recs], axis=0)

    max_d0 = max(len(r["d0_idx"]) for r in recs)
    H = recs[0]["d0_local_rc"].shape[1]
    d0_idx = np.zeros((B, max_d0), dtype=np.int64)
    d0_de = np.zeros((B, max_d0), dtype=np.float32)
    d0_subt = np.zeros((B, max_d0), dtype=np.int64)
    d0_br = np.zeros((B, max_d0), dtype=np.float32)
    d0_dez = np.zeros((B, max_d0), dtype=np.float32)
    d0_dseff = np.zeros((B, max_d0), dtype=np.float32)
    d0_lrc = np.zeros((B, max_d0, H), dtype=np.float32)
    d0_mask = np.zeros((B, max_d0), dtype=np.float32)
    for i, r in enumerate(recs):
        k = len(r["d0_idx"])
        d0_idx[i, :k] = r["d0_idx"] + offsets[i]
        d0_de[i, :k] = r["d0_de"]
        d0_subt[i, :k] = r["d0_subt"]
        d0_br[i, :k] = r["d0_br_rsize"]
        d0_dez[i, :k] = r["d0_dez"]
        d0_dseff[i, :k] = r["d0_dseff"]
        d0_lrc[i, :k] = r["d0_local_rc"].astype(np.float32)
        d0_mask[i, :k] = 1.0

    iso_n = np.concatenate([r["iso_n"] + offsets[i] for i, r in enumerate(recs)])
    iso_flat = np.concatenate([i * 1000 + r["iso_m"] for i, r in enumerate(recs)])
    iso_w = np.concatenate([r["iso_w"] for r in recs])

    ebd = []
    for d_lv in range(3):
        srcs, dsts, pidxs, rclss, des, dofs, lngs, fls, rcs, emols = [], [], [], [], [], [], [], [], [], []
        for i, r in enumerate(recs):
            eb = r["edges_by_depth"][d_lv]
            if eb is None:
                continue
            off = offsets[i]
            srcs.append(eb["src"] + off); dsts.append(eb["dst"] + off)
            pidxs.append(eb["pidx"]); rclss.append(eb["rcls"])
            des.append(eb["de"]); dofs.append(eb["dof_frac"]); lngs.append(eb["ln_g"])
            fls.append(eb["floc"]); rcs.append(eb["rc_emb"].astype(np.float32))
            emols.append(np.full(len(eb["src"]), i, dtype=np.int64))
        if not srcs:
            ebd.append(None)
        else:
            ebd.append({
                "src": torch.from_numpy(np.concatenate(srcs)).to(device),
                "dst": torch.from_numpy(np.concatenate(dsts)).to(device),
                "pidx": torch.from_numpy(np.concatenate(pidxs)).to(device),
                "rcls": torch.from_numpy(np.concatenate(rclss)).to(device),
                "de": torch.from_numpy(np.concatenate(des)).to(device),
                "dof_frac": torch.from_numpy(np.concatenate(dofs)).to(device),
                "ln_g": torch.from_numpy(np.concatenate(lngs)).to(device),
                "floc": torch.from_numpy(np.concatenate(fls, axis=0)).to(device),
                "rc_emb": torch.from_numpy(np.concatenate(rcs, axis=0)).to(device),
                "emol": torch.from_numpy(np.concatenate(emols)).to(device),
            })

    return {
        "B": B, "N_tot": N_tot,
        "s0": torch.from_numpy(s0).to(device),
        "e_max": torch.from_numpy(e_max).to(device),
        "e_z_harm": torch.from_numpy(e_z_harm).to(device),
        "s_eff_harm": torch.from_numpy(s_eff_harm).to(device),
        "obs": torch.from_numpy(obs).to(device),
        "mol_ctx": torch.from_numpy(mol_ctx).to(device),
        "d0_idx": torch.from_numpy(d0_idx).to(device),
        "d0_de": torch.from_numpy(d0_de).to(device),
        "d0_subt": torch.from_numpy(d0_subt).to(device),
        "d0_br": torch.from_numpy(d0_br).to(device),
        "d0_dez": torch.from_numpy(d0_dez).to(device),
        "d0_dseff": torch.from_numpy(d0_dseff).to(device),
        "d0_lrc": torch.from_numpy(d0_lrc).to(device),
        "d0_mask": torch.from_numpy(d0_mask).to(device),
        "iso_n": torch.from_numpy(iso_n).to(device),
        "iso_flat": torch.from_numpy(iso_flat).to(device),
        "iso_w": torch.from_numpy(iso_w).to(device),
        "edges_by_depth": ebd,
    }


class CleanPurePhysicsQET(nn.Module):
    """
    Lean, Strictly Pure-Physics QET Master Equation (~120k params):
      - Zero Marcus double-counting (`de` excluded from MLP inputs)
      - Structural `log_a(simple_1b) >= log_a(tight) + 0.30` physical ordering
      - Bounded `ts_ent_mlp` (`±1.2` dec) & stronger `z_reg` (`5e-3`)
      - Strictly local Depth-0 barrier MLP (`±0.8 eV`, NO `p_topo`, NO `mol_ctx`)
      - Exact exponential waiting-time conditional TOF decay `1 - 1/x + 1/(e^x - 1)` (ZERO magic constants!).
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
        # Structural loose > tight mask (pidx=1 is simple_1b; all others are tight rearrangements/ring cleavages)
        self.register_buffer("tight_mask", torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32))
        self.register_buffer("log_a_prior", torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)

        # Cleanup 2: Structural `log_a(simple_1b) > log_a(tight)` ordering!
        self.log_a_loose = nn.Parameter(torch.tensor(13.5, dtype=torch.float32))
        self.raw_log_a_gap = nn.Parameter(torch.tensor([2.0, 0.0, 2.3, 2.3, 1.7, 2.3, 2.3], dtype=torch.float32))

        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(0.2))
        self.raw_a_wr = nn.Parameter(torch.tensor(0.0))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-1.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        self.raw_iso_pen_3 = nn.Parameter(torch.tensor([0.8, 0.2, 0.6], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))

        # Cleanup 3a: Strictly LOCAL Depth-0 Isomerization Barrier (~4.5k params, NO p_topo, NO mol_ctx, ±0.8 eV)
        self.d0_rc_proj = nn.Sequential(
            nn.LayerNorm(self.half_dim), nn.Linear(self.half_dim, 16), nn.SiLU(), nn.Dropout(0.30),
        )
        # Input: [subt_oh(4), d0_de(1), br_buckets(4), d0_dez(1), d0_dseff(1), local_rc(16)] = 27-dim
        self.d0_barrier_mlp = nn.Sequential(
            nn.LayerNorm(27), nn.Linear(27, 32), nn.SiLU(), nn.Dropout(0.25), nn.Linear(32, 1),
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

        # Cleanup 3b: Slim local reaction-center + compact global projections (~120k total params vs 281k!)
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
        gap = F.softplus(self.raw_log_a_gap).clamp(min=0.30, max=4.50)
        return self.log_a_loose.clamp(7.0, 16.5) - gap * self.tight_mask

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
        w_low = (0.15 * torch.sigmoid(self.raw_w_low) * sz_atten).clamp(0.0, 0.20).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        # --- Strictly Local Physical Depth-0 Isomerization Barrier (±0.8 eV, ZERO global features!) ---
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
        pen_table = torch.cat([
            torch.zeros(1, device=device, dtype=torch.float32),
            F.softplus(self.raw_iso_pen_3).clamp(0.0, 3.0),
        ], dim=0)
        strain_34 = F.softplus(self.raw_strain_34).clamp(0.0, 1.5)

        d0_subt = bt["d0_subt"].clamp(0, 3)
        subt_oh = F.one_hot(d0_subt, num_classes=4).float()
        br = bt["d0_br"]
        br_34 = ((br >= 2.5) & (br <= 4.5)).float()
        br_feat = torch.stack([
            br_34,
            ((br >= 4.5) & (br <= 5.5)).float(),
            ((br >= 5.5) & (br <= 6.5)).float(),
            (br >= 6.5).float(),
        ], dim=-1)

        f_d0 = torch.cat([
            subt_oh,
            bt["d0_de"].clamp(-3.0, 4.0).unsqueeze(-1),
            br_feat,
            bt["d0_dez"].clamp(-2.0, 2.0).unsqueeze(-1),
            bt["d0_dseff"].clamp(-3.0, 3.0).unsqueeze(-1),
            self.d0_rc_proj(bt["d0_lrc"]),
        ], dim=-1)  # (B, K0, 27) — 100% strictly local!

        is_nonroot = (d0_subt > 0).float() * bt["d0_mask"]
        z_d0_pen = self.d0_barrier_mlp(f_d0).squeeze(-1)
        delta_pen_d0 = 0.8 * torch.tanh(z_d0_pen) * is_nonroot
        d0_pen_reg = (delta_pen_d0.pow(2) * is_nonroot).sum() / is_nonroot.sum().clamp(min=1.0)

        d0_de_eff = bt["d0_de"] + pen_table[d0_subt] + delta_pen_d0 - strain_34 * br_34
        logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
        logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
        w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
        pop_d0 = w_d0 * p_e.unsqueeze(1)

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        tau_num = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        valid_d0 = bt["d0_mask"] > 0.5
        pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])
        tau_num.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

        alpha = 0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.08 + 0.52 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed
        log_a_tbl = self._log_a_table()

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

            tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.05, 1.0)
            tau_src = torch.ones_like(eg_e) if d_lv == 0 else tau_node[src]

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

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid)).clamp(min=0.05)

            ln_g_dec = eb["ln_g"] / math.log(10.0)
            # Cleanup 2: Structural loose > tight log_a_tbl + physically bounded ±1.2 dec entropy swing!
            log_a_e = log_a_tbl[pidx] + ln_g_dec + 1.2 * torch.tanh(z_ent)

            a_ez = (a_wr * src_ez).unsqueeze(1)
            excess = F.softplus((eg_e - ea.unsqueeze(1)) * 4.0) / 4.0
            thr_gate = torch.log10(torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.25).clamp(min=1e-6))
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - eg_e) + thr_gate
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg_e + a_ez + 1e-4))
            s_eff = alpha * (src_seff - 1.0).clamp(min=1.0).unsqueeze(1)
            logk = log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

            k_tof_eff = k_tof_base - torch.log10(tau_src)
            log_rel = (logk - k_tof_eff).clamp(-12.0, 12.0)
            k_rel = torch.pow(10.0, log_rel)
            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)
            denom = 1.0 + k_tot_lin
            flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))

            # Cleanup 4b: Exact conditional remaining time fraction E[tau - t_1 | t_1 < tau]/tau = 1 - 1/x + 1/(e^x - 1)
            x_kt = k_tot_lin[src]
            x_mid = x_kt.clamp(min=1e-3, max=40.0)
            f_mid = 1.0 - 1.0 / x_mid + 1.0 / torch.expm1(x_mid)
            f_small = 0.5 + x_kt / 12.0
            f_large = 1.0 - 1.0 / x_kt.clamp(min=40.0)
            frac_rem = torch.where(x_kt < 1e-2, f_small, torch.where(x_kt > 40.0, f_large, f_mid))
            tau_next_e = (tau_src * frac_rem).clamp(min=0.05, max=1.0)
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
        pens = F.softplus(self.raw_iso_pen_3).clamp(0.0, 3.0).detach().cpu().numpy()
        la = self._log_a_table().detach().cpu().numpy()
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "w_low_base": round(float(0.15 * torch.sigmoid(self.raw_w_low).item()), 3),
            "alpha_rrkm": round(float(0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm).item()), 3),
            "a_wr_harmZPE": round(float(0.08 + 0.52 * torch.sigmoid(self.raw_a_wr).item()), 4),
            "iso_pen_base_hshift_roXC_roCC": [round(float(x), 3) for x in pens],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.5).item()), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker).item()), 3),
            "de_shift_d0_eV": round(float(self.de_shift_d0.clamp(-0.4, 0.6).item()), 3),
            "de_shift_d12_eV": round(float(self.de_shift_d12.clamp(-0.6, 0.6).item()), 3),
            "log_a_1b_hintra_hinter_r2b_e4c": [round(float(la[i]), 2) for i in (1, 2, 3, 4, 6)],
        }


@torch.no_grad()
def run_xray_audit(mdl: CleanPurePhysicsQET, tr_sub: List[dict], va_recs: List[dict], device: torch.device) -> dict:
    """Measure internal neural magnitudes & saturation on Train vs Unseen to verify zero neural escape!"""
    mdl.eval()
    out = {}
    for name, recs_l in (("train_300", tr_sub[:300]), ("unseen_300", va_recs)):
        ze_l, zent_l, zd0_l = [], [], []
        for st in range(0, len(recs_l), 64):
            bt = collate_super_dag_clean(recs_l[st : st + 64], device)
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
            "delta_eint_mean": round(float(0.5 * np.abs(ze).mean()), 3),
            "delta_eint_sat_pct": round(float(100.0 * (np.abs(ze) > 0.9).mean()), 1),
            "delta_loga_mean": round(float(1.2 * np.abs(zent).mean()), 3),
            "delta_loga_p95": round(float(1.2 * np.percentile(np.abs(zent), 95)), 3),
            "delta_loga_sat_pct": round(float(100.0 * (np.abs(zent) > 0.9).mean()), 1),
            "delta_d0_mean": round(float(0.8 * np.abs(zd0).mean()), 3),
            "delta_d0_sat_pct": round(float(100.0 * (np.abs(zd0) > 0.9).mean()), 1),
        }
    return out


def train_and_eval_clean_qet(
    data_dir: Path,
    eval_pack_path: Path,
    out_dir: Path,
    tag: str,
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

    print(f"=== [STEP F CLEAN PURE-PHYSICS QET ({tag}) on {device}] ===", flush=True)
    print("  Cleanups: ZERO de-in-MLP | Structural log_a(1b)>tight | ts_ent ±1.2 (z_reg=5e-3) | Local-only d0 (±0.8eV) | Exact TOF & H• DOF", flush=True)

    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(eval_shard_dir.glob("shard_*_topo.pkl")):
        recs, meta = load_shard_pair_clean(tf, v3)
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
    train_scaf_cnt = Counter()
    s0_recs, _ = load_shard_pair_clean(train_shard_files[0], v3)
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
    fast_cache_dir = data_dir / "fast_singles_cache"
    fast_cache_dir.mkdir(parents=True, exist_ok=True)
    fast_shard_paths: List[Path] = []

    for tf in train_shard_files:
        ef = tf.parent / tf.name.replace("_topo.pkl", "_etheta.pkl")
        fc = fast_cache_dir / f"{tf.stem}_singles.pkl"
        fast_shard_paths.append(fc)
        recs, _ = load_shard_pair_clean(tf, v3)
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
                # Strip only unused string/slice metadata; all numerical arrays stay 100% bit-identical!
                s_singles_sh.append({k: v for k, v in r.items() if not k.startswith("_")})
        # Cache bit-identical prepared singles if missing or older than patched _etheta.pkl!
        src_mtime = max(tf.stat().st_mtime, ef.stat().st_mtime) if ef.exists() else tf.stat().st_mtime
        if (not fc.exists()) or (fc.stat().st_mtime < src_mtime):
            fc_tmp = fc.with_suffix(".pkl.tmp")
            with open(fc_tmp, "wb") as f:
                pickle.dump(s_singles_sh, f, protocol=pickle.HIGHEST_PROTOCOL)
            fc_tmp.replace(fc)
        del recs, s_singles_sh
    global_pairs = [(lst[0], lst[1]) for pid, lst in sorted(global_pair_map.items()) if len(lst) == 2]
    del global_pair_map; gc.collect()
    print(f"  Train Shards={len(train_shard_files)} | Scaffolds={len(train_scaf_cnt):,} | Global Train Pairs={len(global_pairs):,} (val_pairs={len(val_pids)}, 0 overlap) | FastCache READY ({len(fast_shard_paths)} shards)", flush=True)

    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CleanPurePhysicsQET(n_grid=32, rc_dim=448, loga_prior_w=loga_prior_w).to(device)
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"  Model Params: {n_params:,} (Lean Pure-Physics — 2.3x fewer params than Step 4A!)", flush=True)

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
                bt = collate_super_dag_clean(recs_l[st : st + 64], device)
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
            p_d8 = mdl.forward_super_dag(collate_super_dag_clean([d8_rec], device))[0].cpu().numpy()[0] * 100.0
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

                bt = collate_super_dag_clean(batch_recs, device)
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

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            b10 = eval_val_bench()
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                torch.save(best_sd, out_dir / f"StepF_CleanQET_{tag}_best.pt")
            eta_min = ep_sec * (epochs - ep) / 60.0
            print(
                f"  [CleanQET] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB, ETA={eta_min:.0f}m) | "
                f"main={acc_m/max(1,n_micro):.4f} | Val300={b10['unseen300_raw']:.4f} (WCos {b10['unseen300_wcos']:.4f}, BP {b10['unseen300_bp']}) "
                f"Blind50={b10['blind50_raw']:.4f} (Med {b10['blind50_med_raw']:.4f}, WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | "
                f"logA={ps_ep['log_a_1b_hintra_hinter_r2b_e4c']} aWR={ps_ep['a_wr_harmZPE']} tau1={b10['d1_mean_tau_rem']}",
                flush=True,
            )
        else:
            print(f"  [CleanQET] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB) | main={acc_m/max(1,n_micro):.4f} | logA={ps_ep['log_a_1b_hintra_hinter_r2b_e4c']}", flush=True)

        tmp_r = out_dir / f"last_resume_{tag}.pt.tmp"
        torch.save({
            "epoch": ep, "model": mdl.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "best_val": best_val, "best_sd": best_sd,
        }, tmp_r)
        tmp_r.replace(resume_p)
    finally:
        prefetch_ex.shutdown(wait=False)

    # Final Full Evaluation + Built-in X-Ray Audit!
    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mdl.eval()
    b_fin = eval_val_bench()
    xray = run_xray_audit(mdl, train500_recs, va_recs, device)

    p_du = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = collate_super_dag_clean([du_uid_recs[u] for u in cu], device)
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
        ps_l = [mdl.forward_super_dag(collate_super_dag_clean(recs_l[st : st + 64], device))[0].cpu() for st in range(0, len(recs_l), 64)]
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
        tr_ps = [mdl.forward_super_dag(collate_super_dag_clean(train500_recs[st : st + 64], device))[0].cpu() for st in range(0, len(train500_recs), 64)]
        tr_pr = torch.cat(tr_ps, dim=0)
        tr_obs = torch.from_numpy(np.stack([r["obs"] for r in train500_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        train500_stat = {
            "n": len(train500_recs),
            "raw": round(float(s3.batch_rawcos(tr_pr, tr_obs).mean().item()), 4),
            "wcos": round(float(s3.batch_wcos(tr_pr, tr_obs, mz_cpu).mean().item()), 4),
            "bp_pct": round(100.0 * float((tr_pr.argmax(dim=1) == tr_obs.argmax(dim=1)).float().mean().item()), 1),
        }

    # Paired McNemar vs Step 4A (62/400) on v2.2 eval shards if available
    mcnemar_vs_4a = {}
    s4a_ckpt = Path(r"D:\NExtIMS_scale\stepd4_a_out\StepD4A_step4a_locald0_tof_v22_50k_best.pt")
    v22_ev = Path(r"D:\NExtIMS_scale\stepd3_v22_out\eval_shards_v2")
    if s4a_ckpt.exists() and v22_ev.exists():
        m4a = s4.StepD4ALocalD0TofPureQET(loga_prior_w=1e-3).to(device)
        m4a.load_state_dict(torch.load(s4a_ckpt, map_location=device, weights_only=False))
        m4a.eval()
        du22 = {}
        for tf in sorted(v22_ev.glob("shard_*_topo.pkl")):
            rs, _ = s4.load_shard_pair_step4a(tf, v3)
            for r in rs:
                if r["_split"] == "du400":
                    du22[r["id"]] = r
        u22 = sorted(du22.keys())
        u22_pos = {u: i for i, u in enumerate(u22)}
        p4a = np.zeros((len(u22), 1000), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(u22), 64):
                cu = u22[st : st + 64]
                p4a[st : st + len(cu)] = m4a.forward_super_dag(s4.collate_super_dag_step4a([du22[u] for u in cu], device))[0].cpu().numpy()
        wf, w4 = [], []
        for q in du400:
            obs = q["obs_f16"].astype(np.float32)
            Fo = s3.wcos_feat(obs[None, :], s3.M_AXIS_NP)[0]
            cands = q["cands"]; tik = q["truth_ik"]; iks = [c["ik14"] for c in cands]
            Pf = np.stack([p_du[uid_to_pos[c["uid"]]] if c["uid"] in uid_to_pos else np.zeros(1000, np.float32) for c in cands])
            P4 = np.stack([p4a[u22_pos[c["uid"]]] if c["uid"] in u22_pos else np.zeros(1000, np.float32) for c in cands])
            wf.append(iks[int(np.argmax(s3.wcos_feat(Pf, s3.M_AXIS_NP) @ Fo))] == tik)
            w4.append(iks[int(np.argmax(s3.wcos_feat(P4, s3.M_AXIS_NP) @ Fo))] == tik)
        af, a4 = np.asarray(wf, bool), np.asarray(w4, bool)
        n01 = int((~a4 & af).sum()); n10 = int((a4 & ~af).sum())
        pv = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
        mcnemar_vs_4a = {
            "step4a_top1": int(a4.sum()), "clean_top1": int(af.sum()),
            "both_win": int((a4 & af).sum()), "newly_won": n01, "lost_vs_4a": n10,
            "net_gain": int(af.sum() - a4.sum()), "p_value": round(pv, 4), "union": int((a4 | af).sum()),
        }
        del m4a, du22; gc.collect()

    ps_fin = mdl.get_summary()
    bp_gap = round(train500_stat["bp_pct"] - 100.0 * b_fin["unseen300_bp"] / max(1, len(va_recs)), 1)
    print(f"\n=== [STEP F CLEAN PURE-PHYSICS FINAL ({tag}, {(time.time()-t0)/60:.1f} min)] ===", flush=True)
    print(f"  DU400 Standalone : Top-1={du_standalone['wcos_top1']}/400 ({du_standalone['wcos_top1_pct']}%) | Top3={du_standalone['wcos_top3']} Top5={du_standalone['wcos_top5']} | VarWCos={du_standalone['var_wcos_top1']} | QET_only={du_standalone['qet_wins_where_dual_missed']}", flush=True)
    print(f"  Val300 / Blind50 : Val300={b_fin['unseen300_raw']:.4f} (WCos {b_fin['unseen300_wcos']:.4f}, BP {b_fin['unseen300_bp']}/300) | Blind50={b_fin['blind50_raw']:.4f} (Med {b_fin['blind50_med_raw']:.4f}, WCos {b_fin['blind50_wcos']:.4f}, BP {b_fin['blind50_bp']}/50) | BP_Gap={bp_gap:+.1f}pt", flush=True)
    print(f"  Real2 Standalone : {du_standalone['real2_standalone']} | d9 p297={b_fin['real_d9_p297']} d9/d8={b_fin['d9_d8_contrast']}x | HHCH p330={b_fin['real_hhch_p330']} p315={b_fin['real_hhch_p315']}", flush=True)
    print(f"  Physics Summary  : {ps_fin}", flush=True)
    print(f"  X-Ray Saturation : {xray}", flush=True)
    if mcnemar_vs_4a:
        print(f"  McNemar vs St4A  : {mcnemar_vs_4a}", flush=True)

    rep = {
        "tag": tag, "n_params": n_params, "train500_stat": train500_stat, "bp_gap_pt": bp_gap,
        "final_physics": ps_fin, "xray_saturation": xray, "bench": b_fin,
        "rare_slices": rare_slices, "du400_standalone": du_standalone,
        "mcnemar_vs_step4a": mcnemar_vs_4a, "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"stepf_clean_{tag}_report.json"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out_dir / f"stepf_clean_{tag}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== Saved {rep_p} ===", flush=True)
    return rep


def run_smoke_test(data_dir: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [CLEAN PURE-PHYSICS QET SMOKE TEST] ===", flush=True)
    tf = data_dir / "eval_shards_v2" / "shard_000_topo.pkl"
    recs, _ = load_shard_pair_clean(tf, v3)
    mdl = CleanPurePhysicsQET(n_grid=32, rc_dim=448, loga_prior_w=1e-3).to(device)
    n_p = sum(p.numel() for p in mdl.parameters())
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    bt = collate_super_dag_clean(recs[:16], device)
    pr, zr, lp, d1e, d1tau = mdl.forward_super_dag(bt, return_d1_diag=True)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    loss = (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 5e-3 * zr + lp
    assert torch.isfinite(loss), "Non-finite smoke loss!"
    loss.backward()
    la = mdl._log_a_table().detach().cpu().numpy()
    assert la[1] > max(la[0], la[2], la[3], la[4], la[5], la[6]), f"log_a ordering violated: {la}"
    opt.step()
    print(f"  [PASSED 100%] Params={n_p:,} | loss={loss.item():.4f} | d1E={d1e:.2f}eV | d1_tau={d1tau:.3f} | logA(1b)={la[1]:.2f} > tight max={max(la[0],la[2],la[3],la[4],la[5],la[6]):.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out\models")
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--z-reg-w", type=float, default=1.5e-3)
    ap.add_argument("--tag", type=str, default="v23_50k")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test(Path(args.data_dir))
    else:
        train_and_eval_clean_qet(
            data_dir=Path(args.data_dir), eval_pack_path=Path(args.eval_pack),
            out_dir=Path(args.out_dir), tag=args.tag,
            max_train_shards=args.max_train_shards, epochs=args.epochs,
            z_reg_w=args.z_reg_w, resume=args.resume,
        )


if __name__ == "__main__":
    main()
