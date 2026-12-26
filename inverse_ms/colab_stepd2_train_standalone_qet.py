r"""
Step D-2 Standalone Pure-Physics Neural QET Master Equation (ZERO Blends, ZERO Residuals, ZERO Free DAG-MP):
  Reads decoupled Layer A (`shard_XXX_topo.pkl`) + Layer B (`shard_XXX_etheta.pkl`) shards in `v2_D0RO_SelD3_Decoupled` format!
  Key Physical Upgrades over Step D-1:
    1. Molecular-Specific Harmonic ZPE (`e_z_harm`) & Effective Vibrational DOF (`s_eff_harm`) for BOTH ions and neutrals:
         - Exact physical energy partitioning `dof_frac = s_eff_harm(ion) / (s_eff_harm(ion) + s_eff_harm(neut))`
         - Recalibrated `a_wr` range `[0.01, 0.08]` (init `0.03`) matching true `~0.11-0.14 eV/mode` harmonic ZPE!
    2. Independent Depth-0 `iso_pen` per `d0_subtype` (`hshift`, `ring_open_XC`, `ring_open_CC`):
         - Prevents double-penalizing `O-C` / `C-C` ring-opening (e.g. `Real_HHCH O-C` at `dE=+1.39 eV`)!
         - Also passes `broken_ring_size` into the Depth-0 Boltzmann/Curtin-Hammett equilibrium!
    3. Streaming Shard-by-Shard Training (< 4 GB Host RAM even at 50,000 molecules!):
         - Gate 2 (`--max-train-shards 4` = 10k mols): apples-to-apples test of `v2_D0RO_SelD3 + Harmonic ZPE` vs Step D-1 (10k old schema)
         - Full 50k (`--max-train-shards 20` = 50k mols): pure-physics standalone scaling run!
    4. Strictly Standalone Evaluation (NO blends!):
         - Reports `Unseen 300`, `Blind 50`, `Val 150` unseen isomer pairs, `Real_d9_THCO / Ref_d8_THCO / Real_HHCH`,
           and `Double-Unseen 400` standalone `WCos Top-1 / Top-3 / Top-5` & `Var-WCos Top-1` head-to-head vs `Dual SR-MGT (157/400)`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import random
try:
    import resource
except ImportError:
    resource = None
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_SCAF_CACHE: Dict[str, Tuple[str, List[str]]] = {}


def get_scaf_and_slices(smi: str) -> Tuple[str, List[str]]:
    """Cached Murcko scaffold + rare/structural slice tags for balancing & rare-slice evaluation."""
    if smi in _SCAF_CACHE:
        return _SCAF_CACHE[smi]
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        _SCAF_CACHE[smi] = ("INVALID", [])
        return "INVALID", []
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        sc = ""
    if not sc:
        zs_h = sorted(set(a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum() != 6))
        sc = f"ACYC_{zs_h}_{m.GetNumHeavyAtoms() // 4}"
    zs = set(a.GetAtomicNum() for a in m.GetAtoms())
    ri = m.GetRingInfo()
    arings = ri.AtomRings()
    sl = []
    if (zs <= {6, 8}) and len(arings) >= 2:
        sl.append("CHO_polycyclic")
    if any(len(rg) in (3, 4) for rg in arings):
        sl.append("ring_3_4")
    is_bs = False
    for i in range(len(arings)):
        si = set(arings[i])
        for j in range(i + 1, len(arings)):
            ov = len(si & set(arings[j]))
            if ov == 1 or ov >= 3:
                is_bs = True; break
        if is_bs:
            break
    if is_bs:
        sl.append("bridged_spiro")
    if zs & {16, 17}:
        sl.append("S_Cl")
    if zs & {15, 14, 5, 35, 53}:
        sl.append("P_Si_B_Br_I")
    _SCAF_CACHE[smi] = (sc, sl)
    return sc, sl

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RING_CLASS_LO = [0.02, 0.10, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.50, 1.20, 1.80, 2.50, 1.80]
RING_CLASS_INIT = [0.10, 0.45, 0.80, 1.50, 0.85]


def ts_ring_to_class(r: int, pidx: int) -> int:
    if pidx == 1:
        return 0
    if r in (5, 6):
        return 1
    if r == 4:
        return 2
    if r == 3:
        return 3
    return 4


def prepare_cpu_record_v2(td: dict, ed: dict, v3_mod) -> dict:
    """Convert decoupled Layer A (`td`) + Layer B (`ed`) into compact CPU arrays for Super-DAG GPU batching."""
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

    p_topo = td["p_topo"].astype(np.float32)
    de_all = ed["edge_de"].astype(np.float32)
    ie_all = ed["edge_ie_diff"].astype(np.float32)
    rc_all = ed["edge_rc_emb"]  # (E, 448) fp16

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
        rcls = np.array([ts_ring_to_class(int(e["ts_ring_size"]), int(e["pidx"])) for e in es], dtype=np.int64)
        de = de_all[e_idxs]
        ie_diff = ie_all[e_idxs]
        neut_atoms = np.array([float(e["neut_atoms"]) for e in es], dtype=np.float32)
        neut_seff = np.array([max(float(e["neut_s_eff_harm"]), 1.0) for e in es], dtype=np.float32)
        ion_seff = s_eff_harm[dst]
        dof_frac = (ion_seff / (ion_seff + neut_seff)).astype(np.float32)
        ln_g = np.array([float(e["ln_g"]) for e in es], dtype=np.float32)
        d_nrot = np.array([float(e["d_nrot"]) for e in es], dtype=np.float32)

        floc = np.zeros((E, 31), dtype=np.float32)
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
        floc[np.arange(E), 16 + rcls] = 1.0
        floc[:, 21] = np.clip(ie_diff / 3.0, -2.0, 2.0)
        floc[:, 22] = (ie_diff > 0.0).astype(np.float32)
        floc[:, 23] = ln_g
        floc[:, 24] = d_nrot
        floc[:, 25:31] = p_topo[None, :]

        edges_by_depth.append({
            "src": src, "dst": dst, "pidx": pidx, "rcls": rcls,
            "de": de, "dof_frac": dof_frac, "floc_d1": floc,
            "rc_emb": rc_all[e_idxs],
        })

    return {
        "id": td["id"], "pair_id": int(td.get("pair_id", -1)), "m0_mass": int(td["m0_mass"]),
        "N": N, "s0": float(s0_raw[0]), "e_z_harm": e_z_harm, "s_eff_harm": s_eff_harm,
        "d0_idx": d0_idx, "d0_de": d0_de, "d0_subt": d0_subt, "d0_br_rsize": d0_br_rsize,
        "iso_n": np.array(iso_n, dtype=np.int64), "iso_m": np.array(iso_m, dtype=np.int64),
        "iso_w": np.array(iso_w, dtype=np.float32), "obs": obs,
        "mol_ctx": ed["mol_ctx"], "edges_by_depth": edges_by_depth,
    }


def collate_super_dag_v2(recs: List[dict], device: torch.device) -> dict:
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
    d0_idx = np.zeros((B, max_d0), dtype=np.int64)
    d0_de = np.zeros((B, max_d0), dtype=np.float32)
    d0_subt = np.zeros((B, max_d0), dtype=np.int64)
    d0_br = np.zeros((B, max_d0), dtype=np.float32)
    d0_mask = np.zeros((B, max_d0), dtype=np.float32)
    for i, r in enumerate(recs):
        k = len(r["d0_idx"])
        d0_idx[i, :k] = r["d0_idx"] + offsets[i]
        d0_de[i, :k] = r["d0_de"]
        d0_subt[i, :k] = r["d0_subt"]
        d0_br[i, :k] = r["d0_br_rsize"]
        d0_mask[i, :k] = 1.0

    iso_n = np.concatenate([r["iso_n"] + offsets[i] for i, r in enumerate(recs)])
    iso_flat = np.concatenate([i * 1000 + r["iso_m"] for i, r in enumerate(recs)])
    iso_w = np.concatenate([r["iso_w"] for r in recs])

    ebd = []
    for d_lv in range(3):
        srcs, dsts, pidxs, rclss, des, dofs, fls, rcs, emols = [], [], [], [], [], [], [], [], []
        for i, r in enumerate(recs):
            eb = r["edges_by_depth"][d_lv]
            if eb is None:
                continue
            off = offsets[i]
            srcs.append(eb["src"] + off); dsts.append(eb["dst"] + off)
            pidxs.append(eb["pidx"]); rclss.append(eb["rcls"])
            des.append(eb["de"]); dofs.append(eb["dof_frac"])
            fls.append(eb["floc_d1"]); rcs.append(eb["rc_emb"].astype(np.float32))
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
                "floc_d1": torch.from_numpy(np.vstack(fls)).to(device),
                "rc_emb": torch.from_numpy(np.vstack(rcs)).to(device),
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
        "d0_mask": torch.from_numpy(d0_mask).to(device),
        "iso_n": torch.from_numpy(iso_n).to(device),
        "iso_flat": torch.from_numpy(iso_flat).to(device),
        "iso_w": torch.from_numpy(iso_w).to(device),
        "edges_by_depth": ebd,
    }


class StepD2StandaloneHarmonicQET(nn.Module):
    """
    Step D-2 Standalone Pure-Physics Master Equation (ZERO residuals, ZERO free DAG-MP, ZERO blends):
      - Molecular-specific harmonic ZPE `e_z_harm` + `s_eff_harm` (recalibrated `a_wr` in [0.01, 0.08]!)
      - Independent `iso_pen` per Depth-0 subtype: `0=root (0.0)`, `1=hshift`, `2=ring_open_XC`, `3=ring_open_CC`
      - Per-edge physical DeltaS‡ (`ln_g`, `d_nrot`, `p_topo`) + Global E_theta context diff (`[h_ion-h_src, h_ion-mol_ctx]`)
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448, disable_global_ctx: bool = False):
        super().__init__()
        self.n_grid = n_grid
        self.half_dim = rc_dim // 2
        self.disable_global_ctx = disable_global_ctx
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
        # Recalibrated a_wr for true harmonic ZPE (~0.11-0.14 eV/mode): [0.01, 0.08], init ~0.032!
        self.raw_a_wr = nn.Parameter(torch.tensor(-0.8))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-0.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        # Independent Depth-0 penalties for [hshift, ring_open_XC, ring_open_CC] (root=0 fixed!)
        # + physical strain-relief bonus for 3-4 membered ring opening (prevents 5-6 rings from crushing strained rings!)
        self.raw_iso_pen_3 = nn.Parameter(torch.tensor([0.3, -0.8, -0.4], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))
        self.de_shift = nn.Parameter(torch.tensor(0.10))

        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.5))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.5))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        self.raw_w_low = nn.Parameter(torch.tensor(-1.5))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.2))

        self.rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 64), nn.SiLU(), nn.Dropout(0.20))
        # Stronger Dropout (0.35) on global_emb diff branch to prevent majority-scaffold memorization!
        self.diff_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 64), nn.SiLU(), nn.Dropout(0.35))
        in_ts = 31 + 64 + 64

        self.ts_eint_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.ts_ent_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def forward_super_dag(self, bt: dict):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)

        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        mu_e = torch.minimum((c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5), 0.60 * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.5 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        w_low = (0.45 * torch.sigmoid(self.raw_w_low) * sz_atten).clamp(0.0, 0.50).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        # Depth-0 Curtin-Hammett equilibrium with INDEPENDENT subtype penalties (no double penalty on ring-opening!)
        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
        pen_table = torch.cat([
            torch.zeros(1, device=device, dtype=torch.float32),
            F.softplus(self.raw_iso_pen_3).clamp(0.0, 2.0),
        ], dim=0)  # [0.0, pen_hshift, pen_ro_XC, pen_ro_CC]
        strain_34 = F.softplus(self.raw_strain_34).clamp(0.0, 1.2)
        is_br34 = ((bt["d0_br"] >= 2.5) & (bt["d0_br"] <= 4.5)).float()
        d0_de_eff = bt["d0_de"] + pen_table[bt["d0_subt"].clamp(0, 3)] - strain_34 * is_br34
        logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
        logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
        w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
        pop_d0 = w_d0 * p_e.unsqueeze(1)
        valid_d0 = bt["d0_mask"] > 0.5
        pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

        alpha = 0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.01 + 0.24 * torch.sigmoid(self.raw_a_wr)  # [0.01, 0.25] matching true harmonic ZPE (~13.6 eV on THCO!)
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off = self.de_shift.clamp(-0.3, 0.5)
        k_tof = self.log_k_tof_fixed

        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]

        for eb in bt["edges_by_depth"]:
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + de_off
            dof_frac = eb["dof_frac"]
            src_ez = bt["e_z_harm"][src]
            src_seff = bt["s_eff_harm"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            if self.disable_global_ctx:
                h_diff_pair = torch.cat([h_ion - h_src, torch.zeros_like(h_ion)], dim=-1)
            else:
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

            # Molecular-specific harmonic Whitten-Rabinovitch RRKM!
            a_ez = (a_wr * src_ez).unsqueeze(1)
            excess = F.softplus((eg_e - ea.unsqueeze(1)) * 4.0) / 4.0
            thr_gate = torch.log10(torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.25).clamp(min=1e-6))
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - eg_e) + thr_gate
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg_e + a_ez + 1e-4))
            s_eff = alpha * (src_seff - 1.0).clamp(min=1.0).unsqueeze(1)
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
            pos = ((u_new - 0.02) / self.du_grid).clamp(0.0, float(G - 1) - 1e-5)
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
        loga_prior_loss = 1e-3 * (self.log_a - self.log_a_prior).pow(2).mean()
        return spec, z_reg, loga_prior_loss

    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0))
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.35))
        gsz = float(0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz))
        pens = F.softplus(self.raw_iso_pen_3).clamp(0.0, 2.0).detach().cpu().numpy()
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "w_low_base": round(float(0.45 * torch.sigmoid(self.raw_w_low)), 3),
            "alpha_rrkm": round(float(0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)), 3),
            "a_wr_harmZPE": round(float(0.01 + 0.24 * torch.sigmoid(self.raw_a_wr)), 4),
            "iso_pen_hshift_roXC_roCC": [round(float(x), 3) for x in pens],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.2)), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)), 3),
            "de_shift_eV": round(float(self.de_shift.clamp(-0.3, 0.5)), 3),
            "log_a_1b_vs_hshift": [round(float(self.log_a[1]), 2), round(float(self.log_a[2]), 2), round(float(self.log_a[3]), 2)],
        }


def load_shard_pair(topo_path: Path, v3_mod) -> Tuple[List[dict], dict]:
    eth_path = topo_path.with_name(topo_path.name.replace("_topo.pkl", "_etheta.pkl"))
    t_part = pickle.load(open(topo_path, "rb"))
    e_part = pickle.load(open(eth_path, "rb"))
    recs = []
    meta = {}
    for k, td in t_part.items():
        ed = e_part.get(k)
        if ed is None or not td.get("edges"):
            continue
        r = prepare_cpu_record_v2(td, ed, v3_mod)
        r["_key"] = k
        r["_split"] = td.get("split", "")
        r["_smi"] = td.get("smi", "")
        sc, sl = get_scaf_and_slices(r["_smi"])
        r["_scaf"] = sc
        r["_slices"] = sl
        recs.append(r)
        meta[td["id"]] = (set(int(nd["mass"]) for nd in td["nodes"]), int(td["m0_mass"]))
    del t_part, e_part
    return recs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--train-shard-dir", type=str, required=True)
    ap.add_argument("--eval-shard-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-train-shards", type=int, default=4, help="4 = Gate 2 (10k), 20 = Full 50k")
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pairs-per-batch", type=int, default=8)
    ap.add_argument("--iso-weight", type=float, default=0.35)
    ap.add_argument("--scaf-alpha", type=float, default=0.5, help="0.0=uniform, 0.5=sqrt inverse Murcko scaffold weight (clip 0.3..3.0)")
    ap.add_argument("--disable-global-ctx", action="store_true", help="Ablation: zero out mol_global_ctx diff branch")
    ap.add_argument("--tag", type=str, default="gate2_10k")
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
    import stepc3_diag_and_ab as s3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    print(f"=== [Step D-2 Standalone Harmonic QET ({args.tag}, max_shards={args.max_train_shards}) on {device}] ===", flush=True)

    # 1. Load Eval Shards (Val300, Blind50, Ref_d8_THCO, DU400 6,060)
    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(Path(args.eval_shard_dir).glob("shard_*_topo.pkl")):
        recs, meta = load_shard_pair(tf, v3)
        for r in recs:
            sp = r["_split"]
            if sp == "val300":
                va_recs.append(r)
            elif sp == "bench50":
                be_recs.append(r)
            elif sp == "ref_d8":
                d8_rec = r
            elif sp == "du400":
                du_uid_recs[r["id"]] = r
                uid_masses[r["id"]], uid_m0[r["id"]] = meta[r["id"]]
        gc.collect()
    uids_ordered = sorted(du_uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    pack = pickle.load(open(args.eval_pack, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    print(f"  Loaded Eval: Val300={len(va_recs)} Blind50={len(be_recs)} DU400_cands={len(uids_ordered)}", flush=True)

    # 2. Index Train Shards & compute Murcko scaffold frequency counts (fast topo-only pass!)
    train_shard_files = sorted(Path(args.train_shard_dir).glob("shard_*_topo.pkl"))[: args.max_train_shards]
    assert len(train_shard_files) > 0, "No train shards found!"
    train_scaf_cnt = Counter()
    for tf in train_shard_files:
        tp = pickle.load(open(tf, "rb"))
        for td in tp.values():
            if td.get("edges"):
                sc, _ = get_scaf_and_slices(td.get("smi", ""))
                train_scaf_cnt[sc] += 1
        del tp
    gc.collect()
    all_c_per_mol = [c for c in train_scaf_cnt.values() for _ in range(c)]
    c_med = float(np.median(all_c_per_mol)) if all_c_per_mol else 1.0
    print(f"  Train scaffolds={len(train_scaf_cnt):,} | median mol c_scaf={c_med:.1f} | scaf_alpha={args.scaf_alpha}", flush=True)

    def _scaf_w(sc: str) -> float:
        if args.scaf_alpha <= 0.0:
            return 1.0
        c = max(1, train_scaf_cnt.get(sc, 1))
        return float(np.clip((c_med / float(c)) ** args.scaf_alpha, 0.3, 3.0))

    # Hold out 150 unseen isomer pairs from shard 000 for consistent Val 150 Pair tracking
    s0_recs, _ = load_shard_pair(train_shard_files[0], v3)
    p_bkt0 = defaultdict(list)
    for r in s0_recs:
        if r["pair_id"] >= 0:
            p_bkt0[r["pair_id"]].append(r)
    comp0 = sorted(pid for pid, lst in p_bkt0.items() if len(lst) == 2)
    rng_v = np.random.default_rng(2087)
    val_pids = set(int(p) for p in rng_v.permutation(comp0)[:150])
    val_pair_flat = [r for pid in sorted(val_pids) for r in p_bkt0[pid]]
    del s0_recs, p_bkt0; gc.collect()

    va_batch = collate_super_dag_v2(va_recs, device)
    be_batch = collate_super_dag_v2(be_recs, device)
    d8_batch = collate_super_dag_v2([d8_rec], device)
    val_pair_batch = collate_super_dag_v2(val_pair_flat, device)

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    mdl = StepD2StandaloneHarmonicQET(n_grid=32, rc_dim=448, disable_global_ctx=args.disable_global_ctx).to(device)
    print(f"  Model Params: {sum(p.numel() for p in mdl.parameters()):,} | Train shards: {len(train_shard_files)}", flush=True)

    opt = torch.optim.AdamW(mdl.parameters(), lr=0.010, weight_decay=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-4)

    @torch.no_grad()
    def eval_val_bench() -> dict:
        mdl.eval()
        vp = mdl.forward_super_dag(va_batch)[0]
        vr = s3.batch_rawcos(vp, va_batch["obs"]).cpu().numpy()
        vw = s3.batch_wcos(vp, va_batch["obs"], mz_t).cpu().numpy()
        vbp = int((vp.argmax(dim=1) == va_batch["obs"].argmax(dim=1)).sum().item())

        bp = mdl.forward_super_dag(be_batch)[0]
        br = s3.batch_rawcos(bp, be_batch["obs"]).cpu().numpy()
        bw = s3.batch_wcos(bp, be_batch["obs"], mz_t).cpu().numpy()
        bbp = int((bp.argmax(dim=1) == be_batch["obs"].argmax(dim=1)).sum().item())
        bp_np = bp.cpu().numpy() * 100.0
        s8 = mdl.forward_super_dag(d8_batch)[0][0].cpu().numpy() * 100.0

        pp = mdl.forward_super_dag(val_pair_batch)[0]
        pA, pB = pp[0::2], pp[1::2]
        oA, oB = val_pair_batch["obs"][0::2], val_pair_batch["obs"][1::2]
        m_v = 0.5 * ((0.5 * (s3.batch_rawcos(pA, oA) + s3.batch_wcos(pA, oA, mz_t)) - 0.5 * (s3.batch_rawcos(pA, oB) + s3.batch_wcos(pA, oB, mz_t))) +
                     (0.5 * (s3.batch_rawcos(pB, oB) + s3.batch_wcos(pB, oB, mz_t)) - 0.5 * (s3.batch_rawcos(pB, oA) + s3.batch_wcos(pB, oA, mz_t))))

        d9_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_d9_THCO")
        hh_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_HHCH")
        p9, ph = bp_np[d9_i], bp_np[hh_i]
        d9_rat = round(float(p9[296] / max(p9[313], 1e-6)), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        return {
            "unseen300_raw": round(float(vr.mean()), 4), "unseen300_wcos": round(float(vw.mean()), 4), "unseen300_bp": vbp,
            "blind50_raw": round(float(br.mean()), 4), "blind50_med_raw": round(float(np.median(br)), 4),
            "blind50_wcos": round(float(bw.mean()), 4), "blind50_bp": bbp,
            "val150_pair_acc_pct": round(float((m_v > 0).float().mean().item()) * 100.0, 2),
            "real_d9_raw": round(float(br[d9_i]), 4), "real_d9_p356": round(float(p9[355]), 1),
            "real_d9_p297": round(float(p9[296]), 1), "real_d9_p314": round(float(p9[313]), 1),
            "real_d9_p231": round(float(p9[230]), 1), "d9_d8_contrast": round(d9_rat / max(d8_rat, 1e-6), 2),
            "real_hhch_raw": round(float(br[hh_i]), 4), "real_hhch_wcos": round(float(bw[hh_i]), 4),
            "real_hhch_p330": round(float(ph[329]), 1), "real_hhch_p315": round(float(ph[314]), 1),
            "real_hhch_p287": round(float(ph[286]), 1), "real_hhch_p260": round(float(ph[259]), 1),
            "real_hhch_p193": round(float(ph[192]), 1), "real_hhch_p207": round(float(ph[206]), 1),
        }

    # Global cross-shard pair ring buffer (works for BOTH Gate 2 10k AND Full 50k!)
    # Guarantees EVERY batch in EVERY epoch has `pairs_per_batch` pairs + zero leak with `val_pids`!
    global_pair_map = defaultdict(list)
    global_singles = []
    in_ram_mode = (len(train_shard_files) <= 4)
    for tf in train_shard_files:
        recs, _ = load_shard_pair(tf, v3)
        for r in recs:
            pid = r["pair_id"]
            if pid in val_pids:
                continue
            if pid >= 0:
                global_pair_map[pid].append(r)
            elif in_ram_mode:
                global_singles.append(r)
        del recs
    gc.collect()
    global_pairs = [tuple(v) for v in global_pair_map.values() if len(v) == 2]
    tr_pair_ids = {pid for pid, v in global_pair_map.items() if len(v) == 2}
    assert len(tr_pair_ids & val_pids) == 0, "LEAK between train pairs and val_pids!"
    print(f"  Global Pair Pool: train_pairs={len(global_pairs):,} | val_pairs={len(val_pids):,} (0 overlap verified) | in_ram={in_ram_mode} (singles={len(global_singles):,})", flush=True)
    train500_recs = (global_singles[:500] if in_ram_mode else [r for p in global_pairs[:250] for r in p])

    best_val, best_sd = -1.0, None
    t_tr = time.time()
    rng_ep = random.Random(args.seed)
    np_b = min(args.pairs_per_batch, len(global_pairs)) if global_pairs else 0
    n_s_b = args.batch_size - 2 * np_b
    for ep in range(1, args.epochs + 1):
        mdl.train()
        rng_ep.shuffle(global_pairs)
        p_ptr = 0
        acc_m, acc_i, n_steps = 0.0, 0.0, 0

        if in_ram_mode:
            shard_batches_src = [global_singles]
        else:
            s_ord = list(range(len(train_shard_files)))
            rng_ep.shuffle(s_ord)
            shard_batches_src = s_ord

        for src_item in shard_batches_src:
            if in_ram_mode:
                s_singles = list(src_item)
            else:
                raw_r, _ = load_shard_pair(train_shard_files[src_item], v3)
                s_singles = [r for r in raw_r if r["pair_id"] < 0]
            rng_ep.shuffle(s_singles)
            s_ptr = 0
            n_b = max(1, len(s_singles) // max(1, n_s_b))
            for _ in range(n_b):
                batch_recs = []
                if np_b > 0:
                    for _ in range(np_b):
                        pa, pb = global_pairs[p_ptr % len(global_pairs)]
                        batch_recs.extend([pa, pb]); p_ptr += 1
                for _ in range(n_s_b):
                    if s_singles:
                        batch_recs.append(s_singles[s_ptr % len(s_singles)]); s_ptr += 1
                if not batch_recs:
                    continue
                w_vec = torch.tensor([_scaf_w(r["_scaf"]) for r in batch_recs], dtype=torch.float32, device=device)
                w_norm = w_vec / w_vec.mean().clamp(min=1e-6)
                bt = collate_super_dag_v2(batch_recs, device)
                opt.zero_grad()
                pr, zr, l_prior = mdl.forward_super_dag(bt)
                l_wc = (w_norm * (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t))).mean()
                l_rc = (w_norm * (1.0 - s3.batch_rawcos(pr, bt["obs"]))).mean()
                l_main = 0.50 * l_wc + 0.50 * l_rc

                l_iso = torch.tensor(0.0, device=device)
                if np_b > 0:
                    w_pair = 0.5 * (w_vec[0 : 2 * np_b : 2] + w_vec[1 : 2 * np_b : 2])
                    w_pair = w_pair / w_pair.mean().clamp(min=1e-6)
                    P_a, P_b = pr[0 : 2 * np_b : 2], pr[1 : 2 * np_b : 2]
                    O_a, O_b = bt["obs"][0 : 2 * np_b : 2], bt["obs"][1 : 2 * np_b : 2]
                    p_an = (P_a.clamp_min(0.0) / (P_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                    p_bn = (P_b.clamp_min(0.0) / (P_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                    o_an = (O_a.clamp_min(0.0) / (O_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                    o_bn = (O_b.clamp_min(0.0) / (O_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                    dp, do = p_an - p_bn, o_an - o_bn
                    w_d = (do.abs() + 1e-8).pow(0.5) * (mz_t[None, :] >= 29.0).float()
                    w_d = w_d / (w_d.sum(dim=-1, keepdim=True) + 1e-8)
                    l_dl1 = (w_pair * (w_d * F.smooth_l1_loss(dp, do, beta=0.05, reduction="none")).sum(dim=-1)).mean()
                    l_mar = 0.5 * (
                        (w_pair * F.relu(0.10 - (s3.batch_wcos(P_a, O_a, mz_t) - s3.batch_wcos(P_a, O_b, mz_t)))).mean() +
                        (w_pair * F.relu(0.10 - (s3.batch_wcos(P_b, O_b, mz_t) - s3.batch_wcos(P_b, O_a, mz_t)))).mean()
                    )
                    l_iso = 0.45 * l_dl1 + 0.55 * l_mar

                loss = l_main + args.iso_weight * l_iso + 1e-3 * zr + l_prior
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                acc_m += float(l_main.item()); acc_i += float(l_iso.item()); n_steps += 1
            if not in_ram_mode:
                del s_singles; gc.collect()
        sched.step()
        if ep == 1:
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
            print(f"  [Ep 01 Safety Check] peak_host_RAM={rss_gb:.2f} GB | steps/ep={n_steps} | np_b={np_b} pairs/batch across ALL shards", flush=True)
        if ep % 4 == 0 or ep == args.epochs:
            b10 = eval_val_bench()
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            print(f"  [StepD2-{args.tag}] Ep {ep:02d}/{args.epochs} | main={acc_m/max(1,n_steps):.4f} iso={acc_i/max(1,n_steps):.4f} | Val300={b10['unseen300_raw']:.4f} (BP {b10['unseen300_bp']}) Blind50={b10['blind50_raw']:.4f} (WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | Val150={b10['val150_pair_acc_pct']:.1f}% d9_297={b10['real_d9_p297']} hhch_207={b10['real_hhch_p207']} ({time.time()-t_tr:.0f}s)", flush=True)

    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    ckpt_p = out_dir / f"StepD2_Standalone_{args.tag}.pt"
    torch.save(best_sd, ckpt_p)
    b10_fin = eval_val_bench()

    # Strictly Standalone DU400 Evaluation (ZERO blends!)
    mdl.eval()
    p_du = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 128):
            cu = uids_ordered[st : st + 128]
            bt = collate_super_dag_v2([du_uid_recs[u] for u in cu], device)
            p_du[st : st + len(cu)] = mdl.forward_super_dag(bt)[0].cpu().numpy()

    z0 = np.zeros(1, dtype=np.float32)
    du_all = s3.eval_du400_all_metrics(p_du, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=True)
    # Strip blend metrics from gate summary (strictly standalone!)
    du_standalone = {
        "wcos_top1": du_all["m1_du400_wcos_top1"], "wcos_top1_pct": du_all["m1_du400_wcos_top1_pct"],
        "wcos_top3": du_all["m1_du400_wcos_top3"], "wcos_top5": du_all["m1_du400_wcos_top5"],
        "var_wcos_top1": du_all["m2_var_wcos_top1"], "var_wcos_top1_pct": du_all["m2_var_wcos_top1_pct"],
        "dispersion": du_all["m4_dispersion"], "loss_counts": du_all["loss_counts"],
        "qet_wins_where_dual_missed": du_all["m6_orthogonality"]["qet_wins_dual_miss"],
        "real2_standalone": [
            {"name": x["name"], "rank_wcos": x["rank_wcos"], "rank_var_wcos": x["rank_var_wcos"]}
            for x in du_all["real2"]
        ],
        "diff_formula_diag": du_all.get("diff_formula_diag", {}),
    }

    # Rare & Scaffold-Frequency Slice Evaluation (catches majority-crowding on Unseen300 / Blind50 / DU400!)
    @torch.no_grad()
    def eval_slices_on_split(recs, batch_t):
        pr = mdl.forward_super_dag(batch_t)[0]
        rc_np = s3.batch_rawcos(pr, batch_t["obs"]).cpu().numpy()
        wc_np = s3.batch_wcos(pr, batch_t["obs"], mz_t).cpu().numpy()
        bp_np = (pr.argmax(dim=1) == batch_t["obs"].argmax(dim=1)).cpu().numpy().astype(np.float32)
        buckets = defaultdict(list)
        for i, r in enumerate(recs):
            c = train_scaf_cnt.get(r["_scaf"], 0)
            fb = "freq_0x_unseen" if c == 0 else ("freq_1_5x" if c <= 5 else ("freq_6_20x" if c <= 20 else "freq_21p_x"))
            buckets[fb].append(i)
            for sl in r["_slices"]:
                buckets[f"slice_{sl}"].append(i)
        out_s = {}
        for bk, idxs in sorted(buckets.items()):
            out_s[bk] = {
                "n": len(idxs),
                "raw": round(float(rc_np[idxs].mean()), 4),
                "wcos": round(float(wc_np[idxs].mean()), 4),
                "bp_pct": round(100.0 * float(bp_np[idxs].mean()), 1),
            }
        return out_s

    rare_slices = {
        "unseen300": eval_slices_on_split(va_recs, va_batch),
        "blind50": eval_slices_on_split(be_recs, be_batch),
    }

    # Train-500 vs Unseen-300 generalization gap check
    with torch.no_grad():
        tr_r, tr_w, tr_bp = [], [], 0
        for st in range(0, len(train500_recs), 128):
            bt = collate_super_dag_v2(train500_recs[st : st + 128], device)
            pr = mdl.forward_super_dag(bt)[0]
            tr_r.append(s3.batch_rawcos(pr, bt["obs"]).cpu().numpy())
            tr_w.append(s3.batch_wcos(pr, bt["obs"], mz_t).cpu().numpy())
            tr_bp += int((pr.argmax(dim=1) == bt["obs"].argmax(dim=1)).sum().item())
        tr_r = np.concatenate(tr_r); tr_w = np.concatenate(tr_w)
    train500_stat = {
        "n": len(train500_recs),
        "raw": round(float(tr_r.mean()), 4), "wcos": round(float(tr_w.mean()), 4),
        "bp_pct": round(100.0 * tr_bp / max(1, len(train500_recs)), 1),
    }

    ps = mdl.get_summary()
    print(f"\n=== [STEP D-2 STANDALONE FINAL ({args.tag}, scaf_alpha={args.scaf_alpha}, disable_global={args.disable_global_ctx}, {time.time()-t0:.1f}s)] ===", flush=True)
    print(f"  DU400 Standalone : WCos Top-1={du_standalone['wcos_top1']}/400 ({du_standalone['wcos_top1_pct']}%) | Top3={du_standalone['wcos_top3']} Top5={du_standalone['wcos_top5']} | VarWCos={du_standalone['var_wcos_top1']} | QET_only_wins={du_standalone['qet_wins_where_dual_missed']}", flush=True)
    print(f"  Gap (Tr500/Va300): Train500 Raw={train500_stat['raw']:.4f} WCos={train500_stat['wcos']:.4f} BP={train500_stat['bp_pct']}% | Val300 Raw={b10_fin['unseen300_raw']:.4f} WCos={b10_fin['unseen300_wcos']:.4f} BP={b10_fin['unseen300_bp']}/300 | Blind50 Raw={b10_fin['blind50_raw']:.4f} (WCos {b10_fin['blind50_wcos']:.4f}, BP {b10_fin['blind50_bp']}/50)", flush=True)
    print(f"  Unseen300 Slices : { {k: (v['n'], v['wcos'], v['bp_pct']) for k, v in rare_slices['unseen300'].items()} }", flush=True)
    print(f"  Real2 Standalone : {du_standalone['real2_standalone']} | d9 p356={b10_fin['real_d9_p356']} p297={b10_fin['real_d9_p297']} p231={b10_fin['real_d9_p231']} d9/d8={b10_fin['d9_d8_contrast']}x | HHCH p330={b10_fin['real_hhch_p330']} p315={b10_fin['real_hhch_p315']} p287={b10_fin['real_hhch_p287']} p260={b10_fin['real_hhch_p260']} p193={b10_fin['real_hhch_p193']}", flush=True)
    print(f"  Physics Summary  : {ps}", flush=True)

    rep = {
        "tag": args.tag, "max_train_shards": args.max_train_shards, "scaf_alpha": args.scaf_alpha,
        "disable_global_ctx": args.disable_global_ctx, "n_params": sum(p.numel() for p in mdl.parameters()),
        "train500_stat": train500_stat, "final_physics": ps, "bench": b10_fin,
        "rare_slices": rare_slices, "du400_standalone": du_standalone,
        "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = out_dir / f"stepd2_standalone_{args.tag}_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"=== Saved {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
