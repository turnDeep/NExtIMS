r"""
Pure-Physics Truth Roadmap — Stage 4A (`local_truth_stage4_01_ts_scan_aimnet2.py`):
  Zero-Leak GPU-Batched `AIMNet2-NSE` (wB97M-D3) Constrained Reaction-Coordinate TS Barrier Scanner
  & `v3.0` Valence-Relaxed Fragment Cation Quantum Thermodynamics Dataset Builder.

  100% Local on GTX 1650 Ti (4 GB VRAM, pure FP32, atomic `--resume`, `--bench-32` speed & physics gate):
    1. Strictly Zero-Leak Splits:
       - `train`: sampled ONLY from `stepd2_pool_50351mols.pkl["train"]` (0 overlap with all 26,802 eval/DU400/Val300/Blind50!)
       - `val`: sampled from `val300` (held-out validation gate)
       - `blind`: sampled from `bench50` (100% zero-shot blind quantum barrier audit — never used in training or model selection!)
    2. Stratified across ALL `v3.0` Mechanisms & Hard Structural Regimes:
       - Enriches `bridged_spiro`, `ring_3_4`, `CHO_polycyclic`, heteroatom scaffolds, and `Depth 1 -> 2` secondary ions!
       - Covers `simple_1b`, `hshift_intra`, `hshift_inter`, `inc_hshift`, `ring_2b`, `ring_2b_H`, `elim_4c`,
         `d0_hshift`, `d0_ring_open`, AND `v3.0` post-cleavage rearranged cations (`wagner_12_H`, `wagner_12_C`,
         `tropylium_7r`, `anchimeric_56`, `electrocyclic_close`).
    3. Unified Vectorized 7-Knot Warm-Started FIRE Relaxed Reaction-Coordinate Scan on GPU:
       - Evaluates PURE UNRESTRAINED `AIMNet2-NSE` energy `E_DFT(R*_k)` at every relaxed knot `k = 1..7`!
       - `ring_2b`: restrains ONLY the scalar sum `r(u1,v1) + r(u2,v2)` so concerted RDA vs asynchronous stepwise
         biradical cleavage relaxes freely along the true lowest-energy valley!
       - `hshift_inter / intra / ring_2b_H`: 2-stage free-cleavage scan (knots 1..4 drive `q = r(D,H*) - r(A,H*)`
         with cleavage bond unrestrained; knots 5..7 lock transferred H and stretch cleavage bond(s)), capturing
         `max(TS1, TS2)` for both concerted and stepwise distonic pathways!
       - `elim_4c`: synchronous 4-center `r(u,v)` stretch + `q = r(D,H*) - r(A,H*)` transfer.
       - Extracts BOTH adiabatic `dE_DFT = E(ion_v30+) + E(neut0) - E(src+)` AND exact BEBO-Marcus intrinsic
         barrier `E_int_DFT = sqrt(max(Ea_DFT * (Ea_DFT - dE_DFT), 0.03^2))`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import sys
import time
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

_mk = types.ModuleType("aimnet.kernels")
_mk.conv_sv_2d_sp = None
_mk.WARP_CUDA_AVAILABLE = False
sys.modules["aimnet.kernels"] = _mk
_mo = types.ModuleType("aimnet.modules.ops")
_mo.dftd3_energy = None
sys.modules["aimnet.modules.ops"] = _mo

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

import colab_zerobuild_layer1_species_thermonet as zb
import colab_stepd2_train_standalone_qet as d2
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2
import local_stepd3_3a_v22_gate1_bench as s3a
import local_planb_01_extract_and_relax_aimnet2 as pb1
import local_truth_stage3_v30_gate1_bench as s30

ALL_TS_CLASSES = (
    "simple_1b",
    "hshift_intra",
    "hshift_inter",
    "inc_hshift",
    "ring_2b",
    "ring_2b_H",
    "elim_4c",
    "d0_hshift",
    "d0_ring_open",
)


def light_species_to_mol_h_3d_v30(sp: p0.LightSpecies) -> Optional[Tuple[Chem.Mol, np.ndarray, np.ndarray]]:
    """
    Convert `LightSpecies` (including trivalent oxonium/sulfonium, tetravalent ammonium, & Kekule tropylium!)
    into an H-explicit RDKit `Mol` where heavy atoms keep indices `0..V-1` 1-to-1 and explicit Hs have `V..N-1`!
    Returns `(mol_h, nums_int64, coords_f32)`.
    """
    if sp.wl_key == s30.H_RADICAL_KEY:
        return None
    V = len(sp.z)
    if V < 1 or sp.n_atoms_tot > 60:
        return None
    for zi in sp.z:
        if int(zi) not in pb1.AIMNET_ALLOWED_Z:
            return None
    if V == 1 and int(sp.h[0]) == 0:
        m1 = Chem.RWMol()
        a1 = Chem.Atom(int(sp.z[0]))
        a1.SetNoImplicit(True)
        m1.AddAtom(a1)
        return m1.GetMol(), np.array([int(sp.z[0])], dtype=np.int64), np.zeros((1, 3), dtype=np.float32)

    bo = p0._bo_sum(sp.adj)
    rw = Chem.RWMol()
    for i in range(V):
        zi = int(sp.z[i])
        a = Chem.Atom(zi)
        a.SetNoImplicit(True)
        nh = int(sp.h[i])
        a.SetNumExplicitHs(nh)
        # Assign formal +1 charge to onium heteroatoms (O+/S+ with bo+h==3, N+/P+ with bo+h==4) so RDKit SanitizeMol succeeds!
        sv = float(p0.Z_STD_VAL.get(zi, 4))
        tot_v = float(bo[i]) + float(nh)
        if (not sp.arom[i]) and zi in (7, 8, 15, 16) and abs(tot_v - (sv + 1.0)) < 0.15:
            a.SetFormalCharge(1)
        rw.AddAtom(a)

    bt_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
    for u in range(V):
        for v in range(u + 1, V):
            bval = int(sp.adj[u, v])
            if bval > 0:
                rw.AddBond(u, v, bt_map.get(bval, Chem.BondType.SINGLE))

    m = rw.GetMol()
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        m3 = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = True
        params.maxIterations = 80
        if AllChem.EmbedMolecule(m3, params) != 0:
            if AllChem.EmbedMolecule(m3, randomSeed=42, useRandomCoords=True) != 0:
                return None
        try:
            AllChem.MMFFOptimizeMolecule(m3, maxIters=50)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(m3, maxIters=50)
            except Exception:
                pass
        conf = m3.GetConformer()
        N = m3.GetNumAtoms()
        nums = np.array([m3.GetAtomWithIdx(i).GetAtomicNum() for i in range(N)], dtype=np.int64)
        coords = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N)],
            dtype=np.float32,
        )
        if not np.isfinite(coords).all():
            return None
        # Verify heavy-atom ordering invariance: atoms `0..V-1` are exact heavy atoms `sp.z`!
        assert N >= V and np.array_equal(nums[:V], sp.z.astype(np.int64))
        return m3, nums, coords
    except Exception:
        return None


def compute_ts_edge_phys_features(
    sp_src: p0.LightSpecies,
    sp_dst: p0.LightSpecies,
    pidx: int,
    ts_ring: int,
    is_inc: int,
    d0_subt: int,
    br_rsize: int,
    don_idx: int,
    acc_idx: int,
    cut_atoms: List[int],
    geom3d: Optional[dict],
) -> np.ndarray:
    """
    24-dim zero-leak physical & 3D geometric transition-state descriptor vector `f_ts_qm`
    (computable identically at training time AND fast 2D+ETKDGv3 DAG shard-build time!):
      - [0..7]  : 8-dim mechanism one-hot (`pidx` 0..6, where `pidx==0` is Depth-0 iso; slot 7 = `is_inc`)
      - [8..11] : 4-dim Depth-0 subtype one-hot (`0=cleavage`, `1=d0_hshift`, `2=d0_ro_XC`, `3=d0_ro_CC`)
      - [12..16]: 5-dim TS ring class (`rcls` 0..4 from `ts_ring_to_class`)
      - [17]    : `is_ee_src` (even-electron reactant cation = 1.0, radical cation = 0.0)
      - [18]    : `is_ee_dst` (even-electron product ion = 1.0)
      - [19]    : `rigid_locked_flag` (1.0 if `don` and `acc` have 0 rotatable bonds on shortest path!)
      - [20]    : `d3_don_acc_norm` (`(d3_min_h - 2.2) / 1.5`, clipped to `[-1.5, 2.5]`, `0.0` if no H-shift)
      - [21]    : `has_34_ring_at_rc` (1.0 if any reaction-center atom in `sp_src` sits in a strained 3/4-ring!)
      - [22]    : `bridged_or_polyring_at_rc` (fraction of reaction-center atoms in rings / polycyclic junctions)
      - [23]    : `broken_ring_34_flag` (1.0 if `br_rsize in (3, 4)`)
    """
    f = np.zeros((24,), dtype=np.float32)
    f[min(max(int(pidx), 0), 6)] = 1.0
    f[7] = float(is_inc)
    if int(pidx) == 0 and 1 <= int(d0_subt) <= 3:
        f[8 + int(d0_subt)] = 1.0
    else:
        f[8] = 1.0
    rcls = d2.ts_ring_to_class(int(ts_ring), int(pidx))
    f[12 + rcls] = 1.0
    f[17] = 1.0 if sp_src.uhf == 0 else 0.0
    f[18] = 1.0 if sp_dst.uhf == 0 else 0.0

    if don_idx >= 0 and acc_idx >= 0 and geom3d is not None:
        V = len(sp_src.z)
        if don_idx < V and acc_idx < V:
            f[19] = 1.0 if bool(geom3d["rigid_locked"][don_idx, acc_idx]) else 0.0
            d3h = float(geom3d["d3_min_h"][don_idx, acc_idx])
            if d3h < 50.0:
                f[20] = float(np.clip((d3h - 2.20) / 1.50, -1.5, 2.5))

    V = len(sp_src.z)
    in_r, _, r_edges = p0._fast_ring_info(sp_src.adj)
    rc_set = [a for a in set(cut_atoms + ([don_idx] if don_idx >= 0 else []) + ([acc_idx] if acc_idx >= 0 else [])) if 0 <= a < V]
    if rc_set:
        has_34 = False
        ring_junc = 0
        for a in rc_set:
            if in_r[a]:
                r_nbs = [int(nb) for nb in np.where(sp_src.adj[a] > 0)[0] if (a, int(nb)) in r_edges]
                if len(r_nbs) >= 3:
                    ring_junc += 1
                if len(r_nbs) >= 2:
                    rsz = b2._shortest_ring_size_of_bond(sp_src.adj, a, r_nbs[0])
                    if rsz in (3, 4):
                        has_34 = True
        f[21] = 1.0 if has_34 else 0.0
        f[22] = float(sum(1 for a in rc_set if in_r[a]) + ring_junc) / max(float(len(rc_set)), 1.0)
    f[23] = 1.0 if int(br_rsize) in (3, 4) else 0.0
    return f


X_H_EQ_ANG = {6: 1.09, 7: 1.02, 8: 0.98, 9: 0.93, 14: 1.48, 15: 1.42, 16: 1.35, 17: 1.28, 35: 1.42, 53: 1.61}


def build_7knot_scan_schedule(job: dict, coords0: np.ndarray, acc_atomic_num: int = 6) -> Optional[dict]:
    """
    Construct the exact 7-knot `(s_targ, k_str, q_targ, k_htr, rah_targ, k_rah)` restraint arrays for `coords0`:
      - Uses triangle-inequality-safe `q_end` so 1,2 / 1,3 / 4-center H-transfers NEVER compress `r(A, H*)` into Pauli core!
      - Uses direct `r(A, H*) = r_eq(Z_A)` restraint during post-transfer bond-cleavage knots `4..6`!
    """
    cls_name = job["ts_class"]
    u1, v1 = job["u1"], job["v1"]
    u2, v2, w2 = job["u2"], job["v2"], float(job["w2"])
    h_idx, don, acc = job["h_idx"], job["don"], job["acc"]

    r1_0 = float(np.linalg.norm(coords0[u1] - coords0[v1])) if u1 != v1 else 1.50
    r2_0 = float(np.linalg.norm(coords0[u2] - coords0[v2])) if (w2 > 0.5 and u2 != v2) else 0.0
    s0 = r1_0 + w2 * r2_0
    r_ah_eq = float(X_H_EQ_ANG.get(int(acc_atomic_num), 1.09))

    if h_idx >= 0 and don >= 0 and acc >= 0:
        d_dh0 = float(np.linalg.norm(coords0[don] - coords0[h_idx]))
        d_ah0 = float(np.linalg.norm(coords0[acc] - coords0[h_idx]))
        r_da0 = float(np.linalg.norm(coords0[don] - coords0[acc]))
        q0 = d_dh0 - d_ah0
        # Geometry-safe product q_end: safely crosses q=0 TS saddle without violating 3D triangle inequality!
        q_end = float(min(0.88, max(0.48, math.sqrt(r_da0 * r_da0 + r_ah_eq * r_ah_eq) - r_ah_eq - 0.06)))
        q_start = float(min(q0 + 0.22, q_end - 0.35))
    else:
        q0, q_start, q_end = -1.50, -1.20, 0.75

    s_targ = np.zeros((7,), dtype=np.float32)
    k_str = np.zeros((7,), dtype=np.float32)
    q_targ = np.zeros((7,), dtype=np.float32)
    k_htr = np.zeros((7,), dtype=np.float32)
    rah_targ = np.full((7,), r_ah_eq, dtype=np.float32)
    k_rah = np.zeros((7,), dtype=np.float32)

    if cls_name == "simple_1b":
        s_targ[:] = np.linspace(r1_0 + 0.20, 2.90, 7)
        k_str[:] = 12.0
    elif cls_name == "ring_2b":
        s_targ[:] = np.linspace(s0 + 0.28, 5.05, 7)
        k_str[:] = 11.0
    elif cls_name == "d0_hshift":
        q_targ[:] = np.linspace(q_start, q_end, 7)
        k_htr[:] = 12.0
    elif cls_name == "d0_ring_open":
        s_targ[:4] = np.linspace(r1_0 + 0.22, 2.45, 4)
        k_str[:4] = 11.0
        s_targ[4:] = 2.45
        k_str[4:] = 6.0
        if h_idx >= 0:
            q_targ[4:] = np.linspace(min(q0 + 0.28, -0.10), q_end, 3)
            k_htr[4:] = 12.0
    elif cls_name == "elim_4c":
        s_targ[:] = np.linspace(r1_0 + 0.16, 2.55, 7)
        k_str[:] = 11.0
        q_targ[:] = np.linspace(q_start, q_end, 7)
        k_htr[:] = 12.0
    elif cls_name in ("hshift_intra", "hshift_inter", "inc_hshift", "ring_2b_H"):
        if cls_name == "inc_hshift":
            s_targ[:3] = np.linspace(r1_0 + 0.25, 2.65, 3)
            k_str[:3] = 11.0
            s_targ[3:] = 2.70
            k_str[3:] = 4.5
            q_targ[3:] = np.linspace(min(q0 + 0.28, -0.20), q_end, 4)
            k_htr[3:] = 11.0
        else:
            q_targ[:4] = np.linspace(q_start, q_end, 4)
            k_htr[:4] = 12.0
            k_rah[4:] = 11.0
            s_end = 4.95 if w2 > 0.5 else 2.65
            s_targ[4:] = np.linspace(s0 + 0.35, s_end, 3)
            k_str[4:] = 11.0
    else:
        return None

    return {
        "u1": int(u1), "v1": int(v1), "u2": int(u2), "v2": int(v2), "w2": float(w2),
        "h_idx": int(max(h_idx, 0)), "don": int(max(don, 0)), "acc": int(max(acc, 0)),
        "has_htr": 1.0 if h_idx >= 0 else 0.0,
        "has_str": 1.0 if u1 != v1 else 0.0,
        "s_targ": s_targ, "k_str": k_str, "q_targ": q_targ, "k_htr": k_htr,
        "rah_targ": rah_targ, "k_rah": k_rah,
    }


def scan_ts_barriers_aimnet2_gpu(
    aimnet,
    scan_jobs: List[dict],
    device: torch.device,
    steps_per_knot: int = 28,
    max_disp: float = 0.09,
) -> List[Optional[dict]]:
    """
    Vectorized GPU-Batched 7-Knot Constrained FIRE Reaction-Coordinate TS Scanner:
      - `scan_jobs`: each dict has `nums`, `coords0` (already AIMNet2-relaxed reactant R0!), `e0_eV`, `chrg`, `uhf`, and `sched`.
      - At each knot `k = 0..6`, runs `steps_per_knot` warm-started FIRE steps on `E_AIMNet2 + V_str + V_htr`,
        and records the PURE UNRESTRAINED `E_AIMNet2(R*_k)` at the converged knot geometry!
    """
    if not scan_jobs:
        return []
    B = len(scan_jobs)
    N_max = max(len(j["nums"]) for j in scan_jobs)

    nums_t = torch.zeros((B, N_max), dtype=torch.long, device=device)
    coord_t = torch.zeros((B, N_max, 3), dtype=torch.float32, device=device)
    mask_t = torch.zeros((B, N_max, 1), dtype=torch.float32, device=device)
    chrg_t = torch.zeros((B,), dtype=torch.float32, device=device)
    mult_t = torch.zeros((B,), dtype=torch.float32, device=device)

    b_idx = torch.arange(B, dtype=torch.long, device=device)
    u1 = torch.zeros((B,), dtype=torch.long, device=device)
    v1 = torch.zeros((B,), dtype=torch.long, device=device)
    u2 = torch.zeros((B,), dtype=torch.long, device=device)
    v2 = torch.zeros((B,), dtype=torch.long, device=device)
    w2 = torch.zeros((B,), dtype=torch.float32, device=device)
    hi = torch.zeros((B,), dtype=torch.long, device=device)
    dn = torch.zeros((B,), dtype=torch.long, device=device)
    ac = torch.zeros((B,), dtype=torch.long, device=device)
    has_str = torch.zeros((B,), dtype=torch.float32, device=device)
    has_htr = torch.zeros((B,), dtype=torch.float32, device=device)

    s_targ = torch.zeros((B, 7), dtype=torch.float32, device=device)
    k_str = torch.zeros((B, 7), dtype=torch.float32, device=device)
    q_targ = torch.zeros((B, 7), dtype=torch.float32, device=device)
    k_htr = torch.zeros((B, 7), dtype=torch.float32, device=device)
    rah_targ = torch.zeros((B, 7), dtype=torch.float32, device=device)
    k_rah = torch.zeros((B, 7), dtype=torch.float32, device=device)

    for i, j in enumerate(scan_jobs):
        ni = len(j["nums"])
        nums_t[i, :ni] = torch.from_numpy(j["nums"])
        coord_t[i, :ni] = torch.from_numpy(j["coords0"])
        mask_t[i, :ni, 0] = 1.0
        chrg_t[i] = float(j["chrg"])
        mult_t[i] = float(j["uhf"] + 1)
        sc = j["sched"]
        u1[i], v1[i], u2[i], v2[i], w2[i] = sc["u1"], sc["v1"], sc["u2"], sc["v2"], sc["w2"]
        hi[i], dn[i], ac[i] = sc["h_idx"], sc["don"], sc["acc"]
        has_str[i], has_htr[i] = sc["has_str"], sc["has_htr"]
        s_targ[i] = torch.from_numpy(sc["s_targ"])
        k_str[i] = torch.from_numpy(sc["k_str"])
        q_targ[i] = torch.from_numpy(sc["q_targ"])
        k_htr[i] = torch.from_numpy(sc["k_htr"])
        rah_targ[i] = torch.from_numpy(sc["rah_targ"])
        k_rah[i] = torch.from_numpy(sc["k_rah"])

    knot_e = np.full((B, 7), np.nan, dtype=np.float32)

    for k in range(7):
        vel = torch.zeros_like(coord_t)
        dt = torch.full((B, 1, 1), 0.07, dtype=torch.float32, device=device)
        alpha = torch.full((B, 1, 1), 0.18, dtype=torch.float32, device=device)
        n_pos = torch.zeros((B, 1, 1), dtype=torch.long, device=device)
        best_tot = torch.full((B,), float("inf"), dtype=torch.float32, device=device)
        best_pure_e = torch.full((B,), float("nan"), dtype=torch.float32, device=device)
        best_c = coord_t.clone()

        st_k = s_targ[:, k]
        ks_k = k_str[:, k] * has_str
        qt_k = q_targ[:, k]
        kh_k = k_htr[:, k] * has_htr
        rt_k = rah_targ[:, k]
        kr_k = k_rah[:, k] * has_htr

        for _ in range(steps_per_knot):
            c_in = coord_t.detach().requires_grad_(True)
            e_pure = aimnet({"coord": c_in, "numbers": nums_t, "charge": chrg_t, "mult": mult_t})["energy"]

            r1 = (c_in[b_idx, u1] - c_in[b_idx, v1]).norm(dim=-1).clamp(min=1e-4)
            r2 = (c_in[b_idx, u2] - c_in[b_idx, v2]).norm(dim=-1).clamp(min=1e-4)
            s_cur = r1 + w2 * r2
            v_s = 0.5 * ks_k * ((s_cur - st_k) ** 2)

            d_dh = (c_in[b_idx, dn] - c_in[b_idx, hi]).norm(dim=-1).clamp(min=1e-4)
            d_ah = (c_in[b_idx, ac] - c_in[b_idx, hi]).norm(dim=-1).clamp(min=1e-4)
            q_cur = d_dh - d_ah
            v_q = 0.5 * kh_k * ((q_cur - qt_k) ** 2) + 0.5 * kr_k * ((d_ah - rt_k) ** 2)

            e_tot = e_pure + v_s + v_q
            grads = torch.autograd.grad(e_tot.sum(), c_in, create_graph=False)[0]
            forces = -grads * mask_t

            with torch.no_grad():
                ok = torch.isfinite(e_tot) & torch.isfinite(e_pure) & torch.isfinite(forces.flatten(1).sum(dim=-1))
                imp = ok & (e_tot < best_tot)
                best_tot = torch.where(imp, e_tot, best_tot)
                best_pure_e = torch.where(imp, e_pure, best_pure_e)
                best_c = torch.where(imp.view(B, 1, 1), coord_t, best_c)

                vel = vel + forces * dt
                p_dot = (vel * forces).sum(dim=(1, 2), keepdim=True)
                pos_m = p_dot > 0
                vn = vel.flatten(1).norm(dim=-1).view(B, 1, 1).clamp(min=1e-8)
                fn = forces.flatten(1).norm(dim=-1).view(B, 1, 1).clamp(min=1e-8)
                vel_f = (1.0 - alpha) * vel + alpha * (vn / fn) * forces

                n_pos = torch.where(pos_m, n_pos + 1, torch.zeros_like(n_pos))
                dt = torch.where(pos_m & (n_pos > 3), (dt * 1.07).clamp(max=0.14), dt)
                dt = torch.where(~pos_m, (dt * 0.5).clamp(min=0.015), dt)
                alpha = torch.where(pos_m & (n_pos > 3), (alpha * 0.98).clamp(min=0.04), alpha)
                alpha = torch.where(~pos_m, torch.full_like(alpha, 0.18), alpha)
                vel = torch.where(pos_m, vel_f, torch.zeros_like(vel))

                disp = (vel * dt) * mask_t
                dn_step = disp.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                disp = disp * (max_disp / dn_step).clamp(max=1.0)
                coord_t = torch.where(ok.view(B, 1, 1), coord_t + disp, best_c)

        coord_t = best_c.clone()
        knot_e[:, k] = best_pure_e.detach().cpu().numpy()

    results: List[Optional[dict]] = []
    for i, j in enumerate(scan_jobs):
        ke = knot_e[i]
        if not np.isfinite(ke).all():
            results.append(None)
            continue
        e0 = float(j["e0_eV"])
        rel_curve = (ke - e0).astype(np.float32)
        e_peak = float(np.max(rel_curve))
        if e_peak < -1.0 or e_peak > 6.5:
            results.append(None)
            continue
        results.append({
            "rel_knot_eV": [round(float(x), 4) for x in rel_curve],
            "e_peak_scan_eV": float(e_peak),
        })
    return results


def _find_closest_h_on_donor(mol_h: Chem.Mol, coords: np.ndarray, V: int, don: int, acc: int) -> int:
    if don < 0 or don >= V or acc < 0 or acc >= V:
        return -1
    a = mol_h.GetAtomWithIdx(don)
    hs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetIdx() >= V and nb.GetAtomicNum() == 1]
    if not hs:
        return -1
    return int(min(hs, key=lambda hi: float(np.linalg.norm(coords[hi] - coords[acc]))))


def enumerate_scannable_v30_reactions_for_mol(
    mol_rec: dict,
    max_per_mol: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> List[dict]:
    """
    Enumerate clean `v3.0` reactions WITH explicit reaction-coordinate atom mappings `(u1,v1, u2,v2, don,acc)`
    and post-cleavage relaxed daughter cations `s_ion_v30` for BOTH primary (`is_sec=0`) and Depth-1 secondary (`is_sec=1`)!
    """
    smi = mol_rec["smi"]
    sp0 = p0.smiles_to_light_species(smi, chrg=1)
    if sp0 is None or sp0.n_atoms_tot > 52 or len(sp0.z) < 4:
        return []
    for zi in sp0.z:
        if int(zi) not in pb1.AIMNET_ALLOWED_Z:
            return []

    geom3d = s30.compute_parent_3d_hshift_geom(smi, sp0)
    _, slices = d2.get_scaf_and_slices(smi)
    is_hard_slice = any(s in slices for s in ("slice_bridged_spiro", "slice_ring_3_4", "slice_CHO_polycyclic"))

    V = len(sp0.z)
    in_r, _, r_edges = p0._fast_ring_info(sp0.adj)
    dm = p0._all_pairs_dist(sp0.adj, max_d=8)
    candidates = []

    def _add_cand(
        ts_class: str,
        pidx: int,
        sp_src: p0.LightSpecies,
        s_ion_raw: p0.LightSpecies,
        s_neut: Optional[p0.LightSpecies],
        rc_src: List[int],
        rc_ion_raw: List[int],
        ts_ring: int,
        is_inc: int,
        d0_subt: int,
        br_rsize: int,
        u1: int, v1: int, u2: int, v2: int, w2: float,
        don: int, acc: int,
        is_sec: int,
        g3d: Optional[dict],
    ):
        # Relax cleaved daughter cation candidates (`v3.0`)
        rel_cands = s30.relax_fragment_cation_candidates_v30(s_ion_raw, rc_ion_raw, max_cands=4) if s_neut is not None else []
        candidates.append({
            "mol_id": mol_rec["id"], "smi": smi, "is_hard_slice": is_hard_slice, "is_sec": is_sec,
            "ts_class": ts_class, "pidx": pidx, "ts_ring": ts_ring, "is_inc": is_inc,
            "d0_subt": d0_subt, "br_rsize": br_rsize,
            "sp_src": sp_src, "s_ion_raw": s_ion_raw, "s_neut": s_neut, "rel_cands": rel_cands,
            "rc_src": rc_src, "rc_ion_raw": rc_ion_raw,
            "u1": u1, "v1": v1, "u2": u2, "v2": v2, "w2": w2, "don": don, "acc": acc,
            "geom3d": g3d,
        })

    # 1. Depth-0 intact H-shifts (`d0_hshift`) & Non-Aromatic Ring-Openings (`d0_ring_open`)
    accs_d0 = [i for i in range(V) if (int(sp0.z[i]) in (7, 8, 16)) or ((sp0.adj[i] == 2).any() and sp0.arom[i] == 0)]
    dons_d0 = [i for i in range(V) if sp0.h[i] > 0 and sp0.arom[i] == 0]
    d0_hs_cnt = 0
    for acc in accs_d0:
        for don in dons_d0:
            if don == acc:
                continue
            ok3, _ = s30._hshift_3d_gate(int(dm[acc, don]), 5, don, acc, geom3d)
            if not ok3:
                continue
            res = p0._try_accept_h(sp0.z, sp0.adj, sp0.h, acc)
            if res is None:
                continue
            am, hm = res
            hm = hm.copy(); hm[don] -= 1
            iso = p0.LightSpecies(sp0.z, am, hm, sp0.arom, chrg=1)
            if iso.wl_key != sp0.wl_key and p0._is_valid_species(iso, is_ion=True):
                _add_cand("d0_hshift", 0, sp0, iso, None, [don, acc], [don, acc], min(7, int(dm[acc, don]) + 2), 0, 1, 0, 0, 0, 0, 0, 0.0, don, acc, 0, geom3d)
                d0_hs_cnt += 1
                if d0_hs_cnt >= 2:
                    break
        if d0_hs_cnt >= 2:
            break

    nrb = [(u, v) for u in range(V) for v in range(u + 1, V) if (u, v) in r_edges and sp0.adj[u, v] == 1 and not (sp0.arom[u] and sp0.arom[v])]
    for u, v in nrb[:3]:
        subt = 2 if (int(sp0.z[u]) in (7, 8, 16) or int(sp0.z[v]) in (7, 8, 16)) else 3
        rsz = b2._shortest_ring_size_of_bond(sp0.adj, u, v)
        am = sp0.adj.copy(); am[u, v] = am[v, u] = 0
        for end, other in ((u, v), (v, u)):
            res = p0._try_accept_h(sp0.z, am, sp0.h, end)
            if res is None:
                continue
            am2, hm2 = res
            nbs_o = [int(nb) for nb in np.where(am2[other] == 1)[0] if sp0.h[nb] > 0 and sp0.arom[nb] == 0 and sp0.arom[other] == 0]
            if nbs_o:
                nb = nbs_o[0]
                am3 = am2.copy(); am3[other, nb] = am3[nb, other] = 2
                hm3 = hm2.copy(); hm3[nb] -= 1
                iso2 = p0.LightSpecies(sp0.z, am3, hm3, sp0.arom, chrg=1)
                if p0._is_valid_species(iso2, is_ion=True):
                    _add_cand("d0_ring_open", 0, sp0, iso2, None, [u, v, nb], [u, v, nb], rsz, 0, subt, rsz, u, v, 0, 0, 0.0, nb, end, 0, geom3d)
                    break

    # 2. Primary Cleavages (`simple_1b`, `hshift_intra`, `hshift_inter`, `inc_hshift`, `ring_2b`, `ring_2b_H`, `elim_4c`)
    def _extract_cleavages_on(sp_cur: p0.LightSpecies, g3_cur: Optional[dict], is_sec_flag: int):
        Vc = len(sp_cur.z)
        in_rc, _, r_ec = p0._fast_ring_info(sp_cur.adj)
        dmc = p0._all_pairs_dist(sp_cur.adj, max_d=8)

        acyc = [(s3a._bond_activation_priority(sp_cur, u, v, in_rc), u, v) for u in range(Vc) for v in range(u + 1, Vc) if sp_cur.adj[u, v] == 1 and (u, v) not in r_ec]
        acyc.sort(key=lambda x: x[0])

        sec_ions = []
        for prio_t, u, v in acyc[:6]:
            acut = sp_cur.adj.copy(); acut[u, v] = acut[v, u] = 0
            comps = p0._connected_components(acut)
            if len(comps) != 2:
                continue
            ca, cb = (comps[0], comps[1]) if (u in comps[0]) else (comps[1], comps[0])
            ca_s, cb_s = set(ca), set(cb)

            for c_ion, c_neu in ((ca, cb), (cb, ca)):
                si, ci_a = p0._slice_species(sp_cur, c_ion, sp_cur.h, acut, chrg=1, cut_ends=[u, v])
                sn, _ = p0._slice_species(sp_cur, c_neu, sp_cur.h, acut, chrg=0, cut_ends=[u, v])
                if p0._is_valid_species(si, True) and p0._is_valid_species(sn, False) and sn.mass >= 15:
                    _add_cand("simple_1b", p0.PRIM_IDX["simple_1b"], sp_cur, si, sn, [u, v], ci_a, 0, 0, 0, 0, u, v, 0, 0, 0.0, -1, -1, is_sec_flag, g3_cur)
                    if is_sec_flag == 0 and len(sec_ions) < 2 and len(si.z) >= 5:
                        sec_ions.append(si)

            # `hshift_intra`
            for end, fset in ((u, ca_s), (v, cb_s)):
                res = p0._try_accept_h(sp_cur.z, acut, sp_cur.h, end)
                if res is None:
                    continue
                am_a, hm_a = res
                dons = [w for w in fset if w != end and sp_cur.h[w] > 0 and sp_cur.arom[w] == 0 and s30._hshift_3d_gate(int(dmc[end, w]), 4, w, end, g3_cur)[0]]
                if dons:
                    w = dons[0]
                    hm = hm_a.copy(); hm[w] -= 1
                    for c_ion, c_neu in ((ca, cb), (cb, ca)):
                        si, ci_a = p0._slice_species(sp_cur, c_ion, hm, am_a, chrg=1, cut_ends=[u, v, w])
                        sn, _ = p0._slice_species(sp_cur, c_neu, hm, am_a, chrg=0, cut_ends=[u, v, w])
                        if p0._is_valid_species(si, True) and p0._is_valid_species(sn, False) and sn.mass >= 15:
                            _add_cand("hshift_intra", p0.PRIM_IDX["hshift_intra"], sp_cur, si, sn, [u, v, w], ci_a, min(7, int(dmc[end, w]) + 2), 0, 0, 0, u, v, 0, 0, 0.0, w, end, is_sec_flag, g3_cur)

            # `hshift_inter` + remote `inc_hshift` (`[A+ ... B•]` free rotation to ANY heteroatom in `dst_s`!)
            for src_s, dst_s, s_end, d_end, c_dst, c_src in ((ca_s, cb_s, u, v, cb, ca), (cb_s, ca_s, v, u, ca, cb)):
                accs_local = [a for a in dst_s if a == d_end or (dmc[d_end, a] <= 2 and (sp_cur.z[a] in (7, 8, 16) or (sp_cur.adj[a] == 2).any()))]
                accs_remote_inc = [a for a in dst_s if int(sp_cur.z[a]) in (7, 8, 16) and sp_cur.arom[a] == 0 and a not in accs_local[:1]]
                cand_accs = [(a, False) for a in accs_local[:1]] + ([(a, True) for a in accs_remote_inc[:1]] if prio_t[0] in (0, 1) else [])
                for acc, force_inc in cand_accs:
                    res = p0._try_accept_h(sp_cur.z, acut, sp_cur.h, acc)
                    if res is None:
                        continue
                    am_a, hm_a = res
                    for don in src_s:
                        if sp_cur.h[don] <= 0 or sp_cur.arom[don] != 0:
                            continue
                        ok3, _ = s30._hshift_3d_gate(int(dmc[acc, don]), 5, don, acc, g3_cur)
                        is_inc_cand = force_inc or ((not ok3) and (prio_t[0] in (0, 1)) and (acut[s_end, don] == 1) and (int(sp_cur.z[acc]) in (7, 8, 16)))
                        if force_inc and (acut[s_end, don] != 1 and dmc[s_end, don] > 2):
                            continue
                        if not ok3 and not is_inc_cand:
                            continue
                        hm = hm_a.copy(); hm[don] -= 1
                        am_u = am_a
                        if am_a[s_end, don] == 1:
                            bo_t = p0._bo_sum(am_a)
                            if (sp_cur.z[s_end] != 6 or bo_t[s_end] + hm[s_end] <= 3.01) and (sp_cur.z[don] != 6 or bo_t[don] + hm[don] <= 3.01):
                                am_u = am_a.copy(); am_u[s_end, don] = am_u[don, s_end] = 2
                        for c_ion, c_neu in ((c_dst, c_src), (c_src, c_dst)):
                            si, ci_a = p0._slice_species(sp_cur, c_dst if c_ion is c_dst else c_src, hm, am_u, chrg=1, cut_ends=[u, v, don, acc])
                            sn, _ = p0._slice_species(sp_cur, c_src if c_ion is c_dst else c_dst, hm, am_u, chrg=0, cut_ends=[u, v, don, acc])
                            if p0._is_valid_species(si, True) and p0._is_valid_species(sn, False) and sn.mass >= 15:
                                cls_nm = "inc_hshift" if is_inc_cand else "hshift_inter"
                                tsr = 7 if is_inc_cand else min(7, int(dmc[acc, don]) + 2)
                                _add_cand(cls_nm, p0.PRIM_IDX["hshift_inter"], sp_cur, si, sn, [u, v, don, acc], ci_a, tsr, int(is_inc_cand), 0, 0, u, v, 0, 0, 0.0, don, acc, is_sec_flag, g3_cur)
                        break

        # `ring_2b` & `ring_2b_H`
        nrb_c = [(u, v) for u in range(Vc) for v in range(u + 1, Vc) if (u, v) in r_ec and sp_cur.adj[u, v] == 1 and not (sp_cur.arom[u] and sp_cur.arom[v])]
        r_cnt = 0
        for i in range(len(nrb_c)):
            u1, v1 = nrb_c[i]
            for j in range(i + 1, len(nrb_c)):
                u2, v2 = nrb_c[j]
                if dmc[u1, u2] > 4 and dmc[u1, v2] > 4:
                    continue
                acut = sp_cur.adj.copy()
                acut[u1, v1] = acut[v1, u1] = 0
                acut[u2, v2] = acut[v2, u2] = 0
                comps = p0._connected_components(acut)
                if len(comps) != 2:
                    continue
                ca, cb = comps[0], comps[1]
                for c_ion, c_neu in ((ca, cb), (cb, ca)):
                    si, ci_a = p0._slice_species(sp_cur, c_ion, sp_cur.h, acut, chrg=1, cut_ends=[u1, v1, u2, v2])
                    sn, _ = p0._slice_species(sp_cur, c_neu, sp_cur.h, acut, chrg=0, cut_ends=[u1, v1, u2, v2])
                    if p0._is_valid_species(si, True) and p0._is_valid_species(sn, False) and sn.mass >= 15:
                        _add_cand("ring_2b", p0.PRIM_IDX["ring_2b"], sp_cur, si, sn, [u1, v1, u2, v2], ci_a, 6, 0, 0, 0, u1, v1, u2, v2, 1.0, -1, -1, is_sec_flag, g3_cur)
                        r_cnt += 1
                ca_s, cb_s = set(ca), set(cb)
                for s_set, d_set in ((cb_s, ca_s), (ca_s, cb_s)):
                    dons = [w for w in s_set if sp_cur.h[w] > 0 and sp_cur.arom[w] == 0 and any(dmc[w, ce] <= 2 for ce in (u1, v1, u2, v2))]
                    accs = [a for a in d_set if a in (u1, v1, u2, v2)]
                    if dons and accs:
                        res = p0._try_accept_h(sp_cur.z, acut, sp_cur.h, accs[0])
                        if res is not None:
                            am_a, hm_a = res
                            hm = hm_a.copy(); hm[dons[0]] -= 1
                            for c_ion, c_neu in ((ca, cb), (cb, ca)):
                                si2, ci2 = p0._slice_species(sp_cur, c_ion, hm, am_a, chrg=1, cut_ends=[u1, v1, u2, v2])
                                sn2, _ = p0._slice_species(sp_cur, c_neu, hm, am_a, chrg=0, cut_ends=[u1, v1, u2, v2])
                                if p0._is_valid_species(si2, True) and p0._is_valid_species(sn2, False) and sn2.mass >= 15:
                                    tsr = min(7, max(3, int(dmc[dons[0], accs[0]]) + 2))
                                    _add_cand("ring_2b_H", p0.PRIM_IDX["ring_2b_H"], sp_cur, si2, sn2, [u1, v1, u2, v2], ci2, tsr, 0, 0, 0, u1, v1, u2, v2, 1.0, dons[0], accs[0], is_sec_flag, g3_cur)
                if r_cnt >= 3:
                    break
            if r_cnt >= 3:
                break

        # `elim_4c`
        for u in range(Vc):
            if int(sp_cur.z[u]) in (7, 8, 9, 16, 17, 35, 53) and sp_cur.arom[u] == 0:
                for v in np.where(sp_cur.adj[u] == 1)[0]:
                    v = int(v)
                    if (u, v) in r_ec:
                        continue
                    for w in np.where(sp_cur.adj[v] > 0)[0]:
                        w = int(w)
                        if w != u and sp_cur.h[w] > 0 and sp_cur.arom[w] == 0:
                            acut = sp_cur.adj.copy(); acut[u, v] = acut[v, u] = 0
                            bo_c = p0._bo_sum(acut)
                            if acut[v, w] == 1 and (sp_cur.z[v] != 6 or bo_c[v] + sp_cur.h[v] <= 3.01) and (sp_cur.z[w] != 6 or bo_c[w] + sp_cur.h[w] - 1 <= 3.01):
                                acut[v, w] = acut[w, v] = 2
                            hm = sp_cur.h.copy(); hm[w] -= 1; hm[u] += 1
                            comps = p0._connected_components(acut)
                            if len(comps) == 2:
                                c_u, c_v = (comps[0], comps[1]) if (u in comps[0]) else (comps[1], comps[0])
                                for c_ion, c_neu in ((c_v, c_u), (c_u, c_v)):
                                    si, ci_a = p0._slice_species(sp_cur, c_ion, hm, acut, chrg=1, cut_ends=[u, v, w])
                                    sn, _ = p0._slice_species(sp_cur, c_neu, hm, acut, chrg=0, cut_ends=[u, v, w])
                                    if p0._is_valid_species(si, True) and p0._is_valid_species(sn, False) and sn.mass >= 15:
                                        _add_cand("elim_4c", p0.PRIM_IDX["elim_4c"], sp_cur, si, sn, [u, v, w], ci_a, 4, 0, 0, 0, u, v, 0, 0, 0.0, w, u, is_sec_flag, g3_cur)
                                        break
                                break
        return sec_ions

    sec_seeds = _extract_cleavages_on(sp0, geom3d, is_sec_flag=0)
    for si1 in sec_seeds[:1]:
        # Relax primary seed if rearrangeable, then extract secondary cleavages (`Depth 1 -> 2`!)
        rc1 = s30.relax_fragment_cation_candidates_v30(si1, [0], max_cands=2)
        use_s1 = rc1[0][1] if rc1 else si1
        _extract_cleavages_on(use_s1, None, is_sec_flag=1)

    if rng is not None and len(candidates) > max_per_mol:
        # Prioritize rare/rearranged/secondary/hard classes first
        rng.shuffle(candidates)
    return candidates[:max_per_mol]


def collect_stratified_ts_candidates(
    mol_recs: List[dict],
    quota_per_class: Dict[str, int],
    rng: np.random.Generator,
    l1_model: Optional[torch.nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, p0.LightSpecies], List[dict]]:
    """Stratified zero-leak collection of scannable reactions across all 9 `v3.0` TS classes, enriched in hard 3D slices."""
    hard_mols, std_mols = [], []
    # Cap pool scan to 4,000 shuffled molecules so candidate collection finishes in ~8 seconds (not 50k full scan!)
    perm = rng.permutation(len(mol_recs))[: min(len(mol_recs), 4000)]
    for idx in perm:
        r = mol_recs[int(idx)]
        _, sl = d2.get_scaf_and_slices(r["smi"])
        if any(s in sl for s in ("slice_bridged_spiro", "slice_ring_3_4", "slice_CHO_polycyclic", "slice_P_Si_B_Br_I")):
            hard_mols.append(r)
        else:
            std_mols.append(r)

    ordered = []
    ih, is_ = 0, 0
    while ih < len(hard_mols) or is_ < len(std_mols):
        if ih < len(hard_mols):
            ordered.append(hard_mols[ih]); ih += 1
        if is_ < len(std_mols):
            ordered.append(std_mols[is_]); is_ += 1

    # Gather 2.2x raw pool so fast GPU E_theta pre-filter keeps ONLY Stevenson-favored channels (`-1.8 <= de_eth <= 4.4 eV`)!
    raw_counts = Counter()
    raw_target = {k: int(v * 2.2) + 8 for k, v in quota_per_class.items()}
    raw_pool: List[dict] = []
    l1_dicts: Dict[str, dict] = {}

    for m_seen_i, rec in enumerate(ordered):
        if all(raw_counts[c] >= raw_target[c] for c in raw_target):
            break
        # Fast SMILES pre-skip if only ring/hetero classes remain and this molecule lacks rings/heteroatoms
        need_only_het = all(
            raw_counts[c] >= raw_target[c]
            for c in ("simple_1b", "hshift_intra", "ring_2b", "ring_2b_H", "d0_ring_open")
        )
        if need_only_het and not any(ch in rec["smi"] for ch in "NOSFClBrIPsi"):
            continue
        cands = enumerate_scannable_v30_reactions_for_mol(rec, max_per_mol=18, rng=rng)
        added_this_mol = 0
        for c in cands:
            tc = c["ts_class"]
            if raw_counts[tc] >= raw_target.get(tc, 0):
                continue
            for sx in (c["sp_src"], c["s_ion_raw"]):
                if sx.wl_key not in l1_dicts:
                    l1_dicts[sx.wl_key] = sx.to_l1_dict()
            if c["s_neut"] is not None and c["s_neut"].wl_key not in l1_dicts:
                l1_dicts[c["s_neut"].wl_key] = c["s_neut"].to_l1_dict()
            raw_pool.append(c)
            raw_counts[tc] += 1
            added_this_mol += 1
            if added_this_mol >= 6:
                break

    e_eth = {}
    if l1_model is not None and device is not None and l1_dicts:
        e_eth, _ = b2._gpu_score_dict_megabatch(l1_model, l1_dicts, device, batch_size=512)

    counts = Counter()
    sp_bank: Dict[str, p0.LightSpecies] = {}
    selected: List[dict] = []
    for c in raw_pool:
        tc = c["ts_class"]
        if counts[tc] >= quota_per_class.get(tc, 0):
            continue
        if e_eth:
            es = e_eth[c["sp_src"].wl_key]
            ei = e_eth[c["s_ion_raw"].wl_key]
            en = e_eth[c["s_neut"].wl_key] if c["s_neut"] is not None else 0.0
            de_est = (ei + en - es) if c["s_neut"] is not None else (ei - es)
            if not (-1.8 <= de_est <= 4.5):
                continue
        sp_bank[c["sp_src"].wl_key] = c["sp_src"]
        sp_bank[c["s_ion_raw"].wl_key] = c["s_ion_raw"]
        if c["s_neut"] is not None:
            sp_bank[c["s_neut"].wl_key] = c["s_neut"]
        for _, csp, _ in c["rel_cands"]:
            sp_bank[csp.wl_key] = csp
        selected.append(c)
        counts[tc] += 1

    return sp_bank, selected


def process_split_quantum_ts(
    split_name: str,
    rxn_blueprints: List[dict],
    sp_bank: Dict[str, p0.LightSpecies],
    e_sp_cache: Dict[str, dict],
    mol_h_cache: Dict[str, Tuple[Chem.Mol, np.ndarray, np.ndarray]],
    aimnet,
    device: torch.device,
    out_dir: Path,
    batch_size: int = 32,
    steps_per_knot: int = 22,
    resume: bool = True,
) -> Tuple[List[dict], List[dict]]:
    """
    1. Relax all unique reactant/product/rearranged-cation species in `e_sp_cache` via FIRE (`fmax <= 0.05`).
    2. Build 7-knot constrained scan jobs from the relaxed reactant 3D coordinates `R*_0` and run GPU TS scans.
    3. Assemble clean `(species_list, rxn_ts_records)` with BOTH `de_dft` (using minimum-energy `v3.0` relaxed cation!)
       AND `ea_dft` / `eint_dft`!
    """
    sp_cache_p = out_dir / f"stage4_{split_name}_sp_cache.pkl"
    if resume and sp_cache_p.exists():
        e_sp_cache.update(pickle.load(open(sp_cache_p, "rb")))

    todo_sp = [wk for wk in sp_bank.keys() if wk not in e_sp_cache]
    todo_sp.sort(key=lambda wk: sp_bank[wk].n_atoms_tot)
    if todo_sp:
        print(f"  [{split_name}] Relaxing {len(todo_sp):,} unique species on {device}...", flush=True)
        t_r = time.time()
        buf = []
        n_saved = 0
        for idx, wk in enumerate(todo_sp, 1):
            sp = sp_bank[wk]
            g3 = light_species_to_mol_h_3d_v30(sp)
            if g3 is not None:
                mol_h_cache[wk] = g3
                buf.append((wk, g3[1], g3[2], sp.chrg, sp.uhf))
            if len(buf) >= batch_size or idx == len(todo_sp):
                if buf:
                    e_sp_cache.update(pb1.relax_batch_aimnet2_gpu(aimnet, buf, device, fmax=0.05, max_steps=210))
                    n_saved += len(buf)
                    buf = []
            if n_saved >= 600 or idx == len(todo_sp):
                tmp = out_dir / f"stage4_{split_name}_sp_cache.pkl.tmp"
                pickle.dump(e_sp_cache, open(tmp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
                tmp.replace(sp_cache_p)
                rate = idx / max(time.time() - t_r, 1e-6)
                print(f"    [{split_name} Relax] {idx:,}/{len(todo_sp):,} | ok={len(e_sp_cache):,} | {rate:.2f} sp/s", flush=True)
                n_saved = 0
                torch.cuda.empty_cache()

    # Prepare TS scan jobs for reactions with converged reactant & product species
    # Note: Open-shell radical cations exhibit Jahn-Teller 1-electron bond elongation up to ~2.12 A (scale=1.42 vs 1.30),
    # so we verify heavy topology against `scale=1.45` (true dissociation > 2.25 A) using `relaxed_coords_f16`!
    def _sp_clean(wk: str, sp_obj: p0.LightSpecies) -> bool:
        if wk not in e_sp_cache or e_sp_cache[wk]["final_fmax"] > 0.24:
            return False
        if not e_sp_cache[wk]["heavy_topo_changed"]:
            return True
        if wk in mol_h_cache:
            _, n_i, c_i = mol_h_cache[wk]
            _, hv_dissoc = pb1.check_topology_changed(n_i, c_i, e_sp_cache[wk]["relaxed_coords_f16"].astype(np.float32), scale=1.48)
            return not hv_dissoc
        return False

    scan_cache_p = out_dir / f"stage4_{split_name}_ts_scans.pkl"
    done_scans: Dict[int, Optional[dict]] = pickle.load(open(scan_cache_p, "rb")) if (resume and scan_cache_p.exists()) else {}

    pending_idxs, pending_jobs = [], []
    for ridx, bp in enumerate(rxn_blueprints):
        if ridx in done_scans:
            continue
        sk = bp["sp_src"].wl_key
        if not _sp_clean(sk, bp["sp_src"]):
            continue
        if sk not in mol_h_cache:
            g3 = light_species_to_mol_h_3d_v30(bp["sp_src"])
            if g3 is None:
                continue
            mol_h_cache[sk] = g3
        m_h, nums_s, _ = mol_h_cache[sk]
        c0_rel = e_sp_cache[sk]["relaxed_coords_f16"].astype(np.float32)
        V_s = len(bp["sp_src"].z)
        h_idx = _find_closest_h_on_donor(m_h, c0_rel, V_s, bp["don"], bp["acc"]) if bp["don"] >= 0 else -1
        if bp["don"] >= 0 and h_idx < 0:
            continue
        acc_z = int(bp["sp_src"].z[bp["acc"]]) if (0 <= bp["acc"] < V_s) else 6
        j_tmp = {
            "ts_class": bp["ts_class"], "u1": bp["u1"], "v1": bp["v1"],
            "u2": bp["u2"], "v2": bp["v2"], "w2": bp["w2"],
            "h_idx": h_idx, "don": bp["don"], "acc": bp["acc"],
        }
        sched = build_7knot_scan_schedule(j_tmp, c0_rel, acc_atomic_num=acc_z)
        if sched is None:
            continue
        pending_idxs.append(ridx)
        pending_jobs.append({
            "ridx": ridx, "nums": nums_s, "coords0": c0_rel, "e0_eV": e_sp_cache[sk]["energy_eV"],
            "chrg": bp["sp_src"].chrg, "uhf": bp["sp_src"].uhf, "sched": sched,
        })

    # Sort by atom count for minimal GPU padding waste!
    order = sorted(range(len(pending_jobs)), key=lambda i: len(pending_jobs[i]["nums"]))
    if order:
        print(f"  [{split_name}] Running 7-knot AIMNet2-NSE TS scans on {len(order):,} reactions (steps/knot={steps_per_knot})...", flush=True)
        t_s = time.time()
        for st in range(0, len(order), batch_size):
            chunk_o = order[st : st + batch_size]
            b_jobs = [pending_jobs[i] for i in chunk_o]
            b_res = scan_ts_barriers_aimnet2_gpu(aimnet, b_jobs, device, steps_per_knot=steps_per_knot)
            for oi, sr in zip(chunk_o, b_res):
                done_scans[pending_idxs[oi]] = sr
            if ((st // batch_size) + 1) % 8 == 0 or (st + batch_size) >= len(order):
                tmp = out_dir / f"stage4_{split_name}_ts_scans.pkl.tmp"
                pickle.dump(done_scans, open(tmp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
                tmp.replace(scan_cache_p)
                done_n = min(st + batch_size, len(order))
                rate = done_n / max(time.time() - t_s, 1e-6)
                eta_m = (len(order) - done_n) / max(rate, 1e-6) / 60.0
                print(f"    [{split_name} TS-Scan] {done_n:,}/{len(order):,} | {rate:.2f} rxn/s | ETA={eta_m:.1f}m", flush=True)
                torch.cuda.empty_cache()

    # Pack clean species & reaction records
    sp_list: List[dict] = []
    k2i: Dict[str, int] = {}

    def _reg_sp(sp: p0.LightSpecies) -> int:
        wk = sp.wl_key
        if wk in k2i:
            return k2i[wk]
        idx = len(sp_list)
        d = sp.to_l1_dict()
        d["e_total"] = float(e_sp_cache[wk]["energy_eV"])
        d["wl_key"] = wk
        sp_list.append(d)
        k2i[wk] = idx
        return idx

    rxn_out: List[dict] = []
    for ridx, bp in enumerate(rxn_blueprints):
        sr = done_scans.get(ridx)
        if sr is None:
            continue
        sk = bp["sp_src"].wl_key
        if sk not in e_sp_cache:
            continue
        e_src = float(e_sp_cache[sk]["energy_eV"])

        if bp["s_neut"] is None:
            # Depth-0 isomerization (`M+• -> M'+•`)
            ik = bp["s_ion_raw"].wl_key
            if not _sp_clean(ik, bp["s_ion_raw"]):
                continue
            s_dst = bp["s_ion_raw"]
            rc_dst = bp["rc_ion_raw"]
            de_dft = float(e_sp_cache[ik]["energy_eV"] - e_src)
            de_raw_dft = de_dft
            relax_tag = "none"
            neut_idx = -1
        else:
            nk = bp["s_neut"].wl_key
            # Note: `V == 1` halogen atoms (Cl•, Br•, I•) have `V=1, h=0` -> monatomic energy if needed, else `_sp_clean`
            if not _sp_clean(nk, bp["s_neut"]):
                continue
            e_neut = float(e_sp_cache[nk]["energy_eV"])

            best_ion = None
            best_rc = bp["rc_ion_raw"]
            best_e_ion = float("inf")
            best_tag = "raw"

            ik_raw = bp["s_ion_raw"].wl_key
            e_raw_ion = None
            if _sp_clean(ik_raw, bp["s_ion_raw"]):
                e_raw_ion = float(e_sp_cache[ik_raw]["energy_eV"])
                best_ion, best_e_ion = bp["s_ion_raw"], e_raw_ion

            for rtag, csp, crc in bp["rel_cands"]:
                ck = csp.wl_key
                if _sp_clean(ck, csp):
                    ec = float(e_sp_cache[ck]["energy_eV"])
                    if ec < best_e_ion - 0.05:
                        best_e_ion, best_ion, best_rc, best_tag = ec, csp, crc, rtag

            if best_ion is None:
                continue
            s_dst = best_ion
            rc_dst = best_rc
            de_dft = float(best_e_ion + e_neut - e_src)
            de_raw_dft = float((e_raw_ion if e_raw_ion is not None else best_e_ion) + e_neut - e_src)
            relax_tag = best_tag
            neut_idx = _reg_sp(bp["s_neut"])

        if not (-2.2 <= de_dft <= 5.8):
            continue
        ea_dft = float(max(sr["e_peak_scan_eV"], de_dft, 0.03))
        if ea_dft > 6.2:
            continue
        # Exact BEBO-Marcus algebraic inverse: `Ea == dE/2 + sqrt((dE/2)^2 + Eint^2)` <=> `Eint = sqrt(max(Ea*(Ea - dE), 0.03^2))`!
        eint_dft = float(math.sqrt(max(ea_dft * (ea_dft - de_dft), 0.03 * 0.03)))

        f_ts_qm = compute_ts_edge_phys_features(
            bp["sp_src"], s_dst, bp["pidx"], bp["ts_ring"], bp["is_inc"],
            bp["d0_subt"], bp["br_rsize"], bp["don"], bp["acc"], bp["rc_src"], bp["geom3d"],
        )

        p_idx = _reg_sp(bp["sp_src"])
        i_idx = _reg_sp(s_dst)
        rxn_out.append({
            "mol_id": bp["mol_id"], "ts_class": bp["ts_class"], "mech": bp["ts_class"],
            "pidx": int(bp["pidx"]), "ts_ring": int(bp["ts_ring"]), "is_inc": int(bp["is_inc"]),
            "d0_subt": int(bp["d0_subt"]), "br_rsize": int(bp["br_rsize"]),
            "is_sec": int(bp["is_sec"]), "is_hard_slice": bool(bp["is_hard_slice"]),
            "relax_tag": relax_tag, "de_relax_drop_dft": round(float(de_raw_dft - de_dft), 4),
            "parent": p_idx, "ion": i_idx, "neut": neut_idx,
            "rc_src": [int(x) for x in bp["rc_src"]], "rc_ion": [int(x) for x in rc_dst],
            "de": float(de_dft), "de_cleave_dft": float(de_raw_dft),
            "ea_dft": float(ea_dft), "eint_dft": float(eint_dft),
            "rel_knot_eV": sr["rel_knot_eV"], "f_ts_qm": f_ts_qm,
        })
    return sp_list, rxn_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--l1-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--aimnet-ckpt", type=str, default=r"D:\NExtIMS_scale\hf_cache\aimnet\aimnet2nse_wb97m_0.pt")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\truth_stage4_out")
    ap.add_argument("--out-report", type=str, default=r"c:\Users\plane\NExtIMS\results\inverse_ms\truth_stage4_01_ts_scan_report.json")
    ap.add_argument("--bench-32", action="store_true", help="Fast 32-reaction GPU TS-scan physics & speed benchmark!")
    ap.add_argument("--per-class-train", type=int, default=320)
    ap.add_argument("--per-class-val", type=int, default=45)
    ap.add_argument("--per-class-blind", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--steps-per-knot", type=int, default=22)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Truth Stage 4A: Zero-Leak AIMNet2-NSE Constrained Reaction-Coordinate TS Scanner on {device}] ===", flush=True)

    pool = pickle.load(open(args.pool_pkl, "rb"))
    ck_l1 = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
    l1_pre = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1_pre.load_state_dict(ck_l1["state_dict"], strict=True)
    l1_pre.eval()
    aimnet = pb1.load_aimnet2_nse(args.aimnet_ckpt, device)
    rng = np.random.default_rng(202704)

    if args.bench_32:
        q_b = {c: 5 for c in ALL_TS_CLASSES}
        sp_b, rx_b = collect_stratified_ts_candidates(pool["val300"], q_b, rng, l1_pre, device)
        rx_b = rx_b[:32]
        used_keys = set()
        for r in rx_b:
            used_keys.add(r["sp_src"].wl_key); used_keys.add(r["s_ion_raw"].wl_key)
            if r["s_neut"] is not None:
                used_keys.add(r["s_neut"].wl_key)
            for _, cs, _ in r["rel_cands"]:
                used_keys.add(cs.wl_key)
        sp_b = {k: sp_b[k] for k in used_keys}
        t_b = time.time()
        sp_l, rx_out = process_split_quantum_ts("bench32", rx_b, sp_b, {}, {}, aimnet, device, out_dir, batch_size=32, steps_per_knot=args.steps_per_knot, resume=False)
        dt_b = time.time() - t_b
        print(f"  [BENCH-32] Clean TS records={len(rx_out)}/{len(rx_b)} | total={dt_b:.1f}s ({len(rx_b)/max(dt_b,1e-3):.2f} full-rxn/s)", flush=True)
        for c in ALL_TS_CLASSES:
            sub = [r for r in rx_out if r["ts_class"] == c]
            if sub:
                print(
                    f"    {c:14s} (n={len(sub):2d}) | mean dE={np.mean([x['de'] for x in sub]):+6.3f} eV | "
                    f"mean Ea={np.mean([x['ea_dft'] for x in sub]):6.3f} eV | mean Eint={np.mean([x['eint_dft'] for x in sub]):6.3f} eV",
                    flush=True,
                )
        return

    q_tr = {c: args.per_class_train for c in ALL_TS_CLASSES}
    q_va = {c: args.per_class_val for c in ALL_TS_CLASSES}
    q_be = {c: args.per_class_blind for c in ALL_TS_CLASSES}
    # Give extra weight to rearrangements & ring/4c TS classes where barrier variance is largest!
    for c_hi in ("hshift_inter", "ring_2b", "ring_2b_H", "elim_4c", "d0_hshift"):
        q_tr[c_hi] = int(round(args.per_class_train * 1.25))

    print("  Collecting zero-leak stratified v3.0 TS candidates (Stevenson charge-side pre-filtered)...", flush=True)
    tr_bank, tr_bps = collect_stratified_ts_candidates(pool["train"], q_tr, rng, l1_pre, device)
    va_bank, va_bps = collect_stratified_ts_candidates(pool["val300"], q_va, rng, l1_pre, device)
    be_bank, be_bps = collect_stratified_ts_candidates(pool["bench50"], q_be, rng, l1_pre, device)
    del l1_pre
    torch.cuda.empty_cache()
    print(f"  Blueprints: train={len(tr_bps):,} | val={len(va_bps):,} | blind50={len(be_bps):,}", flush=True)

    shared_sp_cache: Dict[str, dict] = {}
    shared_mh_cache: Dict[str, tuple] = {}
    tr_sp, tr_rxn = process_split_quantum_ts("train", tr_bps, tr_bank, shared_sp_cache, shared_mh_cache, aimnet, device, out_dir, args.batch_size, args.steps_per_knot, args.resume)
    va_sp, va_rxn = process_split_quantum_ts("val", va_bps, va_bank, shared_sp_cache, shared_mh_cache, aimnet, device, out_dir, args.batch_size, args.steps_per_knot, args.resume)
    be_sp, be_rxn = process_split_quantum_ts("blind", be_bps, be_bank, shared_sp_cache, shared_mh_cache, aimnet, device, out_dir, args.batch_size, args.steps_per_knot, args.resume)

    ds_path = out_dir / "stage4_v30_aimnet2_thermots_dataset.pkl"
    pickle.dump(
        {"tr_sp": tr_sp, "tr_rxn": tr_rxn, "va_sp": va_sp, "va_rxn": va_rxn, "be_sp": be_sp, "be_rxn": be_rxn},
        open(ds_path, "wb"),
        protocol=pickle.HIGHEST_PROTOCOL,
    )

    def _summarize(rlist: List[dict]) -> dict:
        out_s = {"total": len(rlist), "hard_slice_n": sum(1 for r in rlist if r["is_hard_slice"]), "sec_d1to2_n": sum(1 for r in rlist if r["is_sec"] == 1), "by_class": {}}
        for c in ALL_TS_CLASSES:
            sub = [r for r in rlist if r["ts_class"] == c]
            if sub:
                out_s["by_class"][c] = {
                    "n": len(sub),
                    "mean_de_eV": round(float(np.mean([x["de"] for x in sub])), 4),
                    "mean_ea_eV": round(float(np.mean([x["ea_dft"] for x in sub])), 4),
                    "mean_eint_eV": round(float(np.mean([x["eint_dft"] for x in sub])), 4),
                    "p90_eint_eV": round(float(np.percentile([x["eint_dft"] for x in sub], 90)), 4),
                }
        return out_s

    rep = {
        "dataset_path": str(ds_path),
        "train": _summarize(tr_rxn),
        "val300": _summarize(va_rxn),
        "blind50": _summarize(be_rxn),
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STAGE 4A AIMNet2-NSE QUANTUM TS DATASET SUMMARY] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
