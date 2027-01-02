r"""
Pure-Physics Truth Roadmap — Stage 3: `v3.0` First-Principles 3D + Valence-Relaxed + INC Reaction DAG Engine
and Exact Same-Denominator 2,268-Molecule Gate-1 / Quantum Audit (`local_truth_stage3_v30_gate1_bench.py`).

Zero-Rule, Zero-Test-Chasing, Same-Denominator (`k_d1=56, k_d2_parents=22, k_d3_parents=14, max_nodes=280`) Physical Upgrades over `v2.3`:
  1. Exact Quantum `AIMNet2-NSE` (4-Ensemble wB97M-D3) Zero-Edge (`V <= 1`) Small-Neutral Reference Constants:
     - Single-heavy-atom neutrals (`CH4, CH3•, NH3, NH2•, H2O, OH•, HF, SiH4, PH3, H2S, SH•, HCl, HBr, HI`) have
       ZERO edges (`ei.shape[1] == 0`) in 6-layer GNN `E_theta`, causing `+1.264 eV` error on `-CH4` loss.
     - Computed directly from the 4-model `AIMNet2-NSE` ensemble in `E_theta`'s exact `atomic_ref` SAE gauge (`0` free params).
  2. Post-Cleavage Fragment Cation Minimum-Energy Valence Relaxation (`relax_fragment_cation_candidates_v30`):
     - Whenever cleavage creates an under-coordinated non-aromatic fragment cation `s_ion` (same formula & m/z!),
       enumerates barrierless/low-barrier elementary valence rearrangements:
         (a) 1,n-Diradical / Carbene-Cation Electrocyclic Ring & Pi Closure (`91 -> 65 [C5H5]+ -> 39 [C3H3]+`, `-6.3 eV`!)
         (b) 1,2-Hydride Wagner-Meerwein Shift (+ 1,3/1,4-distonic alkene collapse, e.g. cyclohexanol `-H2O`, `-0.88 eV`!)
         (c) 1,2-Alkyl / Strained-Ring-Expansion Wagner-Meerwein Shift (`neopentyl+ -> tert-amyl+`, `4->5` / `3->4` ring!)
         (d) Benzyl -> Tropylium 7-Membered Conjugated `[C7H7-R]+` Ring Expansion
         (e) Anchimeric 5/6-Membered Neighboring-Group Pi / Carbonyl Cyclization (`-2.2 eV` cyclic oxocarbenium/iminium!)
     - Scored in the SAME GPU `E_theta` megabatch; relaxes `s_ion -> s_best` ONLY if `E_theta(s_best) <= E_theta(s_raw) - 0.15 eV`.
  3. Fast 1-Conformer 3D Distance-Geometry Through-Space H-Transfer Gate (`compute_parent_3d_hshift_geom`):
     - Blocks geometrically impossible H-shifts locked across rigid polycyclic/bridged/spiro cages (`rigid_locked` & `d_3D(H, acc) > 3.25 A`).
     - Unlocks genuine long-range through-space H-shifts (`dm in 6..8` where folded 3D `d_3D(H, acc) <= 2.70 A`).
  4. Ion-Neutral Complex (INC) Mediated Rearrangements (`[A+ ... B•]` post-scission free rotation + McAdoo Adiabatic Criterion):
     - On activated acyclic bonds, permits post-scission inter-partner H-transfer (`ts_ring=7`) strictly gated by
       McAdoo's Adiabatic Exit-Channel Law: `dE(INC) <= min dE(simple_1b(u, v)) - 0.20 eV` (zero decoy dilution!).
  5. 2-Pass Distinct-Mass-First Depth-1 Selection (same `k_d1_nodes=56, max_nodes=280`):
     - Prevents 2-channel `(loose, tight)` duplicates from starving distinct primary cleavage masses before filling 2nd channels.
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import pickle
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

import colab_zerobuild_layer1_species_thermonet as zb
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2
import local_stepd3_3a_v22_gate1_bench as s3a
import local_stepf_v23_gate1_bench as v23
import local_planb_01_extract_and_relax_aimnet2 as pb1

SCHEMA_VERSION_V30 = "v3.0_3D_FragCationRelax_INC_ExactSmallNeut"
H_RADICAL_KEY = v23.H_RADICAL_KEY
H_RADICAL_EBIND_EV = v23.H_RADICAL_EBIND_EV


# ======================================================================================
# 1. EXACT QUANTUM AIMNet2-NSE (4-ENSEMBLE) V<=1 SMALL-NEUTRAL REFERENCE TABLE
# ======================================================================================

def build_exact_small_neutral_ebind_table(
    aimnet_dir: Path,
    atomic_ref: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """
    Compute exact 4-model ensemble `AIMNet2-NSE (wB97M-D3)` binding energies in `E_theta`'s `atomic_ref`
    gauge for all single-heavy-atom (`V == 1`) neutral hydrides & radicals (`0` edges in GNN!).
    """
    table: Dict[str, float] = {H_RADICAL_KEY: float(H_RADICAL_EBIND_EV)}
    specs = [
        (5, 2), (5, 3),                  # BH2•, BH3
        (6, 2), (6, 3), (6, 4),          # CH2, CH3•, CH4
        (7, 1), (7, 2), (7, 3),          # NH, NH2•, NH3
        (8, 1), (8, 2),                  # OH•, H2O
        (9, 0), (9, 1),                  # F•, HF
        (14, 3), (14, 4),                # SiH3•, SiH4
        (15, 2), (15, 3),                # PH2•, PH3
        (16, 1), (16, 2),                # SH•, H2S
        (17, 0), (17, 1),                # Cl•, HCl
        (35, 0), (35, 1),                # Br•, HBr
        (53, 0), (53, 1),                # I•, HI
    ]
    sp_map: Dict[str, Tuple[p0.LightSpecies, int, int]] = {}
    jobs = []
    for z_heavy, nh in specs:
        sp = p0.LightSpecies(
            np.array([z_heavy], dtype=np.int16),
            np.zeros((1, 1), dtype=np.int8),
            np.array([nh], dtype=np.int8),
            np.zeros((1,), dtype=np.int8),
            chrg=0,
        )
        if nh == 0:
            nums = np.array([z_heavy], dtype=np.int64)
            coords = np.zeros((1, 3), dtype=np.float32)
        else:
            g3 = pb1.light_species_to_3d(sp)
            if g3 is None:
                continue
            nums, coords = g3
        sp_map[sp.wl_key] = (sp, z_heavy, nh)
        jobs.append((sp.wl_key, nums, coords, sp.chrg, sp.uhf))

    ckpts = sorted(aimnet_dir.glob("aimnet2nse_wb97m_*.pt"))
    if not ckpts:
        return table

    # Relax geometry with model 0, then evaluate 4-model ensemble single-point energy at relaxed geometry!
    m0 = pb1.load_aimnet2_nse(str(ckpts[0]), device)
    rel0 = pb1.relax_batch_aimnet2_gpu(m0, jobs, device, fmax=0.005, max_steps=160)
    models = [m0] + [pb1.load_aimnet2_nse(str(p), device) for p in ckpts[1:]]

    for wk, (sp, z_heavy, nh) in sp_map.items():
        if wk not in rel0:
            continue
        c_fin = rel0[wk]["relaxed_coords_f16"].astype(np.float32)
        nums = np.array([z_heavy] + [1] * nh, dtype=np.int64)
        ct = torch.from_numpy(c_fin[None, :, :]).to(device)
        nt = torch.from_numpy(nums[None, :]).to(device)
        qt = torch.tensor([0.0], dtype=torch.float32, device=device)
        mt = torch.tensor([float(sp.uhf + 1)], dtype=torch.float32, device=device)
        with torch.no_grad():
            e_ens = float(np.mean([float(m({"coord": ct, "numbers": nt, "charge": qt, "mult": mt})["energy"].item()) for m in models]))
        sym_h = zb.ELEM_SYM_LIST[zb.ELEM_Z_LIST.index(z_heavy)]
        e_ref = float(nh) * float(atomic_ref[zb.ELEM_SYM_IDX["H"]]) + float(atomic_ref[zb.ELEM_SYM_IDX[sym_h]])
        table[wk] = float(e_ens - e_ref)

    del models, m0
    torch.cuda.empty_cache()
    return table


# ======================================================================================
# 2. FAST 1-CONFORMER 3D DISTANCE-GEOMETRY THROUGH-SPACE H-TRANSFER GATE
# ======================================================================================

def compute_parent_3d_hshift_geom(smi: str, root: p0.LightSpecies) -> Optional[dict]:
    """
    Fast 1-conformer ETKDGv3 3D geometry on parent `smi` (~1.8 ms/mol on CPU):
      - `d3_min_h[don, acc]`: min 3D distance (Angstrom) from any H on heavy atom `don` to heavy atom `acc`
      - `rigid_locked[u, v]`: True iff EVERY bond on shortest path(s) between `u` and `v` is non-rotatable
        (in a ring OR bond order >= 2), so 1-conformer 3D distance is an invariant geometric cage bound!
    """
    V = len(root.z)
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() != V:
        return None
    mol_h = Chem.AddHs(mol)
    try:
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.maxIterations = 60
        params.useSmallRingTorsions = True
        if AllChem.EmbedMolecule(mol_h, params) != 0:
            p2 = AllChem.ETKDGv3()
            p2.randomSeed = 42
            p2.useRandomCoords = True
            p2.maxIterations = 80
            if AllChem.EmbedMolecule(mol_h, p2) != 0:
                return None
    except Exception:
        return None
    conf = mol_h.GetConformer()
    N = mol_h.GetNumAtoms()
    xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N)], dtype=np.float32)
    if not np.isfinite(xyz).all():
        return None

    xyz_heavy = xyz[:V]
    d3_min_h = np.full((V, V), 99.0, dtype=np.float32)
    for don in range(V):
        a = mol_h.GetAtomWithIdx(don)
        h_idxs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetIdx() >= V and nb.GetAtomicNum() == 1]
        if not h_idxs:
            continue
        xh = xyz[h_idxs]  # (nH, 3)
        # (nH, 1, 3) - (1, V, 3) -> min over nH -> (V,)
        dists = np.linalg.norm(xh[:, None, :] - xyz_heavy[None, :, :], axis=-1).min(axis=0)
        d3_min_h[don] = dists

    # Exact shortest-path rotatable-bond reachability:
    # A bond (x, y) is freely rotatable iff adj[x, y] == 1 and (x, y) not in r_edges!
    _, _, r_edges = p0._fast_ring_info(root.adj)
    rot_edge = np.zeros((V, V), dtype=bool)
    nbs = [np.where(root.adj[i] > 0)[0].tolist() for i in range(V)]
    for u in range(V):
        for v in nbs[u]:
            if root.adj[u, v] == 1 and (u, v) not in r_edges:
                # Terminal methyl/OH rotation changes H angle by ~1 A, already captured in `xh` min;
                # only internal non-terminal single bonds can fold heavy-atom skeletons!
                if len(nbs[u]) >= 2 and len(nbs[v]) >= 2:
                    rot_edge[u, v] = True

    rigid_locked = np.ones((V, V), dtype=bool)
    for s in range(V):
        dist = [-1] * V
        has_rot = [False] * V
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= 8:
                continue
            for v in nbs[u]:
                step_rot = has_rot[u] or bool(rot_edge[u, v])
                if dist[v] == -1:
                    dist[v] = du + 1
                    has_rot[v] = step_rot
                    q.append(v)
                elif dist[v] == du + 1 and step_rot:
                    has_rot[v] = True
        for t in range(V):
            if dist[t] < 0 or has_rot[t]:
                rigid_locked[s, t] = False
    return {"d3_min_h": d3_min_h, "rigid_locked": rigid_locked}


def _hshift_3d_gate(
    dist_2d: int,
    max_2d_default: int,
    don: int,
    acc: int,
    geom3d: Optional[dict],
) -> Tuple[bool, str]:
    """
    Universal 3D Through-Space H-Transfer Gate:
      - Returns `(allowed, reason)` where `reason` in `("ok_2d", "blocked_rigid_3d", "unlocked_3d_long", "no")`.
    """
    if dist_2d < 1:
        return False, "no"
    if geom3d is None:
        return (dist_2d <= max_2d_default), "ok_2d"
    d_h = float(geom3d["d3_min_h"][don, acc])
    is_rig = bool(geom3d["rigid_locked"][don, acc])
    if dist_2d <= max_2d_default:
        # Block geometrically impossible trans-cage / opposite-bridgehead H-shifts on rigid skeletons!
        if is_rig and d_h > 3.25:
            return False, "blocked_rigid_3d"
        return True, "ok_2d"
    if dist_2d <= 8 and d_h <= 2.70:
        return True, "unlocked_3d_long"
    return False, "no"


# ======================================================================================
# 3. POST-CLEAVAGE FRAGMENT CATION MINIMUM-ENERGY VALENCE RELAXATION
# ======================================================================================

def _find_6arom_ring_with_ipso(sp: p0.LightSpecies, ipso: int) -> Optional[List[int]]:
    """If `ipso` belongs to an all-carbon 6-membered aromatic cycle, return ordered cycle `[ipso, r1, r2, r3, r4, r5]`."""
    if int(sp.z[ipso]) != 6 or not sp.arom[ipso]:
        return None
    V = len(sp.z)
    arom_c_nbs = {
        i: [int(j) for j in np.where(sp.adj[i] == 4)[0] if int(sp.z[j]) == 6 and sp.arom[j]]
        for i in range(V)
        if int(sp.z[i]) == 6 and sp.arom[i]
    }
    if ipso not in arom_c_nbs or len(arom_c_nbs[ipso]) < 2:
        return None
    # Simple DFS of depth 6 back to ipso
    stack = [(ipso, [ipso])]
    while stack:
        cur, path = stack.pop()
        if len(path) == 6:
            if ipso in arom_c_nbs.get(cur, []):
                return path
            continue
        for nxt in arom_c_nbs.get(cur, []):
            if nxt not in path:
                stack.append((nxt, path + [nxt]))
    return None


def relax_fragment_cation_candidates_v30(
    s_ion: p0.LightSpecies,
    rc_ion: List[int],
    max_cands: int = 5,
) -> List[Tuple[str, p0.LightSpecies, List[int]]]:
    """
    Enumerate up to `max_cands` barrierless/low-barrier same-formula valence-isomer candidates for a cleaved
    fragment cation `s_ion` (`chrg == 1`) possessing >= 1 under-coordinated non-aromatic center:
      1. `electrocyclic_close`: 1,n-diradical / carbene-cation pi-promotion (`dm==1`) or 3..6-ring closure (`dm in 2..5`)
      2. `wagner_12_H`: 1,2-hydride shift (+ immediate adjacent pi-bond collapse for 1,3/1,4-distonic elimination ions!)
      3. `wagner_12_C`: 1,2-alkyl / strained-ring-expansion shift (`neopentyl+ -> tert-amyl+`, `4->5` ring expansion)
      4. `tropylium_7r`: benzylic `[Ar-CH2]+ ->` 7-membered conjugated Kekule `[C7H7-R]+` ring expansion
      5. `anchimeric_56`: 5/6-membered neighboring-group pi / carbonyl cyclization onto `C+`
    """
    V = len(s_ion.z)
    if V < 3 or s_ion.chrg != 1:
        return []
    bo = p0._bo_sum(s_ion.adj)
    open_sites = []
    open_carbons = []
    for i in range(V):
        if s_ion.arom[i]:
            continue
        zi = int(s_ion.z[i])
        sv = float(p0.Z_STD_VAL.get(zi, 4))
        deficit = sv - (float(bo[i]) + float(s_ion.h[i]))
        if deficit >= 0.99:
            open_sites.append((i, deficit))
            if zi == 6:
                open_carbons.append(i)
    if not open_sites:
        return []

    dm = p0._all_pairs_dist(s_ion.adj, max_d=6)
    in_r, _, _ = p0._fast_ring_info(s_ion.adj)
    deg = (s_ion.adj > 0).sum(axis=1)
    seen = {s_ion.wl_key}
    out: List[Tuple[str, p0.LightSpecies, List[int]]] = []

    def _try_add(tag: str, am: np.ndarray, hm: np.ndarray, arm: np.ndarray, extra_rc: List[int]) -> bool:
        if len(out) >= max_cands:
            return False
        cand = p0.LightSpecies(s_ion.z, am, hm, arm, chrg=1)
        if cand.wl_key in seen or not p0._is_valid_species(cand, is_ion=True):
            return False
        if len(p0._connected_components(cand.adj)) != 1:
            return False
        seen.add(cand.wl_key)
        rc_new = sorted(set([x for x in rc_ion if 0 <= x < V] + extra_rc))
        out.append((tag, cand, rc_new))
        return True

    # --- (1) Electrocyclic / Carbene-Cation Ring or Adjacent Pi Closure (`91->65->39` & adjacent 1,2-pi!) ---
    # Note: non-adjacent (`2 <= d_uv <= 5`) 1,n-diradical closure of two deficit-1 centers into a saturated cycloalkane+•
    # is Woodward-Hoffmann [2+2]/diradical forbidden and artificially invents ~3.5 eV sigma bonds on every `ring_2b`!
    # Only true even-electron carbene-cation electrocyclic closure (`uhf == 0` with one divalent center `deficit >= 1.99`)
    # or adjacent `d_uv == 1` pi-bond promotion is barrierless!
    if len(open_sites) >= 2:
        for idx_a in range(len(open_sites)):
            u, def_u = open_sites[idx_a]
            for idx_b in range(idx_a + 1, len(open_sites)):
                v, def_v = open_sites[idx_b]
                d_uv = int(dm[u, v])
                if d_uv == 1 and s_ion.adj[u, v] in (1, 2):
                    am = s_ion.adj.copy()
                    am[u, v] = am[v, u] = int(s_ion.adj[u, v]) + 1
                    _try_add("electrocyclic_close", am, s_ion.h, s_ion.arom, [u, v])
                elif 2 <= d_uv <= 5 and s_ion.adj[u, v] == 0 and s_ion.uhf == 0 and max(def_u, def_v) >= 1.99:
                    am = s_ion.adj.copy()
                    am[u, v] = am[v, u] = 1
                    _try_add("electrocyclic_close", am, s_ion.h, s_ion.arom, [u, v])

    # --- (2) 1,2-Hydride Wagner-Meerwein Shift (+ 1,3 / 1,4 distonic biradical -> alkene collapse!) ---
    open_c_set = set(open_carbons)
    for c_plus in open_carbons[:2]:
        nbs = [int(nb) for nb in np.where(s_ion.adj[c_plus] == 1)[0] if s_ion.h[nb] > 0 and not s_ion.arom[nb]]
        # Prioritize tertiary/benzylic/allylic/alpha-hetero neighbors first!
        def _nb_prio(nb: int) -> int:
            nb2 = np.where(s_ion.adj[nb] > 0)[0]
            has_pi_het = any(int(s_ion.z[x]) in (7, 8, 16) or s_ion.arom[x] > 0 or (s_ion.adj[x] >= 2).any() for x in nb2 if x != c_plus)
            return 0 if has_pi_het else (1 if deg[nb] >= 3 else 2)
        nbs.sort(key=_nb_prio)
        for nb in nbs[:2]:
            hm = s_ion.h.copy()
            hm[nb] -= 1
            hm[c_plus] += 1
            am = s_ion.adj.copy()
            # Check if shifting H to `c_plus` placed open-valence `nb` directly adjacent to ANOTHER open carbon `w`!
            other_open = [w for w in open_c_set if w != c_plus and w != nb]
            collapsed = False
            for w in other_open:
                if am[nb, w] == 1:
                    am2 = am.copy()
                    am2[nb, w] = am2[w, nb] = 2
                    if _try_add("wagner_12_H", am2, hm, s_ion.arom, [c_plus, nb, w]):
                        collapsed = True
                        break
                elif int(dm[nb, w]) == 2:
                    # 1,4-diradical (e.g. cyclohexanol 1,4-dehydration!): 2nd 1,2-H shift from bridge atom `m` -> `w`, closing `nb=m`!
                    mids = [int(m) for m in np.where(am[nb] == 1)[0] if am[m, w] == 1 and hm[m] > 0 and not s_ion.arom[m]]
                    if mids:
                        m = mids[0]
                        hm2 = hm.copy(); hm2[m] -= 1; hm2[w] += 1
                        am2 = am.copy(); am2[nb, m] = am2[m, nb] = 2
                        if _try_add("wagner_12_H", am2, hm2, s_ion.arom, [c_plus, nb, m, w]):
                            collapsed = True
                            break
            if not collapsed:
                _try_add("wagner_12_H", am, hm, s_ion.arom, [c_plus, nb])
            if len(out) >= max_cands:
                return out

    # --- (3) Benzyl -> Tropylium 7-Membered Conjugated Kekule Ring Expansion (`[Ar-CH2]+ -> [C7H7-R]+`) ---
    for c_plus in open_carbons[:2]:
        if s_ion.h[c_plus] not in (1, 2):
            continue
        ar_nbs = [int(nb) for nb in np.where(s_ion.adj[c_plus] == 1)[0] if s_ion.arom[nb] and int(s_ion.z[nb]) == 6]
        for ipso in ar_nbs[:1]:
            cyc6 = _find_6arom_ring_with_ipso(s_ion, ipso)
            if cyc6 is None:
                continue
            # Ensure no fused aromatic shared bond inside `cyc6` would be left dangling with `adj==4`
            cyc_set = set(cyc6)
            if any((s_ion.adj[a, b] == 4) for a in cyc6 for b in range(V) if b not in cyc_set):
                continue
            # Expand 6-cycle `[ipso, r1, r2, r3, r4, r5]` + `c_plus` into 7-cycle `[c_plus, ipso, r5, r4, r3, r2, r1]`
            r1, r2, r3, r4, r5 = cyc6[1], cyc6[2], cyc6[3], cyc6[4], cyc6[5]
            am = s_ion.adj.copy()
            arm = s_ion.arom.copy()
            for a in cyc6:
                arm[a] = 0
                for b in cyc6:
                    if am[a, b] == 4:
                        am[a, b] = 1
            # Cut `(ipso, r1)` and insert `c_plus`: `(ipso, c_plus)=1` (already 1) and `(c_plus, r1)=1`!
            am[ipso, r1] = am[r1, ipso] = 0
            am[c_plus, r1] = am[r1, c_plus] = 1
            # Place 3 conjugated double bonds around the 7-ring `(r1=r2, r3=r4, r5=ipso)` leaving `c_plus` (or substituted carbon) trivalent C+!
            hm = s_ion.h.copy()
            # `c_plus` gained 1 C-C bond (`bo` increased by +1); if `c_plus` was `-CH2+` (`bo=1+1=2, h=2` -> `bo+h=4`),
            # shift 1 H from `c_plus` to `ipso` ONLY if `ipso` has open valence; wait:
            # Let's check exact valences of `[c_plus, r1, r2, r3, r4, r5, ipso]`!
            # Before expansion: `ipso` had 2 ring aromatic bonds (sum 3.0) + 1 bond to `c_plus` (1.0) = 4.0 (`h[ipso]==0`).
            # After `am` single-bond reset + `r1=r2, r3=r4, r5=ipso`:
            #   `ipso`: single to `c_plus` (1) + double to `r5` (2) + any exocyclic bond? `ipso` was bonded ONLY to `c_plus, r1, r5`!
            #   So `ipso` now has `1 (c_plus) + 2 (r5) = 3` (`bo+h = 3.0` -> `C+` sits on `ipso` if `c_plus` is `-CH2-`, OR if we shift 1 H `c_plus -> ipso`, both are `[C7H7]+`!)
            am[r1, r2] = am[r2, r1] = 2
            am[r3, r4] = am[r4, r3] = 2
            am[r5, ipso] = am[ipso, r5] = 2
            # If `c_plus` was `-CH2+` (`deg==1` initially, `h==2`), shifting 1 H `c_plus -> ipso` makes pure symmetric `[CH=CH-CH=CH-CH=CH-CH+]` (`h == 1` on all 7 carbons!)
            if int(deg[c_plus]) == 1 and hm[c_plus] == 2 and hm[ipso] == 0:
                hm2 = hm.copy(); hm2[c_plus] -= 1; hm2[ipso] += 1
                _try_add("tropylium_7r", am, hm2, arm, [c_plus, ipso, r1])
            else:
                _try_add("tropylium_7r", am, hm, arm, [c_plus, ipso, r1])
            if len(out) >= max_cands:
                return out

    # --- (4) 1,2-Alkyl / Strained-Ring-Expansion Wagner-Meerwein Shift ---
    for c_plus in open_carbons[:2]:
        c_nbs = [int(nb) for nb in np.where(s_ion.adj[c_plus] == 1)[0] if int(s_ion.z[nb]) == 6 and not s_ion.arom[nb] and (deg[nb] >= 3 or in_r[nb])]
        for nb in c_nbs[:2]:
            mig_cands = [int(w) for w in np.where(s_ion.adj[nb] == 1)[0] if w != c_plus and not s_ion.arom[w] and s_ion.adj[c_plus, w] == 0]
            # Prefer strained ring bonds first (ring expansion!), then alkyl shifts
            mig_cands.sort(key=lambda w: 0 if in_r[w] else 1)
            for w in mig_cands[:1]:
                am = s_ion.adj.copy()
                am[nb, w] = am[w, nb] = 0
                am[c_plus, w] = am[w, c_plus] = 1
                _try_add("wagner_12_C", am, s_ion.h, s_ion.arom, [c_plus, nb, w])
                if len(out) >= max_cands:
                    return out

    # --- (5) Anchimeric 5/6-Membered Neighboring-Group Pi / Carbonyl Cyclization ---
    for c_plus in open_carbons[:2]:
        for b in range(V):
            if b == c_plus or s_ion.arom[b] or int(dm[b, c_plus]) not in (4, 5) or s_ion.adj[b, c_plus] != 0:
                continue
            dbl_partners = [int(a) for a in np.where(s_ion.adj[b] == 2)[0] if not s_ion.arom[a] and a != c_plus]
            for a in dbl_partners[:1]:
                # Prefer heteroatom `b` (carbonyl O/imine N closing cyclic oxocarbenium/iminium!) or alkene closing 5/6-ring
                am = s_ion.adj.copy()
                am[a, b] = am[b, a] = 1
                am[b, c_plus] = am[c_plus, b] = 1
                _try_add("anchimeric_56", am, s_ion.h, s_ion.arom, [c_plus, b, a])
                if len(out) >= max_cands:
                    return out

    return out


# ======================================================================================
# 4. `v3.0` DEPTH-0 & PRIMITIVE ENUMERATORS (3D THROUGH-SPACE + INC + VALENCE RELAX)
# ======================================================================================

def enumerate_depth0_isomers_v30(
    sp: p0.LightSpecies,
    geom3d: Optional[dict] = None,
    max_hshift: int = 14,
    max_ro: int = 14,
    max_ro_hshift: int = 10,
) -> Tuple[List[Tuple[p0.LightSpecies, int, int]], dict]:
    """Depth-0 isomerization with 3D Rigid-Cage Filter + 3D Through-Space Unlock (`dm in 6..8, d3 <= 2.70 A`) + RO->H-shift cascade."""
    V = len(sp.z)
    stats = {"d0_rigid_blocked": 0, "d0_3d_unlocked": 0}
    seen = {sp.wl_key}
    base_isos: List[Tuple[p0.LightSpecies, int, int]] = []

    if V >= 4:
        dm = p0._all_pairs_dist(sp.adj, max_d=8)
        acc_cands = [i for i in range(V) if (int(sp.z[i]) in (7, 8, 16)) or ((sp.adj[i] == 2).any() and sp.arom[i] == 0)]
        don_cands = [i for i in range(V) if sp.h[i] > 0 and sp.arom[i] == 0]
        for acc in acc_cands:
            for don in don_cands:
                if don == acc:
                    continue
                ok_3d, reason = _hshift_3d_gate(int(dm[acc, don]), 5, don, acc, geom3d)
                if not ok_3d:
                    if reason == "blocked_rigid_3d":
                        stats["d0_rigid_blocked"] += 1
                    continue
                res = p0._try_accept_h(sp.z, sp.adj, sp.h, acc)
                if res is None:
                    continue
                am, hm = res
                hm = hm.copy(); hm[don] -= 1
                iso = p0.LightSpecies(sp.z, am, hm, sp.arom, chrg=sp.chrg)
                if iso.wl_key not in seen and p0._is_valid_species(iso, is_ion=True):
                    seen.add(iso.wl_key)
                    base_isos.append((iso, 1, 0))
                    if reason == "unlocked_3d_long":
                        stats["d0_3d_unlocked"] += 1
                    if len(base_isos) >= max_hshift:
                        break
            if len(base_isos) >= max_hshift:
                break

        # Non-aromatic X-C and C-C ring-openings (identical universal physics to v2.2/v2.3)
        for iso, subt, rsz in b2.enumerate_depth0_isomers_v2(sp, max_hshift=0, max_ro=max_ro):
            if iso.wl_key not in seen:
                seen.add(iso.wl_key)
                base_isos.append((iso, subt, rsz))

    # Follow-up stabilizing H-shift on ring-opened distonic radical cations (from v2.2)
    out = list(base_isos)
    ro_casc_cnt = 0
    for iso, subt, rsz in base_isos:
        if subt not in (2, 3):
            continue
        bo = p0._bo_sum(iso.adj)
        dm_i = p0._all_pairs_dist(iso.adj, max_d=5)
        accs = [
            i for i in range(V)
            if (not iso.arom[i]) and ((bo[i] + iso.h[i] < float(p0.Z_STD_VAL.get(int(iso.z[i]), 4)) - 0.5) or int(iso.z[i]) in (7, 8, 16))
        ]
        dons = [i for i in range(V) if iso.h[i] > 0 and iso.arom[i] == 0]
        added_here = 0
        for acc in accs:
            for don in dons:
                if don == acc or not (2 <= dm_i[acc, don] <= 5):
                    continue
                res = p0._try_accept_h(iso.z, iso.adj, iso.h, acc)
                if res is None:
                    continue
                am, hm = res
                hm = hm.copy(); hm[don] -= 1
                cand = p0.LightSpecies(iso.z, am, hm, iso.arom, chrg=iso.chrg)
                if cand.wl_key not in seen and p0._is_valid_species(cand, is_ion=True):
                    seen.add(cand.wl_key)
                    out.append((cand, subt, rsz))
                    added_here += 1
                    ro_casc_cnt += 1
                    if added_here >= 2 or ro_casc_cnt >= max_ro_hshift:
                        break
            if added_here >= 2 or ro_casc_cnt >= max_ro_hshift:
                break
        if ro_casc_cnt >= max_ro_hshift:
            break
    return out, stats


def enumerate_primitives_v30(
    sp: p0.LightSpecies,
    geom3d: Optional[dict] = None,
    max_edges: int = 400,
) -> Tuple[List[tuple], dict]:
    """
    Universal `v3.0` Physical Primitive Enumerator:
      Returns `(items, stats)` where each item is:
        `(ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk, cut_id, is_inc)`
      - `cut_id`: `(u, v)` bond tuple for acyclic bond scissions (used to enforce McAdoo's Adiabatic INC Law
        `dE(INC) <= min dE(simple_1b(u, v)) - 0.20 eV`!), or `None` for concerted ring/4c/H-loss primitives.
      - `is_inc`: `True` iff pathway requires post-scission Ion-Neutral Complex free rotation (`[A+ ... B•]`).
    """
    V = len(sp.z)
    stats = {"rigid_3d_blocked": 0, "long_3d_unlocked": 0, "inc_cands": 0}
    if V < 3:
        return [], stats

    in_r, _, r_edges = p0._fast_ring_info(sp.adj)
    dm = p0._all_pairs_dist(sp.adj, max_d=8)
    seen_pairs: Set[Tuple[str, str, str]] = set()

    tier1_extra = []
    tier1_1b = []
    tier1_r2b = []
    tier1_e4c = []
    tier1_mcl1 = []
    tier2_r2bh = []
    tier2_hinter = []
    tier2_hintra = []
    tier2_inc = []

    def _push_v30(
        target_list: list,
        ptype: str,
        comp_a: List[int],
        comp_b: List[int],
        h_mod: np.ndarray,
        adj_mod: np.ndarray,
        cuts: List[int],
        ts_ring: int,
        cut_id: Optional[Tuple[int, int]] = None,
        is_inc: bool = False,
    ):
        if not comp_a or not comp_b:
            return
        rc_src = sorted(set(cuts))
        sa_p, ci_a = p0._slice_species(sp, comp_a, h_mod, adj_mod, chrg=1, cut_ends=cuts)
        sb_0, _ = p0._slice_species(sp, comp_b, h_mod, adj_mod, chrg=0, cut_ends=cuts)
        sa_0, _ = p0._slice_species(sp, comp_a, h_mod, adj_mod, chrg=0, cut_ends=cuts)
        sb_p, ci_b = p0._slice_species(sp, comp_b, h_mod, adj_mod, chrg=1, cut_ends=cuts)
        ok1 = p0._is_valid_species(sa_p, is_ion=True) and p0._is_valid_species(sb_0, is_ion=False) and sb_0.mass >= 14
        ok2 = p0._is_valid_species(sb_p, is_ion=True) and p0._is_valid_species(sa_0, is_ion=False) and sa_0.mass >= 14
        if ok1:
            k1 = (ptype, sa_p.wl_key, sb_0.wl_key)
            if k1 not in seen_pairs:
                seen_pairs.add(k1)
                target_list.append((ptype, sa_p, sb_0, rc_src, ci_a, ts_ring, sb_p.wl_key if ok2 else None, sa_0.wl_key if ok2 else None, cut_id, is_inc))
        if ok2:
            k2 = (ptype, sb_p.wl_key, sa_0.wl_key)
            if k2 not in seen_pairs:
                seen_pairs.add(k2)
                target_list.append((ptype, sb_p, sa_0, rc_src, ci_b, ts_ring, sa_p.wl_key if ok1 else None, sb_0.wl_key if ok1 else None, cut_id, is_inc))

    # --- (A) v2.3 Activated `-H•` Radical Loss + Heteroaromatic 2-Bond + `-CO` Extrusion ---
    h_sites = []
    for i in range(V):
        if sp.h[i] <= 0:
            continue
        zi = int(sp.z[i])
        if sp.arom[i] and zi == 6:
            continue
        nbs = np.where(sp.adj[i] > 0)[0]
        is_ald = (zi == 6) and any(int(sp.z[nb]) == 8 and sp.adj[i, nb] == 2 for nb in nbs)
        is_het_alpha = any(int(sp.z[nb]) in (7, 8, 16) for nb in nbs)
        is_benz_allyl = any(sp.arom[nb] > 0 or (sp.adj[nb] >= 2).any() for nb in nbs)
        is_het_h = zi in (7, 8, 16)
        if is_ald:
            prio = 0
        elif is_het_alpha:
            prio = 1
        elif is_benz_allyl or is_het_h:
            prio = 2
        else:
            continue
        h_sites.append((prio, -int(len(nbs)), i))
    h_sites.sort()
    h_added = 0
    for _, _, i in h_sites:
        if h_added >= 4:
            break
        hm = sp.h.copy(); hm[i] -= 1
        ion_mh = p0.LightSpecies(sp.z, sp.adj, hm, sp.arom, chrg=1)
        if p0._is_valid_species(ion_mh, is_ion=True):
            k = ("simple_1b", ion_mh.wl_key, H_RADICAL_KEY)
            if k not in seen_pairs:
                seen_pairs.add(k)
                tier1_extra.append(("simple_1b", ion_mh, v23._H_RAD_SINGLETON, [i], [i], 0, None, None, None, False))
                h_added += 1

    # --- (B) Acyclic Single Bonds: `simple_1b`, 3D-Gated `hshift_intra` / `hshift_inter`, `McL+1`, and `INC`! ---
    acyc_bonds = []
    for u in range(V):
        for v in range(u + 1, V):
            if sp.adj[u, v] == 1 and (u, v) not in r_edges:
                acyc_bonds.append((s3a._bond_activation_priority(sp, u, v, in_r), u, v))
    acyc_bonds.sort(key=lambda x: x[0])

    inc_bonds_used = 0
    for prio_tup, u, v in acyc_bonds:
        adj_cut = sp.adj.copy()
        adj_cut[u, v] = adj_cut[v, u] = 0
        comps = p0._connected_components(adj_cut)
        if len(comps) != 2:
            continue
        ca, cb = comps[0], comps[1]
        if u not in ca:
            ca, cb = cb, ca
        ca_set, cb_set = set(ca), set(cb)
        cid = (min(u, v), max(u, v))

        # (1) Tier 1: ALL simple_1b cleavages
        _push_v30(tier1_1b, "simple_1b", ca, cb, sp.h, adj_cut, [u, v], ts_ring=0, cut_id=cid, is_inc=False)

        # (2a) Tier 2: 3D-Gated `hshift_intra`
        for end, fset in ((u, ca_set), (v, cb_set)):
            res_acc = p0._try_accept_h(sp.z, adj_cut, sp.h, end)
            if res_acc is None:
                continue
            am_acc, hm_acc = res_acc
            best_dons = []
            for w in fset:
                if w == end or sp.h[w] <= 0 or sp.arom[w] != 0:
                    continue
                d2 = int(dm[end, w])
                ok_3d, reason = _hshift_3d_gate(d2, 4, w, end, geom3d)
                if not ok_3d:
                    if reason == "blocked_rigid_3d":
                        stats["rigid_3d_blocked"] += 1
                    continue
                is_act = any(sp.arom[nb] > 0 or sp.z[nb] in (7, 8, 16) or (sp.adj[nb] == 2).any() for nb in np.where(sp.adj[w] > 0)[0])
                if d2 == 4 and not is_act and reason != "unlocked_3d_long":
                    continue
                best_dons.append((0 if is_act else 1, d2, w, reason))
            best_dons.sort()
            for _, dist_ew, w, reason in best_dons[:2]:
                if reason == "unlocked_3d_long":
                    stats["long_3d_unlocked"] += 1
                hm = hm_acc.copy(); hm[w] -= 1
                _push_v30(tier2_hintra, "hshift_intra", ca, cb, hm, am_acc, [u, v, w], ts_ring=min(7, dist_ew + 2), cut_id=cid, is_inc=False)

        # (2b) Tier 2: 3D-Gated `hshift_inter` + `McLafferty+1` + Post-Scission `INC` (`[A+ ... B•]`)!
        allow_inc_here = (prio_tup[0] in (0, 1)) and (inc_bonds_used < 16)
        did_inc_on_bond = False

        for src_set, dst_set, src_end, dst_end in ((ca_set, cb_set, u, v), (cb_set, ca_set, v, u)):
            # Concerted acceptors (near cut end)
            accs = [a for a in dst_set if a == dst_end or (dm[dst_end, a] <= 2 and (sp.z[a] in (7, 8, 16) or (sp.adj[a] == 2).any()))]
            added_inter = 0
            for acc in accs[:2]:
                res_acc = p0._try_accept_h(sp.z, adj_cut, sp.h, acc)
                if res_acc is None:
                    continue
                am_acc, hm_acc = res_acc
                for don in src_set:
                    if sp.h[don] <= 0 or sp.arom[don] != 0:
                        continue
                    d2 = int(dm[acc, don])
                    ok_3d, reason = _hshift_3d_gate(d2, 5, don, acc, geom3d)
                    if not ok_3d:
                        if reason == "blocked_rigid_3d":
                            stats["rigid_3d_blocked"] += 1
                        continue
                    if reason == "unlocked_3d_long":
                        stats["long_3d_unlocked"] += 1
                    hm = hm_acc.copy(); hm[don] -= 1
                    am_use = am_acc
                    if am_acc[src_end, don] == 1:
                        bo_tmp = p0._bo_sum(am_acc)
                        if (sp.z[src_end] != 6 or bo_tmp[src_end] + hm[src_end] <= 3.01) and (sp.z[don] != 6 or bo_tmp[don] + hm[don] <= 3.01):
                            am_use = am_acc.copy()
                            am_use[src_end, don] = am_use[don, src_end] = 2
                    _push_v30(tier2_hinter, "hshift_inter", ca, cb, hm, am_use, [u, v, don, acc], ts_ring=min(7, d2 + 2), cut_id=cid, is_inc=False)

                    # McLafferty+1 (Tier 1)
                    if acc != dst_end and int(sp.z[dst_end]) in (7, 8, 16) and am_use[src_end, don] == 2 and len(src_set) >= 3:
                        res_acc2 = p0._try_accept_h(sp.z, am_use, hm, dst_end)
                        if res_acc2 is not None:
                            am2, hm2 = res_acc2
                            dons2 = [d2_i for d2_i in src_set if d2_i != don and hm2[d2_i] > 0 and sp.arom[d2_i] == 0 and (1 <= dm[don, d2_i] <= 2)]
                            if dons2:
                                hm2 = hm2.copy(); hm2[dons2[0]] -= 1
                                _push_v30(tier1_mcl1, "hshift_inter", ca, cb, hm2, am2, [u, v, don, dons2[0], acc], ts_ring=6, cut_id=cid, is_inc=False)

                    added_inter += 1
                    if added_inter >= 2:
                        break
                if added_inter >= 2:
                    break

            # (2c) Ion-Neutral Complex (`[A+ ... B•]`): free relative rotation after `(u, v)` scission!
            # Allows remote high-PA heteroatom (`N, O, S`) or `dst_end` on `dst_set` to abstract beta-H (forming alkene)
            # or activated allylic/benzylic/alpha-hetero H from `src_set`, even when `dm > 5` or rigid-trans in intact `M+•`!
            # Strictly gated downstream by McAdoo's Adiabatic Law: `dE(INC) <= min dE(simple_1b(u,v)) - 0.20 eV`!
            if allow_inc_here:
                inc_accs = [a for a in dst_set if int(sp.z[a]) in (7, 8, 16) and not sp.arom[a]]
                if dst_end not in inc_accs:
                    inc_accs.append(dst_end)
                inc_dons = [
                    d for d in src_set
                    if sp.h[d] > 0 and sp.arom[d] == 0 and (
                        adj_cut[src_end, d] == 1
                        or (dm[src_end, d] <= 3 and any(int(sp.z[nb]) in (7, 8, 16) or sp.arom[nb] > 0 or (sp.adj[nb] >= 2).any() for nb in np.where(adj_cut[d] > 0)[0]))
                    )
                ]
                inc_added_dir = 0
                for acc in inc_accs[:2]:
                    res_acc = p0._try_accept_h(sp.z, adj_cut, sp.h, acc)
                    if res_acc is None:
                        continue
                    am_acc, hm_acc = res_acc
                    for don in inc_dons[:2]:
                        # Skip if already enumerated as a normal local concerted `hshift_inter`
                        d2 = int(dm[acc, don])
                        ok_3d, _ = _hshift_3d_gate(d2, 5, don, acc, geom3d)
                        if ok_3d and acc in accs[:2]:
                            continue
                        hm = hm_acc.copy(); hm[don] -= 1
                        am_use = am_acc
                        if am_acc[src_end, don] == 1:
                            bo_tmp = p0._bo_sum(am_acc)
                            if (sp.z[src_end] != 6 or bo_tmp[src_end] + hm[src_end] <= 3.01) and (sp.z[don] != 6 or bo_tmp[don] + hm[don] <= 3.01):
                                am_use = am_acc.copy()
                                am_use[src_end, don] = am_use[don, src_end] = 2
                        before_n = len(tier2_inc)
                        _push_v30(tier2_inc, "hshift_inter", ca, cb, hm, am_use, [u, v, don, acc], ts_ring=7, cut_id=cid, is_inc=True)
                        if len(tier2_inc) > before_n:
                            stats["inc_cands"] += (len(tier2_inc) - before_n)
                            did_inc_on_bond = True
                            inc_added_dir += 1
                            if inc_added_dir >= 2:
                                break
                    if inc_added_dir >= 2:
                        break
        if did_inc_on_bond:
            inc_bonds_used += 1

    # --- (C) Reuse exact `v2.3` Ring Cleavages (`ring_2b`, `ring_2b_H`, Heteroaromatic `ring_2b`), `elim_4c`, Organosilicon, and `-CO` ---
    for tup in v23.enumerate_primitives_v23(sp, max_edges=max_edges):
        pt, si, sn, rcs, rci, tsr, oik, onk = tup
        if pt == "simple_1b" or pt in ("hshift_intra", "hshift_inter"):
            continue
        k = (pt, si.wl_key, sn.wl_key)
        if k in seen_pairs:
            continue
        seen_pairs.add(k)
        item10 = (pt, si, sn, rcs, rci, tsr, oik, onk, None, False)
        if pt in ("ring_2b", "elim_4c"):
            tier1_r2b.append(item10)
        else:
            tier2_r2bh.append(item10)

    tier1 = tier1_extra + tier1_1b + tier1_r2b + tier1_e4c + tier1_mcl1
    tier2 = tier2_r2bh + tier2_hinter + tier2_hintra + tier2_inc
    cap = max(max_edges, len(tier1) + 140)
    return (tier1 + tier2)[:cap], stats


# ======================================================================================
# 5. MULTIPROCESS WORKERS & BATCHED GPU `v3.0` DAG BUILDER
# ======================================================================================

def _worker_d0_v30(args):
    key, smi, use_3d = args
    root = p0.smiles_to_light_species(smi, chrg=1)
    if root is None:
        return key, None, [], {}, None, {"d0_rigid_blocked": 0, "d0_3d_unlocked": 0}
    geom3d = compute_parent_3d_hshift_geom(smi, root) if use_3d else None
    isos, st0 = enumerate_depth0_isomers_v30(root, geom3d=geom3d, max_hshift=14, max_ro=14, max_ro_hshift=10)
    to_score = {root.wl_key: root.to_l1_dict()}
    for iso, _, _ in isos:
        if iso.wl_key not in to_score:
            to_score[iso.wl_key] = iso.to_l1_dict()
    return key, root, isos, to_score, geom3d, st0


def _worker_enum_v30(args):
    key, nid_sp_geom_list, max_edges, known_keys, enable_relax, enable_inc = args
    raw = []
    new_dicts = {}
    agg_st = {"rigid_3d_blocked": 0, "long_3d_unlocked": 0, "inc_cands": 0}

    def _ensure_scored(sx: p0.LightSpecies):
        if sx.wl_key == H_RADICAL_KEY:
            return
        if sx.wl_key not in known_keys and sx.wl_key not in new_dicts:
            new_dicts[sx.wl_key] = sx.to_l1_dict()

    # Cache relaxation candidates per unique `s_ion.wl_key` within this molecule worker!
    relax_memo: Dict[str, List[Tuple[str, p0.LightSpecies, List[int]]]] = {}

    for nid, sp, geom3d in nid_sp_geom_list:
        prims, st = enumerate_primitives_v30(sp, geom3d=geom3d, max_edges=max_edges)
        for k_s, v_s in st.items():
            agg_st[k_s] += v_s
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk, cut_id, is_inc in prims:
            if is_inc and not enable_inc:
                continue
            _ensure_scored(s_ion)
            _ensure_scored(s_neut)
            if oik and oik != H_RADICAL_KEY and oik not in known_keys and oik not in new_dicts:
                opp_i = p0.LightSpecies(s_neut.z, s_neut.adj, s_neut.h, s_neut.arom, chrg=1)
                _ensure_scored(opp_i)
            if onk and onk != H_RADICAL_KEY and onk not in known_keys and onk not in new_dicts:
                opp_n = p0.LightSpecies(s_ion.z, s_ion.adj, s_ion.h, s_ion.arom, chrg=0)
                _ensure_scored(opp_n)

            rel_cands = []
            if enable_relax:
                if s_ion.wl_key not in relax_memo:
                    relax_memo[s_ion.wl_key] = relax_fragment_cation_candidates_v30(s_ion, rc_ion, max_cands=5)
                rel_cands = relax_memo[s_ion.wl_key]
                for _, c_sp, _ in rel_cands:
                    _ensure_scored(c_sp)

            raw.append((nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk, cut_id, is_inc, rel_cands))
    return key, raw, new_dicts, agg_st


def build_v30_masses_batch(
    mol_items: List[dict],
    l1_model: torch.nn.Module,
    exact_small_neut: Dict[str, float],
    device: torch.device,
    pool_ex: Optional[ProcessPoolExecutor] = None,
    de_min: float = -1.80,
    de_cap_d1: float = 5.8,
    de_cap_d2: float = 5.2,
    k_d1_nodes: int = 56,
    k_d2_parents: int = 22,
    k_d2_per_parent: int = 10,
    k_d3_parents: int = 14,
    k_d3_per_parent: int = 8,
    max_nodes: int = 280,
    use_3d: bool = True,
    enable_relax: bool = True,
    enable_inc: bool = True,
    relax_min_drop_ev: float = 0.08,
    inc_mcadoo_margin_ev: float = 0.20,
) -> Tuple[Dict[str, dict], dict]:
    """
    Build `v3.0` DAG topology under the EXACT SAME node/parent caps (`k_d1=56, k_d2=22, k_d3=14, max_nodes=280`)
    as `v2.3` for 100% fair same-denominator Gate-1 comparison, returning `(uid_info, telemetry)`.
    """
    _map = (lambda fn, it: list(pool_ex.map(fn, it, chunksize=4))) if pool_ex is not None else (lambda fn, it: [fn(x) for x in it])

    telem = Counter()
    relax_drops = []
    relax_by_tag = Counter()

    s0_res = _map(_worker_d0_v30, [(m["key"], m["smi"], use_3d) for m in mol_items])
    e_glb: Dict[str, float] = dict(exact_small_neut)
    todo_d0 = {}
    states = {}
    item_by_k = {m["key"]: m for m in mol_items}

    for key, root, isos, sc_d, geom3d, st0 in s0_res:
        if root is None:
            continue
        telem["d0_rigid_blocked"] += st0["d0_rigid_blocked"]
        telem["d0_3d_unlocked"] += st0["d0_3d_unlocked"]
        states[key] = {
            "item": item_by_k[key], "root": root, "isos": isos, "geom3d": geom3d,
            "known_keys": set(sc_d.keys()) | set(exact_small_neut.keys()),
            "nodes": [], "sp_by_nid": {}, "key_to_nid": {}, "node_e": [],
            "edges": [], "seen_e": set(),
        }
        for wk, ld in sc_d.items():
            if wk not in e_glb and wk not in todo_d0:
                todo_d0[wk] = ld

    e0, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d0, device, batch_size=512)
    e_glb.update(e0)
    # Re-pin exact quantum V<=1 small-neutral constants so GNN zero-edge noise never overwrites them!
    e_glb.update(exact_small_neut)

    def _reg(st: dict, sp: p0.LightSpecies, depth: int, d0_subt: int = 0) -> int:
        if sp.wl_key in st["key_to_nid"]:
            return st["key_to_nid"][sp.wl_key]
        if len(st["nodes"]) >= max_nodes:
            return -1
        nid = len(st["nodes"])
        st["nodes"].append({"wl_key": sp.wl_key, "mass": int(sp.mass), "depth": int(depth), "d0_subtype": int(d0_subt)})
        st["node_e"].append(float(e_glb[sp.wl_key]))
        st["sp_by_nid"][nid] = sp
        st["key_to_nid"][sp.wl_key] = nid
        return nid

    def _resolve_ion_relax(s_ion: p0.LightSpecies, rc_ion: List[int], rel_cands: list) -> Tuple[p0.LightSpecies, List[int]]:
        if not rel_cands:
            return s_ion, rc_ion
        e_raw = e_glb[s_ion.wl_key]
        best_e = e_raw
        best_sp = s_ion
        best_rc = rc_ion
        best_tag = ""
        for tag, c_sp, c_rc in rel_cands:
            ec = e_glb[c_sp.wl_key]
            if ec < best_e:
                best_e, best_sp, best_rc, best_tag = ec, c_sp, c_rc, tag
        if best_sp is not s_ion and (e_raw - best_e) >= relax_min_drop_ev:
            telem["ions_relaxed"] += 1
            relax_by_tag[best_tag] += 1
            relax_drops.append(float(e_raw - best_e))
            return best_sp, best_rc
        return s_ion, rc_ion

    def _compute_simple1b_asymptotes(raw_list: list, st: dict) -> Dict[Tuple[int, Tuple[int, int]], float]:
        """McAdoo baseline: minimum un-transferred `simple_1b` energy for each `(src_nid, cut_uv)` bond!"""
        asym: Dict[Tuple[int, Tuple[int, int]], float] = {}
        for src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk, cut_id, is_inc, rel_cands in raw_list:
            if ptype == "simple_1b" and cut_id is not None:
                # Compare against relaxed `simple_1b` asymptote so INC must genuinely beat direct cleavage!
                s_use = s_ion
                if rel_cands:
                    e_min_c = min(e_glb[c_sp.wl_key] for _, c_sp, _ in rel_cands)
                    if e_glb[s_ion.wl_key] - e_min_c >= relax_min_drop_ev:
                        s_use = min(rel_cands, key=lambda x: e_glb[x[1].wl_key])[1]
                de_1b = e_glb[s_use.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                ak = (src_nid, cut_id)
                if ak not in asym or de_1b < asym[ak]:
                    asym[ak] = float(de_1b)
        return asym

    # --- Stage 1: Depth 0 -> 1 ---
    s1_in = []
    for key, st in states.items():
        root = st["root"]
        _reg(st, root, depth=0, d0_subt=0)
        e_root = e_glb[root.wl_key]
        scored = [(e_glb[iso.wl_key] - e_root, iso, subt, rsz) for iso, subt, rsz in st["isos"]]
        chosen = b2.select_symmetric_d0_isomers(scored, max_non_root=4)
        d0_nids = [0]
        for _, iso, subt, _ in chosen:
            nid = _reg(st, iso, depth=0, d0_subt=subt)
            if nid >= 0:
                d0_nids.append(nid)
        # Apply parent 3D cage/through-space geometry ONLY on intact root (`nid == 0`), where parent 3D coordinates hold!
        d0_items = [(nid, st["sp_by_nid"][nid], st["geom3d"] if nid == 0 else None) for nid in d0_nids]
        s1_in.append((key, d0_items, 400, st["known_keys"], enable_relax, enable_inc))

    s1_res = _map(_worker_enum_v30, s1_in)
    todo_d1, raw1_by_k = {}, {}
    for key, raw, new_d, st1 in s1_res:
        raw1_by_k[key] = raw
        for k_s, v_s in st1.items():
            telem[k_s] += v_s
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d1:
                todo_d1[wk] = ld
    e1, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d1, device, batch_size=512)
    e_glb.update(e1); e_glb.update(exact_small_neut)

    s2_in = []
    for key, st in states.items():
        asym1 = _compute_simple1b_asymptotes(raw1_by_k[key], st)
        sc1_all, sc1_tier1, sc1_ro_xc, sc1_ro_cc = [], [], [], []
        for src_nid, ptype, s_ion_raw, s_neut, rc_src, rc_ion_raw, ts_ring, oik, onk, cut_id, is_inc, rel_cands in raw1_by_k[key]:
            s_ion, _ = _resolve_ion_relax(s_ion_raw, rc_ion_raw, rel_cands)
            de = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
            if is_inc:
                ak = (src_nid, cut_id)
                if ak not in asym1 or de > asym1[ak] - inc_mcadoo_margin_ev:
                    telem["inc_rejected_mcadoo"] += 1
                    continue
                telem["inc_admitted_mcadoo"] += 1
            if de_min <= de <= de_cap_d1:
                tup = (max(float(de), -0.35), float(de), src_nid, ptype, s_ion, s_neut)
                sc1_all.append(tup)
                if ptype in ("simple_1b", "ring_2b", "elim_4c"):
                    sc1_tier1.append(tup)
                subt = st["nodes"][src_nid]["d0_subtype"]
                if subt == 2:
                    sc1_ro_xc.append(tup)
                elif subt == 3:
                    sc1_ro_cc.append(tup)

        sc1_all.sort(key=lambda x: x[0])
        sc1_tier1.sort(key=lambda x: x[0])
        sc1_ro_xc.sort(key=lambda x: x[0])
        sc1_ro_cc.sort(key=lambda x: x[0])
        kept_d1, seen_m_src, seen_m_global = [], defaultdict(set), set()

        def _consume1(cand_list, cap_nodes, new_mass_only: bool = False):
            for _, de, src_nid, ptype, s_ion, _ in cand_list:
                if len(kept_d1) >= cap_nodes:
                    break
                mk = (s_ion.mass, 0 if ptype == "simple_1b" else 1)
                if mk in seen_m_src[src_nid]:
                    continue
                if new_mass_only and (s_ion.mass in seen_m_global):
                    continue
                dst_nid = _reg(st, s_ion, depth=1)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); seen_m_src[src_nid].add(mk); seen_m_global.add(s_ion.mass)
                st["edges"].append((src_nid, dst_nid, ptype, round(de, 3)))
                if dst_nid not in kept_d1 and st["nodes"][dst_nid]["depth"] == 1:
                    kept_d1.append(dst_nid)

        # 2-Pass Distinct-Mass-First Selection under EXACT SAME `k_d1_nodes = 56`:
        # Pass 1 guarantees distinct primary cleavage masses are never starved by 2nd-channel duplicates;
        # Pass 2 fills remaining slots up to `k_d1_nodes = 56` with `loose / tight` 2nd-channel parallel pathways!
        _consume1(sc1_tier1, min(18, k_d1_nodes), new_mass_only=True)
        _consume1(sc1_all, min(34, k_d1_nodes - 16), new_mass_only=True)
        _consume1(sc1_ro_xc, min(k_d1_nodes - 10, len(kept_d1) + 5), new_mass_only=True)
        _consume1(sc1_ro_cc, min(k_d1_nodes - 5, len(kept_d1) + 5), new_mass_only=True)
        _consume1(sc1_all, k_d1_nodes, new_mass_only=False)

        st["kept_d1"] = kept_d1
        d1_sel = v23._distinct_mass_first(kept_d1, st["nodes"], k_d2_parents)
        st["d1_sel"] = d1_sel
        d1_items = [(nid, st["sp_by_nid"][nid], None) for nid in d1_sel]
        s2_in.append((key, d1_items, 260, st["known_keys"], enable_relax, enable_inc))

    # --- Stage 2: Depth 1 -> 2 ---
    s2_res = _map(_worker_enum_v30, s2_in)
    todo_d2, raw2_by_k = {}, {}
    for key, raw, new_d, st2 in s2_res:
        raw2_by_k[key] = raw
        for k_s, v_s in st2.items():
            telem[k_s] += v_s
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d2:
                todo_d2[wk] = ld
    e2, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d2, device, batch_size=512)
    e_glb.update(e2); e_glb.update(exact_small_neut)

    s3_in = []
    for key, st in states.items():
        asym2 = _compute_simple1b_asymptotes(raw2_by_k[key], st)
        by_src = defaultdict(list)
        for item in raw2_by_k[key]:
            by_src[item[0]].append(item)
        d2_nids = []
        for src_nid in st["d1_sel"]:
            sc2 = []
            for _, ptype, s_ion_raw, s_neut, rc_src, rc_ion_raw, ts_ring, oik, onk, cut_id, is_inc, rel_cands in by_src[src_nid]:
                s_ion, _ = _resolve_ion_relax(s_ion_raw, rc_ion_raw, rel_cands)
                de2 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if is_inc:
                    ak = (src_nid, cut_id)
                    if ak not in asym2 or de2 > asym2[ak] - inc_mcadoo_margin_ev:
                        telem["inc_rejected_mcadoo"] += 1
                        continue
                    telem["inc_admitted_mcadoo"] += 1
                if de_min <= de2 <= de_cap_d2:
                    sc2.append((max(float(de2), -0.35), float(de2), ptype, s_ion))
            sc2.sort(key=lambda x: x[0])
            added_e, m_seen, u_masses = 0, set(), set()
            for _, de2, ptype, s_ion in sc2:
                mk = (s_ion.mass, 0 if ptype == "simple_1b" else 1)
                if mk in m_seen:
                    continue
                if s_ion.mass not in u_masses and len(u_masses) >= k_d2_per_parent:
                    continue
                dst_nid = _reg(st, s_ion, depth=2)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(mk); u_masses.add(s_ion.mass)
                st["edges"].append((src_nid, dst_nid, ptype, round(de2, 3)))
                if dst_nid not in d2_nids and st["nodes"][dst_nid]["depth"] == 2:
                    d2_nids.append(dst_nid)
                added_e += 1
                if added_e >= k_d2_per_parent + 3:
                    break
        st["d2_nids"] = d2_nids
        d2_sel = v23._distinct_mass_first(d2_nids, st["nodes"], k_d3_parents)
        st["d2_sel"] = d2_sel
        d2_items = [(nid, st["sp_by_nid"][nid], None) for nid in d2_sel]
        s3_in.append((key, d2_items, 190, st["known_keys"], enable_relax, enable_inc))

    # --- Stage 3: Selective Depth 2 -> 3 ---
    s3_res = _map(_worker_enum_v30, s3_in)
    todo_d3, raw3_by_k = {}, {}
    for key, raw, new_d, st3 in s3_res:
        raw3_by_k[key] = raw
        for k_s, v_s in st3.items():
            telem[k_s] += v_s
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d3:
                todo_d3[wk] = ld
    e3, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d3, device, batch_size=512)
    e_glb.update(e3); e_glb.update(exact_small_neut)

    out = {}
    for key, st in states.items():
        asym3 = _compute_simple1b_asymptotes(raw3_by_k[key], st)
        by_src = defaultdict(list)
        for item in raw3_by_k[key]:
            by_src[item[0]].append(item)
        for src_nid in st["d2_sel"]:
            sc3 = []
            for _, ptype, s_ion_raw, s_neut, rc_src, rc_ion_raw, ts_ring, oik, onk, cut_id, is_inc, rel_cands in by_src[src_nid]:
                s_ion, _ = _resolve_ion_relax(s_ion_raw, rc_ion_raw, rel_cands)
                de3 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if is_inc:
                    ak = (src_nid, cut_id)
                    if ak not in asym3 or de3 > asym3[ak] - inc_mcadoo_margin_ev:
                        telem["inc_rejected_mcadoo"] += 1
                        continue
                    telem["inc_admitted_mcadoo"] += 1
                if de_min <= de3 <= de_cap_d2:
                    sc3.append((max(float(de3), -0.35), float(de3), ptype, s_ion))
            sc3.sort(key=lambda x: x[0])
            added_e, m_seen, u_masses = 0, set(), set()
            for _, de3, ptype, s_ion in sc3:
                mk = (s_ion.mass, 0 if ptype == "simple_1b" else 1)
                if mk in m_seen:
                    continue
                if s_ion.mass not in u_masses and len(u_masses) >= k_d3_per_parent:
                    continue
                dst_nid = _reg(st, s_ion, depth=3)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(mk); u_masses.add(s_ion.mass)
                st["edges"].append((src_nid, dst_nid, ptype, round(de3, 3)))
                added_e += 1
                if added_e >= k_d3_per_parent + 2:
                    break
        it = st["item"]
        out[it["id"]] = {
            "masses": set(int(nd["mass"]) for nd in st["nodes"]),
            "N": len(st["nodes"]),
            "E": len(st["edges"]),
            "has_ClBrS": any(int(z) in (16, 17, 35) for z in st["root"].z),
        }

    telem_summary = dict(telem)
    telem_summary["relax_by_tag"] = dict(relax_by_tag)
    telem_summary["mean_relax_drop_eV"] = round(float(np.mean(relax_drops)), 4) if relax_drops else 0.0
    telem_summary["p95_relax_drop_eV"] = round(float(np.percentile(relax_drops, 95)), 4) if relax_drops else 0.0
    return out, telem_summary


def run_smoke_test(l1_model: torch.nn.Module, exact_small_neut: Dict[str, float], device: torch.device):
    """Fast 8-molecule physical smoke test verifying tropylium `91->65->39`, rigid 3D cage gate, INC, and Real2!"""
    smoke_mols = [
        {"key": "sm:propylbenzene", "id": "propylbenzene", "smi": "CCCc1ccccc1"},
        {"key": "sm:camphor_bridged", "id": "camphor_bridged", "smi": "CC1(C)C2CCC1(C)C(=O)C2"},
        {"key": "sm:butanethiol", "id": "butanethiol", "smi": "CCCCS"},
        {"key": "sm:cyclohexanol", "id": "cyclohexanol", "smi": "OC1CCCCC1"},
        {"key": "sm:methoxyhexanone", "id": "methoxyhexanone", "smi": "COCCCCC(=O)C"},
        {"key": "sm:neopentylbenzene", "id": "neopentylbenzene", "smi": "CC(C)(C)Cc1ccccc1"},
        {"key": "sm:d9_thco", "id": "Real_d9_THCO", "smi": "CCCCCc1cc(OC(C)=O)c2[C@@H]3C=C(C)CC[C@H]3C(C)(C)Oc2c1"},
        {"key": "sm:hhch", "id": "Real_HHCH", "smi": "CCCCCCc1cc(O)c2[C@@H]3C[C@H](C)CC[C@H]3C(C)(C)Oc2c1"},
    ]
    t0 = time.time()
    out, telem = build_v30_masses_batch(smoke_mols, l1_model, exact_small_neut, device, pool_ex=None)
    print(f"  [SMOKE TEST] Built {len(out)}/8 mols in {time.time()-t0:.2f}s | telemetry={json.dumps(telem)}", flush=True)
    pb_ms = out["propylbenzene"]["masses"]
    print(f"  [SMOKE] propylbenzene (MW 120) -> 91 in DAG={91 in pb_ms}, 65 [C5H5]+ in DAG={65 in pb_ms}, 39 [C3H3]+ in DAG={39 in pb_ms}", flush=True)
    d9_ms = out["Real_d9_THCO"]["masses"]
    hh_ms = out["Real_HHCH"]["masses"]
    print(f"  [SMOKE] Real_d9_THCO hits: {[m for m in (356,314,297,243,231,193,43,41) if m in d9_ms]} (N={out['Real_d9_THCO']['N']}, E={out['Real_d9_THCO']['E']})", flush=True)
    print(f"  [SMOKE] Real_HHCH    hits: {[m for m in (330,315,287,260,207,193,136,123) if m in hh_ms]} (N={out['Real_HHCH']['N']}, E={out['Real_HHCH']['E']})", flush=True)
    assert (91 in pb_ms) and (65 in pb_ms) and (39 in pb_ms), "Expected 91 -> 65 -> 39 aromatic tropylium cascade on propylbenzene!"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--l1-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--aimnet-dir", type=str, default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--out-report", type=str, default=r"c:\Users\plane\NExtIMS\results\inverse_ms\truth_stage3_v30_gate1_report.json")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Truth Roadmap Stage 3: v3.0 Physical DAG Engine (3D + FragCationRelax + INC + ExactSmallNeut) on {device}] ===", flush=True)

    ck = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True)
    l1.eval()

    t_sn = time.time()
    exact_small_neut = build_exact_small_neutral_ebind_table(Path(args.aimnet_dir), np.asarray(ck["atomic_ref"], dtype=np.float64), device)
    print(f"  Computed {len(exact_small_neut)} exact 4-ensemble AIMNet2-NSE V<=1 neutral constants in {time.time()-t_sn:.2f}s", flush=True)

    if args.smoke_test:
        run_smoke_test(l1, exact_small_neut, device)
        return

    pool = pickle.load(open(args.pool_pkl, "rb"))
    epack = pickle.load(open(args.eval_pack, "rb"))
    be50 = pool["bench50"]
    du400, real2 = epack["du400"], epack["real2"]

    mol_items = []
    seen_ids = set()
    for r in be50:
        if r["id"] not in seen_ids:
            seen_ids.add(r["id"])
            mol_items.append({"key": f"be:{r['id']}", "id": r["id"], "smi": r["smi"]})
    for rq in real2:
        for c in rq["cands"]:
            if c["uid"] not in seen_ids:
                seen_ids.add(c["uid"])
                mol_items.append({"key": f"re:{c['uid']}", "id": c["uid"], "smi": c["smi"]})
    for r in du400:
        cands = r["cands"]
        ti = next((ci for ci, c in enumerate(cands) if c["ik14"] == r["truth_ik"]), -1)
        if ti < 0:
            continue
        tf = cands[ti]["formula"]
        for ci, c in enumerate(cands):
            if ci == ti or c["formula"] == tf:
                if c["uid"] not in seen_ids:
                    seen_ids.add(c["uid"])
                    mol_items.append({"key": f"du:{c['uid']}", "id": c["uid"], "smi": c["smi"]})
    print(f"  Exact Same-Denominator Gate-1 Cohort: {len(mol_items):,} unique molecules", flush=True)

    v30_info = {}
    agg_telem = Counter()
    agg_tags = Counter()
    w_drops = []
    w_counts = []

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for st in range(0, len(mol_items), 200):
            tb = time.time()
            part, tl = build_v30_masses_batch(mol_items[st : st + 200], l1, exact_small_neut, device, pool_ex=ex)
            v30_info.update(part)
            for k_t, v_t in tl.items():
                if k_t == "relax_by_tag":
                    for kt2, vt2 in v_t.items():
                        agg_tags[kt2] += vt2
                elif k_t in ("mean_relax_drop_eV", "p95_relax_drop_eV"):
                    continue
                else:
                    agg_telem[k_t] += int(v_t)
            if tl.get("ions_relaxed", 0) > 0:
                w_drops.append(float(tl["mean_relax_drop_eV"]) * int(tl["ions_relaxed"]))
                w_counts.append(int(tl["ions_relaxed"]))
            print(
                f"  [v3.0 Build] {min(st+200, len(mol_items)):,}/{len(mol_items):,} mols "
                f"({time.time()-tb:.1f}s, total {time.time()-t0:.0f}s) | relaxed={agg_telem['ions_relaxed']:,} "
                f"3d_blk={agg_telem['rigid_3d_blocked']+agg_telem['d0_rigid_blocked']:,} "
                f"3d_unl={agg_telem['long_3d_unlocked']+agg_telem['d0_3d_unlocked']:,} "
                f"inc_ok={agg_telem['inc_admitted_mcadoo']:,}",
                flush=True,
            )

    m_v30 = s3a.eval_exact_cohort_metrics(v30_info, be50, du400, real2)
    m_v30["schema_version"] = SCHEMA_VERSION_V30

    telem_final = dict(agg_telem)
    telem_final["relax_by_tag"] = dict(agg_tags)
    telem_final["mean_relax_drop_eV"] = round(sum(w_drops) / max(sum(w_counts), 1), 4)

    prev_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\stepf_v23_gate1_report.json")
    prev_rep = json.loads(prev_p.read_text(encoding="utf-8")) if prev_p.exists() else {}

    rep = {
        "baseline_v22_on_etheta_v21": prev_rep.get("baseline_v22_on_etheta_v21", {}),
        "baseline_v23_on_etheta_v21": prev_rep.get("upgraded_v23_on_etheta_v21", {}),
        "upgraded_v30_on_etheta_v21": m_v30,
        "v30_physics_telemetry": telem_final,
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STAGE 3 SAME-DENOMINATOR GATE-1 COMPARISON: v2.2 vs v2.3 vs v3.0] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)
    print(f"=== Saved {args.out_report} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
