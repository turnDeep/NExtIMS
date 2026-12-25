r"""
Step D-2 Frozen Schema `v2_D0RO_SelD3_Decoupled` DAG Builder & Gate 1 Evaluator:
  Upgrades over `v1` (Step B):
    1. Symmetric Depth-0 Quota (`k_iso <= 5` incl. root):
         - root (subtype=0)
         - Top 2 intact H-shift by E_theta (subtype=1)
         - Top 1 non-aromatic heteroatom `X-C` ring-opening + H-shift (subtype=2, if exists)
         - Top 1 non-aromatic carbocyclic `C-C` ring-opening + H-shift (subtype=3, if exists)
         - Records `d0_subtype` & `broken_ring_size` per Depth-0 node (no double iso_pen!).
    2. Selective Depth-3 + Hard Safety Cap (`max_nodes = 260`):
         - `k_d1_nodes=48, k_d2_parents=18, k_d2_per_parent=10, k_d3_parents=14, k_d3_per_parent=8`.
    3. Molecular-Specific Harmonic ZPE (`e_z_harm` in eV) & Effective Vibrational DOF (`s_eff_harm`):
         - Computed from exact bond types (C-H, O-H, N-H, S-H/P-H, C-C/C-O/C-N, C=C/C=O/C=N, C#C,
           aromatic, C-F, C-Cl/S/P/Si, C-Br/I) + remaining bending/torsion/ring-deformation modes
           to cover all `3N - 6` modes! Applied identically to BOTH ions AND neutral leaving groups `k^0`!
    4. Decoupled Layer A (`shard_XXX_topo.pkl`) + Layer B (`shard_XXX_etheta.pkl`) + `manifest.json`:
         - Layer A stores topology + physical features + compact `l1_dict` per unique species.
         - Layer B stores `node_e_theta`, `edge_de`, `edge_ie_diff`, `edge_rc_emb (E,448,f16)`, `mol_ctx (224,f16)`.
         - Future Step D-3 `E_theta` upgrades ONLY need GPU re-inference -> Layer B swap (ZERO DAG re-enumeration!).
    5. 2,500 mols/shard (atomic save + auto-resume) + Built-in Gate 1 Diagnostics (`--mode eval`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase0_lightweight_dag_gate as p0

SCHEMA_VERSION = "v2_D0RO_SelD3_Decoupled"
CM1_TO_EV = 1.239841984e-4  # h * c in eV * cm
HETERO_Z = {7, 8, 16}


def compute_harmonic_zpe_and_dof(sp: p0.LightSpecies) -> Tuple[float, float]:
    """
    Compute molecular-specific harmonic Zero-Point Energy `e_z_harm` (eV) and
    effective vibrational DOF `s_eff_harm` for ANY ion or neutral LightSpecies `sp`.
    Accounts for ALL `3N - 6` (or `3N - 5` for linear/diatomic) vibrational modes:
      - Exact X-H stretching modes (C-H, O-H, N-H, S-H/P-H)
      - Exact heavy-heavy stretching modes (single, double, triple, aromatic, halogen/heavy C-X)
      - Remaining bending, ring-deformation, and acyclic torsion modes!
    Returns `(e_z_harm_eV, s_eff_harm)` where `e_z_harm` is typically `~0.10-0.14 eV/mode`.
    """
    n_tot = max(int(sp.n_atoms_tot), 1)
    if n_tot <= 1:
        return 0.0, 1.0
    n_modes = 1 if n_tot == 2 else max(3 * n_tot - 6, 1)

    V = len(sp.z)
    in_r, _, r_edges = p0._fast_ring_info(sp.adj) if V >= 3 else (np.zeros(V, dtype=bool), np.zeros(V, dtype=int), set())

    sum_cm1 = 0.0
    n_stretch = 0
    n_ring_bonds = 0
    n_acyc_rot = 0

    # 1. X-H stretching modes (cm^-1)
    for i in range(V):
        hi = int(sp.h[i])
        if hi <= 0:
            continue
        zi = int(sp.z[i])
        if zi == 6:
            freq = 3050.0 if sp.arom[i] else 2930.0
        elif zi == 8:
            freq = 3580.0
        elif zi == 7:
            freq = 3360.0
        elif zi in (15, 16, 14):
            freq = 2420.0
        else:
            freq = 2800.0
        sum_cm1 += hi * freq
        n_stretch += hi

    # 2. Heavy-heavy stretching modes (cm^-1)
    for u in range(V):
        for v in range(u + 1, V):
            bo = int(sp.adj[u, v])
            if bo <= 0:
                continue
            zu, zv = int(sp.z[u]), int(sp.z[v])
            is_ring = (u, v) in r_edges
            if is_ring:
                n_ring_bonds += 1
            elif bo == 1:
                deg_u = int((sp.adj[u] > 0).sum()) + int(sp.h[u])
                deg_v = int((sp.adj[v] > 0).sum()) + int(sp.h[v])
                if deg_u > 1 and deg_v > 1:
                    n_acyc_rot += 1

            if sp.arom[u] and sp.arom[v]:
                freq = 1480.0
            elif bo >= 3:
                freq = 2180.0
            elif bo == 2:
                freq = 1710.0 if (8 in (zu, zv)) else 1640.0
            else:
                if 9 in (zu, zv):
                    freq = 1140.0
                elif (35 in (zu, zv)) or (53 in (zu, zv)):
                    freq = 560.0
                elif (17 in (zu, zv)) or (16 in (zu, zv)) or (15 in (zu, zv)) or (14 in (zu, zv)):
                    freq = 720.0
                else:
                    freq = 1040.0
            sum_cm1 += freq
            n_stretch += 1

    # 3. Remaining bending / ring-deformation / torsion modes so total = n_modes
    rem = max(0, n_modes - n_stretch)
    if rem > 0:
        n_tors = min(rem, n_acyc_rot)
        rem_after_tors = rem - n_tors
        n_ring_def = min(rem_after_tors, max(0, n_ring_bonds // 2))
        n_bend = rem_after_tors - n_ring_def
        sum_cm1 += n_tors * 280.0 + n_ring_def * 580.0 + n_bend * 950.0

    e_z_ev = 0.5 * sum_cm1 * CM1_TO_EV
    # Effective thermally/RRKM-active vibrational DOF (high-freq X-H stretches contribute less at low E than low-freq bends/torsions)
    n_h_tot = int(sp.h.sum())
    s_eff_harm = max(1.0, float(n_modes) - 0.35 * float(n_h_tot))
    return float(round(e_z_ev, 4)), float(round(s_eff_harm, 3))


def _shortest_ring_size_of_bond(adj: np.ndarray, u: int, v: int) -> int:
    """Shortest cycle length containing edge (u, v) via BFS with (u, v) removed."""
    V = adj.shape[0]
    q = [(u, 0)]
    vis = {u}
    head = 0
    while head < len(q):
        cur, d = q[head]; head += 1
        if d >= 7:
            continue
        for nb in np.where(adj[cur] > 0)[0]:
            nb = int(nb)
            if cur == u and nb == v:
                continue
            if nb == v:
                return d + 2
            if nb not in vis:
                vis.add(nb)
                q.append((nb, d + 1))
    return 6


def enumerate_depth0_isomers_v2(sp: p0.LightSpecies, max_hshift: int = 12, max_ro: int = 14) -> List[Tuple[p0.LightSpecies, int, int]]:
    """
    Universal Depth-0 Parent Isomerization (intact H-shifts + non-aromatic ring-openings):
    Returns list of `(iso_species, d0_subtype, broken_ring_size)`:
      - `d0_subtype = 1`: intact H-shift (`broken_ring_size = 0`)
      - `d0_subtype = 2`: heteroatom `X-C` non-aromatic ring-opening + 1,2-H shift (`broken_ring_size = 3..8`)
      - `d0_subtype = 3`: carbocyclic `C-C` non-aromatic ring-opening + 1,2-H shift (`broken_ring_size = 3..8`)
    """
    out: List[Tuple[p0.LightSpecies, int, int]] = []
    seen = {sp.wl_key}

    # 1. Intact H-shifts
    for iso in p0.enumerate_depth0_isomers(sp, max_cands=max_hshift):
        if iso.wl_key not in seen:
            seen.add(iso.wl_key)
            out.append((iso, 1, 0))

    # 2. Universal non-aromatic ring-opening + H-shift (both X-C and C-C!)
    V = len(sp.z)
    if V >= 4:
        _, _, r_edges = p0._fast_ring_info(sp.adj)
        nrb = [
            (u, v) for u in range(V) for v in range(u + 1, V)
            if (u, v) in r_edges and sp.adj[u, v] == 1 and not (sp.arom[u] and sp.arom[v])
        ]
        # Heteroatom X-C ring bonds first so they are never truncated
        nrb.sort(key=lambda uv: 0 if (int(sp.z[uv[0]]) in HETERO_Z or int(sp.z[uv[1]]) in HETERO_Z) else 1)
        ro_cnt = 0
        for u, v in nrb:
            is_xc = (int(sp.z[u]) in HETERO_Z) or (int(sp.z[v]) in HETERO_Z)
            subt = 2 if is_xc else 3
            rsize = _shortest_ring_size_of_bond(sp.adj, u, v)
            am = sp.adj.copy(); am[u, v] = am[v, u] = 0
            for end, other in ((u, v), (v, u)):
                res = p0._try_accept_h(sp.z, am, sp.h, end)
                if res is None:
                    continue
                am2, hm2 = res
                for nb in np.where(am2[other] == 1)[0]:
                    nb = int(nb)
                    if sp.h[nb] > 0 and sp.arom[nb] == 0 and sp.arom[other] == 0:
                        am3 = am2.copy(); am3[other, nb] = am3[nb, other] = 2
                        hm3 = hm2.copy(); hm3[nb] -= 1
                        iso2 = p0.LightSpecies(sp.z, am3, hm3, sp.arom, chrg=sp.chrg)
                        if iso2.wl_key not in seen and p0._is_valid_species(iso2, is_ion=True):
                            seen.add(iso2.wl_key)
                            out.append((iso2, subt, rsize))
                            ro_cnt += 1
                            break
            if ro_cnt >= max_ro:
                break
    return out


def select_symmetric_d0_isomers(scored_d0: List[Tuple[float, p0.LightSpecies, int, int]], max_non_root: int = 4) -> List[Tuple[float, p0.LightSpecies, int, int]]:
    """
    Symmetric Depth-0 Quota (up to 4 non-root isomers, total <= 5 Depth-0 states):
      - Top 2 intact H-shifts (subtype=1)
      - Top 1 heteroatom X-C ring-opening (subtype=2, if exists)
      - Top 1 carbocyclic C-C ring-opening (subtype=3, if exists)
      - Remaining slots filled by lowest E_theta!
    """
    by_sub = {1: [], 2: [], 3: []}
    for item in sorted(scored_d0, key=lambda x: x[0]):
        if item[0] <= 2.4:  # cap extreme >2.4 eV parent isomerizations
            by_sub[item[2]].append(item)
    chosen = []
    used_keys = set()
    for subt, quota in ((1, 2), (2, 1), (3, 1)):
        for it in by_sub[subt][:quota]:
            if it[1].wl_key not in used_keys and len(chosen) < max_non_root:
                chosen.append(it); used_keys.add(it[1].wl_key)
    if len(chosen) < max_non_root:
        for it in sorted(scored_d0, key=lambda x: x[0]):
            if it[0] <= 2.4 and it[1].wl_key not in used_keys and len(chosen) < max_non_root:
                chosen.append(it); used_keys.add(it[1].wl_key)
    return chosen


def parent_topo_vec(smi: str) -> np.ndarray:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return np.zeros(6, dtype=np.float32)
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(m))
    n_r = float(m.GetRingInfo().NumRings())
    n_ar = float(rdMolDescriptors.CalcNumAromaticRings(m))
    n_al = max(0.0, n_r - n_ar)
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
    n_het = float(rdMolDescriptors.CalcNumHeteroatoms(m))
    return np.array([
        min(n_rot, 15.0) / 10.0, min(n_r, 6.0) / 4.0,
        min(n_ar, 4.0) / 3.0, min(n_al, 4.0) / 3.0,
        fsp3, min(n_het, 10.0) / 6.0,
    ], dtype=np.float32)


def _worker_d0_v2(args):
    key, smi = args
    root = p0.smiles_to_light_species(smi, chrg=1)
    if root is None:
        return key, None, [], {}
    isos = enumerate_depth0_isomers_v2(root, max_hshift=12, max_ro=14)
    to_score = {root.wl_key: root.to_l1_dict()}
    for iso, _, _ in isos:
        if iso.wl_key not in to_score:
            to_score[iso.wl_key] = iso.to_l1_dict()
    return key, root, isos, to_score


def _worker_enum_batch(args):
    key, nid_sp_list, max_edges, known_keys = args
    raw = []
    new_dicts = {}
    for nid, sp in nid_sp_list:
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in p0.enumerate_primitives(sp, max_edges=max_edges):
            raw.append((nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            for sx in (s_ion, s_neut):
                if sx.wl_key not in known_keys and sx.wl_key not in new_dicts:
                    new_dicts[sx.wl_key] = sx.to_l1_dict()
            if oik and oik not in known_keys and oik not in new_dicts:
                opp_i = p0.LightSpecies(s_neut.z, s_neut.adj, s_neut.h, s_neut.arom, chrg=1)
                new_dicts[opp_i.wl_key] = opp_i.to_l1_dict()
            if onk and onk not in known_keys and onk not in new_dicts:
                opp_n = p0.LightSpecies(s_ion.z, s_ion.adj, s_ion.h, s_ion.arom, chrg=0)
                new_dicts[opp_n.wl_key] = opp_n.to_l1_dict()
    return key, raw, new_dicts


@torch.no_grad()
def _gpu_score_dict_megabatch(l1_model, sp_dicts: Dict[str, dict], device: torch.device, batch_size: int = 512):
    if not sp_dicts:
        return {}, {}
    keys = list(sp_dicts.keys())
    vals = [sp_dicts[k] for k in keys]
    e_map, h_map = {}, {}
    for st in range(0, len(vals), batch_size):
        ek = keys[st : st + batch_size]
        ev = vals[st : st + batch_size]
        es, hs = p0._forward_species_with_atoms(l1_model, ev, device)
        for k, e_val, h_arr in zip(ek, es, hs):
            e_map[k] = float(e_val)
            h_map[k] = h_arr.astype(np.float16)
    return e_map, h_map


def build_decoupled_batch(
    mol_items: List[dict],
    l1_model: torch.nn.Module,
    device: torch.device,
    pool_ex: Optional[ProcessPoolExecutor] = None,
    k_d1_nodes: int = 56,
    k_d2_parents: int = 18,
    k_d2_per_parent: int = 10,
    k_d3_parents: int = 14,
    k_d3_per_parent: int = 8,
    max_nodes: int = 260,
    de_cap_d1: float = 5.8,
    de_cap_d2: float = 5.2,
) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """
    Build decoupled Layer A (topology + harmonic ZPE + compact l1_dicts) and
    Layer B (E_theta energies, dE, ie_diff, rc_emb, mol_ctx) for a batch of molecules!
    """
    _map = (lambda fn, it: list(pool_ex.map(fn, it, chunksize=2))) if pool_ex is not None else (lambda fn, it: [fn(x) for x in it])

    # Stage 0: Depth-0 root + H-shift + X-C / C-C ring-openings
    s0_res = _map(_worker_d0_v2, [(m["key"], m["smi"]) for m in mol_items])
    e_glb, h_glb = {}, {}
    all_l1_dicts: Dict[str, dict] = {}
    todo_d0 = {}
    states = {}
    item_by_k = {m["key"]: m for m in mol_items}

    for key, root, isos, sc_d in s0_res:
        if root is None:
            continue
        states[key] = {
            "item": item_by_k[key], "root": root, "isos": isos,
            "known_keys": set(sc_d.keys()),
            "nodes": [], "sp_by_nid": {}, "key_to_nid": {}, "node_e": [],
            "edges": [], "edge_de": [], "edge_ie": [], "edge_rc": [],
            "seen_e": set(), "species_used": {},
        }
        for wk, ld in sc_d.items():
            if wk not in todo_d0:
                todo_d0[wk] = ld
            if wk not in all_l1_dicts:
                all_l1_dicts[wk] = ld

    e0, h0 = _gpu_score_dict_megabatch(l1_model, todo_d0, device, batch_size=512)
    e_glb.update(e0); h_glb.update(h0)

    def _reg(st: dict, sp: p0.LightSpecies, depth: int, d0_subt: int = 0, br_rsize: int = 0) -> int:
        if sp.wl_key in st["key_to_nid"]:
            return st["key_to_nid"][sp.wl_key]
        if len(st["nodes"]) >= max_nodes:
            return -1
        nid = len(st["nodes"])
        ez, seff = compute_harmonic_zpe_and_dof(sp)
        st["nodes"].append({
            "wl_key": sp.wl_key, "mass": int(sp.mass), "cnts": sp.cnts,
            "n_atoms": int(sp.n_atoms_tot), "is_ee": int(sp.uhf == 0),
            "depth": int(depth), "d0_subtype": int(d0_subt), "broken_ring_size": int(br_rsize),
            "e_z_harm": ez, "s_eff_harm": seff,
        })
        st["node_e"].append(float(e_glb[sp.wl_key]))
        st["sp_by_nid"][nid] = sp
        st["key_to_nid"][sp.wl_key] = nid
        if sp.wl_key not in st["species_used"] and sp.wl_key in all_l1_dicts:
            st["species_used"][sp.wl_key] = all_l1_dicts[sp.wl_key]
        return nid

    def _ie_diff(ik, nk, oik, onk) -> float:
        if oik and onk and (oik in e_glb) and (onk in e_glb):
            return float((e_glb[oik] + e_glb[onk]) - (e_glb[ik] + e_glb[nk]))
        return 2.0

    def _rc_emb(sp_src, sp_ion, rc_src, rc_ion) -> np.ndarray:
        hs = p0._pool_rc_2hop(h_glb[sp_src.wl_key].astype(np.float32), sp_src.adj, rc_src)
        hi = p0._pool_rc_2hop(h_glb[sp_ion.wl_key].astype(np.float32), sp_ion.adj, rc_ion)
        return np.concatenate([hs, hi], axis=0).astype(np.float16)

    # Select symmetric Depth-0 isomers & prep Stage 1
    s1_in = []
    for key, st in states.items():
        root = st["root"]
        _reg(st, root, depth=0, d0_subt=0, br_rsize=0)
        e_root = e_glb[root.wl_key]
        scored = [(e_glb[iso.wl_key] - e_root, iso, subt, rsz) for iso, subt, rsz in st["isos"]]
        chosen = select_symmetric_d0_isomers(scored, max_non_root=4)
        d0_nids = [0]
        for _, iso, subt, rsz in chosen:
            nid = _reg(st, iso, depth=0, d0_subt=subt, br_rsize=rsz)
            if nid >= 0:
                d0_nids.append(nid)
        st["d0_nids"] = d0_nids
        d0_items = [(nid, st["sp_by_nid"][nid]) for nid in d0_nids]
        s1_in.append((key, d0_items, 280, st["known_keys"]))

    # Stage 1: Depth 0 -> 1
    s1_res = _map(_worker_enum_batch, s1_in)
    todo_d1, raw1_by_k = {}, {}
    for key, raw, new_d in s1_res:
        raw1_by_k[key] = raw
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d1:
                todo_d1[wk] = ld
            if wk not in all_l1_dicts:
                all_l1_dicts[wk] = ld
    e1, h1 = _gpu_score_dict_megabatch(l1_model, todo_d1, device, batch_size=512)
    e_glb.update(e1); h_glb.update(h1)

    s2_in = []
    for key, st in states.items():
        sc1_all, sc1_ro_xc, sc1_ro_cc = [], [], []
        for src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in raw1_by_k[key]:
            de = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
            if -0.25 <= de <= de_cap_d1:
                tup = (float(de), src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk)
                sc1_all.append(tup)
                subt = st["nodes"][src_nid]["d0_subtype"]
                if subt == 2:
                    sc1_ro_xc.append(tup)
                elif subt == 3:
                    sc1_ro_cc.append(tup)
        sc1_all.sort(key=lambda x: x[0])
        sc1_ro_xc.sort(key=lambda x: x[0])
        sc1_ro_cc.sort(key=lambda x: x[0])
        # Deterministic quota: up to (k_d1_nodes - 12) lowest-dE overall + up to 6 from ring_open_XC + up to 6 from ring_open_CC!
        kept_d1, seen_m_src, seen_m_global = [], defaultdict(set), set()
        q_main = max(1, k_d1_nodes - 12)

        def _consume_sc1(cand_list, cap_nodes, new_mass_only: bool = False):
            for de, src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in cand_list:
                if len(kept_d1) >= cap_nodes:
                    break
                if s_ion.mass in seen_m_src[src_nid]:
                    continue
                if new_mass_only and (s_ion.mass in seen_m_global):
                    continue
                dst_nid = _reg(st, s_ion, depth=1)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); seen_m_src[src_nid].add(s_ion.mass); seen_m_global.add(s_ion.mass)
                ez_n, seff_n = compute_harmonic_zpe_and_dof(s_neut)
                if s_neut.wl_key not in st["species_used"] and s_neut.wl_key in all_l1_dicts:
                    st["species_used"][s_neut.wl_key] = all_l1_dicts[s_neut.wl_key]
                st["edges"].append({
                    "src": src_nid, "dst": dst_nid, "pidx": p0.PRIM_IDX[ptype],
                    "ts_ring_size": int(ts_ring), "depth": 0,
                    "neut_atoms": int(s_neut.n_atoms_tot), "neut_e_z_harm": ez_n, "neut_s_eff_harm": seff_n,
                    "neut_wl_key": s_neut.wl_key, "opp_ion_key": oik, "opp_neut_key": onk,
                    "rc_src": [int(a) for a in rc_src], "rc_ion": [int(a) for a in rc_ion],
                })
                st["edge_de"].append(de)
                st["edge_ie"].append(_ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk))
                st["edge_rc"].append(_rc_emb(st["sp_by_nid"][src_nid], s_ion, rc_src, rc_ion))
                if dst_nid not in kept_d1 and st["nodes"][dst_nid]["depth"] == 1:
                    kept_d1.append(dst_nid)

        _consume_sc1(sc1_all, q_main, new_mass_only=False)
        _consume_sc1(sc1_ro_xc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume_sc1(sc1_ro_cc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume_sc1(sc1_all, k_d1_nodes, new_mass_only=False)
        st["kept_d1"] = kept_d1
        d1_items = [(nid, st["sp_by_nid"][nid]) for nid in kept_d1[:k_d2_parents]]
        s2_in.append((key, d1_items, 200, st["known_keys"]))

    # Stage 2: Depth 1 -> 2
    s2_res = _map(_worker_enum_batch, s2_in)
    todo_d2, raw2_by_k = {}, {}
    for key, raw, new_d in s2_res:
        raw2_by_k[key] = raw
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d2:
                todo_d2[wk] = ld
            if wk not in all_l1_dicts:
                all_l1_dicts[wk] = ld
    e2, h2 = _gpu_score_dict_megabatch(l1_model, todo_d2, device, batch_size=512)
    e_glb.update(e2); h_glb.update(h2)

    s3_in = []
    for key, st in states.items():
        by_src = defaultdict(list)
        for item in raw2_by_k[key]:
            by_src[item[0]].append(item)
        d2_nids = []
        for src_nid in st["kept_d1"][:k_d2_parents]:
            sc2 = []
            for _, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in by_src[src_nid]:
                de2 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if -0.25 <= de2 <= de_cap_d2:
                    sc2.append((float(de2), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            sc2.sort(key=lambda x: x[0])
            added, m_seen = 0, set()
            for de2, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc2:
                if s_ion.mass in m_seen:
                    continue
                dst_nid = _reg(st, s_ion, depth=2)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(s_ion.mass)
                ez_n, seff_n = compute_harmonic_zpe_and_dof(s_neut)
                if s_neut.wl_key not in st["species_used"] and s_neut.wl_key in all_l1_dicts:
                    st["species_used"][s_neut.wl_key] = all_l1_dicts[s_neut.wl_key]
                st["edges"].append({
                    "src": src_nid, "dst": dst_nid, "pidx": p0.PRIM_IDX[ptype],
                    "ts_ring_size": int(ts_ring), "depth": 1,
                    "neut_atoms": int(s_neut.n_atoms_tot), "neut_e_z_harm": ez_n, "neut_s_eff_harm": seff_n,
                    "neut_wl_key": s_neut.wl_key, "opp_ion_key": oik, "opp_neut_key": onk,
                    "rc_src": [int(a) for a in rc_src], "rc_ion": [int(a) for a in rc_ion],
                })
                st["edge_de"].append(de2)
                st["edge_ie"].append(_ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk))
                st["edge_rc"].append(_rc_emb(st["sp_by_nid"][src_nid], s_ion, rc_src, rc_ion))
                if dst_nid not in d2_nids and st["nodes"][dst_nid]["depth"] == 2:
                    d2_nids.append(dst_nid)
                added += 1
                if added >= k_d2_per_parent:
                    break
        st["d2_nids"] = d2_nids
        d2_items = [(nid, st["sp_by_nid"][nid]) for nid in d2_nids[:k_d3_parents]]
        s3_in.append((key, d2_items, 180, st["known_keys"]))

    # Stage 3: Selective Depth 2 -> 3
    s3_res = _map(_worker_enum_batch, s3_in)
    todo_d3, raw3_by_k = {}, {}
    for key, raw, new_d in s3_res:
        raw3_by_k[key] = raw
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d3:
                todo_d3[wk] = ld
            if wk not in all_l1_dicts:
                all_l1_dicts[wk] = ld
    e3, h3 = _gpu_score_dict_megabatch(l1_model, todo_d3, device, batch_size=512)
    e_glb.update(e3); h_glb.update(h3)

    topo_out, etheta_out = {}, {}
    for key, st in states.items():
        by_src = defaultdict(list)
        for item in raw3_by_k[key]:
            by_src[item[0]].append(item)
        for src_nid in st["d2_nids"][:k_d3_parents]:
            sc3 = []
            for _, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in by_src[src_nid]:
                de3 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if -0.25 <= de3 <= de_cap_d2:
                    sc3.append((float(de3), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            sc3.sort(key=lambda x: x[0])
            added, m_seen = 0, set()
            for de3, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc3:
                if s_ion.mass in m_seen:
                    continue
                dst_nid = _reg(st, s_ion, depth=3)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(s_ion.mass)
                ez_n, seff_n = compute_harmonic_zpe_and_dof(s_neut)
                if s_neut.wl_key not in st["species_used"] and s_neut.wl_key in all_l1_dicts:
                    st["species_used"][s_neut.wl_key] = all_l1_dicts[s_neut.wl_key]
                st["edges"].append({
                    "src": src_nid, "dst": dst_nid, "pidx": p0.PRIM_IDX[ptype],
                    "ts_ring_size": int(ts_ring), "depth": 2,
                    "neut_atoms": int(s_neut.n_atoms_tot), "neut_e_z_harm": ez_n, "neut_s_eff_harm": seff_n,
                    "neut_wl_key": s_neut.wl_key, "opp_ion_key": oik, "opp_neut_key": onk,
                    "rc_src": [int(a) for a in rc_src], "rc_ion": [int(a) for a in rc_ion],
                })
                st["edge_de"].append(de3)
                st["edge_ie"].append(_ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk))
                st["edge_rc"].append(_rc_emb(st["sp_by_nid"][src_nid], s_ion, rc_src, rc_ion))
                added += 1
                if added >= k_d3_per_parent:
                    break

        if not st["edges"]:
            continue
        it = st["item"]
        p_topo = parent_topo_vec(it["smi"])
        n_rot_p = float(p_topo[0] * 10.0)
        # Attach per-edge physical DeltaS‡ (ln_g, d_nrot) directly in Layer A!
        rc_cls_fn = lambda r, p: 0 if p == 1 else (1 if r in (5, 6) else (2 if r == 4 else (3 if r == 3 else 4)))
        cnts = Counter((e["src"], e["pidx"], rc_cls_fn(e["ts_ring_size"], e["pidx"])) for e in st["edges"])
        for e in st["edges"]:
            rc_c = rc_cls_fn(e["ts_ring_size"], e["pidx"])
            e["ln_g"] = float(round(math.log(max(1, cnts[(e["src"], e["pidx"], rc_c)])), 4))
            rot_f = 1.5 if rc_c == 0 else (-3.0 if rc_c == 1 else (-2.0 if rc_c == 2 else (-1.5 if rc_c == 3 else -4.0)))
            e["d_nrot"] = float(round((rot_f / 4.0) * (1.0 + 0.15 * min(n_rot_p, 10.0)), 4))

        # Whole-molecule E_theta context from root's Depth-0 atom embeddings (224-dim fp16)
        h_root = h_glb[st["root"].wl_key].astype(np.float32)
        mol_ctx = h_root.mean(axis=0).astype(np.float16)

        topo_out[key] = {
            "id": it["id"], "smi": it["smi"], "split": it.get("split", ""),
            "pair_id": int(it.get("pair_id", -1)), "m0_mass": int(st["root"].mass),
            "obs_f16": it.get("obs_f16", np.zeros(1000, dtype=np.float16)),
            "p_topo": p_topo, "nodes": st["nodes"], "edges": st["edges"],
        }
        etheta_out[key] = {
            "node_e_theta": np.asarray(st["node_e"], dtype=np.float32),
            "edge_de": np.asarray(st["edge_de"], dtype=np.float32),
            "edge_ie_diff": np.asarray(st["edge_ie"], dtype=np.float32),
            "edge_rc_emb": np.stack(st["edge_rc"], axis=0).astype(np.float16),
            "mol_ctx": mol_ctx,
        }
    return topo_out, etheta_out


def atomic_save_pair(shard_dir: Path, idx: int, topo: dict, etheta: dict):
    tp = shard_dir / f"shard_{idx:03d}_topo.pkl"
    ep = shard_dir / f"shard_{idx:03d}_etheta.pkl"
    tp_tmp = shard_dir / f"shard_{idx:03d}_topo.pkl.tmp"
    ep_tmp = shard_dir / f"shard_{idx:03d}_etheta.pkl.tmp"
    with open(tp_tmp, "wb") as f:
        pickle.dump(topo, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tp_tmp, tp)
    with open(ep_tmp, "wb") as f:
        pickle.dump(etheta, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(ep_tmp, ep)


def file_sha256_short(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def run_gate1_eval_diagnostics(eval_shard_dir: Path, eval_pack_path: Path, out_dir: Path, prev_audit_path: Optional[Path] = None):
    """Gate 1: Verify Real_HHCH (207/193/136/123), Real_d9_THCO (231/41), Blind 50 Oracle, & DU400 Dilution Check!"""
    pack = pickle.load(open(eval_pack_path, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    uid_masses, uid_n, uid_e, uid_d0sub = {}, {}, {}, {}
    be_covs = []
    for tf in sorted(eval_shard_dir.glob("shard_*_topo.pkl")):
        part = pickle.load(open(tf, "rb"))
        for k, td in part.items():
            ms = set(int(nd["mass"]) for nd in td["nodes"])
            uid_masses[td["id"]] = ms
            uid_n[td["id"]] = len(td["nodes"])
            uid_e[td["id"]] = len(td["edges"])
            uid_d0sub[td["id"]] = [int(nd["d0_subtype"]) for nd in td["nodes"] if nd["depth"] == 0]
            if td["split"] == "bench50":
                obs = td["obs_f16"].astype(np.float32)
                if obs.max() > 0:
                    obs = obs / obs.max()
                mask = np.zeros(1000, dtype=bool)
                for m in ms:
                    if 1 <= m <= 1000: mask[m - 1] = True
                    if 1 <= m + 1 <= 1000: mask[m] = True
                tic = float(obs[mask].sum() / max(float(obs.sum()), 1e-8))
                orc = float(np.linalg.norm(obs[mask]) / max(np.linalg.norm(obs), 1e-8))
                bp = int(mask[int(np.argmax(obs))])
                be_covs.append((td["id"], tic, orc, bp, len(td["nodes"]), len(td["edges"])))
        del part; gc.collect()

    # Check Real_HHCH and Real_d9_THCO exact key peaks
    real_chk = {}
    for nm, tms in [
        ("Real_HHCH", (330, 315, 287, 260, 207, 193, 136, 123)),
        ("Real_d9_THCO", (356, 314, 297, 243, 231, 193, 43, 41)),
    ]:
        ms = uid_masses.get(nm, set())
        real_chk[nm] = {
            "N": uid_n.get(nm, 0), "E": uid_e.get(nm, 0), "d0_subtypes": uid_d0sub.get(nm, []),
            "peaks": {str(m): (m in ms) for m in tms},
        }

    # DU400 Truth vs Decoy TIC dilution check + Top-3 missing rate!
    t_tics, d_tics, bp_miss, top3_miss = [], [], [], []
    for r in du400:
        obs = r["obs_f16"].astype(np.float32)
        if obs.max() > 0:
            obs = obs / obs.max()
        tot_o = float(obs.sum()) + 1e-8
        top3 = [int(i + 1) for i in np.argsort(-obs)[:3] if obs[i] > 0.05]
        bp_mz = top3[0] if top3 else 0
        cands = r["cands"]
        t_idx = next((ci for ci, c in enumerate(cands) if c["ik14"] == r["truth_ik"]), -1)
        if t_idx < 0:
            continue
        tms = uid_masses.get(cands[t_idx]["uid"], set())
        t_tic = float(sum(obs[m - 1] for m in tms if 1 <= m <= 1000)) / tot_o
        t_tics.append(t_tic)
        bp_miss.append(0 if (bp_mz in tms or (bp_mz - 1) in tms) else 1)
        top3_miss.append(1 if any((mm not in tms and (mm - 1) not in tms) for mm in top3) else 0)
        d_list = []
        for ci, c in enumerate(cands):
            if ci == t_idx:
                continue
            dms = uid_masses.get(c["uid"], set())
            if dms:
                d_list.append(float(sum(obs[m - 1] for m in dms if 1 <= m <= 1000)) / tot_o)
        if d_list:
            d_tics.append(float(np.mean(d_list)))

    rep = {
        "schema_version": SCHEMA_VERSION,
        "real_key_peaks": real_chk,
        "blind50": {
            "n": len(be_covs),
            "bp_hit": sum(x[3] for x in be_covs),
            "bp_pct": round(100.0 * float(np.mean([x[3] for x in be_covs])), 1) if be_covs else 0.0,
            "mean_tic": round(float(np.mean([x[1] for x in be_covs])), 4) if be_covs else 0.0,
            "mean_oracle_rawcos": round(float(np.mean([x[2] for x in be_covs])), 4) if be_covs else 0.0,
            "mean_N": round(float(np.mean([x[4] for x in be_covs])), 1) if be_covs else 0.0,
            "p90_N": round(float(np.percentile([x[4] for x in be_covs], 90)), 1) if be_covs else 0.0,
        },
        "du400_gate1_dilution_check": {
            "n_in_pool": len(t_tics),
            "truth_bp_missing_pct": round(100.0 * float(np.mean(bp_miss)), 2),
            "truth_top3_any_missing_pct": round(100.0 * float(np.mean(top3_miss)), 2),
            "mean_truth_tic": round(float(np.mean(t_tics)), 4),
            "mean_decoy_tic": round(float(np.mean(d_tics)), 4),
            "truth_minus_decoy_tic": round(float(np.mean(t_tics) - np.mean(d_tics)), 4),
        },
    }
    print("\n=== [GATE 1 EVAL DIAGNOSTICS (v2_D0RO_SelD3_Decoupled)] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)
    with open(out_dir / "gate1_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--mode", type=str, choices=("eval", "train"), required=True)
    ap.add_argument("--pool-pkl", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, default="")
    ap.add_argument("--l1-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--shard-size", type=int, default=2500)
    ap.add_argument("--max-shards", type=int, default=999)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    shard_dir = out_dir / ("eval_shards_v2" if args.mode == "eval" else "train_shards_v2")
    shard_dir.mkdir(parents=True, exist_ok=True)
    for p in (str(work_dir), str(work_dir / "inverse_ms")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import colab_zerobuild_layer1_species_thermonet as zb
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ckpt["state_dict"])
    l1.eval()

    pool = pickle.load(open(args.pool_pkl, "rb"))
    items = []
    if args.mode == "eval":
        for r in pool["val300"]:
            items.append({"key": f"val300:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "val300", "obs_f16": r["obs_f16"]})
        for r in pool["bench50"]:
            items.append({"key": f"bench50:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "bench50", "obs_f16": r["obs_f16"]})
        d8 = pool["ref_d8"]
        items.append({"key": "ref_d8:Ref_d8_THCO", "id": "Ref_d8_THCO", "smi": d8["smi"], "split": "ref_d8", "obs_f16": d8["obs_f16"]})
        if args.eval_pack:
            epack = pickle.load(open(args.eval_pack, "rb"))
            seen_u = set()
            for r in epack["du400"] + epack["real2"]:
                for c in r["cands"]:
                    if c["uid"] not in seen_u:
                        seen_u.add(c["uid"])
                        items.append({"key": f"du400:{c['uid']}", "id": c["uid"], "smi": c["smi"], "split": "du400", "obs_f16": np.zeros(1000, dtype=np.float16)})
    else:
        for r in pool["train"]:
            items.append({
                "key": f"train:{r['id']}", "id": r["id"], "smi": r["smi"],
                "split": "train", "pair_id": int(r.get("pair_id", -1)), "obs_f16": r["obs_f16"],
            })

    n_shards = (len(items) + args.shard_size - 1) // args.shard_size
    n_target = min(n_shards, args.max_shards)
    print(f"=== [Step D-2 Decoupled Builder | mode={args.mode} | total={len(items):,} | shards={n_target}/{n_shards} (size={args.shard_size}) | {device}] ===", flush=True)

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for si in range(n_target):
            tp = shard_dir / f"shard_{si:03d}_topo.pkl"
            ep = shard_dir / f"shard_{si:03d}_etheta.pkl"
            if tp.exists() and ep.exists():
                print(f"  [Shard {si:03d}/{n_target-1:03d}] Already exists -> skip!", flush=True)
                continue
            sub = items[si * args.shard_size : (si + 1) * args.shard_size]
            ts = time.time()
            topo_s, eth_s = {}, {}
            for bs in range(0, len(sub), 200):
                t_b, e_b = build_decoupled_batch(sub[bs : bs + 200], l1, device, pool_ex=ex)
                topo_s.update(t_b); eth_s.update(e_b)
            atomic_save_pair(shard_dir, si, topo_s, eth_s)
            sz_mb = (tp.stat().st_size + ep.stat().st_size) / 1e6
            print(f"  [Shard {si:03d}/{n_target-1:03d}] Saved {len(topo_s)}/{len(sub)} mols ({sz_mb:.1f} MB) in {time.time()-ts:.1f}s (total {time.time()-t0:.0f}s)", flush=True)
            del topo_s, eth_s; gc.collect(); torch.cuda.empty_cache()

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "mode": args.mode,
        "pool_hash": pool.get("summary", {}).get("pool_hash", ""),
        "zero_leak_ik14_excl_size": pool.get("summary", {}).get("zero_leak_ik14_excl_size", 0),
        "e_theta_ckpt_hash": file_sha256_short(Path(args.l1_ckpt)),
        "shard_size": args.shard_size,
        "shards_completed": len(list(shard_dir.glob("shard_*_topo.pkl"))),
        "wall_sec": round(time.time() - t0, 1),
    }
    with open(shard_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if args.mode == "eval" and args.eval_pack:
        run_gate1_eval_diagnostics(shard_dir, Path(args.eval_pack), out_dir)
    print(f"\n=== Step D-2 Builder ({args.mode}) DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
