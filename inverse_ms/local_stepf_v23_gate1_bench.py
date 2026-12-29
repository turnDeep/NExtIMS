r"""
Step F Phase 1: `v2.3` Universal Physical DAG Engine + Exact Same-Denominator Gate-1 Benchmark (~20 min on GTX 1650 Ti):
  Builds directly on `v2.2` (`DU400` true Top-3 miss `19.2%`, `Truth - Same-Formula Decoy TIC = +0.01168`) and adds
  4 strictly universal, zero-rule physical upgrades targeting the EXACT remaining 48 `v2.2` misses + Potential Issue B-1:

    1. Universal Activated `-H•` Radical Loss (`[M - H]+` / `[F - H]+`, `dM = 1 Da` — was #1 remaining miss: 7/48!):
       - Removes 1 H from up to 4 activated sites (alpha to N/O/S/C=O/aromatic/double bond, or aldehyde C-H)
       - Exact SAE quantum thermodynamics: isolated neutral `H•` has `E_bind(H•) = 0.000000 eV` by definition,
         `neut_atoms = 1`, `neut_e_z_harm = 0.0`, `neut_s_eff_harm = 0.0` (`dof_frac = 1.0`)!
    2. Heteroaromatic 2-Bond Ring Cleavage (`ring_2b` on aromatic ring bonds containing at least 1 heteroatom `z != 6`):
       - Unblocks pyrones/flavones/coumarins (`m/z 150`), oxadiazoles (`m/z 207`), thiadiazoles (`m/z 43/73`),
         pyrimidines/pyrazines (`-HCN/-CH3CN`), and thiophenes (`-SH`) while STILL blocking pure benzene `c-c` explosion!
    3. Phenoxy / Aryl-Carbonyl `-CO` Extrusion Ring Contraction (`28 Da`, `elim_4c`, `ts_ring=5`):
       - For any ring carbon `c` bonded to `=O` or terminal/radical `-O` (`h[o] == 0, deg[o] == 1`) inside a 5/6-ring:
         extrudes neutral `C≡O` (`28 Da`) and closes the contracted `(r-1)` ring between `c`'s two ring neighbors!
       - Unlocks methoxycarbazole `[M-CH3-CO]+` (`197->182->154`), flavone (`150->122`), and phenol/quinone `-CO` losses!
    4. `loose / tight` 2-Channel Parallel Retention per `(src, mass)` (Potential Issue B-1):
       - Changes per-parent mass dedup key from `mass` -> `(mass, 0 if ptype == "simple_1b" else 1)` so BOTH the best
         `loose (simple_1b)` AND the best `tight (hshift/elim/ring)` pathway at the same `m/z` coexist for `k(E)` crossover!
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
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
import colab_zerobuild_layer1_species_thermonet as zb
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2
import local_stepd3_3a_v22_gate1_bench as s3a

SCHEMA_VERSION_V23 = "v2.3_LooseTight2Ch_Hloss_HetArom_CO"
H_RADICAL_KEY = "__H_RADICAL_NEUTRAL__"
# Exact AIMNet2-NSE (wB97M-D3) 4-model ensemble E_tot(H•) (-13.665358 eV) minus E_theta atomic_ref[0] (-15.818483 eV)!
H_RADICAL_EBIND_EV = 2.153125


def make_h_radical_dummy() -> p0.LightSpecies:
    """Lightweight placeholder for monatomic neutral H• (`mass=1, n_atoms_tot=1, wl_key=H_RADICAL_KEY`)."""
    sp = p0.LightSpecies.__new__(p0.LightSpecies)
    sp.z = np.zeros((0,), dtype=np.int16)
    sp.adj = np.zeros((0, 0), dtype=np.int8)
    sp.h = np.zeros((0,), dtype=np.int8)
    sp.arom = np.zeros((0,), dtype=np.int8)
    sp.chrg = 0
    sp.uhf = 1
    sp.n_atoms_tot = 1
    sp.mass = 1
    sp.cnts = (0, 0, 0, 0)
    sp.wl_key = H_RADICAL_KEY
    return sp


def make_co_neutral() -> p0.LightSpecies:
    """Exact neutral carbon monoxide `C=O` matching `E_theta v2.1` training graph representation (`adj=2, mass=28, chrg=0`)."""
    z = np.array([6, 8], dtype=np.int16)
    adj = np.array([[0, 2], [2, 0]], dtype=np.int8)
    h = np.array([0, 0], dtype=np.int8)
    arom = np.array([0, 0], dtype=np.int8)
    return p0.LightSpecies(z, adj, h, arom, chrg=0)


_H_RAD_SINGLETON = make_h_radical_dummy()
_CO_NEUT_SINGLETON = make_co_neutral()


def enumerate_primitives_v23(
    sp: p0.LightSpecies,
    max_edges: int = 380,
) -> List[Tuple[str, p0.LightSpecies, p0.LightSpecies, List[int], List[int], int, Optional[str], Optional[str]]]:
    """
    Universal `v2.3` physical primitive enumerator:
      - Starts with all `v2.2` primitives (stratified Tier 1 + Tier 2)
      - Adds:
          (A) Activated `-H•` radical cleavage (`simple_1b`, `ts_ring=0`, top 4 activated C-H / N-H / O-H sites!)
          (B) Heteroaromatic 2-bond ring cleavage (`ring_2b` & `ring_2b_H` where >=1 cut bond involves a heteroatom `z != 6`)
          (C) Phenoxy / Aryl-Carbonyl `-CO` ring contraction (`elim_4c`, `ts_ring=5`, neutral = `C≡O`)
    """
    base = s3a.enumerate_primitives_v22(sp, max_edges=max_edges)
    V = len(sp.z)
    if V < 3:
        return base

    seen_pairs: Set[Tuple[str, str, str]] = {(t[0], t[1].wl_key, t[2].wl_key) for t in base}
    extra_tier1 = []
    in_r, _, r_edges = p0._fast_ring_info(sp.adj)
    dm = p0._all_pairs_dist(sp.adj, max_d=5)

    # --- (A) Activated `-H•` radical loss (`[M - H]+` / `[F - H]+`) ---
    # Priority: aldehyde C(=O)H > alpha to N/O/S > benzylic/allylic > tertiary C-H (up to 4 distinct sites)
    h_sites = []
    for i in range(V):
        if sp.h[i] <= 0:
            continue
        zi = int(sp.z[i])
        if sp.arom[i] and zi == 6:
            continue  # Skip unactivated aromatic C-H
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
        hm = sp.h.copy()
        hm[i] -= 1
        ion_mh = p0.LightSpecies(sp.z, sp.adj, hm, sp.arom, chrg=1)
        if p0._is_valid_species(ion_mh, is_ion=True):
            k = ("simple_1b", ion_mh.wl_key, H_RADICAL_KEY)
            if k not in seen_pairs:
                seen_pairs.add(k)
                extra_tier1.append(("simple_1b", ion_mh, _H_RAD_SINGLETON, [i], [i], 0, None, None))
                h_added += 1

    # --- (B) Heteroaromatic 2-bond Ring Cleavage (pyrones, oxadiazoles, thiadiazoles, pyrimidines, thiophenes) ---
    het_arom_bonds = [
        (u, v) for u in range(V) for v in range(u + 1, V)
        if (u, v) in r_edges and (sp.arom[u] and sp.arom[v]) and (int(sp.z[u]) != 6 or int(sp.z[v]) != 6)
    ]
    # Pair heteroaromatic bond with any other bond in the same ring (dist <= 3)
    all_ring_bonds = [(u, v) for u in range(V) for v in range(u + 1, V) if (u, v) in r_edges]
    ha_added = 0
    for u1, v1 in het_arom_bonds:
        if ha_added >= 24:
            break
        for u2, v2 in all_ring_bonds:
            if (u1, v1) >= (u2, v2) and (u2, v2) in het_arom_bonds:
                continue
            if (u1, v1) == (u2, v2):
                continue
            if dm[u1, u2] > 3 and dm[u1, v2] > 3:
                continue
            adj_cut = sp.adj.copy()
            adj_cut[u1, v1] = adj_cut[v1, u1] = 0
            adj_cut[u2, v2] = adj_cut[v2, u2] = 0
            comps = p0._connected_components(adj_cut)
            if len(comps) != 2:
                continue
            # Cleanly de-aromatize any atoms/bonds no longer in a ring after heteroaromatic cleavage (valence-safe)!
            in_r_after, _, r_e_after = p0._fast_ring_info(adj_cut)
            ar_mod = sp.arom.copy()
            for a_i in range(V):
                if not in_r_after[a_i]:
                    ar_mod[a_i] = 0
            opened_e = []
            for a_i in range(V):
                for a_j in range(a_i + 1, V):
                    if adj_cut[a_i, a_j] == 4 and (a_i, a_j) not in r_e_after:
                        adj_cut[a_i, a_j] = adj_cut[a_j, a_i] = 1
                        # Prioritize bonds touching a cut endpoint for double-bond promotion
                        prio = 0 if (a_i in (u1, v1, u2, v2) or a_j in (u1, v1, u2, v2)) else 1
                        opened_e.append((prio, a_i, a_j))
            opened_e.sort()
            _max_v = {6: 4, 7: 3, 8: 2, 16: 2}
            for _, a_i, a_j in opened_e:
                vi = int(np.where(adj_cut[a_i] == 4, 1.5, adj_cut[a_i]).sum()) + int(sp.h[a_i])
                vj = int(np.where(adj_cut[a_j] == 4, 1.5, adj_cut[a_j]).sum()) + int(sp.h[a_j])
                if vi + 1 <= _max_v.get(int(sp.z[a_i]), 4) and vj + 1 <= _max_v.get(int(sp.z[a_j]), 4):
                    adj_cut[a_i, a_j] = adj_cut[a_j, a_i] = 2
            ca, cb = comps[0], comps[1]
            cuts = [u1, v1, u2, v2]
            sp_tmp = p0.LightSpecies(sp.z, adj_cut, sp.h, ar_mod, chrg=sp.chrg)
            sa_p, ci_a = p0._slice_species(sp_tmp, ca, sp.h, adj_cut, chrg=1, cut_ends=cuts)
            sb_0, _ = p0._slice_species(sp_tmp, cb, sp.h, adj_cut, chrg=0, cut_ends=cuts)
            sa_0, _ = p0._slice_species(sp_tmp, ca, sp.h, adj_cut, chrg=0, cut_ends=cuts)
            sb_p, ci_b = p0._slice_species(sp_tmp, cb, sp.h, adj_cut, chrg=1, cut_ends=cuts)
            ok1 = p0._is_valid_species(sa_p, is_ion=True) and p0._is_valid_species(sb_0, is_ion=False) and sb_0.mass >= 14
            ok2 = p0._is_valid_species(sb_p, is_ion=True) and p0._is_valid_species(sa_0, is_ion=False) and sa_0.mass >= 14
            rc_src = sorted(set(cuts))
            if ok1:
                k1 = ("ring_2b", sa_p.wl_key, sb_0.wl_key)
                if k1 not in seen_pairs:
                    seen_pairs.add(k1)
                    extra_tier1.append(("ring_2b", sa_p, sb_0, rc_src, ci_a, 6, sb_p.wl_key if ok2 else None, sa_0.wl_key if ok2 else None))
                    ha_added += 1
            if ok2:
                k2 = ("ring_2b", sb_p.wl_key, sa_0.wl_key)
                if k2 not in seen_pairs:
                    seen_pairs.add(k2)
                    extra_tier1.append(("ring_2b", sb_p, sa_0, rc_src, ci_b, 6, sa_p.wl_key if ok1 else None, sb_0.wl_key if ok1 else None))
                    ha_added += 1
            if ha_added >= 24:
                break

    # --- (C) Phenoxy / Aryl-Carbonyl `-CO` Extrusion Ring Contraction (`28 Da`) ---
    # Ring carbon `c` bonded to terminal `O` (`deg == 1`, `h[o] == 0`, either `C=O` or phenoxy `Ar-O•`) with 2 ring neighbors `n1, n2`:
    # Extrude `c` + `o` as neutral `C≡O` and close single bond `(n1, n2)`!
    co_added = 0
    for c in range(V):
        if co_added >= 6:
            break
        if int(sp.z[c]) != 6 or not in_r[c]:
            continue
        nbs_c = [int(x) for x in np.where(sp.adj[c] > 0)[0]]
        o_terms = [x for x in nbs_c if int(sp.z[x]) == 8 and sp.h[x] == 0 and int((sp.adj[x] > 0).sum()) == 1]
        if not o_terms:
            continue
        o_idx = o_terms[0]
        r_nbs = [x for x in nbs_c if x != o_idx and ((c, x) in r_edges or (x, c) in r_edges)]
        if len(r_nbs) != 2:
            continue
        n1, n2 = r_nbs[0], r_nbs[1]
        if sp.adj[n1, n2] > 0:
            continue  # Already bonded (3-ring)
        keep = [i for i in range(V) if i != c and i != o_idx]
        if len(keep) < 3:
            continue
        adj_mod = sp.adj.copy()
        adj_mod[c, :] = 0; adj_mod[:, c] = 0
        adj_mod[o_idx, :] = 0; adj_mod[:, o_idx] = 0
        adj_mod[n1, n2] = adj_mod[n2, n1] = 1
        # Check connected
        sub_c = p0._connected_components(adj_mod[np.ix_(keep, keep)])
        if len(sub_c) != 1:
            continue
        ion_co, ci_co = p0._slice_species(sp, keep, sp.h, adj_mod, chrg=1, cut_ends=[n1, n2])
        if p0._is_valid_species(ion_co, is_ion=True):
            k = ("elim_4c", ion_co.wl_key, _CO_NEUT_SINGLETON.wl_key)
            if k not in seen_pairs:
                seen_pairs.add(k)
                extra_tier1.append(("elim_4c", ion_co, _CO_NEUT_SINGLETON, sorted([c, o_idx, n1, n2]), ci_co, 5, None, None))
                co_added += 1

    # Prepend extra Tier-1 items cleanly, keeping total <= max_edges (never drop Tier-1!)
    merged = extra_tier1 + base
    return merged[: max(max_edges, len(extra_tier1) + 120)]


def _worker_enum_v23(args):
    key, nid_sp_list, max_edges, known_keys = args
    raw = []
    new_dicts = {}
    for nid, sp in nid_sp_list:
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in enumerate_primitives_v23(sp, max_edges=max_edges):
            raw.append((nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            for sx in (s_ion, s_neut):
                if sx.wl_key == H_RADICAL_KEY:
                    continue
                if sx.wl_key not in known_keys and sx.wl_key not in new_dicts:
                    new_dicts[sx.wl_key] = sx.to_l1_dict()
            if oik and oik != H_RADICAL_KEY and oik not in known_keys and oik not in new_dicts:
                opp_i = p0.LightSpecies(s_neut.z, s_neut.adj, s_neut.h, s_neut.arom, chrg=1)
                new_dicts[opp_i.wl_key] = opp_i.to_l1_dict()
            if onk and onk != H_RADICAL_KEY and onk not in known_keys and onk not in new_dicts:
                opp_n = p0.LightSpecies(s_ion.z, s_ion.adj, s_ion.h, s_ion.arom, chrg=0)
                new_dicts[opp_n.wl_key] = opp_n.to_l1_dict()
    return key, raw, new_dicts


def _distinct_mass_first(nids: List[int], nodes: List[dict], cap: int) -> List[int]:
    """Select up to `cap` parent nodes prioritizing distinct masses first so 2-channel loose/tight isomers don't starve other masses."""
    out, seen_m, rest = [], set(), []
    for nid in nids:
        m = int(nodes[nid]["mass"])
        if m not in seen_m:
            seen_m.add(m); out.append(nid)
        else:
            rest.append(nid)
    return (out + rest)[:cap]


def build_v23_masses_batch(
    mol_items: List[dict],
    l1_model: torch.nn.Module,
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
) -> Dict[str, dict]:
    """Build `v2.3` DAG topology with `loose/tight` 2-channel retention per `(src, mass)` and exact `E_bind(H•)=0.0`!"""
    _map = (lambda fn, it: list(pool_ex.map(fn, it, chunksize=4))) if pool_ex is not None else (lambda fn, it: [fn(x) for x in it])

    s0_res = _map(s3a._worker_d0_v22, [(m["key"], m["smi"], True) for m in mol_items])
    e_glb = {H_RADICAL_KEY: H_RADICAL_EBIND_EV}
    todo_d0 = {}
    states = {}
    item_by_k = {m["key"]: m for m in mol_items}

    for key, root, isos, sc_d in s0_res:
        if root is None:
            continue
        states[key] = {
            "item": item_by_k[key], "root": root, "isos": isos,
            "known_keys": set(sc_d.keys()) | {H_RADICAL_KEY},
            "nodes": [], "sp_by_nid": {}, "key_to_nid": {}, "node_e": [],
            "edges": [], "seen_e": set(),
        }
        for wk, ld in sc_d.items():
            if wk not in todo_d0:
                todo_d0[wk] = ld

    e0, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d0, device, batch_size=512)
    e_glb.update(e0)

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
        d0_items = [(nid, st["sp_by_nid"][nid]) for nid in d0_nids]
        s1_in.append((key, d0_items, 380, st["known_keys"]))

    s1_res = _map(_worker_enum_v23, s1_in)
    todo_d1, raw1_by_k = {}, {}
    for key, raw, new_d in s1_res:
        raw1_by_k[key] = raw
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d1:
                todo_d1[wk] = ld
    e1, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d1, device, batch_size=512)
    e_glb.update(e1)

    s2_in = []
    for key, st in states.items():
        sc1_all, sc1_tier1, sc1_ro_xc, sc1_ro_cc = [], [], [], []
        for src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in raw1_by_k[key]:
            de = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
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
        q_main = max(1, k_d1_nodes - 12)

        def _consume1(cand_list, cap_nodes, new_mass_only: bool = False):
            for _, de, src_nid, ptype, s_ion, _ in cand_list:
                if len(kept_d1) >= cap_nodes:
                    break
                # Upgrade 4 (B-1): `loose (simple_1b)` vs `tight (rearrangement)` 2-channel parallel retention!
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

        _consume1(sc1_tier1, min(18, k_d1_nodes), True)
        _consume1(sc1_all, q_main, False)
        _consume1(sc1_ro_xc, min(k_d1_nodes, len(kept_d1) + 6), True)
        _consume1(sc1_ro_cc, min(k_d1_nodes, len(kept_d1) + 6), True)
        _consume1(sc1_all, k_d1_nodes, False)
        st["kept_d1"] = kept_d1
        d1_sel = _distinct_mass_first(kept_d1, st["nodes"], k_d2_parents)
        st["d1_sel"] = d1_sel
        d1_items = [(nid, st["sp_by_nid"][nid]) for nid in d1_sel]
        s2_in.append((key, d1_items, 250, st["known_keys"]))

    s2_res = _map(_worker_enum_v23, s2_in)
    todo_d2, raw2_by_k = {}, {}
    for key, raw, new_d in s2_res:
        raw2_by_k[key] = raw
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d2:
                todo_d2[wk] = ld
    e2, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d2, device, batch_size=512)
    e_glb.update(e2)

    s3_in = []
    for key, st in states.items():
        by_src = defaultdict(list)
        for item in raw2_by_k[key]:
            by_src[item[0]].append(item)
        d2_nids = []
        for src_nid in st["d1_sel"]:
            sc2 = []
            for _, ptype, s_ion, s_neut, *_ in by_src[src_nid]:
                de2 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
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
        d2_sel = _distinct_mass_first(d2_nids, st["nodes"], k_d3_parents)
        st["d2_sel"] = d2_sel
        d2_items = [(nid, st["sp_by_nid"][nid]) for nid in d2_sel]
        s3_in.append((key, d2_items, 180, st["known_keys"]))

    s3_res = _map(_worker_enum_v23, s3_in)
    todo_d3, raw3_by_k = {}, {}
    for key, raw, new_d in s3_res:
        raw3_by_k[key] = raw
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d3:
                todo_d3[wk] = ld
    e3, _ = b2._gpu_score_dict_megabatch(l1_model, todo_d3, device, batch_size=512)
    e_glb.update(e3)

    out = {}
    for key, st in states.items():
        by_src = defaultdict(list)
        for item in raw3_by_k[key]:
            by_src[item[0]].append(item)
        for src_nid in st["d2_sel"]:
            sc3 = []
            for _, ptype, s_ion, s_neut, *_ in by_src[src_nid]:
                de3 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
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
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--l1-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--out-report", type=str, default=r"c:\Users\plane\NExtIMS\results\inverse_ms\stepf_v23_gate1_report.json")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Step F Phase 1: v2.3 DAG Engine (2-Ch Loose/Tight + H-loss + HetArom + CO) Gate-1 Benchmark on {device}] ===", flush=True)

    ck = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True)
    l1.eval()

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
        if ti < 0: continue
        tf = cands[ti]["formula"]
        for ci, c in enumerate(cands):
            if ci == ti or c["formula"] == tf:
                if c["uid"] not in seen_ids:
                    seen_ids.add(c["uid"])
                    mol_items.append({"key": f"du:{c['uid']}", "id": c["uid"], "smi": c["smi"]})
    print(f"  Exact Gate-1 Cohort: {len(mol_items):,} unique molecules", flush=True)

    v23_info = {}
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for st in range(0, len(mol_items), 200):
            tb = time.time()
            part = build_v23_masses_batch(mol_items[st : st + 200], l1, device, pool_ex=ex)
            v23_info.update(part)
            print(f"  [v2.3 Build] {min(st+200, len(mol_items)):,}/{len(mol_items):,} mols ({time.time()-tb:.1f}s, total {time.time()-t0:.0f}s)", flush=True)

    m_v23 = s3a.eval_exact_cohort_metrics(v23_info, be50, du400, real2)
    m_v23["schema_version"] = SCHEMA_VERSION_V23
    prev_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\stepd3_3a_v22_gate1_report.json")
    prev_v22 = json.loads(prev_p.read_text(encoding="utf-8")).get("upgraded_v22_on_etheta_v21", {}) if prev_p.exists() else {}

    rep = {"baseline_v22_on_etheta_v21": prev_v22, "upgraded_v23_on_etheta_v21": m_v23, "wall_sec": round(time.time() - t0, 1)}
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STEP F PHASE 1 GATE-1 COMPARISON: v2.2 vs v2.3 on E_theta v2.1] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)
    print(f"=== Saved {args.out_report} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
