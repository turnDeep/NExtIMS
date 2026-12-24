r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Phase 0 (Zero Learnable Parameters!):
  1. Ultra-lightweight pure-NumPy integer-graph DAG generator (ZERO RDKit calls / ZERO SanitizeMol inside loop!):
     Represents every species as `(z, adj_bo, h_cnt, is_arom, chrg, uhf)` and applies ONLY 5 universal primitives:
       (a) `simple_1b`: single acyclic bond cleavage (both charge states j+/k0 and j0/k+)
       (b) `hshift_intra` / `hshift_inter`: 1,2..1,6 H-shift + single bond cleavage (automatically yields
           allylic-benzylic stabilized cations like d9-THCO m/z 297 AND McLafferty 1,5-H + beta-cleavage like m/z 314!)
       (c) `ring_2b`: concerted 2-bond cleavage in a ring (automatically promotes d_cut==1 RDA new pi-bonds!)
       (d) `ring_2b_H`: 2-bond ring cleavage + 1 H-transfer
       (e) `elim_4c`: 4-center concerted neutral elimination (H2O, CH2CO, HCl, CO, C2H4, etc. without templates!)
  2. Depth-0 Reversible Parent H-Shift Block (Curtin-Hammett):
     Enumerates same-m/z parent H-shift isomers M+. <-> M'+. and retains top K_iso=6 by fixed E_theta.
  3. Zero-Leak Online GPU Thermodynamic Beam Pruning via Frozen Layer 1 `UniversalSpeciesThermoNet` (E_theta):
     Never sees ANY observed NIST17 peaks! Expands Depth 0 -> 1 -> 2 -> 3 with WL-hash canonical species merging.
  4. Phase 0 Gate Audit on Unseen 300 + Blind 50 + Real d9-THCO / d8-THCO / Real HHCH:
     - TIC coverage (target >= 85%), Top-5 / Top-10 peak coverage, Base Peak coverage
     - Exact diagnostic pathway audit on Real_d9_THCO (m/z 297, 314, 313, 271, 299, 231, 43) & Real_HHCH
     - Saves complete CSR-ready DAG cache `phase0_dag_351mols.pkl` for Phase 1 Pure-Physics Master Equation!
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import colab_zerobuild_layer1_species_thermonet as zb
import colab_productgraph_cascade_v3 as v3

# Fast integer lookup tables (atomic number Z -> mass, std valence, Layer-1 OH index)
Z_MONO_MASS = {1: 1, 5: 11, 6: 12, 7: 14, 8: 16, 9: 19, 14: 28, 15: 31, 16: 32, 17: 35, 33: 75, 34: 80, 35: 79, 53: 127}
Z_STD_VAL = zb.STD_VALENCE
Z_TO_OH = zb.Z_TO_IDX

# Reaction primitive types (for Phase 1/2 Marcus intrinsic barrier & log A_0)
PRIM_TYPES = ("iso_hshift", "simple_1b", "hshift_intra", "hshift_inter", "ring_2b", "ring_2b_H", "elim_4c")
PRIM_IDX = {k: i for i, k in enumerate(PRIM_TYPES)}


# ======================================================================================
# 1. PURE-NUMPY LIGHTWEIGHT SPECIES GRAPH (ZERO RDKIT IN INNER LOOP!)
# ======================================================================================

class LightSpecies:
    """Compact pure-NumPy heavy-atom species graph: (z, adj_bo, h_cnt, is_arom, chrg, uhf)."""
    __slots__ = ("z", "adj", "h", "arom", "chrg", "uhf", "mass", "cnts", "wl_key", "n_atoms_tot")

    def __init__(self, z: np.ndarray, adj: np.ndarray, h: np.ndarray, arom: np.ndarray, chrg: int):
        self.z = z.astype(np.int16)
        self.adj = adj.astype(np.int8)      # 0=none, 1=single, 2=double, 3=triple, 4=aromatic
        self.h = h.astype(np.int8)
        self.arom = arom.astype(np.int8)
        self.chrg = int(chrg)
        tot_e = int(self.z.sum() + self.h.sum()) - self.chrg
        self.uhf = int(tot_e & 1)
        self.n_atoms_tot = int(len(self.z) + int(self.h.sum()))
        self.mass = int(sum(Z_MONO_MASS.get(int(zi), 12) for zi in self.z) + int(self.h.sum()))
        nc = int((self.z == 6).sum()); ncl = int((self.z == 17).sum())
        nbr = int((self.z == 35).sum()); ns = int((self.z == 16).sum())
        self.cnts = (nc, ncl, nbr, ns)
        self.wl_key = self._compute_wl_hash()

    def _compute_wl_hash(self) -> str:
        """2-iteration Weisfeiler-Lehman canonical graph hash (zero RDKit!)."""
        V = len(self.z)
        deg = (self.adj > 0).sum(axis=1)
        lbl = [f"{int(self.z[i])}:{int(self.h[i])}:{int(self.arom[i])}:{int(deg[i])}" for i in range(V)]
        for _ in range(2):
            nxt = []
            for i in range(V):
                nbs = sorted(f"{int(self.adj[i, j])}-{lbl[j]}" for j in range(V) if self.adj[i, j] > 0)
                nxt.append(hashlib.blake2b(f"{lbl[i]}|{'/'.join(nbs)}".encode(), digest_size=6).hexdigest())
            lbl = nxt
        sig = f"{self.chrg}|{self.uhf}|{self.mass}|" + ",".join(sorted(lbl))
        return hashlib.blake2b(sig.encode(), digest_size=10).hexdigest()

    def to_l1_dict(self) -> dict:
        """Convert to exact 24-dim node / 7-dim edge dict for frozen UniversalSpeciesThermoNet (E_theta)."""
        V = len(self.z)
        us, vs = np.where(self.adj > 0)
        bo_sum = np.zeros(V, dtype=np.float32)
        deg_h = np.zeros(V, dtype=np.float32)
        # Fast ring detection per atom/edge via small-cycle check
        in_ring_atom, min_ring_atom, in_ring_edge = _fast_ring_info(self.adj)

        if len(us) > 0:
            bcs = self.adj[us, vs]
            bo_val = np.where(bcs == 4, 1.5, bcs.astype(np.float32))
            np.add.at(bo_sum, us, bo_val)
            np.add.at(deg_h, us, 1.0)
            canon_d = np.where(bcs == 4, 1.40, np.where(bcs == 3, 1.20, np.where(bcs == 2, 1.34, 1.50)))
            d3_n = ((canon_d - 1.45) / 0.35).astype(np.float32)
            ir_e = np.array([1.0 if (int(u), int(v)) in in_ring_edge else 0.0 for u, v in zip(us, vs)], dtype=np.float32)
            ea = np.stack([
                (bcs == 1).astype(np.float32),
                (bcs == 2).astype(np.float32),
                (bcs == 3).astype(np.float32),
                (bcs == 4).astype(np.float32),
                (bcs >= 2).astype(np.float32),
                ir_e,
                d3_n,
            ], axis=1).astype(np.float32)
            ei = np.stack([us, vs], axis=0).astype(np.int64)
        else:
            ei = np.zeros((2, 0), dtype=np.int64)
            ea = np.zeros((0, 7), dtype=np.float32)

        x = np.zeros((V, 24), dtype=np.float32)
        for i in range(V):
            zi = int(self.z[i])
            if zi in Z_TO_OH:
                x[i, Z_TO_OH[zi]] = 1.0
            sv = float(Z_STD_VAL.get(zi, 4))
            nh = float(self.h[i])
            vd = sv - float(bo_sum[i]) - nh
            has_dbl = bool((self.adj[i] == 2).any() or self.arom[i] > 0)
            has_trp = bool((self.adj[i] == 3).any())
            x[i, 13] = deg_h[i] / 4.0
            x[i, 14] = nh / 4.0
            x[i, 15] = bo_sum[i] / 4.0
            x[i, 16] = float(np.clip(vd, -2.0, 3.0)) / 2.0
            x[i, 17] = 1.0 if vd > 0.4 else 0.0
            x[i, 18] = float(self.arom[i])
            x[i, 19] = 1.0 if in_ring_atom[i] else 0.0
            x[i, 20] = 1.0 if min_ring_atom[i] in (3, 4) else 0.0
            x[i, 21] = 1.0 if min_ring_atom[i] == 5 else 0.0
            x[i, 22] = 1.0 if min_ring_atom[i] == 6 else 0.0
            x[i, 23] = 0.5 if has_trp else (1.0 if has_dbl else 0.0)
        return {"x": x, "ei": ei, "ea": ea, "chrg": float(self.chrg), "uhf": float(self.uhf)}


def _fast_ring_info(adj: np.ndarray) -> Tuple[np.ndarray, np.ndarray, set]:
    """Exact O(V+E) Tarjan bridge-finding for true ring atoms/edges (never mistakes inter-ring linkers for rings!)."""
    V = adj.shape[0]
    nbs = [np.where(adj[i] > 0)[0].tolist() for i in range(V)]
    disc = [-1] * V
    low = [0] * V
    bridges = set()
    timer = [0]

    for start in range(V):
        if disc[start] != -1:
            continue
        # Iterative DFS for Tarjan's bridges
        stack = [(start, -1, 0)]
        disc[start] = low[start] = timer[0]
        timer[0] += 1
        while stack:
            u, p, idx = stack[-1]
            if idx < len(nbs[u]):
                v = nbs[u][idx]
                stack[-1] = (u, p, idx + 1)
                if v == p:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = timer[0]
                    timer[0] += 1
                    stack.append((v, u, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        bridges.add((u, p))
                        bridges.add((p, u))

    r_edges = set()
    in_r = np.zeros(V, dtype=bool)
    us, vs = np.where(adj > 0)
    for u, v in zip(us, vs):
        iu, iv = int(u), int(v)
        if (iu, iv) not in bridges:
            r_edges.add((iu, iv))
            in_r[iu] = True
            in_r[iv] = True
    min_r = np.where(in_r, 6, 0).astype(np.int8)
    return in_r, min_r, r_edges


def smiles_to_light_species(smi: str, chrg: int = 1) -> Optional[LightSpecies]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    V = mol.GetNumAtoms()
    if V < 3 or V > 52:
        return None
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16)
    h = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int8)
    arom = np.array([1 if a.GetIsAromatic() else 0 for a in mol.GetAtoms()], dtype=np.int8)
    adj = np.zeros((V, V), dtype=np.int8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        c = 4 if b.GetIsAromatic() else (1 if bt == Chem.BondType.SINGLE else (2 if bt == Chem.BondType.DOUBLE else 3))
        adj[u, v] = adj[v, u] = c
    return LightSpecies(z, adj, h, arom, chrg=chrg)


def _connected_components(adj: np.ndarray) -> List[List[int]]:
    V = adj.shape[0]
    vis = np.zeros(V, dtype=bool)
    comps = []
    for i in range(V):
        if vis[i]:
            continue
        comp = []
        q = deque([i]); vis[i] = True
        while q:
            u = q.popleft(); comp.append(u)
            for v in np.where(adj[u] > 0)[0]:
                if not vis[v]:
                    vis[v] = True; q.append(int(v))
        comps.append(comp)
    return comps


def _all_pairs_dist(adj: np.ndarray, max_d: int = 6) -> np.ndarray:
    V = adj.shape[0]
    dm = np.full((V, V), 99, dtype=np.int8)
    nbs = [np.where(adj[i] > 0)[0].tolist() for i in range(V)]
    for s in range(V):
        dm[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = int(dm[s, u])
            if du >= max_d:
                continue
            for v in nbs[u]:
                if dm[s, v] > du + 1:
                    dm[s, v] = du + 1
                    q.append(v)
    return dm


def _bo_sum(adj: np.ndarray) -> np.ndarray:
    """Heavy-atom bond-order sum (aromatic = 1.5)."""
    return np.where(adj == 4, 1.5, adj.astype(np.float32)).sum(axis=1)


def _is_valid_species(sp: LightSpecies, is_ion: bool) -> bool:
    """Strict physical valence & domain guard (supports S(VI)/P(V)/N(IV) while blocking pentavalent C & OOD CH4+./C2H6+.)."""
    bo = _bo_sum(sp.adj)
    for i in range(len(sp.z)):
        if sp.arom[i]:  # Aromatic bond order 1.5 overcounts fused/c(=O) rings; H-transfer never targets aromatic atoms
            continue
        zi = int(sp.z[i])
        tot_v = float(bo[i]) + float(sp.h[i])
        if zi == 6:
            if tot_v > 4.01:
                return False
        elif zi == 7:
            if tot_v > 4.01:
                return False
        elif zi == 8:
            if tot_v > 3.01:
                return False
        elif zi == 16:  # Sulfur: sulfide(2), sulfoxide(4), sulfone/sulfonate(6)
            if tot_v > 6.01:
                return False
        elif zi == 15:  # Phosphorus: phosphine(3), phosphate/phosphonate(5)
            if tot_v > 5.01:
                return False
        elif zi in (5, 14):
            if tot_v > 4.01:
                return False
        elif zi in (9, 17, 35, 53):
            if tot_v > 1.01:
                return False
    if is_ion:
        if sp.mass < 26:
            return False
        # Stevenson's rule / GNN OOD guard: saturated C2H6+. (IE=11.5 eV) cannot steal charge from organic fragment
        if len(sp.z) == 2 and sp.uhf == 1 and (sp.z == 6).all() and int(sp.adj.max()) <= 1:
            return False
    return True


def _try_accept_h(z_arr: np.ndarray, adj: np.ndarray, h_arr: np.ndarray, acc: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Safely add +1 H to atom `acc` while strictly respecting carbon tetravalence:
      - If C already has bo+h <= 3.01 (open valence at cut end), just h[acc] += 1.
      - If C is sp2 (has a double bond == 2) and bo+h <= 4.01, demote one 2->1 bond and h[acc] += 1.
      - If heteroatom (N, O, S) has bo+h <= std_val + 0.01, allow onium h[acc] += 1.
      - Otherwise reject (never create pentavalent C!).
    """
    bo = _bo_sum(adj)
    zi = int(z_arr[acc])
    tot_v = float(bo[acc]) + float(h_arr[acc])
    if zi == 6:
        if tot_v <= 3.01:
            hm = h_arr.copy(); hm[acc] += 1
            return adj, hm
        if tot_v <= 4.01:
            dbl_nbs = np.where(adj[acc] == 2)[0]
            if len(dbl_nbs) > 0:
                nb = int(dbl_nbs[0])
                am = adj.copy(); am[acc, nb] = am[nb, acc] = 1
                hm = h_arr.copy(); hm[acc] += 1
                return am, hm
        return None
    elif zi in (7, 8, 16):
        sv = float(Z_STD_VAL.get(zi, 3))
        if tot_v <= sv + 0.01:
            hm = h_arr.copy(); hm[acc] += 1
            return adj, hm
        return None
    return None


def _slice_species(sp: LightSpecies, idxs: List[int], h_arr: np.ndarray, adj_mod: np.ndarray, chrg: int, cut_ends: List[int]) -> Tuple[LightSpecies, List[int]]:
    """Slice fragment `idxs` from parent arrays, promoting adjacent cut_ends bond order +1 (RDA!). Returns (species, local_cut_idxs)."""
    idxs_s = sorted(idxs)
    o2n = {o: n for n, o in enumerate(idxs_s)}
    sub_z = sp.z[idxs_s]
    sub_h = h_arr[idxs_s].copy()
    sub_ar = sp.arom[idxs_s].copy()
    sub_adj = adj_mod[np.ix_(idxs_s, idxs_s)].copy()
    # Promote RDA pi-bond if 2 cleavage endpoints are adjacent AND both have open valence
    ci = [o2n[u] for u in cut_ends if u in o2n]
    if len(ci) >= 2:
        bo_s = _bo_sum(sub_adj)
        for i in range(len(ci)):
            for j in range(i + 1, len(ci)):
                u, v = ci[i], ci[j]
                if sub_adj[u, v] == 1:
                    if (sub_z[u] != 6 or bo_s[u] + sub_h[u] <= 3.01) and (sub_z[v] != 6 or bo_s[v] + sub_h[v] <= 3.01):
                        sub_adj[u, v] = sub_adj[v, u] = 2
                        bo_s[u] += 1.0; bo_s[v] += 1.0
                elif sub_adj[u, v] == 2:
                    if (sub_z[u] != 6 or bo_s[u] + sub_h[u] <= 3.01) and (sub_z[v] != 6 or bo_s[v] + sub_h[v] <= 3.01):
                        sub_adj[u, v] = sub_adj[v, u] = 3
                        bo_s[u] += 1.0; bo_s[v] += 1.0
    if not ci:
        ci = [0]
    return LightSpecies(sub_z, sub_adj, sub_h, sub_ar, chrg=chrg), ci


# ======================================================================================
# 2. FIVE MINIMAL PHYSICAL PRIMITIVES + DEPTH-0 REVERSIBLE H-SHIFT BLOCK
# ======================================================================================

def enumerate_depth0_isomers(sp: LightSpecies, max_cands: int = 18) -> List[LightSpecies]:
    """Depth-0 reversible parent H-shift isomers (strictly valence-checked: no pentavalent C!)."""
    V = len(sp.z)
    if V < 4:
        return []
    dm = _all_pairs_dist(sp.adj, max_d=5)
    acc_cands = [i for i in range(V) if (sp.z[i] in (7, 8, 16)) or ((sp.adj[i] == 2).any() and sp.arom[i] == 0)]
    don_cands = [i for i in range(V) if sp.h[i] > 0 and sp.arom[i] == 0]
    out, seen = [], {sp.wl_key}
    for acc in acc_cands:
        for don in don_cands:
            if don == acc or not (1 <= dm[acc, don] <= 5):
                continue
            res = _try_accept_h(sp.z, sp.adj, sp.h, acc)
            if res is None:
                continue
            am, hm = res
            hm = hm.copy(); hm[don] -= 1
            iso = LightSpecies(sp.z, am, hm, sp.arom, chrg=sp.chrg)
            if iso.wl_key not in seen and _is_valid_species(iso, is_ion=True):
                seen.add(iso.wl_key)
                out.append(iso)
                if len(out) >= max_cands:
                    return out
    return out


def enumerate_primitives(sp: LightSpecies, max_edges: int = 400) -> List[Tuple[str, LightSpecies, LightSpecies, List[int], List[int], int, Optional[str], Optional[str]]]:
    """
    Apply ONLY the 5 minimal universal physical primitives to LightSpecies `sp` (charge +1):
      1. `simple_1b` (ts_ring_size = 0)
      2. `hshift_intra` & `hshift_inter` (ts_ring_size = dm[acc, don] + 2 -> 3..7 membered TS!)
      3. `ring_2b` (ts_ring_size = 6, concerted RDA!)
      4. `ring_2b_H` (ts_ring_size = dm[acc, don] + 2)
      5. `elim_4c` (ts_ring_size = 4, 4-center concerted elimination!)
    Returns list of `(prim_type, ion_species_plus1, neutral_species_0, rc_src_atoms, rc_ion_atoms, ts_ring_size, opp_ion_key, opp_neut_key)`.
    """
    V = len(sp.z)
    if V < 3:
        return []
    in_r, _, r_edges = _fast_ring_info(sp.adj)
    dm = _all_pairs_dist(sp.adj, max_d=5)
    cands: List[Tuple[str, LightSpecies, LightSpecies, List[int], List[int], int, Optional[str], Optional[str]]] = []
    seen_pairs = set()

    def _push(ptype: str, comp_a: List[int], comp_b: List[int], h_mod: np.ndarray, adj_mod: np.ndarray, cuts: List[int], ts_ring: int):
        if not comp_a or not comp_b:
            return
        rc_src = sorted(set(cuts))
        sa_p, ci_a = _slice_species(sp, comp_a, h_mod, adj_mod, chrg=1, cut_ends=cuts)
        sb_0, _ = _slice_species(sp, comp_b, h_mod, adj_mod, chrg=0, cut_ends=cuts)
        sa_0, _ = _slice_species(sp, comp_a, h_mod, adj_mod, chrg=0, cut_ends=cuts)
        sb_p, ci_b = _slice_species(sp, comp_b, h_mod, adj_mod, chrg=1, cut_ends=cuts)
        ok1 = _is_valid_species(sa_p, is_ion=True) and _is_valid_species(sb_0, is_ion=False) and sb_0.mass >= 14
        ok2 = _is_valid_species(sb_p, is_ion=True) and _is_valid_species(sa_0, is_ion=False) and sa_0.mass >= 14
        if ok1:
            k1 = (ptype, sa_p.wl_key, sb_0.wl_key)
            if k1 not in seen_pairs:
                seen_pairs.add(k1)
                cands.append((ptype, sa_p, sb_0, rc_src, ci_a, ts_ring, sb_p.wl_key if ok2 else None, sa_0.wl_key if ok2 else None))
        if ok2:
            k2 = (ptype, sb_p.wl_key, sa_0.wl_key)
            if k2 not in seen_pairs:
                seen_pairs.add(k2)
                cands.append((ptype, sb_p, sa_0, rc_src, ci_b, ts_ring, sa_p.wl_key if ok1 else None, sb_0.wl_key if ok1 else None))

    # --- Primitives 1 & 2: Acyclic single-bond cleavage + intra/inter H-shift ---
    acyc_bonds = []
    for u in range(V):
        for v in range(u + 1, V):
            if sp.adj[u, v] == 1 and (u, v) not in r_edges:
                acyc_bonds.append((u, v))

    for u, v in acyc_bonds:
        adj_cut = sp.adj.copy()
        adj_cut[u, v] = adj_cut[v, u] = 0
        comps = _connected_components(adj_cut)
        if len(comps) != 2:
            continue
        ca, cb = comps[0], comps[1]
        if u not in ca:
            ca, cb = cb, ca
        ca_set, cb_set = set(ca), set(cb)
        # (1) simple_1b (loose acyclic TS -> ts_ring = 0)
        _push("simple_1b", ca, cb, sp.h, adj_cut, [u, v], ts_ring=0)

        # (2a) hshift_intra: donor in same fragment (dist 1..4 from cut end) -> cut end!
        for end, fset in ((u, ca_set), (v, cb_set)):
            res_acc = _try_accept_h(sp.z, adj_cut, sp.h, end)
            if res_acc is None:
                continue
            am_acc, hm_acc = res_acc
            best_dons = []
            for w in fset:
                if w != end and sp.h[w] > 0 and sp.arom[w] == 0 and (1 <= dm[end, w] <= 4):
                    is_act = any(sp.arom[nb] > 0 or sp.z[nb] in (7, 8, 16) or (sp.adj[nb] == 2).any() for nb in np.where(sp.adj[w] > 0)[0])
                    if dm[end, w] == 4 and not is_act:
                        continue
                    best_dons.append((0 if is_act else 1, int(dm[end, w]), w))
            best_dons.sort()
            for _, dist_ew, w in best_dons[:3]:
                hm = hm_acc.copy(); hm[w] -= 1
                _push("hshift_intra", ca, cb, hm, am_acc, [u, v, w], ts_ring=min(7, dist_ew + 2))

        # (2b) hshift_inter (McLafferty 1,5-H + beta cleavage & 1,2/1,4 H-transfer across cut!)
        for src_set, dst_set, dst_end in ((ca_set, cb_set, v), (cb_set, ca_set, u)):
            accs = [a for a in dst_set if a == dst_end or (dm[dst_end, a] <= 2 and (sp.z[a] in (7, 8, 16) or (sp.adj[a] == 2).any()))]
            added_inter = 0
            for acc in accs[:2]:
                res_acc = _try_accept_h(sp.z, adj_cut, sp.h, acc)
                if res_acc is None:
                    continue
                am_acc, hm_acc = res_acc
                for don in src_set:
                    if sp.h[don] > 0 and sp.arom[don] == 0 and (1 <= dm[acc, don] <= 4):
                        hm = hm_acc.copy(); hm[don] -= 1
                        _push("hshift_inter", ca, cb, hm, am_acc, [u, v, don, acc], ts_ring=min(7, int(dm[acc, don]) + 2))
                        added_inter += 1
                        if added_inter >= 2:
                            break
                if added_inter >= 2:
                    break

    # --- Primitives 3 & 4: Concerted 2-bond non-aromatic ring cleavage (RDA & ring_2b_H) ---
    non_arom_ring_bonds = [
        (u, v) for u in range(V) for v in range(u + 1, V)
        if (u, v) in r_edges and sp.adj[u, v] == 1 and not (sp.arom[u] and sp.arom[v])
    ]
    n_rb = len(non_arom_ring_bonds)
    ring_added = 0
    for i in range(n_rb):
        u1, v1 = non_arom_ring_bonds[i]
        for j in range(i + 1, n_rb):
            u2, v2 = non_arom_ring_bonds[j]
            if dm[u1, u2] > 4 and dm[u1, v2] > 4:
                continue
            adj_cut = sp.adj.copy()
            adj_cut[u1, v1] = adj_cut[v1, u1] = 0
            adj_cut[u2, v2] = adj_cut[v2, u2] = 0
            comps = _connected_components(adj_cut)
            if len(comps) != 2:
                continue
            ca, cb = comps[0], comps[1]
            _push("ring_2b", ca, cb, sp.h, adj_cut, [u1, v1, u2, v2], ts_ring=6)
            ca_set, cb_set = set(ca), set(cb)
            for s_set, d_set in ((ca_set, cb_set), (cb_set, ca_set)):
                dons = [w for w in s_set if sp.h[w] > 0 and sp.arom[w] == 0 and any(dm[w, ce] <= 2 for ce in (u1, v1, u2, v2))]
                accs = [a for a in d_set if a in (u1, v1, u2, v2)]
                if dons and accs:
                    res_acc = _try_accept_h(sp.z, adj_cut, sp.h, accs[0])
                    if res_acc is not None:
                        am_acc, hm_acc = res_acc
                        hm = hm_acc.copy(); hm[dons[0]] -= 1
                        tsr = min(7, max(3, int(dm[dons[0], accs[0]]) + 2))
                        _push("ring_2b_H", ca, cb, hm, am_acc, [u1, v1, u2, v2], ts_ring=tsr)
            ring_added += 1
            if ring_added >= 40:
                break
        if ring_added >= 40:
            break

    # --- Primitive 5: 4-center concerted elimination (e.g. -H2O, -HCl, -ROH, -CH2CO) ---
    for u in range(V):
        if sp.z[u] in (7, 8, 9, 16, 17, 35, 53) and sp.arom[u] == 0:
            nbs = np.where(sp.adj[u] == 1)[0]
            if len(nbs) == 1:
                v = int(nbs[0])
                if (u, v) in r_edges:
                    continue
                for w in np.where(sp.adj[v] > 0)[0]:
                    w = int(w)
                    if w != u and sp.h[w] > 0 and sp.arom[w] == 0:
                        adj_cut = sp.adj.copy()
                        adj_cut[u, v] = adj_cut[v, u] = 0
                        if adj_cut[v, w] == 1:
                            adj_cut[v, w] = adj_cut[w, v] = 2
                        hm = sp.h.copy(); hm[w] -= 1; hm[u] += 1
                        comps = _connected_components(adj_cut)
                        if len(comps) == 2:
                            _push("elim_4c", comps[0], comps[1], hm, adj_cut, [u, v, w], ts_ring=4)
                            break

    return cands[:max_edges]


# ======================================================================================
# 3. ZERO-LEAK GPU THERMODYNAMIC BEAM-PRUNED DAG BUILDER (DEPTH 0 -> 1 -> 2 -> 3)
# ======================================================================================

@torch.no_grad()
def _forward_species_with_atoms(l1_model: torch.nn.Module, sp_list: List[dict], device: torch.device) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Run frozen UniversalSpeciesThermoNet once to get BOTH scalar E_theta AND per-atom hidden embeddings h (V, dim)."""
    xs, eis, eas, bids, states, counts = [], [], [], [], [], []
    off = 0
    for bi, s in enumerate(sp_list):
        n = s["x"].shape[0]
        counts.append(n)
        st_vec = np.full((n, 2), [s["chrg"], s["uhf"]], dtype=np.float32)
        xs.append(np.concatenate([s["x"], st_vec], axis=1))
        if s["ei"].shape[1] > 0:
            eis.append(s["ei"] + off); eas.append(s["ea"])
        bids.append(np.full((n,), bi, dtype=np.int64))
        states.append([s["chrg"], s["uhf"]])
        off += n

    B = len(sp_list)
    x = torch.from_numpy(np.vstack(xs)).to(device)
    bid = torch.from_numpy(np.concatenate(bids)).to(device)
    st_b = torch.tensor(states, dtype=torch.float32, device=device)
    if eis:
        ei = torch.from_numpy(np.hstack(eis)).to(device)
        ea = torch.from_numpy(np.vstack(eas)).to(device)
    else:
        ei = torch.zeros((2, 0), dtype=torch.long, device=device)
        ea = torch.zeros((0, 7), dtype=torch.float32, device=device)

    h = l1_model.n_emb(x)
    vn = torch.zeros((B, l1_model.dim), device=device, dtype=h.dtype)
    ef = l1_model.e_emb(ea) if ei.shape[1] > 0 else None

    for li in range(len(l1_model.convs)):
        gamma, beta = l1_model.state_film[li](st_b).chunk(2, dim=-1)
        h = h * (1.0 + 0.1 * torch.tanh(gamma[bid])) + 0.1 * beta[bid] + vn[bid]
        agg = torch.zeros_like(h)
        if ei.shape[1] > 0:
            agg.index_add_(0, ei[1], torch.nn.functional.silu(h[ei[0]] + ef))
        h = l1_model.norms[li](h + l1_model.convs[li](h + agg))
        vs = torch.zeros((B, l1_model.dim), device=device, dtype=h.dtype)
        cnt = torch.zeros((B, 1), device=device, dtype=h.dtype)
        vs.index_add_(0, bid, h)
        cnt.index_add_(0, bid, torch.ones((h.shape[0], 1), device=device, dtype=h.dtype))
        vn = vn + l1_model.vn_mlps[li](vs / cnt.clamp(min=1.0))

    e_atom = l1_model.atom_e_head(h).squeeze(-1)
    e_sum = torch.zeros((B,), device=device, dtype=h.dtype)
    e_sum.index_add_(0, bid, e_atom)
    aw = torch.sigmoid(l1_model.att_gate(h))
    gp = torch.zeros((B, l1_model.dim), device=device, dtype=h.dtype)
    ws = torch.zeros((B, 1), device=device, dtype=h.dtype)
    gp.index_add_(0, bid, h * aw)
    ws.index_add_(0, bid, aw)
    e_glob = l1_model.global_e_head(torch.cat([gp / ws.clamp(min=1e-4), st_b], dim=-1)).squeeze(-1)
    e_out = (e_sum + e_glob).float().cpu().numpy()

    h_np = h.float().cpu().numpy()
    h_splits = []
    pos = 0
    for n in counts:
        h_splits.append(h_np[pos : pos + n])
        pos += n
    return e_out, h_splits


def _pool_rc_2hop(h_atoms: np.ndarray, adj: np.ndarray, rc_atoms: List[int]) -> np.ndarray:
    """Pool frozen E_theta embeddings over reaction-center atoms + 1-hop neighbors (already 6-layer GNN = rich 2+ hop!)."""
    V = h_atoms.shape[0]
    sel = set(a for a in rc_atoms if 0 <= a < V)
    for a in list(sel):
        for nb in np.where(adj[a] > 0)[0]:
            sel.add(int(nb))
    if not sel:
        return h_atoms.mean(axis=0).astype(np.float16)
    return h_atoms[sorted(sel)].mean(axis=0).astype(np.float16)


@torch.no_grad()
def build_pruned_dag_for_molecule(
    mol_id: str,
    smi: str,
    l1_model: torch.nn.Module,
    device: torch.device,
    k_iso: int = 1,
    k_d1_nodes: int = 44,
    k_d2_parents: int = 16,
    k_d2_per_parent: int = 10,
    k_d3_parents: int = 12,
    k_d3_per_parent: int = 6,
    de_cap_d1: float = 5.8,
    de_cap_d2: float = 5.2,
) -> Optional[dict]:
    """
    Build complete multi-step reaction DAG using ONLY frozen E_theta (0% peak leak!).
    Fixes Depth-0 dead-end trap (ALL d0_nids expanded!) and attaches 2-hop E_theta reaction-center embeddings!
    """
    root_sp = smiles_to_light_species(smi, chrg=1)
    if root_sp is None:
        return None

    e_cache: Dict[str, float] = {}
    h_cache: Dict[str, np.ndarray] = {}

    def _score_species(sp_list: List[LightSpecies]) -> Dict[str, float]:
        todo = []
        todo_keys = []
        seen_t = set()
        for s in sp_list:
            if s.wl_key not in e_cache and s.wl_key not in seen_t:
                seen_t.add(s.wl_key)
                todo.append(s.to_l1_dict())
                todo_keys.append(s.wl_key)
        if todo:
            for st in range(0, len(todo), 256):
                ep, hs = _forward_species_with_atoms(l1_model, todo[st : st + 256], device)
                for k, v, ha in zip(todo_keys[st : st + 256], ep, hs):
                    e_cache[k] = float(v)
                    h_cache[k] = ha
        return e_cache

    nodes: List[dict] = []
    key_to_nid: Dict[str, int] = {}
    sp_by_nid: Dict[int, LightSpecies] = {}

    def _reg_node(s: LightSpecies, depth: int) -> int:
        if s.wl_key in key_to_nid:
            return key_to_nid[s.wl_key]
        nid = len(nodes)
        key_to_nid[s.wl_key] = nid
        sp_by_nid[nid] = s
        nodes.append({
            "nid": nid, "depth": depth, "mass": s.mass, "uhf": s.uhf, "is_ee": 1 - s.uhf,
            "n_atoms": s.n_atoms_tot, "cnts": s.cnts, "e_theta": e_cache[s.wl_key], "wl_key": s.wl_key,
        })
        return nid

    def _make_rc_emb(s_src: LightSpecies, s_ion: LightSpecies, rc_src: List[int], rc_ion: List[int]) -> np.ndarray:
        hs = _pool_rc_2hop(h_cache[s_src.wl_key], s_src.adj, rc_src)
        hi = _pool_rc_2hop(h_cache[s_ion.wl_key], s_ion.adj, rc_ion)
        return np.concatenate([hs, hi], axis=0).astype(np.float16)

    # --- Depth 0: Parent M+• + Top-K Valence-Valid Curtin-Hammett H-Shift Isomers (ALL Expanded!) ---
    d0_isos = enumerate_depth0_isomers(root_sp, max_cands=16)
    _score_species([root_sp] + d0_isos)
    e_root = e_cache[root_sp.wl_key]
    _reg_node(root_sp, depth=0)

    d0_edges = []
    ranked_isos = sorted(d0_isos, key=lambda s: e_cache[s.wl_key] - e_root)[:k_iso]
    for iso in ranked_isos:
        de_iso = e_cache[iso.wl_key] - e_root
        if -0.5 <= de_iso < 1.2:
            nid_i = _reg_node(iso, depth=0)
            d0_edges.append((0, nid_i, float(de_iso)))
    d0_nids = [n["nid"] for n in nodes if n["depth"] == 0]

    def _ie_diff(s_ion_key: str, s_neut_key: str, opp_ion_key: Optional[str], opp_neut_key: Optional[str]) -> float:
        """Stevenson's rule charge-competition margin: (E(opp_ion+) + E(opp_neut0)) - (E(ion+) + E(neut0)) (>0 means ion wins!)."""
        if opp_ion_key is not None and opp_neut_key is not None and opp_ion_key in e_cache and opp_neut_key in e_cache:
            return float((e_cache[opp_ion_key] + e_cache[opp_neut_key]) - (e_cache[s_ion_key] + e_cache[s_neut_key]))
        return 2.0

    # --- Depth 0 -> 1: Expand ALL Depth-0 Nodes (ZERO dead-end M+• traps!) ---
    dag_edges: List[dict] = []
    d1_raw = []
    for src_nid in d0_nids:
        s_src = sp_by_nid[src_nid]
        prims = enumerate_primitives(s_src, max_edges=400)
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in prims:
            d1_raw.append((src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
    _score_species([x[2] for x in d1_raw] + [x[3] for x in d1_raw])

    d1_scored = []
    for src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in d1_raw:
        de = e_cache[s_ion.wl_key] + e_cache[s_neut.wl_key] - nodes[src_nid]["e_theta"]
        if -0.25 <= de <= de_cap_d1:
            d1_scored.append((float(de), src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
    d1_scored.sort(key=lambda x: x[0])

    kept_d1_nids = []
    seen_e = set()
    mass_cnt_d1: Dict[int, int] = defaultdict(int)
    for de, src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in d1_scored:
        if mass_cnt_d1[s_ion.mass] >= 2:
            continue
        dst_nid = _reg_node(s_ion, depth=1)
        ek = (src_nid, dst_nid, ptype)
        if ek in seen_e:
            continue
        seen_e.add(ek)
        mass_cnt_d1[s_ion.mass] += 1
        dag_edges.append({
            "src": src_nid, "dst": dst_nid, "ptype": ptype, "pidx": PRIM_IDX[ptype],
            "ts_ring_size": int(ts_ring),
            "de": de, "ie_diff": _ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk),
            "neut_atoms": s_neut.n_atoms_tot, "depth": 0,
            "rc_emb": _make_rc_emb(sp_by_nid[src_nid], s_ion, rc_src, rc_ion),
        })
        if dst_nid not in kept_d1_nids and nodes[dst_nid]["depth"] == 1:
            kept_d1_nids.append(dst_nid)
        if len(kept_d1_nids) >= k_d1_nodes:
            break

    # --- Depth 1 -> 2: Secondary Cleavages of Top Primary Ions ---
    d2_nids = []
    for src_nid in kept_d1_nids[:k_d2_parents]:
        s_src = sp_by_nid[src_nid]
        if len(s_src.z) < 4:
            continue
        prims2 = enumerate_primitives(s_src, max_edges=250)
        if not prims2:
            continue
        _score_species([x[1] for x in prims2] + [x[2] for x in prims2])
        sc2 = []
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in prims2:
            if s_ion.mass >= s_src.mass:
                continue
            de2 = e_cache[s_ion.wl_key] + e_cache[s_neut.wl_key] - nodes[src_nid]["e_theta"]
            if -0.25 <= de2 <= de_cap_d2:
                sc2.append((float(de2), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
        sc2.sort(key=lambda x: x[0])
        added = 0
        m_seen2 = set()
        for de2, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc2:
            if s_ion.mass in m_seen2:
                continue
            dst_nid = _reg_node(s_ion, depth=2)
            if dst_nid == src_nid:
                continue
            ek = (src_nid, dst_nid, ptype)
            if ek in seen_e:
                continue
            seen_e.add(ek); m_seen2.add(s_ion.mass)
            dag_edges.append({
                "src": src_nid, "dst": dst_nid, "ptype": ptype, "pidx": PRIM_IDX[ptype],
                "ts_ring_size": int(ts_ring),
                "de": de2, "ie_diff": _ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk),
                "neut_atoms": s_neut.n_atoms_tot, "depth": 1,
                "rc_emb": _make_rc_emb(s_src, s_ion, rc_src, rc_ion),
            })
            if dst_nid not in d2_nids and nodes[dst_nid]["depth"] == 2:
                d2_nids.append(dst_nid)
            added += 1
            if added >= k_d2_per_parent:
                break

    # --- Depth 2 -> 3: Tertiary Cleavages of Top Secondary Ions ---
    for src_nid in d2_nids[:k_d3_parents]:
        s_src = sp_by_nid[src_nid]
        if len(s_src.z) < 4:
            continue
        prims3 = enumerate_primitives(s_src, max_edges=180)
        if not prims3:
            continue
        _score_species([x[1] for x in prims3] + [x[2] for x in prims3])
        sc3 = []
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in prims3:
            if s_ion.mass >= s_src.mass:
                continue
            de3 = e_cache[s_ion.wl_key] + e_cache[s_neut.wl_key] - nodes[src_nid]["e_theta"]
            if -0.25 <= de3 <= de_cap_d2:
                sc3.append((float(de3), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
        sc3.sort(key=lambda x: x[0])
        added = 0
        m_seen3 = set()
        for de3, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc3:
            if s_ion.mass in m_seen3:
                continue
            dst_nid = _reg_node(s_ion, depth=3)
            if dst_nid == src_nid:
                continue
            ek = (src_nid, dst_nid, ptype)
            if ek in seen_e:
                continue
            seen_e.add(ek); m_seen3.add(s_ion.mass)
            dag_edges.append({
                "src": src_nid, "dst": dst_nid, "ptype": ptype, "pidx": PRIM_IDX[ptype],
                "ts_ring_size": int(ts_ring),
                "de": de3, "ie_diff": _ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk),
                "neut_atoms": s_neut.n_atoms_tot, "depth": 2,
                "rc_emb": _make_rc_emb(s_src, s_ion, rc_src, rc_ion),
            })
            added += 1
            if added >= k_d3_per_parent:
                break

    return {
        "id": mol_id, "smi": smi, "m0_mass": root_sp.mass,
        "s0": float(max(3 * root_sp.n_atoms_tot - 6, 3)),
        "nodes": nodes, "d0_edges": d0_edges, "dag_edges": dag_edges,
    }


def evaluate_phase0_coverage(dag: dict, obs: np.ndarray) -> dict:
    """Measure exact TIC coverage, Top-5/Top-10 coverage, and Base Peak coverage (including natural isotopes)."""
    obs_f = obs.astype(np.float32)
    if obs_f.max() <= 0:
        return {"tic_cov": 0.0, "top5_cov": 0.0, "top10_cov": 0.0, "bp_hit": 0}
    obs_f = obs_f / obs_f.max()
    cov_mask = np.zeros(1000, dtype=bool)
    for nd in dag["nodes"]:
        m = int(nd["mass"])
        if 1 <= m <= 1000:
            for dm, w in enumerate(v3._isotope_kernel(nd["cnts"])):
                if w > 0.01 and (m - 1 + dm) < 1000:
                    cov_mask[m - 1 + dm] = True

    tic_cov = float(obs_f[cov_mask].sum() / max(float(obs_f.sum()), 1e-8))
    bp_idx = int(np.argmax(obs_f))
    bp_hit = int(cov_mask[bp_idx])
    top5 = [i for i in np.argsort(-obs_f)[:5] if obs_f[i] >= 0.02]
    top10 = [i for i in np.argsort(-obs_f)[:10] if obs_f[i] >= 0.02]
    top5_cov = float(np.mean([cov_mask[i] for i in top5])) if top5 else 0.0
    top10_cov = float(np.mean([cov_mask[i] for i in top10])) if top10 else 0.0
    return {"tic_cov": tic_cov, "top5_cov": top5_cov, "top10_cov": top10_cov, "bp_hit": bp_hit}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    print(f"=== [Phase 0 Gate Audit: Lightweight Integer-Graph DAG + Frozen E_theta Beam Pruning ({device})] ===", flush=True)

    # Load frozen Layer 1 UniversalSpeciesThermoNet (seed2_dim224)
    ck = torch.load(exp_dir / "universal_species_thermonet_seed2_dim224.pt", map_location="cpu", weights_only=False)
    l1_model = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=224, n_layers=6, dropout=0.12).to(device)
    l1_model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
    l1_model.eval()

    va300 = pickle.load(open(exp_dir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(exp_dir / "adiab_bench51.pkl", "rb"))

    dag_db = {}
    stats = {"unseen300": [], "blind50": []}

    for split_name, src_db in (("unseen300", va300), ("blind50", be51)):
        t_s = time.time()
        n_ok = 0
        for mid, d in src_db.items():
            dag = build_pruned_dag_for_molecule(mid, d["smi"], l1_model, device)
            if dag is None:
                continue
            dag["split"] = d.get("split", split_name)
            dag["obs"] = d["obs"].astype(np.float32)
            dag_db[mid] = dag
            n_ok += 1
            if split_name == "unseen300" or d.get("split") == "bench50":
                cov = evaluate_phase0_coverage(dag, d["obs"])
                cov["n_nodes"] = len(dag["nodes"]); cov["n_edges"] = len(dag["dag_edges"])
                stats[split_name].append(cov)
            if n_ok % 50 == 0:
                print(f"    [{split_name}] {n_ok}/{len(src_db)} mols in {time.time()-t_s:.1f}s ({n_ok/max(time.time()-t_s,0.1):.1f} mol/s)", flush=True)
        dt = time.time() - t_s
        arr = stats[split_name]
        print(
            f"  [{split_name:9s}] {n_ok:3d} mols in {dt:.1f}s ({n_ok/max(dt,0.1):.1f} mol/s) | "
            f"Nodes={np.mean([x['n_nodes'] for x in arr]):.1f} Edges={np.mean([x['n_edges'] for x in arr]):.1f} | "
            f"TIC_Cov={np.mean([x['tic_cov'] for x in arr])*100:.2f}% | "
            f"Top5={np.mean([x['top5_cov'] for x in arr])*100:.2f}% | "
            f"Top10={np.mean([x['top10_cov'] for x in arr])*100:.2f}% | "
            f"BP_Hit={sum(x['bp_hit'] for x in arr)}/{len(arr)} ({np.mean([x['bp_hit'] for x in arr])*100:.1f}%)",
            flush=True,
        )

    # Diagnostic Pathway Audit on Real_d9_THCO, Ref_d8_THCO, Real_HHCH!
    diag = {}
    for mid, key_mzs in (("Real_d9_THCO", [356, 314, 313, 299, 297, 271, 231, 43]),
                         ("Ref_d8_THCO", [356, 314, 313, 299, 297, 271, 231, 43]),
                         ("Real_HHCH", [330, 315, 273, 260, 259, 193, 43])):
        dag = dag_db[mid]
        cov = evaluate_phase0_coverage(dag, dag["obs"])
        by_m = defaultdict(list)
        for e in dag["dag_edges"]:
            m_dst = dag["nodes"][e["dst"]]["mass"]
            m_src = dag["nodes"][e["src"]]["mass"]
            by_m[m_dst].append((e["depth"] + 1, m_src, e["ptype"], round(e["de"], 2), dag["nodes"][e["dst"]]["is_ee"]))
        found = {}
        print(f"\n  [Phase 0 Pathway Audit: {mid}] TIC_Cov={cov['tic_cov']*100:.1f}% | Top5={cov['top5_cov']*100:.1f}% | Nodes={len(dag['nodes'])} Edges={len(dag['dag_edges'])}", flush=True)
        for m in key_mzs:
            if m == dag["m0_mass"]:
                found[m] = "ROOT M+•"
            elif m in by_m:
                best_p = sorted(by_m[m], key=lambda x: (x[0], x[3]))[:2]
                found[m] = best_p
            else:
                found[m] = "MISSING"
            print(f"    m/z {m:3d}: {found[m]}", flush=True)
        diag[mid] = {"tic_cov": round(cov["tic_cov"] * 100, 2), "top5_cov": round(cov["top5_cov"] * 100, 2), "pathways": {str(k): v for k, v in found.items()}}

    out_pkl = exp_dir / "phase0_dag_351mols.pkl"
    pickle.dump(dag_db, open(out_pkl, "wb"))

    rep = {
        "unseen300": {
            "n": len(stats["unseen300"]),
            "tic_cov_pct": round(float(np.mean([x["tic_cov"] for x in stats["unseen300"]])) * 100, 2),
            "top5_cov_pct": round(float(np.mean([x["top5_cov"] for x in stats["unseen300"]])) * 100, 2),
            "top10_cov_pct": round(float(np.mean([x["top10_cov"] for x in stats["unseen300"]])) * 100, 2),
            "bp_hit_pct": round(float(np.mean([x["bp_hit"] for x in stats["unseen300"]])) * 100, 2),
            "mean_nodes": round(float(np.mean([x["n_nodes"] for x in stats["unseen300"]])), 1),
            "mean_edges": round(float(np.mean([x["n_edges"] for x in stats["unseen300"]])), 1),
        },
        "blind50": {
            "n": len(stats["blind50"]),
            "tic_cov_pct": round(float(np.mean([x["tic_cov"] for x in stats["blind50"]])) * 100, 2),
            "top5_cov_pct": round(float(np.mean([x["top5_cov"] for x in stats["blind50"]])) * 100, 2),
            "top10_cov_pct": round(float(np.mean([x["top10_cov"] for x in stats["blind50"]])) * 100, 2),
            "bp_hit_pct": round(float(np.mean([x["bp_hit"] for x in stats["blind50"]])) * 100, 2),
        },
        "diagnostic_molecules": diag,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_json = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\phase0_dag_coverage_gate_report.json")
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== Phase 0 Gate Audit DONE in {time.time()-t0:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
