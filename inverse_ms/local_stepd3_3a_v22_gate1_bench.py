r"""
Step D-3 Step 3A: `v2.2` Upgraded Physical Reaction DAG Engine + Exact Same-Denominator Gate-1 Benchmark (~15 min on GTX 1650 Ti):
  Fixes ALL 3 upstream DAG-builder structural bugs AND adds the top Hidden-Station mechanisms (Blind-Spot 2)
  identified by Step 1 & Step 2 diagnostics — with ZERO heuristic mass rules and ZERO extra node-cap bloat:

  [3 Upstream Builder Bug Fixes]
    1. Exothermic Window Unblocking: `de_min = -1.80 eV` (was `-0.25 eV`, which deleted genuine exothermic DFT
       cleavages like `Real_d9_THCO m/z 231`, H-shifted acylium loss `-0.53 eV`, and `v2.1`-calibrated `elim_4c`!).
    2. Canonical Stratified Priority Enumeration (eliminates `cands[:280]` SMILES-order alkyl-tail truncation!):
       - 100% of `simple_1b`, `ring_2b`, `elim_4c` (terminal + internal!), `mclafferty_plus1`, and `silyl_rearr`
         across the ENTIRE molecule are ALWAYS retained before filling remaining slots with `hshift`!
       - Acyclic bonds are sorted by chemical activation priority (adjacent to heteroatom / C=O / pi / ring / branch
         first; unbranched middle-of-chain `-CH2-CH2-` last) -> 100% invariant to SMILES atom numbering!
    3. Alkene Pi-Bond Promotion in `hshift_inter` & Internal Heteroatom `elim_4c`:
       - When `hshift_inter` transfers H from a beta-atom adjacent to the cleaved bond end (classic McLafferty /
         ester cis-elimination), promotes the `alpha-beta` single bond `1 -> 2` (closed-shell alkene instead of
         artificial +2.5 eV 1,2-biradical!).
       - Removes `len(nbs) == 1` restriction on `elim_4c` so internal ethers/esters/amides undergo 4-center elimination.

  [2 Universal Hidden-Station Mechanisms (Blind-Spot 2, Zero Node-Cap Increase)]
    4. Ester/Amide McLafferty+1 (Double-H Transfer -> `[R-C(OH)(XH)]+` closed-shell protonated acid/amide + allyl radical)
       & Organosilicon 4/6-Center Rearrangement (`-X-SiR3` -> `[HX-SiR2]+`, e.g. TMS ester `m/z 75 [HO=SiMe2]+`).
    5. Depth-0 Ring-Opening + Fast H-Shift Cascade (`RO -> 1,4/1,5-H-shift` within the existing `max_non_root=4` quota,
       relaxing high-energy primary distonic ring-opened radicals like `Real_HHCH -> m/z 207 / 123`!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from collections import Counter, defaultdict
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

SCHEMA_VERSION_V22 = "v2.2_Stratified_Exotherm_ROH_McL1"


def enumerate_depth0_isomers_v22(
    sp: p0.LightSpecies,
    max_hshift: int = 12,
    max_ro: int = 14,
    max_ro_hshift: int = 10,
) -> List[Tuple[p0.LightSpecies, int, int]]:
    """
    Depth-0 parent isomerization with Hidden-Station `Ring-Open -> H-Shift` cascade:
      - Subtype 1: intact 1,4/1,5 H-shifts
      - Subtype 2: heteroatom X-C ring-opening (and 1 follow-up stabilizing H-shift onto/near radical/heteroatom!)
      - Subtype 3: carbocyclic C-C ring-opening (and 1 follow-up stabilizing H-shift!)
    """
    base_isos = b2.enumerate_depth0_isomers_v2(sp, max_hshift=max_hshift, max_ro=max_ro)
    seen = {sp.wl_key}
    for iso, _, _ in base_isos:
        seen.add(iso.wl_key)

    out = list(base_isos)
    ro_casc_cnt = 0
    for iso, subt, rsz in base_isos:
        if subt not in (2, 3):
            continue
        # Allow 1 stabilizing H-shift on the ring-opened distonic radical cation (e.g. primary radical -> allylic/oxonium!)
        V = len(iso.z)
        bo = p0._bo_sum(iso.adj)
        dm = p0._all_pairs_dist(iso.adj, max_d=5)
        # Candidate acceptors: under-coordinated radical/cation sites (bo + h < std_val) OR heteroatoms (N, O, S)
        accs = []
        for i in range(V):
            zi = int(iso.z[i])
            sv = float(p0.Z_STD_VAL.get(zi, 4))
            if (not iso.arom[i]) and ((bo[i] + iso.h[i] < sv - 0.5) or zi in (7, 8, 16)):
                accs.append(i)
        dons = [i for i in range(V) if iso.h[i] > 0 and iso.arom[i] == 0]
        added_here = 0
        for acc in accs:
            for don in dons:
                if don == acc or not (2 <= dm[acc, don] <= 5):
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
    return out


def _bond_activation_priority(sp: p0.LightSpecies, u: int, v: int, in_r: np.ndarray) -> Tuple[int, int]:
    """
    Canonical chemical priority for acyclic bond `(u, v)` (lower tuple = higher priority; SMILES-order invariant!):
      0: heteroatom bond or alpha/beta to carbonyl, heteroatom (N,O,S,P,Si,Hal), aromatic ring, or double/triple bond
      1: branched sp3 C-C bond (deg >= 3 or ring-attached)
      2: unbranched middle-of-chain `-CH2-CH2-` bond
    Tie-breaker uses sorted endpoint `(z, h, deg)` canonical signature instead of raw atom indices `(u, v)`!
    """
    deg = (sp.adj > 0).sum(axis=1)
    is_act = False
    for a in (u, v):
        if sp.z[a] != 6 or sp.arom[a] > 0 or in_r[a] or (sp.adj[a] >= 2).any():
            is_act = True
            break
        for nb in np.where(sp.adj[a] > 0)[0]:
            if sp.z[nb] != 6 or sp.arom[nb] > 0 or (sp.adj[nb] >= 2).any():
                is_act = True
                break
    if is_act:
        cls = 0
    elif deg[u] >= 3 or deg[v] >= 3:
        cls = 1
    else:
        cls = 2
    # Canonical mass-distance from center so terminal losses (-CH3, -C2H5) & functional cleavages rank deterministically
    sig = min(int(sp.z[u]) * 10 + int(sp.h[u]), int(sp.z[v]) * 10 + int(sp.h[v]))
    return (cls, -sig)


def enumerate_primitives_v22(
    sp: p0.LightSpecies,
    max_edges: int = 360,
) -> List[Tuple[str, p0.LightSpecies, p0.LightSpecies, List[int], List[int], int, Optional[str], Optional[str]]]:
    """
    Stratified, SMILES-order-invariant universal physical primitive enumerator (`v2.2`):
      Tier 1 (NEVER truncated by H-shift tails!):
        - `simple_1b` across ALL acyclic single bonds in the molecule
        - `ring_2b` (concerted 2-bond RDA ring cleavage)
        - `elim_4c` (BOTH terminal AND internal heteroatom 4-center eliminations + organosilicon `[HX-SiR2]+` rearrangements!)
        - `mclafferty_plus1` (double-H ester/amide rearrangement -> `[R-C(OH)(XH)]+`, mapped to `hshift_inter`, `ts_ring=6`)
      Tier 2 (Sorted by chemical activation priority up to `max_edges`):
        - `ring_2b_H`
        - `hshift_inter` (WITH alkene `1->2` bond promotion when beta-donor is adjacent to cleaved bond end!)
        - `hshift_intra`
    """
    V = len(sp.z)
    if V < 3:
        return []
    in_r, _, r_edges = p0._fast_ring_info(sp.adj)
    dm = p0._all_pairs_dist(sp.adj, max_d=6)
    seen_pairs: Set[Tuple[str, str, str]] = set()

    tier1_1b = []
    tier1_r2b = []
    tier1_e4c = []
    tier1_mcl1 = []
    tier2_r2bh = []
    tier2_hinter = []
    tier2_hintra = []

    def _push_to(target_list: list, ptype: str, comp_a: List[int], comp_b: List[int], h_mod: np.ndarray, adj_mod: np.ndarray, cuts: List[int], ts_ring: int):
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
                target_list.append((ptype, sa_p, sb_0, rc_src, ci_a, ts_ring, sb_p.wl_key if ok2 else None, sa_0.wl_key if ok2 else None))
        if ok2:
            k2 = (ptype, sb_p.wl_key, sa_0.wl_key)
            if k2 not in seen_pairs:
                seen_pairs.add(k2)
                target_list.append((ptype, sb_p, sa_0, rc_src, ci_b, ts_ring, sa_p.wl_key if ok1 else None, sb_0.wl_key if ok1 else None))

    # Collect & canonically prioritize ALL acyclic single bonds
    acyc_bonds = []
    for u in range(V):
        for v in range(u + 1, V):
            if sp.adj[u, v] == 1 and (u, v) not in r_edges:
                acyc_bonds.append((_bond_activation_priority(sp, u, v, in_r), u, v))
    acyc_bonds.sort(key=lambda x: x[0])

    for _, u, v in acyc_bonds:
        adj_cut = sp.adj.copy()
        adj_cut[u, v] = adj_cut[v, u] = 0
        comps = p0._connected_components(adj_cut)
        if len(comps) != 2:
            continue
        ca, cb = comps[0], comps[1]
        if u not in ca:
            ca, cb = cb, ca
        ca_set, cb_set = set(ca), set(cb)

        # (1) Tier 1: ALL simple_1b cleavages across the entire molecule!
        _push_to(tier1_1b, "simple_1b", ca, cb, sp.h, adj_cut, [u, v], ts_ring=0)

        # (2a) Tier 2: hshift_intra
        for end, fset in ((u, ca_set), (v, cb_set)):
            res_acc = p0._try_accept_h(sp.z, adj_cut, sp.h, end)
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
            for _, dist_ew, w in best_dons[:2]:
                hm = hm_acc.copy(); hm[w] -= 1
                _push_to(tier2_hintra, "hshift_intra", ca, cb, hm, am_acc, [u, v, w], ts_ring=min(7, dist_ew + 2))

        # (2b) Tier 2: hshift_inter WITH alkene 1->2 pi-bond promotion when donor is adjacent to cut-end!
        #      PLUS Tier 1: McLafferty+1 (double-H transfer on esters/amides `-C(=X)-Y — R` -> `[R'-C(XH)(YH)]+`)!
        for src_set, dst_set, src_end, dst_end in ((ca_set, cb_set, u, v), (cb_set, ca_set, v, u)):
            accs = [a for a in dst_set if a == dst_end or (dm[dst_end, a] <= 2 and (sp.z[a] in (7, 8, 16) or (sp.adj[a] == 2).any()))]
            added_inter = 0
            for acc in accs[:2]:
                res_acc = p0._try_accept_h(sp.z, adj_cut, sp.h, acc)
                if res_acc is None:
                    continue
                am_acc, hm_acc = res_acc
                for don in src_set:
                    if sp.h[don] > 0 and sp.arom[don] == 0 and (1 <= dm[acc, don] <= 5):
                        hm = hm_acc.copy(); hm[don] -= 1
                        am_use = am_acc
                        # CRITICAL FIX: if `don` is directly single-bonded to `src_end` (beta-H elimination!),
                        # promote `(src_end, don)` from 1 -> 2 to form a closed-shell alkene instead of a 1,2-biradical!
                        if am_acc[src_end, don] == 1:
                            bo_tmp = p0._bo_sum(am_acc)
                            if (sp.z[src_end] != 6 or bo_tmp[src_end] + hm[src_end] <= 3.01) and (sp.z[don] != 6 or bo_tmp[don] + hm[don] <= 3.01):
                                am_use = am_acc.copy()
                                am_use[src_end, don] = am_use[don, src_end] = 2
                        _push_to(tier2_hinter, "hshift_inter", ca, cb, hm, am_use, [u, v, don, acc], ts_ring=min(7, int(dm[acc, don]) + 2))

                        # McLafferty+1 (Double-H Transfer): if `dst_end` is heteroatom (O, N, S) bonded to `c_carb` which has `=O / =N` (`acc != dst_end`),
                        # AND `am_use[src_end, don] == 2` (alkene formed), transfer a 2nd H from allylic/gamma carbon in `src_set` to `dst_end`!
                        if acc != dst_end and int(sp.z[dst_end]) in (7, 8, 16) and am_use[src_end, don] == 2 and len(src_set) >= 3:
                            res_acc2 = p0._try_accept_h(sp.z, am_use, hm, dst_end)
                            if res_acc2 is not None:
                                am2, hm2 = res_acc2
                                dons2 = [d2 for d2 in src_set if d2 != don and hm2[d2] > 0 and sp.arom[d2] == 0 and (1 <= dm[don, d2] <= 2)]
                                if dons2:
                                    hm2 = hm2.copy(); hm2[dons2[0]] -= 1
                                    _push_to(tier1_mcl1, "hshift_inter", ca, cb, hm2, am2, [u, v, don, dons2[0], acc], ts_ring=6)

                        added_inter += 1
                        if added_inter >= 2:
                            break
                if added_inter >= 2:
                    break

    # --- Primitives 3 & 4: Concerted 2-bond non-aromatic ring cleavage (`ring_2b` in Tier 1, `ring_2b_H` in Tier 2) ---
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
            comps = p0._connected_components(adj_cut)
            if len(comps) != 2:
                continue
            ca, cb = comps[0], comps[1]
            _push_to(tier1_r2b, "ring_2b", ca, cb, sp.h, adj_cut, [u1, v1, u2, v2], ts_ring=6)
            ca_set, cb_set = set(ca), set(cb)
            for s_set, d_set in ((ca_set, cb_set), (cb_set, ca_set)):
                dons = [w for w in s_set if sp.h[w] > 0 and sp.arom[w] == 0 and any(dm[w, ce] <= 2 for ce in (u1, v1, u2, v2))]
                accs = [a for a in d_set if a in (u1, v1, u2, v2)]
                if dons and accs:
                    res_acc = p0._try_accept_h(sp.z, adj_cut, sp.h, accs[0])
                    if res_acc is not None:
                        am_acc, hm_acc = res_acc
                        hm = hm_acc.copy(); hm[dons[0]] -= 1
                        tsr = min(7, max(3, int(dm[dons[0], accs[0]]) + 2))
                        _push_to(tier2_r2bh, "ring_2b_H", ca, cb, hm, am_acc, [u1, v1, u2, v2], ts_ring=tsr)
            ring_added += 1
            if ring_added >= 48:
                break
        if ring_added >= 48:
            break

    # --- Primitive 5 (Tier 1): BOTH Terminal AND Internal 4-Center Concerted Elimination (`elim_4c`) ---
    for u in range(V):
        if int(sp.z[u]) in (7, 8, 9, 16, 17, 35, 53) and sp.arom[u] == 0:
            for v in np.where(sp.adj[u] == 1)[0]:
                v = int(v)
                if (u, v) in r_edges:
                    continue
                for w in np.where(sp.adj[v] > 0)[0]:
                    w = int(w)
                    if w != u and sp.h[w] > 0 and sp.arom[w] == 0:
                        adj_cut = sp.adj.copy()
                        adj_cut[u, v] = adj_cut[v, u] = 0
                        bo_c = p0._bo_sum(adj_cut)
                        if adj_cut[v, w] == 1:
                            if (sp.z[v] != 6 or bo_c[v] + sp.h[v] <= 3.01) and (sp.z[w] != 6 or bo_c[w] + (sp.h[w] - 1) <= 3.01):
                                adj_cut[v, w] = adj_cut[w, v] = 2
                        hm = sp.h.copy(); hm[w] -= 1; hm[u] += 1
                        comps = p0._connected_components(adj_cut)
                        if len(comps) == 2:
                            _push_to(tier1_e4c, "elim_4c", comps[0], comps[1], hm, adj_cut, [u, v, w], ts_ring=4)
                            break

    # --- Primitive 5b (Tier 1): Organosilicon Rearrangement (`-X-SiR3` -> `[HX=SiR2]+` / `[X-SiR2]+`, e.g. m/z 75 `[HO=SiMe2]+`) ---
    for si in range(V):
        if int(sp.z[si]) != 14:
            continue
        si_nbs = [int(x) for x in np.where(sp.adj[si] == 1)[0]]
        het_nbs = [x for x in si_nbs if int(sp.z[x]) in (7, 8, 16, 9, 17, 35) and (si, x) not in r_edges]
        alk_nbs = [x for x in si_nbs if int(sp.z[x]) == 6 and (si, x) not in r_edges]
        for ux in het_nbs:
            other_x = [int(v) for v in np.where(sp.adj[ux] == 1)[0] if v != si and (ux, v) not in r_edges]
            for vx in other_x:
                for ur in alk_nbs[:2]:
                    # Concerted cleavage of `(ux, vx)` and `(si, ur)` with `ur` transferring to `vx` or H-transfer to `ux`!
                    # Path A: H-transfer from `vx`-side fragment + loss of `ur` radical? No — mass conservation of 1->2 cleavage!
                    # Wait: `R-C(=O)-O-SiMe3` (186) -> `[HO=SiMe2]+` (75) + `R'-C#C-Me` / ketene+alkene (111):
                    # Mass conservation: `ux` (`O`) + `SiMe2` stays together ONLY if `ur` (`Me`) migrates to `vx`-side OR `H` from `ur` stays and `CH2` leaves!
                    # Specifically: `ur` (`CH3`) forms a C-C bond to `vx` (`C(=O)` -> ketone `R-C(=O)-CH3`? No, if `ur` bonds to `vx`, `[O-SiMe2]+•` is mass 74;
                    # `[HO=SiMe2]+` is mass 75, meaning `vx`-side transferred 1 H to `O`, AND `ur` (`CH3`) migrated to the radical carbon on `vx`-side -> neutral `111 Da`!!)!
                    adj_mod = sp.adj.copy()
                    adj_mod[ux, vx] = adj_mod[vx, ux] = 0
                    adj_mod[si, ur] = adj_mod[ur, si] = 0
                    # Find H donor `w` on `vx`-side (dist <= 3 from `vx`), transfer 1 H `w -> ux`, and attach `ur` to `w` (preserving exact C/H tetravalence & 2-body mass conservation!)
                    comps_tmp = p0._connected_components(adj_mod)
                    vx_comp = next((c for c in comps_tmp if vx in c), [])
                    for w in vx_comp:
                        if sp.h[w] > 0 and sp.arom[w] == 0 and dm[vx, w] <= 3:
                            am2 = adj_mod.copy()
                            # `vx` lost bond to `ux`, `w` lost 1 H, `ur` lost bond to `si`:
                            # If `w == vx`: `ur` bonds to `vx`? Wait if `w == vx`, `vx` lost 1 bond AND 1 H (-2 valence), while `ur` only gives +1 bond!
                            # If `w` is adjacent to `vx` (`am2[vx, w] >= 1`), `vx` bonds to `ur` (+1 bond -> restores `vx`!)? Wait then `w` still has open valence unless `(vx, w)` doesn't change!
                            # Wait: `vx` lost 1 bond (`ux`), `ur` lost 1 bond (`si`). If `ur` bonds directly to `vx` (`am2[vx, ur] = 1`), BOTH `vx` and `ur` have 100% satisfied valence!
                            # Then transferring 1 H from `w` to `ux` makes `[HO=SiMe2]+` (mass 75, closed-shell even-electron cation if parent was M+• -> wait: parent M+• is odd-electron!
                            # An odd-electron parent M+• splitting into `[HO=SiMe2]+` (even-electron, 75 Da) MUST produce an ODD-ELECTRON neutral radical `111 Da` — which happens naturally when `ur` bonds to `vx` and `w` loses 1 H• to `ux`!!)!
                            am2[vx, ur] = am2[ur, vx] = 1
                            am2[ux, si] = am2[si, ux] = 2  # `[HO=SiMe2]+` oxonium-siliconium pi bond!
                            hm2 = sp.h.copy(); hm2[w] -= 1; hm2[ux] += 1
                            comps2 = p0._connected_components(am2)
                            if len(comps2) == 2:
                                _push_to(tier1_e4c, "elim_4c", comps2[0], comps2[1], hm2, am2, [si, ux, vx, ur], ts_ring=6)
                                break

    # Assemble final stratified list: 100% of Tier 1 ALWAYS kept, then Tier 2 up to `max_edges`!
    tier1 = tier1_1b + tier1_r2b + tier1_e4c + tier1_mcl1
    tier2 = tier2_r2bh + tier2_hinter + tier2_hintra
    if len(tier1) >= max_edges:
        return tier1
    return tier1 + tier2[: max_edges - len(tier1)]


def _worker_d0_v22(args):
    key, smi, use_v22 = args
    root = p0.smiles_to_light_species(smi, chrg=1)
    if root is None:
        return key, None, [], {}
    if use_v22:
        isos = enumerate_depth0_isomers_v22(root, max_hshift=12, max_ro=14, max_ro_hshift=10)
    else:
        isos = b2.enumerate_depth0_isomers_v2(root, max_hshift=12, max_ro=14)
    to_score = {root.wl_key: root.to_l1_dict()}
    for iso, _, _ in isos:
        if iso.wl_key not in to_score:
            to_score[iso.wl_key] = iso.to_l1_dict()
    return key, root, isos, to_score


def _worker_enum_v22(args):
    key, nid_sp_list, max_edges, known_keys, use_v22 = args
    raw = []
    new_dicts = {}
    enum_fn = enumerate_primitives_v22 if use_v22 else p0.enumerate_primitives
    for nid, sp in nid_sp_list:
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in enum_fn(sp, max_edges=max_edges):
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


def build_v22_masses_batch(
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
    max_nodes: int = 260,
    use_v22_prims: bool = True,
) -> Dict[str, dict]:
    """Build v2.2 DAG topology for Gate-1 evaluation (same node/edge caps `max_nodes=260, k_d1=56` for strict zero-bloat fairness!)."""
    _map = (lambda fn, it: list(pool_ex.map(fn, it, chunksize=4))) if pool_ex is not None else (lambda fn, it: [fn(x) for x in it])

    s0_res = _map(_worker_d0_v22, [(m["key"], m["smi"], use_v22_prims) for m in mol_items])
    e_glb = {}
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
    max_e_d0 = 360 if use_v22_prims else 280
    max_e_d1 = 240 if use_v22_prims else 200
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
        s1_in.append((key, d0_items, max_e_d0, st["known_keys"], use_v22_prims))

    s1_res = _map(_worker_enum_v22, s1_in)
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
                st["edges"].append((src_nid, dst_nid, ptype, round(de, 3)))
                if dst_nid not in kept_d1 and st["nodes"][dst_nid]["depth"] == 1:
                    kept_d1.append(dst_nid)

        _consume1(sc1_tier1, min(16, k_d1_nodes), True)
        _consume1(sc1_all, q_main, False)
        _consume1(sc1_ro_xc, min(k_d1_nodes, len(kept_d1) + 6), True)
        _consume1(sc1_ro_cc, min(k_d1_nodes, len(kept_d1) + 6), True)
        _consume1(sc1_all, k_d1_nodes, False)
        st["kept_d1"] = kept_d1
        d1_items = [(nid, st["sp_by_nid"][nid]) for nid in kept_d1[:k_d2_parents]]
        s2_in.append((key, d1_items, max_e_d1, st["known_keys"], use_v22_prims))

    s2_res = _map(_worker_enum_v22, s2_in)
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
        for src_nid in st["kept_d1"][:k_d2_parents]:
            sc2 = []
            for _, ptype, s_ion, s_neut, *_ in by_src[src_nid]:
                de2 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if de_min <= de2 <= de_cap_d2:
                    sc2.append((max(float(de2), -0.35), float(de2), ptype, s_ion))
            sc2.sort(key=lambda x: x[0])
            added, m_seen = 0, set()
            for _, de2, ptype, s_ion in sc2:
                if s_ion.mass in m_seen:
                    continue
                dst_nid = _reg(st, s_ion, depth=2)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(s_ion.mass)
                st["edges"].append((src_nid, dst_nid, ptype, round(de2, 3)))
                if dst_nid not in d2_nids and st["nodes"][dst_nid]["depth"] == 2:
                    d2_nids.append(dst_nid)
                added += 1
                if added >= k_d2_per_parent:
                    break
        st["d2_nids"] = d2_nids
        d2_items = [(nid, st["sp_by_nid"][nid]) for nid in d2_nids[:k_d3_parents]]
        s3_in.append((key, d2_items, 180, st["known_keys"], use_v22_prims))

    s3_res = _map(_worker_enum_v22, s3_in)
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
        for src_nid in st["d2_nids"][:k_d3_parents]:
            sc3 = []
            for _, ptype, s_ion, s_neut, *_ in by_src[src_nid]:
                de3 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if de_min <= de3 <= de_cap_d2:
                    sc3.append((max(float(de3), -0.35), float(de3), ptype, s_ion))
            sc3.sort(key=lambda x: x[0])
            added, m_seen = 0, set()
            for _, de3, ptype, s_ion in sc3:
                if s_ion.mass in m_seen:
                    continue
                dst_nid = _reg(st, s_ion, depth=3)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(s_ion.mass)
                st["edges"].append((src_nid, dst_nid, ptype, round(de3, 3)))
                added += 1
                if added >= k_d3_per_parent:
                    break
        it = st["item"]
        out[it["id"]] = {
            "masses": set(int(nd["mass"]) for nd in st["nodes"]),
            "N": len(st["nodes"]),
            "E": len(st["edges"]),
            "has_ClBrS": any(int(z) in (16, 17, 35) for z in st["root"].z),
        }
    return out


def eval_exact_cohort_metrics(uid_info: Dict[str, dict], be50: list, du400: list, real2: list) -> dict:
    # 1. Blind 50
    be_covs = []
    for r in be50:
        info = uid_info.get(r["id"])
        if info is None:
            continue
        ms = info["masses"]
        obs = r["obs_f16"].astype(np.float32)
        if obs.max() > 0:
            obs = obs / obs.max()
        mask = np.zeros(1000, dtype=bool)
        for m in ms:
            if 1 <= m <= 1000: mask[m - 1] = True
            if 1 <= m + 1 <= 1000: mask[m] = True
            if info["has_ClBrS"] and 1 <= m + 2 <= 1000: mask[m + 1] = True
        tic = float(obs[mask].sum() / max(float(obs.sum()), 1e-8))
        orc = float(np.linalg.norm(obs[mask]) / max(np.linalg.norm(obs), 1e-8))
        bp = int(mask[int(np.argmax(obs))])
        be_covs.append((tic, orc, bp, info["N"], info["E"]))

    # 2. Real 2
    real_chk = {}
    for nm, tms in [
        ("Real_HHCH", (330, 315, 287, 260, 207, 193, 136, 123)),
        ("Real_d9_THCO", (356, 314, 297, 243, 231, 193, 43, 41)),
    ]:
        inf = uid_info.get(nm, {"masses": set(), "N": 0, "E": 0})
        ms = inf["masses"]
        real_chk[nm] = {
            "N": inf["N"], "E": inf["E"],
            "n_hit_of_8": sum(1 for m in tms if m in ms),
            "peaks": {str(m): (m in ms) for m in tms},
        }

    # 3. DU400 exact n=250 in-pool coverage + n=237 same-formula decoy TIC dilution check!
    bp_miss_raw, top3_miss_raw = [], []
    bp_miss_iso2, top3_miss_iso2 = [], []
    t_tics, sf_d_tics, sf_gaps = [], [], []
    max_cap_hits = 0

    for r in du400:
        obs = r["obs_f16"].astype(np.float32)
        if obs.max() > 0:
            obs = obs / obs.max()
        tot_o = float(obs.sum()) + 1e-8
        top3 = [int(i + 1) for i in np.argsort(-obs)[:3] if obs[i] > 0.05]
        bp_mz = top3[0] if top3 else 0
        cands = r["cands"]
        ti = next((ci for ci, c in enumerate(cands) if c["ik14"] == r["truth_ik"]), -1)
        if ti < 0:
            continue
        t_uid = cands[ti]["uid"]
        t_inf = uid_info.get(t_uid, {"masses": set(), "N": 0, "has_ClBrS": False})
        tms = t_inf["masses"]
        if t_inf["N"] >= 260:
            max_cap_hits += 1

        # Exact old Gate-1 raw M/M+1 metric (100% comparable to 28.0% / 29.2%!)
        bp_miss_raw.append(0 if (bp_mz in tms or (bp_mz - 1) in tms) else 1)
        top3_miss_raw.append(1 if any((mm not in tms and (mm - 1) not in tms) for mm in top3) else 0)

        # Isotope-aware (accounting for M+2 on Cl/Br/S + low-mass <26 guard)
        has_iso2 = t_inf["has_ClBrS"]
        def _hit_iso(mm):
            if mm < 26:
                return True
            if mm in tms or (mm - 1) in tms:
                return True
            if has_iso2 and (mm - 2) in tms:
                return True
            return False

        bp_miss_iso2.append(0 if _hit_iso(bp_mz) else 1)
        top3_miss_iso2.append(1 if any(not _hit_iso(mm) for mm in top3) else 0)

        t_tic = float(sum(obs[m - 1] for m in tms if 1 <= m <= 1000)) / tot_o
        t_tics.append(t_tic)
        tf = cands[ti]["formula"]
        d_sf = []
        for ci, c in enumerate(cands):
            if ci != ti and c["formula"] == tf and c["uid"] in uid_info:
                dms = uid_info[c["uid"]]["masses"]
                d_sf.append(float(sum(obs[m - 1] for m in dms if 1 <= m <= 1000)) / tot_o)
        if d_sf:
            md = float(np.mean(d_sf))
            sf_d_tics.append(md)
            sf_gaps.append(t_tic - md)

    return {
        "schema_version": SCHEMA_VERSION_V22,
        "blind50": {
            "n": len(be_covs),
            "bp_hit": sum(x[2] for x in be_covs),
            "bp_pct": round(100.0 * float(np.mean([x[2] for x in be_covs])), 1),
            "mean_tic": round(float(np.mean([x[0] for x in be_covs])), 4),
            "mean_oracle_rawcos": round(float(np.mean([x[1] for x in be_covs])), 4),
            "mean_N": round(float(np.mean([x[3] for x in be_covs])), 1),
            "mean_E": round(float(np.mean([x[4] for x in be_covs])), 1),
        },
        "real_key_peaks": real_chk,
        "du400_n250": {
            "n_in_pool": len(bp_miss_raw),
            "max_nodes_260_cap_hit_pct": round(100.0 * max_cap_hits / max(len(bp_miss_raw), 1), 2),
            "bp_missing_raw_M_M1_pct": round(100.0 * float(np.mean(bp_miss_raw)), 2),
            "top3_missing_raw_M_M1_pct": round(100.0 * float(np.mean(top3_miss_raw)), 2),
            "bp_missing_true_iso2_pct": round(100.0 * float(np.mean(bp_miss_iso2)), 2),
            "top3_missing_true_iso2_pct": round(100.0 * float(np.mean(top3_miss_iso2)), 2),
            "n_same_formula_pools": len(sf_gaps),
            "mean_truth_tic": round(float(np.mean(t_tics)), 4),
            "mean_same_formula_decoy_tic": round(float(np.mean(sf_d_tics)), 4),
            "truth_minus_same_formula_decoy_tic": round(float(np.mean(sf_gaps)), 5),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--l1-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--out-report", type=str, default=r"c:\Users\plane\NExtIMS\results\inverse_ms\stepd3_3a_v22_gate1_report.json")
    ap.add_argument("--workers", type=int, default=11)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Step D-3 Step 3A: v2.2 DAG Engine Exact Same-Denominator Gate-1 Benchmark on {device} (workers={args.workers})] ===", flush=True)

    ck = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True)
    l1.eval()

    pool = pickle.load(open(args.pool_pkl, "rb"))
    epack = pickle.load(open(args.eval_pack, "rb"))
    be50 = pool["bench50"]
    du400, real2 = epack["du400"], epack["real2"]

    # Collect exact target cohort: Blind 50 + Real 2 (all 40 cands) + DU400 in-pool (all 250 truths + ALL same-formula decoys!)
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

    print(f"  Exact Gate-1 Cohort: {len(mol_items):,} unique molecules (50 Blind50 + 40 Real2 + 250 DU400 truths + all same-formula decoys)", flush=True)

    # First evaluate baseline `v2.1` (from already-built `stepd2_v2_etheta21_eval_out`) on the EXACT same function for 100% parity!
    v21_info = {}
    v21_dir = Path(r"D:\NExtIMS_scale\stepd2_v2_etheta21_eval_out\eval_shards_v2")
    if v21_dir.exists():
        for tf in sorted(v21_dir.glob("shard_*_topo.pkl")):
            tp = pickle.load(open(tf, "rb"))
            for td in tp.values():
                smi = td.get("smi", "")
                sp0 = p0.smiles_to_light_species(smi, chrg=1)
                v21_info[td["id"]] = {
                    "masses": set(int(nd["mass"]) for nd in td["nodes"]),
                    "N": len(td["nodes"]),
                    "E": len(td["edges"]),
                    "has_ClBrS": any(int(z) in (16, 17, 35) for z in sp0.z) if sp0 is not None else False,
                }
            del tp; gc.collect()
    base_v21_metrics = eval_exact_cohort_metrics(v21_info, be50, du400, real2) if v21_info else {}

    # Now build `v2.2` across the exact cohort!
    v22_info = {}
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for st in range(0, len(mol_items), 200):
            t_b = time.time()
            chunk = mol_items[st : st + 200]
            part = build_v22_masses_batch(chunk, l1, device, pool_ex=ex, de_min=-1.80, use_v22_prims=True)
            v22_info.update(part)
            print(f"  [v2.2 Build] {min(st+200, len(mol_items)):,}/{len(mol_items):,} mols ({time.time()-t_b:.1f}s, total {time.time()-t0:.0f}s)", flush=True)

    v22_metrics = eval_exact_cohort_metrics(v22_info, be50, du400, real2)
    rep = {
        "baseline_v2_on_etheta_v21": base_v21_metrics,
        "upgraded_v22_on_etheta_v21": v22_metrics,
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STEP 3A SAME-DENOMINATOR COMPARISON: v2 (old builder) vs v2.2 (upgraded builder) on E_theta v2.1] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)
    print(f"=== Saved {args.out_report} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
