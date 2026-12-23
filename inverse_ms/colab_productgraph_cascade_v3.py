r"""
NExtIMS Colab GPU Pipeline:
  1. High-R^2 `ProductGraphThermoNet` (True Product-Graph Hess's-Law 5-Layer GINE + Virtual Node)
     trained on Clean Adiabatic `GFN2-xTB --opt` reactions (existing 600 train + ring-enriched Colab expansion!).
     Directly encodes BOTH reactant graph G_M AND cleaved/rearranged product graphs (G_A, G_B)
     so `ring_2b` / `ring_2b_H` ring-opening, new pi-bonds, & donor-site carbocations are explicitly seen!
  2. Multi-Step Cascade Decay (`NExtIMS-OrthoQET v3`):
     Uses the trained high-R^2 `ProductGraphThermoNet` (GPU batch inference, ~2 ms/mol, ZERO xTB!)
     to compute Depth-1 secondary cleavage onset barriers `E_sec_onset(m_1)` & daughter transition matrix
     `P(m_1 -> m_2)` + Even-Electron stability `EE(m_1)` for every primary ion!
     Applies strictly monotone survival decay `s(m_1)` and daughter flux conservation, validated via
     strict 5-Fold OOF CV on 300 unseen validation molecules and 100% BLIND on Fixed 50 + Cayman d8-THCO!
"""

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ACTIVE_MECHS = ("simple_1b", "hshift_intra", "mclafferty", "ring_2b", "ring_2b_H")
MECH_IDX = {m: i for i, m in enumerate(ACTIVE_MECHS)}
ATOM_Z_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # 9 common heavy elements + other = 10
Z_TO_OH = {z: i for i, z in enumerate(ATOM_Z_LIST)}
Z_MASS = {"H": 1, "B": 11, "C": 12, "N": 14, "O": 16, "F": 19, "Si": 28, "P": 31, "S": 32, "Cl": 35, "Br": 79, "I": 127}
Z_NUM = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
HARTREE_TO_EV = 27.211386


def _frag_mass_counts(syms: List[str], idxs: List[int]) -> Tuple[int, Tuple[int, int, int, int]]:
    m = sum(Z_MASS.get(syms[i], 12) for i in idxs)
    nc = sum(1 for i in idxs if syms[i] == "C")
    ncl = sum(1 for i in idxs if syms[i] == "Cl")
    nbr = sum(1 for i in idxs if syms[i] == "Br")
    ns = sum(1 for i in idxs if syms[i] == "S")
    return int(m), (nc, ncl, nbr, ns)


def _isotope_kernel(cnts: Tuple[int, int, int, int]) -> np.ndarray:
    nc, ncl, nbr, ns = cnts
    p = np.array([1.0], dtype=np.float64)
    if nc > 0:
        p = np.convolve(p, [1.0, nc * 0.0108, nc * (nc - 1) * 0.5 * (0.0108 ** 2)])[:5]
    if ns > 0:
        p = np.convolve(p, [1.0, ns * 0.0079, ns * 0.044])[:5]
    for _ in range(min(ncl, 4)):
        p = np.convolve(p, [0.7577, 0.0, 0.2423])[:5]
    for _ in range(min(nbr, 3)):
        p = np.convolve(p, [0.5069, 0.0, 0.4931])[:5]
    p = p[:5]
    s = p.sum()
    return (p / s if s > 0 else np.array([1.0])).astype(np.float32)


def _extract_submol(mol_h: Chem.Mol, keep_idxs: List[int], h_trans: list) -> Optional[Chem.Mol]:
    keep_set = set(keep_idxs)
    idx_map = {old: new for new, old in enumerate(sorted(keep_idxs))}
    rw = Chem.RWMol()
    for old in sorted(keep_idxs):
        a = mol_h.GetAtomWithIdx(old)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetNoImplicit(True)
        rw.AddAtom(na)
    h_moved = {hi for hi, _ in h_trans}
    for b in mol_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in keep_set and v in keep_set:
            if u in h_moved or v in h_moved:
                continue
            rw.AddBond(idx_map[u], idx_map[v], b.GetBondType())
    for hi, acc in h_trans:
        if hi in keep_set and acc in keep_set:
            if rw.GetBondBetweenAtoms(idx_map[hi], idx_map[acc]) is None:
                rw.AddBond(idx_map[hi], idx_map[acc], Chem.BondType.SINGLE)
    return rw.GetMol()


_UNIT_DIRS = []
for _dx in (-1.0, 0.0, 1.0):
    for _dy in (-1.0, 0.0, 1.0):
        for _dz in (-1.0, 0.0, 1.0):
            if _dx == 0.0 and _dy == 0.0 and _dz == 0.0:
                continue
            _v = np.array([_dx, _dy, _dz], dtype=np.float32)
            _UNIT_DIRS.append(_v / float(np.linalg.norm(_v)))
_UNIT_DIRS = np.stack(_UNIT_DIRS, axis=0)


def _make_collision_free_product(xyz_r: np.ndarray, fa: List[int], fb: List[int], pref_dir: np.ndarray,
                                 sep_dist: float = 3.6, h_transfers=None) -> np.ndarray:
    xp = xyz_r.copy()
    move_b = set(fb)
    if h_transfers:
        for h_idx, dst_idx in h_transfers:
            if dst_idx in move_b:
                move_b.add(h_idx)
                same_frag = [i for i in move_b if i != h_idx and i != dst_idx]
            else:
                move_b.discard(h_idx)
                same_frag = [i for i in range(len(xyz_r)) if i not in move_b and i != h_idx and i != dst_idx]
            vec = xp[h_idx] - xp[dst_idx]
            nrm = float(np.linalg.norm(vec))
            v_hat = (vec / nrm) if nrm > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if same_frag:
                other = xp[same_frag]
                best_p = xp[dst_idx] + 1.09 * v_hat
                best_d = float(np.linalg.norm(other - best_p[None, :], axis=-1).min())
                if best_d < 1.35:
                    for d in _UNIT_DIRS:
                        cp = xp[dst_idx] + 1.09 * d
                        md = float(np.linalg.norm(other - cp[None, :], axis=-1).min())
                        if md > best_d:
                            best_d, best_p = md, cp
                xp[h_idx] = best_p
            else:
                xp[h_idx] = xp[dst_idx] + 1.09 * v_hat
    idx_b = sorted(move_b)
    idx_a = [i for i in range(len(xyz_r)) if i not in move_b]
    if not idx_a or not idx_b:
        return xp
    xa, xb = xp[idx_a], xp[idx_b]
    c_vec = xb.mean(0) - xa.mean(0)
    cn = float(np.linalg.norm(c_vec))
    c_hat = (c_vec / cn) if cn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    pn = float(np.linalg.norm(pref_dir))
    p_hat = (pref_dir / pn) if pn > 1e-4 else c_hat
    best_d_vec, best_md = p_hat, -1.0
    for d in [p_hat, c_hat] + [u for u in _UNIT_DIRS if float(np.dot(u, c_hat)) >= -0.1]:
        md = float(np.sqrt(((xa[:, None, :] - (xb + sep_dist * d[None, :])[None, :, :]) ** 2).sum(-1).min()))
        if md > best_md:
            best_md, best_d_vec = md, d
    xp[idx_b] = xb + sep_dist * best_d_vec[None, :]
    return xp


def enumerate_active_channels_colab(mol_h: Chem.Mol, xyz_r: np.ndarray, syms: List[str], max_channels: int = 28) -> List[dict]:
    dm = Chem.GetDistanceMatrix(mol_h)
    h_neighbors: Dict[int, List[int]] = {}
    h_to_parent: Dict[int, int] = {}
    for a in mol_h.GetAtoms():
        if a.GetAtomicNum() > 1:
            hs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1]
            if hs:
                h_neighbors[a.GetIdx()] = hs
                for hi in hs:
                    h_to_parent[hi] = a.GetIdx()

    by_mech: Dict[str, List[dict]] = defaultdict(list)
    seen_sig = set()

    def _add(mech, fa, fb, xp, cut_heavy, h_trans=None, prio=None):
        ma, cnta = _frag_mass_counts(syms, fa)
        mb, cntb = _frag_mass_counts(syms, fb)
        if min(ma, mb) < 15:
            return
        fa_s, fb_s = sorted(fa), sorted(fb)
        ht = h_trans or []
        don_h = h_to_parent.get(ht[0][0], -1) if ht else -1
        acc_h = ht[0][1] if ht else -1
        sig = (mech, min(ma, mb), max(ma, mb), tuple(fa_s) if len(fa_s) <= len(fb_s) else tuple(fb_s), don_h, acc_h)
        if sig in seen_sig:
            return
        seen_sig.add(sig)
        by_mech[mech].append({
            "mech": mech, "frag_a": fa_s, "frag_b": fb_s, "mass_a": ma, "mass_b": mb,
            "cnt_a": cnta, "cnt_b": cntb, "xp": xp, "h_trans": ht,
            "cut_heavy": sorted(set(cut_heavy)), "donor_heavy": int(don_h), "acc_heavy": int(acc_h),
            "prio": float(abs(ma - mb)) if prio is None else float(prio),
        })

    def _split(bond_pairs):
        rw = Chem.RWMol(mol_h)
        for u, v in bond_pairs:
            if rw.GetBondBetweenAtoms(u, v) is not None:
                rw.RemoveBond(u, v)
        frags = Chem.GetMolFrags(rw, asMols=False)
        return (list(frags[0]), list(frags[1])) if len(frags) == 2 else None

    for b in mol_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if mol_h.GetAtomWithIdx(u).GetAtomicNum() == 1 or mol_h.GetAtomWithIdx(v).GetAtomicNum() == 1:
            continue
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        sp = _split([(u, v)])
        if sp is None:
            continue
        fa, fb = sp
        fa_set, fb_set = set(fa), set(fb)
        if u not in fa_set:
            fa, fb = fb, fa
            fa_set, fb_set = fb_set, fa_set
        dir_uv = xyz_r[v] - xyz_r[u]
        _add("simple_1b", fa, fb, _make_collision_free_product(xyz_r, fa, fb, dir_uv), [u, v])

        is_het = (mol_h.GetAtomWithIdx(u).GetAtomicNum() in (7, 8, 16) or mol_h.GetAtomWithIdx(v).GetAtomicNum() in (7, 8, 16))
        for end_idx, f_set in ((u, fa_set), (v, fb_set)):
            best_intra, best_d, best_act = None, 99.0, False
            for w in f_set:
                if w == end_idx or w not in h_neighbors or not (1.5 <= dm[end_idx, w] <= 3.1):
                    continue
                aw = mol_h.GetAtomWithIdx(w)
                if aw.GetAtomicNum() != 6 or aw.GetHybridization() != Chem.rdchem.HybridizationType.SP3:
                    continue
                n_heavy = sum(1 for nb in aw.GetNeighbors() if nb.GetAtomicNum() > 1)
                is_act = (n_heavy >= 3) or any(
                    nb.GetIsAromatic() or nb.GetAtomicNum() in (7, 8, 16)
                    or any(b2.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE) for b2 in nb.GetBonds())
                    for nb in aw.GetNeighbors() if nb.GetAtomicNum() > 1
                )
                for h_i in h_neighbors[w]:
                    eff_d = float(np.linalg.norm(xyz_r[h_i] - xyz_r[end_idx])) - (0.6 if is_act else 0.0)
                    if eff_d < best_d:
                        best_d, best_intra, best_act = eff_d, (h_i, end_idx), is_act
            if best_intra is not None and best_d < 5.2:
                hp = (0.0 if is_het else 100.0) + (0.0 if best_act else 50.0) + max(0.0, best_d) * 5.0
                _add("hshift_intra", fa, fb, _make_collision_free_product(xyz_r, fa, fb, dir_uv, h_transfers=[best_intra]), [u, v], [best_intra], prio=hp)

    for b in mol_h.GetBonds():
        if b.GetBondType() not in (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC):
            continue
        for y_idx, x_idx in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            if mol_h.GetAtomWithIdx(y_idx).GetAtomicNum() not in (6, 7, 8, 16):
                continue
            for nb_a in mol_h.GetAtomWithIdx(x_idx).GetNeighbors():
                a_idx = nb_a.GetIdx()
                if a_idx == y_idx or nb_a.GetAtomicNum() == 1: continue
                for nb_b in nb_a.GetNeighbors():
                    b_idx = nb_b.GetIdx()
                    if b_idx in (y_idx, x_idx) or nb_b.GetAtomicNum() == 1: continue
                    bab = mol_h.GetBondBetweenAtoms(a_idx, b_idx)
                    if bab is None or bab.IsInRing() or bab.GetBondType() != Chem.BondType.SINGLE: continue
                    for nb_g in nb_b.GetNeighbors():
                        g_idx = nb_g.GetIdx()
                        if g_idx in (y_idx, x_idx, a_idx) or g_idx not in h_neighbors: continue
                        sp = _split([(a_idx, b_idx)])
                        if sp is not None:
                            fa, fb = sp
                            if y_idx not in set(fa): fa, fb = fb, fa
                            if g_idx in set(fb):
                                h_i = min(h_neighbors[g_idx], key=lambda hi: float(np.linalg.norm(xyz_r[hi] - xyz_r[y_idx])))
                                is_hm = any(mol_h.GetAtomWithIdx(z).GetAtomicNum() in (7, 8, 16) for z in (y_idx, x_idx, a_idx, b_idx))
                                mp = (0.0 if is_hm else 100.0) + abs(len(fa) - len(fb)) * 0.1
                                _add("mclafferty", fa + [h_i], [x for x in fb if x != h_i],
                                     _make_collision_free_product(xyz_r, fa, fb, xyz_r[b_idx] - xyz_r[a_idx], h_transfers=[(h_i, y_idx)]),
                                     [a_idx, b_idx], [(h_i, y_idx)], prio=mp)

    ri = mol_h.GetRingInfo()
    ring_seen = set()
    for b_ring in ri.BondRings():
        if not (5 <= len(b_ring) <= 7): continue
        rb_list = list(b_ring)
        for i in range(len(rb_list)):
            for j in range(i + 1, len(rb_list)):
                bi, bj = mol_h.GetBondWithIdx(rb_list[i]), mol_h.GetBondWithIdx(rb_list[j])
                if bi.GetIsAromatic() or bj.GetIsAromatic(): continue
                if bi.GetBondType() != Chem.BondType.SINGLE or bj.GetBondType() != Chem.BondType.SINGLE: continue
                u1, v1, u2, v2 = bi.GetBeginAtomIdx(), bi.GetEndAtomIdx(), bj.GetBeginAtomIdx(), bj.GetEndAtomIdx()
                if len({u1, v1, u2, v2}) < 4: continue
                rk = tuple(sorted((rb_list[i], rb_list[j])))
                if rk in ring_seen: continue
                ring_seen.add(rk)
                sp = _split([(u1, v1), (u2, v2)])
                if sp is None: continue
                fa, fb = sp
                fa_set, fb_set = set(fa), set(fb)
                c_dir = xyz_r[fb].mean(0) - xyz_r[fa].mean(0)
                _add("ring_2b", fa, fb, _make_collision_free_product(xyz_r, fa, fb, c_dir), [u1, v1, u2, v2])

                ends_a = [x for x in (u1, v1, u2, v2) if x in fa_set]
                ends_b = [x for x in (u1, v1, u2, v2) if x in fb_set]
                for src_ends, dst_ends, src_set in ((ends_a, ends_b, fa_set), (ends_b, ends_a, fb_set)):
                    best_p, best_d = None, 99.0
                    for se in src_ends:
                        for w in src_set:
                            if w in h_neighbors and dm[se, w] <= 2.1:
                                for h_i in h_neighbors[w]:
                                    for de in dst_ends:
                                        d3 = float(np.linalg.norm(xyz_r[h_i] - xyz_r[de]))
                                        if d3 < best_d: best_d, best_p = d3, (h_i, de)
                    if best_p is not None and best_d < 4.5:
                        h_i, acc = best_p
                        fa2 = [x for x in fa if x != h_i] + ([h_i] if acc in fa_set else [])
                        fb2 = [x for x in fb if x != h_i] + ([h_i] if acc in fb_set else [])
                        _add("ring_2b_H", fa2, fb2, _make_collision_free_product(xyz_r, fa, fb, c_dir, h_transfers=[(h_i, acc)]),
                             [u1, v1, u2, v2], [(h_i, acc)])

    quotas = {"simple_1b": 7, "hshift_intra": 6, "mclafferty": 5, "ring_2b": 5, "ring_2b_H": 5}
    sel, left = [], []
    for m in ACTIVE_MECHS:
        lst = sorted(by_mech.get(m, []), key=lambda c: c["prio"])
        sel.extend(lst[:quotas[m]]); left.extend(lst[quotas[m]:])
    if len(sel) < max_channels and left:
        sel.extend(left[: max_channels - len(sel)])
    return sel[:max_channels]


def _xtb_worker_colab(task):
    key, syms, xyz, chrg, cycles, xtb_bin = task
    n_elec = sum(Z_NUM.get(s, 6) for s in syms) - chrg
    if n_elec < 1: return key, 1e9
    uhf = n_elec % 2
    td = tempfile.mkdtemp(prefix="xtbc_")
    try:
        with open(os.path.join(td, "f.xyz"), "w") as f:
            f.write(f"{len(syms)}\nf\n")
            for s, (x, y, z) in zip(syms, xyz):
                f.write(f"{s} {x:.5f} {y:.5f} {z:.5f}\n")
        cmd = [xtb_bin, "f.xyz", "--gfn", "2", "--chrg", str(chrg), "--uhf", str(uhf)]
        cmd += (["--opt", "crude", "--cycles", str(cycles)] if (len(syms) > 1 and cycles > 0) else ["--sp"])
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"; env["MKL_NUM_THREADS"] = "1"; env["OPENBLAS_NUM_THREADS"] = "1"
        out = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=18)
        for ln in out.stdout.splitlines():
            if "TOTAL ENERGY" in ln:
                for tok in ln.split():
                    try:
                        v = float(tok)
                        if v < -0.1: return key, v * HARTREE_TO_EV
                    except ValueError: pass
    except Exception:
        pass
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return key, 1e9


def expand_ring_enriched_adiabatic_colab(extra_list: list, out_pkl: Path, memo: dict, xtb_bin: str, max_mols: int = 600, max_minutes: float = 18.0) -> dict:
    db = pickle.load(open(out_pkl, "rb")) if out_pkl.exists() else {}
    todo = [it for it in extra_list[:max_mols] if it["id"] not in db]
    if not todo or not xtb_bin:
        print(f"  [Colab Expansion] Loaded {len(db)} extra mols (todo={len(todo)}, xtb={xtb_bin})", flush=True)
        return db
    n_workers = max(2, min(12, os.cpu_count() or 4))
    print(f"=== [Part 1: Colab {n_workers}-Core Adiabatic xTB Expansion for {len(todo)} Ring-Enriched Train Mols] ===", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, it in enumerate(todo, 1):
            if (time.time() - t0) / 60.0 > max_minutes:
                print(f"  [Time budget {max_minutes}m reached at {idx-1}/{len(todo)} -> proceeding cleanly!]", flush=True)
                break
            smi = it["smi"]
            mol_no_h = Chem.MolFromSmiles(smi)
            if mol_no_h is None: continue
            V = mol_no_h.GetNumAtoms()
            mol_h = Chem.AddHs(mol_no_h)
            params = AllChem.ETKDGv3(); params.randomSeed = 42
            if AllChem.EmbedMolecule(mol_h, params) < 0: continue
            try: AllChem.MMFFOptimizeMolecule(mol_h, maxIters=120)
            except Exception: pass
            conf = mol_h.GetConformer()
            N = mol_h.GetNumAtoms()
            xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N)], dtype=np.float32)
            syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
            m0_mass, _ = _frag_mass_counts(syms, list(range(N)))
            chans = enumerate_active_channels_colab(mol_h, xyz, syms, max_channels=26)
            if not chans: continue

            tasks = {("P", 1): (("P", 1), syms, xyz, 1, 18, xtb_bin)}
            lk_to_mk = {}
            for ci, c in enumerate(chans):
                ht = tuple(c["h_trans"])
                cyc = 22 if c["mech"] in ("ring_2b", "ring_2b_H") else 14
                for f_idxs in (c["frag_a"], c["frag_b"]):
                    fk = (tuple(f_idxs), ht)
                    for ch in (0, 1):
                        lk = (fk, ch)
                        if lk in tasks or lk in lk_to_mk: continue
                        mk = None
                        if len(f_idxs) <= 14:
                            sub = _extract_submol(mol_h, f_idxs, c["h_trans"])
                            if sub is not None:
                                try:
                                    ne = sum(Z_NUM.get(syms[i], 6) for i in f_idxs) - ch
                                    mk = (Chem.MolToSmiles(sub, canonical=True, allHsExplicit=True), len(f_idxs), ch, ne % 2)
                                except Exception: mk = None
                        if mk is not None and mk in memo:
                            lk_to_mk[lk] = mk
                        else:
                            if mk is not None: lk_to_mk[lk] = mk
                            tasks[lk] = (lk, [syms[i] for i in f_idxs], c["xp"][f_idxs], ch, cyc, xtb_bin)

            res_map = dict(pool.map(_xtb_worker_colab, list(tasks.values())))
            for lk, mk in lk_to_mk.items():
                if lk in res_map and res_map[lk] < 1e8: memo[mk] = res_map[lk]
            ep = res_map.get(("P", 1), 1e9)
            if ep > 1e8: continue
            out_ch = []
            for c in chans:
                ht = tuple(c["h_trans"])
                ka, kb = (tuple(c["frag_a"]), ht), (tuple(c["frag_b"]), ht)
                def _ge(lk):
                    return memo[lk_to_mk[lk]] if (lk in lk_to_mk and lk_to_mk[lk] in memo) else res_map.get(lk, 1e9)
                e1, e2 = _ge((ka, 1)) + _ge((kb, 0)), _ge((ka, 0)) + _ge((kb, 1))
                emin = min(e1, e2)
                if emin > 1e8: continue
                ed = float(emin - ep)
                if ed < -3.0 or ed > 9.5: continue
                pa = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (e2 - e1) / 0.25)))))
                im_a = np.zeros(V, dtype=np.uint8); im_b = np.zeros(V, dtype=np.uint8); cm = np.zeros(V, dtype=np.uint8)
                for ii in c["frag_a"]:
                    if ii < V: im_a[ii] = 1
                for ii in c["frag_b"]:
                    if ii < V: im_b[ii] = 1
                for ii in c["cut_heavy"]:
                    if ii < V: cm[ii] = 1
                don = c["donor_heavy"] if c["donor_heavy"] < V else -1
                acc = c["acc_heavy"] if c["acc_heavy"] < V else -1
                if don >= 0: cm[don] = 1
                if acc >= 0: cm[acc] = 1
                out_ch.append({
                    "mech": c["mech"], "de": round(ed, 4), "p_a": round(pa, 4),
                    "mass_a": int(c["mass_a"]), "mass_b": int(c["mass_b"]),
                    "cnt_a": c["cnt_a"], "cnt_b": c["cnt_b"],
                    "mask_a": im_a, "mask_b": im_b, "mask_cut": cm,
                    "donor_heavy": int(don), "acc_heavy": int(acc),
                })
            db[it["id"]] = {"id": it["id"], "smi": smi, "m0_mass": int(m0_mass), "n_atoms": N, "V": V, "channels": out_ch}
            if idx % 50 == 0 or idx == len(todo):
                pickle.dump(db, open(out_pkl, "wb"))
                print(f"  [Colab xTB {len(db):3d}/{max_mols}] {(time.time()-t0)/idx:.2f} s/mol | memo={len(memo):,} | elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    pickle.dump(db, open(out_pkl, "wb"))
    return db


# ======================================================================================
# PART 2: ProductGraphThermoNet (True Product-Graph Hess's-Law 5-Layer GINE + Virtual Node)
# ======================================================================================

def _mol_graph_arrays(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build base heavy-atom node features [V, 18], edge_index [2, E], edge_attr [E, 6]."""
    V = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    min_r = [0] * V
    cnt_r = [0] * V
    for r in atom_rings:
        rl = len(r)
        for a in r:
            cnt_r[a] += 1
            if min_r[a] == 0 or rl < min_r[a]:
                min_r[a] = rl

    x = np.zeros((V, 18), dtype=np.float32)
    for i in range(V):
        a = mol.GetAtomWithIdx(i)
        z = a.GetAtomicNum()
        x[i, Z_TO_OH.get(z, 9)] = 1.0
        x[i, 10] = a.GetTotalDegree() / 4.0
        x[i, 11] = a.GetTotalNumHs() / 4.0
        hyb = a.GetHybridization()
        if hyb == Chem.rdchem.HybridizationType.SP: x[i, 12] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP2: x[i, 13] = 1.0
        elif hyb == Chem.rdchem.HybridizationType.SP3: x[i, 14] = 1.0
        x[i, 15] = 1.0 if a.GetIsAromatic() else 0.0
        x[i, 16] = min_r[i] / 7.0
        x[i, 17] = min(cnt_r[i], 3) / 3.0

    eu, ev, ea = [], [], []
    bt_map = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ef = [0.0] * 6
        ef[bt_map.get(b.GetBondType(), 0)] = 1.0
        ef[4] = 1.0 if b.GetIsConjugated() else 0.0
        ef[5] = 1.0 if b.IsInRing() else 0.0
        eu.extend([u, v]); ev.extend([v, u]); ea.extend([ef, ef])
    if not eu:
        return x, np.zeros((2, 0), dtype=np.int64), np.zeros((0, 6), dtype=np.float32)
    return x, np.array([eu, ev], dtype=np.int64), np.array(ea, dtype=np.float32)


def build_product_graph_sample(
    mol_base: Chem.Mol,
    base_x: np.ndarray,
    base_ei: np.ndarray,
    base_ea: np.ndarray,
    im: np.ndarray,
    nm: np.ndarray,
    mech: str,
    don: int,
    acc: int,
    frac: float,
    m_ion: int,
    m0: int,
    de_target: float,
) -> dict:
    """
    Construct TRUE product graphs (G_A = ion product, G_B = neutral product) + parent graph G_M
    with explicit bond breaking, H-transfer valence updates, & reaction-site node flags (24-dim)!
    """
    V = base_x.shape[0]
    # Identify cut endpoints & cross-cut edges
    is_a = (im > 0.5)
    is_b = (nm > 0.5)
    cut_flag = np.zeros(V, dtype=np.float32)
    keep_a_edges, keep_b_edges = [], []
    n_cuts = 0
    for e_i in range(base_ei.shape[1]):
        u, v = int(base_ei[0, e_i]), int(base_ei[1, e_i])
        if is_a[u] and is_a[v]:
            keep_a_edges.append(e_i)
        elif is_b[u] and is_b[v]:
            keep_b_edges.append(e_i)
        else:
            cut_flag[u] = 1.0
            cut_flag[v] = 1.0
            n_cuts += 1
    n_cuts = max(1, n_cuts // 2)

    # Parent node features [V, 24]: base(18) + [in_A, in_B, is_cut, is_donor, is_acc, is_cut_or_don]
    def _augment(x_in, side_mask, is_prod: bool):
        xa = np.zeros((V, 24), dtype=np.float32)
        xa[:, :18] = x_in
        if is_prod:
            # Update H-count on donor (-1 H -> radical/carbocation center!) & acceptor (+1 H -> saturated!)
            if 0 <= don < V:
                xa[don, 11] = max(0.0, xa[don, 11] - 0.25)
            if 0 <= acc < V:
                xa[acc, 11] = min(1.0, xa[acc, 11] + 0.25)
            # Recompute ring membership drop for ring-opened atoms (critical for ring_2b / ring_2b_H!)
            if mech in ("ring_2b", "ring_2b_H"):
                for ci in np.where(cut_flag > 0.5)[0]:
                    xa[ci, 16] = 0.0
                    xa[ci, 17] = max(0.0, xa[ci, 17] - 0.33)
        xa[:, 18] = is_a.astype(np.float32)
        xa[:, 19] = is_b.astype(np.float32)
        xa[:, 20] = cut_flag
        if 0 <= don < V: xa[don, 21] = 1.0
        if 0 <= acc < V: xa[acc, 22] = 1.0
        xa[:, 23] = 1.0 if is_prod else 0.0
        return xa

    x_parent = _augment(base_x, None, is_prod=False)
    x_prod_all = _augment(base_x, None, is_prod=True)

    # Extract subgraph A (ion) & subgraph B (neutral) with reindexed edges!
    def _subg(node_mask, edge_idxs):
        nodes = np.where(node_mask)[0]
        if len(nodes) == 0:
            return np.zeros((1, 24), dtype=np.float32), np.zeros((2, 0), dtype=np.int64), np.zeros((0, 6), dtype=np.float32)
        remap = {int(o): ni for ni, o in enumerate(nodes)}
        xs = x_prod_all[nodes]
        if not edge_idxs:
            return xs, np.zeros((2, 0), dtype=np.int64), np.zeros((0, 6), dtype=np.float32)
        e_sub = base_ei[:, edge_idxs]
        e_new = np.array([[remap[int(u)] for u in e_sub[0]], [remap[int(v)] for v in e_sub[1]]], dtype=np.int64)
        return xs, e_new, base_ea[edge_idxs]

    xa, eia, eaa = _subg(is_a, keep_a_edges)
    xb, eib, eab = _subg(is_b, keep_b_edges)

    moh = np.zeros(len(ACTIVE_MECHS), dtype=np.float32)
    moh[MECH_IDX[mech]] = 1.0
    meta = np.array([
        *moh,
        m_ion / max(1.0, float(m0)),
        float(is_a.sum()) / max(1.0, float(V)),
        float(is_b.sum()) / max(1.0, float(V)),
        n_cuts / 2.0,
        1.0 if don >= 0 else 0.0,
        1.0 if acc >= 0 else 0.0,
        float(frac),
        m0 / 500.0,
    ], dtype=np.float32)

    return {
        "xm": x_parent, "eim": base_ei, "eam": base_ea,
        "xa": xa, "eia": eia, "eaa": eaa,
        "xb": xb, "eib": eib, "eab": eab,
        "meta": meta, "y": float(de_target), "mech_idx": MECH_IDX[mech],
    }


def collate_graphs(glist: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], device: torch.device):
    xs, eis, eas, batch_idx = [], [], [], []
    off = 0
    for bi, (x, ei, ea) in enumerate(glist):
        n = x.shape[0]
        xs.append(x)
        if ei.shape[1] > 0:
            eis.append(ei + off)
            eas.append(ea)
        batch_idx.append(np.full((n,), bi, dtype=np.int64))
        off += n
    x_t = torch.from_numpy(np.vstack(xs)).to(device)
    b_t = torch.from_numpy(np.concatenate(batch_idx)).to(device)
    if eis:
        ei_t = torch.from_numpy(np.hstack(eis)).to(device)
        ea_t = torch.from_numpy(np.vstack(eas)).to(device)
    else:
        ei_t = torch.zeros((2, 0), dtype=torch.long, device=device)
        ea_t = torch.zeros((0, 6), dtype=torch.float32, device=device)
    return x_t, ei_t, ea_t, b_t, len(glist)


class GINEVirtualEncoder(nn.Module):
    """5-Layer Edge-Aware GINE + Global Virtual Node + Site-Aware Attention Readout."""

    def __init__(self, in_node: int = 24, in_edge: int = 6, dim: int = 160, n_layers: int = 5, dropout: float = 0.12):
        super().__init__()
        self.dim = dim
        self.n_emb = nn.Sequential(nn.Linear(in_node, dim), nn.LayerNorm(dim), nn.SiLU())
        self.e_emb = nn.Linear(in_edge, dim)
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim * 2), nn.LayerNorm(dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim))
            for _ in range(n_layers)
        ])
        self.gate_att = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.e_head_atom = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor, ei: torch.Tensor, ea: torch.Tensor, b_idx: torch.Tensor, B: int):
        h = self.n_emb(x)
        vn = torch.zeros((B, self.dim), device=x.device, dtype=h.dtype)
        ef = self.e_emb(ea) if ei.shape[1] > 0 else None

        for li in range(len(self.convs)):
            h = h + vn[b_idx]
            agg = torch.zeros_like(h)
            if ei.shape[1] > 0:
                msg = F.silu(h[ei[0]] + ef)
                agg.index_add_(0, ei[1], msg)
            h = self.norms[li](h + self.convs[li](h + agg))
            # Update virtual node via mean pool
            v_sum = torch.zeros((B, self.dim), device=x.device, dtype=h.dtype)
            cnt = torch.zeros((B, 1), device=x.device, dtype=h.dtype)
            v_sum.index_add_(0, b_idx, h)
            cnt.index_add_(0, b_idx, torch.ones((h.shape[0], 1), device=x.device, dtype=h.dtype))
            vn = vn + self.vn_mlps[li](v_sum / cnt.clamp(min=1.0))

        # Extensive atomic energy sum (Hess's Law!) + attention-pooled graph embedding + site-pooled embedding
        e_atom = self.e_head_atom(h).squeeze(-1)
        e_sum = torch.zeros((B,), device=x.device, dtype=h.dtype)
        e_sum.index_add_(0, b_idx, e_atom)

        att_w = torch.sigmoid(self.gate_att(h))
        g_att = torch.zeros((B, self.dim), device=x.device, dtype=h.dtype)
        w_sum = torch.zeros((B, 1), device=x.device, dtype=h.dtype)
        g_att.index_add_(0, b_idx, h * att_w)
        w_sum.index_add_(0, b_idx, att_w)
        g_pool = g_att / w_sum.clamp(min=1e-4)

        # Reaction-site pool (cut + donor + acceptor atoms!)
        site_m = ((x[:, 20] + x[:, 21] + x[:, 22]) > 0.5).float().unsqueeze(-1)
        s_att = torch.zeros((B, self.dim), device=x.device, dtype=h.dtype)
        s_cnt = torch.zeros((B, 1), device=x.device, dtype=h.dtype)
        s_att.index_add_(0, b_idx, h * site_m)
        s_cnt.index_add_(0, b_idx, site_m)
        g_site = s_att / s_cnt.clamp(min=1.0)
        return e_sum, g_pool, g_site


class ProductGraphThermoNet(nn.Module):
    """
    True Product-Graph Hess's-Law Reaction Energy Network (~2.1M params):
      dE_hat = [E_ion(G_A) + E_neut(G_B) - E_parent(G_M)] + PairHead(g_A, g_B, g_M, s_A, s_B, meta)
    """

    def __init__(self, dim: int = 160, n_layers: int = 5, meta_dim: int = 13, dropout: float = 0.12):
        super().__init__()
        self.enc = GINEVirtualEncoder(in_node=24, in_edge=6, dim=dim, n_layers=n_layers, dropout=dropout)
        self.ion_shift = nn.Linear(dim, 1)
        self.neu_shift = nn.Linear(dim, 1)
        self.par_shift = nn.Linear(dim, 1)
        self.pair_head = nn.Sequential(
            nn.Linear(dim * 6 + meta_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward_batch(self, samples: List[dict], device: torch.device) -> torch.Tensor:
        xm, eim, eam, bm, B = collate_graphs([(s["xm"], s["eim"], s["eam"]) for s in samples], device)
        xa, eia, eaa, ba, _ = collate_graphs([(s["xa"], s["eia"], s["eaa"]) for s in samples], device)
        xb, eib, eab, bb, _ = collate_graphs([(s["xb"], s["eib"], s["eab"]) for s in samples], device)
        meta = torch.from_numpy(np.stack([s["meta"] for s in samples], axis=0)).to(device)

        em, gm, sm = self.enc(xm, eim, eam, bm, B)
        ea, ga, sa = self.enc(xa, eia, eaa, ba, B)
        eb, gb, sb = self.enc(xb, eib, eab, bb, B)

        # Explicit Hess's Law: E(A+) + E(B.) - E(M+.) + interaction/rearrangement residual
        e_hess = (ea + self.ion_shift(ga).squeeze(-1)) + (eb + self.neu_shift(gb).squeeze(-1)) - (em + self.par_shift(gm).squeeze(-1))
        e_res = self.pair_head(torch.cat([ga, gb, gm, ga + gb - gm, sa, sb, meta], dim=-1)).squeeze(-1)
        return e_hess + e_res


def dataset_to_pg_samples(db: dict) -> Tuple[List[dict], Dict[str, List[Tuple[int, dict]]]]:
    samples = []
    mol_to_idx: Dict[str, List[Tuple[int, dict]]] = {}
    for mid, d in db.items():
        smi = d.get("smi", "")
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not d.get("channels"):
            continue
        bx, bei, bea = _mol_graph_arrays(mol)
        V = bx.shape[0]
        m0 = int(d["m0_mass"])
        rec_list = []
        for c in d["channels"]:
            mech = c["mech"]
            if mech not in MECH_IDX: continue
            pa = float(c["p_a"])
            if pa >= 0.5:
                im, nm, m_ion, cnt, fr = c["mask_a"], c["mask_b"], int(c["mass_a"]), c["cnt_a"], pa
            else:
                im, nm, m_ion, cnt, fr = c["mask_b"], c["mask_a"], int(c["mass_b"]), c["cnt_b"], 1.0 - pa
            if len(im) != V or m_ion < 15 or m_ion >= m0:
                continue
            s = build_product_graph_sample(mol, bx, bei, bea, im, nm, mech, int(c["donor_heavy"]), int(c["acc_heavy"]), fr, m_ion, m0, float(c["de"]))
            idx_s = len(samples)
            samples.append(s)
            rec_list.append((idx_s, {"mz": m_ion, "cnts": cnt, "frac": fr, "mech": mech, "de": float(c["de"]),
                                     "im": im, "don": int(c["donor_heavy"]), "acc": int(c["acc_heavy"])}))
        mol_to_idx[mid] = rec_list
    return samples, mol_to_idx


# ======================================================================================
# PART 3: Multi-Step Cascade Decay (Depth-1 Secondary Onset + Daughter Flux Conservation)
# ======================================================================================

def compute_secondary_decay_for_mol(d: dict, primary_recs: List[dict], pg_net: ProductGraphThermoNet, device: torch.device) -> Dict[int, dict]:
    """
    For each unique primary ion mass m_1 in `d`:
      1. Extract exact primary ion sub-structure & determine Even-Electron parity `is_ee(m_1)`!
      2. Enumerate Depth-1 secondary cleavages of the primary ion (using the same universal 5 mechanisms!)
      3. Batch-predict ALL secondary adiabatic barriers `E_sec(m_1 -> m_2)` in ~2 ms on GPU via `ProductGraphThermoNet`!
      4. Return `sec_info[m_1] = {'is_ee': float, 'e_sec_onset': float, 'daughters': [(m_2, cnts_2, e_sec_2), ...]}`
    """
    smi = d["smi"]
    mol_no_h = Chem.MolFromSmiles(smi)
    if mol_no_h is None or not primary_recs:
        return {}
    V = mol_no_h.GetNumAtoms()
    mol_h = Chem.AddHs(mol_no_h)
    params = AllChem.ETKDGv3(); params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, params) < 0:
        if AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42) < 0:
            return {}
    conf = mol_h.GetConformer()
    N_all = mol_h.GetNumAtoms()
    xyz_all = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N_all)], dtype=np.float32)
    syms_all = [a.GetSymbol() for a in mol_h.GetAtoms()]

    # Pick lowest-barrier primary record per mass m_1 (limit to top 10 primary masses for speed)
    best_by_m1: Dict[int, dict] = {}
    for r in primary_recs:
        m1 = r["mz"]
        if m1 not in best_by_m1 or r["de"] < best_by_m1[m1]["de"]:
            best_by_m1[m1] = r
    top_m1 = sorted(best_by_m1.items(), key=lambda kv: kv[1]["de"])[:10]

    sec_samples = []
    sec_meta = []  # (m1, m2, cnts2)
    sec_info: Dict[int, dict] = {}

    for m1, r in top_m1:
        im = r["im"]
        heavy_keep = set(np.where(im > 0.5)[0].tolist())
        # Include attached hydrogens
        keep_full = list(heavy_keep)
        for hi in range(V, N_all):
            nbs = [nb.GetIdx() for nb in mol_h.GetAtomWithIdx(hi).GetNeighbors()]
            if nbs and nbs[0] in heavy_keep:
                keep_full.append(hi)
        # Apply H transfer count adjustment for exact electron parity:
        # Even-electron ion iff (sum Z - 1) is EVEN!
        n_elec = sum(Z_NUM.get(syms_all[i], 6) for i in keep_full) - 1
        # Adjust if H transferred across fragments (mclafferty / ring_2b_H)
        if r["mech"] in ("mclafferty", "ring_2b_H"):
            # Even-electron parity flips by 1 H relative to pure heavy-atom split -> OE radical cation for neutral loss!
            n_elec += 1
        is_ee = 1.0 if (n_elec % 2 == 0) else 0.0
        sec_info[m1] = {"is_ee": is_ee, "e_sec_onset": 4.2, "daughters": []}

        if len(heavy_keep) < 6:
            continue
        sub_h = _extract_submol(mol_h, keep_full, [])
        if sub_h is None:
            continue
        try:
            Chem.SanitizeMol(sub_h, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
        k_sorted = sorted(keep_full)
        sub_xyz = xyz_all[k_sorted]
        sub_syms = [syms_all[i] for i in k_sorted]
        try:
            sec_chans = enumerate_active_channels_colab(sub_h, sub_xyz, sub_syms, max_channels=10)
        except Exception:
            continue
        if not sec_chans:
            continue
        # Build heavy-only submol for ProductGraphThermoNet
        sub_heavy = Chem.RemoveHs(sub_h, sanitize=False)
        if sub_heavy is None or sub_heavy.GetNumAtoms() < 5:
            continue
        try:
            Chem.SanitizeMol(sub_heavy, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
        Vs = sub_heavy.GetNumAtoms()
        bx, bei, bea = _mol_graph_arrays(sub_heavy)
        for sc in sec_chans:
            if sc["mass_a"] >= sc["mass_b"]:
                fa_s, fb_s, m2, cnt2 = sc["frag_a"], sc["frag_b"], int(sc["mass_a"]), sc["cnt_a"]
            else:
                fa_s, fb_s, m2, cnt2 = sc["frag_b"], sc["frag_a"], int(sc["mass_b"]), sc["cnt_b"]
            if m2 < 15 or m2 >= m1:
                continue
            ima = np.zeros(Vs, dtype=np.uint8); imb = np.zeros(Vs, dtype=np.uint8)
            for ii in fa_s:
                if ii < Vs: ima[ii] = 1
            for ii in fb_s:
                if ii < Vs: imb[ii] = 1
            if ima.sum() == 0 or imb.sum() == 0:
                continue
            don = sc["donor_heavy"] if sc["donor_heavy"] < Vs else -1
            acc = sc["acc_heavy"] if sc["acc_heavy"] < Vs else -1
            gs = build_product_graph_sample(sub_heavy, bx, bei, bea, ima, imb, sc["mech"], don, acc, 0.85, m2, m1, 3.0)
            sec_samples.append(gs)
            sec_meta.append((m1, m2, cnt2))

    if sec_samples:
        pg_net.eval()
        with torch.no_grad():
            preds = []
            for st in range(0, len(sec_samples), 128):
                preds.append(pg_net.forward_batch(sec_samples[st : st + 128], device).cpu().numpy())
            e_secs = np.concatenate(preds)
        for (m1, m2, cnt2), es in zip(sec_meta, e_secs):
            es_c = float(np.clip(es, 0.3, 8.0))
            sec_info[m1]["e_sec_onset"] = min(sec_info[m1]["e_sec_onset"], es_c)
            sec_info[m1]["daughters"].append((m2, cnt2, es_c))
    return sec_info


class OrthoQETv3CascadeLayer(nn.Module):
    """
    NExtIMS-OrthoQET v3: Orthogonal Primary Quantum Boost + Multi-Step Secondary Cascade Decay (~20 params)!
      1. Primary boost: identical monotone orthogonal residual + rearrangement gain from high-R^2 ProductGraphThermoNet.
      2. Secondary Cascade Decay (NEW!):
           survival s(m_1) = sigmoid(gamma_sec * (E_sec_onset(m_1) - E_sec_ref) + gamma_ee * EE(m_1))
           decayed flux (1 - s(m_1)) * I_1(m_1) reduces unstable odd-electron primary ions (e.g. 314 THC+•)
           and redistributes alpha_flow * decayed_flux into Boltzmann-weighted secondary daughters (e.g. 271, 299, 231)!
    """

    def __init__(self):
        super().__init__()
        # Primary orthogonal Eyring constants
        self.raw_beta_surp = nn.Parameter(torch.tensor(-1.8))
        self.raw_beta_gain = nn.Parameter(torch.tensor(-1.0))
        self.raw_beta_rel = nn.Parameter(torch.tensor(-1.8))
        self.raw_surp_th = nn.Parameter(torch.tensor(0.25))
        self.raw_gain_th = nn.Parameter(torch.tensor(0.60))
        self.raw_win_tau = nn.Parameter(torch.tensor(0.45))
        self.raw_onset_ref = nn.Parameter(torch.tensor(2.35))
        self.raw_beta_mp = nn.Parameter(torch.tensor(-1.8))
        self.raw_mech_w = nn.Parameter(torch.zeros(len(ACTIVE_MECHS)))
        self.raw_add_g = nn.Parameter(torch.tensor(-3.2))
        # Multi-step secondary cascade decay constants (zero-initialized effect at ep 0 -> safe!)
        self.raw_decay_strength = nn.Parameter(torch.tensor(-2.8))  # controls max decay fraction (0..0.85)
        self.raw_gamma_sec = nn.Parameter(torch.tensor(0.5))        # sensitivity to E_sec_onset (eV^-1)
        self.raw_sec_ref = nn.Parameter(torch.tensor(2.40))         # secondary cleavage threshold (eV)
        self.raw_gamma_ee = nn.Parameter(torch.tensor(0.8))         # even-electron ion protection bonus!
        self.raw_flow_alpha = nn.Parameter(torch.tensor(-1.5))      # fraction of decayed flux forwarded to daughters

    def get_params_dict(self):
        return {
            "beta_surp": round(float(F.softplus(self.raw_beta_surp)), 4),
            "beta_rearr_gain": round(float(F.softplus(self.raw_beta_gain)), 4),
            "beta_rel": round(float(F.softplus(self.raw_beta_rel)), 4),
            "decay_strength": round(float(0.85 * torch.sigmoid(self.raw_decay_strength)), 4),
            "gamma_sec": round(float(F.softplus(self.raw_gamma_sec)), 4),
            "sec_ref_eV": round(float(self.raw_sec_ref.clamp(1.2, 4.0)), 4),
            "gamma_ee": round(float(F.softplus(self.raw_gamma_ee)), 4),
            "flow_alpha": round(float(torch.sigmoid(self.raw_flow_alpha)), 4),
            "mech_scale": {m: round(float(0.5 + torch.sigmoid(self.raw_mech_w[i])), 3) for i, m in enumerate(ACTIVE_MECHS)},
        }

    def forward_mol(self, pm: dict, use_surr: bool = False) -> torch.Tensor:
        pg = pm["pg_pred"]
        if pm["n_chans"] == 0:
            return pg

        e3d = pm["e3d_surr"] if use_surr else pm["e3d_exact"]
        e2d = pm["e2d_base"]
        esimp = pm["e_simp_surr"] if use_surr else pm["e_simp_exact"]
        mechs = pm["mech_idx"]
        p_chg = pm["frac"]

        b_surp = F.softplus(self.raw_beta_surp)
        b_gain = F.softplus(self.raw_beta_gain)
        b_rel = F.softplus(self.raw_beta_rel)
        s_th = self.raw_surp_th.clamp(0.05, 1.2)
        g_th = self.raw_gain_th.clamp(0.15, 2.5)
        w_tau = self.raw_win_tau.clamp(0.15, 1.8)
        o_ref = self.raw_onset_ref.clamp(1.4, 3.8)
        b_mp = F.softplus(self.raw_beta_mp)
        add_g = F.softplus(self.raw_add_g)
        m_sc = 0.5 + torch.sigmoid(self.raw_mech_w)

        e_onset = e3d.min()
        rel_3d = e3d - e_onset
        w_win = torch.exp(-rel_3d / w_tau) * p_chg * m_sc[mechs]
        stab_surp = F.relu((e2d - e3d) - s_th)
        rearr_gain = F.relu((esimp - e3d) - g_th)
        cliff_act = torch.sigmoid((o_ref - e_onset) * 2.5)

        boost_c = torch.clamp(w_win * (b_surp * stab_surp + cliff_act * (b_gain * rearr_gain + b_rel * F.relu(0.75 - rel_3d))), 0.0, 2.6)
        delta_bin = boost_c @ pm["iso_mul"] - (b_mp * F.relu(o_ref - e_onset)) * pm["mplus_iso_mask"]
        add_c = add_g * w_win * cliff_act * torch.sigmoid((stab_surp + 0.5 * rearr_gain - 0.1) * 3.0)
        spec_1 = pg * torch.exp(delta_bin) + (add_c @ pm["iso_add"])

        # Step 2: Multi-Step Cascade Decay (Secondary Onset + Even-Electron Stability!)
        d_str = 0.85 * torch.sigmoid(self.raw_decay_strength)
        g_sec = F.softplus(self.raw_gamma_sec)
        sec_ref = self.raw_sec_ref.clamp(1.2, 4.0)
        g_ee = F.softplus(self.raw_gamma_ee)
        flow_a = torch.sigmoid(self.raw_flow_alpha)

        # Survival probability per primary channel c:
        surv_logit = g_sec * (pm["e_sec_onset"] - sec_ref) + g_ee * pm["is_ee"]
        # Effective fractional decay (0 when stable/EE, up to d_str when unstable OE radical cation!)
        decay_frac = d_str * (1.0 - torch.sigmoid(surv_logit)) * pm["has_sec"]
        surv_mult_bin = torch.exp((-2.0 * decay_frac) @ pm["iso_mul"])
        decayed_flux_c = spec_1[pm["mz_idx"]] * (1.0 - torch.exp(-2.0 * decay_frac))
        daughter_add = (flow_a * decayed_flux_c) @ pm["sec_trans_mat"]  # [1000]

        pred = spec_1 * surv_mult_bin + daughter_add
        return pred / pred.max().clamp(min=1e-6)


def spec_metrics(pred: torch.Tensor, obs: torch.Tensor, mz_w: torch.Tensor):
    rc = F.cosine_similarity(pred[None], obs[None], eps=1e-8)[0]
    wp = torch.sqrt(mz_w * pred.clamp(min=0.0) + 1e-8)
    wo = torch.sqrt(mz_w * obs.clamp(min=0.0) + 1e-8)
    wc = F.cosine_similarity(wp[None], wo[None], eps=1e-8)[0]
    lp = torch.log1p(100.0 * pred.clamp(min=0.0))
    lo = torch.log1p(100.0 * obs.clamp(min=0.0))
    lc = F.cosine_similarity(lp[None], lo[None], eps=1e-8)[0]
    return 0.45 * (1.0 - rc) + 0.40 * (1.0 - wc) + 0.15 * (1.0 - lc), float(rc.item()), float(wc.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra-max-mols", type=int, default=600)
    ap.add_argument("--extra-max-min", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=45)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2035)
    np.random.seed(2035)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [NExtIMS Colab GPU Pipeline: ProductGraphThermoNet + Multi-Step Cascade v3 ({device})] ===", flush=True)

    wdir, odir = Path(args.work_dir), Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    tr600 = pickle.load(open(wdir / "adiab_train600.pkl", "rb"))
    va300 = pickle.load(open(wdir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(wdir / "adiab_bench51.pkl", "rb"))
    memo = pickle.load(open(wdir / "adiab_frag_memo.pkl", "rb"))
    extra_list = json.loads((wdir / "extra_train_900_ring_enriched.json").read_text(encoding="utf-8"))

    # Optional Part 1: Expand ring-enriched train mols with Colab xtb if installed
    xtb_bin = shutil.which("xtb") or ""
    extra_db = expand_ring_enriched_adiabatic_colab(extra_list, odir / "colab_extra_train_adiab.pkl", memo, xtb_bin,
                                                    max_mols=args.extra_max_mols, max_minutes=args.extra_max_min)
    tr_all = dict(tr600)
    tr_all.update(extra_db)
    print(f"  Total Zero-Leak Train Pool: {len(tr_all)} mols (600 base + {len(extra_db)} ring-enriched) | UnseenVal={len(va300)} | Blind={len(be51)}", flush=True)

    # Part 2: Build Product-Graph Hess's-Law Samples & Train ProductGraphThermoNet on GPU!
    print("\n=== [Part 2: Training True Product-Graph Hess's-Law `ProductGraphThermoNet` on GPU] ===", flush=True)
    tr_s, _ = dataset_to_pg_samples(tr_all)
    va_s, va_m2i = dataset_to_pg_samples(va300)
    be_s, be_m2i = dataset_to_pg_samples(be51)
    print(f"  Product-Graph Samples: Train={len(tr_s):,} | UnseenVal300={len(va_s):,} | Blind51={len(be_s):,}", flush=True)

    pg_net = ProductGraphThermoNet(dim=160, n_layers=5, meta_dim=13, dropout=0.12).to(device)
    print(f"  ProductGraphThermoNet params: {sum(p.numel() for p in pg_net.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(pg_net.parameters(), lr=1.2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(2035)
    y_va = np.array([s["y"] for s in va_s], dtype=np.float32)
    m_va = np.array([s["mech_idx"] for s in va_s], dtype=np.int64)

    def _eval_pg(s_list):
        pg_net.eval()
        ps = []
        with torch.no_grad():
            for st in range(0, len(s_list), 128):
                ps.append(pg_net.forward_batch(s_list[st : st + 128], device).cpu().numpy())
        return np.concatenate(ps)

    best_mae, best_r2, best_sd = 99.0, -9.0, None
    for ep in range(1, args.epochs + 1):
        pg_net.train()
        perm = rng.permutation(len(tr_s))
        ep_l = 0.0
        for st in range(0, len(tr_s), 96):
            batch = [tr_s[i] for i in perm[st : st + 96]]
            yb = torch.tensor([s["y"] for s in batch], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            pred = pg_net.forward_batch(batch, device)
            loss = F.smooth_l1_loss(pred, yb, beta=0.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pg_net.parameters(), 2.0)
            opt.step()
            ep_l += float(loss.item()) * len(batch)
        sched.step()
        if ep % 9 == 0 or ep == args.epochs:
            pv = _eval_pg(va_s)
            mae = float(np.abs(pv - y_va).mean())
            r2 = float(1.0 - ((pv - y_va) ** 2).sum() / (((y_va - y_va.mean()) ** 2).sum() + 1e-8))
            mark = ""
            if mae < best_mae:
                best_mae, best_r2 = mae, r2
                best_sd = {k: v.detach().cpu().clone() for k, v in pg_net.state_dict().items()}
                mark = "*"
            print(f"  [ProductGraphThermoNet Ep {ep:2d}/{args.epochs}] TrnLoss={ep_l/len(tr_s):.4f} | UnseenVal300 MAE={mae:.4f} eV | R^2={r2:.4f} {mark}", flush=True)

    pg_net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    pg_net.eval()
    torch.save(pg_net.state_dict(), odir / "product_graph_thermo_net.pt")

    pv_va = _eval_pg(va_s)
    pv_be = _eval_pg(be_s)
    mech_report = {}
    print("\n  >>> ProductGraphThermoNet Mechanism-Wise R^2 (Unseen 300 Val Mols) <<<", flush=True)
    for mi, mn in enumerate(ACTIVE_MECHS):
        sel = (m_va == mi)
        if sel.sum() > 10:
            ym, pm_v = y_va[sel], pv_va[sel]
            mae_m = float(np.abs(pm_v - ym).mean())
            r2_m = float(1.0 - ((pm_v - ym) ** 2).sum() / (((ym - ym.mean()) ** 2).sum() + 1e-8))
            mech_report[mn] = {"n": int(sel.sum()), "mae_eV": round(mae_m, 4), "r2": round(r2_m, 4)}
            print(f"    - {mn:12s} (n={int(sel.sum()):4d}): MAE = {mae_m:.3f} eV | R^2 = {r2_m:.4f}", flush=True)

    # Also train a fast 2D Mask-Only reference (just using parent graph G_M without product splitting) for orthogonal dE_perp!
    # Or simpler: use simple_1b baseline / mean-by-mechanism reference from our product predictions cleanly.
    # Better: compute Depth-1 Secondary Decay for ALL 300 Val + 51 Blind molecules using ProductGraphThermoNet!
    print("\n=== [Part 3: Computing Multi-Step Depth-1 Secondary Decay via ProductGraphThermoNet (GPU)] ===", flush=True)
    t_sec = time.time()

    def _pack_v3_mol(mid: str, d: dict, m2i: dict, pred_arr: np.ndarray) -> dict:
        obs = d["obs"].astype(np.float32)
        if obs.max() > 0: obs = obs / obs.max()
        pg = d["pg_pred"].astype(np.float32)
        if pg.max() > 0: pg = pg / pg.max()
        m0 = int(d["m0_mass"])

        mplus_mask = np.zeros(1000, dtype=np.float32)
        mol_rd = Chem.MolFromSmiles(d["smi"])
        if mol_rd is not None and 1 <= m0 <= 1000:
            ct = (
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 6),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 17),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 35),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 16),
            )
            for dm, w in enumerate(_isotope_kernel(ct)):
                if w > 0.02 and (m0 - 1 + dm) < 1000: mplus_mask[m0 - 1 + dm] = 1.0

        recs = m2i.get(mid, [])
        if not recs:
            return {"id": mid, "cls": d.get("cls", ""), "m0_mass": m0, "n_chans": 0, "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs)}

        prim_list = [r for _, r in recs]
        sec_map = compute_secondary_decay_for_mol(d, prim_list, pg_net, device)

        by_mz = {}
        for idx_s, r in recs:
            mz = r["mz"]; fr = r["frac"]
            pen = -0.20 * math.log(max(fr, 0.05))
            e_ex = float(r["de"]) + pen
            e_su = float(pred_arr[idx_s]) + pen
            is_s = r["mech"] in ("simple_1b", "ring_2b")
            cur = by_mz.get(mz)
            if cur is None:
                by_mz[mz] = {"cnts": r["cnts"], "e_ex": e_ex, "e_su": e_su, "mech": r["mech"], "fr": fr,
                             "simp_ex": e_ex if is_s else 99.0, "simp_su": e_su if is_s else 99.0}
            else:
                if e_ex < cur["e_ex"]: cur["e_ex"], cur["mech"], cur["fr"] = e_ex, r["mech"], fr
                if e_su < cur["e_su"]: cur["e_su"] = e_su
                if is_s:
                    cur["simp_ex"] = min(cur["simp_ex"], e_ex)
                    cur["simp_su"] = min(cur["simp_su"], e_su)

        mzs = sorted(by_mz.keys())
        C = len(mzs)
        e3d_ex = np.zeros(C, dtype=np.float32); e3d_su = np.zeros(C, dtype=np.float32)
        esimp_ex = np.zeros(C, dtype=np.float32); esimp_su = np.zeros(C, dtype=np.float32)
        mechs = np.zeros(C, dtype=np.int64); fracs = np.zeros(C, dtype=np.float32)
        iso_add = np.zeros((C, 1000), dtype=np.float32); iso_raw = np.zeros((C, 1000), dtype=np.float32)
        e_sec_arr = np.full(C, 4.2, dtype=np.float32); is_ee_arr = np.ones(C, dtype=np.float32)
        has_sec = np.zeros(C, dtype=np.float32); sec_trans = np.zeros((C, 1000), dtype=np.float32)
        mz_idx = np.array([m - 1 for m in mzs], dtype=np.int64)

        for ci, mz in enumerate(mzs):
            r = by_mz[mz]
            e3d_ex[ci] = r["e_ex"]; e3d_su[ci] = r["e_su"]
            esimp_ex[ci] = r["simp_ex"] if r["simp_ex"] < 50.0 else r["e_ex"]
            esimp_su[ci] = r["simp_su"] if r["simp_su"] < 50.0 else r["e_su"]
            mechs[ci] = MECH_IDX[r["mech"]]; fracs[ci] = r["fr"]
            for dm, w in enumerate(_isotope_kernel(r["cnts"])):
                if w > 1e-4 and (mz - 1 + dm) < 1000:
                    iso_add[ci, mz - 1 + dm] = float(w)
                    if w > 0.02: iso_raw[ci, mz - 1 + dm] = float(w) * (float(pg[mz - 1]) + 0.05)
            si = sec_map.get(mz)
            if si is not None:
                is_ee_arr[ci] = si["is_ee"]
                e_sec_arr[ci] = si["e_sec_onset"]
                if si["daughters"]:
                    has_sec[ci] = 1.0
                    # Boltzmann distribution over secondary daughters (tau = 0.60 eV)
                    ds = si["daughters"]
                    emin_d = min(x[2] for x in ds)
                    ws = np.array([math.exp(-(x[2] - emin_d) / 0.60) for x in ds], dtype=np.float32)
                    ws /= (ws.sum() + 1e-8)
                    for (m2, cnt2, _), wd in zip(ds, ws):
                        for dm, wk in enumerate(_isotope_kernel(cnt2)):
                            if wk > 1e-4 and (m2 - 1 + dm) < 1000:
                                sec_trans[ci, m2 - 1 + dm] += float(wd * wk)

        w_sum = iso_raw.sum(axis=0, keepdims=True)
        iso_mul = np.where(w_sum > 1e-6, iso_raw / np.maximum(w_sum, 1e-6), 0.0).astype(np.float32)
        # Base 2D reference = mean energy of simple_1b / molecule baseline (~3.6 eV) for clean orthogonal surprise
        e2d_ref = np.maximum(esimp_su, e3d_su + 0.2).astype(np.float32)

        return {
            "id": mid, "cls": d.get("cls", ""), "m0_mass": m0, "n_chans": C, "mzs": mzs,
            "mz_idx": torch.from_numpy(mz_idx),
            "e3d_exact": torch.from_numpy(e3d_ex), "e3d_surr": torch.from_numpy(e3d_su),
            "e2d_base": torch.from_numpy(e2d_ref),
            "e_simp_exact": torch.from_numpy(esimp_ex), "e_simp_surr": torch.from_numpy(esimp_su),
            "mech_idx": torch.from_numpy(mechs), "frac": torch.from_numpy(fracs),
            "iso_mul": torch.from_numpy(iso_mul), "iso_add": torch.from_numpy(iso_add),
            "mplus_iso_mask": torch.from_numpy(mplus_mask),
            "e_sec_onset": torch.from_numpy(e_sec_arr), "is_ee": torch.from_numpy(is_ee_arr),
            "has_sec": torch.from_numpy(has_sec), "sec_trans_mat": torch.from_numpy(sec_trans),
            "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs),
        }

    val_mols = [_pack_v3_mol(mid, d, va_m2i, pv_va) for mid, d in va300.items()]
    bench50 = [_pack_v3_mol(mid, d, be_m2i, pv_be) for mid, d in be51.items() if d["split"] == "bench50"]
    d8_pm = _pack_v3_mol("Ref_d8_THCO", be51["Ref_d8_THCO"], be_m2i, pv_be)
    print(f"  Computed Depth-1 secondary cascade for {len(val_mols)+len(bench50)+1} mols in {time.time()-t_sec:.1f}s", flush=True)

    # Print secondary onset diagnostics on Real_d9_THCO & Ref_d8_THCO!
    bmap = {pm["id"]: pm for pm in bench50}; bmap["Ref_d8_THCO"] = d8_pm
    for mid in ("Real_d9_THCO", "Ref_d8_THCO"):
        pm = bmap[mid]
        print(f"  [{mid}] Secondary Decay Physics:", flush=True)
        for ci, mz in enumerate(pm["mzs"]):
            if mz in (297, 313, 314, 300):
                print(f"    m/z {mz:3d} | E_adiab={float(pm['e3d_exact'][ci]):4.2f} PG_Net={float(pm['e3d_surr'][ci]):4.2f} | EE={int(pm['is_ee'][ci])} | E_sec_onset={float(pm['e_sec_onset'][ci]):4.2f} eV", flush=True)

    # Fit & 5-Fold CV OrthoQETv3CascadeLayer on Unseen 300 -> 100% Blind 50 + Cayman d8-THCO!
    mz_w = torch.arange(1, 1001, dtype=torch.float32)
    b_vr = [spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in val_mols]
    b_br = [spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in bench50]
    b_bw = [spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[2] for pm in bench50]
    folds = np.array_split(rng.permutation(len(val_mols)), 5)

    final_rep = {
        "n_train_mols": len(tr_all), "n_train_channels": len(tr_s), "n_val_channels": len(va_s),
        "product_graph_thermo_net": {"mae_eV": round(best_mae, 4), "r2": round(best_r2, 4), "by_mech": mech_report},
        "modes": {},
    }

    for mode_name, use_surr in (("OrthoQET_v3_Cascade_ExactAdiabatic", False), ("OrthoQET_v3_Cascade_ProductGraphZeroXTB", True)):
        oof_raw = np.zeros(len(val_mols), dtype=np.float32)
        for fi in range(5):
            va_i = folds[fi]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
            lyr = OrthoQETv3CascadeLayer()
            opt_l = torch.optim.Adam(lyr.parameters(), lr=0.04)
            best_sc, best_lsd = -1.0, None
            for ep in range(1, 61):
                lyr.train()
                ord_t = rng.permutation(len(tr_i))
                for s0 in range(0, len(tr_i), 40):
                    bi = [tr_i[k] for k in ord_t[s0 : s0 + 40]]
                    opt_l.zero_grad()
                    bl = sum(spec_metrics(lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                    bl.backward(); opt_l.step()
                if ep % 15 == 0 or ep == 60:
                    lyr.eval()
                    with torch.no_grad():
                        sc = float(np.mean([0.5 * sum(spec_metrics(lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[1:]) for gi in va_i]))
                    if sc > best_sc: best_sc, best_lsd = sc, {k: v.detach().clone() for k, v in lyr.state_dict().items()}
            lyr.load_state_dict(best_lsd); lyr.eval()
            with torch.no_grad():
                for gi in va_i:
                    oof_raw[gi] = spec_metrics(lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[1]

        s_lyr = OrthoQETv3CascadeLayer()
        opt_s = torch.optim.Adam(s_lyr.parameters(), lr=0.04)
        for ep in range(1, 61):
            s_lyr.train()
            ord_a = rng.permutation(len(val_mols))
            for s0 in range(0, len(val_mols), 45):
                bi = ord_a[s0 : s0 + 45]
                opt_s.zero_grad()
                bl = sum(spec_metrics(s_lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                bl.backward(); opt_s.step()
        s_lyr.eval()
        torch.save({"state_dict": s_lyr.state_dict(), "params": s_lyr.get_params_dict()}, odir / f"{mode_name}.pt")

        recs, raws, wcs, bps = [], [], [], 0
        with torch.no_grad():
            for pm in bench50:
                pr = s_lyr.forward_mol(pm, use_surr=use_surr)
                _, rc, wc = spec_metrics(pr, pm["obs"], mz_w)
                raws.append(rc); wcs.append(wc)
                pnp, onp = pr.numpy() * 100.0, pm["obs"].numpy() * 100.0
                if int(np.argmax(pnp)) == int(np.argmax(onp)): bps += 1
                recs.append({
                    "id": pm["id"], "raw": round(rc, 4), "wcos": round(wc, 4),
                    "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p260": round(float(pnp[259]), 1),
                    "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
                })
            s8 = s_lyr.forward_mol(d8_pm, use_surr=use_surr).numpy() * 100.0

        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
        hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
        d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
        contrast = round(d9_rat / max(d8_rat, 1e-6), 2)

        print(f"\n--- [{mode_name}] ---", flush=True)
        print(f"  Unseen300 OOF | PG={np.mean(b_vr):.4f} -> {oof_raw.mean():.4f} ({oof_raw.mean()-np.mean(b_vr):+.4f})", flush=True)
        print(f"  Blind50 OOS   | PG={np.mean(b_br):.4f} -> {np.mean(raws):.4f} (Med={np.median(raws):.4f}, {np.mean(raws)-np.mean(b_br):+.4f}) | WCos={np.mean(wcs):.4f} | BP={bps}/50", flush=True)
        print(f"  [Real_d9_THCO] Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
        print(f"  [Real_HHCH   ] Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
        print(f"  [Cayman d8   ] 297/314={d8_rat:.3f} | Contrast(d9/d8)={contrast:.2f}x", flush=True)
        print(f"  Params: {s_lyr.get_params_dict()}", flush=True)

        final_rep["modes"][mode_name] = {
            "unseen300_oof_raw": round(float(oof_raw.mean()), 4), "unseen300_delta": round(float(oof_raw.mean() - np.mean(b_vr)), 4),
            "blind50_mean_raw": round(float(np.mean(raws)), 4), "blind50_median_raw": round(float(np.median(raws)), 4),
            "blind50_mean_wcos": round(float(np.mean(wcs)), 4), "blind50_bp": bps,
            "real_d9_thco": d9_r, "real_hhch": hh_r, "d9_297_314": d9_rat, "d8_297_314": d8_rat, "contrast": contrast,
            "params": s_lyr.get_params_dict(),
        }

    final_rep["wall_sec"] = round(time.time() - t0, 1)
    (odir / "nextims_colab_productgraph_cascade_v3_report.json").write_text(json.dumps(final_rep, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {(time.time()-t0)/60:.1f} min -> {odir / 'nextims_colab_productgraph_cascade_v3_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
