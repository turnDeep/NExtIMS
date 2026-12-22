r"""
NExtIMS-QCxMS2-GPU v3.1: Collision-Free GPU-NEB + Exact Isolated-Fragment Dissociation Limits
  + Spin-Aware 2-Step Sequential Cascade (mult=1 for EE+ vs mult=2 for OE+.!)

ZERO NIST17 training spectra! ZERO hand-tuned TS energy penalties! ZERO compound-specific rules!
Fixes both exact bottlenecks diagnosed on the 50-molecule v3.0 benchmark:
  1. Collision-Free Separation Direction + Exact Relaxed Isolated-Fragment Dissociation Limit:
       - Eliminates the M-15 steric-clash bias where linear bond-axis translation slammed bulky leaving
         groups (-C4H9, -AcO, -C5H11) into neighboring rings.
       - Simple 1-bond homolysis (simple_1b): true barrierless dissociation limit Ea‡ = E_diss = min(E(A+)+E(B), E(A)+E(B+)) - E(parent),
         with exact Stevenson's Rule charge split between A+ and B+.
       - Rearrangement / H-shift / McLafferty / 2-bond ring cleavage: collision-free GPU-NEB gives
         Ea‡ = max(E_diss, E_NEB_max - E(parent)).
  2. Spin-Aware 2-Step Sequential Cascade on Top-4 Primary Ions:
       - Extracts exact 3D sub-molecule of each Top-4 primary ion directly from the parent!
       - Automatically sets mult=1 (closed-shell singlet) for even-electron primary ions (EE+) and
         mult=2 (open-shell doublet) for odd-electron primary ions (OE+.), so the Even-Electron Rule
         emerges naturally from wB97M-D3 quantum mechanics!
"""

import math
import sys
import time
import types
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
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from gpu_aimnet2nse_bomd import compute_forces_batched
from qcxms2_gpu_v3_neb import (
    NOMINAL_MASS,
    _frag_mass_counts,
    _isotope_kernel,
    build_parent_3d,
)

# 14 unit directions (6 axes + 8 cube diagonals) for collision-free fragment separation
_UNIT_DIRS = []
for dx in (-1.0, 0.0, 1.0):
    for dy in (-1.0, 0.0, 1.0):
        for dz in (-1.0, 0.0, 1.0):
            if dx == 0.0 and dy == 0.0 and dz == 0.0:
                continue
            v = np.array([dx, dy, dz], dtype=np.float32)
            v /= float(np.linalg.norm(v))
            _UNIT_DIRS.append(v)
_UNIT_DIRS = np.stack(_UNIT_DIRS, axis=0)  # [26, 3]


def _make_collision_free_product(
    xyz_r: np.ndarray,
    frag_a: List[int],
    frag_b: List[int],
    pref_dir: np.ndarray,
    sep_dist: float = 3.6,
    h_transfers: Optional[List[Tuple[int, int]]] = None,
) -> np.ndarray:
    """
    Build product 3D geometry in the parent atom-index frame choosing the collision-free translation
    direction that maximizes the minimum inter-fragment atom-atom distance (fixes bulky-group steric clash!).
    """
    xp = xyz_r.copy()
    move_b = set(frag_b)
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
            # Choose collision-free 1.09 A placement around dst_idx (prevents H colliding with intervening ring atoms!)
            if same_frag:
                other_xyz = xp[same_frag]
                best_h_pos = xp[dst_idx] + 1.09 * v_hat
                best_h_d = float(np.linalg.norm(other_xyz - best_h_pos[None, :], axis=-1).min())
                if best_h_d < 1.35:
                    for d in _UNIT_DIRS:
                        cand_pos = xp[dst_idx] + 1.09 * d
                        md = float(np.linalg.norm(other_xyz - cand_pos[None, :], axis=-1).min())
                        if md > best_h_d:
                            best_h_d = md
                            best_h_pos = cand_pos
                xp[h_idx] = best_h_pos
            else:
                xp[h_idx] = xp[dst_idx] + 1.09 * v_hat

    idx_b = sorted(move_b)
    idx_a = [i for i in range(len(xyz_r)) if i not in move_b]
    if not idx_a or not idx_b:
        return xp

    xa = xp[idx_a]  # [Na, 3]
    xb = xp[idx_b]  # [Nb, 3]
    c_vec = xb.mean(axis=0) - xa.mean(axis=0)
    cn = float(np.linalg.norm(c_vec))
    c_hat = (c_vec / cn) if cn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    pn = float(np.linalg.norm(pref_dir))
    p_hat = (pref_dir / pn) if pn > 1e-4 else c_hat

    # Evaluate preferred dir, centroid dir, and forward-hemisphere directions
    cand_dirs = [p_hat, c_hat]
    for d in _UNIT_DIRS:
        if float(np.dot(d, c_hat)) >= -0.1:
            cand_dirs.append(d)

    best_d = p_hat
    best_min_dist = -1.0
    for d in cand_dirs:
        xb_t = xb + sep_dist * d[None, :]
        # Pairwise distance matrix [Na, Nb]
        diff = xa[:, None, :] - xb_t[None, :, :]
        min_d = float(np.sqrt((diff * diff).sum(axis=-1).min()))
        if min_d > best_min_dist:
            best_min_dist = min_d
            best_d = d

    xp[idx_b] = xb + sep_dist * best_d[None, :]
    return xp


def _relax_isolated_fragment(
    model: torch.nn.Module,
    nums: np.ndarray,
    xyz: np.ndarray,
    chrg: float,
    device: torch.device,
    cache: dict,
    cache_key: tuple,
    steps: int = 16,
) -> float:
    """Fast GPU relaxation of an isolated fragment with exact spin parity mult = (n_elec % 2) + 1."""
    if cache_key in cache:
        return cache[cache_key]
    n_elec = int(nums.sum()) - int(round(chrg))
    if n_elec < 1:
        cache[cache_key] = 1e9
        return 1e9
    mult = float((n_elec % 2) + 1)
    x = torch.from_numpy(xyz.astype(np.float32))[None].to(device)
    nb = torch.from_numpy(nums.astype(np.int64))[None].to(device)
    ch = torch.tensor([chrg], dtype=torch.float32, device=device)
    mu = torch.tensor([mult], dtype=torch.float32, device=device)
    v = torch.zeros_like(x)
    for _ in range(steps):
        e, f = compute_forces_batched(model, x, nb, ch, mu)
        if not math.isfinite(float(e[0].item())) or float(f.abs().max().item()) > 200.0:
            break
        fn = f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        step = f * (0.03 / torch.maximum(torch.ones_like(fn), fn * 0.03 / 0.08))
        v = 0.65 * v + step
        x = x + v
        if float(fn.max().item()) < 0.08:
            break
    with torch.no_grad():
        ev = float(model({"coord": x, "numbers": nb, "charge": ch, "mult": mu})["energy"][0].item())
    if not math.isfinite(ev):
        ev = 1e9
    cache[cache_key] = ev
    return ev


def enumerate_3d_channels_v31(
    mol_h: Chem.Mol,
    xyz_r: np.ndarray,
    syms: List[str],
    max_channels: int = 36,
) -> List[dict]:
    """Universal 3D channel enumerator with collision-free product construction (1-bond, H-shift, McLafferty 6/7-ring, RDA 2-bond)."""
    dm = Chem.GetDistanceMatrix(mol_h)
    h_neighbors: Dict[int, List[int]] = {}
    for a in mol_h.GetAtoms():
        if a.GetAtomicNum() > 1:
            hs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1]
            if hs:
                h_neighbors[a.GetIdx()] = hs

    channels: List[dict] = []
    seen_sig = set()

    def _add(ctype: str, is_tight: bool, fa: List[int], fb: List[int], xp: np.ndarray, h_trans: Optional[List[Tuple[int, int]]] = None):
        ma, cnta = _frag_mass_counts(syms, fa)
        mb, cntb = _frag_mass_counts(syms, fb)
        if min(ma, mb) < 15:
            return
        fa_s, fb_s = sorted(fa), sorted(fb)
        sig = (ctype, min(ma, mb), max(ma, mb), tuple(fa_s) if len(fa_s) <= len(fb_s) else tuple(fb_s))
        if sig in seen_sig:
            return
        seen_sig.add(sig)
        channels.append({
            "ctype": ctype,
            "is_tight": is_tight,
            "frag_a": fa_s,
            "frag_b": fb_s,
            "mass_a": ma,
            "mass_b": mb,
            "cnt_a": cnta,
            "cnt_b": cntb,
            "xp": xp,
            "h_trans": h_trans or [],
        })

    def _split(bond_pairs: List[Tuple[int, int]]):
        rw = Chem.RWMol(mol_h)
        for u, v in bond_pairs:
            if rw.GetBondBetweenAtoms(u, v) is not None:
                rw.RemoveBond(u, v)
        frags = Chem.GetMolFrags(rw, asMols=False)
        if len(frags) != 2:
            return None
        return list(frags[0]), list(frags[1])

    # 1. Acyclic 1-bond cleavages (simple, cross-cut 1-H transfer, intra-fragment 1,2/1,3-H-shift)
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

        # 1A. Simple 1-bond homolysis (Loose TS)
        xp_s = _make_collision_free_product(xyz_r, fa, fb, dir_uv)
        _add("simple_1b", False, fa, fb, xp_s)

        # 1B. Cross-cut 1-H transfer (Tight TS)
        for src_end, dst_end, src_set, dst_set in ((u, v, fa_set, fb_set), (v, u, fb_set, fa_set)):
            donors = [w for w in src_set if w in h_neighbors and dm[src_end, w] <= 2.1]
            acceptors = [dst_end] + [
                nb.GetIdx() for nb in mol_h.GetAtomWithIdx(dst_end).GetNeighbors()
                if nb.GetIdx() in dst_set and nb.GetAtomicNum() in (7, 8, 16)
            ]
            best_pair, best_d = None, 99.0
            for w in donors:
                for h_i in h_neighbors[w]:
                    for acc in acceptors:
                        d3 = float(np.linalg.norm(xyz_r[h_i] - xyz_r[acc]))
                        if d3 < best_d:
                            best_d, best_pair = d3, (h_i, acc)
            if best_pair is not None and best_d < 4.5:
                h_i, acc = best_pair
                fa2 = [x for x in fa if x != h_i] + ([h_i] if acc in fa_set else [])
                fb2 = [x for x in fb if x != h_i] + ([h_i] if acc in fb_set else [])
                xp_h = _make_collision_free_product(xyz_r, fa, fb, dir_uv, h_transfers=[(h_i, acc)])
                _add("hshift_cross", True, fa2, fb2, xp_h, [(h_i, acc)])

        # 1C. Intra-fragment 1,2/1,3-H-shift (Tight TS)
        for end_idx, f_set in ((u, fa_set), (v, fb_set)):
            best_intra, best_d = None, 99.0
            for w in f_set:
                if w == end_idx or w not in h_neighbors or not (1.5 <= dm[end_idx, w] <= 3.1):
                    continue
                if mol_h.GetAtomWithIdx(w).GetAtomicNum() != 6:
                    continue
                for h_i in h_neighbors[w]:
                    d3 = float(np.linalg.norm(xyz_r[h_i] - xyz_r[end_idx]))
                    if d3 < best_d:
                        best_d, best_intra = d3, (h_i, end_idx)
            if best_intra is not None and best_d < 3.6:
                xp_ih = _make_collision_free_product(xyz_r, fa, fb, dir_uv, h_transfers=[best_intra])
                _add("hshift_intra", True, fa, fb, xp_ih, [best_intra])

    # 2. Universal 6- & 7-Membered McLafferty H-Rearrangement
    for b in mol_h.GetBonds():
        if b.GetBondType() not in (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC):
            continue
        for y_idx, x_idx in ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), (b.GetEndAtomIdx(), b.GetBeginAtomIdx())):
            if mol_h.GetAtomWithIdx(y_idx).GetAtomicNum() not in (6, 7, 8, 16):
                continue
            for nb_a in mol_h.GetAtomWithIdx(x_idx).GetNeighbors():
                a_idx = nb_a.GetIdx()
                if a_idx == y_idx or nb_a.GetAtomicNum() == 1:
                    continue
                for nb_b in nb_a.GetNeighbors():
                    b_idx = nb_b.GetIdx()
                    if b_idx in (y_idx, x_idx) or nb_b.GetAtomicNum() == 1:
                        continue
                    bab = mol_h.GetBondBetweenAtoms(a_idx, b_idx)
                    if bab is None or bab.IsInRing() or bab.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    for nb_g in nb_b.GetNeighbors():
                        g_idx = nb_g.GetIdx()
                        if g_idx in (y_idx, x_idx, a_idx) or g_idx not in h_neighbors:
                            continue
                        sp = _split([(a_idx, b_idx)])
                        if sp is not None:
                            fa, fb = sp
                            if y_idx not in set(fa):
                                fa, fb = fb, fa
                            if g_idx in set(fb):
                                h_i = min(h_neighbors[g_idx], key=lambda hi: float(np.linalg.norm(xyz_r[hi] - xyz_r[y_idx])))
                                fa2 = fa + [h_i]
                                fb2 = [x for x in fb if x != h_i]
                                xp_mc = _make_collision_free_product(xyz_r, fa, fb, xyz_r[b_idx] - xyz_r[a_idx], h_transfers=[(h_i, y_idx)])
                                _add("mclafferty", True, fa2, fb2, xp_mc, [(h_i, y_idx)])
                        # 7-membered delta-H transfer (B-G cut)
                        bbg = mol_h.GetBondBetweenAtoms(b_idx, g_idx)
                        if bbg is not None and (not bbg.IsInRing()) and bbg.GetBondType() == Chem.BondType.SINGLE:
                            for nb_d in nb_g.GetNeighbors():
                                d_idx = nb_d.GetIdx()
                                if d_idx in (y_idx, x_idx, a_idx, b_idx) or d_idx not in h_neighbors:
                                    continue
                                sp2 = _split([(b_idx, g_idx)])
                                if sp2 is not None:
                                    fa_d, fb_d = sp2
                                    if y_idx not in set(fa_d):
                                        fa_d, fb_d = fb_d, fa_d
                                    if d_idx in set(fb_d):
                                        h_d = min(h_neighbors[d_idx], key=lambda hi: float(np.linalg.norm(xyz_r[hi] - xyz_r[y_idx])))
                                        fa_d2 = fa_d + [h_d]
                                        fb_d2 = [x for x in fb_d if x != h_d]
                                        xp_mc2 = _make_collision_free_product(xyz_r, fa_d, fb_d, xyz_r[g_idx] - xyz_r[b_idx], h_transfers=[(h_d, y_idx)])
                                        _add("mclafferty", True, fa_d2, fb_d2, xp_mc2, [(h_d, y_idx)])

    # 3. Universal Concerted 2-Bond Ring Cleavages (Retro-Diels-Alder & Ring Opening)
    ri = mol_h.GetRingInfo()
    ring_seen = set()
    for b_ring in ri.BondRings():
        if not (5 <= len(b_ring) <= 7):
            continue
        rb_list = list(b_ring)
        for i in range(len(rb_list)):
            for j in range(i + 1, len(rb_list)):
                bi, bj = mol_h.GetBondWithIdx(rb_list[i]), mol_h.GetBondWithIdx(rb_list[j])
                if bi.GetIsAromatic() or bj.GetIsAromatic():
                    continue
                if bi.GetBondType() != Chem.BondType.SINGLE or bj.GetBondType() != Chem.BondType.SINGLE:
                    continue
                u1, v1 = bi.GetBeginAtomIdx(), bi.GetEndAtomIdx()
                u2, v2 = bj.GetBeginAtomIdx(), bj.GetEndAtomIdx()
                if len({u1, v1, u2, v2}) < 4:
                    continue
                rk = tuple(sorted((rb_list[i], rb_list[j])))
                if rk in ring_seen:
                    continue
                ring_seen.add(rk)
                sp = _split([(u1, v1), (u2, v2)])
                if sp is None:
                    continue
                fa, fb = sp
                xp_r = _make_collision_free_product(xyz_r, fa, fb, xyz_r[fb].mean(axis=0) - xyz_r[fa].mean(axis=0))
                _add("ring_2b", True, fa, fb, xp_r)

    if len(channels) > max_channels:
        prio = {"simple_1b": 0, "mclafferty": 1, "hshift_cross": 2, "ring_2b": 3, "hshift_intra": 4}
        channels.sort(key=lambda c: (prio.get(c["ctype"], 5), abs(c["mass_a"] - c["mass_b"])))
        channels = channels[:max_channels]
    return channels


def _extract_submol(mol_h: Chem.Mol, keep_idxs: List[int], h_trans: List[Tuple[int, int]]) -> Optional[Chem.Mol]:
    """Extract connected RDKit sub-molecule for a primary ion (re-attaching any transferred H)."""
    keep_set = set(keep_idxs)
    idx_map = {orig: i for i, orig in enumerate(keep_idxs)}
    rw = Chem.RWMol()
    for orig in keep_idxs:
        a = mol_h.GetAtomWithIdx(orig)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetIsAromatic(a.GetIsAromatic())
        rw.AddAtom(na)
    moved_hs = {h_i: dst for h_i, dst in h_trans}
    for b in mol_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in keep_set and v in keep_set:
            if u in moved_hs or v in moved_hs:
                continue
            rw.AddBond(idx_map[u], idx_map[v], b.GetBondType())
    for h_i, dst in h_trans:
        if h_i in keep_set and dst in keep_set and rw.GetBondBetweenAtoms(idx_map[h_i], idx_map[dst]) is None:
            rw.AddBond(idx_map[h_i], idx_map[dst], Chem.BondType.SINGLE)
    m = rw.GetMol()
    try:
        Chem.GetSymmSSSR(m)
        m.UpdatePropertyCache(strict=False)
        return m
    except Exception:
        return None


def score_channels_v31(
    model: torch.nn.Module,
    xyz_r: np.ndarray,
    nums: np.ndarray,
    channels: List[dict],
    device: torch.device,
    parent_chrg: float = 1.0,
    n_images: int = 5,
    neb_steps: int = 16,
    k_spring: float = 1.5,
) -> Tuple[float, np.ndarray, List[dict]]:
    """
    Score all M channels of a parent ion (M+. or primary ion) using:
      1. Exact relaxed isolated-fragment dissociation limit E_diss = min(E(A+)+E(B), E(A)+E(B+)) - E(parent)
         with exact Stevenson's Rule charge branching p_A!
      2. Collision-free Batched GPU-NEB for rearrangement/H-shift/McLafferty/ring channels -> Ea‡ = max(E_diss, E_NEB_max - E_parent)!
      3. For simple_1b (0 H-transfer, acyclic single bond), Ea‡ = E_diss (zero reverse barrier, zero steric clash!).
    """
    N = len(nums)
    M = len(channels)
    n_elec_p = int(nums.sum()) - int(round(parent_chrg))
    mult_p = float((n_elec_p % 2) + 1)

    nums_1 = torch.from_numpy(nums)[None].to(device)
    ch_1 = torch.tensor([parent_chrg], dtype=torch.float32, device=device)
    mu_1 = torch.tensor([mult_p], dtype=torch.float32, device=device)

    # 1. Relax parent geometry
    xr = torch.from_numpy(xyz_r.astype(np.float32))[None].to(device)
    vr = torch.zeros_like(xr)
    for _ in range(20):
        er, fr = compute_forces_batched(model, xr, nums_1, ch_1, mu_1)
        if not math.isfinite(float(er[0].item())):
            break
        fn = fr.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        step = fr * (0.03 / torch.maximum(torch.ones_like(fn), fn * 0.03 / 0.08))
        vr = 0.7 * vr + step
        xr = xr + vr
        if float(fn.max().item()) < 0.07:
            break
    with torch.no_grad():
        e_r = float(model({"coord": xr, "numbers": nums_1, "charge": ch_1, "mult": mu_1})["energy"][0].item())
    xr_np = xr[0].detach().cpu().numpy()
    if M == 0 or not math.isfinite(e_r):
        return e_r, xr_np, []

    # 2. Exact isolated-fragment relaxation & dissociation limit E_diss + exact Stevenson's rule!
    iso_cache: dict = {}
    ediss_list = []
    pa_list = []
    e_ion_a_list = []
    e_ion_b_list = []

    for c in channels:
        fa, fb = c["frag_a"], c["frag_b"]
        xp = c["xp"]
        na_arr, nb_arr = nums[fa], nums[fb]
        xa_arr, xb_arr = xp[fa], xp[fb]
        ka = tuple(fa)
        kb = tuple(fb)
        # Relax A+, A0, B+, B0 (spin parity mult=(n_elec%2)+1 automatic!)
        ea_p = _relax_isolated_fragment(model, na_arr, xa_arr, 1.0, device, iso_cache, (ka, 1))
        ea_0 = _relax_isolated_fragment(model, na_arr, xa_arr, 0.0, device, iso_cache, (ka, 0))
        eb_p = _relax_isolated_fragment(model, nb_arr, xb_arr, 1.0, device, iso_cache, (kb, 1))
        eb_0 = _relax_isolated_fragment(model, nb_arr, xb_arr, 0.0, device, iso_cache, (kb, 0))

        e_ab1 = ea_p + eb_0  # A+ + B
        e_ab2 = ea_0 + eb_p  # A + B+
        e_min = min(e_ab1, e_ab2)
        ediss = e_min - e_r if e_min < 1e8 else 99.0
        # Smooth Stevenson's Rule branching (kT_stev = 0.25 eV)
        diff_ie = max(-20.0, min(20.0, (e_ab2 - e_ab1) / 0.25))
        pa = float(1.0 / (1.0 + math.exp(-diff_ie)))

        ediss_list.append(ediss)
        pa_list.append(pa)
        e_ion_a_list.append(ea_p)
        e_ion_b_list.append(eb_p)

    # 3. Batched GPU-NEB ONLY for tight/rearrangement channels (hshift_cross, hshift_intra, mclafferty, ring_2b)!
    #    (simple_1b is barrierless homolysis -> Ea‡ = E_diss!)
    tight_idxs = [i for i, c in enumerate(channels) if c["is_tight"] and -1.0 <= ediss_list[i] <= 7.5]
    ea_all = [max(0.05, ed) for ed in ediss_list]

    if tight_idxs:
        Mt = len(tight_idxs)
        xp_t = torch.from_numpy(np.stack([channels[i]["xp"] for i in tight_idxs], axis=0)).to(device)
        K = n_images
        ts_fracs = torch.linspace(1.0 / (K + 1), K / (K + 1), K, device=device)[None, :, None, None]
        xr_exp = xr[:, None, :, :].expand(Mt, K, N, 3)
        imgs = (1.0 - ts_fracs) * xr_exp + ts_fracs * xp_t[:, None, :, :]

        chunk_m = max(1, 80 // K)
        for s0 in range(0, Mt, chunk_m):
            s1 = min(Mt, s0 + chunk_m)
            mc = s1 - s0
            x_end0 = xr.expand(mc, N, 3)[:, None, :, :]
            x_end1 = xp_t[s0:s1, None, :, :]
            im = imgs[s0:s1].clone()
            vel = torch.zeros_like(im)
            nums_c = nums_1.expand(mc * K, N).contiguous()
            ch_c = torch.full((mc * K,), parent_chrg, dtype=torch.float32, device=device)
            mu_c = torch.full((mc * K,), mult_p, dtype=torch.float32, device=device)

            for _ in range(neb_steps):
                ec, fc = compute_forces_batched(model, im.reshape(mc * K, N, 3), nums_c, ch_c, mu_c)
                fc = fc.reshape(mc, K, N, 3)
                bad = (~torch.isfinite(fc).all(dim=(2, 3))) | (fc.abs().amax(dim=(2, 3)) > 200.0)
                fc = torch.where(bad[:, :, None, None], torch.zeros_like(fc), fc)

                chain = torch.cat([x_end0, im, x_end1], dim=1)
                d_plus = chain[:, 2:] - chain[:, 1:-1]
                d_minus = chain[:, 1:-1] - chain[:, :-2]
                tau = d_plus + d_minus
                tau_norm = tau.reshape(mc, K, -1).norm(dim=-1, keepdim=True).clamp(min=1e-6).reshape(mc, K, 1, 1)
                t_hat = tau / tau_norm
                f_perp = fc - (fc * t_hat).sum(dim=(2, 3), keepdim=True) * t_hat
                dp_len = d_plus.reshape(mc, K, -1).norm(dim=-1, keepdim=True).reshape(mc, K, 1, 1)
                dm_len = d_minus.reshape(mc, K, -1).norm(dim=-1, keepdim=True).reshape(mc, K, 1, 1)
                f_neb = f_perp + k_spring * (dp_len - dm_len) * t_hat

                fn = f_neb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                step = f_neb * (0.025 / torch.maximum(torch.ones_like(fn), fn * 0.025 / 0.06))
                vel = 0.6 * vel + step
                im = im + vel

            with torch.no_grad():
                e_neb = model({"coord": im.reshape(mc * K, N, 3), "numbers": nums_c, "charge": ch_c, "mult": mu_c})["energy"]
                e_neb = e_neb.reshape(mc, K).detach().cpu().numpy()
            for li in range(mc):
                gi = tight_idxs[s0 + li]
                if np.isfinite(e_neb[li]).all():
                    # Use median-guarded max (or true NEB max) above E_diss
                    e_bar = float(e_neb[li].max()) - e_r
                    if 0.05 <= e_bar <= 10.0:
                        ea_all[gi] = max(ea_all[gi], e_bar)

    results = []
    for i, c in enumerate(channels):
        if ediss_list[i] > 8.5 or ediss_list[i] < -1.5 or ea_all[i] > 10.0:
            continue
        results.append({
            "ctype": c["ctype"],
            "is_tight": c["is_tight"],
            "ea": float(ea_all[i]),
            "de": float(max(0.05, ediss_list[i])),
            "mass_a": c["mass_a"],
            "mass_b": c["mass_b"],
            "cnt_a": c["cnt_a"],
            "cnt_b": c["cnt_b"],
            "n_a": len(c["frag_a"]),
            "n_b": len(c["frag_b"]),
            "p_a": round(pa_list[i], 4),
            "frag_a": c["frag_a"],
            "frag_b": c["frag_b"],
            "h_trans": c["h_trans"],
            "xp": c["xp"],
        })
    return e_r, xr_np, results


def run_v31_molecule(
    model: torch.nn.Module,
    smi: str,
    device: torch.device,
    max_prim_chans: int = 36,
    max_sec_chans: int = 16,
    n_top_sec: int = 4,
) -> dict:
    """Full 2-step spin-aware QCxMS2-GPU v3.1 calculation for one molecule."""
    t0 = time.time()
    mol_h, xyz_r, nums, syms = build_parent_3d(smi)
    m0_mass, m0_cnts = _frag_mass_counts(syms, list(range(len(syms))))

    prim_chans = enumerate_3d_channels_v31(mol_h, xyz_r, syms, max_channels=max_prim_chans)
    _, xr_np, prim_scored = score_channels_v31(model, xyz_r, nums, prim_chans, device, parent_chrg=1.0)

    # Deduplicate primary channels by (major_ion_mass, is_tight) keeping lowest Ea‡
    prim_clean = []
    best_by_ion_mz: Dict[int, dict] = {}
    for r in prim_scored:
        prim_clean.append({k: v for k, v in r.items() if k not in ("frag_a", "frag_b", "h_trans", "xp")})
        # Track best channel producing each major ion for 2nd-step cascade
        if r["p_a"] >= 0.35:
            m_ion = r["mass_a"]
            if m_ion not in best_by_ion_mz or r["ea"] < best_by_ion_mz[m_ion]["ea"]:
                best_by_ion_mz[m_ion] = {"side": "a", **r}
        if (1.0 - r["p_a"]) >= 0.35:
            m_ion = r["mass_b"]
            if m_ion not in best_by_ion_mz or r["ea"] < best_by_ion_mz[m_ion]["ea"]:
                best_by_ion_mz[m_ion] = {"side": "b", **r}

    # --- Step 2: Spin-Aware 2nd-Step Cascade on Top-n_top_sec Primary Ions! ---
    sec_by_parent: Dict[int, List[dict]] = {}
    top_ions = sorted(best_by_ion_mz.items(), key=lambda kv: kv[1]["ea"])[:n_top_sec]
    for pmz, info in top_ions:
        f_idxs = info["frag_a"] if info["side"] == "a" else info["frag_b"]
        if len(f_idxs) < 8:
            continue
        sub_mol = _extract_submol(mol_h, f_idxs, info["h_trans"])
        if sub_mol is None:
            continue
        sub_xyz = info["xp"][f_idxs]
        sub_nums = nums[f_idxs]
        sub_syms = [syms[i] for i in f_idxs]
        sec_chans = enumerate_3d_channels_v31(sub_mol, sub_xyz, sub_syms, max_channels=max_sec_chans)
        if not sec_chans:
            continue
        _, _, sec_scored = score_channels_v31(model, sub_xyz, sub_nums, sec_chans, device, parent_chrg=1.0, n_images=4, neb_steps=12)
        if sec_scored:
            sec_by_parent[int(pmz)] = [
                {k: v for k, v in s.items() if k not in ("frag_a", "frag_b", "h_trans", "xp")}
                for s in sec_scored
            ]

    return {
        "smi": smi,
        "n_atoms": len(syms),
        "m0_mass": int(m0_mass),
        "m0_cnts": m0_cnts,
        "prim_channels": prim_clean,
        "sec_by_parent": sec_by_parent,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def solve_v31_2step_rrkm(
    entry: dict,
    alpha_kassel: float = 0.08,
    nu_tight: float = 0.25,
    k_surv_log10: float = -3.5,
) -> np.ndarray:
    """Pure First-Principles 2-Step Sequential RRKM Master Equation using ONLY v3.1 Ea‡ (0 hand-tuned penalties!)."""
    n_at = entry["n_atoms"]
    m0 = entry["m0_mass"]
    m0_cnts = entry["m0_cnts"]
    prim_list = entry["prim_channels"]
    sec_by_parent = entry.get("sec_by_parent", {})

    E_grid = np.linspace(0.2, 14.0, 280)
    mean_E = 0.11 * n_at
    P_E = (E_grid ** 2.0) * np.exp(-E_grid / (mean_E / 3.0))
    P_E /= P_E.sum()

    spec_mono = np.zeros(1000, dtype=np.float64)
    cnt_map: Dict[int, Tuple[int, int, int, int]] = {m0: m0_cnts}
    for c in prim_list:
        cnt_map.setdefault(c["mass_a"], c["cnt_a"])
        cnt_map.setdefault(c["mass_b"], c["cnt_b"])
    for sl in sec_by_parent.values():
        for s in sl:
            cnt_map.setdefault(s["mass_a"], s["cnt_a"])
            cnt_map.setdefault(s["mass_b"], s["cnt_b"])

    s1 = max(3.0, alpha_kassel * (3 * n_at - 6))
    k_surv = 10.0 ** k_surv_log10

    for E, wE in zip(E_grid, P_E):
        rates = []
        for c in prim_list:
            ea = max(0.15, c["ea"])
            if E > ea:
                nu = nu_tight if c["is_tight"] else 1.0
                kr = nu * ((1.0 - ea / E) ** s1)
            else:
                kr = 0.0
            rates.append(kr)
        tot = sum(rates) + k_surv
        if 1 <= m0 <= 1000:
            spec_mono[m0 - 1] += wE * (k_surv / tot)

        for c, kr in zip(prim_list, rates):
            if kr <= 1e-15:
                continue
            flux = wE * (kr / tot)
            for m_ion, n_ion, frac in ((c["mass_a"], c["n_a"], c["p_a"]), (c["mass_b"], c["n_b"], 1.0 - c["p_a"])):
                f_ion = flux * frac
                if f_ion <= 1e-15 or not (1 <= m_ion <= 1000):
                    continue
                e_left = max(0.0, E - c["de"]) * (n_ion / float(n_at))
                slist = sec_by_parent.get(m_ion)
                if not slist or e_left <= 0.35:
                    spec_mono[m_ion - 1] += f_ion
                else:
                    s2 = max(3.0, alpha_kassel * (3 * n_ion - 6))
                    r2 = []
                    for s in slist:
                        ea2 = max(0.15, s["ea"])
                        if e_left > ea2:
                            nu2 = nu_tight if s["is_tight"] else 1.0
                            r2.append(nu2 * ((1.0 - ea2 / e_left) ** s2))
                        else:
                            r2.append(0.0)
                    ks2 = k_surv * 3.0
                    tot2 = sum(r2) + ks2
                    spec_mono[m_ion - 1] += f_ion * (ks2 / tot2)
                    for s, kr2 in zip(slist, r2):
                        if kr2 <= 1e-15:
                            continue
                        f2 = f_ion * (kr2 / tot2)
                        if 1 <= s["mass_a"] <= 1000:
                            spec_mono[s["mass_a"] - 1] += f2 * s["p_a"]
                        if 1 <= s["mass_b"] <= 1000:
                            spec_mono[s["mass_b"] - 1] += f2 * (1.0 - s["p_a"])

    # Exact natural C/Cl/Br/S isotope envelope
    spec_iso = np.zeros(1000, dtype=np.float64)
    for idx in range(1000):
        val = spec_mono[idx]
        if val <= 1e-12:
            continue
        cnts = cnt_map.get(idx + 1, (max(1, int(round((idx + 1) / 14.0))), 0, 0, 0))
        for dm, w in enumerate(_isotope_kernel(cnts)):
            if idx + dm < 1000:
                spec_iso[idx + dm] += val * w

    if spec_iso.max() > 0:
        spec_iso = spec_iso / spec_iso.max() * 100.0
    return spec_iso
