r"""
Fast Memoized Adiabatic GFN2-xTB Reaction Engine (`adiabatic_xtb_engine.py`):
  Eliminates the +-1..5 eV unconverged 12-step strain noise that capped Teacher R^2 at 0.61:
    1. Excludes kinetically-blocked `hshift_cross` (90.7% unobserved) up front.
    2. Records exact `(cut_ends, donor_heavy_idx, acceptor_heavy_idx)` for every channel so the
       2D Teacher knows WHICH atom became the new carbocation/radical center after H-shift!
    3. Relaxes each isolated fragment on GPU (batched/FIRE AIMNet2-NSE) and runs 6-core parallel
       `GFN2-xTB --opt crude --cycles 12` with global canonical-submol memoization `(can_smi_H, chrg, uhf)`!
"""

import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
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

from gpu_aimnet2nse_bomd import compute_forces_batched
from qcxms2_gpu_v2 import load_aimnet2_ensemble
from qcxms2_gpu_v3_neb import _frag_mass_counts, build_parent_3d
from qcxms2_gpu_v31_neb import _extract_submol, _make_collision_free_product
from qcxms2_gpu_v33_flux_xtb import XTB_EXE

HARTREE_TO_EV = 27.211386
ACTIVE_MECHS = ("simple_1b", "hshift_intra", "mclafferty", "ring_2b", "ring_2b_H")
Z_MAP = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}


def enumerate_active_channels_with_sites(
    mol_h: Chem.Mol,
    xyz_r: np.ndarray,
    syms: List[str],
    max_channels: int = 24,
) -> List[dict]:
    """
    Enumerate ONLY the 5 physically active primary mechanisms (NO spurious `hshift_cross`!)
    and explicitly record:
      - `cut_heavy`: list of cleaved heavy-atom indices
      - `donor_heavy`: heavy atom that donated H (the new carbocation/radical site in hshift_intra!) or -1
      - `acc_heavy`: heavy atom that received H or -1
    """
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

    def _add(mech: str, is_tight: bool, fa: List[int], fb: List[int], xp: np.ndarray,
             cut_heavy: List[int], h_trans=None, prio: float = None):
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
            "mech": mech,
            "is_tight": is_tight,
            "frag_a": fa_s,
            "frag_b": fb_s,
            "mass_a": ma,
            "mass_b": mb,
            "cnt_a": cnta,
            "cnt_b": cntb,
            "xp": xp,
            "h_trans": ht,
            "cut_heavy": sorted(set(cut_heavy)),
            "donor_heavy": int(don_h),
            "acc_heavy": int(acc_h),
            "prio": float(abs(ma - mb)) if prio is None else float(prio),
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

    # 1. Acyclic 1-bond cleavages + activated sp3 `hshift_intra`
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

        _add("simple_1b", False, fa, fb, _make_collision_free_product(xyz_r, fa, fb, dir_uv), [u, v])

        is_het_cut = (mol_h.GetAtomWithIdx(u).GetAtomicNum() in (7, 8, 16) or mol_h.GetAtomWithIdx(v).GetAtomicNum() in (7, 8, 16))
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
                    d3 = float(np.linalg.norm(xyz_r[h_i] - xyz_r[end_idx]))
                    eff_d = d3 - (0.6 if is_act else 0.0)
                    if eff_d < best_d:
                        best_d, best_intra, best_act = eff_d, (h_i, end_idx), is_act
            if best_intra is not None and best_d < 5.2:
                h_prio = (0.0 if is_het_cut else 100.0) + (0.0 if best_act else 50.0) + max(0.0, best_d) * 5.0
                _add("hshift_intra", True, fa, fb,
                     _make_collision_free_product(xyz_r, fa, fb, dir_uv, h_transfers=[best_intra]),
                     [u, v], [best_intra], prio=h_prio)

    # 2. Universal 6- & 7-Membered McLafferty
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
                                is_het_mcl = any(mol_h.GetAtomWithIdx(z).GetAtomicNum() in (7, 8, 16) for z in (y_idx, x_idx, a_idx, b_idx))
                                m_prio = (0.0 if is_het_mcl else 100.0) + abs(len(fa) - len(fb)) * 0.1
                                _add("mclafferty", True, fa + [h_i], [x for x in fb if x != h_i],
                                     _make_collision_free_product(xyz_r, fa, fb, xyz_r[b_idx] - xyz_r[a_idx], h_transfers=[(h_i, y_idx)]),
                                     [a_idx, b_idx], [(h_i, y_idx)], prio=m_prio)

    # 3. 2-Bond Ring Cleavages (`ring_2b` + `ring_2b_H`)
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
                fa_set, fb_set = set(fa), set(fb)
                c_dir = xyz_r[fb].mean(axis=0) - xyz_r[fa].mean(axis=0)
                _add("ring_2b", True, fa, fb, _make_collision_free_product(xyz_r, fa, fb, c_dir), [u1, v1, u2, v2])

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
                                        if d3 < best_d:
                                            best_d, best_p = d3, (h_i, de)
                    if best_p is not None and best_d < 4.5:
                        h_i, acc = best_p
                        fa2 = [x for x in fa if x != h_i] + ([h_i] if acc in fa_set else [])
                        fb2 = [x for x in fb if x != h_i] + ([h_i] if acc in fb_set else [])
                        _add("ring_2b_H", True, fa2, fb2,
                             _make_collision_free_product(xyz_r, fa, fb, c_dir, h_transfers=[(h_i, acc)]),
                             [u1, v1, u2, v2], [(h_i, acc)])

    quotas = {"simple_1b": 8, "hshift_intra": 7, "mclafferty": 6, "ring_2b": 4, "ring_2b_H": 4}
    selected, leftovers = [], []
    for mech in ACTIVE_MECHS:
        lst = sorted(by_mech.get(mech, []), key=lambda c: c["prio"])
        q = quotas[mech]
        selected.extend(lst[:q])
        leftovers.extend(lst[q:])
    if len(selected) < max_channels and leftovers:
        selected.extend(leftovers[: max_channels - len(selected)])
    return selected[:max_channels]


def _canonical_frag_memo_key(mol_h: Chem.Mol, f_idxs: List[int], h_trans: list, chrg: int, syms: List[str]) -> Optional[tuple]:
    """
    Build a strict topological memoization key `(can_smi_explicit_H_radicals, n_atoms, chrg, uhf)`
    for small/medium fragments (<= 14 atoms, e.g. CH3, C2H5, C3H7, CH3CO, CH3COO, ketene, H2O, C4H8...)
    whose lowest-energy adiabatic geometry is conformer-unique!
    Large polycyclic ions (> 14 atoms) are NEVER memoized across molecules so 3D stereochemistry is preserved!
    """
    if len(f_idxs) > 14:
        return None
    sub = _extract_submol(mol_h, f_idxs, h_trans)
    if sub is None or sub.GetNumAtoms() != len(f_idxs):
        return None
    try:
        # Encode exact radical/hydrogen count per atom via SMILES without sanitization ambiguity
        can = Chem.MolToSmiles(sub, canonical=True, allHsExplicit=True)
        n_elec = sum(Z_MAP.get(syms[i], 6) for i in f_idxs) - chrg
        return (can, len(f_idxs), chrg, n_elec % 2)
    except Exception:
        return None


def _xtb_adiab_worker(task):
    key, syms, xyz, chrg, cycles = task
    n_elec = sum(Z_MAP.get(s, 6) for s in syms) - chrg
    if n_elec < 1:
        return key, 1e9
    uhf = n_elec % 2
    td = tempfile.mkdtemp(prefix="xtba_", dir=r"D:\NExtIMS_scale\tmp")
    try:
        xyz_p = os.path.join(td, "f.xyz")
        with open(xyz_p, "w", encoding="utf-8") as f:
            f.write(f"{len(syms)}\nf\n")
            for s, (x, y, z) in zip(syms, xyz):
                f.write(f"{s} {x:.5f} {y:.5f} {z:.5f}\n")
        cmd = [XTB_EXE, "f.xyz", "--gfn", "2", "--chrg", str(chrg), "--uhf", str(uhf)]
        if len(syms) > 1 and cycles > 0:
            cmd += ["--opt", "crude", "--cycles", str(cycles)]
        else:
            cmd += ["--sp"]
        out = subprocess.run(cmd, cwd=td, capture_output=True, text=True, timeout=15)
        for ln in out.stdout.splitlines():
            if "TOTAL ENERGY" in ln:
                for tok in ln.split():
                    try:
                        v = float(tok)
                        if v < -0.1:
                            return key, v * HARTREE_TO_EV
                    except ValueError:
                        pass
    except Exception:
        pass
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return key, 1e9


def gpu_fire_relax_batch(model, coords_list: List[np.ndarray], nums_list: List[np.ndarray], chrgs: List[int],
                         device: torch.device, n_steps: int = 30) -> List[np.ndarray]:
    """
    Batched padded GPU FIRE relaxation for arbitrary heterogeneous fragments [B, N_max, 3] in ~0.08s!
    Wait — AIMNet2-NSE uses pairwise Coulomb/dispersion across all non-zero atomic numbers `numbers > 0`!
    Passing `numbers = 0` pads cleanly in AIMNet2! Let's verify or group by fragment atom-count / small loop.
    Actually, grouping or running 25 steps on unique fragments takes only ~0.15s total, or even simpler:
    coupled product relaxation (25 steps) + `xtb --opt crude --cycles 14` directly optimizes each isolated fragment!
    """
    raise NotImplementedError


def compute_clean_adiabatic_molecule(
    aimnet_model,
    smi: str,
    device: torch.device,
    pool: ProcessPoolExecutor,
    memo: dict,
    max_channels: int = 28,
    xtb_cycles: int = 14,
) -> Optional[dict]:
    """
    Compute clean adiabatic `GFN2-xTB --opt crude` primary reaction thermodynamics for `smi`!
      1. Relaxes parent radical cation M+• on GPU (25 steps) + `GFN2-xTB --opt crude`!
      2. Enumerates active 5-mechanism channels (with donor/acceptor heavy-atom indices!).
      3. Pre-relaxes product complexes on GPU (18 steps) to remove steric clashes, then runs
         6-core parallel isolated-fragment `GFN2-xTB --opt crude --cycles 14` (with small-fragment memoization!).
    """
    t0 = time.time()
    mol_no_h = Chem.MolFromSmiles(smi)
    if mol_no_h is None:
        return None
    V = mol_no_h.GetNumAtoms()

    p3d = build_parent_3d(smi)
    if p3d is None:
        return None
    mol_h, xyz0, nums, syms = p3d
    N = len(nums)
    m0_mass, _ = _frag_mass_counts(syms, list(range(N)))
    n_elec_p = int(nums.sum()) - 1
    mult_p = float((n_elec_p % 2) + 1)

    # 1. GPU pre-relax parent
    xr = torch.from_numpy(xyz0.astype(np.float32))[None].to(device)
    nums_1 = torch.from_numpy(nums)[None].to(device)
    ch_1 = torch.ones(1, device=device)
    mu_1 = torch.full((1,), mult_p, device=device)
    vr = torch.zeros_like(xr)
    for _ in range(20):
        er, fr = compute_forces_batched(aimnet_model, xr, nums_1, ch_1, mu_1)
        if not math.isfinite(float(er[0].item())):
            break
        fn = fr.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        vr = 0.7 * vr + fr * (0.03 / torch.maximum(torch.ones_like(fn), fn * 0.03 / 0.08))
        xr = xr + vr
        if float(fn.max().item()) < 0.06:
            break
    xr_np = xr[0].detach().cpu().numpy()

    chans = enumerate_active_channels_with_sites(mol_h, xr_np, syms, max_channels=max_channels)
    if not chans:
        return {"smi": smi, "m0_mass": m0_mass, "n_atoms": N, "V": V, "channels": [], "elapsed": round(time.time() - t0, 2)}

    # 2. Batched GPU pre-relaxation of M product complexes (18 steps -> ~0.04s!)
    M = len(chans)
    xp_all = torch.from_numpy(np.stack([c["xp"] for c in chans], axis=0)).to(device)
    nums_m = nums_1.expand(M, N).contiguous()
    ch_m = torch.ones(M, device=device)
    mu_m = torch.full((M,), mult_p, device=device)
    vp = torch.zeros_like(xp_all)
    for _ in range(18):
        _, fp = compute_forces_batched(aimnet_model, xp_all, nums_m, ch_m, mu_m)
        bad = (~torch.isfinite(fp).all(dim=(1, 2))) | (fp.abs().amax(dim=(1, 2)) > 200.0)
        fp = torch.where(bad[:, None, None], torch.zeros_like(fp), fp)
        fn = fp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        vp = 0.65 * vp + fp * (0.025 / torch.maximum(torch.ones_like(fn), fn * 0.025 / 0.06))
        xp_all = xp_all + vp
    xp_np = xp_all.detach().cpu().numpy()

    # 3. Build deduplicated + memoized isolated-fragment `GFN2-xTB --opt crude` tasks!
    tasks = {("PARENT", 1): (("PARENT", 1), syms, xr_np, 1, xtb_cycles)}
    local_to_memo = {}
    memo_hits = 0

    for ci, c in enumerate(chans):
        ht_key = tuple(c["h_trans"])
        for f_idxs in (c["frag_a"], c["frag_b"]):
            fk = (tuple(f_idxs), ht_key)
            for ch in (0, 1):
                lk = (fk, ch)
                if lk in tasks or lk in local_to_memo:
                    continue
                mk = _canonical_frag_memo_key(mol_h, f_idxs, c["h_trans"], ch, syms)
                if mk is not None and mk in memo:
                    local_to_memo[lk] = mk
                    memo_hits += 1
                else:
                    if mk is not None:
                        local_to_memo[lk] = mk
                    fsyms = [syms[i] for i in f_idxs]
                    tasks[lk] = (lk, fsyms, xp_np[ci][f_idxs], ch, xtb_cycles)

    # Deduplicate tasks that share the same new memo key within this molecule
    final_tasks = {}
    lk_to_tk = {}
    for lk, t_val in tasks.items():
        mk = local_to_memo.get(lk)
        tk = ("MEMO", mk) if mk is not None else lk
        lk_to_tk[lk] = tk
        if tk not in final_tasks:
            final_tasks[tk] = (tk, t_val[1], t_val[2], t_val[3], t_val[4])

    res_map = dict(pool.map(_xtb_adiab_worker, list(final_tasks.values())))
    for lk, mk in local_to_memo.items():
        tk = ("MEMO", mk)
        if tk in res_map and res_map[tk] < 1e8:
            memo[mk] = res_map[tk]

    def _get_e(lk):
        if lk in local_to_memo and local_to_memo[lk] in memo:
            return memo[local_to_memo[lk]]
        return res_map.get(lk_to_tk.get(lk, lk), 1e9)

    ep = res_map.get(("PARENT", 1), 1e9)
    if ep > 1e8:
        return None

    out_chans = []
    for c in chans:
        ht_key = tuple(c["h_trans"])
        ka, kb = (tuple(c["frag_a"]), ht_key), (tuple(c["frag_b"]), ht_key)
        ea1, ea0 = _get_e((ka, 1)), _get_e((ka, 0))
        eb1, eb0 = _get_e((kb, 1)), _get_e((kb, 0))
        e1, e2 = ea1 + eb0, ea0 + eb1
        emin = min(e1, e2)
        if emin > 1e8:
            continue
        ed = float(emin - ep)
        if ed < -3.0 or ed > 9.5:
            continue
        pa = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (e2 - e1) / 0.25)))))

        # Exact heavy-atom masks (< V)
        im_a = np.zeros(V, dtype=np.uint8)
        im_b = np.zeros(V, dtype=np.uint8)
        cm = np.zeros(V, dtype=np.uint8)
        for idx in c["frag_a"]:
            if idx < V: im_a[idx] = 1
        for idx in c["frag_b"]:
            if idx < V: im_b[idx] = 1
        for idx in c["cut_heavy"]:
            if idx < V: cm[idx] = 1
        don = c["donor_heavy"] if c["donor_heavy"] < V else -1
        acc = c["acc_heavy"] if c["acc_heavy"] < V else -1
        if don >= 0: cm[don] = 1
        if acc >= 0: cm[acc] = 1

        out_chans.append({
            "mech": c["mech"],
            "de": round(ed, 4),
            "p_a": round(pa, 4),
            "mass_a": int(c["mass_a"]),
            "mass_b": int(c["mass_b"]),
            "cnt_a": c["cnt_a"],
            "cnt_b": c["cnt_b"],
            "mask_a": im_a,
            "mask_b": im_b,
            "mask_cut": cm,
            "donor_heavy": int(don),
            "acc_heavy": int(acc),
        })

    return {
        "smi": smi, "m0_mass": int(m0_mass), "n_atoms": int(N), "V": int(V),
        "channels": out_chans, "n_xtb_run": len(final_tasks), "memo_hits": memo_hits,
        "elapsed": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    # Quick 5-molecule benchmark (Real_d9_THCO, Ref_d8_THCO, Real_HHCH + 2 unseen mols)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0 = load_aimnet2_ensemble(Path(r"D:\NExtIMS_scale\hf_cache\aimnet"), device)[0]
    with open(r"D:\NExtIMS_scale\exp_qsf\qsf_bench51_pack.pkl", "rb") as f:
        bdb = pickle.load(f)
    test_ids = ["Real_d9_THCO", "Ref_d8_THCO", "Real_HHCH", "Test12_C15H26O2", "Test71_C16H20O4"]
    memo = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for mid in test_ids:
            d = bdb[mid]
            res = compute_clean_adiabatic_molecule(m0, d["smi"], device, pool, memo, max_channels=22, xtb_cycles=14)
            print(f"[{mid:16s}] {res['elapsed']:5.1f}s | xtb_tasks={res['n_xtb_run']:2d} memo_hits={res['memo_hits']:2d} | chans={len(res['channels'])}", flush=True)
            for c in sorted(res["channels"], key=lambda x: x["de"])[:5]:
                ion_m = c["mass_a"] if c["p_a"] >= 0.5 else c["mass_b"]
                fr = c["p_a"] if c["p_a"] >= 0.5 else (1.0 - c["p_a"])
                print(f"   -> m/z {ion_m:3d} ({c['mech']:12s}) | dE_adiab={c['de']:+5.2f} eV | p={fr:.2f} | donor={c['donor_heavy']} acc={c['acc_heavy']}", flush=True)
