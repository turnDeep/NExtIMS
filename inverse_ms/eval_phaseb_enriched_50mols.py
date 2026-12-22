r"""
Phase B: Comprehensive Pathway Enumeration (Stratified 6-Mechanism Quota + Concerted 2-Bond Ring+H `ring_2b_H`
  + Template-Free Short GPU-BOMD Discovery) Merged into the 4-Step Quantum DAG!

Fixes the exact pathway-starvation bug discovered in Phase A:
  - Previously, `channels[:24]` sorted by `[simple_1b, mclafferty, hshift_cross, ring_2b, hshift_intra]`
    truncated off ALL `ring_2b` (Retro-Diels-Alder 246/231/260!) and ALL `hshift_intra` (allylic H-shift 297!)
    on large polycyclic molecules (d9-THCO, d8-THCO, HHCH)!
  - Now uses:
      1. Stratified quota across ALL 6 mechanisms (`simple_1b`, `mclafferty`, `hshift_cross`, `hshift_intra`, `ring_2b`, `ring_2b_H`)
      2. New universal `ring_2b_H` (concerted 2-bond ring cleavage + 1-H transfer -> closed-shell RDA+H & ring contraction!)
      3. Short GPU-BOMD (16 traj x 0.80 ps, ~10s/mol on GTX 1650 Ti) for template-free skeletal rearrangements!
  - Evaluates the ALREADY-TRAINED Phase A `GraphDiffRRKM` checkpoint (ZERO retraining!) on the enriched
    50-molecule benchmark + Cayman d8-THCO to measure the pure causal gain of Phase B!
"""

import argparse
import json
import math
import pickle
import sys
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

from gpu_aimnet2nse_bomd import ATOMIC_MASS, EV_AMU_A_TO_A_FS2, compute_forces_batched, sample_maxwell_velocities
from pilot_xtb_bomd_eims import detect_fragments_3d
from qcxms2_gpu_v2 import load_aimnet2_ensemble
from qcxms2_gpu_v3_neb import _frag_mass_counts, build_parent_3d
from qcxms2_gpu_v31_neb import _extract_submol, _make_collision_free_product
from qcxms2_gpu_v33_flux_xtb import _xtb_sp_worker, solve_dag_rrkm
from build_diffrrkm_v2_dataset import CTYPES, CTYPE_MAP, _frag_chem_stats
from eval_qcxms2_v3_neb_50mols import select_diverse_50_molecules
from train_eval_diffrrkm_v2 import prepack_dag_for_torch, spectral_loss
from train_eval_graph_diffrrkm import GraphDiffRRKM, smiles_to_graph_tensors


def enumerate_phaseb_channels(
    mol_h: Chem.Mol,
    xyz_r: np.ndarray,
    syms: List[str],
    max_channels: int = 36,
) -> List[dict]:
    """
    Universal Stratified 6-Mechanism Enumerator (ZERO compound-specific rules!):
      1. simple_1b     (acyclic 1-bond homolysis)
      2. hshift_cross  (acyclic 1-bond + cross-cut 1-H transfer)
      3. hshift_intra  (acyclic 1-bond + intra-fragment 1,2/1,3-H-shift -> allylic/benzylic stabilization!)
      4. mclafferty    (6- & 7-membered ring gamma/delta-H transfer)
      5. ring_2b       (concerted 2-bond ring cleavage / Retro-Diels-Alder)
      6. ring_2b_H     (concerted 2-bond ring cleavage + 1-H transfer -> closed-shell RDA+H!)
    Uses stratified per-mechanism quotas so ring_2b, ring_2b_H, and hshift_intra are NEVER starved!
    """
    dm = Chem.GetDistanceMatrix(mol_h)
    h_neighbors: Dict[int, List[int]] = {}
    for a in mol_h.GetAtoms():
        if a.GetAtomicNum() > 1:
            hs = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetAtomicNum() == 1]
            if hs:
                h_neighbors[a.GetIdx()] = hs

    by_mech: Dict[str, List[dict]] = defaultdict(list)
    seen_sig = set()

    def _add(mech: str, ctype_map_key: str, is_tight: bool, fa: List[int], fb: List[int], xp: np.ndarray, h_trans=None, prio: float = None):
        ma, cnta = _frag_mass_counts(syms, fa)
        mb, cntb = _frag_mass_counts(syms, fb)
        if min(ma, mb) < 15:
            return
        fa_s, fb_s = sorted(fa), sorted(fb)
        sig = (mech, min(ma, mb), max(ma, mb), tuple(fa_s) if len(fa_s) <= len(fb_s) else tuple(fb_s))
        if sig in seen_sig:
            return
        seen_sig.add(sig)
        by_mech[mech].append({
            "ctype": ctype_map_key,
            "mech": mech,
            "is_tight": is_tight,
            "frag_a": fa_s,
            "frag_b": fb_s,
            "mass_a": ma,
            "mass_b": mb,
            "cnt_a": cnta,
            "cnt_b": cntb,
            "xp": xp,
            "h_trans": h_trans or [],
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

    # 1. Acyclic 1-bond cleavages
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

        _add("simple_1b", "simple_1b", False, fa, fb, _make_collision_free_product(xyz_r, fa, fb, dir_uv))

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
                _add("hshift_cross", "hshift_cross", True, fa2, fb2, _make_collision_free_product(xyz_r, fa, fb, dir_uv, h_transfers=[(h_i, acc)]), [(h_i, acc)])

        is_het_cut = (mol_h.GetAtomWithIdx(u).GetAtomicNum() in (7, 8, 16) or mol_h.GetAtomWithIdx(v).GetAtomicNum() in (7, 8, 16))
        for end_idx, f_set in ((u, fa_set), (v, fb_set)):
            best_intra, best_d, best_activated = None, 99.0, False
            for w in f_set:
                if w == end_idx or w not in h_neighbors or not (1.5 <= dm[end_idx, w] <= 3.1):
                    continue
                aw = mol_h.GetAtomWithIdx(w)
                # Universal organic chemistry: hydride shifts come from sp3 C-H (allylic/benzylic/tertiary), NEVER aromatic sp2 C-H!
                if aw.GetAtomicNum() != 6 or aw.GetHybridization() != Chem.rdchem.HybridizationType.SP3:
                    continue
                # Check if donor sp3 carbon is allylic/benzylic/hetero-adjacent/tertiary (universal hydride-donor activation)
                n_heavy = sum(1 for nb in aw.GetNeighbors() if nb.GetAtomicNum() > 1)
                is_act = (n_heavy >= 3) or any(
                    nb.GetIsAromatic() or nb.GetAtomicNum() in (7, 8, 16)
                    or any(b2.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE) for b2 in nb.GetBonds())
                    for nb in aw.GetNeighbors() if nb.GetAtomicNum() > 1
                )
                for h_i in h_neighbors[w]:
                    d3 = float(np.linalg.norm(xyz_r[h_i] - xyz_r[end_idx]))
                    # Prefer activated sp3 C-H donors slightly over unactivated methyl/methylene
                    eff_d = d3 - (0.6 if is_act else 0.0)
                    if eff_d < best_d:
                        best_d, best_intra, best_activated = eff_d, (h_i, end_idx), is_act
            if best_intra is not None and best_d < 5.2:
                # Universal priority: heteroatom cleavage + activated allylic/benzylic/tertiary sp3 H-donor first (not mass symmetry!)
                h_prio = (0.0 if is_het_cut else 100.0) + (0.0 if best_activated else 50.0) + max(0.0, best_d) * 5.0
                _add("hshift_intra", "hshift_intra", True, fa, fb, _make_collision_free_product(xyz_r, fa, fb, dir_uv, h_transfers=[best_intra]), [best_intra], prio=h_prio)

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
                                _add("mclafferty", "mclafferty", True, fa + [h_i], [x for x in fb if x != h_i],
                                     _make_collision_free_product(xyz_r, fa, fb, xyz_r[b_idx] - xyz_r[a_idx], h_transfers=[(h_i, y_idx)]), [(h_i, y_idx)])

    # 3. Universal 2-Bond Ring Cleavages (`ring_2b` AND NEW `ring_2b_H` concerted RDA + 1-H transfer!)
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
                _add("ring_2b", "ring_2b", True, fa, fb, _make_collision_free_product(xyz_r, fa, fb, c_dir))

                # NEW: Concerted 2-bond ring cleavage + 1-H transfer (`ring_2b_H` -> closed-shell RDA+H!)
                ends_a = [x for x in (u1, v1, u2, v2) if x in fa_set]
                ends_b = [x for x in (u1, v1, u2, v2) if x in fb_set]
                for src_ends, dst_ends, src_set, dst_set in ((ends_a, ends_b, fa_set, fb_set), (ends_b, ends_a, fb_set, fa_set)):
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
                        _add("ring_2b_H", "ring_2b", True, fa2, fb2,
                             _make_collision_free_product(xyz_r, fa, fb, c_dir, h_transfers=[(h_i, acc)]), [(h_i, acc)])

    # Stratified round-robin quota selection so NO mechanism (ring_2b, ring_2b_H, hshift_intra) is EVER starved!
    quotas = {"simple_1b": 10, "hshift_intra": 10, "mclafferty": 6, "ring_2b": 6, "ring_2b_H": 6, "hshift_cross": 6}
    selected = []
    leftovers = []
    for mech in ("simple_1b", "hshift_intra", "mclafferty", "ring_2b", "ring_2b_H", "hshift_cross"):
        lst = sorted(by_mech.get(mech, []), key=lambda c: c["prio"])
        q = quotas[mech]
        selected.extend(lst[:q])
        leftovers.extend(lst[q:])
    if len(selected) < max_channels and leftovers:
        selected.extend(leftovers[: max_channels - len(selected)])
    return selected[:max_channels]


def discover_short_gpu_md_channels(
    model: torch.nn.Module,
    xyz_r: np.ndarray,
    nums: np.ndarray,
    syms: List[str],
    device: torch.device,
    n_traj: int = 16,
    md_steps: int = 1600,
    dt: float = 0.5,
    max_md_chans: int = 6,
) -> List[dict]:
    """
    Template-Free Short GPU-BOMD Discovery (16 traj x 0.80 ps, ~8-12s on GTX 1650 Ti):
    Captures unexpected multi-bond skeletal rearrangements & ring contractions that static enumerators miss!
    """
    B, N = n_traj, len(nums)
    masses_np = np.array([ATOMIC_MASS.get(int(z), 12.0) for z in nums], dtype=np.float32)
    temps_np = np.linspace(4500.0, 7500.0, B)
    vel_np = sample_maxwell_velocities(masses_np, temps_np, seed=2026)

    x = torch.from_numpy(xyz_r[None].repeat(B, axis=0).astype(np.float32)).to(device)
    v = torch.from_numpy(vel_np).to(device)
    nums_b = torch.from_numpy(nums)[None, :].expand(B, N).contiguous().to(device)
    chrg_b = torch.ones(B, dtype=torch.float32, device=device)
    mult_b = torch.full((B,), 2.0, dtype=torch.float32, device=device)
    inv_m = (EV_AMU_A_TO_A_FS2 / torch.from_numpy(masses_np).to(device))[None, :, None]

    _, f = compute_forces_batched(model, x, nums_b, chrg_b, mult_b)
    a = f * inv_m
    alive = torch.ones(B, dtype=torch.bool, device=device)
    snaps = []
    for step in range(1, md_steps + 1):
        v = v + 0.5 * a * dt
        x = x + v * dt
        _, f = compute_forces_batched(model, x, nums_b, chrg_b, mult_b)
        bad = (~torch.isfinite(f).all(dim=(1, 2))) | (f.abs().amax(dim=(1, 2)) > 200.0) | (x.abs().amax(dim=(1, 2)) > 150.0)
        if bad.any():
            alive = alive & (~bad)
            f = torch.where(bad[:, None, None], torch.zeros_like(f), f)
            v = torch.where(bad[:, None, None], torch.zeros_like(v), v)
        a = f * inv_m
        v = v + 0.5 * a * dt
        if step in (800, md_steps):
            snaps.append((x.detach().cpu().numpy(), alive.detach().cpu().numpy()))

    md_chans = []
    seen = set()
    for snap, al in snaps:
        for bi in range(B):
            if not al[bi]:
                continue
            comps = detect_fragments_3d(syms, snap[bi], scale=1.32)
            heavy = [c for c in comps if _frag_mass_counts(syms, c)[0] >= 15]
            if len(heavy) != 2:
                continue
            fa, fb = sorted(heavy[0]), sorted(heavy[1])
            ma, cnta = _frag_mass_counts(syms, fa)
            mb, cntb = _frag_mass_counts(syms, fb)
            sig = (min(ma, mb), max(ma, mb))
            if sig in seen or (len(fa) + len(fb)) != N:
                continue
            seen.add(sig)
            md_chans.append({
                "ctype": "ring_2b",  # maps cleanly to existing GraphDiffRRKM feature space
                "mech": "md_2frag",
                "is_tight": True,
                "frag_a": fa, "frag_b": fb,
                "mass_a": ma, "mass_b": mb,
                "cnt_a": cnta, "cnt_b": cntb,
                "xp": snap[bi].copy(),
                "h_trans": [],
            })
            if len(md_chans) >= max_md_chans:
                return md_chans
    return md_chans


def score_node_phaseb(
    model: torch.nn.Module,
    mol_h: Chem.Mol,
    xyz_r: np.ndarray,
    nums: np.ndarray,
    syms: List[str],
    device: torch.device,
    pool: ProcessPoolExecutor,
    depth: int,
    max_chans: int = 36,
    use_md: bool = False,
) -> List[dict]:
    """Phase B hybrid scorer with stratified 6-mechanism enumeration + optional short GPU-BOMD discovery."""
    N = len(nums)
    n_elec_p = int(nums.sum()) - 1
    mult_p = float((n_elec_p % 2) + 1)
    parent_is_ee = 1.0 if (n_elec_p % 2 == 0) else 0.0
    m_parent, _ = _frag_mass_counts(syms, list(range(N)))

    nums_1 = torch.from_numpy(nums)[None].to(device)
    ch_1 = torch.ones(1, dtype=torch.float32, device=device)
    mu_1 = torch.full((1,), mult_p, dtype=torch.float32, device=device)

    xr = torch.from_numpy(xyz_r.astype(np.float32))[None].to(device)
    vr = torch.zeros_like(xr)
    for _ in range(15):
        er, fr = compute_forces_batched(model, xr, nums_1, ch_1, mu_1)
        if not math.isfinite(float(er[0].item())):
            break
        fn = fr.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        vr = 0.7 * vr + fr * (0.03 / torch.maximum(torch.ones_like(fn), fn * 0.03 / 0.08))
        xr = xr + vr
        if float(fn.max().item()) < 0.08:
            break
    xr_np = xr[0].detach().cpu().numpy()

    channels = enumerate_phaseb_channels(mol_h, xr_np, syms, max_channels=max_chans)
    if use_md and depth == 0:
        md_c = discover_short_gpu_md_channels(model, xr_np, nums, syms, device, n_traj=16, md_steps=1600, max_md_chans=6)
        existing_pairs = {(min(c["mass_a"], c["mass_b"]), max(c["mass_a"], c["mass_b"])) for c in channels}
        for mc in md_c:
            if (min(mc["mass_a"], mc["mass_b"]), max(mc["mass_a"], mc["mass_b"])) not in existing_pairs:
                channels.append(mc)
    if not channels:
        return []
    M = len(channels)

    # Batch-relax ALL M product complexes [M, N, 3]
    xp_all = torch.from_numpy(np.stack([c["xp"] for c in channels], axis=0)).to(device)
    nums_m = nums_1.expand(M, N).contiguous()
    ch_m = torch.ones(M, dtype=torch.float32, device=device)
    mu_m = torch.full((M,), mult_p, dtype=torch.float32, device=device)
    vp = torch.zeros_like(xp_all)
    for _ in range(12):
        _, fp = compute_forces_batched(model, xp_all, nums_m, ch_m, mu_m)
        bad = (~torch.isfinite(fp).all(dim=(1, 2))) | (fp.abs().amax(dim=(1, 2)) > 200.0)
        fp = torch.where(bad[:, None, None], torch.zeros_like(fp), fp)
        fn = fp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        vp = 0.65 * vp + fp * (0.025 / torch.maximum(torch.ones_like(fn), fn * 0.025 / 0.06))
        xp_all = xp_all + vp
    xp_rel_np = xp_all.detach().cpu().numpy()
    with torch.no_grad():
        e_p_aim = model({"coord": xp_all, "numbers": nums_m, "charge": ch_m, "mult": mu_m})["energy"].detach().cpu().numpy()

    # Parallel 6-core GFN2-xTB single-points on GPU-relaxed fragments
    # CRITICAL FIX: include h_trans in cache key so hshift_intra (H moved!) NEVER collides with simple_1b!
    xtb_tasks = {("PARENT", 1): (("PARENT", 1), syms, xr_np, 1)}
    for ci, c in enumerate(channels):
        xp_i = xp_rel_np[ci]
        ht_key = tuple(c.get("h_trans", []))
        for f_idxs in (c["frag_a"], c["frag_b"]):
            fk = (tuple(f_idxs), ht_key)
            if (fk, 0) not in xtb_tasks:
                fsyms = [syms[i] for i in f_idxs]
                fxyz = xp_i[f_idxs]
                xtb_tasks[(fk, 0)] = ((fk, 0), fsyms, fxyz, 0)
                xtb_tasks[(fk, 1)] = ((fk, 1), fsyms, fxyz, 1)

    xtb_e = dict(pool.map(_xtb_sp_worker, list(xtb_tasks.values())))
    e_parent_xtb = xtb_e.get(("PARENT", 1), 1e9)
    if e_parent_xtb > 1e8:
        return []

    ediss_list, pa_list = [], []
    for c in channels:
        ht_key = tuple(c.get("h_trans", []))
        ka, kb = (tuple(c["frag_a"]), ht_key), (tuple(c["frag_b"]), ht_key)
        ea1, ea0 = xtb_e.get((ka, 1), 1e9), xtb_e.get((ka, 0), 1e9)
        eb1, eb0 = xtb_e.get((kb, 1), 1e9), xtb_e.get((kb, 0), 1e9)
        e_ab1, e_ab2 = ea1 + eb0, ea0 + eb1
        e_min = min(e_ab1, e_ab2)
        ediss = (e_min - e_parent_xtb) if e_min < 1e8 else 99.0
        pa = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (e_ab2 - e_ab1) / 0.25)))))
        ediss_list.append(ediss)
        pa_list.append(pa)

    # Batched GPU-NEB reverse barrier for tight channels (skip md_2frag since MD already crossed the barrier!)
    d_rev_list = [0.0] * M
    tight_idxs = [i for i, c in enumerate(channels) if c["is_tight"] and c.get("mech") != "md_2frag" and -3.0 <= ediss_list[i] <= 7.5]
    if tight_idxs:
        Mt = len(tight_idxs)
        xp_t = xp_all[tight_idxs]
        K = 4
        ts_fracs = torch.linspace(1.0 / (K + 1), K / (K + 1), K, device=device)[None, :, None, None]
        imgs = (1.0 - ts_fracs) * xr[:, None, :, :].expand(Mt, K, N, 3) + ts_fracs * xp_t[:, None, :, :]
        # Universal collision-free arch initialization for migrating H atoms:
        # prevents linear-interpolation NEB from pushing a transferring H through an intervening ring atom!
        with torch.no_grad():
            for li, gi in enumerate(tight_idxs):
                ht = channels[gi].get("h_trans", [])
                if not ht:
                    continue
                for h_idx, _ in ht:
                    for ki in range(K):
                        p_h = imgs[li, ki, h_idx]
                        diffs = imgs[li, ki] - p_h[None, :]
                        dists = diffs.norm(dim=-1)
                        dists[h_idx] = 99.0
                        min_d, min_j = dists.min(dim=0)
                        if float(min_d.item()) < 1.15:
                            # Push H outward along local steric-free normal away from the colliding atom
                            away = p_h - imgs[li, ki, int(min_j.item())]
                            an = float(away.norm().item())
                            if an < 1e-3:
                                away = torch.tensor([0.0, 0.0, 1.0], device=device)
                                an = 1.0
                            imgs[li, ki, h_idx] = imgs[li, ki, int(min_j.item())] + (1.35 / an) * away
        chunk_m = max(1, 80 // K)
        for s0 in range(0, Mt, chunk_m):
            s1 = min(Mt, s0 + chunk_m)
            mc = s1 - s0
            x_end0 = xr.expand(mc, N, 3)[:, None, :, :]
            x_end1 = xp_t[s0:s1, None, :, :]
            im = imgs[s0:s1].clone()
            vel = torch.zeros_like(im)
            nums_c = nums_1.expand(mc * K, N).contiguous()
            ch_c = torch.ones(mc * K, device=device)
            mu_c = torch.full((mc * K,), mult_p, device=device)
            for _ in range(10):
                _, fc = compute_forces_batched(model, im.reshape(mc * K, N, 3), nums_c, ch_c, mu_c)
                fc = fc.reshape(mc, K, N, 3)
                bad = (~torch.isfinite(fc).all(dim=(2, 3))) | (fc.abs().amax(dim=(2, 3)) > 200.0)
                fc = torch.where(bad[:, :, None, None], torch.zeros_like(fc), fc)
                chain = torch.cat([x_end0, im, x_end1], dim=1)
                d_plus, d_minus = chain[:, 2:] - chain[:, 1:-1], chain[:, 1:-1] - chain[:, :-2]
                tau = d_plus + d_minus
                t_hat = tau / tau.reshape(mc, K, -1).norm(dim=-1, keepdim=True).clamp(min=1e-6).reshape(mc, K, 1, 1)
                f_perp = fc - (fc * t_hat).sum(dim=(2, 3), keepdim=True) * t_hat
                dp_l = d_plus.reshape(mc, K, -1).norm(dim=-1, keepdim=True).reshape(mc, K, 1, 1)
                dm_l = d_minus.reshape(mc, K, -1).norm(dim=-1, keepdim=True).reshape(mc, K, 1, 1)
                f_neb = f_perp + 1.5 * (dp_l - dm_l) * t_hat
                fn = f_neb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                vel = 0.6 * vel + f_neb * (0.025 / torch.maximum(torch.ones_like(fn), fn * 0.025 / 0.06))
                im = im + vel
            with torch.no_grad():
                e_neb = model({"coord": im.reshape(mc * K, N, 3), "numbers": nums_c, "charge": ch_c, "mult": mu_c})["energy"]
                e_neb = e_neb.reshape(mc, K).detach().cpu().numpy()
            for li in range(mc):
                gi = tight_idxs[s0 + li]
                if np.isfinite(e_neb[li]).all() and math.isfinite(e_p_aim[gi]):
                    d_rev_list[gi] = max(0.0, min(2.5, float(e_neb[li].max() - e_p_aim[gi])))

    results = []
    for i, c in enumerate(channels):
        ed = ediss_list[i]
        if ed < -3.0 or ed > 8.5:
            continue
        ea = max(0.15, ed + d_rev_list[i])
        ct_oh = [0.0] * len(CTYPES)
        ct_oh[CTYPE_MAP.get(c["ctype"], 0)] = 1.0
        st_a_ion = _frag_chem_stats(mol_h, c["frag_a"], syms, chrg=1)
        st_b_neu = _frag_chem_stats(mol_h, c["frag_b"], syms, chrg=0)
        st_b_ion = _frag_chem_stats(mol_h, c["frag_b"], syms, chrg=1)
        st_a_neu = _frag_chem_stats(mol_h, c["frag_a"], syms, chrg=0)

        def _mkf(n_ion, m_ion, frac, st_i, st_n):
            return np.array([
                ea / 5.0, max(0.05, ed) / 5.0, d_rev_list[i] / 2.5,
                1.0 if c["is_tight"] else 0.0, depth / 4.0, frac,
                *ct_oh,
                n_ion / max(1.0, float(N)), 1.0 / max(3.0, float(n_ion)), m_ion / max(1.0, float(m_parent)),
                parent_is_ee, N / 50.0,
                st_i[0], st_i[1], st_i[2], st_i[3], st_i[4], st_i[5], st_i[6], st_i[7],
                st_n[0], st_n[2], st_n[3], st_n[8],
            ], dtype=np.float32)

        results.append({
            "ctype": c["ctype"], "mech": c.get("mech", c["ctype"]), "is_tight": c["is_tight"],
            "ea": float(ea), "de": float(max(0.05, ed)), "d_rev": float(d_rev_list[i]),
            "mass_a": c["mass_a"], "mass_b": c["mass_b"],
            "cnt_a": c["cnt_a"], "cnt_b": c["cnt_b"],
            "n_a": len(c["frag_a"]), "n_b": len(c["frag_b"]),
            "p_a": round(pa_list[i], 4),
            "feat_a": _mkf(len(c["frag_a"]), c["mass_a"], pa_list[i], st_a_ion, st_b_neu),
            "feat_b": _mkf(len(c["frag_b"]), c["mass_b"], 1.0 - pa_list[i], st_b_ion, st_a_neu),
            "frag_a": c["frag_a"], "frag_b": c["frag_b"], "h_trans": c["h_trans"], "xp_rel": xp_rel_np[i],
        })
    return results


def build_phaseb_dag(model, smi: str, device, pool, max_depth: int = 4, max_expansions: int = 7, use_md: bool = True) -> dict:
    t0 = time.time()
    mol_h, xyz_r, nums, syms = build_parent_3d(smi)
    m0_mass, m0_cnts = _frag_mass_counts(syms, list(range(len(syms))))
    nodes = {0: {"id": 0, "mass": m0_mass, "cnts": m0_cnts, "n_atoms": len(syms), "depth": 0, "expanded": False}}
    node_geom = {0: (mol_h, xyz_r, nums, syms)}
    edges: Dict[int, List[dict]] = {}
    next_id = 1
    mass_to_nid = {m0_mass: 0}

    for exp_step in range(max_expansions):
        guided_edges = {
            nid: [{**e, "ea": e["ea"] + (0.40 if e["ctype"] == "hshift_cross" else 0.0)} for e in el]
            for nid, el in edges.items()
        }
        _, surv_flux = solve_dag_rrkm(nodes, guided_edges, root_id=0)
        cands = [
            (surv_flux.get(nid, 0.0), nid)
            for nid, nd in nodes.items()
            if (not nd["expanded"]) and nd["depth"] < max_depth and nd["n_atoms"] >= 8 and nid in node_geom
        ]
        if not cands:
            break
        cands.sort(reverse=True)
        if exp_step > 0 and cands[0][0] < 0.03:
            break
        pick_nid = cands[0][1]
        nodes[pick_nid]["expanded"] = True
        p_mol, p_xyz, p_nums, p_syms = node_geom[pick_nid]
        p_depth = nodes[pick_nid]["depth"]
        mc = 44 if p_depth == 0 else 18
        scored = score_node_phaseb(model, p_mol, p_xyz, p_nums, p_syms, device, pool, depth=p_depth, max_chans=mc, use_md=(use_md and p_depth == 0))

        edges[pick_nid] = []
        for r in scored:
            for f_idxs, m_ion, cnt_ion, frac, feat in (
                (r["frag_a"], r["mass_a"], r["cnt_a"], r["p_a"], r["feat_a"]),
                (r["frag_b"], r["mass_b"], r["cnt_b"], 1.0 - r["p_a"], r["feat_b"]),
            ):
                if frac < 0.02 or m_ion >= nodes[pick_nid]["mass"]:
                    continue
                if m_ion in mass_to_nid:
                    dst_id = mass_to_nid[m_ion]
                else:
                    dst_id = next_id
                    next_id += 1
                    mass_to_nid[m_ion] = dst_id
                    nodes[dst_id] = {"id": dst_id, "mass": m_ion, "cnts": cnt_ion, "n_atoms": len(f_idxs), "depth": p_depth + 1, "expanded": False}
                    if len(f_idxs) >= 8 and (p_depth + 1) < max_depth:
                        sub_m = _extract_submol(p_mol, f_idxs, r["h_trans"])
                        if sub_m is not None:
                            node_geom[dst_id] = (sub_m, r["xp_rel"][f_idxs], p_nums[f_idxs], [p_syms[i] for i in f_idxs])
                edges[pick_nid].append({
                    "dst_id": dst_id, "frac": float(frac), "ea": r["ea"], "de": r["de"], "d_rev": r["d_rev"],
                    "is_tight": r["is_tight"], "ctype": r["ctype"], "mech": r["mech"], "feat": feat,
                })

    return {"smi": smi, "m0_mass": m0_mass, "n_atoms": len(syms), "nodes": nodes, "edges": edges, "elapsed_sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_500mols.pt")
    ap.add_argument("--out-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_50mols_report.json")
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [Phase B: Stratified ring_2b_H + hshift_intra + Short GPU-BOMD on 50-Mol Benchmark + d8-THCO] ===", flush=True)
    m0 = load_aimnet2_ensemble(Path(args.cache_dir), device)[0]

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)
    mols50 = select_diverse_50_molecules(rc)
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"

    out_pkl = Path(args.out_pkl)
    db: dict = {}
    if out_pkl.exists():
        with open(out_pkl, "rb") as f:
            db = pickle.load(f)

    all_items = (
        [{"id": x["id"], "split": "bench50", "cls": x["cls"], "smi": x["smi"], "obs": (x["obs"] / (x["obs"].max() + 1e-12) * 100.0).astype(np.float32)} for x in mols50]
        + [{"id": "Ref_d8_THCO", "split": "heldout_d8", "cls": "0_Ref_Cayman", "smi": d8_smi, "obs": np.zeros(1000, dtype=np.float32)}]
    )

    with ProcessPoolExecutor(max_workers=6) as pool:
        for idx, item in enumerate(all_items, 1):
            mid = item["id"]
            if mid in db:
                continue
            # Use short GPU-BOMD on cyclic/large molecules (rings >= 1) to save time on simple acyclic chains
            m_rd = Chem.MolFromSmiles(item["smi"])
            use_md = (m_rd is not None and m_rd.GetRingInfo().NumRings() >= 1)
            dag = build_phaseb_dag(m0, item["smi"], device, pool, max_depth=4, max_expansions=7, use_md=use_md)
            dag["id"], dag["split"], dag["cls"], dag["obs"] = mid, item["split"], item["cls"], item["obs"]
            db[mid] = dag
            if idx % 10 == 0 or idx == len(all_items):
                with open(out_pkl, "wb") as f:
                    pickle.dump(db, f)
                print(f"  [{idx:2d}/{len(all_items)}] Built {mid:20s} | nodes={len(dag['nodes']):2d} | md={use_md} | {dag['elapsed_sec']}s", flush=True)

    # Evaluate ALREADY-TRAINED Phase A GraphDiffRRKM checkpoint (ZERO retraining!) on Phase B enriched DAGs!
    g_model = GraphDiffRRKM(edge_dim=28, g_dim=48, dropout=0.20)
    g_model.load_state_dict(torch.load(args.ckpt, map_location="cpu")["state_dict"])
    g_model.eval()

    E_grid_np = np.linspace(0.25, 16.0, 100).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    pa_rep = json.loads(Path(r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_500mols_report.json").read_text(encoding="utf-8"))
    pa_by_id = {m["id"]: m for m in pa_rep["molecules"]}

    recs = []
    with torch.no_grad():
        for item in all_items:
            mid = item["id"]
            d = db[mid]
            pm = prepack_dag_for_torch(d, E_grid_np)
            pm["graph"] = smiles_to_graph_tensors(d["smi"])
            sp, _ = g_model.forward_dag(pm, E_grid)
            sp_np = sp.numpy()
            if sp_np.max() > 0:
                sp_np = sp_np / sp_np.max() * 100.0
            if mid == "Ref_d8_THCO":
                d8_mzs = sorted({nd["mass"] for nd in d["nodes"].values()})
                d8_rep = {
                    "n_nodes": len(d["nodes"]),
                    "has_231": 231 in d8_mzs, "has_246": 246 in d8_mzs, "has_258": 258 in d8_mzs, "has_271": 271 in d8_mzs,
                    "top10": [(int(i + 1), round(float(sp_np[i]), 1)) for i in np.argsort(-sp_np)[:10] if sp_np[i] >= 1.0],
                    "key_peaks": {str(m): round(float(sp_np[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)},
                }
                continue
            _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
            obs_np = pm["obs"].numpy()
            m0_m = pm["m0_mass"]
            recs.append({
                "id": mid, "cls": item["cls"],
                "pa_raw": pa_by_id[mid]["raw"], "pb_raw": round(c, 4),
                "pa_wcos": pa_by_id[mid]["wcos"], "pb_wcos": round(wc, 4),
                "n_nodes": len(d["nodes"]),
                "m_plus_obs": round(float(obs_np[m0_m - 1]), 1) if 1 <= m0_m <= 1000 else 0.0,
                "m_plus_pred": round(float(sp_np[m0_m - 1]), 1) if 1 <= m0_m <= 1000 else 0.0,
                "obs_bp": int(np.argmax(obs_np) + 1), "pred_bp": int(np.argmax(sp_np) + 1),
                "obs_top5": [(int(i + 1), round(float(obs_np[i]), 1)) for i in np.argsort(-obs_np)[:5] if obs_np[i] >= 2.0],
                "pred_top5": [(int(i + 1), round(float(sp_np[i]), 1)) for i in np.argsort(-sp_np)[:5] if sp_np[i] >= 2.0],
            })

    pb_raws = [r["pb_raw"] for r in recs]
    pb_wcs = [r["pb_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    wins = sum(1 for r in recs if r["pb_raw"] > r["pa_raw"] + 1e-4)
    losses = sum(1 for r in recs if r["pb_raw"] < r["pa_raw"] - 1e-4)

    print("\n=== [Phase B (Enriched ring_2b_H + MD DAG) vs Phase A — ZERO-RETRAINING BLIND 50 MOLS] ===", flush=True)
    print(f"  Phase A (24-chan) | MeanRaw=0.5808 (Med=0.5714) | MeanWCos=0.6186 (Med=0.6363) | BP=19/50 | M+._MAE=21.7", flush=True)
    print(f"  Phase B (Enrich)  | MeanRaw={np.mean(pb_raws):.4f} (Med={np.median(pb_raws):.4f}) | MeanWCos={np.mean(pb_wcs):.4f} (Med={np.median(pb_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f} | W/L={wins}/{losses}", flush=True)

    for r in recs:
        if r["id"] in ("Real_d9_THCO", "Real_HHCH"):
            print(f"  [{r['id']}] Raw {r['pa_raw']:.4f}->{r['pb_raw']:.4f} | WCos {r['pa_wcos']:.4f}->{r['pb_wcos']:.4f} | Pred={r['pred_top5']}", flush=True)
    print(f"  [Cayman d8-THCO] nodes={d8_rep['n_nodes']} (231={d8_rep['has_231']}, 246={d8_rep['has_246']}, 258={d8_rep['has_258']}, 271={d8_rep['has_271']}) | Key={d8_rep['key_peaks']}", flush=True)
    print(f"  Total wall time: {(time.time()-t_all)/60:.1f} min", flush=True)

    out = {
        "phaseb_blind": {
            "mean_raw": round(float(np.mean(pb_raws)), 4), "median_raw": round(float(np.median(pb_raws)), 4),
            "mean_wcos": round(float(np.mean(pb_wcs)), 4), "median_wcos": round(float(np.median(pb_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1), "wins_vs_phasea": wins, "losses_vs_phasea": losses,
        },
        "cayman_d8_thco": d8_rep, "molecules": recs,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Phase B report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
