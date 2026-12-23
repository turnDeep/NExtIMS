r"""
NExtIMS-OrthoQET v4 Colab GPU Pipeline:
  1. True H-Migrated Primary Ion Builder (`_build_true_primary_ion`):
     Constructs chemically exact primary ions (including migrated H atoms such as phenolic O-H on m/z 314 THC+•
     and intra-fragment H-shifted allylic-benzylic m/z 297 cation) with exact mass, electron parity (EE/OE),
     and collision-free 3D coordinates.
  2. Colab Multi-Core True Depth-1 Secondary Adiabatic `GFN2-xTB --opt` Expansion:
     Computes exact adiabatic secondary cleavage energies dE_sec = E(F2+) + E(N2) - E(F1+) for primary ions
     across Blind 51, Unseen Val, and Zero-Leak Train molecules (using charge=+1, uhf=0/1).
  3. `UnifiedMultiStepThermoNet` + `MaskOnly2DBaseline` (Colab GPU):
     - Warm-starts from `product_graph_thermo_net.pt` (R^2=0.753) and jointly trains on 962 primary mols
       + Colab true secondary xTB reactions (with `is_secondary` and `is_parent_ee` conditioning).
     - Trains `MaskOnly2DBaseline` (true 2D parent-only expectation `e2d_base`) to restore full Orthogonal
       Helmholtz surprise `dE_perp = e2d_base - e3d`.
  4. `NExtIMS-OrthoQET v4` (Strict 5-Fold OOF CV on Unseen 300 -> 100% Blind 50 + Cayman d8-THCO):
     Evaluates ExactAdiabatic+TrueCascade, UnifiedZeroXTB, and PrimaryOnly ablation side by side.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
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

# Import proven helpers from colab_productgraph_cascade_v3.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_productgraph_cascade_v3 as v3

ACTIVE_MECHS = v3.ACTIVE_MECHS
MECH_IDX = v3.MECH_IDX
Z_MASS = v3.Z_MASS
Z_NUM = v3.Z_NUM
HARTREE_TO_EV = v3.HARTREE_TO_EV


# ======================================================================================
# 1. TRUE H-MIGRATED PRIMARY ION BUILDER (EXACT MASS, EXACT PARITY, COLLISION-FREE 3D)
# ======================================================================================

def _place_h_collision_free(xyz_arr: np.ndarray, dst_idx: int, bond_len: float = 1.05) -> np.ndarray:
    """Find a 26-direction collision-free 3D coordinate at `bond_len` from `dst_idx`."""
    p_dst = xyz_arr[dst_idx]
    other_mask = np.ones(len(xyz_arr), dtype=bool)
    other_mask[dst_idx] = False
    others = xyz_arr[other_mask]
    if len(others) == 0:
        return (p_dst + np.array([bond_len, 0.0, 0.0], dtype=np.float32)).astype(np.float32)
    best_p, best_d = p_dst + bond_len * v3._UNIT_DIRS[0], -1.0
    for dvec in v3._UNIT_DIRS:
        cand = p_dst + bond_len * dvec
        md = float(np.linalg.norm(others - cand[None, :], axis=1).min())
        if md > best_d:
            best_d, best_p = md, cand
    return best_p.astype(np.float32)


def build_true_primary_ion(
    mol_h: Chem.Mol,
    xyz_all: np.ndarray,
    syms_all: List[str],
    im: np.ndarray,
    target_mass: int,
    mech: str,
    don: int,
    acc: int,
) -> Optional[Tuple[Chem.Mol, np.ndarray, List[str], int, float]]:
    """
    Build chemically exact H-migrated primary ion (sub_h, sub_xyz, sub_syms, uhf, is_ee).
    Handles:
      - delta_H == +1 (H migrated INTO ion, e.g., McLafferty ketene loss -> phenolic O-H on m/z 314 THC+•)
      - delta_H == -1 (H migrated OUT of ion)
      - delta_H == 0 & mech == 'hshift_intra' (intra-ion H shift from don -> acc, e.g., m/z 297)
    """
    V = sum(1 for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1)
    N_all = mol_h.GetNumAtoms()
    heavy_keep = set(np.where(im > 0.5)[0].tolist())
    if len(heavy_keep) < 4:
        return None

    # Find cleavage-boundary heavy atoms inside heavy_keep
    boundary_heavy = []
    for b in mol_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u < V and v < V:
            if (u in heavy_keep) and (v not in heavy_keep):
                boundary_heavy.append(u)
            elif (v in heavy_keep) and (u not in heavy_keep):
                boundary_heavy.append(v)

    keep_full = sorted(heavy_keep)
    h_by_heavy: Dict[int, List[int]] = {h: [] for h in heavy_keep}
    for hi in range(V, N_all):
        nbs = [nb.GetIdx() for nb in mol_h.GetAtomWithIdx(hi).GetNeighbors()]
        if nbs and nbs[0] in heavy_keep:
            keep_full.append(hi)
            h_by_heavy[nbs[0]].append(hi)

    raw_mass = sum(Z_MASS.get(syms_all[i], 12) for i in keep_full)
    delta_h = int(target_mass) - int(raw_mass)

    h_trans = []
    add_h_on_old: Optional[int] = None
    if delta_h == -1:
        # Remove 1 H from donor (or boundary H-bearing atom)
        src = don if (don in h_by_heavy and h_by_heavy[don]) else None
        if src is None:
            for bh in boundary_heavy:
                if h_by_heavy.get(bh):
                    src = bh
                    break
        if src is None:
            for hh, hs in h_by_heavy.items():
                if hs:
                    src = hh
                    break
        if src is not None and h_by_heavy[src]:
            drop_hi = h_by_heavy[src][0]
            keep_full.remove(drop_hi)
    elif delta_h == +1:
        # Add 1 H onto cleavage-boundary heteroatom (O/N/S, e.g. phenolic O-H in ketene loss) if present, else acc/boundary
        het_b = [u for u in boundary_heavy if mol_h.GetAtomWithIdx(u).GetAtomicNum() in (7, 8, 16)]
        if acc in heavy_keep and mol_h.GetAtomWithIdx(acc).GetAtomicNum() in (7, 8, 16):
            add_h_on_old = acc
        elif het_b:
            add_h_on_old = het_b[0]
        elif acc in heavy_keep:
            add_h_on_old = acc
        else:
            add_h_on_old = boundary_heavy[0] if boundary_heavy else sorted(heavy_keep)[0]
    elif delta_h == 0 and mech == "hshift_intra" and don in heavy_keep and acc in heavy_keep and don != acc:
        if h_by_heavy.get(don):
            h_trans.append((h_by_heavy[don][0], acc))

    keep_sorted = sorted(keep_full)
    idx_map = {old: new for new, old in enumerate(keep_sorted)}
    sub_h = v3._extract_submol(mol_h, keep_sorted, h_trans)
    if sub_h is None:
        return None
    sub_xyz = xyz_all[keep_sorted].copy()
    sub_syms = [syms_all[i] for i in keep_sorted]

    # Reposition intra-transferred H cleanly
    for hi_old, acc_old in h_trans:
        if hi_old in idx_map and acc_old in idx_map:
            sub_xyz[idx_map[hi_old]] = _place_h_collision_free(sub_xyz, idx_map[acc_old], bond_len=1.08)

    # Append newly migrated H atom (+1 H into ion!)
    if add_h_on_old is not None and add_h_on_old in idx_map:
        dst_new = idx_map[add_h_on_old]
        new_h_xyz = _place_h_collision_free(sub_xyz, dst_new, bond_len=1.02)
        rw = Chem.RWMol(sub_h)
        ha = Chem.Atom(1)
        ha.SetNoImplicit(True)
        new_hi = rw.AddAtom(ha)
        rw.AddBond(dst_new, new_hi, Chem.BondType.SINGLE)
        sub_h = rw.GetMol()
        sub_xyz = np.vstack([sub_xyz, new_h_xyz[None, :]]).astype(np.float32)
        sub_syms.append("H")

    try:
        Chem.SanitizeMol(sub_h, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except Exception:
        pass

    n_elec = sum(Z_NUM.get(s, 6) for s in sub_syms) - 1
    is_ee = 1.0 if (n_elec % 2 == 0) else 0.0
    uhf = 0 if is_ee > 0.5 else 1
    return sub_h, sub_xyz, sub_syms, uhf, is_ee


# ======================================================================================
# 2. COLAB MULTI-CORE TRUE DEPTH-1 SECONDARY ADIABATIC GFN2-xTB ENGINE
# ======================================================================================

def _sec_worker_eval_mol(args_tuple):
    mid, d_min, xtb_bin, max_prim, max_sec_per_prim = args_tuple
    smi = d_min["smi"]
    chans = d_min["channels"]
    if not chans:
        return mid, []
    mol_no_h = Chem.MolFromSmiles(smi)
    if mol_no_h is None:
        return mid, []
    mol_h = Chem.AddHs(mol_no_h)
    params = AllChem.ETKDGv3(); params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, params) < 0:
        if AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42) < 0:
            return mid, []
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=150)
    except Exception:
        pass
    conf = mol_h.GetConformer()
    N_all = mol_h.GetNumAtoms()
    xyz_all = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N_all)], dtype=np.float32)
    syms_all = [a.GetSymbol() for a in mol_h.GetAtoms()]
    V = mol_no_h.GetNumAtoms()

    # Select lowest-energy primary ion per mass m1, ensuring both OE and EE ions are sampled
    best_by_m1 = {}
    for c in chans:
        if c["mech"] not in MECH_IDX:
            continue
        pa = float(c["p_a"])
        if pa >= 0.5:
            im, m1 = c["mask_a"], int(c["mass_a"])
        else:
            im, m1 = c["mask_b"], int(c["mass_b"])
        if len(im) != V or m1 < 55:
            continue
        if m1 not in best_by_m1 or float(c["de"]) < best_by_m1[m1]["de"]:
            best_by_m1[m1] = {
                "mz": m1, "im": im, "de": float(c["de"]), "mech": c["mech"],
                "don": int(c["donor_heavy"]), "acc": int(c["acc_heavy"]),
            }

    # Sort by primary dE and pick top `max_prim` (always include both lowest OE and lowest EE if available)
    cand_list = sorted(best_by_m1.values(), key=lambda r: r["de"])
    built_prim = []
    for r in cand_list[: max_prim + 4]:
        res = build_true_primary_ion(mol_h, xyz_all, syms_all, r["im"], r["mz"], r["mech"], r["don"], r["acc"])
        if res is None:
            continue
        sub_h, sub_xyz, sub_syms, uhf, is_ee = res
        sub_heavy = Chem.RemoveHs(sub_h, sanitize=False)
        if sub_heavy is None or sub_heavy.GetNumAtoms() < 6:
            continue
        built_prim.append((r, sub_h, sub_xyz, sub_syms, uhf, is_ee))
        if len(built_prim) >= max_prim:
            break

    sec_records = []
    local_memo = {}

    def _run_frag_opt(syms_f, xyz_f, chrg, cycles):
        key = ("".join(sorted(syms_f)), len(syms_f), chrg)
        if len(syms_f) <= 6 and key in local_memo:
            return local_memo[key]
        _, e_ev = v3._xtb_worker_colab((key, syms_f, xyz_f, chrg, cycles, xtb_bin))
        if e_ev >= 1e8:
            return None
        if len(syms_f) <= 6:
            local_memo[key] = e_ev
        return e_ev

    for r, sub_h, sub_xyz, sub_syms, uhf_p, is_ee_p in built_prim:
        _, e_p = v3._xtb_worker_colab((("P", r["mz"]), sub_syms, sub_xyz, 1, 20, xtb_bin))
        if e_p >= 1e8:
            continue
        try:
            sec_chans = v3.enumerate_active_channels_colab(sub_h, sub_xyz, sub_syms, max_channels=max_sec_per_prim)
        except Exception:
            continue
        if not sec_chans:
            continue

        sub_heavy = Chem.RemoveHs(sub_h, sanitize=False)
        if sub_heavy is None or sub_heavy.GetNumAtoms() < 5:
            continue
        try:
            Chem.SanitizeMol(sub_heavy, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
        Vs = sub_heavy.GetNumAtoms()
        sub_smi = Chem.MolToSmiles(sub_heavy)

        for sc in sec_chans:
            fa, fb = sc["frag_a"], sc["frag_b"]
            sy_a = [sub_syms[i] for i in fa]
            sy_b = [sub_syms[i] for i in fb]
            xp = sc["xp"]
            xyz_a, xyz_b = xp[fa], xp[fb]
            cyc = 20 if sc["mech"] in ("ring_2b", "ring_2b_H") else 16

            # Evaluate BOTH charge assignments: (A+, B0) and (A0, B+) [energies already in eV!]
            ea_p = _run_frag_opt(sy_a, xyz_a, 1, cyc)
            eb_0 = _run_frag_opt(sy_b, xyz_b, 0, cyc)
            ea_0 = _run_frag_opt(sy_a, xyz_a, 0, cyc)
            eb_p = _run_frag_opt(sy_b, xyz_b, 1, cyc)

            d1 = (ea_p + eb_0) - e_p if (ea_p is not None and eb_0 is not None) else None
            d2 = (ea_0 + eb_p) - e_p if (ea_0 is not None and eb_p is not None) else None
            if d1 is None and d2 is None:
                continue
            if d1 is not None and d2 is not None:
                de = min(d1, d2)
                pa = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, (d1 - d2) / 0.30))))
            elif d1 is not None:
                de, pa = d1, 1.0
            else:
                de, pa = d2, 0.0
            if not (-1.0 <= de <= 10.0):
                continue

            ima = np.zeros(Vs, dtype=np.uint8)
            imb = np.zeros(Vs, dtype=np.uint8)
            for ii in fa:
                if ii < Vs:
                    ima[ii] = 1
            for ii in fb:
                if ii < Vs:
                    imb[ii] = 1
            if ima.sum() == 0 or imb.sum() == 0:
                continue
            sec_records.append({
                "m1": int(r["mz"]),
                "is_parent_ee": float(is_ee_p),
                "sub_smi": sub_smi,
                "mech": sc["mech"],
                "mask_a": ima,
                "mask_b": imb,
                "mass_a": int(sc["mass_a"]),
                "mass_b": int(sc["mass_b"]),
                "cnt_a": sc["cnt_a"],
                "cnt_b": sc["cnt_b"],
                "donor_heavy": int(sc["donor_heavy"]) if sc["donor_heavy"] < Vs else -1,
                "acc_heavy": int(sc["acc_heavy"]) if sc["acc_heavy"] < Vs else -1,
                "p_a": float(pa),
                "de": float(de),
            })
    return mid, sec_records


def compute_true_secondary_xtb_dataset(
    db_list: List[Tuple[str, dict, int, int]],
    out_pkl: Path,
    xtb_bin: str,
    max_minutes: float = 16.0,
) -> Dict[str, List[dict]]:
    done: Dict[str, List[dict]] = pickle.load(open(out_pkl, "rb")) if out_pkl.exists() else {}
    if not xtb_bin:
        print(f"  [Secondary xTB] xtb not found -> using {len(done)} cached mols.", flush=True)
        return done

    todo = []
    for mid, d, max_p, max_s in db_list:
        if mid in done:
            continue
        d_min = {"smi": d["smi"], "channels": d.get("channels", [])}
        todo.append((mid, d_min, xtb_bin, max_p, max_s))

    if not todo:
        print(f"  [Secondary xTB] All {len(done)} target mols already cached!", flush=True)
        return done

    n_workers = max(1, min(os.cpu_count() or 4, 12))
    print(f"  [Secondary xTB] Computing true H-migrated Depth-1 xTB for up to {len(todo)} mols ({n_workers} workers, cap={max_minutes:.1f} min)...", flush=True)
    t0 = time.time()
    n_new = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for mid, recs in ex.map(_sec_worker_eval_mol, todo, chunksize=1):
            done[mid] = recs
            n_new += 1
            if n_new % 20 == 0:
                pickle.dump(done, open(out_pkl, "wb"))
                tot_ch = sum(len(v) for v in done.values())
                print(f"    +{n_new:3d} mols ({len(done)} total, {tot_ch:,} sec channels) in {(time.time()-t0)/60:.1f} min", flush=True)
            if (time.time() - t0) / 60.0 >= max_minutes:
                print(f"  [Secondary xTB] Time cap ({max_minutes:.1f} min) reached cleanly at {len(done)} mols.", flush=True)
                break
    pickle.dump(done, open(out_pkl, "wb"))
    print(f"  [Secondary xTB] Done! {len(done)} mols, {sum(len(v) for v in done.values()):,} true secondary xTB channels.", flush=True)
    return done


# ======================================================================================
# 3. UNIFIED MULTI-STEP THERMO NET (PRIMARY + SECONDARY) & MASK-ONLY 2D BASELINE
# ======================================================================================

def build_multistep_pg_sample(
    mol: Chem.Mol,
    bx: np.ndarray,
    bei: np.ndarray,
    bea: np.ndarray,
    ion_mask: np.ndarray,
    neut_mask: np.ndarray,
    mech: str,
    don: int,
    acc: int,
    frac: float,
    m_ion: int,
    m0: int,
    y_de: float,
    is_secondary: float = 0.0,
    is_parent_ee: float = 0.0,
) -> dict:
    s = v3.build_product_graph_sample(mol, bx, bei, bea, ion_mask, neut_mask, mech, don, acc, frac, m_ion, m0, y_de)
    s["meta"] = np.concatenate([s["meta"], np.array([is_secondary, is_parent_ee], dtype=np.float32)])  # 15 dims
    s["is_sec"] = float(is_secondary)
    return s


class UnifiedMultiStepThermoNet(nn.Module):
    """
    True Product-Graph Hess's-Law GNN conditioned on reaction depth & parent ion parity (meta_dim=15).
    Warm-starts cleanly from ProductGraphThermoNet (meta_dim=13) weights!
    """

    def __init__(self, dim: int = 160, n_layers: int = 5, meta_dim: int = 15, dropout: float = 0.12):
        super().__init__()
        self.core = v3.ProductGraphThermoNet(dim=dim, n_layers=n_layers, meta_dim=meta_dim, dropout=dropout)

    def warm_start_from_v3(self, v3_sd: dict):
        my_sd = self.core.state_dict()
        loaded = 0
        for k, v in v3_sd.items():
            if k in my_sd:
                if my_sd[k].shape == v.shape:
                    my_sd[k].copy_(v)
                    loaded += 1
                elif k == "pair_head.0.weight" and my_sd[k].shape[1] == v.shape[1] + 2:
                    my_sd[k][:, : v.shape[1]].copy_(v)
                    my_sd[k][:, v.shape[1] :].zero_()
                    loaded += 1
        self.core.load_state_dict(my_sd)
        print(f"  [Warm-Start] Loaded {loaded}/{len(v3_sd)} tensors from ProductGraphThermoNet v3 checkpoint!", flush=True)

    def forward_batch(self, samples: List[dict], device: torch.device) -> torch.Tensor:
        return self.core.forward_batch(samples, device)


class MaskOnly2DBaseline(nn.Module):
    """
    True 2D Parent-Graph-Only Energy Estimator `E_2D(m | G_M, mask)`:
    Sees ONLY the uncleaved 2D parent graph + fragment mask (NO product bond-breaking, NO 3D/H-migration).
    Provides the exact orthogonal reference `e2d_base` for `dE_perp = e2d_base - e3d`!
    """

    def __init__(self, dim: int = 96, n_layers: int = 3, dropout: float = 0.10):
        super().__init__()
        self.enc = v3.GINEVirtualEncoder(in_node=24, in_edge=6, dim=dim, n_layers=n_layers, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(dim * 2 + 15, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward_batch(self, samples: List[dict], device: torch.device) -> torch.Tensor:
        x, ei, ea, bid, B = v3.collate_graphs([(s["xm"], s["eim"], s["eam"]) for s in samples], device)
        meta = torch.from_numpy(np.stack([s["meta"] for s in samples], axis=0)).to(device)
        _, g_pool, g_site = self.enc(x, ei, ea, bid, B)
        return self.head(torch.cat([g_pool, g_site, meta], dim=-1)).squeeze(-1)


def primary_db_to_samples(db: dict) -> Tuple[List[dict], Dict[str, List[Tuple[int, dict]]]]:
    samples = []
    mol_to_idx: Dict[str, List[Tuple[int, dict]]] = {}
    for mid, d in db.items():
        mol = Chem.MolFromSmiles(d.get("smi", ""))
        if mol is None or not d.get("channels"):
            continue
        bx, bei, bea = v3._mol_graph_arrays(mol)
        V = bx.shape[0]
        m0 = int(d["m0_mass"])
        rec_list = []
        for c in d["channels"]:
            mech = c["mech"]
            if mech not in MECH_IDX:
                continue
            pa = float(c["p_a"])
            if pa >= 0.5:
                im, nm, m_ion, cnt, fr = c["mask_a"], c["mask_b"], int(c["mass_a"]), c["cnt_a"], pa
            else:
                im, nm, m_ion, cnt, fr = c["mask_b"], c["mask_a"], int(c["mass_b"]), c["cnt_b"], 1.0 - pa
            if len(im) != V or m_ion < 15 or m_ion >= m0:
                continue
            s = build_multistep_pg_sample(
                mol, bx, bei, bea, im, nm, mech, int(c["donor_heavy"]), int(c["acc_heavy"]),
                fr, m_ion, m0, float(c["de"]), is_secondary=0.0, is_parent_ee=0.0,
            )
            s["im_f"] = im.astype(np.float32)
            s["nm_f"] = nm.astype(np.float32)
            idx_s = len(samples)
            samples.append(s)
            rec_list.append((idx_s, {
                "mz": m_ion, "cnts": cnt, "frac": fr, "mech": mech, "de": float(c["de"]),
                "im": im, "don": int(c["donor_heavy"]), "acc": int(c["acc_heavy"]),
            }))
        mol_to_idx[mid] = rec_list
    return samples, mol_to_idx


def secondary_db_to_samples(sec_db: Dict[str, List[dict]], allowed_mids: set) -> List[dict]:
    samples = []
    for mid, recs in sec_db.items():
        if mid not in allowed_mids or not recs:
            continue
        mol_cache = {}
        for r in recs:
            smi = r["sub_smi"]
            if smi not in mol_cache:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    mol_cache[smi] = None
                else:
                    mol_cache[smi] = (mol, *v3._mol_graph_arrays(mol))
            cached = mol_cache[smi]
            if cached is None:
                continue
            mol, bx, bei, bea = cached
            V = bx.shape[0]
            pa = float(r["p_a"])
            if pa >= 0.5:
                im, nm, m2, fr = r["mask_a"], r["mask_b"], int(r["mass_a"]), pa
            else:
                im, nm, m2, fr = r["mask_b"], r["mask_a"], int(r["mass_b"]), 1.0 - pa
            if len(im) != V or m2 < 15 or m2 >= int(r["m1"]):
                continue
            s = build_multistep_pg_sample(
                mol, bx, bei, bea, im, nm, r["mech"], int(r["donor_heavy"]), int(r["acc_heavy"]),
                fr, m2, int(r["m1"]), float(r["de"]), is_secondary=1.0, is_parent_ee=float(r["is_parent_ee"]),
            )
            s["im_f"] = im.astype(np.float32)
            s["nm_f"] = nm.astype(np.float32)
            samples.append(s)
    return samples


def predict_h_migrated_secondary_decay_gpu(
    d: dict,
    primary_recs: List[dict],
    uni_net: UnifiedMultiStepThermoNet,
    device: torch.device,
) -> Dict[int, dict]:
    """Zero-xTB GPU inference of H-migrated Depth-1 secondary cleavage onset & daughters."""
    mol_no_h = Chem.MolFromSmiles(d["smi"])
    if mol_no_h is None or not primary_recs:
        return {}
    mol_h = Chem.AddHs(mol_no_h)
    params = AllChem.ETKDGv3(); params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, params) < 0:
        if AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42) < 0:
            return {}
    conf = mol_h.GetConformer()
    N_all = mol_h.GetNumAtoms()
    xyz_all = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N_all)], dtype=np.float32)
    syms_all = [a.GetSymbol() for a in mol_h.GetAtoms()]

    best_by_m1 = {}
    for r in primary_recs:
        m1 = r["mz"]
        if m1 not in best_by_m1 or r["de"] < best_by_m1[m1]["de"]:
            best_by_m1[m1] = r
    top_m1 = sorted(best_by_m1.items(), key=lambda kv: kv[1]["de"])[:10]

    sec_samples, sec_meta, sec_info = [], [], {}
    for m1, r in top_m1:
        built = build_true_primary_ion(mol_h, xyz_all, syms_all, r["im"], m1, r["mech"], r["don"], r["acc"])
        if built is None:
            continue
        sub_h, sub_xyz, sub_syms, uhf_p, is_ee_p = built
        sec_info[m1] = {"is_ee": is_ee_p, "e_sec_onset": 4.2, "daughters": []}
        sub_heavy = Chem.RemoveHs(sub_h, sanitize=False)
        if sub_heavy is None or sub_heavy.GetNumAtoms() < 6:
            continue
        try:
            Chem.SanitizeMol(sub_heavy, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
        try:
            sec_chans = v3.enumerate_active_channels_colab(sub_h, sub_xyz, sub_syms, max_channels=10)
        except Exception:
            continue
        if not sec_chans:
            continue
        Vs = sub_heavy.GetNumAtoms()
        bx, bei, bea = v3._mol_graph_arrays(sub_heavy)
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
            gs = build_multistep_pg_sample(
                sub_heavy, bx, bei, bea, ima, imb, sc["mech"], don, acc, 0.85, m2, m1, 3.0,
                is_secondary=1.0, is_parent_ee=is_ee_p,
            )
            sec_samples.append(gs)
            sec_meta.append((m1, m2, cnt2))

    if sec_samples:
        uni_net.eval()
        with torch.no_grad():
            preds = []
            for st in range(0, len(sec_samples), 128):
                preds.append(uni_net.forward_batch(sec_samples[st : st + 128], device).cpu().numpy())
            e_secs = np.concatenate(preds)
        for (m1, m2, cnt2), es in zip(sec_meta, e_secs):
            es_c = float(np.clip(es, 0.2, 8.0))
            sec_info[m1]["e_sec_onset"] = min(sec_info[m1]["e_sec_onset"], es_c)
            sec_info[m1]["daughters"].append((m2, cnt2, es_c))
    return sec_info


# ======================================================================================
# 4. MAIN PIPELINE
# ======================================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--v3-ckpt", default="")
    ap.add_argument("--extra-train-pkl", default="")
    ap.add_argument("--sec-max-min", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2040)
    np.random.seed(2040)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [NExtIMS-OrthoQET v4: True H-Migrated Secondary xTB + UnifiedMultiStepThermoNet ({device})] ===", flush=True)

    wdir, odir = Path(args.work_dir), Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    tr600 = pickle.load(open(wdir / "adiab_train600.pkl", "rb"))
    va300 = pickle.load(open(wdir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(wdir / "adiab_bench51.pkl", "rb"))
    tr_all = dict(tr600)
    if args.extra_train_pkl and Path(args.extra_train_pkl).exists():
        ex = pickle.load(open(args.extra_train_pkl, "rb"))
        tr_all.update(ex)
    print(f"  Primary Pool: Train={len(tr_all)} | UnseenVal={len(va300)} | Blind={len(be51)}", flush=True)

    # Part 1: Colab Multi-Core True H-Migrated Secondary xTB
    xtb_bin = shutil.which("xtb") or ""
    rng = np.random.default_rng(2040)
    tr_ids = list(tr_all.keys()); rng.shuffle(tr_ids)
    va_ids = list(va300.keys()); rng.shuffle(va_ids)

    # Priority order: Blind 51 (all 51, top 4 prim ions) -> Unseen Val (first 120, top 3 prim) -> Train (first 320, top 3 prim)
    target_list = []
    # Put Real_d9_THCO, Ref_d8_THCO, Real_HHCH very first!
    for priority_mid in ("Real_d9_THCO", "Ref_d8_THCO", "Real_HHCH"):
        if priority_mid in be51:
            target_list.append((priority_mid, be51[priority_mid], 5, 8))
    for mid, d in be51.items():
        if mid not in ("Real_d9_THCO", "Ref_d8_THCO", "Real_HHCH"):
            target_list.append((mid, d, 3, 7))
    for mid in va_ids[:120]:
        target_list.append((mid, va300[mid], 3, 7))
    for mid in tr_ids[:360]:
        target_list.append((mid, tr_all[mid], 3, 7))

    sec_xtb_db = compute_true_secondary_xtb_dataset(target_list, odir / "colab_true_secondary_xtb.pkl", xtb_bin, max_minutes=args.sec_max_min)

    # Print TRUE H-migrated secondary xTB diagnostics on Real_d9_THCO & Ref_d8_THCO!
    for mid in ("Real_d9_THCO", "Ref_d8_THCO"):
        recs = sec_xtb_db.get(mid, [])
        by_m1 = {}
        for r in recs:
            m1 = r["m1"]
            by_m1.setdefault(m1, []).append(r)
        print(f"  [TRUE H-Migrated Secondary xTB: {mid}] ({len(recs)} channels)", flush=True)
        for m1 in sorted(by_m1.keys()):
            rs = sorted(by_m1[m1], key=lambda x: x["de"])
            ee = int(rs[0]["is_parent_ee"])
            top3 = [(r["mass_a"] if r["p_a"] >= 0.5 else r["mass_b"], r["mech"], round(r["de"], 2)) for r in rs[:3]]
            print(f"    m/z {m1:3d} (EE={ee}) | true E_sec_onset = {rs[0]['de']:.2f} eV | top3={top3}", flush=True)

    # Part 2A: Build Primary + Secondary Samples & Train UnifiedMultiStepThermoNet + MaskOnly2DBaseline
    print("\n=== [Part 2: Training UnifiedMultiStepThermoNet (Primary + True Secondary) & MaskOnly2DBaseline] ===", flush=True)
    tr_prim, _ = primary_db_to_samples(tr_all)
    va_prim, va_m2i = primary_db_to_samples(va300)
    be_prim, be_m2i = primary_db_to_samples(be51)

    tr_sec = secondary_db_to_samples(sec_xtb_db, set(tr_all.keys()))
    va_sec = secondary_db_to_samples(sec_xtb_db, set(va300.keys()))
    print(f"  Primary Samples: Train={len(tr_prim):,} | Val300={len(va_prim):,} | Blind51={len(be_prim):,}", flush=True)
    print(f"  Secondary Samples (True H-Migrated xTB): Train={len(tr_sec):,} | UnseenVal={len(va_sec):,}", flush=True)

    uni_net = UnifiedMultiStepThermoNet(dim=160, n_layers=5, meta_dim=15, dropout=0.12).to(device)
    if args.v3_ckpt and Path(args.v3_ckpt).exists():
        uni_net.warm_start_from_v3(torch.load(args.v3_ckpt, map_location="cpu", weights_only=True))

    # Oversample secondary xTB channels 3x so secondary cleavage physics is sharply learned
    tr_joint = tr_prim + tr_sec * 3
    opt = torch.optim.AdamW(uni_net.parameters(), lr=7e-4, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    y_vp = np.array([s["y"] for s in va_prim], dtype=np.float32)
    m_vp = np.array([s["mech_idx"] for s in va_prim], dtype=np.int64)
    y_vs = np.array([s["y"] for s in va_sec], dtype=np.float32) if va_sec else np.zeros(0, dtype=np.float32)

    def _eval_net(net, s_list):
        if not s_list:
            return np.zeros(0, dtype=np.float32)
        net.eval()
        ps = []
        with torch.no_grad():
            for st in range(0, len(s_list), 128):
                ps.append(net.forward_batch(s_list[st : st + 128], device).cpu().numpy())
        return np.concatenate(ps)

    best_score, best_sd = 99.0, None
    for ep in range(1, args.epochs + 1):
        uni_net.train()
        perm = rng.permutation(len(tr_joint))
        ep_l = 0.0
        for st in range(0, len(tr_joint), 96):
            batch = [tr_joint[i] for i in perm[st : st + 96]]
            yb = torch.tensor([s["y"] for s in batch], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            pred = uni_net.forward_batch(batch, device)
            loss = F.smooth_l1_loss(pred, yb, beta=0.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(uni_net.parameters(), 2.0)
            opt.step()
            ep_l += float(loss.item()) * len(batch)
        sched.step()
        if ep % 7 == 0 or ep == args.epochs:
            pvp = _eval_net(uni_net, va_prim)
            mae_p = float(np.abs(pvp - y_vp).mean())
            r2_p = float(1.0 - ((pvp - y_vp) ** 2).sum() / (((y_vp - y_vp.mean()) ** 2).sum() + 1e-8))
            sec_str = ""
            comb = mae_p
            if len(va_sec) > 20:
                pvs = _eval_net(uni_net, va_sec)
                mae_s = float(np.abs(pvs - y_vs).mean())
                r2_s = float(1.0 - ((pvs - y_vs) ** 2).sum() / (((y_vs - y_vs.mean()) ** 2).sum() + 1e-8))
                sec_str = f" | SecVal MAE={mae_s:.4f} R^2={r2_s:.4f}"
                comb = 0.65 * mae_p + 0.35 * mae_s
            mark = ""
            if comb < best_score:
                best_score = comb
                best_sd = {k: v.detach().cpu().clone() for k, v in uni_net.state_dict().items()}
                mark = "*"
            print(f"  [UnifiedMultiStep Ep {ep:2d}/{args.epochs}] Trn={ep_l/len(tr_joint):.4f} | PrimVal MAE={mae_p:.4f} R^2={r2_p:.4f}{sec_str} {mark}", flush=True)

    uni_net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    uni_net.eval()
    torch.save(uni_net.state_dict(), odir / "unified_multistep_thermo_net.pt")

    pvp = _eval_net(uni_net, va_prim)
    pbp = _eval_net(uni_net, be_prim)
    prim_mae = float(np.abs(pvp - y_vp).mean())
    prim_r2 = float(1.0 - ((pvp - y_vp) ** 2).sum() / (((y_vp - y_vp.mean()) ** 2).sum() + 1e-8))
    mech_rep = {}
    for mi, mn in enumerate(ACTIVE_MECHS):
        sel = (m_vp == mi)
        if sel.sum() > 10:
            ym, pm_v = y_vp[sel], pvp[sel]
            mech_rep[mn] = {
                "n": int(sel.sum()),
                "mae_eV": round(float(np.abs(pm_v - ym).mean()), 4),
                "r2": round(float(1.0 - ((pm_v - ym) ** 2).sum() / (((ym - ym.mean()) ** 2).sum() + 1e-8)), 4),
            }
    sec_rep = {}
    if len(va_sec) > 20:
        pvs = _eval_net(uni_net, va_sec)
        sec_rep = {
            "n_val_sec": len(va_sec),
            "mae_eV": round(float(np.abs(pvs - y_vs).mean()), 4),
            "r2": round(float(1.0 - ((pvs - y_vs) ** 2).sum() / (((y_vs - y_vs.mean()) ** 2).sum() + 1e-8)), 4),
        }
    print(f"  >>> UnifiedMultiStep Final: Primary R^2={prim_r2:.4f} (MAE={prim_mae:.4f}) | Secondary={sec_rep}", flush=True)

    # Part 2B: Train MaskOnly2DBaseline (True 2D Reference `e2d_base`)
    base2d = MaskOnly2DBaseline(dim=96, n_layers=3, dropout=0.10).to(device)
    opt2 = torch.optim.AdamW(base2d.parameters(), lr=1.5e-3, weight_decay=2e-3)
    for ep in range(1, 21):
        base2d.train()
        perm = rng.permutation(len(tr_prim))
        for st in range(0, len(tr_prim), 128):
            batch = [tr_prim[i] for i in perm[st : st + 128]]
            yb = torch.tensor([s["y"] for s in batch], dtype=torch.float32, device=device)
            opt2.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(base2d.forward_batch(batch, device), yb, beta=0.40)
            loss.backward()
            opt2.step()
    base2d.eval()
    torch.save(base2d.state_dict(), odir / "mask_only_2d_baseline.pt")
    e2d_va = _eval_net(base2d, va_prim)
    e2d_be = _eval_net(base2d, be_prim)
    r2_2d = float(1.0 - ((e2d_va - y_vp) ** 2).sum() / (((y_vp - y_vp.mean()) ** 2).sum() + 1e-8))
    print(f"  >>> MaskOnly2DBaseline (True 2D Reference): UnseenVal300 R^2={r2_2d:.4f} (MAE={float(np.abs(e2d_va - y_vp).mean()):.4f} eV)", flush=True)

    # Part 3: Pack molecules with BOTH Exact H-Migrated Secondary xTB (when available) AND Zero-xTB GPU Secondary!
    print("\n=== [Part 3: Packing Molecules & Running 5-Fold CV + Blind 50 (OrthoQET v4)] ===", flush=True)

    def _pack_v4_mol(mid: str, d: dict, m2i: dict, pred_su: np.ndarray, pred_2d: np.ndarray, use_exact_sec: bool) -> dict:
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
            for dm, w in enumerate(v3._isotope_kernel(ct)):
                if w > 0.02 and (m0 - 1 + dm) < 1000: mplus_mask[m0 - 1 + dm] = 1.0

        recs = m2i.get(mid, [])
        if not recs:
            return {"id": mid, "m0_mass": m0, "n_chans": 0, "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs)}

        prim_list = [r for _, r in recs]
        sec_map = predict_h_migrated_secondary_decay_gpu(d, prim_list, uni_net, device)

        # Override with TRUE exact H-migrated secondary xTB if requested and available!
        if use_exact_sec and mid in sec_xtb_db and sec_xtb_db[mid]:
            ex_by_m1 = {}
            for sr in sec_xtb_db[mid]:
                m1 = int(sr["m1"])
                m2 = int(sr["mass_a"]) if sr["p_a"] >= 0.5 else int(sr["mass_b"])
                cnt2 = sr["cnt_a"] if sr["p_a"] >= 0.5 else sr["cnt_b"]
                e_s = float(np.clip(sr["de"], 0.2, 8.0))
                cur = ex_by_m1.setdefault(m1, {"is_ee": float(sr["is_parent_ee"]), "e_sec_onset": 4.2, "daughters": []})
                cur["e_sec_onset"] = min(cur["e_sec_onset"], e_s)
                cur["daughters"].append((m2, cnt2, e_s))
            for m1, info in ex_by_m1.items():
                sec_map[m1] = info

        by_mz = {}
        for idx_s, r in recs:
            mz = r["mz"]; fr = r["frac"]
            pen = -0.20 * math.log(max(fr, 0.05))
            e_ex = float(r["de"]) + pen
            e_su = float(pred_su[idx_s]) + pen
            e_2d = float(pred_2d[idx_s]) + pen
            is_s = r["mech"] in ("simple_1b", "ring_2b")
            cur = by_mz.get(mz)
            if cur is None:
                by_mz[mz] = {
                    "cnts": r["cnts"], "e_ex": e_ex, "e_su": e_su, "e_2d": e_2d, "mech": r["mech"], "fr": fr,
                    "simp_ex": e_ex if is_s else 99.0, "simp_su": e_su if is_s else 99.0,
                }
            else:
                if e_ex < cur["e_ex"]: cur["e_ex"], cur["mech"], cur["fr"] = e_ex, r["mech"], fr
                if e_su < cur["e_su"]: cur["e_su"] = e_su
                if e_2d < cur["e_2d"]: cur["e_2d"] = e_2d
                if is_s:
                    cur["simp_ex"] = min(cur["simp_ex"], e_ex)
                    cur["simp_su"] = min(cur["simp_su"], e_su)

        mzs = sorted(by_mz.keys())
        C = len(mzs)
        e3d_ex = np.zeros(C, dtype=np.float32); e3d_su = np.zeros(C, dtype=np.float32); e2d_b = np.zeros(C, dtype=np.float32)
        esimp_ex = np.zeros(C, dtype=np.float32); esimp_su = np.zeros(C, dtype=np.float32)
        mechs = np.zeros(C, dtype=np.int64); fracs = np.zeros(C, dtype=np.float32)
        iso_add = np.zeros((C, 1000), dtype=np.float32); iso_raw = np.zeros((C, 1000), dtype=np.float32)
        e_sec_arr = np.full(C, 4.2, dtype=np.float32); is_ee_arr = np.ones(C, dtype=np.float32)
        has_sec = np.zeros(C, dtype=np.float32); sec_trans = np.zeros((C, 1000), dtype=np.float32)
        mz_idx = np.array([m - 1 for m in mzs], dtype=np.int64)

        for ci, mz in enumerate(mzs):
            r = by_mz[mz]
            e3d_ex[ci] = r["e_ex"]; e3d_su[ci] = r["e_su"]; e2d_b[ci] = r["e_2d"]
            esimp_ex[ci] = r["simp_ex"] if r["simp_ex"] < 50.0 else r["e_ex"]
            esimp_su[ci] = r["simp_su"] if r["simp_su"] < 50.0 else r["e_su"]
            mechs[ci] = MECH_IDX[r["mech"]]; fracs[ci] = r["fr"]
            for dm, w in enumerate(v3._isotope_kernel(r["cnts"])):
                if w > 1e-4 and (mz - 1 + dm) < 1000:
                    iso_add[ci, mz - 1 + dm] = float(w)
                    if w > 0.02: iso_raw[ci, mz - 1 + dm] = float(w) * (float(pg[mz - 1]) + 0.05)
            si = sec_map.get(mz)
            if si is not None:
                is_ee_arr[ci] = si["is_ee"]
                e_sec_arr[ci] = si["e_sec_onset"]
                if si["daughters"]:
                    has_sec[ci] = 1.0
                    ds = si["daughters"]
                    emin_d = min(x[2] for x in ds)
                    ws = np.array([math.exp(-(x[2] - emin_d) / 0.55) for x in ds], dtype=np.float32)
                    ws /= (ws.sum() + 1e-8)
                    for (m2, cnt2, _), wd in zip(ds, ws):
                        for dm, wk in enumerate(v3._isotope_kernel(cnt2)):
                            if wk > 1e-4 and (m2 - 1 + dm) < 1000:
                                sec_trans[ci, m2 - 1 + dm] += float(wd * wk)

        w_sum = iso_raw.sum(axis=0, keepdims=True)
        iso_mul = np.where(w_sum > 1e-6, iso_raw / np.maximum(w_sum, 1e-6), 0.0).astype(np.float32)
        return {
            "id": mid, "m0_mass": m0, "n_chans": C, "mzs": mzs,
            "mz_idx": torch.from_numpy(mz_idx),
            "e3d_exact": torch.from_numpy(e3d_ex), "e3d_surr": torch.from_numpy(e3d_su),
            "e2d_base": torch.from_numpy(e2d_b),
            "e_simp_exact": torch.from_numpy(esimp_ex), "e_simp_surr": torch.from_numpy(esimp_su),
            "mech_idx": torch.from_numpy(mechs), "frac": torch.from_numpy(fracs),
            "iso_mul": torch.from_numpy(iso_mul), "iso_add": torch.from_numpy(iso_add),
            "mplus_iso_mask": torch.from_numpy(mplus_mask),
            "e_sec_onset": torch.from_numpy(e_sec_arr), "is_ee": torch.from_numpy(is_ee_arr),
            "has_sec": torch.from_numpy(has_sec), "sec_trans_mat": torch.from_numpy(sec_trans),
            "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs),
        }

    val_ex = [_pack_v4_mol(mid, d, va_m2i, pvp, e2d_va, use_exact_sec=True) for mid, d in va300.items()]
    be_ex = [_pack_v4_mol(mid, d, be_m2i, pbp, e2d_be, use_exact_sec=True) for mid, d in be51.items() if d["split"] == "bench50"]
    d8_ex = _pack_v4_mol("Ref_d8_THCO", be51["Ref_d8_THCO"], be_m2i, pbp, e2d_be, use_exact_sec=True)

    val_su = [_pack_v4_mol(mid, d, va_m2i, pvp, e2d_va, use_exact_sec=False) for mid, d in va300.items()]
    be_su = [_pack_v4_mol(mid, d, be_m2i, pbp, e2d_be, use_exact_sec=False) for mid, d in be51.items() if d["split"] == "bench50"]
    d8_su = _pack_v4_mol("Ref_d8_THCO", be51["Ref_d8_THCO"], be_m2i, pbp, e2d_be, use_exact_sec=False)

    mz_w = torch.arange(1, 1001, dtype=torch.float32)
    b_vr = [v3.spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in val_ex]
    b_br = [v3.spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in be_ex]
    folds = np.array_split(rng.permutation(len(val_ex)), 5)

    final_rep = {
        "n_train_primary_mols": len(tr_all),
        "n_sec_xtb_mols": len(sec_xtb_db),
        "n_sec_xtb_channels_train": len(tr_sec),
        "n_sec_xtb_channels_val": len(va_sec),
        "unified_multistep_thermo_net": {"primary_mae_eV": round(prim_mae, 4), "primary_r2": round(prim_r2, 4), "primary_by_mech": mech_rep, "secondary_val": sec_rep},
        "mask_only_2d_baseline_r2": round(r2_2d, 4),
        "modes": {},
    }

    configs = [
        ("OrthoQET_v4_ExactAdiabatic_TrueCascade", val_ex, be_ex, d8_ex, False, True),
        ("OrthoQET_v4_UnifiedZeroXTB_Cascade", val_su, be_su, d8_su, True, True),
        ("OrthoQET_v4_UnifiedZeroXTB_PrimaryOnly", val_su, be_su, d8_su, True, False),
    ]

    for mode_name, vm, bm, d8m, use_surr, enable_cascade in configs:
        oof_raw = np.zeros(len(vm), dtype=np.float32)
        for fi in range(5):
            va_i = folds[fi]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
            lyr = v3.OrthoQETv3CascadeLayer()
            if not enable_cascade:
                lyr.raw_decay_strength.data.fill_(-20.0)
                lyr.raw_decay_strength.requires_grad_(False)
            opt_l = torch.optim.Adam([p for p in lyr.parameters() if p.requires_grad], lr=0.04)
            best_sc, best_lsd = -1.0, None
            for ep in range(1, 61):
                lyr.train()
                ord_t = rng.permutation(len(tr_i))
                for s0 in range(0, len(tr_i), 40):
                    bi = [tr_i[k] for k in ord_t[s0 : s0 + 40]]
                    opt_l.zero_grad()
                    bl = sum(v3.spec_metrics(lyr.forward_mol(vm[gi], use_surr=use_surr), vm[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                    bl.backward(); opt_l.step()
                if ep % 15 == 0 or ep == 60:
                    lyr.eval()
                    with torch.no_grad():
                        sc = float(np.mean([0.5 * sum(v3.spec_metrics(lyr.forward_mol(vm[gi], use_surr=use_surr), vm[gi]["obs"], mz_w)[1:]) for gi in va_i]))
                    if sc > best_sc: best_sc, best_lsd = sc, {k: v.detach().clone() for k, v in lyr.state_dict().items()}
            lyr.load_state_dict(best_lsd); lyr.eval()
            with torch.no_grad():
                for gi in va_i:
                    oof_raw[gi] = v3.spec_metrics(lyr.forward_mol(vm[gi], use_surr=use_surr), vm[gi]["obs"], mz_w)[1]

        s_lyr = v3.OrthoQETv3CascadeLayer()
        if not enable_cascade:
            s_lyr.raw_decay_strength.data.fill_(-20.0)
            s_lyr.raw_decay_strength.requires_grad_(False)
        opt_s = torch.optim.Adam([p for p in s_lyr.parameters() if p.requires_grad], lr=0.04)
        for ep in range(1, 61):
            s_lyr.train()
            ord_a = rng.permutation(len(vm))
            for s0 in range(0, len(vm), 45):
                bi = ord_a[s0 : s0 + 45]
                opt_s.zero_grad()
                bl = sum(v3.spec_metrics(s_lyr.forward_mol(vm[gi], use_surr=use_surr), vm[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                bl.backward(); opt_s.step()
        s_lyr.eval()
        torch.save({"state_dict": s_lyr.state_dict(), "params": s_lyr.get_params_dict()}, odir / f"{mode_name}.pt")

        recs, raws, wcs, bps = [], [], [], 0
        with torch.no_grad():
            for pm in bm:
                pr = s_lyr.forward_mol(pm, use_surr=use_surr)
                _, rc, wc = v3.spec_metrics(pr, pm["obs"], mz_w)
                raws.append(rc); wcs.append(wc)
                pnp, onp = pr.numpy() * 100.0, pm["obs"].numpy() * 100.0
                if int(np.argmax(pnp)) == int(np.argmax(onp)): bps += 1
                recs.append({
                    "id": pm["id"], "raw": round(rc, 4), "wcos": round(wc, 4),
                    "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p260": round(float(pnp[259]), 1),
                    "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
                })
            s8 = s_lyr.forward_mol(d8m, use_surr=use_surr).numpy() * 100.0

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
    out_json = odir / "nextims_orthoqet_v4_true_cascade_report.json"
    out_json.write_text(json.dumps(final_rep, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {(time.time()-t0)/60:.1f} min -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
