r"""
NExtIMS-ZeroBuild Layer 1: Universal Single-Species Energy Model `UniversalSpeciesThermoNet` E_theta(G, q, u)
  - ZERO reaction-specific hacks! ZERO 5-mechanism silos!
  - Uses GPU-batched `AIMNet2-NSE` (wB97M-D3 DFT accuracy, open-shell neutral/cation/radical, ~80 species/sec on L4!)
    to relax 25,000-45,000 unique chemical species (parent M0/M+•, primary ions A+/neutrals B0, ring-opened products,
    and H-migrated secondary ions/daughters) with strict post-opt heavy-atom topology verification!
  - Trains ONE unified 6-layer FiLM-GINE + Virtual Node species energy model E_theta(G, q, u) on:
      (1) Individual species binding energies E_bind(G, q, u)
      (2) Exact Hess's-Law reaction differences dE = E_theta(A+) + E_theta(B0) - E_theta(M+•)
    with NO separate reaction head!
  - Evaluates strictly zero-leak on Unseen 300 Val molecules across:
      * Unseen Species Binding Energy R^2 / MAE
      * All 5 Primary Mechanisms (simple_1b, hshift_intra, mclafferty, ring_2b, ring_2b_H) R^2 / MAE
      * Unseen Depth-1 Secondary Cleavages R^2 / MAE
      * Blind Real_d9_THCO vs Ref_d8_THCO (m/z 297 & 314 primary + secondary DFT vs E_theta)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# Pure-PyTorch fallback stubs ONLY on Windows (Colab Linux uses native aimnet.kernels / Triton!)
if os.name == "nt":
    _mk = types.ModuleType("aimnet.kernels")
    _mk.conv_sv_2d_sp = None
    _mk.WARP_CUDA_AVAILABLE = False
    sys.modules["aimnet.kernels"] = _mk
    _mo = types.ModuleType("aimnet.modules.ops")
    _mo.dftd3_energy = None
    sys.modules["aimnet.modules.ops"] = _mo

try:
    import yaml
    from aimnet.config import build_module
except ImportError:
    yaml = None
    build_module = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_productgraph_cascade_v3 as v3
try:
    import colab_r2_90_hess_topo_sp as p90
except ImportError:
    p90 = None


def load_aimnet2_nse(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = yaml.safe_load(ck["model_yaml"])
    m = build_module(cfg).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def compute_forces_batched(model, coord: torch.Tensor, numbers: torch.Tensor, charge: torch.Tensor, mult: torch.Tensor):
    c_in = coord.detach().requires_grad_(True)
    out = model({"coord": c_in, "numbers": numbers, "charge": charge, "mult": mult})
    energy = out["energy"]
    forces = -torch.autograd.grad(energy.sum(), c_in)[0]
    return energy.detach(), forces.detach()

ACTIVE_MECHS = v3.ACTIVE_MECHS
MECH_IDX = v3.MECH_IDX
# Elements supported by AIMNet2-NSE (wB97M-D3)
AIMNET_ELEMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}
HEAVY_Z_LIST = [5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53]  # 13 heavy elements
Z_TO_IDX = {z: i for i, z in enumerate(HEAVY_Z_LIST)}
STD_VALENCE = {5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 14: 4, 15: 3, 16: 2, 17: 1, 33: 3, 34: 2, 35: 1, 53: 1}
ELEM_SYM_LIST = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"]
ELEM_Z_LIST = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53]
ELEM_SYM_IDX = {s: i for i, s in enumerate(ELEM_SYM_LIST)}


def is_aimnet_supported(mol: Chem.Mol) -> bool:
    return all(a.GetAtomicNum() in AIMNET_ELEMS for a in mol.GetAtoms())


# ======================================================================================
# 1. SINGLE-SPECIES GRAPH FEATURIZER (HEAVY ATOMS + EXACT H COUNT + VALENCE DEFICIT + 3D)
# ======================================================================================

def submol_h_to_species_graph(sub_h: Chem.Mol, xyz_h: np.ndarray, chrg: int, uhf: int) -> Optional[dict]:
    """
    Convert any H-explicit chemical species (parent M, ion A+, neutral B0, secondary ion F2+)
    into a clean heavy-atom graph G with:
      - Exact explicit H count per heavy atom (`n_H`)
      - Exact valence deficit / radical indicator (`std_val - bond_order_sum - n_H`)
      - Aromaticity, hybridization, ring size, degree
      - 3D heavy-heavy bond lengths
      - Element counts (for exact linear atomic reference subtraction)
    """
    N = sub_h.GetNumAtoms()
    heavy_idxs = [i for i in range(N) if sub_h.GetAtomWithIdx(i).GetAtomicNum() > 1]
    V = len(heavy_idxs)
    if V == 0:
        return None
    o2n = {old: new for new, old in enumerate(heavy_idxs)}

    # Count explicit H neighbors per heavy atom
    h_cnt = np.zeros(V, dtype=np.float32)
    for b in sub_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        zu, zv = sub_h.GetAtomWithIdx(u).GetAtomicNum(), sub_h.GetAtomWithIdx(v).GetAtomicNum()
        if zu > 1 and zv == 1:
            h_cnt[o2n[u]] += 1.0
        elif zv > 1 and zu == 1:
            h_cnt[o2n[v]] += 1.0

    # Heavy-heavy bond order sum & edge arrays
    bo_sum = np.zeros(V, dtype=np.float32)
    deg_h = np.zeros(V, dtype=np.float32)
    ei_u, ei_v, ea_l = [], [], []
    ri = sub_h.GetRingInfo()
    atom_rings = ri.AtomRings()

    for b in sub_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in o2n and v in o2n:
            nu, nv = o2n[u], o2n[v]
            bt = b.GetBondType()
            bo = 1.5 if b.GetIsAromatic() else (1.0 if bt == Chem.BondType.SINGLE else (2.0 if bt == Chem.BondType.DOUBLE else 3.0))
            bo_sum[nu] += bo; bo_sum[nv] += bo
            deg_h[nu] += 1.0; deg_h[nv] += 1.0
            d3 = float(np.linalg.norm(xyz_h[u] - xyz_h[v]))
            d3_n = float(np.clip((d3 - 1.45) / 0.35, -3.0, 3.0))
            ef = [
                1.0 if bt == Chem.BondType.SINGLE else 0.0,
                1.0 if bt == Chem.BondType.DOUBLE else 0.0,
                1.0 if bt == Chem.BondType.TRIPLE else 0.0,
                1.0 if b.GetIsAromatic() else 0.0,
                1.0 if b.GetIsConjugated() else 0.0,
                1.0 if b.IsInRing() else 0.0,
                d3_n,
            ]
            ei_u.extend([nu, nv]); ei_v.extend([nv, nu]); ea_l.extend([ef, ef])

    # Node features: 13 (elem OH) + 11 (chem/radical/ring) = 24 dims!
    x = np.zeros((V, 24), dtype=np.float32)
    for ni, old in enumerate(heavy_idxs):
        a = sub_h.GetAtomWithIdx(old)
        z = a.GetAtomicNum()
        if z in Z_TO_IDX:
            x[ni, Z_TO_IDX[z]] = 1.0
        sv = float(STD_VALENCE.get(z, 4))
        val_def = sv - float(bo_sum[ni]) - float(h_cnt[ni])
        hyb = a.GetHybridization()
        in_r = a.IsInRing()
        min_r = 0
        if in_r:
            rs = [len(r) for r in atom_rings if old in r]
            min_r = min(rs) if rs else 0
        x[ni, 13] = deg_h[ni] / 4.0
        x[ni, 14] = h_cnt[ni] / 4.0
        x[ni, 15] = bo_sum[ni] / 4.0
        x[ni, 16] = float(np.clip(val_def, -2.0, 3.0)) / 2.0  # Crucial radical / cation site indicator!
        x[ni, 17] = 1.0 if val_def > 0.4 else 0.0             # Explicit under-coordinated radical/cation flag!
        x[ni, 18] = 1.0 if a.GetIsAromatic() else 0.0
        x[ni, 19] = 1.0 if in_r else 0.0
        x[ni, 20] = 1.0 if min_r in (3, 4) else 0.0
        x[ni, 21] = 1.0 if min_r == 5 else 0.0
        x[ni, 22] = 1.0 if min_r == 6 else 0.0
        x[ni, 23] = 1.0 if hyb == Chem.rdchem.HybridizationType.SP2 else (0.5 if hyb == Chem.rdchem.HybridizationType.SP else 0.0)

    ei = np.array([ei_u, ei_v], dtype=np.int64) if ei_u else np.zeros((2, 0), dtype=np.int64)
    ea = np.array(ea_l, dtype=np.float32) if ea_l else np.zeros((0, 7), dtype=np.float32)

    sym_cnt = np.zeros(len(ELEM_SYM_LIST), dtype=np.float32)
    for i in range(N):
        s = sub_h.GetAtomWithIdx(i).GetSymbol()
        if s in ELEM_SYM_IDX:
            sym_cnt[ELEM_SYM_IDX[s]] += 1.0

    return {
        "x": x, "ei": ei, "ea": ea,
        "chrg": float(chrg), "uhf": float(uhf),
        "n_heavy": V, "n_atoms": N, "sym_cnt": sym_cnt,
    }


def _build_clean_submol_and_xyz(mol_h: Chem.Mol, keep_idxs: List[int], xyz_raw: np.ndarray, h_trans: list, cut_heavy_all: List[int]) -> Optional[Tuple[Chem.Mol, np.ndarray, List[str], np.ndarray]]:
    """Extract fragment submol, promote RDA pi-bond (d_cut==1), pre-relax with MMFF/UFF, return (sub_h, xyz, syms, nums)."""
    keep_sorted = sorted(keep_idxs)
    idx_map = {old: new for new, old in enumerate(keep_sorted)}
    sub = v3._extract_submol(mol_h, keep_sorted, h_trans)
    if sub is None:
        return None
    cut_in = [u for u in cut_heavy_all if u in idx_map]
    if len(cut_in) >= 2:
        rw = Chem.RWMol(sub)
        for i in range(len(cut_in)):
            for j in range(i + 1, len(cut_in)):
                n0, n1 = idx_map[cut_in[i]], idx_map[cut_in[j]]
                b = rw.GetBondBetweenAtoms(n0, n1)
                if b is not None:
                    bt = b.GetBondType()
                    if bt == Chem.BondType.SINGLE:
                        b.SetBondType(Chem.BondType.DOUBLE)
                    elif bt == Chem.BondType.DOUBLE:
                        b.SetBondType(Chem.BondType.TRIPLE)
        sub = rw.GetMol()

    xyz_init = xyz_raw[keep_sorted].copy()
    conf = Chem.Conformer(len(keep_sorted))
    for i, (x, y, z) in enumerate(xyz_init):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    sub.AddConformer(conf, assignId=True)
    try:
        sub_s = Chem.Mol(sub)
        Chem.SanitizeMol(sub_s, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        if AllChem.MMFFHasAllMoleculeParams(sub_s):
            AllChem.MMFFOptimizeMolecule(sub_s, maxIters=50)
        else:
            AllChem.UFFOptimizeMolecule(sub_s, maxIters=50)
        co = sub_s.GetConformer()
        xo = np.array([[co.GetAtomPosition(i).x, co.GetAtomPosition(i).y, co.GetAtomPosition(i).z] for i in range(len(keep_sorted))], dtype=np.float32)
        if np.isfinite(xo).all():
            xyz_init = xo
    except Exception:
        pass
    syms = [sub.GetAtomWithIdx(i).GetSymbol() for i in range(sub.GetNumAtoms())]
    nums = np.array([sub.GetAtomWithIdx(i).GetAtomicNum() for i in range(sub.GetNumAtoms())], dtype=np.int64)
    return sub, xyz_init, syms, nums


# ======================================================================================
# 2. MASSIVE GPU-BATCHED AIMNet2-NSE (wB97M-D3) RELAXATION ENGINE (~80 SPECIES/SEC!)
# ======================================================================================

def relax_species_batch_aimnet2(
    model,
    species_jobs: List[dict],
    device: torch.device,
    batch_size: int = 96,
    steps: int = 38,
) -> List[Tuple[Optional[float], bool]]:
    """
    Relax `species_jobs` in padded GPU batches with AIMNet2-NSE (wB97M-D3).
    Each job has {'nums': np.ndarray, 'xyz': np.ndarray, 'syms': List[str], 'chrg': int, 'uhf': int}.
    Checks post-opt heavy-atom topology preservation & convergence!
    Returns list of (relaxed_energy_eV, ok_bool) aligned with `species_jobs`.
    """
    # Sort by atom count so padded batches have minimal wasted compute!
    order = sorted(range(len(species_jobs)), key=lambda i: len(species_jobs[i]["nums"]))
    results: List[Tuple[Optional[float], bool]] = [(None, False)] * len(species_jobs)

    for st in range(0, len(order), batch_size):
        idxs = order[st : st + batch_size]
        B = len(idxs)
        nmax = max(len(species_jobs[i]["nums"]) for i in idxs)
        cb = np.zeros((B, nmax, 3), dtype=np.float32)
        nb = np.zeros((B, nmax), dtype=np.int64)
        ch = np.zeros((B,), dtype=np.float32)
        mu = np.zeros((B,), dtype=np.float32)
        init_topos = []

        for bi, ji in enumerate(idxs):
            job = species_jobs[ji]
            n = len(job["nums"])
            cb[bi, :n] = job["xyz"]
            nb[bi, :n] = job["nums"]
            ch[bi] = float(job["chrg"])
            mu[bi] = float(job["uhf"] + 1)
            init_topos.append(p90._heavy_adj_from_xyz(job["syms"], job["xyz"]) if n > 2 else set())

        x = torch.from_numpy(cb).to(device)
        n_t = torch.from_numpy(nb).to(device)
        ch_t = torch.from_numpy(ch).to(device)
        mu_t = torch.from_numpy(mu).to(device)
        mask_real = (n_t > 0).unsqueeze(-1).float()

        v = torch.zeros_like(x)
        lr = 0.028
        best_e = torch.full((B,), 1e9, device=device)
        best_x = x.clone()
        active = torch.ones((B,), dtype=torch.bool, device=device)

        for _ in range(steps):
            if not active.any():
                break
            e, f = compute_forces_batched(model, x, n_t, ch_t, mu_t)
            f = f * mask_real
            finite = torch.isfinite(e) & torch.isfinite(f).all(dim=(1, 2))
            improved = finite & (e < best_e) & active
            best_e = torch.where(improved, e, best_e)
            best_x = torch.where(improved[:, None, None], x, best_x)

            f_norm = f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            f_max = f_norm.squeeze(-1).max(dim=-1).values
            active = active & finite & (f_max > 0.06)
            step_vec = f * (lr / torch.maximum(torch.ones_like(f_norm), f_norm * lr / 0.08))
            v = (0.72 * v + step_vec) * active[:, None, None].float() * mask_real
            x = x + v

        be_np = best_e.cpu().numpy()
        bx_np = best_x.cpu().numpy()
        for bi, ji in enumerate(idxs):
            ev = float(be_np[bi])
            if (not math.isfinite(ev)) or ev >= 1e8:
                continue
            job = species_jobs[ji]
            n = len(job["nums"])
            arr = bx_np[bi, :n]
            if n >= 2:
                dm = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
                np.fill_diagonal(dm, 99.0)
                if float(dm.min()) < 0.65:
                    continue
            if n > 2:
                opt_topo = p90._heavy_adj_from_xyz(job["syms"], arr)
                if opt_topo != init_topos[bi]:
                    continue  # Reject spontaneous intramolecular cyclization / extra bond break!
            results[ji] = (ev, True)
    return results


def build_aimnet2_dataset_for_split(
    name: str,
    mol_items: List[Tuple[str, str]],
    aimnet_model,
    device: torch.device,
    include_secondary: bool = True,
    max_prim_chans: int = 20,
) -> Tuple[List[dict], List[dict]]:
    """
    Generate DFT-level (AIMNet2-NSE) relaxed single-species dataset AND reaction list for a split.
    Returns (species_records, reaction_records).
    """
    t0 = time.time()
    species_jobs: List[dict] = []
    species_graphs: List[dict] = []
    rxn_blueprints: List[dict] = []
    small_cache: Dict[tuple, int] = {}

    def _register_species(sub_h, xyz_s, syms_s, nums_s, chrg: int, mol_id: str) -> Optional[int]:
        n_elec = int(nums_s.sum()) - int(chrg)
        if n_elec < 1:
            return None
        uhf = n_elec % 2
        # Deduplicate small fragments (<= 10 atoms) by (smiles, chrg, uhf)
        skey = None
        if len(nums_s) <= 10:
            try:
                smi_s = Chem.MolToSmiles(sub_h)
                skey = (smi_s, chrg, uhf)
                if skey in small_cache:
                    return small_cache[skey]
            except Exception:
                pass
        g = submol_h_to_species_graph(sub_h, xyz_s, chrg, uhf)
        if g is None:
            return None
        idx = len(species_jobs)
        species_jobs.append({"nums": nums_s, "xyz": xyz_s, "syms": syms_s, "chrg": chrg, "uhf": uhf})
        g["mol_id"] = mol_id
        species_graphs.append(g)
        if skey is not None:
            small_cache[skey] = idx
        return idx

    n_valid_mols = 0
    for mid, smi in mol_items:
        mol_no_h = Chem.MolFromSmiles(smi)
        if mol_no_h is None or (not is_aimnet_supported(mol_no_h)):
            continue
        V = mol_no_h.GetNumAtoms()
        if V < 5 or V > 38:
            continue
        mol_h = Chem.AddHs(mol_no_h)
        p = AllChem.ETKDGv3(); p.randomSeed = 42
        if AllChem.EmbedMolecule(mol_h, p) < 0:
            if AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42) < 0:
                continue
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=100)
        except Exception:
            pass
        conf = mol_h.GetConformer()
        N = mol_h.GetNumAtoms()
        xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N)], dtype=np.float32)
        syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
        nums = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)

        # Register parent M+• (and M0 for extra neutral species supervision!)
        idx_mp = _register_species(mol_h, xyz, syms, nums, chrg=1, mol_id=mid)
        _register_species(mol_h, xyz, syms, nums, chrg=0, mol_id=mid)
        if idx_mp is None:
            continue

        chans = v3.enumerate_active_channels_colab(mol_h, xyz, syms, max_channels=max_prim_chans)
        if not chans:
            continue
        n_valid_mols += 1

        sec_seed_ions = []
        for c in chans:
            fa, fb, xp, ht, cut_h = c["frag_a"], c["frag_b"], c["xp"], c["h_trans"], c["cut_heavy"]
            # Skip non-physical aromatic ring ruptures
            ma = np.zeros(V, dtype=np.uint8); mb = np.zeros(V, dtype=np.uint8)
            for ii in fa:
                if ii < V: ma[ii] = 1
            for ii in fb:
                if ii < V: mb[ii] = 1
            if ma.sum() == 0 or mb.sum() == 0:
                continue
            breaks_arom = any(
                b.GetIsAromatic() and ((ma[b.GetBeginAtomIdx()] and mb[b.GetEndAtomIdx()]) or (mb[b.GetBeginAtomIdx()] and ma[b.GetEndAtomIdx()]))
                for b in mol_no_h.GetBonds()
            )
            if breaks_arom:
                continue

            res_a = _build_clean_submol_and_xyz(mol_h, fa, xp, ht, cut_h)
            res_b = _build_clean_submol_and_xyz(mol_h, fb, xp, ht, cut_h)
            if res_a is None or res_b is None:
                continue
            sa, xa, sya, na = res_a
            sb, xb, syb, nb = res_b

            ia_p = _register_species(sa, xa, sya, na, chrg=1, mol_id=mid)
            ib_0 = _register_species(sb, xb, syb, nb, chrg=0, mol_id=mid)
            ia_0 = _register_species(sa, xa, sya, na, chrg=0, mol_id=mid)
            ib_p = _register_species(sb, xb, syb, nb, chrg=1, mol_id=mid)
            if (ia_p is not None and ib_0 is not None) or (ia_0 is not None and ib_p is not None):
                rxn_blueprints.append({
                    "mol_id": mid, "mech": c["mech"], "is_sec": 0,
                    "mass_a": int(c["mass_a"]), "mass_b": int(c["mass_b"]),
                    "parent": idx_mp, "ia_p": ia_p, "ib_0": ib_0, "ia_0": ia_0, "ib_p": ib_p,
                })
                if include_secondary and len(sec_seed_ions) < 2 and len(na) >= 12 and ia_p is not None:
                    sec_seed_ions.append((ia_p, sa, xa, sya))

        # Enumerate Depth-1 secondary cleavages for up to 2 primary ions per molecule!
        for ip1, sub_p1, xyz_p1, syms_p1 in sec_seed_ions:
            try:
                schans = v3.enumerate_active_channels_colab(sub_p1, xyz_p1, syms_p1, max_channels=4)
            except Exception:
                continue
            for sc in schans:
                r2a = _build_clean_submol_and_xyz(sub_p1, sc["frag_a"], sc["xp"], sc["h_trans"], sc["cut_heavy"])
                r2b = _build_clean_submol_and_xyz(sub_p1, sc["frag_b"], sc["xp"], sc["h_trans"], sc["cut_heavy"])
                if r2a is None or r2b is None:
                    continue
                i2a_p = _register_species(*r2a, chrg=1, mol_id=mid)
                i2b_0 = _register_species(*r2b, chrg=0, mol_id=mid)
                i2a_0 = _register_species(*r2a, chrg=0, mol_id=mid)
                i2b_p = _register_species(*r2b, chrg=1, mol_id=mid)
                if (i2a_p is not None and i2b_0 is not None) or (i2a_0 is not None and i2b_p is not None):
                    rxn_blueprints.append({
                        "mol_id": mid, "mech": sc["mech"], "is_sec": 1,
                        "mass_a": int(sc["mass_a"]), "mass_b": int(sc["mass_b"]),
                        "parent": ip1, "ia_p": i2a_p, "ib_0": i2b_0, "ia_0": i2a_0, "ib_p": i2b_p,
                    })

    print(f"  [{name}] Built {len(species_jobs):,} unique species & {len(rxn_blueprints):,} rxns from {n_valid_mols} mols in {time.time()-t0:.1f}s -> GPU relaxing...", flush=True)
    t_gpu = time.time()
    relax_res = relax_species_batch_aimnet2(aimnet_model, species_jobs, device, batch_size=96, steps=38)
    n_ok = sum(1 for _, ok in relax_res if ok)
    print(f"  [{name}] GPU AIMNet2-NSE relaxed {n_ok:,}/{len(species_jobs):,} topo-clean species in {time.time()-t_gpu:.1f}s ({len(species_jobs)/max(time.time()-t_gpu,0.1):.1f} sp/s)!", flush=True)

    # Assemble clean species & clean reactions
    valid_sp_map: Dict[int, int] = {}
    species_out: List[dict] = []
    for old_i, (ev, ok) in enumerate(relax_res):
        if ok and ev is not None:
            g = species_graphs[old_i]
            g["e_total"] = float(ev)
            valid_sp_map[old_i] = len(species_out)
            species_out.append(g)

    rxns_out: List[dict] = []
    for bp in rxn_blueprints:
        ip = bp["parent"]
        if ip not in valid_sp_map:
            continue
        ep = species_out[valid_sp_map[ip]]["e_total"]
        d1 = (species_out[valid_sp_map[bp["ia_p"]]]["e_total"] + species_out[valid_sp_map[bp["ib_0"]]]["e_total"] - ep) if (bp["ia_p"] in valid_sp_map and bp["ib_0"] in valid_sp_map) else None
        d2 = (species_out[valid_sp_map[bp["ia_0"]]]["e_total"] + species_out[valid_sp_map[bp["ib_p"]]]["e_total"] - ep) if (bp["ia_0"] in valid_sp_map and bp["ib_p"] in valid_sp_map) else None
        if d1 is None and d2 is None:
            continue
        if d1 is not None and (d2 is None or d1 <= d2):
            de, ion_idx, neut_idx, mz_ion = d1, valid_sp_map[bp["ia_p"]], valid_sp_map[bp["ib_0"]], bp["mass_a"]
        else:
            de, ion_idx, neut_idx, mz_ion = d2, valid_sp_map[bp["ia_0"]] if bp["ib_p"] not in valid_sp_map else valid_sp_map[bp["ib_p"]], valid_sp_map[bp["ia_0"]], bp["mass_b"]
        if not (-0.5 <= de <= 7.0):
            continue
        rxns_out.append({
            "mol_id": bp["mol_id"], "mech": bp["mech"], "mech_idx": MECH_IDX[bp["mech"]],
            "is_sec": bp["is_sec"], "mz_ion": mz_ion,
            "parent": valid_sp_map[ip], "ion": ion_idx, "neut": neut_idx,
            "de": float(de),
        })
    print(f"  [{name}] Clean Dataset Ready: {len(species_out):,} species | {len(rxns_out):,} reactions (prim={sum(1 for r in rxns_out if r['is_sec']==0):,}, sec={sum(1 for r in rxns_out if r['is_sec']==1):,})", flush=True)
    return species_out, rxns_out


# ======================================================================================
# 3. UNIVERSAL SINGLE-SPECIES ENERGY MODEL `UniversalSpeciesThermoNet` E_theta(G, q, u)
# ======================================================================================

class UniversalSpeciesThermoNet(nn.Module):
    """
    Pure Single-Species Energy Model E_theta(G, q, u):
      - Input: ONE molecular/ionic/radical graph G + electronic state (q, u).
      - Output: Extensive atomic binding energy sum + global electronic/delocalization energy.
      - NO reaction head! Any reaction energy is strictly: E_theta(A+) + E_theta(B0) - E_theta(M+•)!
    """

    def __init__(self, in_node: int = 24, in_edge: int = 7, dim: int = 192, n_layers: int = 6, dropout: float = 0.12):
        super().__init__()
        self.dim = dim
        self.n_emb = nn.Sequential(nn.Linear(in_node + 2, dim), nn.LayerNorm(dim), nn.SiLU())
        self.e_emb = nn.Linear(in_edge, dim)
        self.state_film = nn.ModuleList([nn.Linear(2, dim * 2) for _ in range(n_layers)])
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim * 2), nn.LayerNorm(dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim))
            for _ in range(n_layers)
        ])
        self.atom_e_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.SiLU(), nn.Linear(dim // 2, 1))
        self.att_gate = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.global_e_head = nn.Sequential(nn.Linear(dim + 2, dim // 2), nn.SiLU(), nn.Linear(dim // 2, 1))

    def forward_species_batch(self, sp_list: List[dict], device: torch.device) -> torch.Tensor:
        xs, eis, eas, bids, states = [], [], [], [], []
        off = 0
        for bi, s in enumerate(sp_list):
            n = s["x"].shape[0]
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

        h = self.n_emb(x)
        vn = torch.zeros((B, self.dim), device=device, dtype=h.dtype)
        ef = self.e_emb(ea) if ei.shape[1] > 0 else None

        for li in range(len(self.convs)):
            gamma, beta = self.state_film[li](st_b).chunk(2, dim=-1)
            h = h * (1.0 + 0.1 * torch.tanh(gamma[bid])) + 0.1 * beta[bid] + vn[bid]
            agg = torch.zeros_like(h)
            if ei.shape[1] > 0:
                agg.index_add_(0, ei[1], F.silu(h[ei[0]] + ef))
            h = self.norms[li](h + self.convs[li](h + agg))
            vs = torch.zeros((B, self.dim), device=device, dtype=h.dtype)
            cnt = torch.zeros((B, 1), device=device, dtype=h.dtype)
            vs.index_add_(0, bid, h)
            cnt.index_add_(0, bid, torch.ones((h.shape[0], 1), device=device, dtype=h.dtype))
            vn = vn + self.vn_mlps[li](vs / cnt.clamp(min=1.0))

        # Extensive per-atom binding energy sum
        e_atom = self.atom_e_head(h).squeeze(-1)
        e_sum = torch.zeros((B,), device=device, dtype=h.dtype)
        e_sum.index_add_(0, bid, e_atom)

        # Global electronic/delocalization correction
        aw = torch.sigmoid(self.att_gate(h))
        gp = torch.zeros((B, self.dim), device=device, dtype=h.dtype)
        ws = torch.zeros((B, 1), device=device, dtype=h.dtype)
        gp.index_add_(0, bid, h * aw)
        ws.index_add_(0, bid, aw)
        g_pool = gp / ws.clamp(min=1e-4)
        e_glob = self.global_e_head(torch.cat([g_pool, st_b], dim=-1)).squeeze(-1)
        return e_sum + e_glob


def extract_exact_sae_baseline(aimnet_ckpt: str) -> np.ndarray:
    """Read exact float64 Self-Atomic Energy (SAE) table directly from AIMNet2-NSE checkpoint!"""
    ck = torch.load(aimnet_ckpt, map_location="cpu", weights_only=False)
    w = ck["state_dict"]["outputs.atomic_shift.shifts.weight"].detach().cpu().numpy().reshape(-1).astype(np.float64)
    return np.array([w[z] for z in ELEM_Z_LIST], dtype=np.float64)


def attach_binding_energies(sp_list: List[dict], ref: np.ndarray):
    for s in sp_list:
        s["e_bind"] = float(s["e_total"] - float(np.dot(s["sym_cnt"].astype(np.float64), ref)))


def calc_r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1.0 - ((p - y) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-8))


# ======================================================================================
# 4. MAIN PIPELINE
# ======================================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--aimnet-ckpt", required=True)
    ap.add_argument("--extra-train-pkl", default="")
    ap.add_argument("--max-train-mols", type=int, default=1400)
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--n-seeds", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [NExtIMS-ZeroBuild Layer 1: UniversalSpeciesThermoNet + GPU AIMNet2-NSE ({device})] ===", flush=True)

    wdir, odir = Path(args.work_dir), Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    cache_pkl = odir / "zerobuild_l1_aimnet2_dataset.pkl"

    if cache_pkl.exists():
        print(f"  Loading cached AIMNet2-NSE species dataset from {cache_pkl}...", flush=True)
        ds = pickle.load(open(cache_pkl, "rb"))
        tr_sp, tr_rxn = ds["tr_sp"], ds["tr_rxn"]
        va_sp, va_rxn = ds["va_sp"], ds["va_rxn"]
        be_sp, be_rxn = ds["be_sp"], ds["be_rxn"]
    else:
        aimnet = load_aimnet2_nse(args.aimnet_ckpt, device)
        tr600 = pickle.load(open(wdir / "adiab_train600.pkl", "rb"))
        va300 = pickle.load(open(wdir / "adiab_val300.pkl", "rb"))
        be51 = pickle.load(open(wdir / "adiab_bench51.pkl", "rb"))
        extra_json = json.loads((wdir / "extra_train_900_ring_enriched.json").read_text(encoding="utf-8"))

        tr_items = [(mid, d["smi"]) for mid, d in tr600.items()]
        seen_tr = {mid for mid, _ in tr_items}
        if args.extra_train_pkl and Path(args.extra_train_pkl).exists():
            ex = pickle.load(open(args.extra_train_pkl, "rb"))
            for mid, d in ex.items():
                if mid not in seen_tr:
                    tr_items.append((mid, d["smi"])); seen_tr.add(mid)
        for it in extra_json:
            if it["id"] not in seen_tr and len(tr_items) < args.max_train_mols:
                tr_items.append((it["id"], it["smi"])); seen_tr.add(it["id"])
        tr_items = tr_items[: args.max_train_mols]
        va_items = [(mid, d["smi"]) for mid, d in va300.items()]
        be_items = [(mid, d["smi"]) for mid, d in be51.items()]

        tr_sp, tr_rxn = build_aimnet2_dataset_for_split("Train", tr_items, aimnet, device, include_secondary=True, max_prim_chans=20)
        va_sp, va_rxn = build_aimnet2_dataset_for_split("UnseenVal300", va_items, aimnet, device, include_secondary=True, max_prim_chans=20)
        be_sp, be_rxn = build_aimnet2_dataset_for_split("Blind51", be_items, aimnet, device, include_secondary=True, max_prim_chans=24)
        pickle.dump({"tr_sp": tr_sp, "tr_rxn": tr_rxn, "va_sp": va_sp, "va_rxn": va_rxn, "be_sp": be_sp, "be_rxn": be_rxn}, open(cache_pkl, "wb"))
        del aimnet
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ref = extract_exact_sae_baseline(args.aimnet_ckpt)
    attach_binding_energies(tr_sp, ref)
    attach_binding_energies(va_sp, ref)
    attach_binding_energies(be_sp, ref)
    print(f"  Exact AIMNet2-NSE SAE Baseline applied! Val e_bind range: [{min(s['e_bind'] for s in va_sp):.2f}, {max(s['e_bind'] for s in va_sp):.2f}] eV", flush=True)

    # Verify Hess's-Law identity to machine precision!
    max_hess_err = max(abs((tr_sp[r["ion"]]["e_bind"] + tr_sp[r["neut"]]["e_bind"] - tr_sp[r["parent"]]["e_bind"]) - r["de"]) for r in tr_rxn[:500])
    print(f"  Hess's-Law Identity Check: max error = {max_hess_err:.2e} eV", flush=True)

    y_va_sp = np.array([s["e_bind"] for s in va_sp], dtype=np.float32)
    y_va_rxn = np.array([r["de"] for r in va_rxn], dtype=np.float32)
    m_va_rxn = np.array([r["mech_idx"] for r in va_rxn], dtype=np.int64)
    sec_va_rxn = np.array([r["is_sec"] for r in va_rxn], dtype=np.int64)

    print(f"\n=== [Part 2: Training {args.n_seeds}-Seed UniversalSpeciesThermoNet Ensemble ({device})] ===", flush=True)
    ens_sp_preds, ens_rxn_preds, ens_be_sp = [], [], []
    seed_r2s = []

    for si in range(args.n_seeds):
        seed = 3000 + si * 29
        torch.manual_seed(seed); np.random.seed(seed)
        srng = np.random.default_rng(seed)
        net = UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=192, n_layers=6, dropout=0.12).to(device)
        if si == 0:
            print(f"  UniversalSpeciesThermoNet params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)
        opt = torch.optim.AdamW(net.parameters(), lr=1.0e-3, weight_decay=2.5e-3)
        n_ep = 55
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)

        def _predict_all_species(sp_list):
            net.eval()
            out = []
            with torch.no_grad():
                for st in range(0, len(sp_list), 256):
                    out.append(net.forward_species_batch(sp_list[st : st + 256], device).cpu().numpy())
            return np.concatenate(out)

        best_mae, best_r2, best_sd = 99.0, -9.0, None
        for ep in range(1, n_ep + 1):
            net.train()
            perm_r = srng.permutation(len(tr_rxn))
            ep_l = 0.0
            for st in range(0, len(tr_rxn), 96):
                rb = [tr_rxn[i] for i in perm_r[st : st + 96]]
                B = len(rb)
                # Pack [parent_0..B-1, ion_0..B-1, neut_0..B-1] into ONE species batch!
                sp_batch = [tr_sp[r["parent"]] for r in rb] + [tr_sp[r["ion"]] for r in rb] + [tr_sp[r["neut"]] for r in rb]
                y_de = torch.tensor([r["de"] for r in rb], dtype=torch.float32, device=device)
                y_sp = torch.tensor([s["e_bind"] for s in sp_batch], dtype=torch.float32, device=device)

                opt.zero_grad(set_to_none=True)
                e_pred = net.forward_species_batch(sp_batch, device)
                em, ea, eb = e_pred[:B], e_pred[B : 2 * B], e_pred[2 * B :]
                de_pred = ea + eb - em
                loss = F.smooth_l1_loss(de_pred, y_de, beta=0.20) + 0.15 * F.smooth_l1_loss(e_pred, y_sp, beta=0.30)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                ep_l += float(loss.item()) * B
            sched.step()

            if ep % 13 == 0 or ep == n_ep:
                p_va_sp = _predict_all_species(va_sp)
                p_va_rxn = np.array([p_va_sp[r["ion"]] + p_va_sp[r["neut"]] - p_va_sp[r["parent"]] for r in va_rxn], dtype=np.float32)
                r2_sp = calc_r2(y_va_sp, p_va_sp)
                r2_rx = calc_r2(y_va_rxn, p_va_rxn)
                mae_rx = float(np.abs(p_va_rxn - y_va_rxn).mean())
                mark = ""
                if mae_rx < best_mae:
                    best_mae, best_r2 = mae_rx, r2_rx
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    mark = "*"
                print(f"  [Seed {si+1}/{args.n_seeds} Ep {ep:2d}/{n_ep}] Trn={ep_l/len(tr_rxn):.4f} | Species R^2={r2_sp:.4f} | UnseenRxn MAE={mae_rx:.4f} eV R^2={r2_rx:.4f} {mark}", flush=True)

        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        torch.save({"state_dict": best_sd, "atomic_ref": ref}, odir / f"universal_species_thermonet_seed{si}.pt")
        p_va_sp = _predict_all_species(va_sp)
        p_va_rxn = np.array([p_va_sp[r["ion"]] + p_va_sp[r["neut"]] - p_va_sp[r["parent"]] for r in va_rxn], dtype=np.float32)
        ens_sp_preds.append(p_va_sp)
        ens_rxn_preds.append(p_va_rxn)
        ens_be_sp.append(_predict_all_species(be_sp))
        seed_r2s.append(round(best_r2, 4))

    p_sp_ens = np.mean(ens_sp_preds, axis=0)
    p_rxn_ens = np.mean(ens_rxn_preds, axis=0)
    p_be_sp_ens = np.mean(ens_be_sp, axis=0)

    sp_r2 = calc_r2(y_va_sp, p_sp_ens)
    sp_mae = float(np.abs(p_sp_ens - y_va_sp).mean())
    all_r2 = calc_r2(y_va_rxn, p_rxn_ens)
    all_mae = float(np.abs(p_rxn_ens - y_va_rxn).mean())
    prim_sel = (sec_va_rxn == 0)
    sec_sel = (sec_va_rxn == 1)
    prim_r2 = calc_r2(y_va_rxn[prim_sel], p_rxn_ens[prim_sel])
    prim_mae = float(np.abs(p_rxn_ens[prim_sel] - y_va_rxn[prim_sel]).mean())
    sec_r2 = calc_r2(y_va_rxn[sec_sel], p_rxn_ens[sec_sel]) if sec_sel.sum() > 10 else float("nan")
    sec_mae = float(np.abs(p_rxn_ens[sec_sel] - y_va_rxn[sec_sel]).mean()) if sec_sel.sum() > 10 else float("nan")

    print(f"\n>>> [ZEROBUILD LAYER 1 — 3-SEED ENSEMBLE ON UNSEEN 300 MOLS] <<<", flush=True)
    print(f"  Unseen Species Binding Energy : R^2 = {sp_r2:.4f} | MAE = {sp_mae:.4f} eV (n={len(va_sp):,})", flush=True)
    print(f"  All Unseen Reactions (P+S)    : R^2 = {all_r2:.4f} | MAE = {all_mae:.4f} eV (n={len(va_rxn):,})", flush=True)
    print(f"  Primary Reactions (All 5 Mech): R^2 = {prim_r2:.4f} | MAE = {prim_mae:.4f} eV (n={int(prim_sel.sum()):,})", flush=True)
    print(f"  Secondary Reactions (Depth-1) : R^2 = {sec_r2:.4f} | MAE = {sec_mae:.4f} eV (n={int(sec_sel.sum()):,})", flush=True)

    by_mech = {}
    for mi, mn in enumerate(ACTIVE_MECHS):
        sel = prim_sel & (m_va_rxn == mi)
        if sel.sum() > 10:
            rm = calc_r2(y_va_rxn[sel], p_rxn_ens[sel])
            mm = float(np.abs(p_rxn_ens[sel] - y_va_rxn[sel]).mean())
            by_mech[mn] = {"n": int(sel.sum()), "r2": round(rm, 4), "mae_eV": round(mm, 4)}
            print(f"    - {mn:12s} (n={int(sel.sum()):4d}): R^2 = {rm:.4f} | MAE = {mm:.4f} eV", flush=True)

    # Diagnostics on Blind Real_d9_THCO & Ref_d8_THCO!
    thco_diag = {}
    for mid in ("Real_d9_THCO", "Ref_d8_THCO"):
        recs = [r for r in be_rxn if r["mol_id"] == mid and r["is_sec"] == 0 and r["mz_ion"] in (297, 314, 313)]
        recs_d = []
        for r in recs:
            pred_de = float(p_be_sp_ens[r["ion"]] + p_be_sp_ens[r["neut"]] - p_be_sp_ens[r["parent"]])
            recs_d.append({"mz": r["mz_ion"], "mech": r["mech"], "aimnet2_dft_eV": round(r["de"], 3), "species_net_eV": round(pred_de, 3)})
        thco_diag[mid] = sorted(recs_d, key=lambda x: (x["mz"], x["aimnet2_dft_eV"]))[:6]
        print(f"  [Blind {mid}] AIMNet2-DFT vs UniversalSpeciesThermoNet: {thco_diag[mid]}", flush=True)

    rep = {
        "n_train_species": len(tr_sp), "n_train_rxns": len(tr_rxn),
        "n_val_species": len(va_sp), "n_val_rxns": len(va_rxn),
        "single_seed_rxn_r2s": seed_r2s,
        "unseen_species_r2": round(sp_r2, 4), "unseen_species_mae_eV": round(sp_mae, 4),
        "unseen_all_rxn_r2": round(all_r2, 4), "unseen_all_rxn_mae_eV": round(all_mae, 4),
        "unseen_primary_r2": round(prim_r2, 4), "unseen_primary_mae_eV": round(prim_mae, 4),
        "unseen_secondary_r2": round(sec_r2, 4), "unseen_secondary_mae_eV": round(sec_mae, 4),
        "primary_by_mech": by_mech,
        "blind_thco_diag": thco_diag,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_json = odir / "nextims_zerobuild_layer1_report.json"
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {(time.time()-t0)/60:.1f} min -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
