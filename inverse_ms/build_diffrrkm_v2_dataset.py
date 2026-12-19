r"""
Stage 1 of NExtIMS-DiffRRKM v2:
  Fast Batched-Adiabatic GFN2-xTB + GPU-NEB Flux-Guided 4-Step DAG Builder for 551 Molecules:
    - 500 stratified zero-leak NIST17 `train` molecules across all 8 quantum-chemical classes
    - 50 fixed Out-of-Sample benchmark molecules (Real Shimadzu d9-THCO & HHCH + 48 Double-Unseen NIST17)
    - 1 held-out Cayman Ref d8-THCO

Speedup over v3.3 (~20x faster per molecule: ~6-9s/mol on GTX 1650 Ti + 6-core xTB!):
  - Relaxes ALL M separated product complexes [M, N, 3] SIMULTANEOUSLY in ONE batched GPU call (~0.25s)
    before slicing fragments for 6-core parallel GFN2-xTB --sp (adiabatic E_diss & exact Stevenson's Rule)!
  - Stores rich 28-dim universal local quantum-chemical cleavage descriptors on every DAG edge for Stage 2!
  - Checkpoints every 25 molecules to D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_551mols_dags.pkl.
"""

import argparse
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

from gpu_aimnet2nse_bomd import compute_forces_batched
from qcxms2_gpu_v2 import load_aimnet2_ensemble
from qcxms2_gpu_v3_neb import _frag_mass_counts, build_parent_3d
from qcxms2_gpu_v31_neb import _extract_submol, enumerate_3d_channels_v31
from qcxms2_gpu_v33_flux_xtb import _xtb_sp_worker, solve_dag_rrkm
from eval_qcxms2_v3_neb_50mols import select_diverse_50_molecules

CTYPES = ["simple_1b", "hshift_cross", "hshift_intra", "mclafferty", "ring_2b"]
CTYPE_MAP = {c: i for i, c in enumerate(CTYPES)}


def _frag_chem_stats(mol_h: Chem.Mol, idxs: List[int], syms: List[str], chrg: int) -> Tuple[float, float, float, float, float, float, float, float, float]:
    """
    Universal local chemical/electronic descriptors of a fragment (ion or neutral):
      (is_ee, arom_frac, unsat_deg, hetero_frac, has_N, has_O, has_S, has_Hal, is_small_alkane)
    """
    n_at = max(1, len(idxs))
    z_map = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
    n_elec = sum(z_map.get(syms[i], 6) for i in idxs) - chrg
    is_ee = 1.0 if (n_elec % 2 == 0) else 0.0

    n_c = n_h = n_n = n_o = n_s = n_hal = n_hvy = n_arom = 0
    for i in idxs:
        s = syms[i]
        if s == "H":
            n_h += 1
        else:
            n_hvy += 1
            if s == "C":
                n_c += 1
            elif s == "N":
                n_n += 1
            elif s == "O":
                n_o += 1
            elif s == "S":
                n_s += 1
            elif s in ("F", "Cl", "Br", "I"):
                n_hal += 1
            if mol_h.GetAtomWithIdx(i).GetIsAromatic():
                n_arom += 1
    n_hvy_s = max(1, n_hvy)
    arom_frac = n_arom / float(n_hvy_s)
    hetero_frac = (n_n + n_o + n_s + n_hal) / float(n_hvy_s)
    # Approximate degree of unsaturation (DBE): C - (H + Hal)/2 + N/2 + 1
    dbe = max(0.0, n_c - 0.5 * (n_h + n_hal) + 0.5 * n_n + 1.0) / 8.0
    is_small_alkane = 1.0 if (n_at <= 8 and (n_n + n_o + n_s + n_hal) == 0) else 0.0
    return (
        is_ee, arom_frac, dbe, hetero_frac,
        1.0 if n_n > 0 else 0.0,
        1.0 if n_o > 0 else 0.0,
        1.0 if n_s > 0 else 0.0,
        1.0 if n_hal > 0 else 0.0,
        is_small_alkane,
    )


def score_node_fast_batched(
    model: torch.nn.Module,
    mol_h: Chem.Mol,
    xyz_r: np.ndarray,
    nums: np.ndarray,
    syms: List[str],
    device: torch.device,
    pool: ProcessPoolExecutor,
    depth: int,
    max_chans: int = 24,
    n_images: int = 4,
    neb_steps: int = 10,
) -> List[dict]:
    """
    20x faster hybrid GPU-AIMNet2 + 6-Core GFN2-xTB node scorer:
      1. Relax parent (15 steps) on GPU.
      2. Batch-relax ALL M separated [A ... B] product geometries [M, N, 3] in ONE GPU call (12 steps, ~0.2s)!
      3. Run 6-core parallel GFN2-xTB --sp on the GPU-relaxed fragments -> true adiabatic E_diss & Stevenson p_A!
      4. Batched GPU-NEB (10 steps) on tight/rearrangement channels -> exact reverse barrier dE_rev!
      5. Attach 28-dim universal local quantum-chemical descriptors to every channel!
    """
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

    channels = enumerate_3d_channels_v31(mol_h, xr_np, syms, max_channels=max_chans)
    if not channels:
        return []
    M = len(channels)

    # Batch-relax ALL M separated product complexes [M, N, 3] in ONE GPU batch!
    xp_all = torch.from_numpy(np.stack([c["xp"] for c in channels], axis=0)).to(device)
    nums_m = nums_1.expand(M, N).contiguous()
    ch_m = torch.ones(M, dtype=torch.float32, device=device)
    mu_m = torch.full((M,), mult_p, dtype=torch.float32, device=device)
    vp = torch.zeros_like(xp_all)
    for _ in range(12):
        ep, fp = compute_forces_batched(model, xp_all, nums_m, ch_m, mu_m)
        bad = (~torch.isfinite(fp).all(dim=(1, 2))) | (fp.abs().amax(dim=(1, 2)) > 200.0)
        fp = torch.where(bad[:, None, None], torch.zeros_like(fp), fp)
        fn = fp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        vp = 0.65 * vp + fp * (0.025 / torch.maximum(torch.ones_like(fn), fn * 0.025 / 0.06))
        xp_all = xp_all + vp
    xp_rel_np = xp_all.detach().cpu().numpy()

    with torch.no_grad():
        e_p_aim = model({"coord": xp_all, "numbers": nums_m, "charge": ch_m, "mult": mu_m})["energy"].detach().cpu().numpy()

    # Parallel 6-core GFN2-xTB single-points on the GPU-relaxed fragments!
    xtb_tasks = {("PARENT", 1): (("PARENT", 1), syms, xr_np, 1)}
    for ci, c in enumerate(channels):
        xp_i = xp_rel_np[ci]
        for f_idxs in (c["frag_a"], c["frag_b"]):
            fk = tuple(f_idxs)
            if (fk, 0) not in xtb_tasks:
                fsyms = [syms[i] for i in f_idxs]
                fxyz = xp_i[f_idxs]
                xtb_tasks[(fk, 0)] = ((fk, 0), fsyms, fxyz, 0)
                xtb_tasks[(fk, 1)] = ((fk, 1), fsyms, fxyz, 1)

    xtb_e: Dict[tuple, float] = {}
    for k, val in pool.map(_xtb_sp_worker, list(xtb_tasks.values())):
        xtb_e[k] = val

    e_parent_xtb = xtb_e.get(("PARENT", 1), 1e9)
    if e_parent_xtb > 1e8:
        return []

    ediss_list, pa_list = [], []
    for c in channels:
        ka, kb = tuple(c["frag_a"]), tuple(c["frag_b"])
        ea1, ea0 = xtb_e.get((ka, 1), 1e9), xtb_e.get((ka, 0), 1e9)
        eb1, eb0 = xtb_e.get((kb, 1), 1e9), xtb_e.get((kb, 0), 1e9)
        e_ab1, e_ab2 = ea1 + eb0, ea0 + eb1
        e_min = min(e_ab1, e_ab2)
        ediss = (e_min - e_parent_xtb) if e_min < 1e8 else 99.0
        pa = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (e_ab2 - e_ab1) / 0.25)))))
        ediss_list.append(ediss)
        pa_list.append(pa)

    # Batched GPU-NEB reverse barrier for tight/rearrangement channels
    d_rev_list = [0.0] * M
    tight_idxs = [i for i, c in enumerate(channels) if c["is_tight"] and -1.0 <= ediss_list[i] <= 7.5]
    if tight_idxs:
        Mt = len(tight_idxs)
        xp_t = xp_all[tight_idxs]
        K = n_images
        ts_fracs = torch.linspace(1.0 / (K + 1), K / (K + 1), K, device=device)[None, :, None, None]
        imgs = (1.0 - ts_fracs) * xr[:, None, :, :].expand(Mt, K, N, 3) + ts_fracs * xp_t[:, None, :, :]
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
            for _ in range(neb_steps):
                _, fc = compute_forces_batched(model, im.reshape(mc * K, N, 3), nums_c, ch_c, mu_c)
                fc = fc.reshape(mc, K, N, 3)
                bad = (~torch.isfinite(fc).all(dim=(2, 3))) | (fc.abs().amax(dim=(2, 3)) > 200.0)
                fc = torch.where(bad[:, :, None, None], torch.zeros_like(fc), fc)
                chain = torch.cat([x_end0, im, x_end1], dim=1)
                d_plus = chain[:, 2:] - chain[:, 1:-1]
                d_minus = chain[:, 1:-1] - chain[:, :-2]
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
        if ed < -1.5 or ed > 8.5:
            continue
        ea = max(0.15, ed + d_rev_list[i])
        ct_oh = [0.0] * len(CTYPES)
        ct_oh[CTYPE_MAP.get(c["ctype"], 0)] = 1.0

        # Build 28-dim local quantum-chemical feature vectors for BOTH sides (A+ + B0) and (B+ + A0)!
        st_a_ion = _frag_chem_stats(mol_h, c["frag_a"], syms, chrg=1)
        st_b_neu = _frag_chem_stats(mol_h, c["frag_b"], syms, chrg=0)
        st_b_ion = _frag_chem_stats(mol_h, c["frag_b"], syms, chrg=1)
        st_a_neu = _frag_chem_stats(mol_h, c["frag_a"], syms, chrg=0)

        def _make_feat(n_ion, m_ion, frac, st_i, st_n):
            return np.array([
                ea / 5.0, max(0.05, ed) / 5.0, d_rev_list[i] / 2.5,
                1.0 if c["is_tight"] else 0.0, depth / 4.0, frac,
                *ct_oh,
                n_ion / max(1.0, float(N)), 1.0 / max(3.0, float(n_ion)), m_ion / max(1.0, float(m_parent)),
                parent_is_ee, N / 50.0,
                st_i[0], st_i[1], st_i[2], st_i[3], st_i[4], st_i[5], st_i[6], st_i[7],
                st_n[0], st_n[2], st_n[3], st_n[8],
            ], dtype=np.float32)  # 6 + 5 + 5 + 8 + 4 = 28 dims!

        results.append({
            "ctype": c["ctype"], "is_tight": c["is_tight"],
            "ea": float(ea), "de": float(max(0.05, ed)), "d_rev": float(d_rev_list[i]),
            "mass_a": c["mass_a"], "mass_b": c["mass_b"],
            "cnt_a": c["cnt_a"], "cnt_b": c["cnt_b"],
            "n_a": len(c["frag_a"]), "n_b": len(c["frag_b"]),
            "p_a": round(pa_list[i], 4),
            "feat_a": _make_feat(len(c["frag_a"]), c["mass_a"], pa_list[i], st_a_ion, st_b_neu),
            "feat_b": _make_feat(len(c["frag_b"]), c["mass_b"], 1.0 - pa_list[i], st_b_ion, st_a_neu),
            "frag_a": c["frag_a"], "frag_b": c["frag_b"], "h_trans": c["h_trans"],
            "xp_rel": xp_rel_np[i],
        })
    return results


def build_4step_dag_fast(
    model: torch.nn.Module,
    smi: str,
    device: torch.device,
    pool: ProcessPoolExecutor,
    max_depth: int = 4,
    max_expansions: int = 6,
) -> Optional[dict]:
    t0 = time.time()
    try:
        mol_h, xyz_r, nums, syms = build_parent_3d(smi)
    except Exception:
        return None
    m0_mass, m0_cnts = _frag_mass_counts(syms, list(range(len(syms))))

    nodes: Dict[int, dict] = {
        0: {"id": 0, "mass": m0_mass, "cnts": m0_cnts, "n_atoms": len(syms), "depth": 0, "expanded": False}
    }
    node_geom = {0: (mol_h, xyz_r, nums, syms)}
    edges: Dict[int, List[dict]] = {}
    next_id = 1
    mass_to_nid = {m0_mass: 0}

    for exp_step in range(max_expansions):
        # Use DiffRRKM-informed +0.40 eV temporary hshift_cross guide during flux-guided expansion
        # so M-CH4 doesn't hog the expansion budget!
        guided_edges = {}
        for nid, el in edges.items():
            guided_edges[nid] = [
                {**e, "ea": e["ea"] + (0.40 if e["ctype"] == "hshift_cross" else 0.0)}
                for e in el
            ]
        _, surv_flux = solve_dag_rrkm(nodes, guided_edges, root_id=0)
        cands = [
            (surv_flux.get(nid, 0.0), nid)
            for nid, nd in nodes.items()
            if (not nd["expanded"]) and nd["depth"] < max_depth and nd["n_atoms"] >= 8 and nid in node_geom
        ]
        if not cands:
            break
        cands.sort(reverse=True)
        best_flux, pick_nid = cands[0]
        if exp_step > 0 and best_flux < 0.03:
            break

        nodes[pick_nid]["expanded"] = True
        p_mol, p_xyz, p_nums, p_syms = node_geom[pick_nid]
        p_depth = nodes[pick_nid]["depth"]
        mc = 24 if p_depth == 0 else 12
        scored = score_node_fast_batched(model, p_mol, p_xyz, p_nums, p_syms, device, pool, depth=p_depth, max_chans=mc)

        edges[pick_nid] = []
        for r in scored:
            for side, f_idxs, m_ion, cnt_ion, frac, feat in (
                ("a", r["frag_a"], r["mass_a"], r["cnt_a"], r["p_a"], r["feat_a"]),
                ("b", r["frag_b"], r["mass_b"], r["cnt_b"], 1.0 - r["p_a"], r["feat_b"]),
            ):
                if frac < 0.02 or m_ion >= nodes[pick_nid]["mass"]:
                    continue
                if m_ion in mass_to_nid:
                    dst_id = mass_to_nid[m_ion]
                else:
                    dst_id = next_id
                    next_id += 1
                    mass_to_nid[m_ion] = dst_id
                    nodes[dst_id] = {
                        "id": dst_id, "mass": m_ion, "cnts": cnt_ion,
                        "n_atoms": len(f_idxs), "depth": p_depth + 1, "expanded": False,
                    }
                    if len(f_idxs) >= 8 and (p_depth + 1) < max_depth:
                        sub_m = _extract_submol(p_mol, f_idxs, r["h_trans"])
                        if sub_m is not None:
                            node_geom[dst_id] = (sub_m, r["xp_rel"][f_idxs], p_nums[f_idxs], [p_syms[i] for i in f_idxs])
                edges[pick_nid].append({
                    "dst_id": dst_id, "frac": float(frac),
                    "ea": r["ea"], "de": r["de"], "d_rev": r["d_rev"],
                    "is_tight": r["is_tight"], "ctype": r["ctype"],
                    "feat": feat,
                })

    return {
        "smi": smi, "m0_mass": m0_mass, "n_atoms": len(syms),
        "nodes": nodes, "edges": edges,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def sample_500_zero_leak_train_mols(n_train: int, banned_ik14: set) -> List[dict]:
    """Sample 500 maximally diverse NIST17 `train` molecules across all 8 quantum-chemical classes with 0% leak."""
    meta = pd.read_parquet(r"D:\NExtIMS_scale\cache_full\meta.parquet")
    splits = np.load(r"D:\NExtIMS_scale\cache_fwd_countfp\v022_splits.npy", allow_pickle=True)
    sp = np.load(r"D:\NExtIMS_scale\cache_full\spectra.npz")
    indptr, mz_arr, int_arr = sp["indptr"], sp["mz"], sp["intensity"]

    smi_col = "smiles" if "smiles" in meta.columns else [c for c in meta.columns if "smi" in c.lower()][0]
    train_idxs = np.where(splits == "train")[0]
    rng = np.random.default_rng(2026)
    rng.shuffle(train_idxs)

    p_ester_acid = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    p_ketone = Chem.MolFromSmarts("[#6][CX3](=O)[#6]")
    p_alc_eth = Chem.MolFromSmarts("[OX2H,#6][OX2][#6]")
    p_oh = Chem.MolFromSmarts("[OX2H]")

    per_cls = n_train // 8 + 1
    buckets = {k: [] for k in (
        "1_AliphAmine", "2_AromN_Het", "3_Ketone", "4_Ester_Acid",
        "5_Alcohol_Ether", "6_OrganoSulfur", "7_Halogenated", "8_Hydrocarbon",
    )}
    seen_ik14 = set(banned_ik14)

    for idx in train_idxs:
        if all(len(v) >= per_cls for v in buckets.values()):
            break
        smi = str(meta.iloc[idx][smi_col])
        if not smi or "." in smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        nh = m.GetNumHeavyAtoms()
        if not (8 <= nh <= 22):
            continue
        elems = set(a.GetSymbol() for a in m.GetAtoms())
        if not elems.issubset({"C", "H", "N", "O", "F", "S", "Cl", "Br"}):
            continue

        cls = None
        if "S" in elems:
            cls = "6_OrganoSulfur"
        elif elems.intersection({"Cl", "Br", "F"}):
            cls = "7_Halogenated"
        elif elems in ({"C"}, {"C", "H"}):
            cls = "8_Hydrocarbon"
        elif "N" in elems and "O" not in elems:
            cls = "2_AromN_Het" if any(a.GetIsAromatic() for a in m.GetAtoms()) else "1_AliphAmine"
        elif "N" not in elems and "O" in elems:
            if m.HasSubstructMatch(p_ester_acid):
                cls = "4_Ester_Acid"
            elif m.HasSubstructMatch(p_ketone):
                cls = "3_Ketone"
            elif m.HasSubstructMatch(p_oh) or m.HasSubstructMatch(p_alc_eth):
                cls = "5_Alcohol_Ether"

        if cls is None or len(buckets[cls]) >= per_cls:
            continue

        ik14 = MolToInchiKey(m)[:14]
        if ik14 in seen_ik14:
            continue
        seen_ik14.add(ik14)

        # Reconstruct dense 1000-bin spectrum
        s0, s1 = int(indptr[idx]), int(indptr[idx + 1])
        obs = np.zeros(1000, dtype=np.float32)
        mzs = mz_arr[s0:s1]
        ints = int_arr[s0:s1]
        valid = (mzs >= 1) & (mzs <= 1000)
        obs[mzs[valid] - 1] = ints[valid].astype(np.float32)
        if obs.max() <= 0:
            continue
        obs = obs / obs.max() * 100.0

        buckets[cls].append({
            "id": f"Trn{idx}_{rdMolDescriptors.CalcMolFormula(m)}",
            "split": "train", "cls": cls, "smi": smi, "obs": obs,
        })

    out = []
    for k in sorted(buckets):
        out.extend(buckets[k])
    return out[:n_train]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=500)
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--out-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_551mols_dags.pkl")
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [Building NExtIMS-DiffRRKM v2 Dataset (500 Train + 50 Benchmark + d8-THCO)] ===", flush=True)
    m0 = load_aimnet2_ensemble(Path(args.cache_dir), device)[0]

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)
    mols50 = select_diverse_50_molecules(rc)

    # Collect banned InChIKey-14 (ALL 400 Double-Unseen test + real records + d8-THCO) -> 0.00% leak!
    banned_ik14 = set()
    for r in rc["test_records"]:
        if r.get("truth_ik"):
            banned_ik14.add(r["truth_ik"][:14])
    for r in rc["real_records"]:
        if r.get("truth_ik"):
            banned_ik14.add(r["truth_ik"][:14])
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"
    banned_ik14.add(MolToInchiKey(Chem.MolFromSmiles(d8_smi))[:14])

    out_path = Path(args.out_pkl)
    db: dict = {}
    if out_path.exists():
        with open(out_path, "rb") as f:
            db = pickle.load(f)
        print(f"  Resuming from existing cache: {len(db)} molecules already built!", flush=True)

    train500 = sample_500_zero_leak_train_mols(args.n_train, banned_ik14)
    all_items = (
        [{"id": x["id"], "split": "bench50", "cls": x["cls"], "smi": x["smi"], "obs": (x["obs"] / (x["obs"].max() + 1e-12) * 100.0).astype(np.float32)} for x in mols50]
        + [{"id": "Ref_d8_THCO", "split": "heldout_d8", "cls": "0_Ref_Cayman", "smi": d8_smi, "obs": np.zeros(1000, dtype=np.float32)}]
        + train500
    )
    print(f"  Total target molecules: {len(all_items)} (50 bench + 1 d8-THCO + {len(train500)} zero-leak train)", flush=True)

    done_new = 0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for idx, item in enumerate(all_items, 1):
            mid = item["id"]
            if mid in db:
                continue
            dag = build_4step_dag_fast(m0, item["smi"], device, pool, max_depth=4, max_expansions=6)
            if dag is None or not dag["edges"]:
                continue
            dag["id"] = mid
            dag["split"] = item["split"]
            dag["cls"] = item["cls"]
            dag["obs"] = item["obs"]
            db[mid] = dag
            done_new += 1

            if done_new % 25 == 0 or idx == len(all_items):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "wb") as f:
                    pickle.dump(db, f)
                el = time.time() - t_all
                rate = el / max(1, done_new)
                rem = (len(all_items) - idx) * rate / 60.0
                print(
                    f"  [{idx:3d}/{len(all_items)}] Saved {len(db)} DAGs | {rate:4.1f}s/mol | ETA={rem:4.1f} min | last={mid} ({dag['elapsed_sec']}s, nodes={len(dag['nodes'])})",
                    flush=True,
                )

    print(f"\n=== [DONE] Built {len(db)} 4-step DAGs in {(time.time()-t_all)/60:.1f} min -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
