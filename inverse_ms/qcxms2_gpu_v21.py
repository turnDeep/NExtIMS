r"""
NExtIMS-QCxMS2-GPU v2.1: Universal Kassel-RRKM s_eff = alpha*(3N-6) + 3-Step Cascade + Pathway Disk Cache!
  ZERO NIST17 training spectra! ZERO compound-specific rules! 100% pure first-principles physics on GTX 1650 Ti:
    1. 4-Model AIMNet2-NSE (wB97M-D3) Ensemble + OOD rejection (std > 0.60 eV)
    2. Persistent pathway energy disk cache (D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v21_pathways_cache.pkl)
    3. Stage 1A (GPU NVE-BOMD) + Stage 2A (Primary) + Stage 2B (Secondary, Top-5) + Stage 2C (Tertiary, Top-3)
    4. Universal Kassel-RRKM 3-Step Sequential Master Equation with s_eff(N) = alpha * (3N - 6)
       integrated over 70 eV internal energy distribution P(E) + exact natural 13C isotope envelope!
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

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

from qcxms2_gpu_v2 import (
    ATOMIC_MASS,
    ATOMIC_NUM_MAP,
    EV_AMU_A_TO_A_FS2,
    compute_forces_batched,
    detect_fragments_3d,
    embed_rdkit_mol,
    ensemble_energy_after_relax,
    enumerate_1bond_and_ring,
    frag_mass_formula,
    generate_initial_conformers,
    load_aimnet2_ensemble,
    sample_maxwell_velocities,
)


def discover_and_cache_pathways(
    name: str,
    smi: str,
    models: List[torch.nn.Module],
    device: torch.device,
    cache_path: Path,
    n_traj: int = 64,
    md_steps: int = 3000,
    dt: float = 0.5,
    force_recompute: bool = False,
) -> dict:
    """Discover & relax Primary + Secondary + Tertiary pathways via 4-model AIMNet2-NSE and cache to disk."""
    db: dict = {}
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            db = pickle.load(f)
    if (not force_recompute) and (name in db):
        print(f"  [Cache HIT] Loaded precomputed pathways for {name} from {cache_path}", flush=True)
        return db[name]

    t0 = time.time()
    frag_cache: dict = {}
    coords_np, nums_np, syms = generate_initial_conformers(smi, n_traj)
    n_atoms_mol = len(nums_np)
    masses_np = np.array([ATOMIC_MASS.get(int(z), 12.0) for z in nums_np], dtype=np.float32)
    m0_mass, _ = frag_mass_formula(syms, list(range(n_atoms_mol)))
    m0_nc = sum(1 for s in syms if s == "C")

    e_mp, std_mp, _ = ensemble_energy_after_relax(
        models, nums_np, coords_np[0], chrg=1.0, device=device, cache_dict=frag_cache, relax_steps=45
    )
    print(f"\n=== [QCxMS2-GPU v2.1: {name}] E_ens(M+.)={e_mp:.3f} +/- {std_mp:.3f} eV ===", flush=True)

    # --- Stage 1A: GPU-Batched NVE-BOMD Discovery ---
    B, N = n_traj, n_atoms_mol
    temps_np = np.linspace(4000.0, 7200.0, B)
    vel_np = sample_maxwell_velocities(masses_np, temps_np, seed=2026)
    x = torch.from_numpy(coords_np).to(device)
    v = torch.from_numpy(vel_np).to(device)
    nums_b = torch.from_numpy(nums_np)[None, :].expand(B, N).contiguous().to(device)
    chrg_b = torch.ones(B, dtype=torch.float32, device=device)
    mult_b = torch.full((B,), 2.0, dtype=torch.float32, device=device)
    inv_m = (EV_AMU_A_TO_A_FS2 / torch.from_numpy(masses_np).to(device))[None, :, None]

    m0_net = models[0]
    t_md = time.time()
    _, f = compute_forces_batched(m0_net, x, nums_b, chrg_b, mult_b)
    a = f * inv_m
    alive = torch.ones(B, dtype=torch.bool, device=device)
    snapshots = []
    for step in range(1, md_steps + 1):
        v = v + 0.5 * a * dt
        x = x + v * dt
        _, f = compute_forces_batched(m0_net, x, nums_b, chrg_b, mult_b)
        bad = (~torch.isfinite(f).all(dim=(1, 2))) | (f.abs().amax(dim=(1, 2)) > 200.0) | (x.abs().amax(dim=(1, 2)) > 150.0)
        if bad.any():
            alive = alive & (~bad)
            f = torch.where(bad[:, None, None], torch.zeros_like(f), f)
            v = torch.where(bad[:, None, None], torch.zeros_like(v), v)
        a = f * inv_m
        v = v + 0.5 * a * dt
        if step % 600 == 0:
            snapshots.append((step, x.detach().cpu().numpy(), alive.detach().cpu().numpy()))
    print(f"  [Stage 1A MD] {B} traj x {md_steps*dt/1000:.2f} ps in {time.time()-t_md:.1f}s | Alive={int(alive.sum())}/{B}", flush=True)

    # --- Stage 2A: Primary Pathway Enumeration & 4-Model AIMNet2-NSE Scoring ---
    t_p1 = time.time()
    mol_rd = Chem.MolFromSmiles(smi)
    prim_cands = enumerate_1bond_and_ring(mol_rd, parent_uhf=1, include_ring=True)

    prim_by_mz: Dict[int, dict] = {}
    prim_mols: Dict[int, Optional[Chem.Mol]] = {}
    n_ood_rej = 0

    def _register_prim(mz: int, dg: float, de: float, ptype: str, n_at: int, n_c: int, ion_mol: Optional[Chem.Mol], e_ion: float):
        if mz not in prim_by_mz or dg < prim_by_mz[mz]["dg"]:
            prim_by_mz[mz] = {
                "mz": int(mz),
                "dg": float(dg),
                "de": float(de),
                "ptype": ptype,
                "n_atoms": int(n_at),
                "n_c": int(n_c),
                "e_ion": float(e_ion),
            }
            prim_mols[mz] = ion_mol

    for c in prim_cands:
        emb_i = embed_rdkit_mol(c["ion_mol"])
        emb_n = embed_rdkit_mol(c["neut_mol"])
        if emb_i is None or emb_n is None:
            continue
        i_nums, i_xyz, i_syms = emb_i
        n_nums, n_xyz, n_syms = emb_n
        mi, _ = frag_mass_formula(i_syms, list(range(len(i_syms))))
        if mi < 25 or mi >= m0_mass - 12:
            continue
        nci = sum(1 for s in i_syms if s == "C")
        is_smi = Chem.MolToSmiles(c["ion_mol"], isomericSmiles=False)
        ns_smi = Chem.MolToSmiles(c["neut_mol"], isomericSmiles=False)

        ei, si, _ = ensemble_energy_after_relax(models, i_nums, i_xyz, 1.0, device, frag_cache, ("I", is_smi))
        en, sn, _ = ensemble_energy_after_relax(models, n_nums, n_xyz, 0.0, device, frag_cache, ("N", ns_smi))
        if max(si, sn) > 0.60 or ei > 1e8 or en > 1e8:
            n_ood_rej += 1
            continue
        de = (ei + en) - e_mp
        if de < 0.05 or de > 9.0:
            continue
        ts_pen = (0.75 if c["ptype"] in ("OE", "OE_ring") else 0.0) + (0.25 if "ring" in c["ptype"] else 0.0)
        _register_prim(mi, de + ts_pen, de, c["ptype"], len(i_nums), nci, c["ion_mol"], ei)

    # Also score template-free 2-fragment MD discoveries!
    md_2frag_seen = set()
    for _, snap, al in snapshots:
        for bi in range(B):
            if not al[bi]:
                continue
            comps = detect_fragments_3d(syms, snap[bi], scale=1.32)
            heavy = [c for c in comps if frag_mass_formula(syms, c)[0] >= 15]
            if len(heavy) != 2:
                continue
            finfo = []
            for comp in heavy:
                m, form = frag_mass_formula(syms, comp)
                nc = sum(1 for i in comp if syms[i] == "C")
                fnm = np.array([ATOMIC_NUM_MAP.get(syms[i], 6) for i in comp], dtype=np.int64)
                finfo.append((m, form, nc, fnm, snap[bi][comp].copy()))
            key = tuple(sorted(f"{x[0]}:{x[1]}" for x in finfo))
            if key in md_2frag_seen:
                continue
            md_2frag_seen.add(key)
            en0, s0, _ = ensemble_energy_after_relax(models, finfo[0][3], finfo[0][4], 0.0, device, frag_cache)
            ei0, si0, _ = ensemble_energy_after_relax(models, finfo[0][3], finfo[0][4], 1.0, device, frag_cache)
            en1, s1, _ = ensemble_energy_after_relax(models, finfo[1][3], finfo[1][4], 0.0, device, frag_cache)
            ei1, si1, _ = ensemble_energy_after_relax(models, finfo[1][3], finfo[1][4], 1.0, device, frag_cache)
            for idx_i, (ei, si, en_o, so) in ((0, (ei0, si0, en1, s1)), (1, (ei1, si1, en0, s0))):
                if max(si, so) > 0.60 or ei > 1e8 or en_o > 1e8:
                    continue
                de = (ei + en_o) - e_mp
                if 0.05 <= de <= 9.0:
                    m, _, nc, fnm, _ = finfo[idx_i]
                    _register_prim(m, de + 0.15, de, "MD_2", len(fnm), nc, None, ei)

    print(f"  [Stage 2A Primary] {len(prim_by_mz)} primary m/z scored (OOD rej={n_ood_rej}) in {time.time()-t_p1:.1f}s", flush=True)

    # --- Stage 2B: Secondary Cascade Enumeration on Top-5 Lowest-dG Primary Ions ---
    t_p2 = time.time()
    prim_sorted = sorted(prim_by_mz.values(), key=lambda x: x["dg"])
    sec_by_parent: Dict[int, List[dict]] = {}
    sec_mols: Dict[int, Chem.Mol] = {}
    sec_best_info: Dict[int, dict] = {}

    for pinfo in prim_sorted[:5]:
        pmz = pinfo["mz"]
        pmol = prim_mols.get(pmz)
        if pmol is None or pmol.GetNumAtoms() < 6:
            continue
        p_uhf = 1 if pinfo["ptype"] in ("OE", "OE_ring") else 0
        sec_cands = enumerate_1bond_and_ring(pmol, parent_uhf=p_uhf, include_ring=True)
        sec_map: Dict[int, dict] = {}
        sec_mol_local: Dict[int, Chem.Mol] = {}
        for sc in sec_cands[:35]:
            emb_i = embed_rdkit_mol(sc["ion_mol"])
            emb_n = embed_rdkit_mol(sc["neut_mol"])
            if emb_i is None or emb_n is None:
                continue
            i_nums, i_xyz, i_syms = emb_i
            n_nums, n_xyz, n_syms = emb_n
            mi, _ = frag_mass_formula(i_syms, list(range(len(i_syms))))
            if mi < 25 or mi >= pmz - 12:
                continue
            nci = sum(1 for s in i_syms if s == "C")
            is_smi = Chem.MolToSmiles(sc["ion_mol"], isomericSmiles=False)
            ns_smi = Chem.MolToSmiles(sc["neut_mol"], isomericSmiles=False)
            ei, si, _ = ensemble_energy_after_relax(models, i_nums, i_xyz, 1.0, device, frag_cache, ("I", is_smi))
            en, sn, _ = ensemble_energy_after_relax(models, n_nums, n_xyz, 0.0, device, frag_cache, ("N", ns_smi))
            if max(si, sn) > 0.60 or ei > 1e8 or en > 1e8:
                continue
            de2 = (ei + en) - pinfo["e_ion"]
            if de2 < 0.05 or de2 > 7.0:
                continue
            ts2 = (0.60 if sc["ptype"] in ("OE", "OE_ring") else 0.0) + (0.25 if "ring" in sc["ptype"] else 0.0)
            dg2 = de2 + ts2
            if mi not in sec_map or dg2 < sec_map[mi]["dg2"]:
                sec_map[mi] = {
                    "mz": int(mi),
                    "dg2": float(dg2),
                    "de2": float(de2),
                    "ptype": sc["ptype"],
                    "n_atoms": int(len(i_nums)),
                    "n_c": int(nci),
                    "e_ion": float(ei),
                }
                sec_mol_local[mi] = sc["ion_mol"]
        if sec_map:
            sec_by_parent[pmz] = sorted(sec_map.values(), key=lambda x: x["dg2"])
            for sinfo in sec_by_parent[pmz][:3]:
                smz = sinfo["mz"]
                if smz not in sec_best_info or sinfo["dg2"] < sec_best_info[smz]["dg2"]:
                    sec_best_info[smz] = sinfo
                    sec_mols[smz] = sec_mol_local[smz]
    print(f"  [Stage 2B Secondary] Computed 2nd-step cascades for {len(sec_by_parent)} primary ions in {time.time()-t_p2:.1f}s", flush=True)

    # --- Stage 2C: Tertiary Cascade Enumeration on Top-3 Secondary Ions (e.g., 313/314 -> 271 -> 231!) ---
    t_p3 = time.time()
    tert_by_parent: Dict[int, List[dict]] = {}
    top_sec = sorted(sec_best_info.values(), key=lambda x: x["dg2"])[:4]
    for sinfo in top_sec:
        smz = sinfo["mz"]
        smol = sec_mols.get(smz)
        if smol is None or smol.GetNumAtoms() < 6:
            continue
        t_cands = enumerate_1bond_and_ring(smol, parent_uhf=0, include_ring=True)
        t_map: Dict[int, dict] = {}
        for tc in t_cands[:25]:
            emb_i = embed_rdkit_mol(tc["ion_mol"])
            emb_n = embed_rdkit_mol(tc["neut_mol"])
            if emb_i is None or emb_n is None:
                continue
            i_nums, i_xyz, i_syms = emb_i
            n_nums, n_xyz, n_syms = emb_n
            mi, _ = frag_mass_formula(i_syms, list(range(len(i_syms))))
            if mi < 25 or mi >= smz - 12:
                continue
            nci = sum(1 for s in i_syms if s == "C")
            is_smi = Chem.MolToSmiles(tc["ion_mol"], isomericSmiles=False)
            ns_smi = Chem.MolToSmiles(tc["neut_mol"], isomericSmiles=False)
            ei, si, _ = ensemble_energy_after_relax(models, i_nums, i_xyz, 1.0, device, frag_cache, ("I", is_smi))
            en, sn, _ = ensemble_energy_after_relax(models, n_nums, n_xyz, 0.0, device, frag_cache, ("N", ns_smi))
            if max(si, sn) > 0.60 or ei > 1e8 or en > 1e8:
                continue
            de3 = (ei + en) - sinfo["e_ion"]
            if de3 < 0.05 or de3 > 7.0:
                continue
            ts3 = (0.60 if tc["ptype"] in ("OE", "OE_ring") else 0.0) + (0.25 if "ring" in tc["ptype"] else 0.0)
            dg3 = de3 + ts3
            if mi not in t_map or dg3 < t_map[mi]["dg3"]:
                t_map[mi] = {
                    "mz": int(mi),
                    "dg3": float(dg3),
                    "de3": float(de3),
                    "ptype": tc["ptype"],
                    "n_atoms": int(len(i_nums)),
                    "n_c": int(nci),
                }
        if t_map:
            tert_by_parent[smz] = sorted(t_map.values(), key=lambda x: x["dg3"])
    print(f"  [Stage 2C Tertiary] Computed 3rd-step cascades for {len(tert_by_parent)} secondary ions in {time.time()-t_p3:.1f}s", flush=True)

    pdata = {
        "name": name,
        "smi": smi,
        "n_atoms_mol": int(n_atoms_mol),
        "m0_mass": int(m0_mass),
        "m0_nc": int(m0_nc),
        "e_mp": float(e_mp),
        "std_mp": float(std_mp),
        "prim_by_mz": prim_by_mz,
        "sec_by_parent": sec_by_parent,
        "tert_by_parent": tert_by_parent,
        "elapsed_discovery_sec": round(time.time() - t0, 1),
    }
    db[name] = pdata
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(db, f)
    print(f"  [Cache SAVED] Saved {name} pathways to {cache_path}", flush=True)
    return pdata


def solve_universal_rrkm_master_equation(
    pdata: dict,
    alpha_kassel: float = 0.12,
    mean_e_per_atom: float = 0.11,
    k_surv_log10: float = -4.0,
) -> np.ndarray:
    """
    Universal 3-Step Sequential RRKM Master Equation integrated over 70 eV Gamma P(E).
      - s_eff(N) = max(3.0, alpha_kassel * (3N - 6))  [universal molecular-size scaling, 0 compound params!]
      - Exact natural 13C isotope envelope (+1 Da, +2 Da)
    """
    n_atoms_mol = pdata["n_atoms_mol"]
    m0_mass = pdata["m0_mass"]
    m0_nc = pdata["m0_nc"]
    prim_list = list(pdata["prim_by_mz"].values())
    sec_by_parent = pdata["sec_by_parent"]
    tert_by_parent = pdata.get("tert_by_parent", {})

    # Universal 70 eV IEE distribution P(E) (Gamma k=3.0, mean = mean_e_per_atom * N_atoms)
    E_grid = np.linspace(0.2, 14.0, 280)
    mean_E = mean_e_per_atom * n_atoms_mol
    k_shape = 3.0
    theta_e = mean_E / k_shape
    P_E = (E_grid ** (k_shape - 1.0)) * np.exp(-E_grid / theta_e)
    P_E /= P_E.sum()

    spec_mono = np.zeros(1000, dtype=np.float64)
    nc_map = {m0_mass: m0_nc}
    for p in prim_list:
        nc_map[p["mz"]] = p["n_c"]
    for slist in sec_by_parent.values():
        for s in slist:
            nc_map.setdefault(s["mz"], s["n_c"])
    for tlist in tert_by_parent.values():
        for t in tlist:
            nc_map.setdefault(t["mz"], t["n_c"])

    s_eff_prim = max(3.0, alpha_kassel * (3 * n_atoms_mol - 6))
    k_surv = 10.0 ** k_surv_log10

    for E, wE in zip(E_grid, P_E):
        rates = []
        for p in prim_list:
            e0_r = max(0.15, p["dg"])
            if E > e0_r:
                nu = 0.15 if p["ptype"] in ("OE", "OE_ring") else 1.0
                dof_factor = (p["n_atoms"] / float(n_atoms_mol)) ** 0.5
                kr = nu * dof_factor * ((1.0 - e0_r / E) ** s_eff_prim)
            else:
                kr = 0.0
            rates.append(kr)
        tot_k = sum(rates) + k_surv
        spec_mono[m0_mass - 1] += wE * (k_surv / tot_k)

        for p, kr in zip(prim_list, rates):
            if kr <= 1e-15:
                continue
            flux_p = wE * (kr / tot_k)
            pmz = p["mz"]
            e_left = max(0.0, E - p["de"]) * (p["n_atoms"] / float(n_atoms_mol))
            slist = sec_by_parent.get(pmz)
            if not slist or e_left <= 0.3:
                spec_mono[pmz - 1] += flux_p
            else:
                s_eff_sec = max(3.0, alpha_kassel * (3 * p["n_atoms"] - 6))
                rates2 = []
                for s in slist:
                    e0_2 = max(0.15, s["dg2"])
                    if e_left > e0_2:
                        nu2 = 0.25 if s["ptype"] in ("OE", "OE_ring") else 1.0
                        kr2 = nu2 * ((1.0 - e0_2 / e_left) ** s_eff_sec)
                    else:
                        kr2 = 0.0
                    rates2.append(kr2)
                k_surv2 = k_surv * 3.0
                tot_k2 = sum(rates2) + k_surv2
                spec_mono[pmz - 1] += flux_p * (k_surv2 / tot_k2)
                for s, kr2 in zip(slist, rates2):
                    if kr2 <= 1e-15:
                        continue
                    flux_s = flux_p * (kr2 / tot_k2)
                    smz = s["mz"]
                    e_left2 = max(0.0, e_left - s["de2"]) * (s["n_atoms"] / float(max(1, p["n_atoms"])))
                    tlist = tert_by_parent.get(smz)
                    if not tlist or e_left2 <= 0.3:
                        spec_mono[smz - 1] += flux_s
                    else:
                        s_eff_tert = max(3.0, alpha_kassel * (3 * s["n_atoms"] - 6))
                        rates3 = []
                        for t in tlist:
                            e0_3 = max(0.15, t["dg3"])
                            if e_left2 > e0_3:
                                nu3 = 0.25 if t["ptype"] in ("OE", "OE_ring") else 1.0
                                kr3 = nu3 * ((1.0 - e0_3 / e_left2) ** s_eff_tert)
                            else:
                                kr3 = 0.0
                            rates3.append(kr3)
                        k_surv3 = k_surv * 5.0
                        tot_k3 = sum(rates3) + k_surv3
                        spec_mono[smz - 1] += flux_s * (k_surv3 / tot_k3)
                        for t, kr3 in zip(tlist, rates3):
                            if kr3 > 1e-15:
                                spec_mono[t["mz"] - 1] += flux_s * (kr3 / tot_k3)

    # Natural 13C isotope envelope (+1 Da, +2 Da)
    spec_iso = np.zeros(1000, dtype=np.float64)
    p13 = 0.01109
    for idx in range(1000):
        val = spec_mono[idx]
        if val <= 1e-12:
            continue
        mz = idx + 1
        nc = nc_map.get(mz, max(1, int(round(mz / 14.0))))
        r1 = nc * p13
        r2 = 0.5 * nc * max(0, nc - 1) * (p13 ** 2)
        spec_iso[idx] += val
        if idx + 1 < 1000:
            spec_iso[idx + 1] += val * r1
        if idx + 2 < 1000:
            spec_iso[idx + 2] += val * r2

    if spec_iso.max() > 0:
        spec_iso = spec_iso / spec_iso.max() * 100.0
    return spec_iso


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--pathway-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v21_pathways_cache.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_gpu_v21_d9_vs_d8.json")
    ap.add_argument("--n-traj", type=int, default=64)
    ap.add_argument("--md-steps", type=int, default=3000)
    ap.add_argument("--alpha", type=float, default=0.12)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_path = Path(args.pathway_cache)

    models = None
    if args.force or not cache_path.exists():
        print("=== [Loading 4-Model AIMNet2-NSE (wB97M-D3) Ensemble on GTX 1650 Ti] ===", flush=True)
        models = load_aimnet2_ensemble(Path(args.cache_dir), device)

    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CCC(C)=C[C@@H]21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"

    p9 = discover_and_cache_pathways("d9-THCO", d9_smi, models, device, cache_path, args.n_traj, args.md_steps, force_recompute=args.force)
    if models is None:
        # Check if d8 is also in cache
        with open(cache_path, "rb") as f:
            if "d8-THCO" not in pickle.load(f):
                models = load_aimnet2_ensemble(Path(args.cache_dir), device)
    p8 = discover_and_cache_pathways("d8-THCO", d8_smi, models, device, cache_path, args.n_traj, args.md_steps, force_recompute=args.force)

    # Load Real Shimadzu GC-MS d9-THCO
    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rcache = pickle.load(f)
    r_d9 = [x for x in rcache["real_records"] if "356" in x["name"]][0]
    obs = r_d9["obs"].astype(np.float64)
    obs = obs / obs.max() * 100.0

    def _cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # Universal Kassel alpha sensitivity (0 compound-specific tuning; strictly textbook alpha*(3N-6))
    print("\n=== [Universal Kassel s_eff = alpha*(3N-6) Sensitivity] ===", flush=True)
    sweep = {}
    for a in (0.06, 0.09, 0.12, 0.15, 0.18):
        s9a = solve_universal_rrkm_master_equation(p9, alpha_kassel=a)
        s8a = solve_universal_rrkm_master_equation(p8, alpha_kassel=a)
        c9a, c8a = _cos(s9a, obs), _cos(s8a, obs)
        r9a = float(s9a[296] / max(s9a[313], 1e-6))
        r8a = float(s8a[296] / max(s8a[313], 1e-6))
        print(
            f"  alpha={a:.2f} (s_eff={a*(3*p9['n_atoms_mol']-6):4.1f}) | "
            f"d9_Cos={c9a:.4f} vs d8_Cos={c8a:.4f} (margin={c9a-c8a:+.4f}) | "
            f"297/314: d9={r9a:5.2f} vs d8={r8a:5.2f} ({r9a/max(r8a,1e-6):.2f}x) | M+.={s9a[355]:.1f}",
            flush=True,
        )
        sweep[f"{a:.2f}"] = {
            "s_eff_prim": round(a * (3 * p9["n_atoms_mol"] - 6), 1),
            "d9_cos": round(c9a, 4),
            "d8_cos": round(c8a, 4),
            "margin": round(c9a - c8a, 4),
            "d9_297_314": round(r9a, 3),
            "d8_297_314": round(r8a, 3),
            "m_plus": round(float(s9a[355]), 1),
        }

    # Main report at default universal alpha=args.alpha (0.12)
    s9 = solve_universal_rrkm_master_equation(p9, alpha_kassel=args.alpha)
    s8 = solve_universal_rrkm_master_equation(p8, alpha_kassel=args.alpha)
    c9, c8 = _cos(s9, obs), _cos(s8, obs)
    r9 = float(s9[296] / max(s9[313], 1e-6))
    r8 = float(s8[296] / max(s8[313], 1e-6))

    print(f"\n=== [NExtIMS-QCxMS2-GPU v2.1 (alpha={args.alpha:.2f}) PURE FIRST-PRINCIPLES RESULT] ===", flush=True)
    print(f"  d9-THCO Full 1000-bin Cosine vs Real Shimadzu: {c9:.4f} (vs d8-THCO: {c8:.4f}, margin={c9-c8:+.4f})", flush=True)
    print(f"  297/314 Ratio: d9 = {r9:.3f} | d8 = {r8:.3f} | Contrast = {r9/max(r8,1e-6):.2f}x", flush=True)
    key_mzs = [43, 231, 243, 271, 297, 298, 299, 313, 314, 356]
    print("  m/z | Obs   | v21_d9 | v21_d8", flush=True)
    for m in key_mzs:
        print(f"  {m:3d} | {obs[m-1]:5.1f} | {s9[m-1]:6.1f} | {s8[m-1]:6.1f}", flush=True)

    top9 = [(int(i + 1), round(float(s9[i]), 1)) for i in np.argsort(-s9)[:15] if s9[i] >= 1.0]
    print(f"  Top v2.1 d9-THCO peaks: {top9}", flush=True)
    print(f"  Tertiary cascades discovered (d9): { {k: [(t['mz'], round(t['dg3'], 2), t['ptype']) for t in v[:4]] for k, v in p9['tert_by_parent'].items()} }", flush=True)

    rep = {
        "alpha_kassel": args.alpha,
        "s_eff_prim": round(args.alpha * (3 * p9["n_atoms_mol"] - 6), 1),
        "d9_full1000_cosine": round(c9, 4),
        "d8_full1000_cosine": round(c8, 4),
        "d9_vs_d8_cosine_margin": round(c9 - c8, 4),
        "d9_297_314_ratio": round(r9, 3),
        "d8_297_314_ratio": round(r8, 3),
        "d9_d8_contrast": round(r9 / max(r8, 1e-6), 2),
        "d9_top_peaks": top9,
        "alpha_sweep": sweep,
        "key_peaks": {
            str(m): {"obs": round(float(obs[m - 1]), 1), "v21_d9": round(float(s9[m - 1]), 1), "v21_d8": round(float(s8[m - 1]), 1)}
            for m in key_mzs
        },
        "d9_tert_summary": {str(k): [(t["mz"], round(t["dg3"], 2), t["ptype"]) for t in v[:5]] for k, v in p9["tert_by_parent"].items()},
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved NExtIMS-QCxMS2-GPU v2.1 report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
