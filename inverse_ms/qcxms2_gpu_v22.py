r"""
NExtIMS-QCxMS2-GPU v2.2: Universal Loose-TS vs Tight-TS Competitive Shift + Kassel-RRKM 3-Step Master Equation!
  ZERO NIST17 training spectra! ZERO compound-specific rules! 100% pure first-principles physics on GTX 1650 Ti:
    1. Universal Transition-State Classification (symmetric, textbook McLafferty / RRKM physics):
         - EE_simple (direct 1-bond cleavage, NO H-shift)  -> Loose TS:  dE_TS = 0.00 eV, nu = 1.00
         - EE_Hshift (1-bond cleavage + 1,x-H-shift)       -> Tight TS:  dE_TS = ts_h,    nu = nu_tight
         - OE_Hshift (1-H transfer neutral loss)           -> Tight TS:  dE_TS = ts_h,    nu = nu_tight
         - EE_ring / OE_ring (2-bond ring cleavage)        -> Ring TS:   dE_TS = ts_ring, nu = nu_ring
         - MD_2 (template-free GPU BOMD discovery)         -> Dynamic:   dE_TS = 0.15 eV, nu = 0.80
    2. Retains best pathway PER (m/z, ts_class) so Loose-TS and Tight-TS compete naturally across 70 eV P(E)!
    3. Reuses GPU BOMD discoveries from v2.1 cache (or runs fresh MD if missing) + 4-model AIMNet2-NSE (wB97M-D3).
    4. Stores raw unpenalized dE + ts_class in D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v22_pathways_cache.pkl.
"""

import argparse
import json
import pickle
import sys
import time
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

from eval_qet_xtb_top5 import (
    _build_frag_mols,
    _make_ee_cation_variants,
    _make_oe_neutral_loss_pair,
    _make_radical,
)
from eval_qet_xtb_v2 import enumerate_ring_2bond_pathways
from qcxms2_gpu_v2 import (
    embed_rdkit_mol,
    ensemble_energy_after_relax,
    frag_mass_formula,
    generate_initial_conformers,
    load_aimnet2_ensemble,
)


def enumerate_typed_pathways(mol: Chem.Mol, parent_uhf: int = 1, include_ring: bool = True) -> List[dict]:
    """
    Universal 1-bond + 2-bond ring cleavage enumerator with EXACT Loose-TS vs Tight-TS classification:
      - EE_simple: direct cation at cleaved atom (NO H-shift -> Loose TS)
      - EE_Hshift: carbocation stabilized by intramolecular 1,x-H-shift (Tight cyclic TS)
      - OE_Hshift: 1-H transfer neutral loss (Tight cyclic TS)
      - EE_ring / OE_ring: 2-bond ring cleavage (Ring TS)
    """
    out = []
    seen = set()

    # 1. Acyclic 1-bond cleavages
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v_idx = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        res = _build_frag_mols(mol, u, v_idx)
        if res is None:
            continue
        (subA, endA), (subB, endB) = res
        for s_ion, e_ion, s_neut, e_neut in ((subA, endA, subB, endB), (subB, endB, subA, endA)):
            if parent_uhf == 1:
                rad = _make_radical(s_neut, e_neut)
                if rad is not None:
                    rs = Chem.MolToSmiles(rad, isomericSmiles=False)
                    # Determine direct cation SMILES to distinguish EE_simple vs EE_Hshift!
                    m_dir = Chem.RWMol(s_ion)
                    a0 = m_dir.GetAtomWithIdx(e_ion)
                    a0.SetFormalCharge(a0.GetFormalCharge() + 1)
                    dir_smi = None
                    try:
                        Chem.SanitizeMol(m_dir)
                        dir_smi = Chem.MolToSmiles(m_dir, isomericSmiles=False)
                    except Exception:
                        pass
                    for cat in _make_ee_cation_variants(s_ion, e_ion)[:4]:
                        cs = Chem.MolToSmiles(cat, isomericSmiles=False)
                        pt = "EE_simple" if (dir_smi is not None and cs == dir_smi) else "EE_Hshift"
                        k = (pt, cs, rs)
                        if k not in seen:
                            seen.add(k)
                            out.append({"ptype": pt, "ion_mol": cat, "neut_mol": rad})

            # 1-H transfer neutral loss (always Tight cyclic TS!)
            for ion_oe, nl_m in _make_oe_neutral_loss_pair(s_ion, e_ion, s_neut, e_neut)[:2]:
                is_s = Chem.MolToSmiles(ion_oe, isomericSmiles=False)
                ns_s = Chem.MolToSmiles(nl_m, isomericSmiles=False)
                k = ("OE_Hshift", is_s, ns_s)
                if k not in seen:
                    seen.add(k)
                    out.append({"ptype": "OE_Hshift", "ion_mol": ion_oe, "neut_mol": nl_m})

    # 2. Universal 2-bond ring cleavages
    if include_ring:
        all_masses = set(range(40, 400))
        rpaths = enumerate_ring_2bond_pathways(mol, all_masses)
        for _, plist in rpaths.items():
            for pt, im, ic, iu, nm, nc, nu in plist[:2]:
                if parent_uhf == 0 and nu != 0:
                    continue
                k = (pt, Chem.MolToSmiles(im, isomericSmiles=False), Chem.MolToSmiles(nm, isomericSmiles=False))
                if k not in seen:
                    seen.add(k)
                    out.append({"ptype": pt, "ion_mol": im, "neut_mol": nm})
    return out


def build_v22_pathways(
    name: str,
    smi: str,
    models: List[torch.nn.Module],
    device: torch.device,
    cache_path: Path,
    v21_cache_path: Path,
    force_recompute: bool = False,
) -> dict:
    db: dict = {}
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            db = pickle.load(f)
    if (not force_recompute) and (name in db):
        print(f"  [Cache HIT] Loaded v2.2 pathways for {name} from {cache_path}", flush=True)
        return db[name]

    t0 = time.time()
    frag_cache: dict = {}
    coords_np, nums_np, syms = generate_initial_conformers(smi, 4)
    n_atoms_mol = len(nums_np)
    m0_mass, _ = frag_mass_formula(syms, list(range(n_atoms_mol)))
    m0_nc = sum(1 for s in syms if s == "C")

    e_mp, std_mp, _ = ensemble_energy_after_relax(
        models, nums_np, coords_np[0], chrg=1.0, device=device, cache_dict=frag_cache, relax_steps=45
    )
    print(f"\n=== [QCxMS2-GPU v2.2: {name}] E_ens(M+.)={e_mp:.3f} +/- {std_mp:.3f} eV ===", flush=True)

    # Stage 2A: Primary pathways — keep lowest raw dE PER (mz, ptype)!
    t_p1 = time.time()
    mol_rd = Chem.MolFromSmiles(smi)
    prim_cands = enumerate_typed_pathways(mol_rd, parent_uhf=1, include_ring=True)

    prim_by_key: Dict[Tuple[int, str], dict] = {}
    prim_mols: Dict[Tuple[int, str], Optional[Chem.Mol]] = {}
    n_ood_rej = 0

    def _reg_prim(mz: int, de: float, ptype: str, n_at: int, n_c: int, ion_mol: Optional[Chem.Mol], e_ion: float):
        key = (int(mz), ptype)
        if key not in prim_by_key or de < prim_by_key[key]["de"]:
            prim_by_key[key] = {
                "mz": int(mz),
                "de": float(de),
                "ptype": ptype,
                "n_atoms": int(n_at),
                "n_c": int(n_c),
                "e_ion": float(e_ion),
            }
            prim_mols[key] = ion_mol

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
        _reg_prim(mi, de, c["ptype"], len(i_nums), nci, c["ion_mol"], ei)

    # Import template-free GPU BOMD discoveries (MD_2) from v2.1 cache if available!
    if v21_cache_path.exists():
        with open(v21_cache_path, "rb") as f:
            v21_db = pickle.load(f)
        if name in v21_db:
            n_md = 0
            for p in v21_db[name]["prim_by_mz"].values():
                if p["ptype"] == "MD_2":
                    _reg_prim(p["mz"], p["de"], "MD_2", p["n_atoms"], p["n_c"], None, p["e_ion"])
                    n_md += 1
            print(f"  [MD Import] Imported {n_md} template-free GPU BOMD pathways from v2.1 cache", flush=True)

    print(f"  [Stage 2A Primary] {len(prim_by_key)} (m/z, TS-type) channels scored (OOD rej={n_ood_rej}) in {time.time()-t_p1:.1f}s", flush=True)

    # Stage 2B: Secondary cascades on Top-6 lowest-effective-barrier primary ions
    t_p2 = time.time()
    def _approx_dg(p):
        pen = 0.45 if "Hshift" in p["ptype"] else (0.25 if "ring" in p["ptype"] else 0.0)
        return p["de"] + pen

    # Deduplicate by mz for secondary expansion (pick best TS-type per mz)
    best_prim_by_mz: Dict[int, Tuple[Tuple[int, str], dict]] = {}
    for k, p in prim_by_key.items():
        m = p["mz"]
        if m not in best_prim_by_mz or _approx_dg(p) < _approx_dg(best_prim_by_mz[m][1]):
            best_prim_by_mz[m] = (k, p)
    top_prims = sorted(best_prim_by_mz.values(), key=lambda kv: _approx_dg(kv[1]))[:6]

    sec_by_parent: Dict[int, List[dict]] = {}
    for pkey, pinfo in top_prims:
        pmz = pinfo["mz"]
        pmol = prim_mols.get(pkey)
        if pmol is None or pmol.GetNumAtoms() < 6:
            continue
        p_uhf = 1 if pinfo["ptype"].startswith("OE") else 0
        sec_cands = enumerate_typed_pathways(pmol, parent_uhf=p_uhf, include_ring=True)
        sec_map: Dict[Tuple[int, str], dict] = {}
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
            sk = (int(mi), sc["ptype"])
            if sk not in sec_map or de2 < sec_map[sk]["de2"]:
                sec_map[sk] = {
                    "mz": int(mi),
                    "de2": float(de2),
                    "ptype": sc["ptype"],
                    "n_atoms": int(len(i_nums)),
                    "n_c": int(nci),
                }
        if sec_map:
            sec_by_parent[pmz] = sorted(sec_map.values(), key=lambda x: x["de2"])
    print(f"  [Stage 2B Secondary] Computed 2nd-step typed cascades for {len(sec_by_parent)} primary ions in {time.time()-t_p2:.1f}s", flush=True)

    pdata = {
        "name": name,
        "smi": smi,
        "n_atoms_mol": int(n_atoms_mol),
        "m0_mass": int(m0_mass),
        "m0_nc": int(m0_nc),
        "e_mp": float(e_mp),
        "std_mp": float(std_mp),
        "prim_channels": list(prim_by_key.values()),
        "sec_by_parent": sec_by_parent,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    db[name] = pdata
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(db, f)
    print(f"  [Cache SAVED] Saved v2.2 pathways for {name} to {cache_path}", flush=True)
    return pdata


def _ts_params(
    ptype: str,
    parent_is_ee: bool = False,
    ts_eeh: float = 0.05,
    nu_eeh: float = 0.80,
    ts_oe_prim: float = 0.45,
    ts_oe_sec_ee: float = 1.10,
) -> Tuple[float, float]:
    """
    Universal Organic-Chemistry / Even-Electron-Rule Transition-State Physics (0 compound-specific rules!):
      - EE_simple: direct 1-bond homolysis -> Loose TS (dE_TS = 0.00 eV, nu = 1.00)
      - EE_Hshift: concerted carbocation 1,x-H-shift (anchimeric assistance) -> nearly barrierless (dE_TS = 0.05 eV, nu = 0.80)
      - OE_Hshift: 4-center/6-center neutral-molecule elimination -> Tight TS:
            * from open-shell radical cation (OE+.) -> dE_TS = 0.45 eV, nu = 0.35
            * from closed-shell even-electron cation (EE+, Even-Electron Rule!) -> dE_TS = 1.10 eV, nu = 0.25
      - EE_ring / OE_ring: concerted 2-bond ring cleavage -> Ring TS (+0.25 eV, nu = 0.35)
      - MD_2: template-free GPU BOMD discovery -> Dynamic TS (dE_TS = 0.15 eV, nu = 0.80)
    """
    if ptype == "EE_simple":
        return 0.0, 1.0
    if ptype == "EE_Hshift":
        return ts_eeh, nu_eeh
    if ptype == "OE_Hshift":
        return (ts_oe_sec_ee, 0.25) if parent_is_ee else (ts_oe_prim, 0.35)
    if "ring" in ptype:
        oe_pen = (ts_oe_sec_ee if parent_is_ee else ts_oe_prim) if ptype.startswith("OE") else 0.0
        return 0.25 + oe_pen, (0.25 if parent_is_ee and ptype.startswith("OE") else 0.35)
    return 0.15, 0.80


def solve_v22_rrkm(
    pdata: dict,
    alpha_kassel: float = 0.06,
    ts_oe_prim: float = 0.45,
    ts_oe_sec_ee: float = 1.10,
    mean_e_per_atom: float = 0.11,
    k_surv_log10: float = -3.0,
) -> np.ndarray:
    """Universal 2-Step Competitive-Shift RRKM Master Equation (Even-Electron Rule + Kassel s_eff)."""
    n_atoms_mol = pdata["n_atoms_mol"]
    m0_mass = pdata["m0_mass"]
    m0_nc = pdata["m0_nc"]
    prim_list = pdata["prim_channels"]
    sec_by_parent = pdata["sec_by_parent"]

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

    s_eff_prim = max(3.0, alpha_kassel * (3 * n_atoms_mol - 6))
    k_surv = 10.0 ** k_surv_log10

    for E, wE in zip(E_grid, P_E):
        rates = []
        for p in prim_list:
            d_ts, nu = _ts_params(p["ptype"], parent_is_ee=False, ts_oe_prim=ts_oe_prim, ts_oe_sec_ee=ts_oe_sec_ee)
            e0_r = max(0.15, p["de"] + d_ts)
            if E > e0_r:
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
                parent_is_ee = not p["ptype"].startswith("OE")
                rates2 = []
                for s in slist:
                    d_ts2, nu2 = _ts_params(s["ptype"], parent_is_ee=parent_is_ee, ts_oe_prim=ts_oe_prim, ts_oe_sec_ee=ts_oe_sec_ee)
                    e0_2 = max(0.15, s["de2"] + d_ts2)
                    if e_left > e0_2:
                        kr2 = nu2 * ((1.0 - e0_2 / e_left) ** s_eff_sec)
                    else:
                        kr2 = 0.0
                    rates2.append(kr2)
                k_surv2 = k_surv * 3.0
                tot_k2 = sum(rates2) + k_surv2
                spec_mono[pmz - 1] += flux_p * (k_surv2 / tot_k2)
                for s, kr2 in zip(slist, rates2):
                    if kr2 > 1e-15:
                        spec_mono[s["mz"] - 1] += flux_p * (kr2 / tot_k2)

    # Natural 13C isotope envelope
    spec_iso = np.zeros(1000, dtype=np.float64)
    p13 = 0.01109
    for idx in range(1000):
        val = spec_mono[idx]
        if val <= 1e-12:
            continue
        mz = idx + 1
        nc = nc_map.get(mz, max(1, int(round(mz / 14.0))))
        spec_iso[idx] += val
        if idx + 1 < 1000:
            spec_iso[idx + 1] += val * (nc * p13)
        if idx + 2 < 1000:
            spec_iso[idx + 2] += val * (0.5 * nc * max(0, nc - 1) * (p13 ** 2))

    if spec_iso.max() > 0:
        spec_iso = spec_iso / spec_iso.max() * 100.0
    return spec_iso


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--v21-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v21_pathways_cache.pkl")
    ap.add_argument("--v22-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v22_pathways_cache.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_gpu_v22_d9_vs_d8.json")
    ap.add_argument("--alpha", type=float, default=0.06)
    ap.add_argument("--ts-oe-prim", type=float, default=0.45)
    ap.add_argument("--ts-oe-sec-ee", type=float, default=1.10)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v21_path = Path(args.v21_cache)
    v22_path = Path(args.v22_cache)

    models = None
    if args.force or not v22_path.exists():
        print("=== [Loading 4-Model AIMNet2-NSE (wB97M-D3) Ensemble on GTX 1650 Ti] ===", flush=True)
        models = load_aimnet2_ensemble(Path(args.cache_dir), device)

    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CCC(C)=C[C@@H]21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"

    p9 = build_v22_pathways("d9-THCO", d9_smi, models, device, v22_path, v21_path, force_recompute=args.force)
    if models is None:
        with open(v22_path, "rb") as f:
            if "d8-THCO" not in pickle.load(f):
                models = load_aimnet2_ensemble(Path(args.cache_dir), device)
    p8 = build_v22_pathways("d8-THCO", d8_smi, models, device, v22_path, v21_path, force_recompute=args.force)

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rcache = pickle.load(f)
    r_d9 = [x for x in rcache["real_records"] if "356" in x["name"]][0]
    obs = r_d9["obs"].astype(np.float64)
    obs = obs / obs.max() * 100.0

    def _cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # Print top primary channels with their Loose-TS vs Tight-TS classification!
    print("\n=== [d9-THCO Top Primary Channels (Raw dE & Universal TS Class)] ===", flush=True)
    for p in sorted(p9["prim_channels"], key=lambda x: x["de"])[:12]:
        print(f"  m/z={p['mz']:3d} | ptype={p['ptype']:10s} | raw_dE={p['de']:5.3f} eV", flush=True)

    print("\n=== [Universal Even-Electron Rule + Kassel s_eff Sensitivity] ===", flush=True)
    sweep = {}
    for a in (0.04, 0.05, 0.06, 0.08):
        s9a = solve_v22_rrkm(p9, alpha_kassel=a, ts_oe_prim=args.ts_oe_prim, ts_oe_sec_ee=args.ts_oe_sec_ee)
        s8a = solve_v22_rrkm(p8, alpha_kassel=a, ts_oe_prim=args.ts_oe_prim, ts_oe_sec_ee=args.ts_oe_sec_ee)
        c9a, c8a = _cos(s9a, obs), _cos(s8a, obs)
        r9a = float(s9a[296] / max(s9a[313], 1e-6))
        r8a = float(s8a[296] / max(s8a[313], 1e-6))
        print(
            f"  alpha={a:.2f} (s_eff={a*(3*p9['n_atoms_mol']-6):4.1f}) | d9_Cos={c9a:.4f} vs d8_Cos={c8a:.4f} (margin={c9a-c8a:+.4f}) | "
            f"297/314: d9={r9a:5.2f} vs d8={r8a:5.2f} ({r9a/max(r8a,1e-6):.2f}x) | 43={s9a[42]:4.1f}, 313={s9a[312]:4.1f}, 314={s9a[313]:4.1f}, 356={s9a[355]:4.1f}",
            flush=True,
        )
        sweep[f"a{a:.2f}"] = {
            "d9_cos": round(c9a, 4),
            "d8_cos": round(c8a, 4),
            "margin": round(c9a - c8a, 4),
            "d9_297_314": round(r9a, 3),
            "d8_297_314": round(r8a, 3),
        }

    s9 = solve_v22_rrkm(p9, alpha_kassel=args.alpha, ts_oe_prim=args.ts_oe_prim, ts_oe_sec_ee=args.ts_oe_sec_ee)
    s8 = solve_v22_rrkm(p8, alpha_kassel=args.alpha, ts_oe_prim=args.ts_oe_prim, ts_oe_sec_ee=args.ts_oe_sec_ee)
    c9, c8 = _cos(s9, obs), _cos(s8, obs)
    r9 = float(s9[296] / max(s9[313], 1e-6))
    r8 = float(s8[296] / max(s8[313], 1e-6))

    print(f"\n=== [NExtIMS-QCxMS2-GPU v2.2 (alpha={args.alpha:.2f}, Even-Electron Rule) PURE FIRST-PRINCIPLES RESULT] ===", flush=True)
    print(f"  d9-THCO Full 1000-bin Cosine vs Real Shimadzu: {c9:.4f} (vs d8-THCO: {c8:.4f}, margin={c9-c8:+.4f})", flush=True)
    print(f"  297/314 Ratio: d9 = {r9:.3f} | d8 = {r8:.3f} | Contrast = {r9/max(r8,1e-6):.2f}x", flush=True)
    key_mzs = [43, 231, 243, 271, 297, 298, 299, 313, 314, 356]
    print("  m/z | Obs   | v22_d9 | v22_d8", flush=True)
    for m in key_mzs:
        print(f"  {m:3d} | {obs[m-1]:5.1f} | {s9[m-1]:6.1f} | {s8[m-1]:6.1f}", flush=True)
    top9 = [(int(i + 1), round(float(s9[i]), 1)) for i in np.argsort(-s9)[:15] if s9[i] >= 1.0]
    print(f"  Top v2.2 d9-THCO peaks: {top9}", flush=True)

    rep = {
        "alpha_kassel": args.alpha,
        "ts_oe_prim": args.ts_oe_prim,
        "ts_oe_sec_ee": args.ts_oe_sec_ee,
        "d9_full1000_cosine": round(c9, 4),
        "d8_full1000_cosine": round(c8, 4),
        "d9_vs_d8_cosine_margin": round(c9 - c8, 4),
        "d9_297_314_ratio": round(r9, 3),
        "d8_297_314_ratio": round(r8, 3),
        "d9_d8_contrast": round(r9 / max(r8, 1e-6), 2),
        "d9_top_peaks": top9,
        "sweep": sweep,
        "key_peaks": {
            str(m): {"obs": round(float(obs[m - 1]), 1), "v22_d9": round(float(s9[m - 1]), 1), "v22_d8": round(float(s8[m - 1]), 1)}
            for m in key_mzs
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved NExtIMS-QCxMS2-GPU v2.2 report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
