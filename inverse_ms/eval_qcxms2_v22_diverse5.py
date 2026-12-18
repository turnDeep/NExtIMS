r"""
Blind Out-of-Sample Stress Test of NExtIMS-QCxMS2-GPU v2.2 (ZERO parameter changes!)
on 5 Quantum-Chemically Diverse Real EI-MS Molecules:
  1. HHCH (C22H34O2, MW 330, Real Shimadzu GC-MS)          — Saturated terpene-chromane phenol (no acetate, no C=C)
  2. Test #62 (C13H27N, MW 197, Real NIST17)                — Aliphatic 2° amine (N lone-pair alpha-cleavage, iminium)
  3. Test #12 (C15H26O2, MW 238, Real NIST17)               — Cyclic 1,4-diketone (O lone-pair + McLafferty rearrangement)
  4. Test #55 (C9H9NO2S, MW 195, Real NIST17)               — Aromatic isothiocyanate (S/N/O pi-conjugated, strong M+.)
  5. Test #192 (C10H12O2, MW 164, Real NIST17)              — Allyl-methoxyphenol (small rigid aromatic pi-radical cation)

Runs GPU NVE-BOMD (32 traj x 1.5 ps) + 4-model AIMNet2-NSE (wB97M-D3) Primary & Secondary scoring + exact v2.2 RRKM.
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

from qcxms2_gpu_v2 import (
    ATOMIC_MASS,
    ATOMIC_NUM_MAP,
    EV_AMU_A_TO_A_FS2,
    compute_forces_batched,
    detect_fragments_3d,
    embed_rdkit_mol,
    ensemble_energy_after_relax,
    frag_mass_formula,
    generate_initial_conformers,
    load_aimnet2_ensemble,
    sample_maxwell_velocities,
)
from qcxms2_gpu_v22 import enumerate_typed_pathways, solve_v22_rrkm


def build_full_v22_with_md(
    name: str,
    smi: str,
    models: List[torch.nn.Module],
    device: torch.device,
    cache_path: Path,
    n_traj: int = 32,
    md_steps: int = 3000,
    dt: float = 0.5,
    force: bool = False,
) -> dict:
    db: dict = {}
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            db = pickle.load(f)
    if (not force) and (name in db):
        print(f"  [Cache HIT] {name}", flush=True)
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
    print(f"\n=== [{name}] N={n_atoms_mol}, MW={m0_mass}, E_ens(M+.)={e_mp:.3f} +/- {std_mp:.3f} eV ===", flush=True)

    # --- Stage 1A: GPU NVE-BOMD Discovery ---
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
    print(f"  [MD] {B} traj x {md_steps*dt/1000:.2f} ps in {time.time()-t_md:.1f}s | Alive={int(alive.sum())}/{B}", flush=True)

    # --- Stage 2A: Primary Typed Pathways ---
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

    # Template-free 2-fragment MD discoveries
    md_2frag_seen = set()
    n_md_added = 0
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
                    _reg_prim(m, de, "MD_2", len(fnm), nc, None, ei)
                    n_md_added += 1

    print(f"  [Primary] {len(prim_by_key)} channels (MD_2={n_md_added}, OOD_rej={n_ood_rej}) in {time.time()-t_p1:.1f}s", flush=True)

    # --- Stage 2B: Secondary Cascades on Top-5 Primary Ions ---
    t_p2 = time.time()
    def _approx_dg(p):
        pen = 0.45 if p["ptype"] == "OE_Hshift" else (0.25 if "ring" in p["ptype"] else 0.0)
        return p["de"] + pen

    best_prim_by_mz: Dict[int, Tuple[Tuple[int, str], dict]] = {}
    for k, p in prim_by_key.items():
        m = p["mz"]
        if m not in best_prim_by_mz or _approx_dg(p) < _approx_dg(best_prim_by_mz[m][1]):
            best_prim_by_mz[m] = (k, p)
    top_prims = sorted(best_prim_by_mz.values(), key=lambda kv: _approx_dg(kv[1]))[:5]

    sec_by_parent: Dict[int, List[dict]] = {}
    for pkey, pinfo in top_prims:
        pmz = pinfo["mz"]
        pmol = prim_mols.get(pkey)
        if pmol is None or pmol.GetNumAtoms() < 6:
            continue
        p_uhf = 1 if pinfo["ptype"].startswith("OE") else 0
        sec_cands = enumerate_typed_pathways(pmol, parent_uhf=p_uhf, include_ring=True)
        sec_map: Dict[Tuple[int, str], dict] = {}
        for sc in sec_cands[:30]:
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
    print(f"  [Secondary] {len(sec_by_parent)} primary ions expanded in {time.time()-t_p2:.1f}s", flush=True)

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
    return pdata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--pathway-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v22_diverse5_cache.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v22_diverse5_report.json")
    ap.add_argument("--n-traj", type=int, default=32)
    ap.add_argument("--md-steps", type=int, default=3000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [Loading 4-Model AIMNet2-NSE Ensemble on GTX 1650 Ti] ===", flush=True)
    models = load_aimnet2_ensemble(Path(args.cache_dir), device)

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)

    obs_hhch = [x for x in rc["real_records"] if "HHCH" in x["name"]][0]["obs"].astype(np.float64)

    targets = [
        ("1_HHCH_TerpenePhenol", "CCCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)CC21", obs_hhch, "Saturated terpene-chromane phenol (Real Shimadzu)"),
        ("2_Test62_AliphAmine", "CCCCC(C)NCC1CCCCC1", rc["test_records"][62]["obs"].astype(np.float64), "Aliphatic 2-amine (N lone-pair alpha-cleavage)"),
        ("3_Test12_CyclicDiketone", "CCCCCCCCCCC1C(=O)CCC1=O", rc["test_records"][12]["obs"].astype(np.float64), "Cyclic 1,4-diketone (O lone-pair + McLafferty)"),
        ("4_Test55_AromIsothiocyanate", "COc1cccc(N=C=S)c1OC", rc["test_records"][55]["obs"].astype(np.float64), "Aromatic isothiocyanate (S/N/O pi-conjugated)"),
        ("5_Test192_AllylPhenol", "C=CCc1cccc(OC)c1O", rc["test_records"][192]["obs"].astype(np.float64), "Allyl-methoxyphenol (rigid aromatic pi-radical)"),
    ]

    def _cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def _wcos(a, b):
        mz = np.arange(1, 1001, dtype=np.float64)
        wa = np.sqrt(mz * np.maximum(a, 0.0))
        wb = np.sqrt(mz * np.maximum(b, 0.0))
        return float(np.dot(wa, wb) / (np.linalg.norm(wa) * np.linalg.norm(wb) + 1e-12))

    cache_path = Path(args.pathway_cache)
    results = []

    for name, smi, obs_raw, desc in targets:
        obs = obs_raw / (obs_raw.max() + 1e-12) * 100.0
        pdata = build_full_v22_with_md(name, smi, models, device, cache_path, n_traj=args.n_traj, md_steps=args.md_steps)
        # Run v2.2 AS-IS (ZERO parameter changes!)
        pred = solve_v22_rrkm(pdata, alpha_kassel=0.06, ts_oe_prim=0.45, ts_oe_sec_ee=1.10, k_surv_log10=-3.0)
        c_raw = _cos(pred, obs)
        c_w = _wcos(pred, obs)

        top_obs = [(int(i + 1), round(float(obs[i]), 1)) for i in np.argsort(-obs)[:8] if obs[i] >= 2.0]
        top_pred = [(int(i + 1), round(float(pred[i]), 1)) for i in np.argsort(-pred)[:8] if pred[i] >= 2.0]
        obs_mzs = [m for m, _ in top_obs]
        pk_cmp = {str(m): {"obs": round(float(obs[m - 1]), 1), "pred": round(float(pred[m - 1]), 1)} for m in obs_mzs}

        print(f"\n  >>> [{name}] RawCos={c_raw:.4f} | WeightedCos={c_w:.4f} | M+. obs={obs[pdata['m0_mass']-1]:.1f} vs pred={pred[pdata['m0_mass']-1]:.1f}", flush=True)
        print(f"      Obs  Top-8: {top_obs}", flush=True)
        print(f"      Pred Top-8: {top_pred}", flush=True)

        results.append({
            "name": name,
            "desc": desc,
            "smiles": smi,
            "mw": pdata["m0_mass"],
            "n_atoms": pdata["n_atoms_mol"],
            "raw_cosine": round(c_raw, 4),
            "weighted_cosine": round(c_w, 4),
            "m_plus_obs": round(float(obs[pdata["m0_mass"] - 1]), 1),
            "m_plus_pred": round(float(pred[pdata["m0_mass"] - 1]), 1),
            "obs_top8": top_obs,
            "pred_top8": top_pred,
            "obs_top_comparison": pk_cmp,
            "elapsed_sec": pdata["elapsed_sec"],
        })

    mean_raw = float(np.mean([r["raw_cosine"] for r in results]))
    mean_w = float(np.mean([r["weighted_cosine"] for r in results]))
    print("\n=== [BLIND OUT-OF-SAMPLE SUMMARY: 5 Quantum-Chemically Diverse Molecules (v2.2 AS-IS)] ===", flush=True)
    for r in results:
        print(f"  {r['name']:28s} | MW={r['mw']:3d} | RawCos={r['raw_cosine']:.4f} | WCos={r['weighted_cosine']:.4f} | M+. {r['m_plus_obs']:5.1f} -> {r['m_plus_pred']:5.1f}", flush=True)
    print(f"  MEAN (5 diverse molecules)   | RawCos={mean_raw:.4f} | WCos={mean_w:.4f}", flush=True)

    out = {"mean_raw_cosine": round(mean_raw, 4), "mean_weighted_cosine": round(mean_w, 4), "molecules": results}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
