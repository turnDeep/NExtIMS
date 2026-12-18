r"""
50-Molecule Blind Out-of-Sample Benchmark of NExtIMS-QCxMS2-GPU v3.0 (Pure First-Principles Batched GPU-NEB!)
  - ZERO NIST17 training spectra! ZERO hand-tuned TS energy penalties!
  - Stratified across 8 distinct quantum-chemical electronic classes + Real Shimadzu d9-THCO & HHCH (+ Cayman d8-THCO check):
      1. Real Shimadzu: d9-THCO (MW 356) & HHCH (MW 330) [+ d8-THCO vs Cayman reference]
      2. Aliphatic / Alicyclic Amines (N lone-pair alpha-cleavage)
      3. N-Heterocycles & Aromatic N-compounds
      4. Ketones & Diketones (O lone-pair + McLafferty)
      5. Esters & Carboxylic Acids
      6. Alcohols & Ethers (oxonium / dehydration)
      7. Organosulfur (S) Compounds
      8. Halogenated (F / Cl / Br) Compounds
      9. Hydrocarbons / Terpenes / Polyaromatics (pure C, H)
"""

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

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
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

from qcxms2_gpu_v2 import load_aimnet2_ensemble
from qcxms2_gpu_v3_neb import (
    _frag_mass_counts,
    build_parent_3d,
    enumerate_3d_reaction_channels,
    run_batched_gpu_neb,
    solve_neb_rrkm_spectrum,
)


def select_diverse_50_molecules(rc: dict) -> List[dict]:
    """Select 2 Real Shimadzu + 48 stratified Double-Unseen NIST17 molecules across 8 quantum-chemical classes."""
    out: List[dict] = []

    # 1 & 2: Real Shimadzu d9-THCO & HHCH
    d9_obs = [x for x in rc["real_records"] if "356" in x["name"]][0]["obs"].astype(np.float64)
    hhch_obs = [x for x in rc["real_records"] if "HHCH" in x["name"]][0]["obs"].astype(np.float64)
    out.append({
        "id": "Real_d9_THCO",
        "cls": "0_Real_Shimadzu",
        "smi": "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CCC(C)=C[C@@H]21",
        "obs": d9_obs,
    })
    out.append({
        "id": "Real_HHCH",
        "cls": "0_Real_Shimadzu",
        "smi": "CCCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)CC21",
        "obs": hhch_obs,
    })

    # Pre-compile SMARTS for clean, unambiguous chemical classification
    p_ester_acid = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    p_ketone = Chem.MolFromSmarts("[#6][CX3](=O)[#6]")
    p_alc_eth = Chem.MolFromSmarts("[OX2H,#6][OX2][#6]")
    p_oh = Chem.MolFromSmarts("[OX2H]")

    buckets = {
        "1_AliphAmine": [],
        "2_AromN_Het": [],
        "3_Ketone": [],
        "4_Ester_Acid": [],
        "5_Alcohol_Ether": [],
        "6_OrganoSulfur": [],
        "7_Halogenated": [],
        "8_Hydrocarbon": [],
    }
    target_per_bucket = 6  # 8 x 6 = 48 + 2 Real = 50 total!

    # Seed with the 4 diverse molecules we tested earlier (62, 12, 55, 192) first for direct comparison!
    priority_idxs = [62, 12, 55, 192] + [i for i in range(len(rc["test_records"])) if i not in (62, 12, 55, 192)]
    used_idxs = set()

    for idx in priority_idxs:
        if all(len(v) >= target_per_bucket for v in buckets.values()):
            break
        rec = rc["test_records"][idx]
        if not rec.get("truth_in_full_pool", False):
            continue
        tik = rec["truth_ik"][:14]
        smi = None
        for s in rec["smiles"]:
            m = Chem.MolFromSmiles(s)
            if m and MolToInchiKey(m)[:14] == tik:
                smi = s
                break
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None or "." in smi:
            continue
        n_hvy = m.GetNumHeavyAtoms()
        if not (8 <= n_hvy <= 24):
            continue
        elems = set(a.GetSymbol() for a in m.GetAtoms())
        if not elems.issubset({"C", "H", "N", "O", "F", "S", "Cl", "Br"}):
            continue

        # Assign to one quantum-chemical class
        cls = None
        if "S" in elems:
            cls = "6_OrganoSulfur"
        elif elems.intersection({"Cl", "Br", "F"}):
            cls = "7_Halogenated"
        elif elems == {"C"} or elems == {"C", "H"}:
            cls = "8_Hydrocarbon"
        elif "N" in elems and "O" not in elems:
            has_arom_n = any(a.GetSymbol() == "N" and a.GetIsAromatic() for a in m.GetAtoms()) or any(
                a.GetIsAromatic() for a in m.GetAtoms()
            )
            cls = "2_AromN_Het" if has_arom_n else "1_AliphAmine"
        elif "N" not in elems and "O" in elems:
            if m.HasSubstructMatch(p_ester_acid):
                cls = "4_Ester_Acid"
            elif m.HasSubstructMatch(p_ketone):
                cls = "3_Ketone"
            elif m.HasSubstructMatch(p_oh) or m.HasSubstructMatch(p_alc_eth):
                cls = "5_Alcohol_Ether"

        if cls is not None and len(buckets[cls]) < target_per_bucket:
            buckets[cls].append({
                "id": f"Test{idx}_{rdMolDescriptors.CalcMolFormula(m)}",
                "cls": cls,
                "smi": smi,
                "obs": rec["obs"].astype(np.float64),
            })
            used_idxs.add(idx)

    # Top up to exactly 50 if any bucket has < 6
    for v in buckets.values():
        out.extend(v)
    if len(out) < 50:
        for idx in priority_idxs:
            if len(out) >= 50:
                break
            if idx in used_idxs:
                continue
            rec = rc["test_records"][idx]
            if not rec.get("truth_in_full_pool", False):
                continue
            tik = rec["truth_ik"][:14]
            smi = None
            for s in rec["smiles"]:
                m = Chem.MolFromSmiles(s)
                if m and MolToInchiKey(m)[:14] == tik:
                    smi = s
                    break
            if not smi or "." in smi:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None or not (8 <= m.GetNumHeavyAtoms() <= 24):
                continue
            elems = set(a.GetSymbol() for a in m.GetAtoms())
            if not elems.issubset({"C", "H", "N", "O", "F", "S", "Cl", "Br"}):
                continue
            out.append({
                "id": f"Test{idx}_{rdMolDescriptors.CalcMolFormula(m)}",
                "cls": "9_Mixed_Other",
                "smi": smi,
                "obs": rec["obs"].astype(np.float64),
            })
            used_idxs.add(idx)
    return out[:50]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--neb-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v3_neb_50mols_cache.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v3_neb_50mols_report.json")
    ap.add_argument("--max-chans", type=int, default=44)
    ap.add_argument("--n-images", type=int, default=5)
    ap.add_argument("--neb-steps", type=int, default=18)
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [Loading AIMNet2-NSE (wB97M-D3) on GTX 1650 Ti for 50-Molecule Blind GPU-NEB] ===", flush=True)
    models = load_aimnet2_ensemble(Path(args.cache_dir), device)
    m0 = models[0]

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)

    mols50 = select_diverse_50_molecules(rc)
    print(f"Selected {len(mols50)} diverse real-MS molecules across classes:", flush=True)
    cls_cnt = defaultdict(int)
    for x in mols50:
        cls_cnt[x["cls"]] += 1
    for k in sorted(cls_cnt):
        print(f"  {k:20s}: {cls_cnt[k]}", flush=True)

    neb_cache_path = Path(args.neb_cache)
    neb_db: dict = {}
    if neb_cache_path.exists():
        with open(neb_cache_path, "rb") as f:
            neb_db = pickle.load(f)

    def _cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def _wcos(a, b):
        mz = np.arange(1, 1001, dtype=np.float64)
        wa = np.sqrt(mz * np.maximum(a, 0.0))
        wb = np.sqrt(mz * np.maximum(b, 0.0))
        return float(np.dot(wa, wb) / (np.linalg.norm(wa) * np.linalg.norm(wb) + 1e-12))

    records = []
    for idx, item in enumerate(mols50, 1):
        mid = item["id"]
        smi = item["smi"]
        obs_raw = item["obs"]
        obs = obs_raw / (obs_raw.max() + 1e-12) * 100.0

        t0 = time.time()
        if mid in neb_db:
            entry = neb_db[mid]
        else:
            mol_h, xyz_r, nums, syms = build_parent_3d(smi)
            chans = enumerate_3d_reaction_channels(mol_h, xyz_r, syms, max_channels=args.max_chans)
            neb_res = run_batched_gpu_neb(m0, xyz_r, nums, chans, device, n_images=args.n_images, neb_steps=args.neb_steps)
            m0_mass, m0_cnts = _frag_mass_counts(syms, list(range(len(syms))))
            entry = {
                "id": mid,
                "cls": item["cls"],
                "smi": smi,
                "n_atoms": len(syms),
                "m0_mass": m0_mass,
                "m0_cnts": m0_cnts,
                "n_chans": len(chans),
                "neb_res": neb_res,
                "elapsed_sec": round(time.time() - t0, 2),
            }
            neb_db[mid] = entry
            if idx % 10 == 0 or idx == len(mols50):
                neb_cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(neb_cache_path, "wb") as f:
                    pickle.dump(neb_db, f)

        pred = solve_neb_rrkm_spectrum(entry["n_atoms"], entry["m0_mass"], entry["m0_cnts"], entry["neb_res"])
        c_raw = _cos(pred, obs)
        c_w = _wcos(pred, obs)

        top_obs = [(int(i + 1), round(float(obs[i]), 1)) for i in np.argsort(-obs)[:5] if obs[i] >= 2.0]
        top_pred = [(int(i + 1), round(float(pred[i]), 1)) for i in np.argsort(-pred)[:5] if pred[i] >= 2.0]
        obs_bp = int(np.argmax(obs) + 1)
        pred_bp = int(np.argmax(pred) + 1)
        m0_m = entry["m0_mass"]
        mp_obs = round(float(obs[m0_m - 1]), 1) if 1 <= m0_m <= 1000 else 0.0
        mp_pred = round(float(pred[m0_m - 1]), 1) if 1 <= m0_m <= 1000 else 0.0

        print(
            f"  [{idx:2d}/50] {mid:20s} ({entry['cls']:15s}) | Raw={c_raw:.4f} WCos={c_w:.4f} | "
            f"M+. {mp_obs:5.1f}->{mp_pred:5.1f} | BP {obs_bp:3d}->{pred_bp:3d} | {entry['elapsed_sec']:4.1f}s",
            flush=True,
        )
        records.append({
            "id": mid,
            "cls": item["cls"],
            "smi": smi,
            "mw": m0_m,
            "n_atoms": entry["n_atoms"],
            "raw_cosine": round(c_raw, 4),
            "weighted_cosine": round(c_w, 4),
            "m_plus_obs": mp_obs,
            "m_plus_pred": mp_pred,
            "obs_bp": obs_bp,
            "pred_bp": pred_bp,
            "obs_top5": top_obs,
            "pred_top5": top_pred,
            "elapsed_sec": entry["elapsed_sec"],
        })

    # Also run d8-THCO vs Cayman reference peaks!
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"
    if "Ref_d8_THCO" not in neb_db:
        mol_h, xyz_r, nums, syms = build_parent_3d(d8_smi)
        chans = enumerate_3d_reaction_channels(mol_h, xyz_r, syms, max_channels=args.max_chans)
        neb_res = run_batched_gpu_neb(m0, xyz_r, nums, chans, device, n_images=args.n_images, neb_steps=args.neb_steps)
        m0_mass, m0_cnts = _frag_mass_counts(syms, list(range(len(syms))))
        neb_db["Ref_d8_THCO"] = {
            "id": "Ref_d8_THCO",
            "cls": "0_Ref_Cayman",
            "smi": d8_smi,
            "n_atoms": len(syms),
            "m0_mass": m0_mass,
            "m0_cnts": m0_cnts,
            "neb_res": neb_res,
        }
        with open(neb_cache_path, "wb") as f:
            pickle.dump(neb_db, f)
    e8 = neb_db["Ref_d8_THCO"]
    s8 = solve_neb_rrkm_spectrum(e8["n_atoms"], e8["m0_mass"], e8["m0_cnts"], e8["neb_res"])
    d8_top8 = [(int(i + 1), round(float(s8[i]), 1)) for i in np.argsort(-s8)[:8] if s8[i] >= 1.0]
    d8_key = {str(m): round(float(s8[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)}

    # Aggregate summary by class & overall
    by_cls = defaultdict(list)
    for r in records:
        by_cls[r["cls"]].append(r)

    print("\n=== [50-MOLECULE BLIND OUT-OF-SAMPLE SUMMARY (NExtIMS-QCxMS2-GPU v3.0 NEB)] ===", flush=True)
    cls_summary = {}
    for k in sorted(by_cls):
        rs = by_cls[k]
        mr = float(np.mean([x["raw_cosine"] for x in rs]))
        mw = float(np.mean([x["weighted_cosine"] for x in rs]))
        bp_hit = sum(1 for x in rs if x["obs_bp"] == x["pred_bp"])
        mp_mae = float(np.mean([abs(x["m_plus_obs"] - x["m_plus_pred"]) for x in rs]))
        print(f"  {k:18s} (n={len(rs):2d}) | MeanRaw={mr:.4f} | MeanWCos={mw:.4f} | BP_Hit={bp_hit}/{len(rs)} | M+._MAE={mp_mae:4.1f}", flush=True)
        cls_summary[k] = {"n": len(rs), "mean_raw_cos": round(mr, 4), "mean_w_cos": round(mw, 4), "bp_hits": bp_hit, "m_plus_mae": round(mp_mae, 1)}

    all_raw = [r["raw_cosine"] for r in records]
    all_w = [r["weighted_cosine"] for r in records]
    bp_tot = sum(1 for r in records if r["obs_bp"] == r["pred_bp"])
    mp_mae_all = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in records]))
    print(f"\n  OVERALL 50 MOLS  | MeanRaw={np.mean(all_raw):.4f} (Med={np.median(all_raw):.4f}) | MeanWCos={np.mean(all_w):.4f} (Med={np.median(all_w):.4f}) | BP_Hit={bp_tot}/50 | M+._MAE={mp_mae_all:.1f}", flush=True)
    print(f"  d8-THCO v3-NEB   | Top-8={d8_top8} | Key={d8_key}", flush=True)
    print(f"  Total wall time: {time.time()-t_all:.1f}s", flush=True)

    report = {
        "n_molecules": len(records),
        "total_wall_sec": round(time.time() - t_all, 1),
        "overall": {
            "mean_raw_cosine": round(float(np.mean(all_raw)), 4),
            "median_raw_cosine": round(float(np.median(all_raw)), 4),
            "mean_weighted_cosine": round(float(np.mean(all_w)), 4),
            "median_weighted_cosine": round(float(np.median(all_w)), 4),
            "base_peak_hits": bp_tot,
            "m_plus_mae": round(mp_mae_all, 1),
        },
        "by_class": cls_summary,
        "d8_thco_vs_cayman": {"top8": d8_top8, "key_peaks": d8_key},
        "molecules": records,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved 50-molecule GPU-NEB report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
