r"""
50-Molecule Blind Out-of-Sample Benchmark of NExtIMS-QCxMS2-GPU v3.1
  (Collision-Free GPU-NEB + Exact Isolated-Fragment Dissociation Limits + Spin-Aware 2-Step Cascade)
Evaluates on the EXACT SAME 50 diverse molecules (+ Cayman d8-THCO) as v3.0 for 100% apples-to-apples comparison!
"""

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from qcxms2_gpu_v2 import load_aimnet2_ensemble
from eval_qcxms2_v3_neb_50mols import select_diverse_50_molecules
from qcxms2_gpu_v31_neb import run_v31_molecule, solve_v31_2step_rrkm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--v31-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v31_neb_50mols_cache.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v31_neb_50mols_report.json")
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [Loading AIMNet2-NSE (wB97M-D3) on GTX 1650 Ti for 50-Molecule Blind v3.1] ===", flush=True)
    models = load_aimnet2_ensemble(Path(args.cache_dir), device)
    m0 = models[0]

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)

    mols50 = select_diverse_50_molecules(rc)
    cache_path = Path(args.v31_cache)
    db: dict = {}
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            db = pickle.load(f)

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

        if mid in db:
            entry = db[mid]
        else:
            entry = run_v31_molecule(m0, smi, device, max_prim_chans=36, max_sec_chans=16, n_top_sec=4)
            entry["id"] = mid
            entry["cls"] = item["cls"]
            db[mid] = entry
            if idx % 10 == 0 or idx == len(mols50):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "wb") as f:
                    pickle.dump(db, f)

        pred = solve_v31_2step_rrkm(entry)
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
            f"  [{idx:2d}/50] {mid:20s} ({item['cls']:15s}) | Raw={c_raw:.4f} WCos={c_w:.4f} | "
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

    # Also evaluate d8-THCO vs Cayman reference!
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"
    if "Ref_d8_THCO" not in db:
        db["Ref_d8_THCO"] = run_v31_molecule(m0, d8_smi, device, max_prim_chans=36, max_sec_chans=16, n_top_sec=4)
        with open(cache_path, "wb") as f:
            pickle.dump(db, f)
    s8 = solve_v31_2step_rrkm(db["Ref_d8_THCO"])
    d8_top8 = [(int(i + 1), round(float(s8[i]), 1)) for i in np.argsort(-s8)[:8] if s8[i] >= 1.0]
    d8_key = {str(m): round(float(s8[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)}

    by_cls = defaultdict(list)
    for r in records:
        by_cls[r["cls"]].append(r)

    print("\n=== [50-MOLECULE BLIND OUT-OF-SAMPLE SUMMARY (NExtIMS-QCxMS2-GPU v3.1)] ===", flush=True)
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
    print(f"  d8-THCO v3.1     | Top-8={d8_top8} | Key={d8_key}", flush=True)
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
    print(f"Saved 50-molecule v3.1 report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
