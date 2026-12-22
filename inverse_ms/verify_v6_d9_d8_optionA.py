r"""
Option A Fast Verification (~1 min):
  Rebuilds ONLY Real_d9_THCO and Ref_d8_THCO DAGs with the universal heteroatom/activated-sp3
  `hshift_intra` priority fix (zero compound-specific rules), and evaluates them with the
  ALREADY-TRAINED Unified Scale-Separated GraphDiffRRKM v6 (`unified_diffrrkm_v6.pt`, ZERO retraining!).
"""

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from qcxms2_gpu_v2 import load_aimnet2_ensemble
from eval_qcxms2_v3_neb_50mols import select_diverse_50_molecules
from eval_phaseb_enriched_50mols import build_phaseb_dag
from recover_atom_masks import recover_masks_for_dag
from train_eval_diffrrkm_v2 import spectral_loss
from train_eval_graph_diffrrkm_v4 import prepack_masked_dag
from eval_unified_scale_separated_v6 import UnifiedBoundedGraphDiffRRKM


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path(r"D:\NExtIMS_scale\hf_cache\aimnet")
    ckpt_path = Path(r"D:\NExtIMS_scale\exp_qet_xtb\unified_diffrrkm_v6.pt")
    emb_path = Path(r"D:\NExtIMS_scale\exp_qet_xtb\pg_rse_atom_embs_2046mols.pkl")
    out_json = Path(r"D:\NExtIMS_scale\exp_qet_xtb\v6_optionA_d9_d8_verify.json")

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)
    mols50 = select_diverse_50_molecules(rc)
    d9_item = [x for x in mols50 if x["id"] == "Real_d9_THCO"][0]
    d9_obs = (d9_item["obs"] / (d9_item["obs"].max() + 1e-12) * 100.0).astype(np.float32)
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"

    m0 = load_aimnet2_ensemble(cache_dir, device)[0]
    with open(emb_path, "rb") as f:
        emb_db = pickle.load(f)

    items = [
        {"id": "Real_d9_THCO", "split": "bench50", "cls": d9_item["cls"], "smi": d9_item["smi"], "obs": d9_obs},
        {"id": "Ref_d8_THCO", "split": "heldout_d8", "cls": "0_Ref_Cayman", "smi": d8_smi, "obs": np.zeros(1000, dtype=np.float32)},
    ]

    dags = {}
    print("=== [Option A: Rebuilding d9-THCO & d8-THCO DAGs with Universal hshift_intra Priority] ===", flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for it in items:
            dag = build_phaseb_dag(m0, it["smi"], device, pool, max_depth=4, max_expansions=6, use_md=False)
            dag["id"], dag["split"], dag["cls"], dag["obs"] = it["id"], it["split"], it["cls"], it["obs"]
            masks, _, _ = recover_masks_for_dag(dag)
            dag["edge_masks"] = masks
            dags[it["id"]] = dag
            print(f"  Built {it['id']:14s} | nodes={len(dag['nodes']):2d} | {dag['elapsed_sec']}s", flush=True)

    print("\n=== [Quantum Physics Inspection: Depth-0 Edges to m/z 297 and 314] ===", flush=True)
    edge_summary = {}
    for mid in ("Real_d9_THCO", "Ref_d8_THCO"):
        dag = dags[mid]
        nodes = dag["nodes"]
        elist = []
        print(f"  [{mid}]", flush=True)
        for e in dag["edges"].get(0, []):
            dst_m = nodes[e["dst_id"]]["mass"]
            if dst_m in (43, 271, 297, 313, 314):
                rec = {
                    "dst_mz": int(dst_m),
                    "mech": e["mech"],
                    "de": round(float(e["de"]), 3),
                    "d_rev": round(float(e["d_rev"]), 3),
                    "ea": round(float(e["ea"]), 3),
                    "frac": round(float(e["frac"]), 3),
                }
                elist.append(rec)
                print(f"    -> m/z {dst_m:3d} | {e['mech']:12s} | dE={e['de']:+6.3f} eV | dRev={e['d_rev']:5.3f} eV | Ea={e['ea']:5.3f} eV | p={e['frac']:.3f}", flush=True)
        edge_summary[mid] = elist

    # Load ALREADY-TRAINED Unified v6 checkpoint (ZERO retraining!)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = UnifiedBoundedGraphDiffRRKM(
        edge_dim=28, pre_dim=256, g_dim=64, dropout=0.15,
        use_transfer=True, max_dea=float(ckpt.get("max_dea", 0.75)), max_dlnu=1.5, max_die=1.5,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    E_grid_np = np.linspace(0.25, 16.0, 80).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    preds = {}
    print("\n=== [ALREADY-TRAINED Unified GraphDiffRRKM v6 (ZERO Retraining!)] ===", flush=True)
    with torch.no_grad():
        for mid in ("Real_d9_THCO", "Ref_d8_THCO"):
            d = dags[mid]
            pm = prepack_masked_dag(d, E_grid_np)
            eb = emb_db.get(d["smi"])
            pm["pre_ha"] = torch.from_numpy(eb[0].astype(np.float32)) if eb is not None else None
            pm["pre_hg"] = torch.from_numpy(eb[1].astype(np.float32)) if eb is not None else None
            sp, _ = model.forward_dag(pm, E_grid)
            sp_np = sp.numpy()
            if sp_np.max() > 0:
                sp_np = sp_np / sp_np.max() * 100.0
            c, wc = 0.0, 0.0
            if mid == "Real_d9_THCO":
                _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
            p297, p314 = float(sp_np[296]), float(sp_np[313])
            rat = p297 / max(p314, 1e-6)
            top8 = [(int(i + 1), round(float(sp_np[i]), 1)) for i in np.argsort(-sp_np)[:8] if sp_np[i] >= 1.0]
            keys = {str(m): round(float(sp_np[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)}
            preds[mid] = {
                "raw_cos": round(float(c), 4),
                "wcos": round(float(wc), 4),
                "p297": round(p297, 1),
                "p314": round(p314, 1),
                "r297_314": round(rat, 3),
                "top8": top8,
                "key_peaks": keys,
            }
            if mid == "Real_d9_THCO":
                print(f"  [Real_d9_THCO] Raw={c:.4f} WCos={wc:.4f} | 297/314={rat:.3f} ({p297:.1f}/{p314:.1f}) | Top8={top8}", flush=True)
            else:
                print(f"  [Ref_d8_THCO ] 297/314={rat:.3f} ({p297:.1f}/{p314:.1f}) | Top8={top8}", flush=True)

    r9 = preds["Real_d9_THCO"]["r297_314"]
    r8 = preds["Ref_d8_THCO"]["r297_314"]
    contrast = round(r9 / max(r8, 1e-6), 2)
    print(f"\n  >>> Unified v6 Isomer Contrast (d9 / d8) = {contrast:.2f}x  (d9={r9:.3f} vs d8={r8:.3f}) <<<", flush=True)
    print(f"  Total elapsed: {time.time() - t0:.1f}s", flush=True)

    out = {"edges": edge_summary, "predictions": preds, "contrast_d9_over_d8": contrast, "wall_sec": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
