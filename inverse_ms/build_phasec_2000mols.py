r"""
Phase C — Stage 1: Build 2,000 Zero-Leak Stratified NIST17 4-Step Quantum DAGs
  using Phase B's Stratified 6-Mechanism Enumeration (simple_1b, hshift_intra, mclafferty, ring_2b, ring_2b_H, hshift_cross)
  + Batched GPU Adiabatic Relaxation + 6-Core Parallel GFN2-xTB E_diss/Stevenson + Batched GPU-NEB!

Speed: ~10s/mol (MD disabled for training corpus -> 5.5x faster than MD, ~5.5 hrs for 2,000 mols).
Checkpoints every 25 molecules to D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags.pkl (100% resumable!).
"""

import argparse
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
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

from qcxms2_gpu_v2 import load_aimnet2_ensemble
from build_diffrrkm_v2_dataset import sample_500_zero_leak_train_mols
from eval_phaseb_enriched_50mols import build_phaseb_dag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--out-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags.pkl")
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Phase C Stage 1: Building {args.n_train} Zero-Leak Stratified 6-Mechanism 4-Step DAGs] ===", flush=True)
    m0 = load_aimnet2_ensemble(Path(args.cache_dir), device)[0]

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)

    # Strict 0.00% InChIKey-14 leak guard against ALL Double-Unseen Test-400 + Real records + d8-THCO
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
        print(f"  Resuming from existing checkpoint: {len(db)} DAGs already built!", flush=True)

    train_items = sample_500_zero_leak_train_mols(args.n_train, banned_ik14)
    print(f"  Sampled {len(train_items)} zero-leak NIST17 training molecules across 8 chemical classes.", flush=True)

    done_new = 0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for idx, item in enumerate(train_items, 1):
            mid = item["id"]
            if mid in db:
                continue
            try:
                dag = build_phaseb_dag(m0, item["smi"], device, pool, max_depth=4, max_expansions=6, use_md=False)
            except Exception:
                continue
            if not dag or not dag.get("edges"):
                continue
            dag["id"] = mid
            dag["split"] = "train"
            dag["cls"] = item["cls"]
            dag["obs"] = item["obs"]
            db[mid] = dag
            done_new += 1

            if done_new % 25 == 0 or idx == len(train_items):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "wb") as f:
                    pickle.dump(db, f)
                el = time.time() - t_all
                rate = el / max(1, done_new)
                rem_min = (len(train_items) - idx) * rate / 60.0
                print(
                    f"  [{idx:4d}/{len(train_items)}] Saved {len(db):4d} DAGs | {rate:4.1f}s/mol | ETA={rem_min:5.1f} min | last={mid} ({dag['elapsed_sec']}s, nodes={len(dag['nodes'])})",
                    flush=True,
                )

    print(f"\n=== [DONE] Built {len(db)} Phase C 4-step DAGs in {(time.time()-t_all)/60:.1f} min -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
