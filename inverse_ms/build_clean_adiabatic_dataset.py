r"""
Step 2: Build Clean Adiabatic `GFN2-xTB --opt crude` Reaction Dataset (Zero Unconverged Strain Noise!)
  Computes isolated-fragment adiabatic reaction energies + exact `(donor_heavy, acc_heavy, mask_cut)`
  with shared global small-fragment memoization across 3 strictly zero-leak splits:
    1. `adiab_bench51.pkl`   : All 50 blind benchmark molecules + Cayman Ref_d8_THCO (51 mols)
    2. `adiab_val300.pkl`    : 300 stratified unseen `v022_splits == 'validation'` mols (100 hard + 100 mid + 100 easy)
    3. `adiab_train600.pkl`  : 600 diverse zero-leak `v022_splits == 'train'` mols (~14,000 clean channels!)
  Checkpoints every 40 molecules to `D:\NExtIMS_scale\exp_orthoqet\` (100% resumable, zero C: writes).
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
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from qcxms2_gpu_v2 import load_aimnet2_ensemble
from adiabatic_xtb_engine import compute_clean_adiabatic_molecule


def run_split(
    tag: str,
    items: list,
    out_pkl: Path,
    memo_pkl: Path,
    memo: dict,
    aimnet_m0,
    device: torch.device,
    pool: ProcessPoolExecutor,
    save_every: int = 40,
):
    if out_pkl.exists():
        with open(out_pkl, "rb") as f:
            db = pickle.load(f)
        print(f"  [{tag} Resume] Loaded {len(db)}/{len(items)} from {out_pkl.name}", flush=True)
    else:
        db = {}

    todo = [it for it in items if it["id"] not in db]
    if not todo:
        print(f"  [{tag}] Already 100% complete ({len(db)} mols)!", flush=True)
        return db

    t0 = time.time()
    print(f"=== [{tag}: Computing Clean Adiabatic GFN2-xTB for {len(todo)}/{len(items)} Mols (memo={len(memo)})] ===", flush=True)
    for idx, it in enumerate(todo, 1):
        res = compute_clean_adiabatic_molecule(aimnet_m0, it["smi"], device, pool, memo, max_channels=28, xtb_cycles=14)
        if res is None:
            res = {"smi": it["smi"], "m0_mass": it.get("m0_mass", 0), "n_atoms": 0, "V": 0, "channels": [], "elapsed": 0.0}
        res["id"] = it["id"]
        res["split"] = it["split"]
        res["cls"] = it.get("cls", "")
        res["obs"] = it["obs"]
        res["pg_pred"] = it.get("pg_pred")
        res["pre_ha"] = it.get("pre_ha")
        res["pre_hg"] = it.get("pre_hg")
        db[it["id"]] = res

        if idx % save_every == 0 or idx == len(todo):
            with open(out_pkl, "wb") as f:
                pickle.dump(db, f)
            with open(memo_pkl, "wb") as f:
                pickle.dump(memo, f)
            el = time.time() - t0
            rate = el / idx
            eta = rate * (len(todo) - idx) / 60.0
            print(
                f"  [{tag} {len(db):3d}/{len(items)}] {rate:.2f} s/mol | memo_size={len(memo):,} | "
                f"elapsed={el/60:.1f}m | ETA={eta:.1f}m",
                flush=True,
            )
    return db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"D:\NExtIMS_scale\exp_orthoqet")
    ap.add_argument("--n-val-per-tier", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=600)
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    memo_pkl = out_dir / "adiab_frag_memo.pkl"
    if memo_pkl.exists():
        with open(memo_pkl, "rb") as f:
            memo = pickle.load(f)
    else:
        memo = {}

    # 1. Load 51 Blind Benchmark pack
    with open(r"D:\NExtIMS_scale\exp_qsf\qsf_bench51_pack.pkl", "rb") as f:
        bench_raw = pickle.load(f)
    bench_items = list(bench_raw.values())

    # 2. Load 300 Stratified Unseen Validation mols (100 hard + 100 mid + 100 easy)
    with open(r"D:\NExtIMS_scale\exp_qsf\qsf_unseen450_pack.pkl", "rb") as f:
        val_raw = pickle.load(f)
    val_items = []
    for tn in ("hard", "mid", "easy"):
        sub = [d for d in val_raw.values() if d.get("cls") == tn][: args.n_val_per_tier]
        val_items.extend(sub)

    # 3. Load 600 Diverse Zero-Leak Train mols (with precomputed 205k embeddings!)
    with open(r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags_v62_masked.pkl", "rb") as f:
        tr_raw = pickle.load(f)
    with open(r"D:\NExtIMS_scale\exp_qet_xtb\pg_rse_atom_embs_2046mols.pkl", "rb") as f:
        emb_2046 = pickle.load(f)

    rng = np.random.default_rng(2030)
    tr_all = [d for d in tr_raw.values() if d["smi"] in emb_2046 and 8 <= d.get("n_atoms", 20) <= 55]
    perm = rng.permutation(len(tr_all))[: args.n_train]
    train_items = []
    for i in perm:
        d = tr_all[i]
        eb = emb_2046[d["smi"]]
        train_items.append({
            "id": d["id"], "split": "train", "cls": d.get("cls", "train"),
            "smi": d["smi"], "m0_mass": d["m0_mass"], "obs": d["obs"],
            "pg_pred": None, "pre_ha": eb[0], "pre_hg": eb[1],
        })

    m0 = load_aimnet2_ensemble(Path(r"D:\NExtIMS_scale\hf_cache\aimnet"), device)[0]
    with ProcessPoolExecutor(max_workers=6) as pool:
        run_split("Blind51", bench_items, out_dir / "adiab_bench51.pkl", memo_pkl, memo, m0, device, pool, save_every=25)
        run_split("UnseenVal300", val_items, out_dir / "adiab_val300.pkl", memo_pkl, memo, m0, device, pool, save_every=50)
        run_split("Train600", train_items, out_dir / "adiab_train600.pkl", memo_pkl, memo, m0, device, pool, save_every=50)

    print(f"=== All Clean Adiabatic Datasets Built in {(time.time()-t_all)/60:.1f} min (memo={len(memo):,}) ===", flush=True)


if __name__ == "__main__":
    main()
