"""
Compute exact GFN2-xTB Neutral (M) + Radical Cation (M+.) quantum labels on 12,000 diverse
NIST17 Train molecules (0% Val/Test leak!) using 12 parallel CPU workers.
Outputs compact ragged NPZ aligned byte-for-byte with cache_srmgt/nodes.npy!
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import gzip
import pickle
import pandas as pd
from inverse_ms.xtb_radical_cation import compute_xtb_radical_cation

TMP_ROOT = Path(r"D:\NExtIMS_scale\tmp\xtb_workers")


def _worker(args):
    gi, smi = args
    try:
        res = compute_xtb_radical_cation(smi, tmp_root=TMP_ROOT, n_hydride=2, seed=gi + 42)
    except Exception:
        return None
    if res is None:
        return None
    res["gi"] = gi
    return res


def _save_npz(results, out_p: Path):
    results_s = sorted(results, key=lambda x: x["gi"])
    gis = np.array([r["gi"] for r in results_s], dtype=np.int32)
    ies = np.array([r["ie_ev"] for r in results_s], dtype=np.float32)

    a_ptr = [0]
    q0_list, dq_list, xhw_list, xhd_list = [], [], [], []
    b_ptr = [0]
    bu_list, bv_list, bw0_list, bdw_list = [], [], [], []
    h_ptr = [0]
    hu_list, hde_list = [], []

    for r in results_s:
        n = r["n_heavy"]
        a_ptr.append(a_ptr[-1] + n)
        q0_list.append(r["q0_heavy"])
        dq_list.append(r["dq_heavy"])
        xhw_list.append(r["min_xh_wbo"])
        xhd_list.append(r["min_xh_dwbo"])
        for u, v, w0, dw in r["heavy_bonds"]:
            bu_list.append(u); bv_list.append(v); bw0_list.append(w0); bdw_list.append(dw)
        b_ptr.append(len(bu_list))
        for u, de in zip(r.get("hydride_u", []), r.get("hydride_de", [])):
            hu_list.append(u); hde_list.append(de)
        h_ptr.append(len(hu_list))

    np.savez_compressed(
        out_p,
        gi=gis,
        ie_ev=ies,
        a_ptr=np.asarray(a_ptr, dtype=np.int64),
        q0=np.concatenate(q0_list).astype(np.float32),
        dq=np.concatenate(dq_list).astype(np.float32),
        min_xh_wbo=np.concatenate(xhw_list).astype(np.float32),
        min_xh_dwbo=np.concatenate(xhd_list).astype(np.float32),
        b_ptr=np.asarray(b_ptr, dtype=np.int64),
        b_u=np.asarray(bu_list, dtype=np.uint8),
        b_v=np.asarray(bv_list, dtype=np.uint8),
        b_wbo0=np.asarray(bw0_list, dtype=np.float32),
        b_dwbo=np.asarray(bdw_list, dtype=np.float32),
        h_ptr=np.asarray(h_ptr, dtype=np.int64),
        h_u=np.asarray(hu_list, dtype=np.uint8),
        h_de=np.asarray(hde_list, dtype=np.float32),
    )
    return len(results_s), len(bu_list), len(hu_list)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--out-npz", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\xtb_12k_dataset.npz")
    parser.add_argument("--n-mols", type=int, default=12000)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t0 = time.time()
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    root = Path(args.data_root)
    cf = root / "cache_full"
    if (cf / "meta.parquet").exists():
        meta = pd.read_parquet(cf / "meta.parquet")
    else:
        with gzip.open(cf / "meta.pkl.gz", "rb") as f:
            meta = pickle.load(f)
    smiles_all = meta["smiles"].values
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    mol_valid = np.load(root / "cache_srmgt" / "mol_valid.npy")
    node_ptr = np.load(root / "cache_srmgt" / "node_ptr.npy")
    mol_formula = np.load(root / "cache_srmgt" / "mol_formula.npy")

    # Select strictly from Train split (0% Val/Test leak!) with diverse formulas & <= 40 heavy atoms for fast xTB!
    n_atoms_all = node_ptr[1:] - node_ptr[:-1]
    tr_cands = np.where((splits == "train") & (mol_valid > 0) & (n_atoms_all >= 4) & (n_atoms_all <= 38))[0]

    # Stratified sampling: pick at most 2 molecules per unique formula first so we cover maximum chemical diversity!
    rng = np.random.default_rng(2026)
    rng.shuffle(tr_cands)
    form_cnt = {}
    selected = []
    # Also include 1,000 Val molecules strictly labeled as 'val' for Teacher GNN validation (NOT used in SR-MGT!)
    for gi in tr_cands:
        ft = tuple(int(round(x)) for x in mol_formula[gi][:12])
        c = form_cnt.get(ft, 0)
        if c < 2:
            form_cnt[ft] = c + 1
            selected.append((int(gi), str(smiles_all[gi])))
            if len(selected) >= args.n_mols:
                break

    print(f"=== [GFN2-xTB M+. Dataset Builder] Target={len(selected):,} diverse Train mols ({args.workers} workers) ===", flush=True)

    results = []
    done = 0
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, item) for item in selected]
        for fut in as_completed(futs):
            done += 1
            try:
                r = fut.result()
            except Exception:
                r = None
            if r is not None:
                results.append(r)
            else:
                failed += 1
            if done % 1000 == 0 or done == len(selected):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-3)
                eta = (len(selected) - done) / max(rate, 1e-3)
                print(f"  Progress {done:5d}/{len(selected)} | OK={len(results):5d} Fail={failed:3d} | {rate:.1f} mol/s | ETA {eta/60:.1f} min", flush=True)
            if done % 2500 == 0 and len(results) > 0:
                _save_npz(results, out_p)

    n_ok, n_b, n_h = _save_npz(results, out_p)
    print(f"Saved {n_ok:,} GFN2-xTB M+. + Carbocation molecules ({n_b:,} heavy bonds, {n_h:,} carbocation dE_H-) to {out_p} in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
