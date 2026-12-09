"""
Build Extra Long-Range Topological Fingerprints (5,120d) + Extra Train-Only NIST17 Spectra.

1. Extracts 5,120 compact uint8 topological features for all 256,036 NIST17 molecules:
   - Count AtomPair FP (2048d, uint8): all-pairs atom types + topological graph distances
   - RDKit Topological Path FP (2048d, uint8, maxPath=7): conjugated/ring/chain bond paths
   - Count Topological Torsion FP (1024d, uint8): 4-atom connected torsion patterns
   Combined with existing 5,310d -> 10,430d multi-scale molecular representation!

2. Extracts duplicate/additional measured EI-MS spectra from all 7 NIST17.MSP shards
   STRICTLY for molecules in the EXP-V022 'train' split (0% leakage into val/test!).
"""

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from inverse_ms.data_pipeline import parse_msp_shard_metadata
from inverse_ms.meta_io import load_meta

RDLogger.DisableLog("rdApp.*")


def _extract_topo_chunk(smiles_list: List[str]) -> np.ndarray:
    RDLogger.DisableLog("rdApp.*")
    g_ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    g_rdk = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=7, fpSize=2048)
    g_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024)

    n = len(smiles_list)
    out = np.zeros((n, 5120), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        out[i, 0:2048] = np.clip(g_ap.GetCountFingerprintAsNumPy(mol), 0, 255)
        out[i, 2048:4096] = g_rdk.GetFingerprintAsNumPy(mol).astype(np.uint8)
        out[i, 4096:5120] = np.clip(g_tt.GetCountFingerprintAsNumPy(mol), 0, 255)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nist-dir", type=str, default="data", help="Raw NIST17 data dir (flat or sharded)")
    parser.add_argument("--cache-root", type=str, default=r"D:\NExtIMS_scale", help="Root dir containing cache_full/ and cache_fwd_countfp/")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(args.cache_root)
    cfp_dir = root / "cache_fwd_countfp"
    spec_dir = root / "cache_full"

    meta = load_meta(spec_dir)
    splits = np.load(cfp_dir / "v022_splits.npy")
    smiles = [str(s) for s in meta["smiles"].values]
    n = len(smiles)

    # 1. Parallel extraction of 5,120d long-range topological FPs
    print(f"[1/2] Extracting AtomPair(2048) + RDKitPath(2048) + Torsion(1024) = 5,120d for {n:,} mols...")
    t_fp = time.time()
    chunk_size = max(1, (n + args.workers * 8 - 1) // (args.workers * 8))
    chunks = [smiles[i : i + chunk_size] for i in range(0, n, chunk_size)]
    parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for p in ex.map(_extract_topo_chunk, chunks):
            parts.append(p)
    topo_all = np.vstack(parts)
    np.save(cfp_dir / "extra_topo_fp_u8.npy", topo_all)
    gb = (cfp_dir / "extra_topo_fp_u8.npy").stat().st_size / (1024**3)
    print(f"  Saved extra_topo_fp_u8.npy ({gb:.2f} GB) in {time.time() - t_fp:.1f}s")
    del topo_all, parts

    # 2. Extract extra measured EI-MS spectra STRICTLY for EXP-V022 'train' IK14s
    print("[2/2] Scanning NIST17 shards for additional measured spectra of TRAIN-only molecules...")
    t_sp = time.time()
    train_ik14_to_idx: Dict[str, int] = {}
    train_rep_ids = set()
    for idx, (ik14, spl, rec_id) in enumerate(zip(meta["ik14"].values, splits, meta["id"].values)):
        if spl == "train":
            train_ik14_to_idx[str(ik14)] = int(idx)
            train_rep_ids.add(str(rec_id))

    extra_mol_idx = []
    extra_mzs = []
    extra_ints = []
    extra_lens = []

    msp_files = sorted(glob.glob(os.path.join(args.nist_dir, "*", "NIST17.MSP")))
    flat_msp = os.path.join(args.nist_dir, "NIST17.MSP")
    if os.path.exists(flat_msp) and flat_msp not in msp_files:
        msp_files = [flat_msp] + msp_files

    for mf in msp_files:
        recs = parse_msp_shard_metadata(mf, mw_min=50.0, mw_max=650.0)
        for r in recs:
            ik14 = r["ik14"]
            if ik14 in train_ik14_to_idx and str(r["id"]) not in train_rep_ids:
                extra_mol_idx.append(train_ik14_to_idx[ik14])
                extra_mzs.append(r["mz"])
                extra_ints.append(r["intensity"])
                extra_lens.append(len(r["mz"]))

    # Double-check zero leakage into val/test
    extra_mol_arr = np.asarray(extra_mol_idx, dtype=np.int64)
    if len(extra_mol_arr) > 0:
        assert np.all(splits[extra_mol_arr] == "train"), "LEAKAGE DETECTED IN EXTRA SPECTRA!"

    indptr = np.zeros(len(extra_lens) + 1, dtype=np.int64)
    if len(extra_lens) > 0:
        np.cumsum(np.asarray(extra_lens, dtype=np.int64), out=indptr[1:])
    np.savez_compressed(
        cfp_dir / "extra_train_spectra.npz",
        mol_idx=extra_mol_arr,
        indptr=indptr,
        mz=np.concatenate(extra_mzs) if extra_mzs else np.zeros(0, dtype=np.uint16),
        intensity=np.concatenate(extra_ints) if extra_ints else np.zeros(0, dtype=np.uint16),
    )
    print(
        f"  Added {len(extra_mol_arr):,} extra real EI-MS spectra (100% train-only, verified 0 val/test leak) "
        f"in {time.time() - t_sp:.1f}s! Total elapsed={time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
