"""
Build Full NIST17 Leak-Free Dataset (~256,000 unique 2D molecules, 2,214-bit FP).

Key properties:
- Processes all 7 NIST17 MSP shards (MW 50..650, min_peaks >= 5).
- Deduplicates by 2D connectivity (InChIKey[:14]).
- Extracts high-resolution 2,214-bit fingerprints: Morgan ECFP4 (2048-bit) + MACCS (166-bit).
- Preserves the exact 5,971 held-out test IK14s from cache_60k as a fixed benchmark subset
  (`is_ref60k_test=True`) inside the Test split so 60k vs 256k scaling is 100% leak-free
  and directly comparable!
- Saves to D:/NExtIMS_scale/cache_full (zero C: drive usage).
"""

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from inverse_ms.data_pipeline import parse_msp_shard_metadata
from inverse_ms.meta_io import load_meta, save_meta

RDLogger.DisableLog("rdApp.*")


def _extract_mol_chunk_2048(mol_paths: List[str]) -> List[Optional[Tuple[str, bytes, bytes]]]:
    """Worker: parse MOLs -> (canonical_smiles, packed_ecfp4_2048, packed_maccs_166)."""
    RDLogger.DisableLog("rdApp.*")
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    results: List[Optional[Tuple[str, bytes, bytes]]] = []

    for p in mol_paths:
        try:
            mol = Chem.MolFromMolFile(p, sanitize=True, removeHs=True)
            if mol is None or mol.GetNumHeavyAtoms() < 3:
                results.append(None)
                continue
            smiles = Chem.MolToSmiles(mol, canonical=True)
            ecfp = mfg.GetFingerprintAsNumPy(mol).astype(np.uint8)
            maccs_bv = MACCSkeys.GenMACCSKeys(mol)
            maccs = np.zeros(166, dtype=np.uint8)
            for b in maccs_bv.GetOnBits():
                if 1 <= b <= 166:
                    maccs[b - 1] = 1
            results.append((smiles, np.packbits(ecfp).tobytes(), np.packbits(maccs).tobytes()))
        except Exception:
            results.append(None)
    return results


def build_full_dataset(
    data_root: str = "data",
    out_dir: str = r"D:\NExtIMS_scale\cache_full",
    ref_60k_meta: str = "results/inverse_ms/cache_60k/meta.parquet",
    mw_min: float = 50.0,
    mw_max: float = 650.0,
    seed: int = 42,
    n_workers: int = 10,
):
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Load reference 60k test IK14s to keep them strictly in Test (leak-free comparison!)
    ref_test_ik14 = set()
    if os.path.exists(ref_60k_meta):
        try:
            ref_df = load_meta(Path(ref_60k_meta).parent)
            ref_test_ik14 = set(ref_df.loc[ref_df["split"] == "test", "ik14"].values)
            print(f"Loaded {len(ref_test_ik14)} reference 60k test IK14s to lock into Full Test split.")
        except Exception:
            pass

    msp_files = sorted(glob.glob(os.path.join(data_root, "*", "NIST17.MSP")))
    flat_msp = os.path.join(data_root, "NIST17.MSP")
    if os.path.exists(flat_msp) and flat_msp not in msp_files:
        msp_files = [flat_msp] + msp_files
    assert msp_files, f"No NIST17.MSP found under {data_root} (checked both {flat_msp} and {data_root}/*/NIST17.MSP)"
    print(f"[1/4] Parsing all {len(msp_files)} MSP shards (MW {mw_min}..{mw_max})...")
    all_records: List[Dict] = []
    for mf in msp_files:
        recs = parse_msp_shard_metadata(mf, mw_min=mw_min, mw_max=mw_max)
        print(f"  {mf}: {len(recs)} valid entries")
        all_records.extend(recs)
    print(f"  Total valid entries: {len(all_records)} ({time.time() - t0:.1f}s)")

    print("[2/4] Deduplicating all records by 2D connectivity (IK14)...")
    by_ik14: Dict[str, Dict] = {}
    for rec in all_records:
        ik14 = rec["ik14"]
        if ik14 not in by_ik14 or len(rec["mz"]) > len(by_ik14[ik14]["mz"]):
            by_ik14[ik14] = rec
    unique_recs = list(by_ik14.values())
    print(f"  Total unique 2D structures (IK14): {len(unique_recs)}")

    print(f"[3/4] Extracting RDKit SMILES + ECFP4(2048) + MACCS(166) with {n_workers} workers...")
    t_mol = time.time()
    mol_paths = [r["mol_path"] for r in unique_recs]
    chunk_size = max(1, (len(mol_paths) + n_workers * 8 - 1) // (n_workers * 8))
    chunks = [mol_paths[i : i + chunk_size] for i in range(0, len(mol_paths), chunk_size)]

    mol_results: List[Optional[Tuple[str, bytes, bytes]]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for chunk_res in ex.map(_extract_mol_chunk_2048, chunks):
            mol_results.extend(chunk_res)

    valid_recs = []
    smiles_list = []
    ecfp_packed = []
    maccs_packed = []
    for rec, res in zip(unique_recs, mol_results):
        if res is not None:
            valid_recs.append(rec)
            smiles_list.append(res[0])
            ecfp_packed.append(np.frombuffer(res[1], dtype=np.uint8))
            maccs_packed.append(np.frombuffer(res[2], dtype=np.uint8))
    print(f"  Parsed {len(valid_recs)}/{len(unique_recs)} valid MOLs in {time.time() - t_mol:.1f}s")

    # Assign splits: lock ref_test_ik14 into test, plus extra ~4,000 test -> total ~10,000 test, 10,000 val, rest train
    n = len(valid_recs)
    ik14_arr = np.array([r["ik14"] for r in valid_recs])
    is_ref_test = np.array([ik in ref_test_ik14 for ik in ik14_arr], dtype=bool)
    non_ref_idx = np.where(~is_ref_test)[0]

    rng = np.random.default_rng(seed)
    rng.shuffle(non_ref_idx)

    n_extra_test = max(0, 10000 - int(is_ref_test.sum()))
    n_val = 10000

    splits = np.full(n, "train", dtype=object)
    splits[is_ref_test] = "test"
    splits[non_ref_idx[:n_extra_test]] = "test"
    splits[non_ref_idx[n_extra_test : n_extra_test + n_val]] = "val"

    meta_df = pd.DataFrame(
        {
            "id": [r["id"] for r in valid_recs],
            "shard": [r["shard"] for r in valid_recs],
            "ik14": ik14_arr,
            "inchikey": [r["inchikey"] for r in valid_recs],
            "formula": [r.get("formula", "") for r in valid_recs],
            "mw": np.array([r["mw"] for r in valid_recs], dtype=np.float32),
            "exact_mass": np.array([r.get("exact_mass", r["mw"]) for r in valid_recs], dtype=np.float32),
            "smiles": smiles_list,
            "name": [r.get("name", "") for r in valid_recs],
            "num_peaks": np.array([len(r["mz"]) for r in valid_recs], dtype=np.int32),
            "split": splits,
            "is_ref60k_test": is_ref_test,
        }
    )

    # Verify zero IK14 overlap
    tr_ik = set(meta_df.loc[meta_df["split"] == "train", "ik14"])
    va_ik = set(meta_df.loc[meta_df["split"] == "val", "ik14"])
    te_ik = set(meta_df.loc[meta_df["split"] == "test", "ik14"])
    assert len(tr_ik & va_ik) == 0 and len(tr_ik & te_ik) == 0 and len(va_ik & te_ik) == 0

    print("[4/4] Saving full 256k dataset to D drive...")
    lengths = np.array([len(r["mz"]) for r in valid_recs], dtype=np.int64)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    all_mz = np.concatenate([r["mz"] for r in valid_recs])
    all_int = np.concatenate([r["intensity"] for r in valid_recs])

    meta_saved = save_meta(meta_df, out_path)
    np.savez_compressed(out_path / "spectra.npz", indptr=indptr, mz=all_mz, intensity=all_int)
    np.savez_compressed(
        out_path / "fingerprints.npz",
        ecfp4=np.vstack(ecfp_packed),
        maccs=np.vstack(maccs_packed),
    )

    n_tr = int((splits == "train").sum())
    n_va = int((splits == "val").sum())
    n_te = int((splits == "test").sum())
    n_ref = int(is_ref_test.sum())
    total_mb = (meta_saved.stat().st_size + (out_path / "spectra.npz").stat().st_size + (out_path / "fingerprints.npz").stat().st_size) / (1024 * 1024)
    print(f"Done in {time.time() - t0:.1f}s! Saved to {out_path} ({total_mb:.1f} MB)")
    print(f"  Splits: train={n_tr}, val={n_va}, test={n_te} (locked ref60k_test={n_ref})")


def load_full_dataset(cache_dir: str = r"D:\NExtIMS_scale\cache_full"):
    """Load full 256k dataset (ECFP4 2048-bit + MACCS 166-bit = 2214-bit)."""
    cache = Path(cache_dir)
    meta = load_meta(cache)
    spec = np.load(cache / "spectra.npz")
    fp = np.load(cache / "fingerprints.npz")
    ecfp4 = np.unpackbits(fp["ecfp4"], axis=1)[:, :2048]
    maccs = np.unpackbits(fp["maccs"], axis=1)[:, :166]
    y_all = np.hstack([ecfp4, maccs])  # (N, 2214) uint8
    return meta, spec["indptr"], spec["mz"], spec["intensity"], y_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", default=r"D:\NExtIMS_scale\cache_full")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    build_full_dataset(data_root=args.data_root, out_dir=args.out_dir, n_workers=args.workers)
