"""
Leak-free NIST17 MSP + MOL data pipeline for Inverse MS (Spectrum -> Structure).

Design principles:
- Scans all 7 MSP shards (spanning full MW range 50..650).
- Prevents data leakage by grouping on 2D structure connectivity (InChIKey[:14]).
- Uses multiprocessing for fast RDKit MOL parsing and fingerprint extraction.
- Stores compact bitpacked fingerprints + CSR sparse spectra (< 30 MB on disk).
"""

import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")


def parse_msp_shard_metadata(
    msp_path: str,
    mw_min: float = 50.0,
    mw_max: float = 650.0,
    min_peaks: int = 5,
) -> List[Dict]:
    """Fast streaming parser for a single NIST17.MSP shard."""
    shard_dir = os.path.dirname(msp_path)
    mol_dir = os.path.join(shard_dir, "NIST17.MOL")
    if not os.path.isdir(mol_dir):
        alt_mol_dir = os.path.join(shard_dir, "mol_files")
        if os.path.isdir(alt_mol_dir):
            mol_dir = alt_mol_dir
    shard_name = os.path.basename(shard_dir) or "root"

    records = []
    cur: Dict = {}
    reading_peaks = False
    mzs: List[int] = []
    ints: List[int] = []

    def finalize(rec: Dict, mz_list: List[int], int_list: List[int]):
        if not rec:
            return
        ik = rec.get("inchikey", "")
        mw = rec.get("mw", -1.0)
        rec_id = rec.get("id", "")
        if (
            len(ik) >= 14
            and mw_min <= mw <= mw_max
            and len(mz_list) >= min_peaks
            and rec_id
        ):
            mol_path = os.path.join(mol_dir, f"ID{rec_id}.MOL")
            if not os.path.exists(mol_path):
                mol_path = os.path.join(mol_dir, f"{rec_id}.MOL")
            if os.path.exists(mol_path):
                rec["ik14"] = ik[:14]
                rec["shard"] = shard_name
                rec["mol_path"] = mol_path
                rec["mz"] = np.asarray(mz_list, dtype=np.uint16)
                rec["intensity"] = np.asarray(int_list, dtype=np.uint16)
                records.append(rec)

    with open(msp_path, "r", encoding="latin-1") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("Name:"):
                finalize(cur, mzs, ints)
                cur = {"name": s.split(":", 1)[1].strip()}
                reading_peaks = False
                mzs, ints = [], []
            elif reading_peaks:
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        mz_val = int(round(float(parts[0])))
                        int_val = int(round(float(parts[1])))
                        if 0 < mz_val < 65535 and int_val > 0:
                            mzs.append(mz_val)
                            ints.append(min(int_val, 65535))
                    except ValueError:
                        pass
            elif s.startswith("InChIKey:"):
                cur["inchikey"] = s.split(":", 1)[1].strip()
            elif s.startswith("Formula:"):
                cur["formula"] = s.split(":", 1)[1].strip()
            elif s.startswith("MW:"):
                try:
                    cur["mw"] = float(s.split(":", 1)[1].strip())
                except ValueError:
                    cur["mw"] = -1.0
            elif s.startswith("ExactMass:"):
                try:
                    cur["exact_mass"] = float(s.split(":", 1)[1].strip())
                except ValueError:
                    cur["exact_mass"] = -1.0
            elif s.startswith("ID:"):
                cur["id"] = s.split(":", 1)[1].strip()
            elif s.startswith("Num peaks:") or s.startswith("Num Peaks:"):
                reading_peaks = True

    finalize(cur, mzs, ints)
    return records


def _extract_mol_chunk(mol_paths: List[str]) -> List[Optional[Tuple[str, bytes, bytes]]]:
    """Worker function: parse MOL files and return (canonical_smiles, packed_ecfp4, packed_maccs)."""
    RDLogger.DisableLog("rdApp.*")
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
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


def build_dataset(
    data_root: str = "data",
    out_dir: str = "results/inverse_ms/cache_60k",
    max_molecules: int = 60000,
    mw_min: float = 50.0,
    mw_max: float = 650.0,
    seed: int = 42,
    n_workers: int = 8,
) -> None:
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    msp_files = sorted(glob.glob(os.path.join(data_root, "*", "NIST17.MSP")))
    print(f"[1/4] Parsing {len(msp_files)} MSP shards (MW {mw_min}..{mw_max})...")

    all_records: List[Dict] = []
    for mf in msp_files:
        recs = parse_msp_shard_metadata(mf, mw_min=mw_min, mw_max=mw_max)
        print(f"  {mf}: {len(recs)} valid entries")
        all_records.extend(recs)

    print(f"  Total valid entries: {len(all_records)} ({time.time() - t0:.1f}s)")

    # Deduplicate by 2D connectivity (IK14): keep 1 representative spectrum per 2D structure
    # Choose the spectrum with the median/richest peak count (preferring >= 15 peaks)
    print("[2/4] Deduplicating by 2D structure (IK14) and sampling...")
    by_ik14: Dict[str, Dict] = {}
    for rec in all_records:
        ik14 = rec["ik14"]
        if ik14 not in by_ik14:
            by_ik14[ik14] = rec
        else:
            # Prefer spectrum with more peaks up to a reasonable richness
            if len(rec["mz"]) > len(by_ik14[ik14]["mz"]):
                by_ik14[ik14] = rec

    unique_recs = list(by_ik14.values())
    print(f"  Unique 2D structures (IK14): {len(unique_recs)}")

    rng = np.random.default_rng(seed)
    if max_molecules > 0 and len(unique_recs) > max_molecules:
        # Stratified-like uniform random sample across all shards (preserves MW & formula distribution)
        # Bonus: prioritize keeping isomer groups intact by sampling formulas or uniform over IK14.
        # Uniform random over IK14 preserves realistic isomer frequencies.
        idx = rng.choice(len(unique_recs), size=max_molecules, replace=False)
        idx.sort()
        selected = [unique_recs[i] for i in idx]
    else:
        selected = unique_recs

    print(f"  Selected {len(selected)} unique 2D molecules for processing.")

    # Parallel MOL parsing + fingerprint extraction
    print(f"[3/4] Extracting RDKit SMILES + ECFP4(1024) + MACCS(166) with {n_workers} workers...")
    t_mol = time.time()
    mol_paths = [r["mol_path"] for r in selected]
    chunk_size = max(1, (len(mol_paths) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [mol_paths[i : i + chunk_size] for i in range(0, len(mol_paths), chunk_size)]

    mol_results: List[Optional[Tuple[str, bytes, bytes]]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for chunk_res in ex.map(_extract_mol_chunk, chunks):
            mol_results.extend(chunk_res)

    valid_recs = []
    smiles_list = []
    ecfp_packed = []
    maccs_packed = []
    for rec, res in zip(selected, mol_results):
        if res is not None:
            valid_recs.append(rec)
            smiles_list.append(res[0])
            ecfp_packed.append(np.frombuffer(res[1], dtype=np.uint8))
            maccs_packed.append(np.frombuffer(res[2], dtype=np.uint8))

    print(
        f"  Parsed {len(valid_recs)}/{len(selected)} valid MOLs in {time.time() - t_mol:.1f}s"
    )

    # Leak-free IK14 split: Train 80% / Val 10% / Test 10%
    n = len(valid_recs)
    perm = rng.permutation(n)
    n_train = int(0.80 * n)
    n_val = int(0.10 * n)
    splits = np.empty(n, dtype=object)
    splits[perm[:n_train]] = "train"
    splits[perm[n_train : n_train + n_val]] = "val"
    splits[perm[n_train + n_val :]] = "test"

    # Build metadata table
    meta_df = pd.DataFrame(
        {
            "id": [r["id"] for r in valid_recs],
            "shard": [r["shard"] for r in valid_recs],
            "ik14": [r["ik14"] for r in valid_recs],
            "inchikey": [r["inchikey"] for r in valid_recs],
            "formula": [r.get("formula", "") for r in valid_recs],
            "mw": np.array([r["mw"] for r in valid_recs], dtype=np.float32),
            "exact_mass": np.array(
                [r.get("exact_mass", r["mw"]) for r in valid_recs], dtype=np.float32
            ),
            "smiles": smiles_list,
            "name": [r.get("name", "") for r in valid_recs],
            "num_peaks": np.array([len(r["mz"]) for r in valid_recs], dtype=np.int32),
            "split": splits,
        }
    )

    # Verify zero IK14 overlap between splits
    tr_ik = set(meta_df.loc[meta_df["split"] == "train", "ik14"])
    va_ik = set(meta_df.loc[meta_df["split"] == "val", "ik14"])
    te_ik = set(meta_df.loc[meta_df["split"] == "test", "ik14"])
    assert len(tr_ik & va_ik) == 0 and len(tr_ik & te_ik) == 0 and len(va_ik & te_ik) == 0

    # Save CSR spectra
    print("[4/4] Saving compact dataset artifacts...")
    lengths = np.array([len(r["mz"]) for r in valid_recs], dtype=np.int64)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    all_mz = np.concatenate([r["mz"] for r in valid_recs])
    all_int = np.concatenate([r["intensity"] for r in valid_recs])

    meta_file = out_path / "meta.parquet"
    spec_file = out_path / "spectra.npz"
    fp_file = out_path / "fingerprints.npz"

    meta_df.to_parquet(meta_file, index=False, compression="zstd")
    np.savez_compressed(spec_file, indptr=indptr, mz=all_mz, intensity=all_int)
    np.savez_compressed(
        fp_file,
        ecfp4=np.vstack(ecfp_packed),
        maccs=np.vstack(maccs_packed),
    )

    total_mb = sum(f.stat().st_size for f in [meta_file, spec_file, fp_file]) / (1024 * 1024)
    # Check isomer pool stats on test set
    formula_counts = meta_df["formula"].value_counts()
    test_f_counts = meta_df.loc[meta_df["split"] == "test", "formula"].map(formula_counts)
    n_iso_ge2 = int((test_f_counts >= 2).sum())
    n_iso_ge5 = int((test_f_counts >= 5).sum())

    print(f"Done in {time.time() - t0:.1f}s! Saved to {out_path} ({total_mb:.1f} MB total)")
    print(f"  Splits: train={n_train}, val={n_val}, test={n - n_train - n_val}")
    print(
        f"  Test molecules with >=2 same-formula candidates: {n_iso_ge2} "
        f"(>=5: {n_iso_ge5}, median candidates when >=2: {test_f_counts[test_f_counts >= 2].median():.0f})"
    )


def load_dataset(cache_dir: str = "results/inverse_ms/cache_60k"):
    """Load cached metadata, CSR spectra, and unpacked binary fingerprints."""
    cache = Path(cache_dir)
    meta = pd.read_parquet(cache / "meta.parquet")
    spec = np.load(cache / "spectra.npz")
    fp = np.load(cache / "fingerprints.npz")

    ecfp4 = np.unpackbits(fp["ecfp4"], axis=1)[:, :1024]
    maccs = np.unpackbits(fp["maccs"], axis=1)[:, :166]
    y_all = np.hstack([ecfp4, maccs])  # shape: (N, 1190), uint8

    return meta, spec["indptr"], spec["mz"], spec["intensity"], y_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", default="results/inverse_ms/cache_60k")
    parser.add_argument("--max-molecules", type=int, default=60000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(
        data_root=args.data_root,
        out_dir=args.out_dir,
        max_molecules=args.max_molecules,
        n_workers=args.workers,
        seed=args.seed,
    )
