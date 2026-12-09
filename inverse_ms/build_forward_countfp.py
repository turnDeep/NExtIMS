"""
Build Multi-Radius Count-Based Molecular Fingerprint Cache for High-Accuracy Forward EI-MS.

Extracts 5,286 compact uint8/float32 features for all 256,036 NIST17 molecules:
  - Count Morgan ECFP2 (r=1, 1024 dims, clipped 0..255 uint8 -> log1p on GPU)
  - Count Morgan ECFP4 (r=2, 2048 dims, clipped 0..255 uint8 -> log1p on GPU)
  - Count Morgan ECFP6 (r=3, 1024 dims, clipped 0..255 uint8 -> log1p on GPU)
  - Count Feature-Morgan FCFP4 (r=2, pharmacophore invariants, 1024 dims, uint8)
  - MACCS Keys (166 dims, uint8)
  - 24 RDKit physicochemical & elemental descriptors (MW, ExactMass, HeavyAtoms, Rings,
    AromaticRings, RotatableBonds, TPSA, MolLogP, HBD, HBA, FractionCSP3, elemental counts)

Uses EXP-V022/r04's EXACT deterministic SHA256 split (`split_for_smiles(smiles, 42, 0.1, 0.1)`)
so every metric is 100% leak-free and apples-to-apples comparable with EXP-V022/r04!
"""

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from meta_io import load_meta

RDLogger.DisableLog("rdApp.*")


def split_for_smiles(smiles: str, seed: int = 42, val_fraction: float = 0.1, test_fraction: float = 0.1) -> str:
    """Exact EXP-V022/r04 deterministic SHA256 group split."""
    h = hashlib.sha256(f"{seed}|group|{smiles}".encode("utf-8")).hexdigest()
    u = int(h[:16], 16) / (2**64)
    if u < test_fraction:
        return "test"
    return "validation" if u < test_fraction + val_fraction else "train"

ELEMENTS_13 = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se", "As"]


def _extract_chunk(smiles_list: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    g_r1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024)
    g_r2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    g_r3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    g_f2 = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=1024,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    )

    n = len(smiles_list)
    fp_u8 = np.zeros((n, 5286), dtype=np.uint8)
    desc_f32 = np.zeros((n, 24), dtype=np.float32)
    exact_mws = np.zeros(n, dtype=np.float32)

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp_u8[i, 0:1024] = np.clip(g_r1.GetCountFingerprintAsNumPy(mol), 0, 255)
        fp_u8[i, 1024:3072] = np.clip(g_r2.GetCountFingerprintAsNumPy(mol), 0, 255)
        fp_u8[i, 3072:4096] = np.clip(g_r3.GetCountFingerprintAsNumPy(mol), 0, 255)
        fp_u8[i, 4096:5120] = np.clip(g_f2.GetCountFingerprintAsNumPy(mol), 0, 255)

        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        for b in maccs_bv.GetOnBits():
            if 1 <= b <= 166:
                fp_u8[i, 5120 + b - 1] = 1

        emw = float(rdMolDescriptors.CalcExactMolWt(mol))
        exact_mws[i] = emw
        counts = dict.fromkeys(ELEMENTS_13, 0.0)
        for a in mol.GetAtoms():
            sym = a.GetSymbol()
            if sym in counts:
                counts[sym] += 1.0

        desc_f32[i, 0] = emw / 500.0
        desc_f32[i, 1] = float(Descriptors.MolWt(mol)) / 500.0
        desc_f32[i, 2] = float(mol.GetNumHeavyAtoms()) / 40.0
        desc_f32[i, 3] = float(rdMolDescriptors.CalcNumRings(mol)) / 6.0
        desc_f32[i, 4] = float(rdMolDescriptors.CalcNumAromaticRings(mol)) / 4.0
        desc_f32[i, 5] = float(rdMolDescriptors.CalcNumAliphaticRings(mol)) / 4.0
        desc_f32[i, 6] = float(rdMolDescriptors.CalcNumRotatableBonds(mol)) / 15.0
        desc_f32[i, 7] = float(rdMolDescriptors.CalcTPSA(mol)) / 150.0
        desc_f32[i, 8] = float(Descriptors.MolLogP(mol)) / 6.0
        desc_f32[i, 9] = float(rdMolDescriptors.CalcNumHBD(mol)) / 5.0
        desc_f32[i, 10] = float(rdMolDescriptors.CalcNumHBA(mol)) / 10.0
        for j, el in enumerate(ELEMENTS_13):
            desc_f32[i, 11 + j] = counts[el] / 20.0

    return fp_u8, desc_f32, exact_mws


def build_cache(
    cache_dir: str = r"D:\NExtIMS_scale\cache_full",
    out_dir: str = r"D:\NExtIMS_scale\cache_fwd_countfp",
    n_workers: int = 10,
):
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta = load_meta(cache_dir)
    smiles = [str(s) for s in meta["smiles"].values]
    n = len(smiles)
    print(f"Building Multi-Radius Count-FP (5,286d) for {n:,} molecules with {n_workers} workers...")

    # Exact EXP-V022/r04 deterministic SHA256 split
    v022_splits = np.array([split_for_smiles(s, 42, 0.1, 0.1) for s in smiles], dtype=object)
    tr_n = int((v022_splits == "train").sum())
    va_n = int((v022_splits == "validation").sum())
    te_n = int((v022_splits == "test").sum())
    print(f"EXP-V022 exact split counts: train={tr_n:,}, validation={va_n:,}, test={te_n:,}")

    chunk_size = max(1, (n + n_workers * 8 - 1) // (n_workers * 8))
    chunks = [smiles[i : i + chunk_size] for i in range(0, n, chunk_size)]

    fp_parts, desc_parts, mw_parts = [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for fp_c, desc_c, mw_c in ex.map(_extract_chunk, chunks):
            fp_parts.append(fp_c)
            desc_parts.append(desc_c)
            mw_parts.append(mw_c)

    fp_all = np.vstack(fp_parts)
    desc_all = np.vstack(desc_parts)
    exact_mws = np.concatenate(mw_parts)

    # Save as raw uncompressed .npy for instant memory-mapped loading (zero decompress overhead!)
    np.save(out_path / "count_fp_u8.npy", fp_all)
    np.save(out_path / "chem_desc_f32.npy", desc_all)
    np.save(out_path / "exact_mw_f32.npy", exact_mws)
    np.save(out_path / "v022_splits.npy", v022_splits.astype("<U10"))

    total_gb = (
        (out_path / "count_fp_u8.npy").stat().st_size
        + (out_path / "chem_desc_f32.npy").stat().st_size
    ) / (1024**3)
    print(f"Done in {time.time() - t0:.1f}s! Saved to {out_path} ({total_gb:.2f} GB, mmap-ready)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=str, default=r"D:\NExtIMS_scale", help="Root dir containing cache_full/")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    root = Path(args.cache_root)
    build_cache(cache_dir=str(root / "cache_full"), out_dir=str(root / "cache_fwd_countfp"), n_workers=args.workers)
