"""
Stream PubChem CID-SMILES.gz and build a 100% leak-free pretraining dataset (400k unique 2D mols).

Strict anti-leakage guarantee:
  - Loads all NIST17 Val (10,000) and Test (10,000) InChIKey[:14] from D:/NExtIMS_scale/cache_full.
  - Rejects ANY PubChem molecule whose 2D connectivity (InChIKey[:14]) appears in NIST Val or Test!
  - Deduplicates by InChIKey[:14] within PubChem.
  - Filters to single-component organic molecules (no '.', MW 50..650, heavy atoms 3..45)
    encodable by the NIST17 V2 tokenizer (max_len <= 96, zero UNK tokens).
  - Extracts 2,214-bit FP (ECFP4 2048 + MACCS 166) + 5 analytical molecular proxies
    (MW/500, max_mz/500, N-parity, M+1 carbon proxy, M+2 Cl/Br/S/Si proxy) aligned to V2's 64-dim stats.
"""

import argparse
import gzip
import os
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

from inverse_ms.denovo_smiles import SmilesTokenizer

RDLogger.DisableLog("rdApp.*")

PUBCHEM_URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz"


def _process_smiles_chunk(args_tuple):
    smis, vocab, max_len = args_tuple
    RDLogger.DisableLog("rdApp.*")
    tok = SmilesTokenizer(vocab)
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []

    for smi in smis:
        if "." in smi or len(smi) > 120 or len(smi) < 3:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy < 3 or n_heavy > 45:
            continue
        mw = float(Descriptors.ExactMolWt(mol))
        if mw < 50.0 or mw > 650.0:
            continue
        try:
            can_smi = Chem.MolToSmiles(mol, canonical=True)
            ids = tok.encode(can_smi, max_len=max_len)
            if len(ids) > max_len or tok.unk_id in ids:
                continue
            ik14 = Chem.MolToInchiKey(mol)[:14]
        except Exception:
            continue

        # Compute 2,214-bit FP (bitpacked)
        ecfp = mfg.GetFingerprintAsNumPy(mol).astype(np.uint8)
        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        maccs = np.zeros(166, dtype=np.uint8)
        for b in maccs_bv.GetOnBits():
            if 1 <= b <= 166:
                maccs[b - 1] = 1
        fp_packed = np.packbits(np.concatenate([ecfp, maccs])).tobytes()

        # Analytical proxies for 5 key spectrum stats: [mw/500, n_N%2, m1_proxy, m2_proxy]
        nC = nN = nCl = nBr = nS = nSi = 0
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym == "C":
                nC += 1
            elif sym == "N":
                nN += 1
            elif sym == "Cl":
                nCl += 1
            elif sym == "Br":
                nBr += 1
            elif sym == "S":
                nS += 1
            elif sym == "Si":
                nSi += 1
        proxies = (
            mw / 500.0,
            float(nN & 1),
            min(0.011 * nC, 2.0),
            min(0.32 * nCl + 0.98 * nBr + 0.044 * nS + 0.034 * nSi, 2.0),
        )
        seq = np.zeros(max_len, dtype=np.uint8)
        seq[: len(ids)] = ids
        out.append((ik14, fp_packed, seq.tobytes(), proxies))
    return out


def build_pubchem_dataset(
    target_molecules: int = 400000,
    max_raw_lines: int = 900000,
    out_dir: str = r"D:\NExtIMS_scale\pubchem_400k",
    nist_cache_dir: str = r"D:\NExtIMS_scale\cache_full",
    tokenizer_path: str = r"D:\NExtIMS_scale\exp_denovo_v2\tokenizer.json",
    n_workers: int = 10,
    max_len: int = 96,
):
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Load forbidden IK14s (ALL NIST17 Val + Test molecules -> 0% leakage!)
    nist_meta = pd.read_parquet(Path(nist_cache_dir) / "meta.parquet")
    forbidden_ik14: Set[str] = set(
        nist_meta.loc[nist_meta["split"].isin(["val", "test"]), "ik14"].values
    )
    nist_train_ik14: Set[str] = set(
        nist_meta.loc[nist_meta["split"] == "train", "ik14"].values
    )
    print(f"[1/3] Loaded {len(forbidden_ik14):,} forbidden NIST Val+Test IK14s (zero leakage guard).")

    tok = SmilesTokenizer.load(tokenizer_path)
    vocab = tok.vocab

    # 2. Stream raw SMILES from PubChem CID-SMILES.gz
    print(f"[2/3] Streaming up to {max_raw_lines:,} lines from PubChem CID-SMILES.gz...")
    t_dl = time.time()
    raw_smiles: List[str] = []
    req = urllib.request.Request(PUBCHEM_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        gz = gzip.GzipFile(fileobj=resp)
        for i in range(max_raw_lines):
            line = gz.readline()
            if not line:
                break
            parts = line.decode("utf-8", errors="ignore").strip().split("\t")
            if len(parts) >= 2:
                smi = parts[1]
                if "." not in smi and 3 <= len(smi) <= 120:
                    raw_smiles.append(smi)
    print(f"  Streamed {len(raw_smiles):,} candidate single-component SMILES in {time.time() - t_dl:.1f}s")

    # 3. Parallel RDKit validation + FP extraction + IK14 deduplication & leak filtering
    print(f"[3/3] Extracting 2,214-bit FPs & filtering with {n_workers} workers...")
    t_proc = time.time()
    chunk_size = max(1, (len(raw_smiles) + n_workers * 8 - 1) // (n_workers * 8))
    chunks = [(raw_smiles[i : i + chunk_size], vocab, max_len) for i in range(0, len(raw_smiles), chunk_size)]

    seen_ik14: Set[str] = set()
    fps_packed = []
    seqs_bytes = []
    proxies_list = []
    skipped_leak = 0
    overlap_train = 0

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res_chunk in ex.map(_process_smiles_chunk, chunks):
            for ik14, fp_b, seq_b, prox in res_chunk:
                if ik14 in forbidden_ik14:
                    skipped_leak += 1
                    continue
                if ik14 in seen_ik14:
                    continue
                seen_ik14.add(ik14)
                if ik14 in nist_train_ik14:
                    overlap_train += 1
                fps_packed.append(np.frombuffer(fp_b, dtype=np.uint8))
                seqs_bytes.append(np.frombuffer(seq_b, dtype=np.uint8))
                proxies_list.append(prox)
                if len(fps_packed) >= target_molecules:
                    break
            if len(fps_packed) >= target_molecules:
                break

    assert len(seen_ik14 & forbidden_ik14) == 0, "LEAKAGE DETECTED!"

    n_final = len(fps_packed)
    fp_arr = np.vstack(fps_packed)
    seq_arr = np.vstack(seqs_bytes)
    prox_arr = np.asarray(proxies_list, dtype=np.float32)

    np.savez_compressed(
        out_path / "pubchem_pretrain.npz",
        fp_packed=fp_arr,
        seqs=seq_arr,
        proxies=prox_arr,
    )
    size_mb = (out_path / "pubchem_pretrain.npz").stat().st_size / (1024 * 1024)
    print(
        f"Done in {time.time() - t0:.1f}s! Saved {n_final:,} unique PubChem molecules to {out_path} ({size_mb:.1f} MB)\n"
        f"  Excluded NIST Val+Test leaks: {skipped_leak:,} (verified overlap = 0)\n"
        f"  Novel molecules NOT in NIST17 Train: {n_final - overlap_train:,} ({(n_final - overlap_train)/max(1,n_final)*100:.1f}%)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=400000)
    parser.add_argument("--max-lines", type=int, default=900000)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    build_pubchem_dataset(target_molecules=args.target, max_raw_lines=args.max_lines, n_workers=args.workers)
