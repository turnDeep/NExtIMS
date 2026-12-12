"""
NExtIMS: Step 1 vs Step 2 Chemical-Plausibility-Guided GraphGA Verification
===========================================================================
Compares on 100% DOUBLE-UNSEEN 400 NIST17 test molecules (unseen by Peak2Graph,
ChemDiff-Editor, AND SR-MGT v1!) + Real Shimadzu GC-MS (delta9-THCO & HHCH):

  - Arm 0 (Baseline v2.1):
      ChemDiff-Editor (Neural Only) vs + Unfiltered GraphGA Gen 2 + Pure SR-MGT v1
  - Arm 1 (Step 1 — NIST17 Train Only, 0 Neural Training):
      No-Dearomatization GraphGA + NIST17 Train Radius-2 Substructure Realness Pruning (Gen 3)
  - Arm 2 (Step 2 — ChEMBL 37 + COCONUT 2.0 Real-Molecule Plausibility Critic):
      Trains a lightweight (< 5 MB, offline-ready, local-environment-only!) ChemPlausibilityNet
      on ~400k real synthetic (ChEMBL) + plant/natural-product (COCONUT) + NIST17 Train molecules
      (strictly excluding all test & real-case InChIKeys -> 0% leak!) vs GraphGA-mutated
      "Frankenstein" negatives, then uses it to prune GraphGA every generation (Gen 3)!

ZERO PubChem lookup at inference, ZERO domain rules, ZERO fixed multi-model fusion ratios!
Auto-saves checkpoints & JSON after every arm for seamless Colab resume.
"""

import argparse
import gzip
import json
import math
import os
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from compare_ratio_free_a_vs_b import canonicalize_tautomer, dense_to_hybrid_peaks_single
from eval_universal_graph_search import _try_sanitize_canon, universal_atomic_neighbors
from train_chemdiff_editor import ChemDiffEditor
from train_rag_mol_editor import (
    DualOracleScorer,
    Peak2GraphLIv3,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
)

# ==================== Real Shimadzu GC-MS Benchmark B ====================
SPEC1_PEAKS = [
    (39.00, 3.57), (41.00, 20.90), (42.05, 4.01), (43.00, 71.18), (44.00, 1.93), (53.05, 3.89), (55.05, 8.36),
    (65.05, 2.98), (67.05, 6.14), (69.10, 7.98), (77.05, 7.08), (79.10, 6.05), (81.10, 10.72), (91.05, 11.30),
    (93.05, 4.18), (95.10, 6.99), (105.10, 7.38), (107.10, 4.99), (109.10, 2.72), (115.05, 6.81), (119.10, 4.36),
    (121.10, 3.09), (128.10, 6.40), (129.10, 4.80), (131.10, 3.35), (133.10, 3.65), (141.10, 4.44), (145.10, 3.19),
    (147.10, 4.49), (153.10, 3.34), (161.10, 3.31), (165.10, 5.39), (173.10, 3.32), (174.10, 6.46), (175.10, 4.54),
    (187.10, 3.74), (193.10, 4.07), (201.10, 5.74), (213.05, 3.36), (217.10, 2.66), (228.15, 2.45), (231.15, 17.91),
    (232.15, 3.21), (243.15, 13.49), (244.15, 2.94), (257.15, 3.15), (258.20, 4.32), (271.20, 10.40), (272.20, 2.45),
    (285.20, 5.57), (296.25, 2.83), (297.25, 100.00), (298.25, 22.09), (299.25, 20.35), (300.20, 4.13), (313.25, 28.78),
    (314.25, 11.29), (315.25, 2.00), (341.25, 1.71), (356.25, 5.72), (357.25, 1.40),
]
SPEC2_PEAKS = [
    (29.10, 19.08), (39.10, 5.09), (41.10, 40.44), (42.15, 3.79), (43.10, 55.32), (53.10, 5.70), (55.10, 26.32),
    (57.10, 6.21), (65.05, 3.74), (67.10, 12.42), (69.10, 21.81), (77.10, 9.44), (79.10, 10.50), (81.10, 20.27),
    (83.10, 3.64), (91.10, 13.55), (93.10, 11.70), (95.10, 10.77), (105.10, 5.44), (107.10, 14.04), (108.10, 4.22),
    (109.10, 15.01), (115.10, 6.14), (121.15, 19.54), (122.15, 5.10), (123.10, 25.67), (124.10, 9.67), (131.10, 4.56),
    (133.10, 4.53), (135.15, 6.63), (136.10, 29.97), (137.15, 13.87), (145.10, 4.51), (147.10, 9.66), (149.10, 13.53),
    (150.10, 10.28), (160.10, 5.73), (161.10, 10.08), (163.10, 7.93), (173.10, 5.32), (174.10, 7.80), (175.10, 7.30),
    (177.15, 4.10), (178.10, 4.00), (187.10, 4.68), (191.20, 8.74), (203.10, 5.49), (207.10, 60.07), (208.10, 9.13),
    (221.15, 5.59), (231.15, 6.47), (245.15, 22.31), (246.15, 4.58), (247.20, 16.54), (259.25, 10.39), (260.20, 100.00),
    (261.20, 20.74), (273.20, 12.64), (274.25, 7.83), (287.25, 83.59), (288.25, 29.32), (289.25, 4.72), (315.30, 6.59),
    (330.30, 62.95), (331.25, 14.69), (332.25, 1.97),
]
REAL_CASES = [
    ("delta9-THCO (C23H32O3, MW 356)", SPEC1_PEAKS, "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"),
    ("HHCH (C22H34O2, MW 330)", SPEC2_PEAKS, "CCCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)CC21"),
]

_MZ_W10 = np.arange(1, 1001, dtype=np.float32) / 100.0


def score_ss_w10(pred: np.ndarray, obs: np.ndarray) -> float:
    eps = 1e-8
    ps = np.sqrt(np.maximum(pred, 0.0)) * _MZ_W10
    os_ = np.sqrt(np.maximum(obs, 0.0)) * _MZ_W10
    return float(np.dot(ps / (np.linalg.norm(ps) + eps), os_ / (np.linalg.norm(os_) + eps)))


# ==================== Universal Safe GraphGA (No-Dearomatization + Regio-Isomer Moves) ====================
def safe_universal_neighbors(
    smi: str,
    est_mw: float,
    seen_iks: Set[str],
    max_mw_diff: float = 18.0,
) -> List[Tuple[str, str, float]]:
    """
    Universal atomic/bond graph neighbors with ONE universal organic stability guard:
    NEVER destroys an existing aromatic ring (no dearomatization!).
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    parent_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    raw = universal_atomic_neighbors(smi, est_mw, seen_iks, max_mw_diff=max_mw_diff)
    out = []
    for csmi, ik, mw in raw:
        m = Chem.MolFromSmiles(csmi)
        if m is None:
            continue
        if parent_arom > 0 and rdMolDescriptors.CalcNumAromaticRings(m) < parent_arom:
            continue
        out.append((csmi, ik, mw))
    return out


# ==================== Step 1: NIST17 Train Local-Environment Realness Prior ====================
_MGEN_R2_SPARSE = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=False)


def _count_r2_envs_chunk(smiles_list: List[str]) -> Counter:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=False)
    cnt: Counter = Counter()
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = gen.GetSparseCountFingerprint(m)
        for bid in fp.GetNonzeroElements().keys():
            cnt[bid] += 1
    return cnt


class NIST17SubstructurePrior:
    """Zero-training chemical plausibility scorer based ONLY on NIST17 Train local environments."""

    def __init__(self, env_counts: Dict[int, int]):
        self.env_counts = env_counts

    def score_smiles(self, smi: str) -> Tuple[float, float]:
        """Returns (mean_log_freq, unseen_frac) over radius-2 local chemical environments."""
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return 0.0, 1.0
        nz = _MGEN_R2_SPARSE.GetSparseCountFingerprint(m).GetNonzeroElements()
        if not nz:
            return 0.0, 1.0
        unseen = 0
        log_sum = 0.0
        for bid in nz.keys():
            c = self.env_counts.get(bid, 0)
            if c == 0:
                unseen += 1
            log_sum += math.log1p(c)
        n = len(nz)
        return log_sum / n, unseen / n


# ==================== Step 2: ChEMBL 37 + COCONUT 2.0 Local-Env Plausibility Critic ====================
_FP_R1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024, includeChirality=False)
_FP_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


def featurize_local_plausibility(smi: str) -> Optional[np.ndarray]:
    """
    Strictly LOCAL chemical-environment representation (3084 dims):
      - Radius-1 Morgan count FP (1024) + Radius-2 Morgan count FP (2048)
      - 12 general organic descriptors (rings, arom rings, fraction sp3, bridgeheads, spiro, etc.)
    Deliberately NO global memorization -> generalizes to novel combinations of valid chemistry!
    """
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() < 4:
        return None
    f1 = np.log1p(_FP_R1.GetCountFingerprintAsNumPy(m).astype(np.float32))
    f2 = np.log1p(_FP_R2.GetCountFingerprintAsNumPy(m).astype(np.float32))
    n_ha = max(1, m.GetNumHeavyAtoms())
    ri = m.GetRingInfo()
    small_rings = sum(1 for r in ri.AtomRings() if len(r) in (3, 4))
    large_rings = sum(1 for r in ri.AtomRings() if len(r) >= 8)
    desc = np.array([
        n_ha / 40.0,
        rdMolDescriptors.CalcNumRings(m) / 6.0,
        rdMolDescriptors.CalcNumAromaticRings(m) / 4.0,
        rdMolDescriptors.CalcNumAliphaticRings(m) / 4.0,
        rdMolDescriptors.CalcFractionCSP3(m),
        rdMolDescriptors.CalcNumRotatableBonds(m) / 15.0,
        rdMolDescriptors.CalcNumBridgeheadAtoms(m) / 4.0,
        rdMolDescriptors.CalcNumSpiroAtoms(m) / 4.0,
        rdMolDescriptors.CalcNumHeteroatoms(m) / n_ha,
        rdMolDescriptors.CalcTPSA(m) / 150.0,
        small_rings / 4.0,
        large_rings / 4.0,
    ], dtype=np.float32)
    return np.concatenate([f1, f2, desc])


def _featurize_batch_chunk(smiles_list: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    RDLogger.DisableLog("rdApp.*")
    feats, ok_idx = [], []
    for i, s in enumerate(smiles_list):
        v = featurize_local_plausibility(s)
        if v is not None:
            feats.append(v)
            ok_idx.append(i)
    if not feats:
        return np.zeros((0, 3084), dtype=np.float16), np.zeros((0,), dtype=np.int32)
    return np.asarray(feats, dtype=np.float16), np.asarray(ok_idx, dtype=np.int32)


def _generate_graphga_negatives_chunk(args_tuple) -> List[str]:
    """Generate realistic hard-negative 'Frankenstein' mutants by applying 1..2 GraphGA ops to real mols."""
    RDLogger.DisableLog("rdApp.*")
    smis, real_ik_set, seed_val = args_tuple
    rng = np.random.default_rng(seed_val)
    negs = []
    for smi in smis:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumHeavyAtoms() < 6 or m.GetNumHeavyAtoms() > 42:
            continue
        mw = float(Descriptors.ExactMolWt(m))
        cur = smi
        steps = 1 if rng.random() < 0.65 else 2
        cand = None
        for _ in range(steps):
            nbrs = universal_atomic_neighbors(cur, mw, set(), max_mw_diff=24.0)
            if not nbrs:
                break
            pick = nbrs[int(rng.integers(0, len(nbrs)))]
            cur = pick[0]
            cand = pick
        if cand is not None and cand[1] not in real_ik_set:
            negs.append(cand[0])
    return negs


class ChemPlausibilityNet(nn.Module):
    """Lightweight (< 5 MB) Local-Environment Chemical Plausibility Critic."""

    def __init__(self, in_dim: int = 3084, hidden: int = 384, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def score_batch(self, smiles_list: List[str], device: torch.device) -> np.ndarray:
        feats, idx = [], []
        for i, s in enumerate(smiles_list):
            v = featurize_local_plausibility(s)
            if v is not None:
                feats.append(v)
                idx.append(i)
        out = np.zeros(len(smiles_list), dtype=np.float32)
        if not feats:
            return out
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(device)
        probs = torch.sigmoid(self(x)).cpu().numpy()
        for i, p in zip(idx, probs):
            out[i] = float(p)
        return out


def download_and_sample_chembl_coconut(
    cache_dir: Path,
    exclude_iks: Set[str],
    n_chembl: int = 180000,
    n_coconut: int = 120000,
) -> Tuple[List[str], Set[str]]:
    """Downloads ChEMBL latest chemreps + COCONUT 2.0 CSV and extracts leak-free real SMILES."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    pos_smis: List[str] = []
    all_real_iks: Set[str] = set()

    # 1. ChEMBL latest chemreps (~2.5M real synthesized organic compounds)
    chembl_gz = cache_dir / "chembl_chemreps.txt.gz"
    if not chembl_gz.exists():
        print("  Downloading ChEMBL latest chemreps.txt.gz from EBI FTP...", flush=True)
        html = urllib.request.urlopen("https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/", timeout=30).read().decode("utf-8", "ignore")
        m = sorted(set(re.findall(r"chembl_\d+_chemreps\.txt\.gz", html)))
        url = f"https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/{m[-1]}"
        print(f"    URL: {url}", flush=True)
        urllib.request.urlretrieve(url, chembl_gz)

    chembl_pool = []
    with gzip.open(chembl_gz, "rt", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            smi, ik = parts[1], parts[3][:14]
            if not smi or "." in smi or len(smi) > 100 or len(smi) < 6:
                continue
            if ik in exclude_iks:
                continue
            all_real_iks.add(ik)
            chembl_pool.append(smi)
    if len(chembl_pool) > n_chembl:
        idx = rng.choice(len(chembl_pool), size=n_chembl, replace=False)
        pos_smis.extend([chembl_pool[i] for i in idx])
    else:
        pos_smis.extend(chembl_pool)
    print(f"  ChEMBL loaded: {len(chembl_pool):,} total valid -> sampled {min(len(chembl_pool), n_chembl):,} (0% test leak!)", flush=True)
    del chembl_pool

    # 2. COCONUT 2.0 (~695k real natural products / plant biosynthesis compounds)
    coco_zip = cache_dir / "coconut_2.0.csv.zip"
    if not coco_zip.exists():
        url_coco = "https://zenodo.org/api/records/13897048/files/coconut-10-2024.csv.zip/content"
        print(f"  Downloading COCONUT 2.0 natural products DB from Zenodo ({url_coco})...", flush=True)
        urllib.request.urlretrieve(url_coco, coco_zip)

    coco_pool = []
    with zipfile.ZipFile(coco_zip, "r") as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(csv_name, "r") as raw_f:
            import csv, io
            reader = csv.DictReader(io.TextIOWrapper(raw_f, encoding="utf-8", errors="ignore"))
            smi_col = "canonical_smiles" if "canonical_smiles" in (reader.fieldnames or []) else "smiles"
            ik_col = "standard_inchi_key" if "standard_inchi_key" in (reader.fieldnames or []) else None
            for row in reader:
                smi = (row.get(smi_col) or "").strip()
                if not smi or "." in smi or len(smi) > 110 or len(smi) < 6:
                    continue
                ik = (row.get(ik_col) or "")[:14] if ik_col else ""
                if ik and ik in exclude_iks:
                    continue
                if ik:
                    all_real_iks.add(ik)
                coco_pool.append(smi)
    if len(coco_pool) > n_coconut:
        idx = rng.choice(len(coco_pool), size=n_coconut, replace=False)
        pos_smis.extend([coco_pool[i] for i in idx])
    else:
        pos_smis.extend(coco_pool)
    print(f"  COCONUT 2.0 loaded: {len(coco_pool):,} total valid -> sampled {min(len(coco_pool), n_coconut):,} (0% test leak!)", flush=True)
    del coco_pool
    return pos_smis, all_real_iks


def train_or_load_step2_critic(
    out_dir: Path,
    cache_dir: Path,
    nist_train_smis: List[str],
    exclude_iks: Set[str],
    device: torch.device,
) -> ChemPlausibilityNet:
    ckpt_path = out_dir / "chem_plausibility_critic.pt"
    critic = ChemPlausibilityNet(in_dim=3084, hidden=384, dropout=0.25).to(device)
    if ckpt_path.exists():
        print(f"  [Skip] Loaded existing Step 2 ChemPlausibilityNet: {ckpt_path}", flush=True)
        critic.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        critic.eval()
        return critic

    t_c = time.time()
    print("\n=== [Step 2 Train] Building ChEMBL 37 + COCONUT 2.0 + NIST17 Plausibility Critic ===", flush=True)
    ext_pos, all_real_iks = download_and_sample_chembl_coconut(cache_dir, exclude_iks, n_chembl=180000, n_coconut=120000)

    # Add 100k NIST17 Train real molecules
    rng = np.random.default_rng(42)
    nist_sample = [nist_train_smis[i] for i in rng.choice(len(nist_train_smis), size=min(100000, len(nist_train_smis)), replace=False)]
    for s in nist_sample:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            all_real_iks.add(Chem.MolToInchiKey(m)[:14])
    pos_smis = ext_pos + nist_sample
    print(f"  Total Real Positive Molecules: {len(pos_smis):,} (ChEMBL + COCONUT + NIST17 Train)", flush=True)

    # Generate ~250k hard negative 'Frankenstein' mutants via GraphGA on real molecules!
    n_workers = min(8, os.cpu_count() or 4)
    neg_seeds = [pos_smis[i] for i in rng.choice(len(pos_smis), size=min(280000, len(pos_smis)), replace=False)]
    cs = max(1, (len(neg_seeds) + n_workers - 1) // n_workers)
    jobs = [(neg_seeds[i : i + cs], all_real_iks, 1000 + i) for i in range(0, len(neg_seeds), cs)]
    neg_smis: List[str] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for chunk in ex.map(_generate_graphga_negatives_chunk, jobs):
            neg_smis.extend(chunk)
    print(f"  Generated {len(neg_smis):,} GraphGA hard-negative mutants in {time.time()-t_c:.1f}s!", flush=True)

    # Balance positives & negatives (cap at 240k each = 480k total for fast 2-min training)
    n_each = min(len(pos_smis), len(neg_smis), 240000)
    pos_use = [pos_smis[i] for i in rng.choice(len(pos_smis), size=n_each, replace=False)]
    neg_use = [neg_smis[i] for i in rng.choice(len(neg_smis), size=n_each, replace=False)]
    all_smis = pos_use + neg_use
    all_y = np.concatenate([np.ones(n_each, dtype=np.float32), np.zeros(n_each, dtype=np.float32)])

    # Parallel featurization
    t_f = time.time()
    cs_f = max(1, (len(all_smis) + n_workers - 1) // n_workers)
    X_chunks, y_chunks = [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for offset, (xc, ok_i) in enumerate(ex.map(_featurize_batch_chunk, [all_smis[i : i + cs_f] for i in range(0, len(all_smis), cs_f)])):
            if len(xc) > 0:
                X_chunks.append(xc)
                base = offset * cs_f
                y_chunks.append(all_y[base + ok_i])
    X = np.concatenate(X_chunks, axis=0)
    y = np.concatenate(y_chunks, axis=0)
    print(f"  Featurized {len(X):,} molecules (3084 local-env dims) in {time.time()-t_f:.1f}s", flush=True)

    # 95% train / 5% val split
    perm = rng.permutation(len(X))
    n_va = int(0.05 * len(X))
    va_i, tr_i = perm[:n_va], perm[n_va:]
    opt = torch.optim.AdamW(critic.parameters(), lr=1.5e-3, weight_decay=1e-4)
    bs = 1024
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((len(tr_i) + bs - 1) // bs))
    best_acc = 0.0

    for ep in range(1, epochs + 1):
        critic.train()
        rng.shuffle(tr_i)
        loss_s = 0.0
        nb = 0
        for s in range(0, len(tr_i), bs):
            bi = tr_i[s : s + bs]
            xb = torch.from_numpy(X[bi].astype(np.float32)).to(device)
            yb = torch.from_numpy(y[bi]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(critic(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            loss_s += float(loss.item())
            nb += 1
        critic.eval()
        correct = 0
        with torch.no_grad():
            for s in range(0, len(va_i), bs):
                bi = va_i[s : s + bs]
                xb = torch.from_numpy(X[bi].astype(np.float32)).to(device)
                yb = torch.from_numpy(y[bi]).to(device)
                pred = (torch.sigmoid(critic(xb)) >= 0.5).float()
                correct += int((pred == yb).sum().item())
        acc = correct / len(va_i)
        mark = ""
        if acc > best_acc:
            best_acc = acc
            torch.save(critic.state_dict(), ckpt_path)
            mark = "*"
        print(f"  Critic Ep {ep:2d}/{epochs} | loss={loss_s/nb:.4f} | val_acc={acc*100:.2f}% {mark}", flush=True)

    critic.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    critic.eval()
    print(f"  Saved Step 2 ChemPlausibilityNet ({ckpt_path.stat().st_size/1e6:.2f} MB, val_acc={best_acc*100:.2f}%)!", flush=True)
    return critic


# ==================== Shared Evaluation Engine ====================
def run_arm(
    arm_name: str,
    mode: str,  # "baseline" | "step1_nist_prior" | "step2_chembl_coconut"
    editor: ChemDiffEditor,
    tok: SmilesTokenizer,
    scorer: DualOracleScorer,
    inv_model: Peak2GraphLIv3,
    tr_idx: np.ndarray,
    tr_tok: np.ndarray,
    tr_mg: torch.Tensor,
    mol_m0: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    te_eval: np.ndarray,
    smiles_arr: np.ndarray,
    device: torch.device,
    amp_dtype,
    step1_prior: Optional[NIST17SubstructurePrior] = None,
    step2_critic: Optional[ChemPlausibilityNet] = None,
) -> Dict:
    max_len = 92
    ga_gens = 2 if mode == "baseline" else 3
    max_per_gen = 160 if mode == "baseline" else 80

    def solve_one(obs_dense_1d: np.ndarray):
        obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
        q_pmz, q_pft, q_pmk = dense_to_hybrid_peaks_single(obs_norm)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            q_sg, q_st, q_aux = inv_model.spec_enc(
                torch.from_numpy(q_pmz[None]).to(device),
                torch.from_numpy(q_pft[None]).to(device),
                torch.from_numpy(q_pmk[None]).to(device),
                torch.from_numpy(obs_norm[None]).to(device),
            )
            top_tr_loc = torch.topk(torch.matmul(q_sg.float(), tr_mg.float().T).squeeze(0), k=4).indices.cpu().numpy()
        q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
        aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
        est_mw = estimate_mw_from_dense(obs_norm, aux_mw)

        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_norm[None], 4, axis=0)).to(device)
        s_den = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device)
        m_s_t = torch.from_numpy(mol_m0[seed_gi]).to(device)

        uniq: Dict[str, str] = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            r1_g = editor.sample_edits(s_ids, o_rep, s_den, m_s_t, greedy=True, n_samples=1)
            r1_s = editor.sample_edits(s_ids, o_rep, s_den, m_s_t, greedy=False, temperature=0.80, top_p=0.92, n_samples=12)
        for arr in (r1_g.cpu().numpy(), r1_s.cpu().numpy()):
            for row in arr:
                res = canonicalize_tautomer(tok.decode(row.tolist()))
                if res is not None and res[1] not in uniq:
                    uniq[res[1]] = res[0]
        if not uniq:
            return None, [], [], [], est_mw

        n_smis = list(uniq.values())
        _d1, fwd_n, _i1, pspec_n = scorer.score_candidates_for_query(n_smis, obs_norm, q_sg_np, q_st_np)

        # Round 2 neural self-refinement
        top3 = np.argsort(-fwd_n)[: min(3, len(n_smis))]
        r2_idx = [k for k in top3 if pspec_n[k] is not None]
        if r2_idx:
            r2_tok = np.zeros((len(r2_idx), max_len), dtype=np.int16)
            r2_ms = np.zeros(len(r2_idx), dtype=np.float32)
            r2_sden = np.zeros((len(r2_idx), 1000), dtype=np.float32)
            for ri, ki in enumerate(r2_idx):
                ids = tok.encode(n_smis[ki], max_len=max_len)
                r2_tok[ri, : len(ids)] = ids
                r2_ms[ri] = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(n_smis[ki])))
                r2_sden[ri] = pspec_n[ki]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                r2_s = editor.sample_edits(
                    torch.from_numpy(r2_tok).long().to(device),
                    torch.from_numpy(np.repeat(obs_norm[None], len(r2_idx), axis=0)).to(device),
                    torch.from_numpy(r2_sden).to(device),
                    torch.from_numpy(r2_ms).to(device),
                    greedy=False, temperature=0.75, top_p=0.90, n_samples=10,
                )
            for row in r2_s.cpu().numpy():
                res = canonicalize_tautomer(tok.decode(row.tolist()))
                if res is not None and res[1] not in uniq:
                    uniq[res[1]] = res[0]

        neu_iks, neu_smis = list(uniq.keys()), list(uniq.values())
        _dn, fwd_neu, _in, _ = scorer.score_candidates_for_query(neu_smis, obs_norm, q_sg_np, q_st_np)
        best_neural = neu_smis[int(np.argmax(fwd_neu))]

        # Stage 2b: GraphGA (Unfiltered vs Step 1 Prior Pruning vs Step 2 ChEMBL+COCONUT Critic Pruning!)
        expanded: Set[str] = set()
        form_cache: Dict[str, str] = {}
        nbr_fn = universal_atomic_neighbors if mode == "baseline" else safe_universal_neighbors
        for _gen in range(ga_gens):
            cands, iks = list(uniq.values()), list(uniq.keys())
            _dg, f_arr, i_arr, _ = scorer.score_candidates_for_query(cands, obs_norm, q_sg_np, q_st_np)
            for ik, sm in zip(iks, cands):
                if ik not in form_cache:
                    mf = Chem.MolFromSmiles(sm)
                    form_cache[ik] = rdMolDescriptors.CalcMolFormula(mf) if mf is not None else ""
            parents, used_forms = [], set()
            ord_f, ord_i = np.argsort(-f_arr), np.argsort(-i_arr)
            for ord_arr in (ord_f, ord_i):
                picked = 0
                for idx in ord_arr:
                    ik, fm = iks[idx], form_cache[iks[idx]]
                    if ik not in expanded and fm not in used_forms:
                        parents.append((ik, cands[idx]))
                        expanded.add(ik)
                        used_forms.add(fm)
                        picked += 1
                    if picked >= 2:
                        break
            if len(parents) < 4:
                for idx in ord_f:
                    ik = iks[idx]
                    if ik not in expanded:
                        parents.append((ik, cands[idx]))
                        expanded.add(ik)
                    if len(parents) >= 4:
                        break
            if not parents:
                break

            seen_iks = set(uniq.keys())
            new_pool: Dict[str, Tuple[str, float]] = {}
            for _pik, psmi in parents:
                for csmi, _cik, cmw in nbr_fn(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    cres = canonicalize_tautomer(csmi)
                    if cres is None:
                        continue
                    tc_smi, tc_ik = cres
                    if tc_ik not in seen_iks and tc_ik not in new_pool:
                        new_pool[tc_ik] = (tc_smi, abs(cmw - est_mw))

            if not new_pool:
                continue

            if mode == "baseline":
                chosen = sorted(new_pool.items(), key=lambda kv: kv[1][1])[:max_per_gen]
                for tc_ik, (tc_smi, _dm) in chosen:
                    uniq[tc_ik] = tc_smi
            elif mode == "step1_nist_prior" and step1_prior is not None:
                # Prune chemically implausible mutants using NIST17 Train local-env realness!
                scored = []
                for tc_ik, (tc_smi, dm) in new_pool.items():
                    mlf, unseen_f = step1_prior.score_smiles(tc_smi)
                    if unseen_f <= 0.12 and mlf >= 2.2:
                        scored.append((tc_ik, tc_smi, mlf, dm))
                scored.sort(key=lambda t: (-t[2], t[3]))
                for tc_ik, tc_smi, _mlf, _dm in scored[:max_per_gen]:
                    uniq[tc_ik] = tc_smi
            elif mode == "step2_chembl_coconut" and step2_critic is not None:
                # Prune synthetically/biosynthetically implausible mutants with ChEMBL+COCONUT Critic!
                items = list(new_pool.items())
                smis_chk = [v[0] for _, v in items]
                probs = step2_critic.score_batch(smis_chk, device)
                scored = []
                for (tc_ik, (tc_smi, dm)), pr in zip(items, probs):
                    if pr >= 0.45:
                        scored.append((tc_ik, tc_smi, float(pr), dm))
                scored.sort(key=lambda t: (-t[2], t[3]))
                for tc_ik, tc_smi, _pr, _dm in scored[:max_per_gen]:
                    uniq[tc_ik] = tc_smi

        # Stage 3: Pure SR-MGT v1 Final Ranking (ZERO fixed ratio!)
        # Also evaluate Stein-Scott w=1.0 on the exact same surviving plausible pool!
        all_iks, all_smis = list(uniq.keys()), list(uniq.values())
        _df, fwd_fin, _if, pspecs = scorer.score_candidates_for_query(all_smis, obs_norm, q_sg_np, q_st_np)
        ss_fin = np.array([score_ss_w10(ps, obs_norm) if ps is not None else -1.0 for ps in pspecs], dtype=np.float32)

        ord_base = np.argsort(-fwd_fin)
        ord_ss = np.argsort(-ss_fin)
        top5_base = [(all_smis[k], float(fwd_fin[k]), all_iks[k]) for k in ord_base[:5]]
        top5_ss = [(all_smis[k], float(ss_fin[k]), all_iks[k]) for k in ord_ss[:5]]
        return best_neural, top5_base, top5_ss, neu_iks, all_iks, est_mw

    t_ev = time.time()
    n_ex = n_form = n_pool = f_pool = 0
    f_ex = f_form = ss_ex = ss_form = 0
    n_tan, f_tan, ss_tan = [], [], []
    pool_sizes = []

    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        b_neu, t5_b, t5_s, neu_iks, all_iks, _emw = solve_one(obs)
        pool_sizes.append(len(all_iks))
        t_res = canonicalize_tautomer(smiles_arr[gi])
        true_mol = Chem.MolFromSmiles(t_res[0] if t_res else smiles_arr[gi])
        true_ik = Chem.MolToInchiKey(true_mol)[:14]
        true_form = rdMolDescriptors.CalcMolFormula(true_mol)
        true_mac = MACCSkeys.GenMACCSKeys(true_mol)

        if true_ik in neu_iks:
            n_pool += 1
        if true_ik in all_iks:
            f_pool += 1
        if b_neu is not None:
            mn = Chem.MolFromSmiles(b_neu)
            n_ex += int(Chem.MolToInchiKey(mn)[:14] == true_ik)
            n_form += int(rdMolDescriptors.CalcMolFormula(mn) == true_form)
            n_tan.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(mn)))
        else:
            n_tan.append(0.0)
        if t5_b:
            mb = Chem.MolFromSmiles(t5_b[0][0])
            f_ex += int(Chem.MolToInchiKey(mb)[:14] == true_ik)
            f_form += int(rdMolDescriptors.CalcMolFormula(mb) == true_form)
            f_tan.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(mb)))
        else:
            f_tan.append(0.0)
        if t5_s:
            ms = Chem.MolFromSmiles(t5_s[0][0])
            ss_ex += int(Chem.MolToInchiKey(ms)[:14] == true_ik)
            ss_form += int(rdMolDescriptors.CalcMolFormula(ms) == true_form)
            ss_tan.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(ms)))
        else:
            ss_tan.append(0.0)

        if (qi + 1) % 100 == 0:
            c = qi + 1
            print(
                f"  [{arm_name}] {c:3d}/{len(te_eval)} (avgPool={np.mean(pool_sizes):.0f}) | Neural={n_ex/c*100:.2f}% "
                f"| +GA(base)={f_ex/c*100:.2f}% | +GA(SS1.0)={ss_ex/c*100:.2f}% (Form={ss_form/c*100:.2f}%, Pool={f_pool/c*100:.1f}%, MACCS={np.mean(ss_tan):.4f}) "
                f"| {time.time()-t_ev:.0f}s",
                flush=True,
            )

    n_ev = len(te_eval)
    # Benchmark B: Real Shimadzu GC-MS 2 cases
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    real_res = []
    for cname, plist, tsmi in REAL_CASES:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        _bn, t5_b, t5_s, neu_iks, all_iks, est_mw = solve_one(obs)
        t_res = canonicalize_tautomer(tsmi)
        tmol = Chem.MolFromSmiles(t_res[0] if t_res else tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        tfp = ecfp_gen.GetFingerprint(tmol)

        def _fmt(t5):
            arr, rk_ex = [], None
            for rk, (sm, sc, ik) in enumerate(t5, 1):
                mol = Chem.MolFromSmiles(sm)
                ex = (ik == tik)
                if ex and rk_ex is None:
                    rk_ex = rk
                arr.append({
                    "rank": rk, "smiles": sm, "formula": rdMolDescriptors.CalcMolFormula(mol),
                    "score": sc, "maccs": DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol)),
                    "ecfp4": DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol)), "exact": ex,
                })
            return arr, rk_ex

        tb_l, rk_b = _fmt(t5_b)
        ts_l, rk_s = _fmt(t5_s)
        real_res.append({
            "target": cname,
            "pool_size": len(all_iks),
            "neural_in_pool": (tik in neu_iks),
            "final_in_pool": (tik in all_iks),
            "exact_rank_base": rk_b,
            "exact_rank_ss10": rk_s,
            "top5_base": tb_l,
            "top5_ss10": ts_l,
        })

    return {
        "avg_pool_size": float(np.mean(pool_sizes)),
        "neural_only": {"exact_top1": n_ex / n_ev, "formula_top1": n_form / n_ev, "pool_recall": n_pool / n_ev, "maccs_tan1": float(np.mean(n_tan))},
        "graphga_base_score": {"exact_top1": f_ex / n_ev, "formula_top1": f_form / n_ev, "pool_recall": f_pool / n_ev, "maccs_tan1": float(np.mean(f_tan))},
        "graphga_ss10_score": {"exact_top1": ss_ex / n_ev, "formula_top1": ss_form / n_ev, "pool_recall": f_pool / n_ev, "maccs_tan1": float(np.mean(ss_tan))},
        "real_gcms": real_res,
        "elapsed_sec": round(time.time() - t_ev, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="NExtIMS Step 1 vs Step 2 Plausibility-Guided GraphGA")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--srmgt-ckpt", type=str, required=True)
    parser.add_argument("--p2g-ckpt", type=str, required=True)
    parser.add_argument("--editor-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--ext-cache", type=str, default="/content/ext_chem_db")
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "plausibility_step1_vs_step2.json"
    results: Dict = json.loads(res_json.read_text(encoding="utf-8")) if res_json.exists() else {}

    def _save():
        res_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"=== [Init] Loading NIST17 + Strict DOUBLE-UNSEEN 400 Split ({device}, {amp_dtype}) ===", flush=True)
    data_root = Path(args.data_root)
    meta = pd.read_parquet(data_root / "cache_full" / "meta.parquet")
    smiles_arr = meta["smiles"].astype(str).to_numpy()
    inv_splits = meta["split"].to_numpy()
    fwd_splits = np.load(data_root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)

    # STRICT DOUBLE-UNSEEN: unseen by Peak2Graph, ChemDiff-Editor, AND SR-MGT v1!
    tr_idx = np.where(inv_splits == "train")[0]
    du_idx = np.where((inv_splits == "test") & (fwd_splits == "test"))[0]
    rng = np.random.default_rng(42)
    te_eval = rng.choice(du_idx, size=min(args.eval_n, len(du_idx)), replace=False)
    print(f"  Double-Unseen Test Pool = {len(du_idx):,} mols -> Evaluating n = {len(te_eval)} (0% leak on ALL models!)", flush=True)

    # Collect InChIKey[:14] of all evaluated test + real molecules to EXCLUDE from ChEMBL & COCONUT!
    exclude_iks: Set[str] = set()
    for gi in te_eval:
        m = Chem.MolFromSmiles(smiles_arr[gi])
        if m is not None:
            exclude_iks.add(Chem.MolToInchiKey(m)[:14])
    for _, _, tsmi in REAL_CASES:
        m = Chem.MolFromSmiles(tsmi)
        if m is not None:
            exclude_iks.add(Chem.MolToInchiKey(m)[:14])

    sp = np.load(data_root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
    mol_m0 = np.load(data_root / "cache_srmgt" / "mol_m0.npy").astype(np.float32)
    mol_form = np.load(data_root / "cache_srmgt" / "mol_formula.npy").astype(np.float32)
    mm = "r" if args.mmap else None
    fp_u8 = np.load(data_root / "cache_fwd_countfp" / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(data_root / "cache_fwd_countfp" / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(data_root / "cache_fwd_countfp" / "chem_desc_f32.npy").astype(np.float32)

    inv_model = Peak2GraphLIv3().to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    n_tr = len(tr_idx)
    tr_mg = torch.empty((n_tr, 512), dtype=torch.float16, device=device)
    with torch.no_grad():
        for s in range(0, n_tr, 512):
            e = min(n_tr, s + 512)
            idx = tr_idx[s:e]
            fp_x = torch.cat([
                torch.log1p(torch.from_numpy(np.array(fp_u8[idx])).to(device, dtype=torch.float32)),
                torch.log1p(torch.from_numpy(np.array(topo_u8[idx])).to(device, dtype=torch.float32)),
                torch.from_numpy(desc_f32[idx]).to(device),
                torch.from_numpy(mol_form[idx] / 20.0).to(device),
                torch.from_numpy((mol_m0[idx] / 500.0)[:, None]).to(device),
            ], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                mg, _ = inv_model.mol_enc(fp_x)
            tr_mg[s:e] = mg.to(torch.float16)

    ckpt_ed = torch.load(args.editor_ckpt, map_location=device, weights_only=False)
    tok = SmilesTokenizer()
    tok.itos = ckpt_ed["vocab"]
    tok.stoi = {t: i for i, t in enumerate(tok.itos)}
    max_len = 92
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids

    editor = ChemDiffEditor(vocab_size=len(tok), d_model=384, n_heads=8, ion_layers=3, enc_layers=3, dec_layers=6, max_len=max_len).to(device)
    editor.load_state_dict(ckpt_ed["state_dict"])
    editor.eval()

    srmgt = SRMGTVerifier().to(device)
    srmgt.load_state_dict(torch.load(args.srmgt_ckpt, map_location=device, weights_only=True))
    srmgt.eval()
    for p in srmgt.parameters():
        p.requires_grad_(False)
    scorer = DualOracleScorer(srmgt, inv_model, device, amp_dtype)

    # ==================== Arm 0: Baseline v2.1 (Unfiltered GraphGA) ====================
    if "arm0_baseline_unfiltered" not in results:
        print("\n=== [1/3] Arm 0: Baseline v2.1 (Unfiltered GraphGA Gen 2) on Double-Unseen 400 ===", flush=True)
        results["arm0_baseline_unfiltered"] = run_arm(
            "arm0_baseline", "baseline", editor, tok, scorer, inv_model,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, te_eval, smiles_arr, device, amp_dtype,
        )
        _save()
    else:
        print("\n=== [1/3] Skipping Arm 0 (already saved) ===")

    # ==================== Arm 1: Step 1 (NIST17 Train Local-Env Prior + No-Dearom GraphGA Gen 3) ====================
    if "arm1_step1_nist_prior" not in results:
        print("\n=== [2/3] Arm 1 (Step 1): Building NIST17 Train Local-Env Prior & Running Guided GraphGA Gen 3 ===", flush=True)
        t_p1 = time.time()
        n_workers = min(8, os.cpu_count() or 4)
        tr_smis = smiles_arr[tr_idx].tolist()
        cs = max(1, (len(tr_smis) + n_workers - 1) // n_workers)
        total_cnt: Counter = Counter()
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for c_part in ex.map(_count_r2_envs_chunk, [tr_smis[i : i + cs] for i in range(0, len(tr_smis), cs)]):
                total_cnt.update(c_part)
        prior1 = NIST17SubstructurePrior(dict(total_cnt))
        print(f"  Built NIST17 Train R2 env table ({len(total_cnt):,} unique envs) in {time.time()-t_p1:.1f}s!", flush=True)

        scorer.cache.clear()
        results["arm1_step1_nist_prior"] = run_arm(
            "arm1_step1_nist", "step1_nist_prior", editor, tok, scorer, inv_model,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, te_eval, smiles_arr, device, amp_dtype,
            step1_prior=prior1,
        )
        _save()
        del prior1, total_cnt
    else:
        print("\n=== [2/3] Skipping Arm 1 (already saved) ===")

    # ==================== Arm 2: Step 2 (ChEMBL 37 + COCONUT 2.0 Trained Plausibility Critic + GraphGA Gen 3) ====================
    if "arm2_step2_chembl_coconut" not in results:
        print("\n=== [3/3] Arm 2 (Step 2): ChEMBL 37 + COCONUT 2.0 Plausibility Critic Guided GraphGA Gen 3 ===", flush=True)
        critic2 = train_or_load_step2_critic(out_dir, Path(args.ext_cache), smiles_arr[tr_idx].tolist(), exclude_iks, device)
        scorer.cache.clear()
        results["arm2_step2_chembl_coconut"] = run_arm(
            "arm2_step2_critic", "step2_chembl_coconut", editor, tok, scorer, inv_model,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, te_eval, smiles_arr, device, amp_dtype,
            step2_critic=critic2,
        )
        _save()
    else:
        print("\n=== [3/3] Skipping Arm 2 (already saved) ===")

    # ==================== Final Side-by-Side Summary ====================
    print("\n" + "=" * 106)
    print(f"  NExtIMS: Step 1 (NIST Prior) vs Step 2 (ChEMBL+COCONUT Critic) on DOUBLE-UNSEEN 400 + Real GC-MS")
    print("=" * 106)
    print(f"{'Arm':<28s} | {'AvgPool':>7s} | {'NeuEx@1':>7s} | {'GA(Base)':>8s} | {'GA(SS1)':>7s} | {'Form@1':>7s} | {'PoolRec':>7s} | {'MACCS':>6s} | {'THCO':>5s} | {'HHCH':>5s}")
    print("-" * 106)
    for k in ("arm0_baseline_unfiltered", "arm1_step1_nist_prior", "arm2_step2_chembl_coconut"):
        v = results.get(k)
        if not v:
            continue
        ne = v["neural_only"]["exact_top1"] * 100
        gb = v["graphga_base_score"]["exact_top1"] * 100
        gs = v["graphga_ss10_score"]["exact_top1"] * 100
        fm = v["graphga_ss10_score"]["formula_top1"] * 100
        pr = v["graphga_ss10_score"]["pool_recall"] * 100
        mc = v["graphga_ss10_score"]["maccs_tan1"]
        th = v["real_gcms"][0]["exact_rank_ss10"] or ("Pool" if v["real_gcms"][0]["final_in_pool"] else "Miss")
        hh = v["real_gcms"][1]["exact_rank_ss10"] or ("Pool" if v["real_gcms"][1]["final_in_pool"] else "Miss")
        print(f"{k:<28s} | {v['avg_pool_size']:7.1f} | {ne:6.2f}% | {gb:7.2f}% | {gs:6.2f}% | {fm:6.2f}% | {pr:6.2f}% | {mc:6.4f} | {str(th):>5s} | {str(hh):>5s}")
    print("=" * 106)
    print(f"Total elapsed: {time.time()-t0:.1f}s | Saved to: {res_json}")


if __name__ == "__main__":
    main()
