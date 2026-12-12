"""
NExtIMS v2.2 Organic-Chemistry 1-by-1 Controlled Ablation Suite
===============================================================
Tests each of the 4 first-principles organic-chemistry improvements INDIVIDUALLY
(1 change at a time, apples-to-apples on the EXACT SAME 400 unseen NIST17 test
molecules + Real Shimadzu GC-MS delta9-THCO & HHCH, 0% PubChem, 0% Test Leak,
0 Domain Rules, 0 Fixed Multi-Model Fusion Ratios):

  - Arm 0 (Baseline v2.1):
      Existing ChemDiff-Editor (21.7M) + Standard 5-op GraphGA + Pure SR-MGT v1
  - Arm 4 (Idea #4 — Pure Physical High-m/z Stein-Scott Scoring, 0 training):
      Same candidate pool as Arm 0, rescored with pure physical single-model metrics:
        4a: Stein-Scott m/z^1.0 * I^0.5
        4b: NIST Stein-Scott m/z^1.5 * I^0.5 (equiv. m/z^3 * I dot product)
        4c: Stein-Scott m/z^1.0 * I^0.5 + high-m/z false-peak asymmetric penalty
  - Arm 2 (Idea #2 — Formula-Preserving Regio-Isomerization Moves, 0 training):
      Same ChemDiff-Editor & SR-MGT v1 as Arm 0; ONLY adds 2 universal formula-preserving
      isomer moves (+Substituent Branch Relocate & +2-Hop Double-Bond Swap) to Stage 2b.
  - Arm 3 (Idea #3 — SR-MGT v1 Hard-Isobar / Hard-Isomer Contrastive Fine-Tuning):
      Same ChemDiff-Editor & standard GraphGA as Arm 0; ONLY fine-tunes SR-MGT v1 (6 ep,
      Train split ONLY) with within-nominal-mass isobar/isomer InfoNCE ranking loss.
  - Arm 1 (Idea #1 — ChemDiff-Editor with MCS-Rooted SMILES Alignment):
      Same ChemDiffEditor architecture (21.7M), same SR-MGT v1 & standard GraphGA as Arm 0;
      ONLY aligns target SMILES root atom to match the canonical seed's shared scaffold anchor.

Auto-saves JSON & checkpoints after every arm so interrupted Colab runs resume seamlessly!
"""

import argparse
import json
import math
import os
import sys
import time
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
from train_chemdiff_editor import ChemDiffEditor, _mild_spec_aug_gpu
from train_rag_mol_editor import (
    DualOracleScorer,
    Peak2GraphLIv3,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
    extract_hybrid_peak_tensors,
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


# ==================== Idea #4: Pure Physical Single-Model Spectrum Metrics ====================
_MZ_GRID = np.arange(1, 1001, dtype=np.float32) / 100.0
_MZ_W05 = np.sqrt(_MZ_GRID)
_MZ_W10 = _MZ_GRID
_MZ_W15 = _MZ_GRID * _MZ_W05


def score_spectrum_metric(pred: np.ndarray, obs: np.ndarray, mode: str) -> float:
    eps = 1e-8
    p = np.maximum(pred, 0.0)
    o = np.maximum(obs, 0.0)
    if mode == "v21_baseline":
        pn = p / (np.linalg.norm(p) + eps)
        on = o / (np.linalg.norm(o) + eps)
        ps = np.sqrt(p) * _MZ_W05
        os_ = np.sqrt(o) * _MZ_W05
        pl = np.log1p(p * 100.0)
        ol = np.log1p(o * 100.0)
        return float(
            0.35 * np.dot(pn, on)
            + 0.35 * np.dot(ps / (np.linalg.norm(ps) + eps), os_ / (np.linalg.norm(os_) + eps))
            + 0.30 * np.dot(pl / (np.linalg.norm(pl) + eps), ol / (np.linalg.norm(ol) + eps))
        )
    elif mode == "stein_scott_w10":
        ps = np.sqrt(p) * _MZ_W10
        os_ = np.sqrt(o) * _MZ_W10
        return float(np.dot(ps / (np.linalg.norm(ps) + eps), os_ / (np.linalg.norm(os_) + eps)))
    elif mode == "stein_scott_w15":
        # NIST MS Search classic dot product: (I^0.5 * (m/z)^1.5) -> I * (m/z)^3
        ps = np.sqrt(p) * _MZ_W15
        os_ = np.sqrt(o) * _MZ_W15
        return float(np.dot(ps / (np.linalg.norm(ps) + eps), os_ / (np.linalg.norm(os_) + eps)))
    elif mode == "ss_w10_false_highmz_pen":
        ps = np.sqrt(p) * _MZ_W10
        os_ = np.sqrt(o) * _MZ_W10
        cos_ss = float(np.dot(ps / (np.linalg.norm(ps) + eps), os_ / (np.linalg.norm(os_) + eps)))
        # Asymmetric physical penalty: strong predicted high-m/z peaks absent in observed spectrum
        o_nz = np.where(o > 0.01)[0]
        if len(o_nz) == 0:
            return cos_ss
        hi_cut = int(0.55 * int(o_nz[-1]))
        p_norm = p / max(float(p.max()), eps)
        o_norm = o / max(float(o.max()), eps)
        false_hi = np.maximum(p_norm[hi_cut:] - 2.5 * o_norm[hi_cut:] - 0.05, 0.0)
        pen = float(np.mean(false_hi * _MZ_W10[hi_cut:]) * 4.0)
        return cos_ss - pen
    raise ValueError(f"Unknown metric mode: {mode}")


# ==================== Idea #2: Formula-Preserving Regio-Isomerization Moves ====================
def regio_isomer_neighbors(
    smi: str,
    est_mw: float,
    seen_iks: Set[str],
    max_mw_diff: float = 18.0,
    max_extra: int = 80,
) -> List[Tuple[str, str, float]]:
    """
    Standard universal_atomic_neighbors PLUS 2 domain-agnostic formula-preserving
    constitutional isomer moves:
      (6a) Acyclic single-bond substituent branch relocation (2..5 heavy atoms)
      (6b) Formula-preserving double-bond relocation (u=v & a-b -> u-v & a=b)
    """
    out = universal_atomic_neighbors(smi, est_mw, seen_iks, max_mw_diff=max_mw_diff)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return out
    mol_k = Chem.Mol(mol)
    try:
        Chem.Kekulize(mol_k, clearAromaticFlags=True)
    except Exception:
        mol_k = Chem.Mol(mol)

    parent_mw = float(Descriptors.ExactMolWt(mol))
    if abs(parent_mw - est_mw) > max_mw_diff:
        return out

    local_seen = {ik for _, ik, _ in out}
    n_atoms = mol_k.GetNumAtoms()
    added = 0

    def _accept_iso(res: Optional[Tuple[str, str, float]]) -> bool:
        nonlocal added
        if res is None:
            return False
        csmi, ik, mw = res
        if ik in seen_iks or ik in local_seen:
            return False
        local_seen.add(ik)
        out.append((csmi, ik, mw))
        added += 1
        return True

    # Build adjacency for connected component split on acyclic single bonds
    adj = [[] for _ in range(n_atoms)]
    for b in mol_k.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)

    # (6a) Substituent branch relocation: detach any 2..5 heavy-atom acyclic branch and reattach
    for b in mol_k.GetBonds():
        if added >= max_extra:
            break
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        # BFS from u blocking (u, v)
        vis = {u}
        stk = [u]
        while stk:
            cur = stk.pop()
            for nb in adj[cur]:
                if nb in vis or (cur == u and nb == v) or (cur == v and nb == u):
                    continue
                vis.add(nb)
                stk.append(nb)
        if len(vis) == n_atoms:
            continue
        other = set(range(n_atoms)) - vis
        # Pick the smaller side as substituent (2..5 atoms; 1-atom already done in 5b)
        if 2 <= len(vis) <= 5:
            branch, branch_root, old_attach, scaffold = vis, u, v, other
        elif 2 <= len(other) <= 5:
            branch, branch_root, old_attach, scaffold = other, v, u, vis
        else:
            continue

        for new_attach in scaffold:
            if added >= max_extra:
                break
            if new_attach == old_attach:
                continue
            if mol_k.GetAtomWithIdx(new_attach).GetTotalNumHs() < 1:
                continue
            rw = Chem.RWMol(mol_k)
            rw.RemoveBond(branch_root, old_attach)
            rw.AddBond(branch_root, new_attach, Chem.BondType.SINGLE)
            _accept_iso(_try_sanitize_canon(rw))

    # (6b) Double-bond relocation (preserves exact formula & RDB): u=v -> u-v and a-b -> a=b
    dbl_bonds = [b for b in mol_k.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE]
    sgl_bonds = [
        b for b in mol_k.GetBonds()
        if b.GetBondType() == Chem.BondType.SINGLE
        and mol_k.GetAtomWithIdx(b.GetBeginAtomIdx()).GetTotalNumHs() >= 1
        and mol_k.GetAtomWithIdx(b.GetEndAtomIdx()).GetTotalNumHs() >= 1
    ]
    for db in dbl_bonds[:4]:
        if added >= max_extra:
            break
        du, dv = db.GetBeginAtomIdx(), db.GetEndAtomIdx()
        db_idx = db.GetIdx()
        for sb in sgl_bonds:
            if added >= max_extra:
                break
            su, sv = sb.GetBeginAtomIdx(), sb.GetEndAtomIdx()
            # Skip adjacent (already covered by 5a)
            if su in (du, dv) or sv in (du, dv):
                continue
            rw = Chem.RWMol(mol_k)
            rw.GetBondWithIdx(db_idx).SetBondType(Chem.BondType.SINGLE)
            rw.GetBondWithIdx(sb.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            _accept_iso(_try_sanitize_canon(rw))

    return out


# ==================== Idea #1: Fast Scaffold-Anchor MCS SMILES Alignment ====================
def _atom_env_sigs(mol: Chem.Mol) -> Tuple[List[int], List[int]]:
    """Fast 1-hop and 2-hop organic-chemistry atom environment hashes (0.03 ms/mol)."""
    n = mol.GetNumAtoms()
    base = []
    for i in range(n):
        a = mol.GetAtomWithIdx(i)
        base.append((a.GetAtomicNum(), a.GetDegree(), a.GetTotalNumHs(), int(a.GetIsAromatic()), int(a.IsInRing())))
    s1 = []
    for i in range(n):
        a = mol.GetAtomWithIdx(i)
        nbrs = sorted((int(b.GetBondTypeAsDouble() * 2), base[b.GetOtherAtomIdx(i)]) for b in a.GetBonds())
        s1.append(hash((base[i], tuple(nbrs))))
    s2 = []
    for i in range(n):
        a = mol.GetAtomWithIdx(i)
        nbrs = sorted((int(b.GetBondTypeAsDouble() * 2), s1[b.GetOtherAtomIdx(i)]) for b in a.GetBonds())
        s2.append(hash((s1[i], tuple(nbrs))))
    return s2, s1


def _precompute_sigs_chunk(smiles_list: List[str]) -> List[Tuple[List[int], List[int]]]:
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(([], []))
        else:
            out.append(_atom_env_sigs(m))
    return out


def _align_target_chunk(args_tuple):
    """For each target molecule, align its SMILES root atom to match each of its 10 seeds' earliest shared atom."""
    RDLogger.DisableLog("rdApp.*")
    tgt_smis, seed_sig_lists, vocab_stoi, max_len = args_tuple
    N = len(tgt_smis)
    K = len(seed_sig_lists[0])
    tok_out = np.zeros((N, K, max_len), dtype=np.int16)
    len_out = np.zeros((N, K), dtype=np.int16)

    import re
    pat = re.compile(r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])")

    def _enc(smi: str) -> List[int]:
        ids = [1] + [vocab_stoi.get(t, 3) for t in pat.findall(smi)[: max_len - 2]] + [2]
        return ids

    for i, tsmi in enumerate(tgt_smis):
        m_t = Chem.MolFromSmiles(tsmi)
        if m_t is None:
            ids = _enc(tsmi)
            for k in range(K):
                tok_out[i, k, : len(ids)] = ids
                len_out[i, k] = len(ids)
            continue
        t_s2, t_s1 = _atom_env_sigs(m_t)
        map_s2: Dict[int, int] = {}
        for ti, h in enumerate(t_s2):
            if h not in map_s2:
                map_s2[h] = ti
        map_s1: Dict[int, int] = {}
        for ti, h in enumerate(t_s1):
            if h not in map_s1:
                map_s1[h] = ti

        for k in range(K):
            s_s2, s_s1 = seed_sig_lists[i][k]
            root_t = -1
            # Prefer earliest atom in canonical seed that shares a 2-hop environment with target
            for h in s_s2:
                if h in map_s2:
                    root_t = map_s2[h]
                    break
            if root_t < 0:
                for h in s_s1:
                    if h in map_s1:
                        root_t = map_s1[h]
                        break
            if root_t >= 0:
                try:
                    aligned = Chem.MolToSmiles(m_t, rootedAtAtom=root_t, isomericSmiles=False)
                except Exception:
                    aligned = tsmi
            else:
                aligned = tsmi
            ids = _enc(aligned)
            tok_out[i, k, : len(ids)] = ids
            len_out[i, k] = len(ids)
    return tok_out, len_out


# ==================== Idea #3: SR-MGT v1 Hard-Isobar / Hard-Isomer Contrastive FT ====================
class _InlineSRMGTDataStore:
    """Self-contained SR-MGT cache batcher (zero external module dependencies on Colab)."""

    def __init__(self, cache_dir: Path, cfp_dir: Path):
        self.mol_m0 = np.load(cache_dir / "mol_m0.npy")
        self.mol_valid = np.load(cache_dir / "mol_valid.npy")
        self.node_ptr = np.load(cache_dir / "node_ptr.npy")
        self.nodes = np.load(cache_dir / "nodes.npy")
        self.edge_ptr = np.load(cache_dir / "edge_ptr.npy")
        self.edges_u = np.load(cache_dir / "edges_u.npy")
        self.edges_v = np.load(cache_dir / "edges_v.npy")
        self.edges_c = np.load(cache_dir / "edges_c.npy")
        self.frag_ptr = np.load(cache_dir / "frag_ptr.npy")
        self.frag_mask = np.load(cache_dir / "frag_mask.npy")
        self.frag_mass = np.load(cache_dir / "frag_mass.npy")
        self.comp_mass = np.load(cache_dir / "comp_mass.npy")
        self.frag_meta = np.load(cache_dir / "frag_meta.npy")
        self.fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
        self.topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode="r")
        self.desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy").astype(np.float32)
        self.bit_shifts = np.arange(64, dtype=np.uint64)

    def make_batch(self, mol_ids: np.ndarray, device: torch.device):
        B = len(mol_ids)
        n_counts = (self.node_ptr[mol_ids + 1] - self.node_ptr[mol_ids]).astype(np.int32)
        f_counts = (self.frag_ptr[mol_ids + 1] - self.frag_ptr[mol_ids]).astype(np.int32)
        N_max = max(1, int(n_counts.max()))
        K_max = max(1, int(f_counts.max()))

        atom_feat = np.zeros((B, N_max, 14), dtype=np.uint8)
        adj_code = np.zeros((B, N_max, N_max), dtype=np.uint8)
        atom_mask = np.zeros((B, N_max), dtype=np.bool_)
        frag_mask_u64 = np.zeros((B, K_max), dtype=np.uint64)
        frag_valid = np.zeros((B, K_max), dtype=np.bool_)
        frag_m1 = np.zeros((B, K_max), dtype=np.int32)
        frag_m2 = np.zeros((B, K_max), dtype=np.int32)
        frag_meta = np.zeros((B, K_max, 4), dtype=np.uint8)

        for bi, mid in enumerate(mol_ids):
            ns, ne = int(self.node_ptr[mid]), int(self.node_ptr[mid + 1])
            ln = ne - ns
            if ln > 0:
                atom_feat[bi, :ln] = self.nodes[ns:ne]
                atom_mask[bi, :ln] = True
            es, ee = int(self.edge_ptr[mid]), int(self.edge_ptr[mid + 1])
            if ee > es:
                adj_code[bi, self.edges_u[es:ee], self.edges_v[es:ee]] = self.edges_c[es:ee]
            fs, fe = int(self.frag_ptr[mid]), int(self.frag_ptr[mid + 1])
            lf = fe - fs
            if lf > 0:
                frag_mask_u64[bi, :lf] = self.frag_mask[fs:fe]
                frag_valid[bi, :lf] = True
                frag_m1[bi, :lf] = self.frag_mass[fs:fe]
                frag_m2[bi, :lf] = self.comp_mass[fs:fe]
                frag_meta[bi, :lf] = self.frag_meta[fs:fe]

        f_mask_bin = ((frag_mask_u64[..., None] >> self.bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)
        fp1 = torch.from_numpy(np.array(self.fp_u8[mol_ids])).to(device, non_blocking=True)
        fp2 = torch.from_numpy(np.array(self.topo_u8[mol_ids])).to(device, non_blocking=True)
        desc = torch.from_numpy(self.desc_f32[mol_ids]).to(device, non_blocking=True)
        fp_x = torch.cat([torch.log1p(fp1.float()), torch.log1p(fp2.float()), desc], dim=1)
        return (
            fp_x,
            torch.from_numpy(atom_feat).to(device, non_blocking=True),
            torch.from_numpy(adj_code).long().to(device, non_blocking=True),
            torch.from_numpy(atom_mask).to(device, non_blocking=True),
            torch.from_numpy(f_mask_bin).to(device, non_blocking=True),
            torch.from_numpy(frag_valid).to(device, non_blocking=True),
            torch.from_numpy(frag_m1).long().to(device, non_blocking=True),
            torch.from_numpy(frag_m2).long().to(device, non_blocking=True),
            torch.from_numpy(frag_meta).to(device, non_blocking=True),
            torch.from_numpy(self.mol_m0[mol_ids].astype(np.float32)).to(device, non_blocking=True),
        )


def _srmgt_rec_loss(pred: torch.Tensor, target: torch.Tensor, mz_sqrt: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    pn = pred / (torch.norm(pred, dim=-1, keepdim=True) + eps)
    tn = target / (torch.norm(target, dim=-1, keepdim=True) + eps)
    raw_cos = (pn * tn).sum(dim=-1).mean()
    ps = torch.sqrt(pred.clamp(min=0.0) + eps) * mz_sqrt.unsqueeze(0)
    ts = torch.sqrt(target.clamp(min=0.0) + eps) * mz_sqrt.unsqueeze(0)
    ss_cos = ((ps / (torch.norm(ps, dim=-1, keepdim=True) + eps)) * (ts / (torch.norm(ts, dim=-1, keepdim=True) + eps))).sum(dim=-1).mean()
    pl = torch.log1p(pred.clamp(min=0.0) * 100.0)
    tl = torch.log1p(target.clamp(min=0.0) * 100.0)
    log_cos = ((pl / (torch.norm(pl, dim=-1, keepdim=True) + eps)) * (tl / (torch.norm(tl, dim=-1, keepdim=True) + eps))).sum(dim=-1).mean()
    return 0.55 * (1.0 - raw_cos) + 0.20 * (1.0 - ss_cos) + 0.25 * (1.0 - log_cos)


def finetune_srmgt_isobar_contrastive(
    data_root: Path,
    base_ckpt: Path,
    out_ckpt: Path,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    device: torch.device,
    amp_dtype,
    epochs: int = 6,
    lr: float = 1.5e-4,
) -> Path:
    if out_ckpt.exists():
        print(f"  [Skip] Found existing isobar-FT SR-MGT checkpoint: {out_ckpt}")
        return out_ckpt

    print(f"\n=== [Arm 3 Train] Fine-Tuning SR-MGT v1 with Within-Isobar Contrastive Ranking ({epochs} ep, Train-Only) ===")
    store = _InlineSRMGTDataStore(data_root / "cache_srmgt", data_root / "cache_fwd_countfp")
    model = SRMGTVerifier().to(device)
    model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True))

    # Group valid Train molecules by integer nominal mass (exact isomers + CH4<->O / C2H4<->CO isobars!)
    valid_tr = tr_idx[store.mol_valid[tr_idx] > 0]
    m0_int = np.round(store.mol_m0[valid_tr]).astype(np.int32)
    buckets: Dict[int, List[int]] = {}
    for gi, m in zip(valid_tr.tolist(), m0_int.tolist()):
        buckets.setdefault(m, []).append(gi)
    # Keep nominal-mass buckets with >= 4 distinct molecules
    good_buckets = [np.asarray(v, dtype=np.int64) for v in buckets.values() if len(v) >= 4]
    print(f"  Isobaric Train buckets (>=4 mols): {len(good_buckets)} buckets covering {sum(len(b) for b in good_buckets):,} Train mols")

    # Val evaluation subset (2000 val mols)
    valid_va = va_idx[store.mol_valid[va_idx] > 0][:2000]
    mz_w = torch.sqrt(torch.arange(1, 1001, device=device, dtype=torch.float32) / 100.0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_ep = max(200, len(valid_tr) // 256)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=lr * 0.1)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(2026)

    def _sim_matrix(pred: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """(G, K, 1000) pred vs (G, K, 1000) obs -> (G, K, K) similarity matrix."""
        eps = 1e-8
        pn = pred / (pred.norm(dim=-1, keepdim=True) + eps)
        on = obs / (obs.norm(dim=-1, keepdim=True) + eps)
        c_raw = torch.bmm(pn, on.transpose(1, 2))
        ps = torch.sqrt(pred.clamp(min=0.0) + eps) * mz_w.view(1, 1, -1)
        os_ = torch.sqrt(obs.clamp(min=0.0) + eps) * mz_w.view(1, 1, -1)
        ps = ps / (ps.norm(dim=-1, keepdim=True) + eps)
        os_ = os_ / (os_.norm(dim=-1, keepdim=True) + eps)
        c_ss = torch.bmm(ps, os_.transpose(1, 2))
        pl = torch.log1p(pred.clamp(min=0.0) * 100.0)
        ol = torch.log1p(obs.clamp(min=0.0) * 100.0)
        pl = pl / (pl.norm(dim=-1, keepdim=True) + eps)
        ol = ol / (ol.norm(dim=-1, keepdim=True) + eps)
        c_log = torch.bmm(pl, ol.transpose(1, 2))
        return 0.35 * c_raw + 0.35 * c_ss + 0.30 * c_log

    G, K = 64, 4  # 64 nominal-mass groups x 4 isobaric mols = 256 batch size!
    bucket_weights = np.array([len(b) for b in good_buckets], dtype=np.float64)
    bucket_weights /= bucket_weights.sum()
    labels_g = torch.arange(K, device=device).unsqueeze(0).expand(G, K)  # (G, K)
    best_val_rank = -1.0

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        rec_sum = ctr_sum = 0.0
        for _step in range(steps_per_ep):
            b_ids = rng.choice(len(good_buckets), size=G, replace=True, p=bucket_weights)
            mids = np.empty(G * K, dtype=np.int64)
            for gi_b, bi in enumerate(b_ids):
                arr = good_buckets[bi]
                mids[gi_b * K : (gi_b + 1) * K] = rng.choice(arr, size=K, replace=False)

            batch = store.make_batch(mids, device)
            obs = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, mids)).to(device, non_blocking=True)
            obs = obs / obs.amax(dim=1, keepdim=True).clamp(min=1e-6)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(*batch)
            pred32 = pred.float()
            loss_rec = _srmgt_rec_loss(pred32, obs, mz_w)

            # Within-isobar InfoNCE ranking loss (tau = 0.05 -> sharp separation on hard isobars!)
            sim = _sim_matrix(pred32.view(G, K, 1000), obs.view(G, K, 1000))  # (G, K_pred, K_obs)
            # For each obs_j, pred_j must beat pred_i (i != j) within the same nominal-mass bucket!
            logits_obs = sim.transpose(1, 2) / 0.05  # (G, K_obs, K_pred)
            loss_ctr = F.cross_entropy(logits_obs.reshape(G * K, K), labels_g.reshape(G * K))
            loss = loss_rec + 0.15 * loss_ctr

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                if torch.isfinite(loss):
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(gn):
                        opt.step()
            sched.step()
            rec_sum += float(loss_rec.item())
            ctr_sum += float(loss_ctr.item())

        # Quick validation: mean cosine + within-batch isobar top-1 accuracy
        model.eval()
        val_cos = []
        with torch.no_grad():
            for s in range(0, len(valid_va), 256):
                mids = valid_va[s : s + 256]
                batch = store.make_batch(mids, device)
                obs = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, mids)).to(device)
                obs = obs / obs.amax(dim=1, keepdim=True).clamp(min=1e-6)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    pred = model(*batch).float()
                pn = pred / (pred.norm(dim=-1, keepdim=True) + 1e-8)
                on = obs / (obs.norm(dim=-1, keepdim=True) + 1e-8)
                val_cos.append(float((pn * on).sum(dim=-1).mean().item()))
        vc = float(np.mean(val_cos))
        mark = ""
        if vc > best_val_rank or ep == epochs:
            best_val_rank = max(best_val_rank, vc)
            torch.save(model.state_dict(), out_ckpt)
            mark = "*"
        print(
            f"  Isobar-FT Ep {ep}/{epochs} | rec={rec_sum/steps_per_ep:.4f} | ctr={ctr_sum/steps_per_ep:.4f} "
            f"| val_cos={vc:.5f} | {time.time()-t_ep:.1f}s {mark}"
        )

    del store, model
    torch.cuda.empty_cache()
    return out_ckpt


# ==================== Shared Evaluation Engine ====================
def evaluate_arm(
    arm_name: str,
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
    neighbor_fn,
    ga_gens: int = 2,
    max_per_gen: int = 160,
    extra_metrics: Optional[List[str]] = None,
) -> Dict:
    max_len = 92
    metric_list = ["v21_baseline"] + (extra_metrics or [])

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
            return None, {}, [], [], est_mw

        n_smis = list(uniq.values())
        _d1, fwd_n, _i1, pspec_n = scorer.score_candidates_for_query(n_smis, obs_norm, q_sg_np, q_st_np)

        # Round 2 self-refinement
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

        # Stage 2b: Formula-Diverse Pareto Graph Search
        expanded: Set[str] = set()
        form_cache: Dict[str, str] = {}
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
                for csmi, _cik, cmw in neighbor_fn(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    cres = canonicalize_tautomer(csmi)
                    if cres is None:
                        continue
                    tc_smi, tc_ik = cres
                    if tc_ik not in seen_iks and tc_ik not in new_pool:
                        new_pool[tc_ik] = (tc_smi, abs(cmw - est_mw))
            for tc_ik, (tc_smi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[:max_per_gen]:
                uniq[tc_ik] = tc_smi

        # Stage 3: Pure SR-MGT v1 Ranking (evaluate all requested pure-physical metrics on the exact same pool!)
        all_iks, all_smis = list(uniq.keys()), list(uniq.values())
        _df, fwd_fin, _if, pspecs = scorer.score_candidates_for_query(all_smis, obs_norm, q_sg_np, q_st_np)
        by_metric = {}
        for mname in metric_list:
            if mname == "v21_baseline":
                sc_arr = fwd_fin
            else:
                sc_arr = np.array(
                    [score_spectrum_metric(ps, obs_norm, mname) if ps is not None else -1.0 for ps in pspecs],
                    dtype=np.float32,
                )
            order = np.argsort(-sc_arr)
            by_metric[mname] = [(all_smis[k], float(sc_arr[k]), all_iks[k]) for k in order[:5]]
        return best_neural, by_metric, neu_iks, all_iks, est_mw

    t_ev = time.time()
    n_ex = n_form = n_pool = f_pool = 0
    n_tan = []
    m_stats = {m: {"ex": 0, "form": 0, "tan": []} for m in metric_list}

    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        b_neu, by_m, neu_iks, all_iks, _emw = solve_one(obs)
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

        for mname in metric_list:
            top5 = by_m.get(mname, [])
            if top5:
                mf = Chem.MolFromSmiles(top5[0][0])
                m_stats[mname]["ex"] += int(Chem.MolToInchiKey(mf)[:14] == true_ik)
                m_stats[mname]["form"] += int(rdMolDescriptors.CalcMolFormula(mf) == true_form)
                m_stats[mname]["tan"].append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(mf)))
            else:
                m_stats[mname]["tan"].append(0.0)

        if (qi + 1) % 100 == 0:
            c = qi + 1
            b0 = m_stats["v21_baseline"]
            print(
                f"  [{arm_name}] {c:3d}/{len(te_eval)} | Neural={n_ex/c*100:.2f}% (Pool={n_pool/c*100:.1f}%) "
                f"| Final={b0['ex']/c*100:.2f}% (Form={b0['form']/c*100:.2f}%, Pool={f_pool/c*100:.1f}%, MACCS={np.mean(b0['tan']):.4f}) "
                f"| {time.time()-t_ev:.0f}s",
                flush=True,
            )

    n_ev = len(te_eval)
    # Benchmark B: Real Shimadzu GC-MS 2 cases
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    real_out = {m: [] for m in metric_list}
    for cname, plist, tsmi in REAL_CASES:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        _bn, by_m, neu_iks, all_iks, est_mw = solve_one(obs)
        t_res = canonicalize_tautomer(tsmi)
        tmol = Chem.MolFromSmiles(t_res[0] if t_res else tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        tfp = ecfp_gen.GetFingerprint(tmol)

        for mname in metric_list:
            t5_list = []
            exact_rk = None
            for rk, (sm, sc, ik) in enumerate(by_m.get(mname, []), 1):
                mol = Chem.MolFromSmiles(sm)
                mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol))
                etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol))
                form = rdMolDescriptors.CalcMolFormula(mol)
                ex = (ik == tik)
                if ex and exact_rk is None:
                    exact_rk = rk
                t5_list.append({"rank": rk, "smiles": sm, "formula": form, "score": sc, "maccs": mtan, "ecfp4": etan, "exact": ex})
            real_out[mname].append({
                "target": cname,
                "neural_in_pool": (tik in neu_iks),
                "final_in_pool": (tik in all_iks),
                "exact_rank_in_top5": exact_rk,
                "top5": t5_list,
            })

    out_arms = {}
    for mname in metric_list:
        st = m_stats[mname]
        key = arm_name if mname == "v21_baseline" else f"arm4_{mname}"
        out_arms[key] = {
            "neural_only": {
                "exact_top1": n_ex / n_ev,
                "formula_top1": n_form / n_ev,
                "pool_recall": n_pool / n_ev,
                "maccs_tan1": float(np.mean(n_tan)),
            },
            "final_plus_graph": {
                "exact_top1": st["ex"] / n_ev,
                "formula_top1": st["form"] / n_ev,
                "pool_recall": f_pool / n_ev,
                "maccs_tan1": float(np.mean(st["tan"])),
            },
            "real_gcms": real_out[mname],
            "elapsed_sec": round(time.time() - t_ev, 1),
        }
    return out_arms


def main():
    parser = argparse.ArgumentParser(description="NExtIMS v2.2 1-by-1 Organic Chemistry Ablation Suite")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--srmgt-ckpt", type=str, required=True)
    parser.add_argument("--p2g-ckpt", type=str, required=True)
    parser.add_argument("--editor-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--ft-epochs", type=int, default=6)
    parser.add_argument("--mcs-epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "v22_organic_ablations.json"
    results: Dict = json.loads(res_json.read_text(encoding="utf-8")) if res_json.exists() else {}

    def _save():
        res_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"=== [Init] Loading NIST17 + v2.1 Checkpoints (device={device}, amp={amp_dtype}) ===", flush=True)
    data_root = Path(args.data_root)
    meta = pd.read_parquet(data_root / "cache_full" / "meta.parquet")
    smiles_arr = meta["smiles"].to_numpy()
    splits = np.load(data_root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    tr_idx = np.where(splits == "train")[0]
    va_idx = np.where(splits == "validation")[0]
    te_idx = np.where(splits == "test")[0]
    rng = np.random.default_rng(42)
    te_eval = rng.choice(te_idx, size=min(args.eval_n, len(te_idx)), replace=False)

    sp = np.load(data_root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
    mol_m0 = np.load(data_root / "cache_srmgt" / "mol_m0.npy").astype(np.float32)
    mol_form = np.load(data_root / "cache_srmgt" / "mol_formula.npy").astype(np.float32)
    mmap_m = "r" if args.mmap else None
    fp_u8 = np.load(data_root / "cache_fwd_countfp" / "count_fp_u8.npy", mmap_mode=mmap_m)
    topo_u8 = np.load(data_root / "cache_fwd_countfp" / "extra_topo_fp_u8.npy", mmap_mode=mmap_m)
    desc_f32 = np.load(data_root / "cache_fwd_countfp" / "chem_desc_f32.npy").astype(np.float32)

    # Load Peak2Graph-LI v3 & build Train-Only retrieval bank
    inv_model = Peak2GraphLIv3().to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    print("  Encoding Train-Only molecule bank...", flush=True)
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

    # Load baseline ChemDiff-Editor & tokenizer
    ckpt_ed = torch.load(args.editor_ckpt, map_location=device, weights_only=False)
    tok = SmilesTokenizer()
    tok.itos = ckpt_ed["vocab"]
    tok.stoi = {t: i for i, t in enumerate(tok.itos)}
    max_len = 92
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    tr_len = np.zeros(n_tr, dtype=np.int16)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids
        tr_len[i] = len(ids)

    editor_base = ChemDiffEditor(vocab_size=len(tok), d_model=384, n_heads=8, ion_layers=3, enc_layers=3, dec_layers=6, max_len=max_len).to(device)
    editor_base.load_state_dict(ckpt_ed["state_dict"])
    editor_base.eval()

    srmgt_base = SRMGTVerifier().to(device)
    srmgt_base.load_state_dict(torch.load(args.srmgt_ckpt, map_location=device, weights_only=True))
    srmgt_base.eval()
    for p in srmgt_base.parameters():
        p.requires_grad_(False)
    scorer_base = DualOracleScorer(srmgt_base, inv_model, device, amp_dtype)

    # ==================== ARM 0 (Baseline v2.1) + ARM 4 (Pure Physical Scoring) ====================
    if "arm0_baseline_v21" not in results or "arm4_stein_scott_w15" not in results:
        print("\n=== [1/4] Running Arm 0 (Baseline v2.1) + Arm 4 (Pure Physical High-m/z Scoring) ===", flush=True)
        out04 = evaluate_arm(
            "arm0_baseline_v21", editor_base, tok, scorer_base, inv_model,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, te_eval, smiles_arr,
            device, amp_dtype, neighbor_fn=universal_atomic_neighbors,
            extra_metrics=["stein_scott_w10", "stein_scott_w15", "ss_w10_false_highmz_pen"],
        )
        results.update(out04)
        _save()
    else:
        print("\n=== [1/4] Skipping Arm 0 + Arm 4 (already completed in JSON) ===")

    # ==================== ARM 2 (Idea #2: Formula-Preserving Regio-Isomerization Moves) ====================
    if "arm2_regio_isomer_moves" not in results:
        print("\n=== [2/4] Running Arm 2 (Idea #2: +Substituent Relocate & +2-Hop Double-Bond Swap) ===", flush=True)
        scorer_base.cache.clear()
        out2 = evaluate_arm(
            "arm2_regio_isomer_moves", editor_base, tok, scorer_base, inv_model,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, te_eval, smiles_arr,
            device, amp_dtype, neighbor_fn=regio_isomer_neighbors,
        )
        results.update(out2)
        _save()
    else:
        print("\n=== [2/4] Skipping Arm 2 (already completed in JSON) ===")

    # ==================== ARM 3 (Idea #3: SR-MGT v1 Hard-Isobar Contrastive Fine-Tuning) ====================
    if "arm3_srmgt_isobar_ft" not in results:
        print("\n=== [3/4] Running Arm 3 (Idea #3: SR-MGT v1 Hard-Isobar Contrastive FT) ===", flush=True)
        ft_ckpt = finetune_srmgt_isobar_contrastive(
            data_root, Path(args.srmgt_ckpt), out_dir / "srmgt_isobar_ft.pt",
            tr_idx, va_idx, indptr, mz, intensity, device, amp_dtype, epochs=args.ft_epochs,
        )
        srmgt_ft = SRMGTVerifier().to(device)
        srmgt_ft.load_state_dict(torch.load(ft_ckpt, map_location=device, weights_only=True))
        srmgt_ft.eval()
        for p in srmgt_ft.parameters():
            p.requires_grad_(False)
        scorer_ft = DualOracleScorer(srmgt_ft, inv_model, device, amp_dtype)
        out3 = evaluate_arm(
            "arm3_srmgt_isobar_ft", editor_base, tok, scorer_ft, inv_model,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, te_eval, smiles_arr,
            device, amp_dtype, neighbor_fn=universal_atomic_neighbors,
        )
        results.update(out3)
        _save()
        del srmgt_ft, scorer_ft
        torch.cuda.empty_cache()
    else:
        print("\n=== [3/4] Skipping Arm 3 (already completed in JSON) ===")

    # ==================== ARM 1 (Idea #1: ChemDiff-Editor with MCS-Rooted SMILES Alignment) ====================
    if "arm1_mcs_aligned_smiles" not in results:
        print("\n=== [4/4] Running Arm 1 (Idea #1: ChemDiff-Editor with MCS-Rooted SMILES Alignment) ===", flush=True)
        mcs_ckpt = out_dir / "chemdiff_mcs_aligned_best.pt"
        editor_mcs = ChemDiffEditor(vocab_size=len(tok), d_model=384, n_heads=8, ion_layers=3, enc_layers=3, dec_layers=6, max_len=max_len).to(device)

        if not mcs_ckpt.exists():
            # Build Train-Only Spec->Mol (6) & Mol->Mol (4) neighbor tables (exact same as v2.1!)
            print("  Extracting Train-Only Spec->Mol & Mol->Mol neighbor tables...", flush=True)
            peak_mz, peak_feat, peak_mask = extract_hybrid_peak_tensors(indptr, mz, intensity, k=80)
            tr_sg = torch.empty((n_tr, 512), dtype=torch.float16, device=device)
            with torch.no_grad():
                for s in range(0, n_tr, 512):
                    e = min(n_tr, s + 512)
                    idx = tr_idx[s:e]
                    dense_b = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device)
                    dense_b = dense_b / dense_b.amax(dim=1, keepdim=True).clamp(min=1e-6)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        sg, _, _ = inv_model.spec_enc(
                            torch.from_numpy(peak_mz[idx]).to(device),
                            torch.from_numpy(peak_feat[idx]).to(device),
                            torch.from_numpy(peak_mask[idx]).to(device),
                            dense_b,
                        )
                    tr_sg[s:e] = sg.to(torch.float16)

            tr_spec_nn = np.empty((n_tr, 6), dtype=np.int32)
            tr_mol_nn = np.empty((n_tr, 4), dtype=np.int32)
            with torch.no_grad():
                for s in range(0, n_tr, 1024):
                    e = min(n_tr, s + 1024)
                    rows = torch.arange(e - s, device=device)
                    cols = torch.arange(s, e, device=device)
                    sim_s = torch.matmul(tr_sg[s:e].float(), tr_mg.float().T)
                    sim_s[rows, cols] = -1e9
                    tr_spec_nn[s:e] = torch.topk(sim_s, k=6, dim=1).indices.cpu().numpy()
                    sim_m = torch.matmul(tr_mg[s:e].float(), tr_mg.float().T)
                    sim_m[rows, cols] = -1e9
                    tr_mol_nn[s:e] = torch.topk(sim_m, k=4, dim=1).indices.cpu().numpy()
            del tr_sg

            # Val pairs (same 2000 val mols)
            va_sub = va_idx[:2000]
            va_seed_loc = np.empty(len(va_sub), dtype=np.int32)
            with torch.no_grad():
                for s in range(0, len(va_sub), 256):
                    e = min(len(va_sub), s + 256)
                    idx = va_sub[s:e]
                    dense_b = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, idx)).to(device)
                    dense_b = dense_b / dense_b.amax(dim=1, keepdim=True).clamp(min=1e-6)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        q_sg, _, _ = inv_model.spec_enc(
                            torch.from_numpy(peak_mz[idx]).to(device),
                            torch.from_numpy(peak_feat[idx]).to(device),
                            torch.from_numpy(peak_mask[idx]).to(device),
                            dense_b,
                        )
                    va_seed_loc[s:e] = torch.matmul(q_sg.float(), tr_mg.float().T).argmax(dim=1).cpu().numpy()
            del peak_mz, peak_feat, peak_mask

            # Precompute fast 2-hop atom environment signatures & align target SMILES to all 10 seeds!
            t_al = time.time()
            n_workers = min(8, os.cpu_count() or 4)
            tr_smis = [smiles_arr[gi] for gi in tr_idx]
            cs = max(1, (n_tr + n_workers - 1) // n_workers)
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                all_sigs = []
                for chunk in ex.map(_precompute_sigs_chunk, [tr_smis[i : i + cs] for i in range(0, n_tr, cs)]):
                    all_sigs.extend(chunk)
            print(f"  Precomputed 2-hop atom signatures in {time.time()-t_al:.1f}s; aligning 10-seed target SMILES...", flush=True)

            all_nn = np.concatenate([tr_spec_nn, tr_mol_nn], axis=1)  # (n_tr, 10)
            jobs = []
            for i in range(0, n_tr, cs):
                j = min(n_tr, i + cs)
                s_sigs = [[all_sigs[int(sl)] for sl in all_nn[row]] for row in range(i, j)]
                jobs.append((tr_smis[i:j], s_sigs, tok.stoi, max_len))
            aligned_tok = np.empty((n_tr, 10, max_len), dtype=np.int16)
            aligned_len = np.empty((n_tr, 10), dtype=np.int16)
            pos = 0
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for tk_c, ln_c in ex.map(_align_target_chunk, jobs):
                    sz = len(tk_c)
                    aligned_tok[pos : pos + sz] = tk_c
                    aligned_len[pos : pos + sz] = ln_c
                    pos += sz

            # Align Val target SMILES to their top-1 seed too
            va_smis = [smiles_arr[gi] for gi in va_sub]
            va_s_sigs = [[all_sigs[int(sl)]] for sl in va_seed_loc]
            va_at, _ = _align_target_chunk((va_smis, va_s_sigs, tok.stoi, max_len))
            va_tgt_tok = va_at[:, 0, :]
            del all_sigs
            print(f"  Aligned all {n_tr:,} x 10 Train pairs in {time.time()-t_al:.1f}s!", flush=True)

            # Train ChemDiff-Editor (exact same hyperparams as v2.1: 24 ep, lr=6e-4, bs=384)
            opt = torch.optim.AdamW(editor_mcs.parameters(), lr=6e-4, weight_decay=1e-4)
            steps_per_ep = (n_tr + args.batch_size - 1) // args.batch_size
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=6e-4, total_steps=args.mcs_epochs * steps_per_ep + 10, pct_start=0.10, anneal_strategy="cos"
            )
            use_scaler = device.type == "cuda" and amp_dtype == torch.float16
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
            best_vl = 1e9
            rng_tr = np.random.default_rng(42)

            for ep in range(1, args.mcs_epochs + 1):
                t_ep = time.time()
                editor_mcs.train()
                order = np.argsort(tr_len + rng_tr.uniform(0, 6, size=n_tr))
                batches = [order[s : s + args.batch_size] for s in range(0, n_tr, args.batch_size)]
                rng_tr.shuffle(batches)
                tr_l_sum = 0.0
                for loc in batches:
                    B = len(loc)
                    use_spec = rng_tr.random(B) < 0.75
                    k_idx = np.where(use_spec, rng_tr.integers(0, 6, size=B), 6 + rng_tr.integers(0, 4, size=B))
                    seed_loc = all_nn[loc, k_idx]
                    tgt_gi, seed_gi = tr_idx[loc], tr_idx[seed_loc]

                    L_t = int(aligned_len[loc, k_idx].max())
                    L_s = int(tr_len[seed_loc].max())
                    tgt_seq = torch.from_numpy(aligned_tok[loc, k_idx, :L_t]).long().to(device, non_blocking=True)
                    seed_seq = torch.from_numpy(tr_tok[seed_loc, :L_s]).long().to(device, non_blocking=True)

                    obs_d = _mild_spec_aug_gpu(torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, tgt_gi)).to(device, non_blocking=True), p_aug=0.30)
                    seed_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device, non_blocking=True)
                    m_s = torch.from_numpy(mol_m0[seed_gi]).to(device, non_blocking=True)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits = editor_mcs(seed_seq, obs_d, seed_d, m_s, tgt_seq[:, :-1])
                    loss = F.cross_entropy(logits.float().reshape(-1, len(tok)), tgt_seq[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.02)

                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(editor_mcs.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        if torch.isfinite(loss):
                            loss.backward()
                            gn = torch.nn.utils.clip_grad_norm_(editor_mcs.parameters(), 1.0)
                            if torch.isfinite(gn):
                                opt.step()
                    sched.step()
                    if torch.isfinite(loss):
                        tr_l_sum += float(loss.item())

                editor_mcs.eval()
                vl_sum, vb = 0.0, 0
                with torch.no_grad():
                    for s in range(0, len(va_sub), 256):
                        e = min(len(va_sub), s + 256)
                        t_gi = va_sub[s:e]
                        s_loc = va_seed_loc[s:e]
                        s_gi = tr_idx[s_loc]
                        t_seq = torch.from_numpy(va_tgt_tok[s:e]).long().to(device)
                        s_seq = torch.from_numpy(tr_tok[s_loc]).long().to(device)
                        obs_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, t_gi)).to(device)
                        seed_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, s_gi)).to(device)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                            logits = editor_mcs(s_seq, obs_d, seed_d, torch.from_numpy(mol_m0[s_gi]).to(device), t_seq[:, :-1])
                        vl_sum += float(F.cross_entropy(logits.float().reshape(-1, len(tok)), t_seq[:, 1:].reshape(-1), ignore_index=0).item())
                        vb += 1
                vl = vl_sum / vb
                mark = ""
                if vl < best_vl:
                    best_vl = vl
                    torch.save({"state_dict": editor_mcs.state_dict(), "vocab": tok.itos, "val_loss": vl, "epoch": ep}, mcs_ckpt)
                    mark = "*"
                print(f"  MCS-ChemDiff Ep {ep:2d}/{args.mcs_epochs} | tr_loss={tr_l_sum/len(batches):.4f} | val_loss={vl:.4f} | {time.time()-t_ep:.1f}s {mark}", flush=True)
            del aligned_tok, aligned_len

        ck = torch.load(mcs_ckpt, map_location=device, weights_only=False)
        editor_mcs.load_state_dict(ck["state_dict"])
        editor_mcs.eval()
        scorer_base.cache.clear()
        out1 = evaluate_arm(
            "arm1_mcs_aligned_smiles", editor_mcs, tok, scorer_base, inv_model,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, te_eval, smiles_arr,
            device, amp_dtype, neighbor_fn=universal_atomic_neighbors,
        )
        results.update(out1)
        _save()
    else:
        print("\n=== [4/4] Skipping Arm 1 (already completed in JSON) ===")

    # ==================== Final Side-by-Side Comparison Table ====================
    print("\n" + "=" * 96)
    print(f"  NExtIMS v2.2 — 1-by-1 Organic Chemistry Ablation Summary (n={args.eval_n} Unseen Test + Real GC-MS)")
    print("=" * 96)
    print(f"{'Arm':<30s} | {'NeuEx@1':>7s} | {'FinEx@1':>7s} | {'Form@1':>7s} | {'PoolRec':>7s} | {'MACCS':>6s} | {'THCO':>6s} | {'HHCH':>6s}")
    print("-" * 96)
    for k, v in results.items():
        if not isinstance(v, dict) or "final_plus_graph" not in v:
            continue
        ne = v["neural_only"]["exact_top1"] * 100
        fe = v["final_plus_graph"]["exact_top1"] * 100
        fm = v["final_plus_graph"]["formula_top1"] * 100
        pr = v["final_plus_graph"]["pool_recall"] * 100
        mc = v["final_plus_graph"]["maccs_tan1"]
        r_thco = v["real_gcms"][0]["exact_rank_in_top5"]
        r_hhch = v["real_gcms"][1]["exact_rank_in_top5"]
        th_s = f"#{r_thco}" if r_thco else ("Pool" if v["real_gcms"][0]["final_in_pool"] else "Miss")
        hh_s = f"#{r_hhch}" if r_hhch else ("Pool" if v["real_gcms"][1]["final_in_pool"] else "Miss")
        print(f"{k:<30s} | {ne:6.2f}% | {fe:6.2f}% | {fm:6.2f}% | {pr:6.2f}% | {mc:6.4f} | {th_s:>6s} | {hh_s:>6s}")
    print("=" * 96)
    print(f"Total elapsed: {time.time()-t0:.1f}s | Full report saved to: {res_json}")


if __name__ == "__main__":
    main()
