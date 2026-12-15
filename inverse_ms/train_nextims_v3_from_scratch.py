"""
NExtIMS v3.0 — From-Scratch Breakthrough De Novo EI-MS Structure Elucidation
============================================================================
0% PubChem Retrieval | 0 Domain-Specific Rules | 0 Arbitrary Fixed Fusion Ratios

Built from first principles to break through BOTH walls identified in v1 -> v2.2:
  1. Spec2FormulaNet (~3.8M):
       - Reads local M+1 / M+2 isotope ratios + Pairwise Signed Mass-Diff Attention Emb(m_i - m_j).
       - Autoregressively decodes heavy elements [C, O, N, Cl, S, F, Br, P, Si, I, B] and applies
         EXACT quantum/valence parity & RDB laws (Senior's rules) on H at the final step!
       - Produces calibrated Top-K physically valid molecular formula hypotheses log P(F | S_obs).
  2. ChimeraMolSynthesizer (~22.8M):
       - Conditions on [Explicit Target Formula Tokens (20% dropout for unconditional fallback)]
         + [Multi-Seed Sparse Ion-Diff Set (64 obs + 32 multi-seed vanished ions with Emb(m_i - m_j))]
         + [ALL Top-4 Retrieved Train Reference Seeds simultaneously (Chimera cross-seed splicing!)].
       - Decodes via Vectorized Batched Beam Search across Top-4 Formula Hypotheses + Unconditional,
         followed by Round-2 Multi-Seed Chimera Self-Refinement!
  3. RegioPlausibleExplorer:
       - Combines No-Dearomatization 5-op edits + Formula-Preserving Regio-Isomerization moves
         (2..5 atom substituent branch relocation + double-bond relocation), pruned every generation
         by our ChEMBL 37 + COCONUT 2.0 Local-Environment Plausibility Critic.
  4. SpectrumResidualVerifier (~0.65M):
       - Replaces blind scalar cosine & fixed magic ratios!
       - Inspects Top-48 Union Peak-Residual Tokens [m/z, implied_NL=(M - m/z), N-parity, log I_obs,
         log I_pred_v1, log I_pred_v2, residual] via a Peak-Residual Transformer + analytical
         (M, M+1, M+2) theoretical isotope match + Spec2Formula log-likelihood + Plausibility +
         Peak2Graph slot alignment, anchored residually around pure forward physics consensus.
       - Trained ONLY on NIST17 Train queries held out from SR-MGT training (v022_splits == 'validation')
         against hard isobars/isomers + GraphGA Frankenstein mutants with GC-MS noise augmentation
         (100% unseen-distribution matched, 0.00% test leak!).

Evaluates apples-to-apples on:
  - Benchmark A1: Standard Unseen 400 (meta['split'] == 'test'[:400]) — vs v2.1 61.50%
  - Benchmark A2: Strict Double-Unseen 400 (unseen by ALL models!)   — vs v2.1 38.50% / v2.2 40.25%
  - Benchmark B : Real Unseen Shimadzu GC-MS (delta9-THCO & HHCH)
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from plausibility_critic import ChemPlausibilityNet, load_plausibility_critic, safe_universal_neighbors
from train_chemdiff_editor import PairwiseMassDiffLayer, _mild_spec_aug_gpu
from train_rag_mol_editor import (
    ELEMENTS_13,
    Peak2GraphLIv3,
    SRMGTVerifier,
    SmilesTokenizer,
    _featurize_mol_dual,
    csr_to_dense_batch,
    estimate_mw_from_dense,
    extract_hybrid_peak_tensors,
)
from train_srmgt_v2 import SRMGTForwardV2

# ==================== Element & Valence Constants ====================
# mol_formula.npy columns (12): [C(0), H(1), N(2), O(3), F(4), P(5), S(6), Cl(7), Br(8), I(9), Si(10), B(11)]
# Autoregressive decoding order puts ALL 11 heavy elements first and H LAST (Step 11) so Senior's valence rules apply exactly!
AR_ELEM_COLS = [0, 3, 2, 7, 6, 4, 8, 5, 10, 9, 11, 1]  # C, O, N, Cl, S, F, Br, P, Si, I, B, H
AR_MAX_CNT = [64, 26, 20, 12, 10, 26, 8, 8, 10, 6, 6, 128]
AR_NOM_MASS = [12, 16, 14, 35, 32, 19, 79, 31, 28, 127, 11, 1]
ELEM_SYMS_12 = ["C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"]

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


def mol_to_form12(mol: Chem.Mol) -> np.ndarray:
    ecnt = {z: 0 for z in ELEMENTS_13}
    nh = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z in ecnt:
            ecnt[z] += 1
        nh += a.GetTotalNumHs()
    ecnt[1] = nh
    return np.array(
        [ecnt[6], ecnt[1], ecnt[7], ecnt[8], ecnt[9], ecnt[15], ecnt[16], ecnt[17], ecnt[35], ecnt[53], ecnt[14], ecnt[5]],
        dtype=np.int32,
    )


def form12_to_tuple(f12: np.ndarray) -> Tuple[int, ...]:
    return tuple(int(round(x)) for x in f12[:12])


# ==================== MODULE 1: Spec2FormulaNet (Isotope & Valence-Exact AR Formula Model) ====================
def extract_isotope_ions_gpu(obs_dense: torch.Tensor, k_ions: int = 80):
    """
    Extracts Top-80 peaks with local M+1, M+2, M-1 intensity ratios (direct 13C/34S/37Cl/81Br signal!).
    obs_dense: (B, 1000)
    """
    B, D = obs_dense.shape
    o_n = obs_dense / obs_dense.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    pad = F.pad(o_n, (1, 2), value=0.0)  # index m in 1..1000 -> pad[:, m] = o_n[:, m-1]

    vals, idx = torch.topk(o_n, k=k_ions, dim=1)
    valid = vals > 1e-4
    mz_t = torch.where(valid, idx + 1, torch.zeros_like(idx))  # 1..1000, 0=pad

    i0 = vals.clamp(min=1e-4)
    im1 = torch.gather(pad, 1, (idx).clamp(0, D + 2))      # m - 1
    ip1 = torch.gather(pad, 1, (idx + 2).clamp(0, D + 2))  # m + 1
    ip2 = torch.gather(pad, 1, (idx + 3).clamp(0, D + 2))  # m + 2

    # Highest significant m/z (I >= 0.015) per spectrum
    sig_mz = torch.where(o_n >= 0.015, torch.arange(1, D + 1, device=obs_dense.device).unsqueeze(0), torch.zeros_like(o_n, dtype=torch.long))
    max_sig = sig_mz.amax(dim=1, keepdim=True).float().clamp(min=50.0)

    c_log = torch.log1p(vals * 100.0) / 4.62
    c_sqrt = torch.sqrt(vals.clamp(min=0.0))
    r_p1 = (ip1 / i0).clamp(0.0, 1.5)
    r_p2 = (ip2 / i0).clamp(0.0, 1.5)
    r_m1 = (im1 / i0).clamp(0.0, 2.0)
    rel_top = (mz_t.float() - max_sig) / 100.0
    rk = torch.linspace(0.0, 1.0, k_ions, device=obs_dense.device).unsqueeze(0).expand(B, -1)

    cont = torch.stack([c_log, c_sqrt, r_p1, r_p2, r_m1, rel_top, rk], dim=-1) * valid.unsqueeze(-1).float()
    return mz_t, cont, ~valid


class Spec2FormulaNet(nn.Module):
    """
    Isotope- & Neutral-Loss-Aware Valence-Constrained Formula Predictor (~3.8M params).
    Encodes 80 ions with PairwiseMassDiffLayer (-128..+128 Da) and autoregressively decodes
    the 12 elemental counts in AR_ELEM_COLS order, enforcing exact Senior valence parity & RDB on H!
    """

    def __init__(self, d_model: int = 256, n_heads: int = 8, n_layers: int = 4, dropout: float = 0.12):
        super().__init__()
        self.d_model = d_model
        self.mz_emb = nn.Embedding(1001, d_model // 2, padding_idx=0)
        self.par_emb = nn.Embedding(2, 16)
        self.ion_in = nn.Sequential(nn.Linear(d_model // 2 + 16 + 7, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.diff_bias = nn.Embedding(258, n_heads)
        self.enc_layers = nn.ModuleList([PairwiseMassDiffLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.enc_norm = nn.LayerNorm(d_model)

        # Autoregressive 12-step element decoder
        self.step_emb = nn.Embedding(12, d_model)
        self.prev_cnt_emb = nn.Embedding(130, d_model)  # 0..128 counts, 129 = BOS
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.dec = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.dec_norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, mx + 1) for mx in AR_MAX_CNT])

    def encode_spec(self, obs_dense: torch.Tensor):
        mz_t, cont, pad_mask = extract_isotope_ions_gpu(obs_dense, k_ions=80)
        h = self.ion_in(torch.cat([self.mz_emb(mz_t), self.par_emb(mz_t % 2), cont], dim=-1))
        dm = mz_t.unsqueeze(2) - mz_t.unsqueeze(1)
        dm_idx = torch.where((dm >= -128) & (dm <= 128), dm + 128, torch.full_like(dm, 257))
        bias = self.diff_bias(dm_idx).permute(0, 3, 1, 2).to(h.dtype).masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e4)
        for layer in self.enc_layers:
            h = layer(h, bias)
        return self.enc_norm(h), pad_mask

    def forward_loss(self, obs_dense: torch.Tensor, form12_true: torch.Tensor) -> torch.Tensor:
        """form12_true: (B, 12) long in standard 12-col order."""
        B = obs_dense.size(0)
        device = obs_dense.device
        mem, mem_pad = self.encode_spec(obs_dense)

        # Reorder targets to AR_ELEM_COLS and clamp to AR_MAX_CNT
        ar_tgt = []
        for s_idx, col in enumerate(AR_ELEM_COLS):
            ar_tgt.append(form12_true[:, col].clamp(0, AR_MAX_CNT[s_idx]))
        ar_tgt_t = torch.stack(ar_tgt, dim=1)  # (B, 12)

        bos = torch.full((B, 1), 129, dtype=torch.long, device=device)
        prev_in = torch.cat([bos, ar_tgt_t[:, :-1]], dim=1)  # (B, 12)
        steps = torch.arange(12, device=device).unsqueeze(0)
        x = self.step_emb(steps) + self.prev_cnt_emb(prev_in)
        causal = nn.Transformer.generate_square_subsequent_mask(12, device=device, dtype=torch.bool)
        h_dec = self.dec_norm(self.dec(x, mem, tgt_mask=causal, memory_key_padding_mask=mem_pad))

        total_loss = 0.0
        # Weight C, H, N, O, Cl, S slightly higher as core organic determinants
        weights = [1.5, 1.3, 1.3, 1.2, 1.2, 1.0, 1.1, 1.0, 1.0, 1.0, 0.8, 1.5]
        for s_idx in range(12):
            logits = self.heads[s_idx](h_dec[:, s_idx]).float()
            total_loss = total_loss + weights[s_idx] * F.cross_entropy(logits, ar_tgt_t[:, s_idx])
        return total_loss / sum(weights)

    @torch.no_grad()
    def predict_top_formulas(self, obs_dense_1d: torch.Tensor, beam_size: int = 8, top_k: int = 5) -> List[Tuple[np.ndarray, float]]:
        """
        Exact Valence-Constrained Beam Search for a single query spectrum (1, 1000).
        Returns list of (form12_int32_array, log_prob) sorted best-first, 100% Senior-valence valid!
        """
        device = obs_dense_1d.device
        mem, mem_pad = self.encode_spec(obs_dense_1d)  # (1, 80, D)

        # Beams: (K_cur, s_idx+1) token history starting with [129 (BOS)]
        seqs = torch.tensor([[129]], dtype=torch.long, device=device)  # (1, 1)
        scores = torch.tensor([0.0], dtype=torch.float32, device=device)
        masses = torch.tensor([0], dtype=torch.long, device=device)

        for s_idx in range(12):
            K_cur = seqs.size(0)
            steps = torch.arange(s_idx + 1, device=device).unsqueeze(0)
            x = self.step_emb(steps) + self.prev_cnt_emb(seqs)
            causal = nn.Transformer.generate_square_subsequent_mask(s_idx + 1, device=device, dtype=torch.bool)
            h_dec = self.dec_norm(self.dec(x, mem.expand(K_cur, -1, -1), tgt_mask=causal, memory_key_padding_mask=mem_pad.expand(K_cur, -1)))
            logp = F.log_softmax(self.heads[s_idx](h_dec[:, -1]).float(), dim=-1)  # (K_cur, V_s)
            V_s = logp.size(1)
            cnt_grid = torch.arange(V_s, device=device).unsqueeze(0)  # (1, V_s)

            if s_idx < 11:
                # Heavy element mass cap (leave room for >= 0 H within 998 Da)
                new_m = masses.unsqueeze(1) + cnt_grid * AR_NOM_MASS[s_idx]
                invalid = new_m > 996
                if s_idx == 0:  # Organic molecules have C >= 1
                    invalid[:, 0] = True
                logp = logp.masked_fill(invalid, -1e9)
            else:
                # Step 11 = Hydrogen! Enforce COMPLETE Senior's Rules (1: parity, 2: sum(v) >= 2*max(v), 3: RDB >= 0)!
                # seqs[:, 1:] has [C(0), O(1), N(2), Cl(3), S(4), F(5), Br(6), P(7), Si(8), I(9), B(10)]
                hv = seqs[:, 1:]
                c_C, c_O, c_N, c_Cl, c_S, c_F, c_Br, c_P, c_Si, c_I, c_B = (
                    hv[:, 0], hv[:, 1], hv[:, 2], hv[:, 3], hv[:, 4], hv[:, 5], hv[:, 6], hv[:, 7], hv[:, 8], hv[:, 9], hv[:, 10]
                )
                odd_par = ((c_N + c_Cl + c_F + c_Br + c_P + c_I + c_B) % 2).unsqueeze(1)
                # Senior Rule 3 (connected graph, RDB >= 0, allowing hypervalent P=5, S=6)
                h_max = torch.minimum(
                    999 - masses,
                    2 * c_C + 2 * c_Si + c_N + 3 * c_P + 4 * c_S + c_B + 2 - (c_Cl + c_F + c_Br + c_I),
                ).unsqueeze(1)
                # Senior Rule 2: sum(valences) >= 2 * max_valence (eliminates CFCl etc.)
                val_heavy = 4 * c_C + 4 * c_Si + 2 * c_O + 3 * c_N + 5 * c_P + 6 * c_S + 3 * c_B + c_Cl + c_F + c_Br + c_I
                max_v = torch.full_like(c_C, 4)  # C >= 1 guaranteed at s_idx=0
                max_v = torch.where(c_P > 0, torch.full_like(max_v, 5), max_v)
                max_v = torch.where(c_S > 0, torch.full_like(max_v, 6), max_v)
                h_min = (2 * max_v - val_heavy).clamp(min=0).unsqueeze(1)
                # Strictly forbid impossible heavy-atom combos (e.g. CCl6 where h_max < h_min)
                valid_h = (cnt_grid >= h_min) & (cnt_grid <= h_max) & ((cnt_grid % 2) == odd_par)
                logp = logp.masked_fill(~valid_h, -1e9)

            cand_sc = (scores.unsqueeze(1) + logp).view(-1)
            k_next = min(beam_size if s_idx < 11 else top_k, cand_sc.numel())
            top_sc, top_flat = torch.topk(cand_sc, k=k_next)
            b_idx = top_flat // V_s
            c_idx = top_flat % V_s
            seqs = torch.cat([seqs[b_idx], c_idx.unsqueeze(1)], dim=1)
            scores = top_sc
            masses = masses[b_idx] + c_idx * AR_NOM_MASS[s_idx]

        # Convert AR order back to standard 12-col form12
        out = []
        ar_res = seqs[:, 1:].cpu().numpy()
        sc_res = scores.cpu().numpy()
        for row, sc in zip(ar_res, sc_res):
            if sc < -1e7:
                continue
            f12 = np.zeros(12, dtype=np.int32)
            for s_idx, col in enumerate(AR_ELEM_COLS):
                f12[col] = int(row[s_idx])
            out.append((f12, float(sc)))
        return out


# ==================== MODULE 2: ChimeraMolSynthesizer (Multi-Seed Formula-Conditioned Editor) ====================
def extract_multiseed_diff_tokens_gpu(
    obs_dense: torch.Tensor,
    seeds_dense: torch.Tensor,
    seeds_m0: torch.Tensor,
    k_obs: int = 64,
    k_van: int = 32,
):
    """
    Multi-Seed Sparse Ion-Diff Extractor:
      obs_dense  : (B, 1000)
      seeds_dense: (B, K_s, 1000)  (K_s = 4 retrieved seeds)
      seeds_m0   : (B, K_s)
    Returns:
      ion_mz  : (B, 96) long
      ion_type: (B, 96) long (0=pad, 1=observed, 2=vanished_from_seeds)
      ion_cont: (B, 96, 6) float [log_I_obs, max_seed_logI, mean_seed_logI, (mz - M_seed0)/100, r_M+1, r_M+2]
      ion_pad : (B, 96) bool
    """
    B, K_s, D = seeds_dense.shape
    o_n = obs_dense / obs_dense.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    s_n = seeds_dense / seeds_dense.amax(dim=-1, keepdim=True).clamp(min=1e-6)
    o_log = torch.log1p(o_n * 100.0) / 4.62
    s_log = torch.log1p(s_n * 100.0) / 4.62  # (B, K_s, 1000)
    s_max = s_log.amax(dim=1)
    s_mean = s_log.mean(dim=1)

    pad_o = F.pad(o_n, (0, 2), value=0.0)

    # 1. Top-64 Observed Ions
    obs_vals, obs_idx = torch.topk(o_n, k=k_obs, dim=1)
    obs_valid = obs_vals > 1e-4
    obs_mz = torch.where(obs_valid, obs_idx + 1, torch.zeros_like(obs_idx))
    obs_o = torch.gather(o_log, 1, obs_idx) * obs_valid.float()
    obs_smax = torch.gather(s_max, 1, obs_idx) * obs_valid.float()
    obs_smean = torch.gather(s_mean, 1, obs_idx) * obs_valid.float()
    ip1 = torch.gather(pad_o, 1, (obs_idx + 1).clamp(0, D + 1))
    ip2 = torch.gather(pad_o, 1, (obs_idx + 2).clamp(0, D + 1))
    obs_rp1 = (ip1 / obs_vals.clamp(min=1e-4)).clamp(0.0, 1.5) * obs_valid.float()
    obs_rp2 = (ip2 / obs_vals.clamp(min=1e-4)).clamp(0.0, 1.5) * obs_valid.float()
    obs_type = obs_valid.long()

    # 2. Top-32 Vanished Multi-Seed Ions (present in seeds, disappeared in observed)
    van_sc = F.relu(s_max - o_log)
    van_vals, van_idx = torch.topk(van_sc, k=k_van, dim=1)
    van_valid = van_vals > 0.05
    van_mz = torch.where(van_valid, van_idx + 1, torch.zeros_like(van_idx))
    van_o = torch.gather(o_log, 1, van_idx) * van_valid.float()
    van_smax = torch.gather(s_max, 1, van_idx) * van_valid.float()
    van_smean = torch.gather(s_mean, 1, van_idx) * van_valid.float()
    z_van = torch.zeros_like(van_o)
    van_type = van_valid.long() * 2

    ion_mz = torch.cat([obs_mz, van_mz], dim=1)  # (B, 96)
    ion_type = torch.cat([obs_type, van_type], dim=1)
    ion_valid = ion_type > 0
    rel_m0 = ((ion_mz.float() - seeds_m0[:, 0:1]) / 100.0) * ion_valid.float()
    ion_cont = torch.stack(
        [
            torch.cat([obs_o, van_o], dim=1),
            torch.cat([obs_smax, van_smax], dim=1),
            torch.cat([obs_smean, van_smean], dim=1),
            rel_m0,
            torch.cat([obs_rp1, z_van], dim=1),
            torch.cat([obs_rp2, z_van], dim=1),
        ],
        dim=-1,
    )
    return ion_mz, ion_type, ion_cont, ~ion_valid


class ChimeraMolSynthesizer(nn.Module):
    """
    Multi-Seed Formula-Conditioned Molecular Synthesizer (~22.8M params):
      - 13 Explicit Target Formula Prefix Tokens (12 elements + 2*RDB; supports unconditional mask!)
      - 96 Multi-Seed Sparse Diff-Ion Tokens (3L PairwiseMassDiffLayer with signed Emb(m_i - m_j))
      - K=4 Simultaneous Retrieved Seed SMILES (3L Seed Encoder + seed_rank_emb + delta_mass_proj)
      - 6L Causal SMILES Decoder with Fast Vectorized Batched Beam Search!
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_heads: int = 8,
        ion_layers: int = 3,
        enc_layers: int = 3,
        dec_layers: int = 6,
        max_len: int = 92,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # 1. Explicit Formula Prefix Encoder (12 element tokens + 1 RDB token = 13 tokens)
        self.elem_id_emb = nn.Embedding(12, d_model)
        self.elem_cnt_emb = nn.Embedding(130, d_model)
        self.rdb_emb = nn.Embedding(120, d_model)
        self.uncond_form_emb = nn.Parameter(torch.randn(1, 13, d_model) * 0.02)
        self.form_norm = nn.LayerNorm(d_model)

        # 2. Multi-Seed Sparse Ion-Set Encoder
        self.mz_emb = nn.Embedding(1001, d_model // 2, padding_idx=0)
        self.type_emb = nn.Embedding(3, 32, padding_idx=0)
        self.ion_in = nn.Sequential(nn.Linear(d_model // 2 + 32 + 6, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.diff_bias_emb = nn.Embedding(258, n_heads)
        self.ion_layers = nn.ModuleList([PairwiseMassDiffLayer(d_model, n_heads, dropout) for _ in range(ion_layers)])
        self.ion_norm = nn.LayerNorm(d_model)

        # 3. Multi-Seed Chimera Reference Encoder (encodes all K=4 seeds!)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.seed_rank_emb = nn.Embedding(4, d_model)
        self.seed_dm_proj = nn.Linear(1, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.seed_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)

        # 4. Target SMILES Decoder (6L)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode_formula(self, form12: torch.Tensor, has_form: torch.Tensor) -> torch.Tensor:
        """form12: (B, 12) long, has_form: (B,) bool -> (B, 13, D)."""
        B = form12.size(0)
        device = form12.device
        e_ids = torch.arange(12, device=device).unsqueeze(0)
        cnt_c = form12.clamp(0, 129)
        h_e = self.elem_id_emb(e_ids) + self.elem_cnt_emb(cnt_c)  # (B, 12, D)

        # 2 * RDB = 2*C + 2*Si + N + P + B + 2 - (H + F + Cl + Br + I)
        rdb2 = (
            2 * cnt_c[:, 0] + 2 * cnt_c[:, 10] + cnt_c[:, 2] + cnt_c[:, 5] + cnt_c[:, 11] + 2
            - (cnt_c[:, 1] + cnt_c[:, 4] + cnt_c[:, 7] + cnt_c[:, 8] + cnt_c[:, 9])
        ).clamp(-10, 109) + 10
        h_rdb = self.rdb_emb(rdb2).unsqueeze(1)  # (B, 1, D)
        h_cond = self.form_norm(torch.cat([h_e, h_rdb], dim=1))
        h_unc = self.form_norm(self.uncond_form_emb.expand(B, -1, -1))
        return torch.where(has_form.view(B, 1, 1), h_cond, h_unc)

    def encode_context(
        self,
        seeds_ids: torch.Tensor,    # (B, K_s, L_s)
        obs_dense: torch.Tensor,    # (B, 1000)
        seeds_dense: torch.Tensor,  # (B, K_s, 1000)
        seeds_m0: torch.Tensor,     # (B, K_s)
        form12: torch.Tensor,       # (B, 12)
        has_form: torch.Tensor,     # (B,) bool
    ):
        B, K_s, Ls = seeds_ids.shape
        device = seeds_ids.device

        # A. Formula prefix tokens (13)
        h_form = self.encode_formula(form12, has_form)
        form_pad = torch.zeros((B, 13), dtype=torch.bool, device=device)

        # B. Multi-seed sparse diff-ions (96)
        ion_mz, ion_type, ion_cont, ion_pad = extract_multiseed_diff_tokens_gpu(obs_dense, seeds_dense, seeds_m0)
        h_ion = self.ion_in(torch.cat([self.mz_emb(ion_mz), self.type_emb(ion_type), ion_cont], dim=-1))
        dm = ion_mz.unsqueeze(2) - ion_mz.unsqueeze(1)
        dm_idx = torch.where((dm >= -128) & (dm <= 128), dm + 128, torch.full_like(dm, 257))
        bias = self.diff_bias_emb(dm_idx).permute(0, 3, 1, 2).to(h_ion.dtype).masked_fill(ion_pad.unsqueeze(1).unsqueeze(2), -1e4)
        for layer in self.ion_layers:
            h_ion = layer(h_ion, bias)
        h_ion = self.ion_norm(h_ion)

        # C. Encode all K_s=4 seeds in one batched pass (B*K_s, Ls)
        flat_ids = seeds_ids.reshape(B * K_s, Ls)
        flat_pad = flat_ids == 0
        # Guard against an all-pad seed (e.g. when Seed #0 is dropped during training): unmask col 0 for encoder stability
        all_empty = flat_pad.all(dim=1)
        safe_pad = flat_pad.clone()
        if all_empty.any():
            safe_pad[all_empty, 0] = False
        pos = torch.arange(Ls, device=device).unsqueeze(0)
        rk_ids = torch.arange(K_s, device=device).clamp(0, 3).unsqueeze(0).expand(B, K_s).reshape(B * K_s, 1)
        dm_seed = ((seeds_m0 - seeds_m0[:, 0:1]) / 100.0).reshape(B * K_s, 1, 1)
        x_s = self.tok_emb(flat_ids) + self.pos_emb(pos) + self.seed_rank_emb(rk_ids) + self.seed_dm_proj(dm_seed)
        h_s = self.seed_encoder(x_s, src_key_padding_mask=safe_pad).reshape(B, K_s * Ls, self.d_model)
        s_pad = flat_pad.reshape(B, K_s * Ls)

        mem = torch.cat([h_form, h_ion, h_s], dim=1)
        mem_kpm = torch.cat([form_pad, ion_pad, s_pad], dim=1)
        return mem, mem_kpm

    def decode_logits(self, tgt_in: torch.Tensor, mem: torch.Tensor, mem_kpm: torch.Tensor) -> torch.Tensor:
        L = tgt_in.size(1)
        pos = torch.arange(L, device=tgt_in.device).unsqueeze(0)
        x = self.tok_emb(tgt_in) + self.pos_emb(pos)
        causal = nn.Transformer.generate_square_subsequent_mask(L, device=tgt_in.device, dtype=torch.bool)
        h = self.decoder(x, mem, tgt_mask=causal, tgt_key_padding_mask=(tgt_in == 0), memory_key_padding_mask=mem_kpm)
        return self.lm_head(self.dec_norm(h))

    def forward(self, seeds_ids, obs_dense, seeds_dense, seeds_m0, form12, has_form, tgt_in):
        mem, mem_kpm = self.encode_context(seeds_ids, obs_dense, seeds_dense, seeds_m0, form12, has_form)
        return self.decode_logits(tgt_in, mem, mem_kpm)

    @torch.no_grad()
    def beam_decode(
        self,
        seeds_ids: torch.Tensor,    # (M, K_s, L_s)  M = number of formula hypotheses
        obs_dense: torch.Tensor,    # (M, 1000)
        seeds_dense: torch.Tensor,  # (M, K_s, 1000)
        seeds_m0: torch.Tensor,     # (M, K_s)
        form12: torch.Tensor,       # (M, 12)
        has_form: torch.Tensor,     # (M,) bool
        beam_width: int = 5,
        max_len: int = 88,
        bos_id: int = 1,
        eos_id: int = 2,
        len_alpha: float = 0.6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Vectorized Batched Beam Search across M formula hypotheses simultaneously!
        Returns (seqs: (M, beam_width, L), norm_logprobs: (M, beam_width)).
        """
        mem0, kpm0 = self.encode_context(seeds_ids, obs_dense, seeds_dense, seeds_m0, form12, has_form)
        M = mem0.size(0)
        W = beam_width
        device = mem0.device

        mem = mem0.repeat_interleave(W, dim=0)   # (M*W, L_mem, D)
        kpm = kpm0.repeat_interleave(W, dim=0)   # (M*W, L_mem)

        seqs = torch.full((M, W, 1), bos_id, dtype=torch.long, device=device)
        scores = torch.full((M, W), -1e9, dtype=torch.float32, device=device)
        scores[:, 0] = 0.0  # Only beam 0 active at step 0 so beams don't duplicate
        finished = torch.zeros((M, W), dtype=torch.bool, device=device)
        lengths = torch.ones((M, W), dtype=torch.float32, device=device)

        for _step in range(max_len - 1):
            if finished.all():
                break
            flat_in = seqs.view(M * W, -1)
            logits = self.decode_logits(flat_in, mem, kpm)[:, -1, :].float()  # (M*W, V)
            V = logits.size(-1)
            logp = F.log_softmax(logits, dim=-1).view(M, W, V)

            # For finished beams, only allow EOS (0 additional cost)
            if finished.any():
                eos_only = torch.full((V,), -1e9, dtype=torch.float32, device=device)
                eos_only[eos_id] = 0.0
                logp = torch.where(finished.unsqueeze(-1), eos_only.view(1, 1, V), logp)

            cand_raw = scores.unsqueeze(-1) + logp  # (M, W, V)
            new_len = torch.where(finished.unsqueeze(-1), lengths.unsqueeze(-1), lengths.unsqueeze(-1) + 1.0)
            cand_norm = cand_raw / ((5.0 + new_len) / 6.0) ** len_alpha

            _, top_idx = torch.topk(cand_norm.view(M, W * V), k=W, dim=-1)
            b_idx = top_idx // V  # (M, W)
            t_idx = top_idx % V   # (M, W)

            b_exp = b_idx.unsqueeze(-1).expand(-1, -1, seqs.size(-1))
            seqs = torch.cat([torch.gather(seqs, 1, b_exp), t_idx.unsqueeze(-1)], dim=-1)
            scores = torch.gather(cand_raw.view(M, W * V), 1, top_idx)
            prev_fin = torch.gather(finished, 1, b_idx)
            lengths = torch.where(prev_fin, torch.gather(lengths, 1, b_idx), torch.gather(lengths, 1, b_idx) + 1.0)
            finished = prev_fin | (t_idx == eos_id)

        norm_scores = scores / ((5.0 + lengths) / 6.0) ** len_alpha
        return seqs, norm_scores


# ==================== MODULE 3: RegioPlausibleExplorer ====================
def regio_safe_neighbors(
    smi: str,
    est_mw: float,
    seen_iks: Set[str],
    max_mw_diff: float = 18.0,
    max_extra: int = 64,
) -> List[Tuple[str, str, float]]:
    """
    No-Dearomatization 5-op edits PLUS Formula-Preserving Regio-Isomerization:
      - Substituent branch relocation (2..5 heavy-atom acyclic branch moved to another valid site)
      - Non-adjacent double-bond relocation (preserves exact formula & RDB, never breaks aromaticity!)
    """
    out = safe_universal_neighbors(smi, est_mw, seen_iks, max_mw_diff=max_mw_diff)
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return out
    parent_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    parent_mw = float(Descriptors.ExactMolWt(mol))
    if abs(parent_mw - est_mw) > max_mw_diff:
        return out

    mol_k = Chem.Mol(mol)
    try:
        Chem.Kekulize(mol_k, clearAromaticFlags=True)
    except Exception:
        mol_k = Chem.Mol(mol)

    local_seen = {ik for _, ik, _ in out}
    n_atoms = mol_k.GetNumAtoms()
    added = 0

    def _acc(rw_mol):
        nonlocal added
        res = _try_sanitize_canon(rw_mol)
        if res is None:
            return
        csmi, ik, mw = res
        if ik in seen_iks or ik in local_seen:
            return
        if parent_arom > 0:
            cm = Chem.MolFromSmiles(csmi)
            if cm is None or rdMolDescriptors.CalcNumAromaticRings(cm) < parent_arom:
                return
        local_seen.add(ik)
        out.append((csmi, ik, mw))
        added += 1

    adj = [[] for _ in range(n_atoms)]
    for b in mol_k.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)

    # (A) Acyclic single-bond substituent branch relocation (2..5 atoms)
    for b in mol_k.GetBonds():
        if added >= max_extra:
            break
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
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
        if 2 <= len(vis) <= 5:
            b_root, old_att, scaff = u, v, other
        elif 2 <= len(other) <= 5:
            b_root, old_att, scaff = v, u, vis
        else:
            continue
        for new_att in scaff:
            if added >= max_extra:
                break
            if new_att != old_att and mol_k.GetAtomWithIdx(new_att).GetTotalNumHs() >= 1:
                rw = Chem.RWMol(mol_k)
                rw.RemoveBond(b_root, old_att)
                rw.AddBond(b_root, new_att, Chem.BondType.SINGLE)
                _acc(rw)

    # (B) Non-aromatic double-bond relocation (preserves exact formula & RDB)
    orig_arom_bonds = {b.GetIdx() for b in mol.GetBonds() if b.GetIsAromatic()}
    dbls = [b for b in mol_k.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE and b.GetIdx() not in orig_arom_bonds]
    sgls = [
        b for b in mol_k.GetBonds()
        if b.GetBondType() == Chem.BondType.SINGLE
        and b.GetIdx() not in orig_arom_bonds
        and mol_k.GetAtomWithIdx(b.GetBeginAtomIdx()).GetTotalNumHs() >= 1
        and mol_k.GetAtomWithIdx(b.GetEndAtomIdx()).GetTotalNumHs() >= 1
    ]
    for db in dbls[:4]:
        if added >= max_extra:
            break
        du, dv = db.GetBeginAtomIdx(), db.GetEndAtomIdx()
        for sb in sgls:
            if added >= max_extra:
                break
            su, sv = sb.GetBeginAtomIdx(), sb.GetEndAtomIdx()
            if su in (du, dv) or sv in (du, dv):
                continue
            rw = Chem.RWMol(mol_k)
            rw.GetBondWithIdx(db.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            rw.GetBondWithIdx(sb.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            _acc(rw)

    return out


# ==================== MODULE 4: Dual-Physics + Peak-Residual Verifier ====================
class TripleOracleEngine:
    """
    Batched cache & extractor for SR-MGT v1, SR-MGT v2 (optional), Peak2Graph-LI v3,
    and ChemPlausibilityNet, plus Peak-Residual + Analytical Isotope feature builder!
    """

    def __init__(
        self,
        v1: SRMGTVerifier,
        v2: Optional[SRMGTForwardV2],
        inv: Peak2GraphLIv3,
        critic: Optional[ChemPlausibilityNet],
        device: torch.device,
        amp_dtype,
    ):
        self.v1 = v1
        self.v2 = v2
        self.inv = inv
        self.critic = critic
        self.device = device
        self.amp_dtype = amp_dtype
        self.sg_w = float(inv.log_scale_g.exp().clamp(8.0, 28.0).item())
        self.sm_w = float(inv.log_scale_m.exp().clamp(8.0, 28.0).item())
        self.mz_w05 = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)
        self.mz_w10 = np.arange(1, 1001, dtype=np.float32) / 100.0
        self.bit_shifts = np.arange(64, dtype=np.uint64)
        self.pool = ThreadPoolExecutor(max_workers=4)
        # smi -> (p1, p2, mg, mt, form12_int32, m0_float, plaus_logit)
        self.cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]]] = {}

    @torch.no_grad()
    def ensure_cached(self, smis: List[str]):
        requested = dict.fromkeys(smis)
        missing = [s for s in requested if s not in self.cache]
        if len(self.cache) + len(missing) > 65000:
            self.cache = {s: self.cache[s] for s in requested if s in self.cache}
        if not missing:
            return
        feats = list(self.pool.map(_featurize_mol_dual, missing))
        valid_items = [(s, f) for s, f in zip(missing, feats) if f is not None]
        for s, f in zip(missing, feats):
            if f is None:
                self.cache[s] = None

        # Score plausibility probabilities -> logits
        if self.critic is not None and valid_items:
            p_probs = self.critic.score_batch([s for s, _ in valid_items], self.device)
            p_probs = np.clip(p_probs, 1e-4, 1.0 - 1e-4)
            p_logits = np.log(p_probs / (1.0 - p_probs))
        else:
            p_logits = np.zeros(len(valid_items), dtype=np.float32)

        for start in range(0, len(valid_items), 128):
            chunk = valid_items[start : start + 128]
            pl_chunk = p_logits[start : start + 128]
            B = len(chunk)
            N_max = max(f[4].shape[0] for _, f in chunk)
            K_max = max(1, max(len(f[6]) for _, f in chunk))
            fp1, fp2 = np.vstack([f[0] for _, f in chunk]), np.vstack([f[1] for _, f in chunk])
            desc, form12 = np.vstack([f[2] for _, f in chunk]), np.vstack([f[3] for _, f in chunk])
            af, ac = np.zeros((B, N_max, 14), dtype=np.uint8), np.zeros((B, N_max, N_max), dtype=np.uint8)
            am = np.zeros((B, N_max), dtype=np.bool_)
            fm_u64, fv = np.zeros((B, K_max), dtype=np.uint64), np.zeros((B, K_max), dtype=np.bool_)
            m1, m2, fmeta = np.zeros((B, K_max), dtype=np.int32), np.zeros((B, K_max), dtype=np.int32), np.zeros((B, K_max, 4), dtype=np.uint8)
            m0 = np.zeros(B, dtype=np.float32)
            for bi, (_, f) in enumerate(chunk):
                ln = f[4].shape[0]
                af[bi, :ln] = f[4]; ac[bi, :ln, :ln] = f[5]; am[bi, :ln] = True
                lf = len(f[6])
                if lf > 0:
                    fm_u64[bi, :lf] = f[6]; fv[bi, :lf] = True
                    m1[bi, :lf] = f[7]; m2[bi, :lf] = f[8]; fmeta[bi, :lf] = f[9]
                m0[bi] = f[10]
            f_bin = ((fm_u64[..., None] >> self.bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)
            fp_log = torch.cat([torch.log1p(torch.from_numpy(fp1).to(self.device).float()), torch.log1p(torch.from_numpy(fp2).to(self.device).float())], dim=1)
            desc_t = torch.from_numpy(desc).to(self.device)
            fp_fwd = torch.cat([fp_log, desc_t], dim=1)
            fp_inv = torch.cat([fp_log, desc_t, torch.from_numpy(form12 / 20.0).to(self.device), torch.from_numpy((m0 / 500.0)[:, None]).to(self.device)], dim=1)

            af_t, ac_t, am_t = torch.from_numpy(af).to(self.device), torch.from_numpy(ac).long().to(self.device), torch.from_numpy(am).to(self.device)
            fb_t, fv_t = torch.from_numpy(f_bin).to(self.device), torch.from_numpy(fv).to(self.device)
            m1_t, m2_t, fm_t, m0_t = torch.from_numpy(m1).long().to(self.device), torch.from_numpy(m2).long().to(self.device), torch.from_numpy(fmeta).to(self.device), torch.from_numpy(m0).to(self.device)

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                p1 = self.v1(fp_fwd, af_t, ac_t, am_t, fb_t, fv_t, m1_t, m2_t, fm_t, m0_t).float().cpu().numpy()
                p2 = self.v2(fp_fwd, af_t, ac_t, am_t, fb_t, fv_t, m1_t, m2_t, fm_t, m0_t).float().cpu().numpy() if self.v2 is not None else p1
                mg, mt = self.inv.mol_enc(fp_inv)
                mg_np, mt_np = mg.float().cpu().numpy(), mt.float().cpu().numpy()

            for bi, (s, _) in enumerate(chunk):
                p1_n = p1[bi] / max(float(p1[bi].max()), 1e-8)
                p2_n = p2[bi] / max(float(p2[bi].max()), 1e-8)
                self.cache[s] = (p1_n, p2_n, mg_np[bi], mt_np[bi], form12[bi].astype(np.int32), float(m0[bi]), float(pl_chunk[bi]))

    def build_verifier_features_for_pool(
        self,
        smis: List[str],
        obs_1d: np.ndarray,
        q_sg: np.ndarray,
        q_st: np.ndarray,
        form_logp_map: Dict[Tuple[int, ...], float],
        k_peaks: int = 48,
    ):
        """
        Extracts for all N candidates in `smis`:
          - v1_base  : (N,) float32 (Pure SR-MGT v1 score)
          - v12_base : (N,) float32 (Zero-Ratio 0.5*(SR-MGT v1 + v2) consensus)
          - inv_sc   : (N,) float32 (Peak2Graph-LI v3 score, for Pareto search)
          - p1_list  : List[Optional[np.ndarray]]
          - pk_mz    : (N, 48) int32
          - pk_nl    : (N, 48) int32 (clamped implied neutral loss M0 - mz shifted to 0..261)
          - pk_cont  : (N, 48, 7) float32
          - summary18: (N, 18) float32
        """
        self.ensure_cached(smis)
        eps = 1e-8
        o = np.maximum(obs_1d, 0.0)
        o = o / max(float(o.max()), eps)
        on = o / (np.linalg.norm(o) + eps)
        os05 = np.sqrt(o) * self.mz_w05
        os05n = os05 / (np.linalg.norm(os05) + eps)
        os10 = np.sqrt(o) * self.mz_w10
        os10n = os10 / (np.linalg.norm(os10) + eps)
        ol = np.log1p(o * 100.0)
        oln = ol / (np.linalg.norm(ol) + eps)
        o_log_46 = ol / 4.62

        N = len(smis)
        v1_base = np.full(N, -1.0, dtype=np.float32)
        v12_base = np.full(N, -1.0, dtype=np.float32)
        inv_sc = np.full(N, -10.0, dtype=np.float32)
        p1_list: List[Optional[np.ndarray]] = [None] * N
        pk_mz = np.zeros((N, k_peaks), dtype=np.int32)
        pk_nl = np.zeros((N, k_peaks), dtype=np.int32)
        pk_cont = np.zeros((N, k_peaks, 7), dtype=np.float32)
        summary18 = np.zeros((N, 18), dtype=np.float32)

        def _views(p: np.ndarray):
            pn = p / (np.linalg.norm(p) + eps)
            ps05 = np.sqrt(p) * self.mz_w05
            ps10 = np.sqrt(p) * self.mz_w10
            pl = np.log1p(p * 100.0)
            cr = float(np.dot(pn, on))
            cs05 = float(np.dot(ps05 / (np.linalg.norm(ps05) + eps), os05n))
            cs10 = float(np.dot(ps10 / (np.linalg.norm(ps10) + eps), os10n))
            cl = float(np.dot(pl / (np.linalg.norm(pl) + eps), oln))
            base = 0.35 * cr + 0.35 * cs05 + 0.30 * cl
            return cr, cs05, cs10, cl, base, pl / 4.62

        min_f_lp = min(form_logp_map.values()) - 4.0 if form_logp_map else -14.0

        for i, s in enumerate(smis):
            val = self.cache.get(s)
            if val is None:
                continue
            p1, p2, mg, mt, f12, m0, pl_logit = val
            p1_list[i] = p1

            c1_r, c1_s05, c1_s10, c1_l, b1, p1_log = _views(p1)
            c2_r, c2_s05, c2_s10, c2_l, b2, p2_log = _views(p2)
            v1_base[i] = b1
            v12_base[i] = 0.5 * (b1 + b2)

            s_g = float(np.dot(q_sg, mg))
            s_m = float((q_st @ mt.T).max(axis=-1).mean())
            inv_sc[i] = (self.sg_w * s_g + self.sm_w * s_m) / (self.sg_w + self.sm_w)

            # Formula log-likelihood from Spec2FormulaNet
            ftup = form12_to_tuple(f12)
            f_lp = float(np.clip(form_logp_map.get(ftup, min_f_lp), -18.0, 0.0)) / 10.0
            is_top1_form = 1.0 if (form_logp_map and ftup == next(iter(form_logp_map))) else 0.0

            # Analytical theoretical (M, M+1, M+2) isotope consistency
            # f12 = [C(0), H(1), N(2), O(3), F(4), P(5), S(6), Cl(7), Br(8), I(9), Si(10), B(11)]
            nC, nN, nS, nCl, nBr, nSi = int(f12[0]), int(f12[2]), int(f12[6]), int(f12[7]), int(f12[8]), int(f12[10])
            th_r1 = 0.0108 * nC + 0.0037 * nN + 0.0080 * nS + 0.0470 * nSi
            th_r2 = 0.5 * th_r1 * th_r1 + 0.320 * nCl + 0.973 * nBr + 0.044 * nS + 0.031 * nSi
            m_int = int(round(m0))
            if 1 <= m_int <= 998:
                i_m0 = float(o[m_int - 1])
                i_m1 = float(o[m_int])
                i_m2 = float(o[m_int + 1])
                w_m = min(1.0, i_m0 / 0.05) if i_m0 >= 0.015 else 0.0
                err_r1 = w_m * abs((i_m1 / max(i_m0, 1e-4)) - th_r1)
                err_r2 = w_m * abs((i_m2 / max(i_m0, 1e-4)) - th_r2)
                exceed_hi = float(o[min(1000, m_int + 3):].sum())
            else:
                i_m0, err_r1, err_r2, exceed_hi = 0.0, 0.0, 0.0, 0.0

            summary18[i] = [
                c1_r, c1_s05, c1_s10, c1_l,
                c2_r, c2_s05, c2_s10, c2_l,
                min(b1, b2), abs(b1 - b2),
                s_g, s_m,
                f_lp, is_top1_form,
                float(np.clip(pl_logit, -6.0, 6.0)) / 6.0,
                math.log1p(i_m0 * 20.0),
                min(err_r1, 1.5),
                min(err_r2 + exceed_hi, 2.0),
            ]

            # Top-48 Union Peaks of S_obs and 0.5*(S_pred_v1 + S_pred_v2)
            union_int = np.maximum(o, 0.5 * (p1 + p2))
            top_p = np.argpartition(union_int, -k_peaks)[-k_peaks:]
            valid_p = union_int[top_p] > 1e-4
            if np.any(valid_p):
                vp = top_p[valid_p]
                vp = vp[np.argsort(-union_int[vp])]
                L = len(vp)
                mz_vals = vp + 1
                pk_mz[i, :L] = mz_vals
                # Implied neutral loss M0 - m/z: clamp(-10..250) -> 1..261 (0 = pad)
                nl_vals = np.clip(m_int - mz_vals, -10, 250) + 11
                pk_nl[i, :L] = nl_vals
                p_ave_log = 0.5 * (p1_log[vp] + p2_log[vp])
                # Even-electron parity indicator relative to Nitrogen Rule parity (M mod 2 == nN mod 2)
                n_par = ((mz_vals % 2) == (nN % 2)).astype(np.float32)
                pk_cont[i, :L, 0] = o_log_46[vp]
                pk_cont[i, :L, 1] = p1_log[vp]
                pk_cont[i, :L, 2] = p2_log[vp]
                pk_cont[i, :L, 3] = o_log_46[vp] - p_ave_log
                pk_cont[i, :L, 4] = np.maximum(p_ave_log - o_log_46[vp], 0.0)
                pk_cont[i, :L, 5] = mz_vals.astype(np.float32) / 500.0
                pk_cont[i, :L, 6] = n_par

        return v1_base, v12_base, inv_sc, p1_list, pk_mz, pk_nl, pk_cont, summary18


class SpectrumResidualVerifier(nn.Module):
    """
    Zero-Magic-Ratio Peak-Residual & Cycle-Consistent Neural Verifier (~0.55M params).
    Anchored residually around pure forward physics consensus 0.5*(SR-MGT v1 + v2), adding
    learned peak-level neutral-loss residual attention + isotope + formula + plausibility corrections!
    """

    def __init__(self, d_peak: int = 96, n_heads: int = 4, dropout: float = 0.20):
        super().__init__()
        self.mz_emb = nn.Embedding(1001, 32, padding_idx=0)
        self.nl_emb = nn.Embedding(263, 32, padding_idx=0)
        self.pk_in = nn.Sequential(nn.Linear(32 + 32 + 7, d_peak), nn.LayerNorm(d_peak), nn.GELU())
        enc_l = nn.TransformerEncoderLayer(
            d_model=d_peak, nhead=n_heads, dim_feedforward=d_peak * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.pk_enc = nn.TransformerEncoder(enc_l, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_peak * 2 + 18),
            nn.Linear(d_peak * 2 + 18, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        # Positive residual anchor on parameter-free forward physics consensus
        self.log_prior_tau = nn.Parameter(torch.tensor(math.log(14.0)))

    def forward(
        self,
        pk_mz: torch.Tensor,      # (..., 48) long
        pk_nl: torch.Tensor,      # (..., 48) long
        pk_cont: torch.Tensor,    # (..., 48, 7) float
        summary18: torch.Tensor,  # (..., 18) float
        v12_prior: torch.Tensor,  # (...,) float
    ) -> torch.Tensor:
        orig_shape = v12_prior.shape
        N = v12_prior.numel()
        L = pk_mz.size(-1)
        mz_f = pk_mz.reshape(N, L)
        nl_f = pk_nl.reshape(N, L)
        ct_f = pk_cont.reshape(N, L, 7)
        sm_f = summary18.reshape(N, 18)
        pr_f = v12_prior.reshape(N)

        pad = mz_f == 0
        safe_pad = pad.clone()
        empty = pad.all(dim=1)
        if empty.any():
            safe_pad[empty, 0] = False

        x = self.pk_in(torch.cat([self.mz_emb(mz_f), self.nl_emb(nl_f), ct_f], dim=-1))
        h = self.pk_enc(x, src_key_padding_mask=safe_pad)
        vm = (~pad).unsqueeze(-1).float()
        h_mean = (h * vm).sum(dim=1) / vm.sum(dim=1).clamp(min=1.0)
        h_max = h.masked_fill(pad.unsqueeze(-1), -1e4).amax(dim=1)
        h_max = torch.where(empty.unsqueeze(-1), torch.zeros_like(h_max), h_max)

        delta = self.head(torch.cat([h_mean, h_max, sm_f], dim=-1)).squeeze(-1)
        tau = self.log_prior_tau.exp().clamp(4.0, 30.0)
        return (tau * pr_f + delta).reshape(orig_shape)


# ==================== Training Helpers for Modules 1, 2, 4 ====================
def train_or_load_spec2formula(
    out_dir: Path,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    mol_form: np.ndarray,
    device: torch.device,
    amp_dtype,
    epochs: int = 18,
    batch_size: int = 512,
) -> Spec2FormulaNet:
    ckpt_p = out_dir / "v3_spec2formula_best.pt"
    model = Spec2FormulaNet(d_model=256, n_heads=8, n_layers=4, dropout=0.12).to(device)
    if ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=True)
        model.load_state_dict(ck)
        model.eval()
        print(f"  [Skip] Loaded existing Spec2FormulaNet: {ckpt_p}", flush=True)
        return model

    n_p = sum(p.numel() for p in model.parameters())
    print(f"\n=== [Stage A] Training Spec2FormulaNet ({n_p/1e6:.2f}M params, {epochs} ep, Valence-Exact AR) ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    n_tr = len(tr_idx)
    steps = (n_tr + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, total_steps=epochs * steps + 10, pct_start=0.10)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(42)
    va_sub = va_idx[:1500]
    best_vl = 1e9

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(n_tr)
        ls_sum = 0.0
        for s in range(0, n_tr, batch_size):
            gi = tr_idx[perm[s : s + batch_size]]
            obs = _mild_spec_aug_gpu(torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, gi)).to(device, non_blocking=True), p_aug=0.35)
            f_true = torch.from_numpy(mol_form[gi]).long().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = model.forward_loss(obs, f_true)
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
            ls_sum += float(loss.item())

        model.eval()
        vl_s, vb = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va_sub), 256):
                gi = va_sub[s : s + 256]
                obs = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, gi)).to(device)
                f_t = torch.from_numpy(mol_form[gi]).long().to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    vl_s += float(model.forward_loss(obs, f_t).item())
                vb += 1
        vl = vl_s / vb
        mark = ""
        if vl < best_vl:
            best_vl = vl
            torch.save(model.state_dict(), ckpt_p)
            mark = "*"
        if ep in (1, 5, 10, 15, epochs) or mark:
            print(f"  Spec2Formula Ep {ep:2d}/{epochs} | tr={ls_sum/steps:.4f} | val={vl:.4f} | {time.time()-t_ep:.1f}s {mark}", flush=True)

    model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
    model.eval()

    # Measure Top-1 & Top-5 Exact Formula Recall on 300 Val spectra!
    hit1 = hit5 = 0
    for gi in va_sub[:300]:
        obs1 = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))).to(device)
        preds = model.predict_top_formulas(obs1, beam_size=8, top_k=5)
        t_tup = form12_to_tuple(mol_form[gi])
        p_tups = [form12_to_tuple(p[0]) for p in preds]
        if p_tups and p_tups[0] == t_tup:
            hit1 += 1
        if t_tup in p_tups:
            hit5 += 1
    print(f"  [Spec2Formula Val Check (n=300)] Exact Formula Top-1 = {hit1/3:.1f}% | Top-5 = {hit5/3:.1f}%!", flush=True)
    return model


def train_or_load_chimera_synthesizer(
    out_dir: Path,
    tok: SmilesTokenizer,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    tr_tok: np.ndarray,
    tr_len: np.ndarray,
    tr_spec_nn4: np.ndarray,   # (n_tr, 4)
    va_spec_nn4: np.ndarray,   # (n_va_sub, 4)
    va_sub: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    mol_m0: np.ndarray,
    mol_form: np.ndarray,
    smiles_arr: np.ndarray,
    device: torch.device,
    amp_dtype,
    epochs: int = 24,
    batch_size: int = 256,
    grad_accum: int = 1,
) -> ChimeraMolSynthesizer:
    ckpt_p = out_dir / "v3_chimera_synthesizer_best.pt"
    resume_p = out_dir / "v3_chimera_resume.pt"
    max_len = 92
    model = ChimeraMolSynthesizer(vocab_size=len(tok), d_model=384, n_heads=8, ion_layers=3, enc_layers=3, dec_layers=6, max_len=max_len).to(device)
    if ckpt_p.exists() and not resume_p.exists():
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        print(f"  [Skip] Loaded existing ChimeraMolSynthesizer: {ckpt_p} (val_loss={ck.get('val_loss', -1):.4f})", flush=True)
        return model

    n_p = sum(p.numel() for p in model.parameters())
    print(f"\n=== [Stage B] Training ChimeraMolSynthesizer ({n_p/1e6:.2f}M params, {epochs} ep, 4-Seed Chimera + Formula Prefix) ===", flush=True)
    n_tr = len(tr_idx)
    va_tgt_tok = np.zeros((len(va_sub), max_len), dtype=np.int16)
    for i, gi in enumerate(va_sub):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        va_tgt_tok[i, : len(ids)] = ids

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    n_micro = (n_tr + batch_size - 1) // batch_size
    steps = (n_micro + grad_accum - 1) // grad_accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-4, total_steps=epochs * steps + 10, pct_start=0.10, anneal_strategy="cos")
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(2026)
    best_vl = 1e9
    start_ep = 1
    if resume_p.exists():
        rck = torch.load(resume_p, map_location=device, weights_only=False)
        model.load_state_dict(rck["state_dict"])
        opt.load_state_dict(rck["opt"])
        sched.load_state_dict(rck["sched"])
        best_vl = float(rck.get("best_vl", 1e9))
        start_ep = int(rck.get("epoch", 0)) + 1
        print(f"  [Resume] Resuming ChimeraMolSynthesizer from Ep {start_ep}/{epochs} (best_vl={best_vl:.4f})", flush=True)
    max_seed_L = 68  # Caps 4*68 = 272 seed memory tokens for fast FlashAttention

    for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        model.train()
        order = np.argsort(tr_len + rng.uniform(0, 6, size=n_tr))
        batches = [order[s : s + batch_size] for s in range(0, n_tr, batch_size)]
        rng.shuffle(batches)
        tr_l_sum = 0.0
        opt.zero_grad(set_to_none=True)

        for bi, loc in enumerate(batches):
            B = len(loc)
            tgt_gi = tr_idx[loc]
            s_locs = tr_spec_nn4[loc]          # (B, 4)
            s_gis = tr_idx[s_locs]             # (B, 4)

            L_t = int(tr_len[loc].max())
            L_s = min(max_seed_L, max(8, int(tr_len[s_locs].max())))
            tgt_seq = torch.from_numpy(tr_tok[loc, :L_t]).long().to(device, non_blocking=True)
            seeds_seq = torch.from_numpy(tr_tok[s_locs, :L_s]).long().to(device, non_blocking=True)

            # 15% Seed-0 dropout so decoder learns to splice from Seeds #1..#3 + Formula!
            drop_s0 = torch.rand(B, device=device) < 0.15
            if drop_s0.any():
                seeds_seq[drop_s0, 0, :] = 0

            obs_d = _mild_spec_aug_gpu(torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, tgt_gi)).to(device, non_blocking=True), p_aug=0.30)
            s_den_flat = csr_to_dense_batch(indptr, mz, intensity, s_gis.reshape(-1))
            seeds_d = torch.from_numpy(s_den_flat.reshape(B, 4, 1000)).to(device, non_blocking=True)
            seeds_m0 = torch.from_numpy(mol_m0[s_gis]).to(device, non_blocking=True)

            f12 = torch.from_numpy(mol_form[tgt_gi]).long().to(device, non_blocking=True)
            has_form = torch.rand(B, device=device) >= 0.20  # 20% unconditional fallback!

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(seeds_seq, obs_d, seeds_d, seeds_m0, f12, has_form, tgt_seq[:, :-1])
            loss_raw = F.cross_entropy(logits.float().reshape(-1, len(tok)), tgt_seq[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.02)
            loss = loss_raw / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                if torch.isfinite(loss):
                    loss.backward()

            if ((bi + 1) % grad_accum == 0) or (bi + 1 == len(batches)):
                if use_scaler:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(gn):
                        opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if torch.isfinite(loss_raw):
                tr_l_sum += float(loss_raw.item())

        model.eval()
        vl_s, vb = 0.0, 0
        val_bs = min(64, batch_size)
        with torch.no_grad():
            for s in range(0, len(va_sub), val_bs):
                e = min(len(va_sub), s + val_bs)
                B_v = e - s
                t_gi = va_sub[s:e]
                sl = va_spec_nn4[s:e]
                sg = tr_idx[sl]
                t_seq = torch.from_numpy(va_tgt_tok[s:e]).long().to(device)
                s_seq = torch.from_numpy(tr_tok[sl, :max_seed_L]).long().to(device)
                obs_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, t_gi)).to(device)
                sd_f = csr_to_dense_batch(indptr, mz, intensity, sg.reshape(-1)).reshape(B_v, 4, 1000)
                seeds_d = torch.from_numpy(sd_f).to(device)
                seeds_m0 = torch.from_numpy(mol_m0[sg]).to(device)
                f12 = torch.from_numpy(mol_form[t_gi]).long().to(device)
                hf = torch.ones(B_v, dtype=torch.bool, device=device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(s_seq, obs_d, seeds_d, seeds_m0, f12, hf, t_seq[:, :-1])
                vl_s += float(F.cross_entropy(logits.float().reshape(-1, len(tok)), t_seq[:, 1:].reshape(-1), ignore_index=0).item())
                vb += 1
        vl = vl_s / vb
        mark = ""
        if vl < best_vl:
            best_vl = vl
            torch.save({"state_dict": model.state_dict(), "vocab": tok.itos, "val_loss": vl, "epoch": ep}, ckpt_p)
            mark = "*"
        print(f"  Chimera Ep {ep:2d}/{epochs} | tr_loss={tr_l_sum/len(batches):.4f} | val_loss={vl:.4f} | {time.time()-t_ep:.1f}s {mark}", flush=True)
        torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best_vl": best_vl, "epoch": ep}, resume_p)

    if resume_p.exists():
        resume_p.unlink()
    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def train_or_load_residual_verifier(
    out_dir: Path,
    oracle: TripleOracleEngine,
    s2f: Spec2FormulaNet,
    inv_model: Peak2GraphLIv3,
    tr_idx: np.ndarray,
    tr_mg: torch.Tensor,
    inv_splits: np.ndarray,
    fwd_splits: np.ndarray,
    smiles_arr: np.ndarray,
    mol_m0: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    peak_mz: np.ndarray,
    peak_feat: np.ndarray,
    peak_mask: np.ndarray,
    device: torch.device,
    amp_dtype,
    n_train_pools: int = 3200,
    n_val_pools: int = 500,
    pool_k: int = 18,
    epochs: int = 14,
) -> SpectrumResidualVerifier:
    """
    Trains SpectrumResidualVerifier ONLY on molecules that are:
      - NOT in meta['split'] == 'test' (0.00% test leak on BOTH Benchmark A1 & A2!)
      - Held out from SR-MGT training (fwd_splits == 'validation'), so SR-MGT v1/v2 residuals
        match the EXACT real-world unseen distribution!
    Includes hard retrieved isomers, same-nominal-mass isobars (CH4<->O!), and GraphGA Frankenstein mutants!
    """
    ckpt_p = out_dir / "v3_residual_verifier_best.pt"
    verifier = SpectrumResidualVerifier(d_peak=96, n_heads=4, dropout=0.20).to(device)
    if ckpt_p.exists():
        verifier.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        verifier.eval()
        print(f"  [Skip] Loaded existing SpectrumResidualVerifier: {ckpt_p}", flush=True)
        return verifier

    t_v = time.time()
    print(f"\n=== [Stage C] Mining Hard Isobar + GraphGA-Mutant Pools & Training SpectrumResidualVerifier ===", flush=True)
    rng = np.random.default_rng(2026)

    # Unseen by SR-MGT (fwd_splits == 'validation') AND strictly outside meta['split'] == 'test'!
    cand_tr_q = np.where((inv_splits == "train") & (fwd_splits == "validation"))[0]
    cand_va_q = np.where((inv_splits == "val") & (fwd_splits == "validation"))[0]
    q_tr = rng.choice(cand_tr_q, size=min(n_train_pools, len(cand_tr_q)), replace=False)
    q_va = rng.choice(cand_va_q, size=min(n_val_pools, len(cand_va_q)), replace=False)
    all_q = np.concatenate([q_tr, q_va])

    # Build nominal-mass buckets on tr_idx for instant same-MW isobar lookup (CH4<->O, C2H4<->CO!)
    tr_nom = np.round(mol_m0[tr_idx]).astype(np.int32)
    nom_buckets: Dict[int, List[int]] = {}
    for gi, nm in zip(tr_idx.tolist(), tr_nom.tolist()):
        nom_buckets.setdefault(nm, []).append(gi)

    # Encode all_q spectra with Peak2Graph-LI v3 to retrieve hard spectral neighbors
    N_q = len(all_q)
    q_sgs = np.zeros((N_q, 512), dtype=np.float32)
    q_sts = np.zeros((N_q, 8, 96), dtype=np.float32)
    q_top10_gi = np.zeros((N_q, 10), dtype=np.int64)
    q_obs_list = []

    with torch.no_grad():
        for s in range(0, N_q, 256):
            e = min(N_q, s + 256)
            gi = all_q[s:e]
            raw_o = csr_to_dense_batch(indptr, mz, intensity, gi)
            obs_t = torch.from_numpy(raw_o / np.maximum(raw_o.max(1, keepdims=True), 1e-6)).to(device)
            # Apply realistic GC-MS cutoff/jitter noise ONLY to training queries (never to val queries!)
            if s < len(q_tr):
                n_tr_b = min(e, len(q_tr)) - s
                obs_t[:n_tr_b] = _mild_spec_aug_gpu(obs_t[:n_tr_b], p_aug=0.40)
            obs_np = obs_t.cpu().numpy()
            for r_i in range(len(gi)):
                q_obs_list.append(obs_np[r_i])
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                sg, st, _ = inv_model.spec_enc(
                    torch.from_numpy(peak_mz[gi]).to(device),
                    torch.from_numpy(peak_feat[gi]).to(device),
                    torch.from_numpy(peak_mask[gi]).to(device),
                    obs_t,
                )
                sims = torch.matmul(sg.float(), tr_mg.float().T)
                # Mask exact self if query came from tr_idx
                top_loc = torch.topk(sims, k=11, dim=1).indices.cpu().numpy()
            q_sgs[s:e] = sg.float().cpu().numpy()
            q_sts[s:e] = st.float().cpu().numpy()
            for r_i, g_id in enumerate(gi):
                cand_g = [int(tr_idx[l]) for l in top_loc[r_i] if int(tr_idx[l]) != int(g_id)][:10]
                while len(cand_g) < 10:
                    cand_g.append(int(tr_idx[0]))
                q_top10_gi[s + r_i] = cand_g

    # Assemble 18-candidate hard pools: [0 = True G*] + [8 P2G neighbors] + [5 same-MW isobars] + [4 GraphGA Frankenstein mutants]
    pools_smis: List[List[str]] = []
    q_form_maps: List[Dict[Tuple[int, ...], float]] = []

    for qi, gi in enumerate(all_q):
        true_res = canonicalize_tautomer(smiles_arr[gi])
        true_smi, true_ik = true_res if true_res else (smiles_arr[gi], "")
        seen = {true_ik} if true_ik else set()
        cands = [true_smi]

        # 1. Top-8 Peak2Graph retrieved neighbors
        for nb_gi in q_top10_gi[qi]:
            if len(cands) >= 9:
                break
            s_nb = smiles_arr[nb_gi]
            m_nb = Chem.MolFromSmiles(s_nb)
            ik_nb = Chem.MolToInchiKey(m_nb)[:14] if m_nb is not None else s_nb
            if ik_nb not in seen:
                seen.add(ik_nb)
                cands.append(s_nb)

        # 2. Up to 5 same-nominal-mass isobars/isomers (CH4<->O, C2H4<->CO!)
        nm = int(round(float(mol_m0[gi])))
        b_list = nom_buckets.get(nm, [])
        if b_list:
            picks = rng.choice(b_list, size=min(12, len(b_list)), replace=False)
            for b_gi in picks:
                if len(cands) >= 14:
                    break
                if int(b_gi) == int(gi):
                    continue
                s_iso = smiles_arr[b_gi]
                m_iso = Chem.MolFromSmiles(s_iso)
                ik_iso = Chem.MolToInchiKey(m_iso)[:14] if m_iso is not None else s_iso
                if ik_iso not in seen:
                    seen.add(ik_iso)
                    cands.append(s_iso)

        # 3. Fill remaining slots up to pool_k (18) with GraphGA Frankenstein mutants of true_smi & seed #1!
        mut_parents = [true_smi] + ([cands[1]] if len(cands) > 1 else [])
        for mp in mut_parents:
            if len(cands) >= pool_k:
                break
            nbrs = universal_atomic_neighbors(mp, float(mol_m0[gi]), seen, max_mw_diff=18.0)
            if nbrs:
                idxs = rng.choice(len(nbrs), size=min(pool_k - len(cands), len(nbrs)), replace=False)
                for ii in idxs:
                    csmi, cik, _ = nbrs[int(ii)]
                    seen.add(cik)
                    cands.append(csmi)
        while len(cands) < pool_k:
            cands.append(cands[-1])
        pools_smis.append(cands[:pool_k])

        # Spec2FormulaNet log-probs for this query
        obs_1 = torch.from_numpy(q_obs_list[qi][None]).to(device)
        f_preds = s2f.predict_top_formulas(obs_1, beam_size=6, top_k=5)
        q_form_maps.append({form12_to_tuple(fp): lp for fp, lp in f_preds})

    # Pre-cache all unique SMILES in one big batched GPU sweep!
    uniq_all = list({s for pl in pools_smis for s in pl})
    print(f"  Scoring {len(uniq_all):,} unique hard-pool molecules across SR-MGT v1/v2 + P2G + Plausibility Critic...", flush=True)
    for s in range(0, len(uniq_all), 2048):
        oracle.ensure_cached(uniq_all[s : s + 2048])
        if len(oracle.cache) > 55000:
            break  # Cache holds ~65k; remaining will cache on demand

    # Build compact training tensors: (N_q, K=18, ...)
    X_mz = np.zeros((N_q, pool_k, 48), dtype=np.int16)
    X_nl = np.zeros((N_q, pool_k, 48), dtype=np.int16)
    X_ct = np.zeros((N_q, pool_k, 48, 7), dtype=np.float16)
    X_sm = np.zeros((N_q, pool_k, 18), dtype=np.float32)
    X_pr = np.zeros((N_q, pool_k), dtype=np.float32)

    for qi in range(N_q):
        _, v12_b, _, _, pmz, pnl, pct, sm18 = oracle.build_verifier_features_for_pool(
            pools_smis[qi], q_obs_list[qi], q_sgs[qi], q_sts[qi], q_form_maps[qi], k_peaks=48
        )
        X_mz[qi] = pmz
        X_nl[qi] = pnl
        X_ct[qi] = pct.astype(np.float16)
        X_sm[qi] = sm18
        X_pr[qi] = v12_b
    oracle.cache.clear()
    print(f"  Built {N_q:,} x {pool_k} hard unseen-SR-MGT pools in {time.time()-t_v:.1f}s!", flush=True)

    n_tr_p = len(q_tr)
    va_base_acc = float((X_pr[n_tr_p:].argmax(axis=1) == 0).mean())
    print(f"  [Val Hard-Pool Baseline] Zero-Ratio 0.5*(v1+v2) Top-1 = {va_base_acc*100:.2f}% (n={len(q_va)})", flush=True)

    opt = torch.optim.AdamW(verifier.parameters(), lr=6e-4, weight_decay=1e-3)
    bs = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n_tr_p + bs - 1) // bs))
    best_acc = -1.0

    for ep in range(1, epochs + 1):
        verifier.train()
        perm = rng.permutation(n_tr_p)
        ls_s, nb = 0.0, 0
        for s in range(0, n_tr_p, bs):
            idx = perm[s : s + bs]
            logits = verifier(
                torch.from_numpy(X_mz[idx]).long().to(device),
                torch.from_numpy(X_nl[idx]).long().to(device),
                torch.from_numpy(X_ct[idx].astype(np.float32)).to(device),
                torch.from_numpy(X_sm[idx]).to(device),
                torch.from_numpy(X_pr[idx]).to(device),
            )  # (B, K)
            targets = torch.zeros(len(idx), dtype=torch.long, device=device)  # col 0 is always True G*
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
            opt.step()
            sched.step()
            ls_s += float(loss.item())
            nb += 1

        verifier.eval()
        hits = 0
        with torch.no_grad():
            for s in range(n_tr_p, N_q, 128):
                e = min(N_q, s + 128)
                sl = slice(s, e)
                lg = verifier(
                    torch.from_numpy(X_mz[sl]).long().to(device),
                    torch.from_numpy(X_nl[sl]).long().to(device),
                    torch.from_numpy(X_ct[sl].astype(np.float32)).to(device),
                    torch.from_numpy(X_sm[sl]).to(device),
                    torch.from_numpy(X_pr[sl]).to(device),
                )
                hits += int((lg.argmax(dim=1) == 0).sum().item())
        acc = hits / max(1, len(q_va))
        mark = ""
        if acc > best_acc:
            best_acc = acc
            torch.save(verifier.state_dict(), ckpt_p)
            mark = "*"
        if ep in (1, 4, 8, 11, epochs) or mark:
            print(f"  Verifier Ep {ep:2d}/{epochs} | ce={ls_s/nb:.4f} | val_pool_top1={acc*100:.2f}% (vs prior {va_base_acc*100:.2f}%) {mark}", flush=True)

    verifier.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
    verifier.eval()
    return verifier


# ==================== End-to-End NExtIMS v3.0 Solver & Multi-Benchmark Evaluator ====================
def solve_nextims_v3_query(
    obs_dense_1d: np.ndarray,
    s2f: Spec2FormulaNet,
    synth: ChimeraMolSynthesizer,
    tok: SmilesTokenizer,
    inv_model: Peak2GraphLIv3,
    oracle: TripleOracleEngine,
    verifier: SpectrumResidualVerifier,
    tr_idx: np.ndarray,
    tr_tok: np.ndarray,
    tr_mg: torch.Tensor,
    mol_m0: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    device: torch.device,
    amp_dtype,
    ga_gens: int = 2,
    max_per_gen: int = 90,
    critic_thresh: float = 0.42,
):
    obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
    obs_t1 = torch.from_numpy(obs_norm[None]).to(device)

    # 1. Stage 1a: Spec2FormulaNet -> Top-4 Valence-Valid Formula Hypotheses
    top_forms = s2f.predict_top_formulas(obs_t1, beam_size=8, top_k=5)
    form_logp_map = {form12_to_tuple(f12): lp for f12, lp in top_forms}

    # 2. Stage 1b: Peak2Graph-LI v3 -> Top-4 Train-Only Reference Seeds
    q_pmz, q_pft, q_pmk = dense_to_hybrid_peaks_single(obs_norm)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        q_sg, q_st, q_aux = inv_model.spec_enc(
            torch.from_numpy(q_pmz[None]).to(device),
            torch.from_numpy(q_pft[None]).to(device),
            torch.from_numpy(q_pmk[None]).to(device),
            obs_t1,
        )
        top4_loc = torch.topk(torch.matmul(q_sg.float(), tr_mg.float().T).squeeze(0), k=4).indices.cpu().numpy()
    q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
    aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
    # Use Spec2Formula's Top-1 formula MW if confident, averaged gently with est_mw for GraphGA window
    est_mw = estimate_mw_from_dense(obs_norm, aux_mw)
    if top_forms:
        f0 = top_forms[0][0]
        f0_mw = float(12*f0[0] + 1*f0[1] + 14*f0[2] + 16*f0[3] + 19*f0[4] + 31*f0[5] + 32*f0[6] + 35*f0[7] + 79*f0[8] + 127*f0[9] + 28*f0[10] + 11*f0[11])
        if 40.0 <= f0_mw <= 950.0:
            est_mw = 0.5 * est_mw + 0.5 * f0_mw

    # 3. Stage 2a: ChimeraMolSynthesizer Round 1 (Batched Beam Search across Top-4 Formulas + Unconditional!)
    max_seed_L = 68
    seed_gi = tr_idx[top4_loc]
    s_ids_1 = torch.from_numpy(tr_tok[top4_loc, :max_seed_L]).long().to(device).unsqueeze(0)  # (1, 4, L_s)
    s_den_1 = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device).unsqueeze(0)  # (1, 4, 1000)
    s_m0_1 = torch.from_numpy(mol_m0[seed_gi]).to(device).unsqueeze(0)  # (1, 4)

    hyp_f12 = [f12 for f12, _ in top_forms[:4]]
    hyp_has = [True] * len(hyp_f12) + [False]  # +1 Unconditional hypothesis!
    hyp_f12.append(np.zeros(12, dtype=np.int32))
    M = len(hyp_f12)

    f12_t = torch.from_numpy(np.stack(hyp_f12, axis=0)).long().to(device)
    hf_t = torch.tensor(hyp_has, dtype=torch.bool, device=device)

    uniq: Dict[str, str] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        b_seqs, _ = synth.beam_decode(
            s_ids_1.expand(M, -1, -1), obs_t1.expand(M, -1), s_den_1.expand(M, -1, -1), s_m0_1.expand(M, -1),
            f12_t, hf_t, beam_width=6, max_len=88,
        )
    for m_i in range(M):
        for w_i in range(b_seqs.size(1)):
            res = canonicalize_tautomer(tok.decode(b_seqs[m_i, w_i].cpu().tolist()))
            if res is not None and res[1] not in uniq:
                uniq[res[1]] = res[0]

    # Round 2 Multi-Seed Chimera Self-Refinement: feed Top-4 Round-1 candidates back as the 4 reference seeds!
    r1_smis = list(uniq.values())
    if len(r1_smis) >= 4:
        v1_r1, v12_r1, _, p1_r1, _, _, _, _ = oracle.build_verifier_features_for_pool(r1_smis, obs_norm, q_sg_np, q_st_np, form_logp_map)
        valid_r1 = [idx for idx in np.argsort(-v12_r1) if p1_r1[idx] is not None][:4]
        if len(valid_r1) == 4:
            r2_ids = np.zeros((1, 4, max_seed_L), dtype=np.int16)
            r2_den = np.zeros((1, 4, 1000), dtype=np.float32)
            r2_m0 = np.zeros((1, 4), dtype=np.float32)
            for k_i, idx in enumerate(valid_r1):
                ids = tok.encode(r1_smis[idx], max_len=max_seed_L)
                r2_ids[0, k_i, : len(ids)] = ids
                r2_den[0, k_i] = p1_r1[idx]
                r2_m0[0, k_i] = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(r1_smis[idx])))
            M2 = min(3, M)  # Top-2 formulas + Unconditional
            f2_idx = list(range(min(2, len(top_forms)))) + [M - 1]
            M2 = len(f2_idx)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                b2_seqs, _ = synth.beam_decode(
                    torch.from_numpy(r2_ids).long().to(device).expand(M2, -1, -1),
                    obs_t1.expand(M2, -1),
                    torch.from_numpy(r2_den).to(device).expand(M2, -1, -1),
                    torch.from_numpy(r2_m0).to(device).expand(M2, -1),
                    f12_t[f2_idx], hf_t[f2_idx], beam_width=4, max_len=88,
                )
            for m_i in range(M2):
                for w_i in range(b2_seqs.size(1)):
                    res = canonicalize_tautomer(tok.decode(b2_seqs[m_i, w_i].cpu().tolist()))
                    if res is not None and res[1] not in uniq:
                        uniq[res[1]] = res[0]

    neu_iks, neu_smis = list(uniq.keys()), list(uniq.values())
    v1_neu, _, _, _, _, _, _, _ = oracle.build_verifier_features_for_pool(neu_smis, obs_norm, q_sg_np, q_st_np, form_logp_map)
    best_neu_v1 = neu_smis[int(np.argmax(v1_neu))] if len(neu_smis) > 0 else None

    # 4. Stage 2b: RegioPlausibleExplorer (Formula-Diverse Pareto + Regio-Isomer + Plausibility Critic Pruning)
    expanded: Set[str] = set()
    form_cache: Dict[str, str] = {}
    for _gen in range(ga_gens):
        cands, iks = list(uniq.values()), list(uniq.keys())
        _, v12_g, inv_g, _, _, _, _, _ = oracle.build_verifier_features_for_pool(cands, obs_norm, q_sg_np, q_st_np, form_logp_map)
        for ik, sm in zip(iks, cands):
            if ik not in form_cache:
                mf = Chem.MolFromSmiles(sm)
                form_cache[ik] = rdMolDescriptors.CalcMolFormula(mf) if mf is not None else ""
        parents, used_forms = [], set()
        for ord_arr in (np.argsort(-v12_g), np.argsort(-inv_g)):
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
            for idx in np.argsort(-v12_g):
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
            for csmi, _cik, cmw in regio_safe_neighbors(psmi, est_mw, seen_iks, max_mw_diff=20.0):
                cres = canonicalize_tautomer(csmi)
                if cres is None:
                    continue
                tc_smi, tc_ik = cres
                if tc_ik not in seen_iks and tc_ik not in new_pool:
                    new_pool[tc_ik] = (tc_smi, abs(cmw - est_mw))
        if not new_pool:
            continue

        if oracle.critic is not None:
            items = list(new_pool.items())
            probs = oracle.critic.score_batch([v[0] for _, v in items], device)
            kept = [(ik, sm, float(pr), dm) for (ik, (sm, dm)), pr in zip(items, probs) if pr >= critic_thresh]
            kept.sort(key=lambda t: (-t[2], t[3]))
            for tc_ik, tc_smi, _pr, _dm in kept[:max_per_gen]:
                uniq[tc_ik] = tc_smi
        else:
            for tc_ik, (tc_smi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[:max_per_gen]:
                uniq[tc_ik] = tc_smi

    # 5. Stage 3: Score surviving pool with ALL 3 rankers (Pure SR-MGT v1 | Dual SR-MGT v1+v2 | SpectrumResidualVerifier)
    all_iks, all_smis = list(uniq.keys()), list(uniq.values())
    v1_f, v12_f, _, _, pmz, pnl, pct, sm18 = oracle.build_verifier_features_for_pool(all_smis, obs_norm, q_sg_np, q_st_np, form_logp_map)
    with torch.no_grad():
        ver_f = verifier(
            torch.from_numpy(pmz).long().to(device),
            torch.from_numpy(pnl).long().to(device),
            torch.from_numpy(pct).to(device),
            torch.from_numpy(sm18).to(device),
            torch.from_numpy(v12_f).to(device),
        ).cpu().numpy()

    def _top5(sc_arr):
        ord_i = np.argsort(-sc_arr)[:5]
        return [(all_smis[k], float(sc_arr[k]), all_iks[k]) for k in ord_i]

    return {
        "best_neu_v1": best_neu_v1,
        "neu_iks": neu_iks,
        "all_iks": all_iks,
        "top5_v1": _top5(v1_f),
        "top5_v12": _top5(v12_f),
        "top5_ver": _top5(ver_f),
        "top1_pred_form": top_forms[0][0] if top_forms else None,
        "top5_pred_forms": [f for f, _ in top_forms],
    }


def evaluate_benchmark_suite(
    bench_name: str,
    eval_indices: np.ndarray,
    smiles_arr: np.ndarray,
    mol_form: np.ndarray,
    s2f: Spec2FormulaNet,
    synth: ChimeraMolSynthesizer,
    tok: SmilesTokenizer,
    inv_model: Peak2GraphLIv3,
    oracle: TripleOracleEngine,
    verifier: SpectrumResidualVerifier,
    tr_idx: np.ndarray,
    tr_tok: np.ndarray,
    tr_mg: torch.Tensor,
    mol_m0: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    device: torch.device,
    amp_dtype,
) -> Dict:
    print(f"\n=== Evaluating {bench_name} (n={len(eval_indices)}, 0% PubChem, 0% Leak) ===", flush=True)
    t_b = time.time()
    oracle.cache.clear()

    s2f_h1 = s2f_h5 = n_pool = f_pool = 0
    stats = {
        "v3_neural_pure_v1": {"ex": 0, "form": 0, "tan": []},
        "v3_explorer_pure_v1": {"ex": 0, "form": 0, "tan": []},
        "v3_explorer_dual_v1v2": {"ex": 0, "form": 0, "tan": []},
        "v3_full_residual_verifier": {"ex": 0, "form": 0, "tan": []},
    }

    for qi, gi in enumerate(eval_indices):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        res = solve_nextims_v3_query(
            obs, s2f, synth, tok, inv_model, oracle, verifier,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, device, amp_dtype,
        )
        t_res = canonicalize_tautomer(smiles_arr[gi])
        true_mol = Chem.MolFromSmiles(t_res[0] if t_res else smiles_arr[gi])
        true_ik = Chem.MolToInchiKey(true_mol)[:14]
        true_form = rdMolDescriptors.CalcMolFormula(true_mol)
        true_mac = MACCSkeys.GenMACCSKeys(true_mol)
        true_ftup = form12_to_tuple(mol_form[gi])

        p_ftups = [form12_to_tuple(f) for f in res["top5_pred_forms"]]
        if p_ftups and p_ftups[0] == true_ftup:
            s2f_h1 += 1
        if true_ftup in p_ftups:
            s2f_h5 += 1

        if true_ik in res["neu_iks"]:
            n_pool += 1
        if true_ik in res["all_iks"]:
            f_pool += 1

        picks = {
            "v3_neural_pure_v1": res["best_neu_v1"],
            "v3_explorer_pure_v1": res["top5_v1"][0][0] if res["top5_v1"] else None,
            "v3_explorer_dual_v1v2": res["top5_v12"][0][0] if res["top5_v12"] else None,
            "v3_full_residual_verifier": res["top5_ver"][0][0] if res["top5_ver"] else None,
        }
        for k, sm in picks.items():
            if sm is not None:
                m = Chem.MolFromSmiles(sm)
                stats[k]["ex"] += int(Chem.MolToInchiKey(m)[:14] == true_ik)
                stats[k]["form"] += int(rdMolDescriptors.CalcMolFormula(m) == true_form)
                stats[k]["tan"].append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(m)))
            else:
                stats[k]["tan"].append(0.0)

        if (qi + 1) % 100 == 0:
            c = qi + 1
            s_neu = stats["v3_neural_pure_v1"]["ex"] / c * 100
            s_v1 = stats["v3_explorer_pure_v1"]["ex"] / c * 100
            s_v12 = stats["v3_explorer_dual_v1v2"]["ex"] / c * 100
            s_ver = stats["v3_full_residual_verifier"]["ex"] / c * 100
            f_ver = stats["v3_full_residual_verifier"]["form"] / c * 100
            m_ver = float(np.mean(stats["v3_full_residual_verifier"]["tan"]))
            print(
                f"  [{bench_name}] {c:3d}/{len(eval_indices)} | NeuPool={n_pool/c*100:.1f}%->FinPool={f_pool/c*100:.1f}% "
                f"| Neu={s_neu:.2f}% | +Exp(v1)={s_v1:.2f}% | +Exp(v1+v2)={s_v12:.2f}% "
                f"| v3.0 Full={s_ver:.2f}% (Form={f_ver:.2f}%, MACCS={m_ver:.4f}) | {time.time()-t_b:.0f}s",
                flush=True,
            )

    n = len(eval_indices)
    out = {
        "n": n,
        "spec2formula_top1": s2f_h1 / n,
        "spec2formula_top5": s2f_h5 / n,
        "neural_pool_recall": n_pool / n,
        "final_pool_recall": f_pool / n,
    }
    for k, st in stats.items():
        out[k] = {
            "exact_top1": st["ex"] / n,
            "formula_top1": st["form"] / n,
            "maccs_tan1": float(np.mean(st["tan"])),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="NExtIMS v3.0 From-Scratch Breakthrough Pipeline")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--p2g-ckpt", type=str, required=True)
    parser.add_argument("--srmgt-v1-ckpt", type=str, required=True)
    parser.add_argument("--srmgt-v2-ckpt", type=str, default="")
    parser.add_argument("--critic-ckpt", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--s2f-epochs", type=int, default=18)
    parser.add_argument("--s2f-bs", type=int, default=512)
    parser.add_argument("--chimera-epochs", type=int, default=24)
    parser.add_argument("--chimera-bs", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--train-only", action="store_true", help="Stop after saving Spec2FormulaNet + ChimeraMolSynthesizer")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "nextims_v3_verification.json"

    print(f"=== [Init] NExtIMS v3.0 From-Scratch Build (device={device}, amp={amp_dtype}) ===", flush=True)
    root = Path(args.data_root)
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    smiles_arr = meta["smiles"].astype(str).to_numpy()
    inv_splits = meta["split"].to_numpy()
    fwd_splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)

    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
    mol_m0 = np.load(root / "cache_srmgt" / "mol_m0.npy").astype(np.float32)
    mol_form = np.load(root / "cache_srmgt" / "mol_formula.npy").astype(np.int32)

    tr_idx = np.where(inv_splits == "train")[0]
    va_idx = np.where(inv_splits == "val")[0]
    # Benchmark A1: Exact historical Standard Unseen 400 (apples-to-apples vs v2.1 61.50%!)
    te_std400 = np.where(inv_splits == "test")[0][: args.eval_n]
    # Benchmark A2: Strict Double-Unseen 400 (apples-to-apples vs v2.1 38.50% / v2.2 40.25%!)
    du_all = np.where((inv_splits == "test") & (fwd_splits == "test"))[0]
    te_du400 = np.random.default_rng(42).choice(du_all, size=min(args.eval_n, len(du_all)), replace=False)

    # Load Peak2Graph-LI v3 & build Train-Only retrieval bank + Spec->Mol Top-4 pairs
    inv_model = Peak2GraphLIv3().to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    mm = "r" if args.mmap else None
    fp_u8 = np.load(root / "cache_fwd_countfp" / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(root / "cache_fwd_countfp" / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(root / "cache_fwd_countfp" / "chem_desc_f32.npy").astype(np.float32)

    n_tr = len(tr_idx)
    tr_mg = torch.empty((n_tr, 512), dtype=torch.float16, device=device)
    with torch.no_grad():
        for s in range(0, n_tr, 1024):
            e = min(n_tr, s + 1024)
            gi = tr_idx[s:e]
            mx = torch.cat([
                torch.log1p(torch.from_numpy(np.array(fp_u8[gi])).to(device).float()),
                torch.log1p(torch.from_numpy(np.array(topo_u8[gi])).to(device).float()),
                torch.from_numpy(desc_f32[gi]).to(device),
                torch.from_numpy(mol_form[gi].astype(np.float32) / 20.0).to(device),
                torch.from_numpy((mol_m0[gi] / 500.0)[:, None]).to(device),
            ], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                mg, _ = inv_model.mol_enc(mx)
            tr_mg[s:e] = mg.half()
    del fp_u8, topo_u8

    print("  Extracting Hybrid Peak Tensors & Mining Train-Only Top-4 Chimera Seed Sets...", flush=True)
    peak_mz, peak_feat, peak_mask = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)
    print(f"    Extracted hybrid peaks ({len(peak_mz):,}) in {time.time()-t0:.1f}s", flush=True)

    nn_cache = out_dir / "v3_seed_nn4_cache.npz"
    va_sub = va_idx[:2000]
    if nn_cache.exists():
        nc = np.load(nn_cache)
        tr_spec_nn4, va_spec_nn4 = nc["tr_spec_nn4"], nc["va_spec_nn4"]
        print(f"    Loaded cached Top-4 seed tables from {nn_cache}", flush=True)
    else:
        tr_sg = torch.empty((n_tr, 512), dtype=torch.float16, device="cpu")
        with torch.no_grad():
            for s in range(0, n_tr, 256):
                e = min(n_tr, s + 256)
                gi = tr_idx[s:e]
                obs = csr_to_dense_batch(indptr, mz, intensity, gi)
                dspec = torch.from_numpy(obs / np.maximum(obs.max(1, keepdims=True), 1e-6)).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    sg, _, _ = inv_model.spec_enc(
                        torch.from_numpy(peak_mz[gi]).to(device),
                        torch.from_numpy(peak_feat[gi]).to(device),
                        torch.from_numpy(peak_mask[gi]).to(device),
                        dspec,
                    )
                tr_sg[s:e] = sg.half().cpu()
        print(f"    Encoded {n_tr:,} Train spectra in {time.time()-t0:.1f}s; computing Top-4 retrieval...", flush=True)

        tr_spec_nn4 = np.zeros((n_tr, 4), dtype=np.int32)
        with torch.no_grad():
            for s in range(0, n_tr, 256):
                e = min(n_tr, s + 256)
                sim = torch.matmul(tr_sg[s:e].to(device, dtype=torch.float16), tr_mg.T)
                sim[torch.arange(e - s, device=device), torch.arange(s, e, device=device)] = -1e4
                tr_spec_nn4[s:e] = torch.topk(sim, k=4, dim=1).indices.cpu().numpy()
        del tr_sg

        va_spec_nn4 = np.zeros((len(va_sub), 4), dtype=np.int32)
        with torch.no_grad():
            for s in range(0, len(va_sub), 128):
                e = min(len(va_sub), s + 128)
                gi = va_sub[s:e]
                obs = csr_to_dense_batch(indptr, mz, intensity, gi)
                dspec = torch.from_numpy(obs / np.maximum(obs.max(1, keepdims=True), 1e-6)).to(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    q_sg, _, _ = inv_model.spec_enc(
                        torch.from_numpy(peak_mz[gi]).to(device),
                        torch.from_numpy(peak_feat[gi]).to(device),
                        torch.from_numpy(peak_mask[gi]).to(device),
                        dspec,
                    )
                va_spec_nn4[s:e] = torch.topk(torch.matmul(q_sg.half(), tr_mg.T), k=4, dim=1).indices.cpu().numpy()
        np.savez_compressed(nn_cache, tr_spec_nn4=tr_spec_nn4, va_spec_nn4=va_spec_nn4)
        print(f"    Cached Top-4 seed tables to {nn_cache} ({time.time()-t0:.1f}s)", flush=True)

    # Build Tokenizer on Train SMILES
    tok = SmilesTokenizer()
    tok.fit(smiles_arr[tr_idx].tolist(), min_freq=5)
    max_len = 92
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    tr_len = np.zeros(n_tr, dtype=np.int16)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids
        tr_len[i] = len(ids)

    # Free GPU memory during Stage A & B training (critical for 4 GB VRAM GPUs!)
    inv_model.to("cpu")
    tr_mg_cpu = tr_mg.cpu()
    del tr_mg
    torch.cuda.empty_cache()

    # ==================== Stage A: Train/Load Spec2FormulaNet ====================
    s2f = train_or_load_spec2formula(out_dir, tr_idx, va_idx, indptr, mz, intensity, mol_form, device, amp_dtype, epochs=args.s2f_epochs, batch_size=args.s2f_bs)
    s2f.to("cpu")
    torch.cuda.empty_cache()

    # ==================== Stage B: Train/Load ChimeraMolSynthesizer ====================
    synth = train_or_load_chimera_synthesizer(
        out_dir, tok, tr_idx, va_idx, tr_tok, tr_len, tr_spec_nn4, va_spec_nn4, va_sub,
        indptr, mz, intensity, mol_m0, mol_form, smiles_arr, device, amp_dtype,
        epochs=args.chimera_epochs, batch_size=args.chimera_bs, grad_accum=args.grad_accum,
    )
    if args.train_only:
        print(f"\n=== [--train-only] Saved Spec2FormulaNet & ChimeraMolSynthesizer to {out_dir} ({time.time()-t0:.1f}s) ===", flush=True)
        return
    torch.cuda.empty_cache()
    inv_model.to(device)
    s2f.to(device)
    tr_mg = tr_mg_cpu.to(device)
    del tr_mg_cpu

    # ==================== Stage C: Load Physics Oracles + Critic & Train SpectrumResidualVerifier ====================
    srmgt_v1 = SRMGTVerifier().to(device)
    srmgt_v1.load_state_dict(torch.load(args.srmgt_v1_ckpt, map_location=device, weights_only=True))
    srmgt_v1.eval()
    for p in srmgt_v1.parameters():
        p.requires_grad_(False)

    srmgt_v2 = None
    if args.srmgt_v2_ckpt and Path(args.srmgt_v2_ckpt).exists():
        srmgt_v2 = SRMGTForwardV2().to(device)
        ck2 = torch.load(args.srmgt_v2_ckpt, map_location=device, weights_only=False)
        srmgt_v2.load_state_dict(ck2["state_dict"] if isinstance(ck2, dict) and "state_dict" in ck2 else ck2)
        srmgt_v2.eval()
        for p in srmgt_v2.parameters():
            p.requires_grad_(False)
        print(f"  Loaded SR-MGT v2 physics model: {args.srmgt_v2_ckpt}", flush=True)

    critic = None
    if args.critic_ckpt and Path(args.critic_ckpt).exists():
        critic = load_plausibility_critic(args.critic_ckpt, device)
        print(f"  Loaded ChEMBL37+COCONUT2 Plausibility Critic: {args.critic_ckpt}", flush=True)

    oracle = TripleOracleEngine(srmgt_v1, srmgt_v2, inv_model, critic, device, amp_dtype)
    verifier = train_or_load_residual_verifier(
        out_dir, oracle, s2f, inv_model, tr_idx, tr_mg, inv_splits, fwd_splits,
        smiles_arr, mol_m0, indptr, mz, intensity, peak_mz, peak_feat, peak_mask, device, amp_dtype,
    )
    del peak_mz, peak_feat, peak_mask

    # ==================== Stage D: Evaluate ALL 3 Benchmarks ====================
    summary: Dict = json.loads(res_json.read_text(encoding="utf-8")) if res_json.exists() else {}

    if "benchmark_a2_double_unseen400" not in summary:
        summary["benchmark_a2_double_unseen400"] = evaluate_benchmark_suite(
            "Double-Unseen 400 (0% Seen by ANY Model)", te_du400, smiles_arr, mol_form,
            s2f, synth, tok, inv_model, oracle, verifier, tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, device, amp_dtype,
        )
        res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "benchmark_a1_standard_unseen400" not in summary:
        summary["benchmark_a1_standard_unseen400"] = evaluate_benchmark_suite(
            "Standard Unseen 400 (Historical Benchmark A)", te_std400, smiles_arr, mol_form,
            s2f, synth, tok, inv_model, oracle, verifier, tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, device, amp_dtype,
        )
        res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Benchmark B: Real Unseen Shimadzu GC-MS Cannabinoids
    print("\n=== Evaluating Benchmark B: Real Unseen Shimadzu GC-MS (NExtIMS v3.0, 0% PubChem) ===", flush=True)
    ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    real_out = []
    for cname, plist, tsmi in REAL_CASES:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        res = solve_nextims_v3_query(
            obs, s2f, synth, tok, inv_model, oracle, verifier,
            tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, device, amp_dtype,
        )
        t_res = canonicalize_tautomer(tsmi)
        tmol = Chem.MolFromSmiles(t_res[0] if t_res else tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        tfp = ecfp_gen.GetFingerprint(tmol)

        print(f"\n  Target: {cname} (NeuralInPool={tik in res['neu_iks']}, FinalInPool={tik in res['all_iks']}, PoolSize={len(res['all_iks'])})", flush=True)
        mode_dict = {}
        for mkey, t5 in [("pure_v1", res["top5_v1"]), ("dual_v1v2", res["top5_v12"]), ("v3_verifier", res["top5_ver"])]:
            arr, ex_rk = [], None
            for rk, (sm, sc, ik) in enumerate(t5, 1):
                mol = Chem.MolFromSmiles(sm)
                mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol))
                etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol))
                fm = rdMolDescriptors.CalcMolFormula(mol)
                ex = (ik == tik)
                if ex and ex_rk is None:
                    ex_rk = rk
                if mkey == "v3_verifier":
                    print(f"    #{rk}: Score={sc:6.3f} | {fm:10s} | MACCS={mtan:.3f} | ECFP4={etan:.3f} | {'EXACT MATCH!' if ex else ''}", flush=True)
                    print(f"         SMILES: {sm}", flush=True)
                arr.append({"rank": rk, "smiles": sm, "formula": fm, "score": sc, "maccs": mtan, "ecfp4": etan, "exact": ex})
            mode_dict[mkey] = {"exact_rank_in_top5": ex_rk, "top5": arr}
        real_out.append({
            "target": cname,
            "neural_in_pool": (tik in res["neu_iks"]),
            "final_in_pool": (tik in res["all_iks"]),
            "pool_size": len(res["all_iks"]),
            "rankings": mode_dict,
        })
    summary["benchmark_b_real_gcms"] = real_out
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print("  NExtIMS v3.0 — FINAL SUMMARY")
    print("=" * 100)
    for bkey, label in [("benchmark_a2_double_unseen400", "Double-Unseen 400 (vs v2.2 40.25%)"), ("benchmark_a1_standard_unseen400", "Standard Unseen 400 (vs v2.1 61.50%)")]:
        b = summary[bkey]
        print(f"  [{label}] Spec2Formula Top-1={b['spec2formula_top1']*100:.2f}% / Top-5={b['spec2formula_top5']*100:.2f}% | NeuPool={b['neural_pool_recall']*100:.2f}% -> FinPool={b['final_pool_recall']*100:.2f}%")
        for mk in ("v3_neural_pure_v1", "v3_explorer_pure_v1", "v3_explorer_dual_v1v2", "v3_full_residual_verifier"):
            m = b[mk]
            print(f"    {mk:<28s}: Exact@1 = {m['exact_top1']*100:6.2f}% | Formula@1 = {m['formula_top1']*100:6.2f}% | MACCS = {m['maccs_tan1']:.4f}")
    print("=" * 100)
    print(f"Saved complete v3.0 report to: {res_json}", flush=True)


if __name__ == "__main__":
    main()
