"""
From-Zero Ratio-Free Comparison: Approach A vs Approach B
(Eliminating Fixed Ratios & Closing the NIST17 <-> Real GC-MS Gap)

Shared Universal Foundations (0% PubChem, 0% Test Leak, 0 Domain Rules):
  - Layer 1 (Symmetric Instrument-Invariant Noise-Floor Alignment):
      Detects query effective noise floor and masks predicted peaks below 0.8 * floor before comparison.
  - Layer 2 (Universal Tautomer Canonicalization):
      Canonicalizes all generated molecules via RDKit TautomerEnumerator (eliminating thermodynamically
      impossible enols like C=C(O)O-Ar via universal chemistry, zero domain rules).
  - Pareto Dual-Front Beam (Zero Ratio in Exploration):
      Expands Top-2 by Forward + Top-2 by Inverse at each Graph-Search generation.

Compared Scorers (all on the exact same Layer-1+2 Pareto-Beam candidate pools):
  - Ref_fixed_065_035       : Old manual fixed ratio (reference baseline only)
  - Approach_A_Dynamic      : Query-Adaptive Confidence-Weighted Fusion (NO fixed global ratio!)
  - Approach_B_Unified_EBM  : Single Unified Noise-Augmented Verifier E_theta(G, S_obs)
                              trained on NIST17 Train with realistic GC-MS noise augmentation
                              (1 single scalar output -> NO fusion ratio exists at all!)

Evaluated across 3 Benchmarks:
  1. Benchmark A-Clean   : 400 independent unseen NIST17 test molecules (clean spectra)
  2. Benchmark A-RealSim : Exact same 400 unseen test molecules with simulated real GC-MS degradation
                           (1.5% low-intensity cutoff + +/-18% intensity jitter + m/z quadrupole tilt)
  3. Benchmark B-Real    : Real unseen Shimadzu GC-MS cannabinoids (d9-THCO & HHCH) — 100% PubChem-free!
"""

import argparse
import json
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
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

from eval_universal_graph_search import universal_atomic_neighbors
from train_rag_mol_editor import (
    Peak2GraphLIv3,
    RAGMolEditorTransformer,
    SRMGTVerifier,
    SmilesTokenizer,
    _featurize_mol_dual,
    csr_to_dense_batch,
    estimate_mw_from_dense,
    extract_hybrid_peak_tensors,
)
from train_srmgt_v2 import SRMGTForwardV2

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(32)
_TAUT_ENUM.SetMaxTransforms(32)


def canonicalize_tautomer(smi: str) -> Optional[Tuple[str, str]]:
    """Layer 2: Universal chemistry tautomer canonicalization (zero domain rules)."""
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() < 2:
        return None
    try:
        cm = _TAUT_ENUM.Canonicalize(m)
        if cm is None or cm.GetNumAtoms() < 2:
            cm = m
        csmi = Chem.MolToSmiles(cm, isomericSmiles=False)
        ik = Chem.MolToInchiKey(cm)[:14]
        return csmi, ik
    except Exception:
        try:
            return Chem.MolToSmiles(m, isomericSmiles=False), Chem.MolToInchiKey(m)[:14]
        except Exception:
            return None


def degrade_spectrum_realsim(obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate real quadrupole GC-MS domain shift: 1.5% cutoff + +/-18% jitter + m/z slope tilt."""
    mx = float(obs.max())
    if mx <= 0:
        return obs.copy()
    rel = obs / mx
    # m/z transmission tilt
    mz_grid = np.arange(1, 1001, dtype=np.float32)
    alpha = float(rng.uniform(-0.22, 0.22))
    tilt = (mz_grid / 200.0) ** alpha
    jitter = np.exp(rng.normal(0.0, 0.16, size=1000)).astype(np.float32)
    deg = rel * tilt * jitter
    deg[deg < 0.015] = 0.0  # Real GC-MS low-intensity cutoff (~1.5%)
    dmx = float(deg.max())
    if dmx <= 0:
        return rel.astype(np.float32)
    return (deg / dmx).astype(np.float32)


def dense_to_hybrid_peaks_single(obs_1d: np.ndarray):
    nz = np.where(obs_1d > 0)[0]
    if len(nz) == 0:
        return np.zeros(80, dtype=np.int16), np.zeros((80, 10), dtype=np.float32), np.zeros(80, dtype=np.bool_)
    p_ind = np.array([0, len(nz)], dtype=np.int64)
    pmz, pft, pmk = extract_hybrid_peak_tensors(p_ind, (nz + 1).astype(np.int32), obs_1d[nz], max_peaks=80, top_int=48)
    return pmz[0], pft[0], pmk[0]


def augment_dense_batch_gpu(dspec: torch.Tensor, p_aug: float = 0.65) -> torch.Tensor:
    """
    On-GPU Real-Instrument Noise Augmentation for Approach B training:
      - Random low-intensity cutoff (0.5% to 3.5%)
      - Multiplicative peak intensity jitter
      - Random m/z transmission slope tilt
    """
    B, D = dspec.shape
    device = dspec.device
    out = dspec.clone()
    do_aug = torch.rand(B, device=device) < p_aug
    if not do_aug.any():
        return out
    idx = torch.where(do_aug)[0]
    sub = out[idx]
    n = sub.size(0)
    # 1. Multiplicative jitter
    jitter = torch.exp(torch.randn_like(sub) * 0.18)
    # 2. Quadrupole m/z tilt
    mz_grid = torch.linspace(1.0, 1000.0, D, device=device).unsqueeze(0) / 200.0
    alpha = (torch.rand(n, 1, device=device) - 0.5) * 0.50
    tilt = mz_grid ** alpha
    sub = sub * jitter * tilt
    sub = sub / sub.amax(dim=1, keepdim=True).clamp(min=1e-6)
    # 3. Random instrument noise-floor cutoff
    cutoff = 0.005 + torch.rand(n, 1, device=device) * 0.030
    sub = torch.where(sub >= cutoff, sub, torch.zeros_like(sub))
    # Fallback if all zeroed
    mx = sub.amax(dim=1, keepdim=True)
    sub = torch.where(mx > 1e-6, sub / mx.clamp(min=1e-6), out[idx])
    out[idx] = sub
    return out


class SwiGLUMlp(nn.Module):
    def __init__(self, dim: int, mult: float = 1.5, drop: float = 0.20):
        super().__init__()
        inner = int(dim * mult)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, inner * 2)
        self.fc2 = nn.Linear(inner, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        g, v = self.fc1(self.norm(x)).chunk(2, dim=-1)
        return x + self.drop(self.fc2(F.silu(g) * v))


class UnifiedNoiseAugVerifier(nn.Module):
    """
    Approach B: Single Unified Noise-Augmented Cross-Modal Energy Verifier E_theta(G, S_obs).
    Outputs ONE single unified energy scalar (NO fusion ratio exists at all!).
    Trained with realistic GC-MS noise augmentation (random low-intensity cutoffs, jitter, m/z tilt).
    """

    def __init__(self, mol_in_dim: int = 10443, h_dim: int = 1024, g_dim: int = 512, m_tok: int = 8, t_dim: int = 96):
        super().__init__()
        self.m_tok = m_tok
        self.t_dim = t_dim
        self.register_buffer("mz_sqrt", torch.sqrt(torch.arange(1, 1001, dtype=torch.float32) / 100.0))

        # Molecule Encoder (SwiGLU)
        self.mol_in = nn.Sequential(nn.Dropout(0.18), nn.Linear(mol_in_dim, h_dim), nn.LayerNorm(h_dim), nn.SiLU())
        self.mol_blocks = nn.ModuleList([SwiGLUMlp(h_dim, 1.5, 0.22) for _ in range(4)])
        self.mol_g = nn.Linear(h_dim, g_dim)
        self.mol_t = nn.Linear(h_dim, m_tok * t_dim)

        # Spectrum Encoder (Multi-view 3-channel: raw, sqrt*mz, log1p -> 3000d -> SwiGLU)
        self.spec_in = nn.Sequential(nn.Linear(3000, h_dim), nn.LayerNorm(h_dim), nn.SiLU())
        self.spec_blocks = nn.ModuleList([SwiGLUMlp(h_dim, 1.5, 0.18) for _ in range(4)])
        self.spec_g = nn.Linear(h_dim, g_dim)
        self.spec_t = nn.Linear(h_dim, m_tok * t_dim)

        # Single unified learned temperature for InfoNCE energy
        self.log_scale_g = nn.Parameter(torch.tensor(2.6))
        self.log_scale_m = nn.Parameter(torch.tensor(2.0))

    def encode_mol(self, mx: torch.Tensor):
        h = self.mol_in(mx)
        for blk in self.mol_blocks:
            h = blk(h)
        mg = F.normalize(self.mol_g(h), dim=-1)
        mt = F.normalize(self.mol_t(h).view(-1, self.m_tok, self.t_dim), dim=-1)
        return mg, mt

    def encode_spec(self, dspec: torch.Tensor):
        # dspec: (B, 1000) normalized to max=1
        s_raw = dspec / (dspec.norm(dim=-1, keepdim=True) + 1e-6)
        s_ss = torch.sqrt(dspec.clamp(min=0.0)) * self.mz_sqrt
        s_ss = s_ss / (s_ss.norm(dim=-1, keepdim=True) + 1e-6)
        s_log = torch.log1p(dspec.clamp(min=0.0) * 100.0)
        s_log = s_log / (s_log.norm(dim=-1, keepdim=True) + 1e-6)
        x = torch.cat([s_raw, s_ss, s_log], dim=-1)
        h = self.spec_in(x)
        for blk in self.spec_blocks:
            h = blk(h)
        sg = F.normalize(self.spec_g(h), dim=-1)
        st = F.normalize(self.spec_t(h).view(-1, self.m_tok, self.t_dim), dim=-1)
        return sg, st

    def energy_matrix(self, sg, st, mg, mt) -> torch.Tensor:
        sc_g = self.log_scale_g.exp().clamp(5.0, 35.0)
        sc_m = self.log_scale_m.exp().clamp(2.0, 25.0)
        e_g = torch.matmul(sg, mg.T)
        # (B_s, M, D) x (B_m, M, D) -> (B_s, B_m, M, M) -> max over mol tokens -> mean over spec tokens
        sim_tok = torch.einsum("smd,nkd->snmk", st, mt)
        e_m = sim_tok.amax(dim=-1).mean(dim=-1)
        return sc_g * e_g + sc_m * e_m


class UnifiedBenchScorer:
    """Caches SR-MGT v1, SR-MGT v2, Peak2Graph-LI v3, AND Approach B (UnifiedNoiseAugVerifier)."""

    def __init__(self, v1, v2, inv_model, ebm_model, device, amp_dtype):
        self.v1 = v1
        self.v2 = v2
        self.inv = inv_model
        self.ebm = ebm_model
        self.device = device
        self.amp_dtype = amp_dtype
        self.cache: Dict[str, Optional[Tuple]] = {}
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.bit_shifts = np.arange(64, dtype=np.uint64)
        self.mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32))
        self.sg_w = float(inv_model.log_scale_g.exp().clamp(8.0, 28.0).item())
        self.sm_w = float(inv_model.log_scale_m.exp().clamp(8.0, 28.0).item())
        self.ebm_sg = float(ebm_model.log_scale_g.exp().clamp(5.0, 35.0).item())
        self.ebm_sm = float(ebm_model.log_scale_m.exp().clamp(2.0, 25.0).item())

    @torch.no_grad()
    def ensure_cached(self, smis: List[str]):
        missing = list({s for s in smis if s not in self.cache})
        if not missing:
            return
        feats = list(self.pool.map(_featurize_mol_dual, missing))
        valid_items = [(s, f) for s, f in zip(missing, feats) if f is not None]
        for s, f in zip(missing, feats):
            if f is None:
                self.cache[s] = None
        for start in range(0, len(valid_items), 128):
            chunk = valid_items[start : start + 128]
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
                p2 = self.v2(fp_fwd, af_t, ac_t, am_t, fb_t, fv_t, m1_t, m2_t, fm_t, m0_t).float().cpu().numpy()
                mg, mt = self.inv.mol_enc(fp_inv)
                emg, emt = self.ebm.encode_mol(fp_inv)
                mg_np, mt_np = mg.float().cpu().numpy(), mt.float().cpu().numpy()
                emg_np, emt_np = emg.float().cpu().numpy(), emt.float().cpu().numpy()
            for bi, (s, _) in enumerate(chunk):
                self.cache[s] = (p1[bi], p2[bi], mg_np[bi], mt_np[bi], emg_np[bi], emt_np[bi])
        if len(self.cache) > 50000:
            self.cache.clear()

    def _cos3_sym(self, p: np.ndarray, floor: float, on: np.ndarray, osn: np.ndarray, oln: np.ndarray) -> float:
        """Layer 1: Symmetric noise-floor-aligned 3-view cosine similarity."""
        eps = 1e-8
        pr = p / max(float(p.max()), eps)
        pr = np.where(pr >= 0.8 * floor, pr, 0.0)
        pn = pr / (np.linalg.norm(pr) + eps)
        ps = np.sqrt(np.maximum(pr, 0.0)) * self.mz_sqrt
        pl = np.log1p(np.maximum(pr, 0.0) * 100.0)
        c_raw = float(np.dot(pn, on))
        c_ss = float(np.dot(ps / (np.linalg.norm(ps) + eps), osn))
        c_log = float(np.dot(pl / (np.linalg.norm(pl) + eps), oln))
        return 0.35 * c_raw + 0.35 * c_ss + 0.30 * c_log

    @torch.no_grad()
    def score_pool(self, smis: List[str], obs_dense: np.ndarray, q_sg: np.ndarray, q_st: np.ndarray):
        self.ensure_cached(smis)
        eps = 1e-8
        obs_rel = obs_dense / max(float(obs_dense.max()), eps)
        nz = obs_rel[obs_rel > 0]
        # Layer 1: detect effective instrument noise floor from query spectrum itself!
        floor = float(max(0.005, float(np.percentile(nz, 5)) if len(nz) > 0 else 0.005))
        obs_cut = np.where(obs_rel >= 0.8 * floor, obs_rel, 0.0)

        on = obs_cut / (np.linalg.norm(obs_cut) + eps)
        os_ = np.sqrt(np.maximum(obs_cut, 0.0)) * self.mz_sqrt
        osn = os_ / (np.linalg.norm(os_) + eps)
        ol = np.log1p(np.maximum(obs_cut, 0.0) * 100.0)
        oln = ol / (np.linalg.norm(ol) + eps)

        # Encode query spectrum with Approach B (Single Unified Noise-Augmented Verifier)
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
            esg, est = self.ebm.encode_spec(torch.from_numpy(obs_rel[None]).to(self.device))
        esg_np, est_np = esg.float().cpu().numpy()[0], est.float().cpu().numpy()[0]

        N = len(smis)
        fwd_v1 = np.full(N, -1.0, dtype=np.float32)
        fwd_sym = np.full(N, -1.0, dtype=np.float32)
        inv_sc = np.full(N, -10.0, dtype=np.float32)
        ebm_sc = np.full(N, -50.0, dtype=np.float32)
        dis_arr = np.ones(N, dtype=np.float32)

        for i, s in enumerate(smis):
            val = self.cache.get(s, None)
            if val is None:
                continue
            p1, p2, mg, mt, emg, emt = val
            p1r = p1 / max(float(p1.max()), eps)
            p2r = p2 / max(float(p2.max()), eps)
            pb = 0.5 * (p1r + p2r)
            fwd_v1[i] = self._cos3_sym(p1r, floor, on, osn, oln)
            fwd_sym[i] = self._cos3_sym(pb, floor, on, osn, oln)
            dis_arr[i] = float(np.sqrt(np.mean((np.log1p(p1r * 100.0) - np.log1p(p2r * 100.0)) ** 2)))
            inv_sc[i] = (self.sg_w * float(np.dot(q_sg, mg)) + self.sm_w * float((q_st @ mt.T).max(axis=-1).mean())) / (self.sg_w + self.sm_w)
            ebm_sc[i] = self.ebm_sg * float(np.dot(esg_np, emg)) + self.ebm_sm * float((est_np @ emt.T).max(axis=-1).mean())

        # Approach A: Query-Adaptive Confidence-Weighted Fusion (ZERO fixed global ratio!)
        z_f = (fwd_sym - np.median(fwd_sym)) / (np.std(fwd_sym) + 1e-5)
        z_i = (inv_sc - np.median(inv_sc)) / (np.std(inv_sc) + 1e-5)
        k_ref = min(5, N)
        top_f = np.sort(z_f)[-k_ref:]
        top_i = np.sort(z_i)[-k_ref:]
        # Per-query separation confidence (how strongly Top-1 stands out vs Top-5 median, penalized by v1/v2 epistemic disagreement)
        mean_dis = float(np.mean(dis_arr[np.argsort(-fwd_sym)[:k_ref]]))
        conf_f = max(0.05, float(top_f[-1] - np.median(top_f)) + 0.5 * float(top_f[-1])) / (1.0 + mean_dis)
        conf_i = max(0.05, float(top_i[-1] - np.median(top_i)) + 0.5 * float(top_i[-1]))
        w_f = conf_f / (conf_f + conf_i + 1e-6)
        w_i = 1.0 - w_f
        score_a = w_f * z_f + w_i * z_i

        return {
            "Ref_fixed_065_035": 0.65 * fwd_v1 + 0.35 * inv_sc,
            "Approach_A_Dynamic": score_a,
            "Approach_B_Unified_EBM": ebm_sc,
            "fwd_sym": fwd_sym,
            "inv": inv_sc,
            "w_fwd_dynamic": float(w_f),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-v1-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--srmgt-v2-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v2_forward\srmgt_v2_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--sft-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_best.pt")
    parser.add_argument("--grpo-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_grpo_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor")
    parser.add_argument("--ebm-epochs", type=int, default=20)
    parser.add_argument("--ebm-bs", type=int, default=384)
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--ga-gens", type=int, default=2)
    parser.add_argument("--max-per-gen", type=int, default=160)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float16
    use_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)

    root = Path(args.data_root)
    cfp_dir, srmgt_dir = root / "cache_fwd_countfp", root / "cache_srmgt"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/4] Loading Dataset ({device}, {amp_dtype}) ===")
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    inv_splits = meta["split"].values
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    va_idx = np.where(inv_splits == "val")[0][:2000]
    te_eval = np.where(inv_splits == "test")[0][: args.eval_n]

    mm = "r" if args.mmap else None
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")

    # ==================== [2/4] Train Approach B: Single Unified Noise-Augmented Verifier ====================
    ebm = UnifiedNoiseAugVerifier().to(device)
    ebm_ckpt = out_dir / "unified_noise_aug_verifier_best.pt"
    n_ebm_params = sum(p.numel() for p in ebm.parameters())
    if ebm_ckpt.exists():
        print(f"=== [2/4] Found existing Approach B checkpoint {ebm_ckpt} — loading! ===")
        ebm.load_state_dict(torch.load(ebm_ckpt, map_location=device, weights_only=True))
    else:
        print(f"\n=== [2/4] Training Approach B: UnifiedNoiseAugVerifier ({n_ebm_params/1e6:.2f}M params, {args.ebm_epochs} ep, Real-GCMS Noise Aug) ===")
        opt = torch.optim.AdamW(ebm.parameters(), lr=1e-3, weight_decay=2e-4)
        steps_ep = (len(tr_idx) + args.ebm_bs - 1) // args.ebm_bs
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=args.ebm_epochs * steps_ep + 10, pct_start=0.08)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        rng = np.random.default_rng(42)
        best_val_top1 = -1.0

        # Pre-load Val dense spectra (2000 x 1000 = 8 MB) & Val mol features
        va_obs = csr_to_dense_batch(indptr, mz, intensity, va_idx)
        va_obs = va_obs / np.maximum(va_obs.max(axis=1, keepdims=True), 1e-6)
        va_deg = np.stack([degrade_spectrum_realsim(va_obs[i], rng) for i in range(len(va_idx))], axis=0)

        for ep in range(1, args.ebm_epochs + 1):
            t_ep = time.time()
            ebm.train()
            # Sort by MW with small jitter so same-MW hard isomers land in the same batch!
            order = tr_idx[np.argsort(mol_m0[tr_idx] + rng.normal(0.0, 2.5, size=len(tr_idx)))]
            batches = [order[s : s + args.ebm_bs] for s in range(0, len(order), args.ebm_bs)]
            rng.shuffle(batches)
            tr_loss_sum = 0.0

            for gi in batches:
                if len(gi) < 16:
                    continue
                mx = torch.cat([
                    torch.log1p(torch.from_numpy(np.array(fp_u8[gi])).to(device).float()),
                    torch.log1p(torch.from_numpy(np.array(topo_u8[gi])).to(device).float()),
                    torch.from_numpy(desc_f32[gi]).to(device),
                    torch.from_numpy(mol_formula[gi] / 20.0).to(device),
                    torch.from_numpy((mol_m0[gi] / 500.0)[:, None]).to(device),
                ], dim=1)
                obs = csr_to_dense_batch(indptr, mz, intensity, gi)
                obs = obs / np.maximum(obs.max(axis=1, keepdims=True), 1e-6)
                dspec = augment_dense_batch_gpu(torch.from_numpy(obs).to(device), p_aug=0.65)
                labels = torch.arange(len(gi), device=device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    mg, mt = ebm.encode_mol(mx)
                    sg, st = ebm.encode_spec(dspec)
                    E = ebm.energy_matrix(sg, st, mg, mt)
                    loss = 0.5 * (F.cross_entropy(E, labels) + F.cross_entropy(E.T, labels))
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(ebm.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ebm.parameters(), 2.0)
                    opt.step()
                sched.step()
                tr_loss_sum += float(loss.item())

            # Quick Val retrieval check (Clean & RealSim over 2000 val mols)
            ebm.eval()
            with torch.no_grad():
                v_mg, v_mt = [], []
                for s in range(0, len(va_idx), 512):
                    gi = va_idx[s : s + 512]
                    mx = torch.cat([
                        torch.log1p(torch.from_numpy(np.array(fp_u8[gi])).to(device).float()),
                        torch.log1p(torch.from_numpy(np.array(topo_u8[gi])).to(device).float()),
                        torch.from_numpy(desc_f32[gi]).to(device),
                        torch.from_numpy(mol_formula[gi] / 20.0).to(device),
                        torch.from_numpy((mol_m0[gi] / 500.0)[:, None]).to(device),
                    ], dim=1)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        mg, mt = ebm.encode_mol(mx)
                    v_mg.append(mg.float()); v_mt.append(mt.float())
                v_mg, v_mt = torch.cat(v_mg, dim=0), torch.cat(v_mt, dim=0)

                def _val_top1(spec_np):
                    hits = 0
                    for s in range(0, len(va_idx), 256):
                        e = min(len(va_idx), s + 256)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                            sg, st = ebm.encode_spec(torch.from_numpy(spec_np[s:e]).to(device))
                        E = ebm.energy_matrix(sg.float(), st.float(), v_mg, v_mt)
                        hits += int((E.argmax(dim=1) == torch.arange(s, e, device=device)).sum().item())
                    return hits / len(va_idx)

                t1_clean = _val_top1(va_obs)
                t1_deg = _val_top1(va_deg)
                comb = 0.5 * (t1_clean + t1_deg)
                mk = ""
                if comb > best_val_top1:
                    best_val_top1 = comb
                    torch.save(ebm.state_dict(), ebm_ckpt)
                    mk = "*"
                print(f"  EBM Ep {ep:2d}/{args.ebm_epochs} | loss={tr_loss_sum/len(batches):.4f} | Val2k Clean@1={t1_clean*100:.2f}% | RealSim@1={t1_deg*100:.2f}% | {time.time()-t_ep:.1f}s {mk}")
        ebm.load_state_dict(torch.load(ebm_ckpt, map_location=device, weights_only=True))
    ebm.eval()
    for p in ebm.parameters():
        p.requires_grad_(False)

    # ==================== Load Approach A Oracles & RAG-Mol-Editor(s) ====================
    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    srmgt_v1 = SRMGTVerifier().to(device)
    srmgt_v1.load_state_dict(torch.load(args.srmgt_v1_ckpt, map_location=device, weights_only=True))
    srmgt_v1.eval()
    for p in srmgt_v1.parameters():
        p.requires_grad_(False)

    srmgt_v2 = SRMGTForwardV2().to(device)
    srmgt_v2.load_state_dict(torch.load(args.srmgt_v2_ckpt, map_location=device, weights_only=True))
    srmgt_v2.eval()
    for p in srmgt_v2.parameters():
        p.requires_grad_(False)

    bench_scorer = UnifiedBenchScorer(srmgt_v1, srmgt_v2, inv_model, ebm, device, amp_dtype)

    n_tr = len(tr_idx)
    tr_mg = torch.zeros((n_tr, 512), dtype=torch.float16, device=device)
    with torch.no_grad():
        for s in range(0, n_tr, 1024):
            e = min(n_tr, s + 1024)
            gi = tr_idx[s:e]
            mx = torch.cat([
                torch.log1p(torch.from_numpy(np.array(fp_u8[gi])).to(device).float()),
                torch.log1p(torch.from_numpy(np.array(topo_u8[gi])).to(device).float()),
                torch.from_numpy(desc_f32[gi]).to(device),
                torch.from_numpy(mol_formula[gi] / 20.0).to(device),
                torch.from_numpy((mol_m0[gi] / 500.0)[:, None]).to(device),
            ], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                mg, _ = inv_model.mol_enc(mx)
            tr_mg[s:e] = mg.half()
    del fp_u8, topo_u8

    ckpt_sft = torch.load(args.sft_ckpt, map_location=device, weights_only=False)
    tok = SmilesTokenizer(vocab=ckpt_sft["vocab"])
    max_len = 88
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids

    editors = []
    m_sft = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.10).to(device)
    m_sft.load_state_dict(ckpt_sft["state_dict"])
    m_sft.eval()
    editors.append(m_sft)
    if args.grpo_ckpt and Path(args.grpo_ckpt).exists():
        ckpt_grpo = torch.load(args.grpo_ckpt, map_location=device, weights_only=False)
        m_grpo = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.10).to(device)
        m_grpo.load_state_dict(ckpt_grpo["state_dict"])
        m_grpo.eval()
        editors.append(m_grpo)

    def generate_layer12_pareto_pool(obs_dense_1d: np.ndarray):
        """Generate candidate pool with Layer 2 Tautomer Canonicalization + Pareto Dual-Front Beam (0 ratios!)."""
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
        m_o_t = torch.full((4,), est_mw, dtype=torch.float32, device=device)
        m_s_t = torch.from_numpy(mol_m0[seed_gi]).to(device)

        uniq: Dict[str, str] = {}
        for ed in editors:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                r1_g = ed.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=True, n_samples=1)
                r1_s = ed.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=False, temperature=0.80, top_p=0.92, n_samples=8)
            for arr in (r1_g.cpu().numpy(), r1_s.cpu().numpy()):
                for row in arr:
                    res = canonicalize_tautomer(tok.decode(row.tolist()))
                    if res is not None and res[1] not in uniq:
                        uniq[res[1]] = res[0]

        if not uniq:
            return [], [], q_sg_np, q_st_np, est_mw

        # Pareto Dual-Front Beam: Top-2 by Forward + Top-2 by Inverse (NO fixed ratio in exploration!)
        expanded: Set[str] = set()
        for _gen in range(args.ga_gens):
            cands = list(uniq.values())
            iks = list(uniq.keys())
            sc = bench_scorer.score_pool(cands, obs_norm, q_sg_np, q_st_np)
            ord_f = np.argsort(-sc["fwd_sym"])
            ord_i = np.argsort(-sc["inv"])
            parents = []
            for ord_arr in (ord_f, ord_i):
                picked = 0
                for idx in ord_arr:
                    if iks[idx] not in expanded:
                        parents.append((iks[idx], cands[idx]))
                        expanded.add(iks[idx])
                        picked += 1
                    if picked >= 2:
                        break
            if not parents:
                break
            seen_iks = set(uniq.keys())
            new_pool: Dict[str, Tuple[str, float]] = {}
            for _pik, psmi in parents:
                for csmi, _cik, cmw in universal_atomic_neighbors(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    # Layer 2: Tautomer canonicalize every graph neighbor!
                    cres = canonicalize_tautomer(csmi)
                    if cres is None:
                        continue
                    tc_smi, tc_ik = cres
                    if tc_ik not in seen_iks and tc_ik not in new_pool:
                        new_pool[tc_ik] = (tc_smi, abs(cmw - est_mw))
            for tc_ik, (tc_smi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[: args.max_per_gen]:
                uniq[tc_ik] = tc_smi

        return list(uniq.keys()), list(uniq.values()), q_sg_np, q_st_np, est_mw

    # ==================== [3/4] Benchmark A-Clean & Benchmark A-RealSim (400 Unseen Test Mols) ====================
    m_names = ["Ref_fixed_065_035", "Approach_A_Dynamic", "Approach_B_Unified_EBM"]

    def run_bench_a(label: str, degraded: bool):
        print(f"\n=== [3/4] {label} (n={len(te_eval)} Unseen Test, degraded={degraded}) ===")
        t_ev = time.time()
        rng_d = np.random.default_rng(777)
        stats = {m: {"exact": 0, "form": 0, "maccs": []} for m in m_names}
        w_f_list = []
        pool_hits = 0

        for qi, gi in enumerate(te_eval):
            obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
            if degraded:
                obs = degrade_spectrum_realsim(obs, rng_d)
            iks, smis, q_sg, q_st, _emw = generate_layer12_pareto_pool(obs)

            t_res = canonicalize_tautomer(smiles_arr[gi])
            true_smi = t_res[0] if t_res else smiles_arr[gi]
            true_mol = Chem.MolFromSmiles(true_smi)
            true_ik = Chem.MolToInchiKey(true_mol)[:14]
            true_form = rdMolDescriptors.CalcMolFormula(true_mol)
            true_mac = MACCSkeys.GenMACCSKeys(true_mol)

            if not smis:
                for m in m_names:
                    stats[m]["maccs"].append(0.0)
                continue
            if true_ik in iks:
                pool_hits += 1
            sc = bench_scorer.score_pool(smis, obs, q_sg, q_st)
            w_f_list.append(sc["w_fwd_dynamic"])
            for m in m_names:
                bi = int(np.argmax(sc[m]))
                bm = Chem.MolFromSmiles(smis[bi])
                stats[m]["exact"] += int(iks[bi] == true_ik)
                stats[m]["form"] += int(rdMolDescriptors.CalcMolFormula(bm) == true_form)
                stats[m]["maccs"].append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(bm)))
            if (qi + 1) % 100 == 0:
                c = qi + 1
                print(
                    f"  {label} {c:3d}/{len(te_eval)} (Pool={pool_hits/c*100:.1f}%, w_fwd={np.mean(w_f_list):.2f}±{np.std(w_f_list):.2f}) | "
                    + " | ".join(f"{m[:10]}={stats[m]['exact']/c*100:.2f}%" for m in m_names)
                    + f" | {time.time()-t_ev:.0f}s"
                )

        n_ev = len(te_eval)
        out = {"n": n_ev, "pool_recall": pool_hits / n_ev, "w_fwd_mean": float(np.mean(w_f_list)), "w_fwd_std": float(np.std(w_f_list)), "methods": {}}
        for m in m_names:
            d = stats[m]
            out["methods"][m] = {
                "exact_top1": d["exact"] / n_ev,
                "formula_top1": d["form"] / n_ev,
                "maccs_tan1": float(np.mean(d["maccs"])),
            }
            print(f"  {label} | {m:24s} | Exact@1={d['exact']/n_ev*100:.2f}% | Form={d['form']/n_ev*100:.2f}% | MACCS={np.mean(d['maccs']):.4f}")
        return out

    res_clean = run_bench_a("BenchA-Clean", degraded=False)
    res_realsim = run_bench_a("BenchA-RealSim", degraded=True)

    # ==================== [4/4] Benchmark B: Real Unseen Shimadzu GC-MS Cannabinoids ====================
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
    real_cases = [
        ("delta9-THCO (C23H32O3, MW 356)", SPEC1_PEAKS, "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"),
        ("HHCH (C22H34O2, MW 330)", SPEC2_PEAKS, "CCCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)CC21"),
    ]
    bench_b = []
    print("\n=== [4/4] Benchmark B: Real Unseen Shimadzu GC-MS (Layer 1+2 + Ratio-Free A vs B) ===")
    for cname, plist, tsmi in real_cases:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        iks, smis, q_sg, q_st, est_mw = generate_layer12_pareto_pool(obs)
        sc = bench_scorer.score_pool(smis, obs, q_sg, q_st)

        t_res = canonicalize_tautomer(tsmi)
        tmol = Chem.MolFromSmiles(t_res[0] if t_res else tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)
        in_pool = (tik in iks)
        print(f"\n  Target: {cname} (Pool={len(smis)}, Exact-in-pool={in_pool}, w_fwd_dynamic={sc['w_fwd_dynamic']:.3f})")
        case_out = {"target": cname, "pool_size": len(smis), "exact_in_pool": in_pool, "w_fwd_dynamic": sc["w_fwd_dynamic"], "methods": {}}
        for m in m_names:
            order = np.argsort(-sc[m])
            exact_rank = int(np.where(np.array([iks[k] == tik for k in order]))[0][0]) + 1 if in_pool else -1
            top3 = []
            for rk, k in enumerate(order[:3], 1):
                mol = Chem.MolFromSmiles(smis[k])
                mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol))
                etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol))
                form = rdMolDescriptors.CalcMolFormula(mol)
                top3.append({"rank": rk, "smiles": smis[k], "formula": form, "score": float(sc[m][k]), "maccs": mtan, "ecfp4": etan, "exact": (iks[k] == tik)})
            case_out["methods"][m] = {"exact_rank": exact_rank, "top3": top3}
            t1 = top3[0]
            print(f"    {m:24s} | ExactRank={exact_rank:3d} | #1: {t1['formula']:10s} MACCS={t1['maccs']:.3f} ECFP4={t1['ecfp4']:.3f} {'EXACT #1!' if t1['exact'] else ''}")
        bench_b.append(case_out)

    summary = {
        "ebm_params": int(n_ebm_params),
        "ebm_epochs": args.ebm_epochs,
        "benchmark_a_clean": res_clean,
        "benchmark_a_realsim": res_realsim,
        "benchmark_b_real_gcms": bench_b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "ratio_free_a_vs_b_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
