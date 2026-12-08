"""
Rigorous 4-Way Scoring Comparison (Eliminating Fixed 0.65:0.35 Magic Weights):
  0. Baseline Fixed (0.65 * SR-MGT_v1 + 0.35 * Peak2Graph_v3)
  1. Method 1: Parameter-Free Within-Query Z-Score (0.5/0.5) & Reciprocal Rank Fusion (RRF)
  2. Method 2: Val-Trained Uncertainty-Aware Meta-Scorer P(exact | x)
               (uses SR-MGT v1 & v2 disagreement as epistemic uncertainty + M+ confidence!)
  3. Method 3: Calibrated Bayesian Log-Likelihood Unification
               log P(G | S_obs) = log P_heteroscedastic(S_obs | G) + log P_cal(G)  (exact 1:1 Bayes!)

STRICT 0% TEST LEAK:
  - Methods 2 & 3 are calibrated/trained EXCLUSIVELY on NIST17 Val split (`inv_splits == 'val'`).
  - Evaluated apples-to-apples on the exact same candidate pools for:
      - Benchmark A: Exact same 400 independent unseen NIST17 test molecules (with Strong-M+ vs Weak-M+ breakdown!)
      - Benchmark B: Real unseen Shimadzu GC-MS cannabinoids (d9-THCO & HHCH) — 100% PubChem-free, 0 domain rules!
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


class TripleOracleExtractor:
    """
    Runs SR-MGT v1, SR-MGT v2, and Peak2Graph-LI v3 in one batched GPU pass per candidate set,
    caching (pred_v1, pred_v2, mg, mt, exact_mw) per canonical SMILES.
    """

    def __init__(self, srmgt_v1, srmgt_v2, inv_model, device, amp_dtype):
        self.v1 = srmgt_v1
        self.v2 = srmgt_v2
        self.inv = inv_model
        self.device = device
        self.amp_dtype = amp_dtype
        self.cache: Dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.bit_shifts = np.arange(64, dtype=np.uint64)
        self.mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32))
        self.sg_w = float(inv_model.log_scale_g.exp().clamp(8.0, 28.0).item())
        self.sm_w = float(inv_model.log_scale_m.exp().clamp(8.0, 28.0).item())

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
                mg_np, mt_np = mg.float().cpu().numpy(), mt.float().cpu().numpy()
            for bi, (s, _) in enumerate(chunk):
                self.cache[s] = (p1[bi], p2[bi], mg_np[bi], mt_np[bi], float(m0[bi]))
        if len(self.cache) > 50000:
            self.cache.clear()

    def _cos3(self, p: np.ndarray, on: np.ndarray, osn: np.ndarray, oln: np.ndarray) -> Tuple[float, float, float]:
        eps = 1e-8
        pn = p / (np.linalg.norm(p) + eps)
        ps = np.sqrt(np.maximum(p, 0.0)) * self.mz_sqrt
        pl = np.log1p(np.maximum(p, 0.0) * 100.0)
        return (
            float(np.dot(pn, on)),
            float(np.dot(ps / (np.linalg.norm(ps) + eps), osn)),
            float(np.dot(pl / (np.linalg.norm(pl) + eps), oln)),
        )

    def extract_candidate_features(
        self, cand_smis: List[str], obs_dense: np.ndarray, q_sg: np.ndarray, q_st: np.ndarray, est_mw: float
    ) -> Dict[str, np.ndarray]:
        """Compute all raw, uncertainty, Z-score, rank, and Bayesian-ready statistics for a query's candidates."""
        self.ensure_cached(cand_smis)
        eps = 1e-8
        obs_max = max(float(obs_dense.max()), eps)
        obs_rel = obs_dense / obs_max
        on = obs_rel / (np.linalg.norm(obs_rel) + eps)
        os_ = np.sqrt(np.maximum(obs_rel, 0.0)) * self.mz_sqrt
        osn = os_ / (np.linalg.norm(os_) + eps)
        ol = np.log1p(np.maximum(obs_rel, 0.0) * 100.0)
        oln = ol / (np.linalg.norm(ol) + eps)

        # Estimate M+ confidence from intensity around est_mw
        em_idx = int(np.clip(round(est_mw) - 1, 0, 999))
        m_plus_conf = float(obs_rel[max(0, em_idx - 1) : min(1000, em_idx + 2)].max())

        N = len(cand_smis)
        feats = np.zeros((N, 14), dtype=np.float32)
        base_dual = np.full(N, -10.0, dtype=np.float32)
        fwd_v1_arr = np.full(N, -1.0, dtype=np.float32)
        fwd_blend_arr = np.full(N, -1.0, dtype=np.float32)
        inv_arr = np.full(N, -10.0, dtype=np.float32)

        # Compact log-intensity residual & disagreement arrays for Method 3 (Bayesian heteroscedastic likelihood)
        # Keep active m/z bins (union of obs > 0.005 or mean pred > 0.005) — wait: compute full 1000d summaries!
        obs_log = np.log1p(np.maximum(obs_rel, 0.0) * 100.0)
        sq_res_mat = np.zeros((N, 1000), dtype=np.float32)
        sq_dis_mat = np.zeros((N, 1000), dtype=np.float32)

        for i, s in enumerate(cand_smis):
            val = self.cache.get(s, None)
            if val is None:
                continue
            p1, p2, mg, mt, m0 = val
            p1_r = p1 / max(float(p1.max()), eps)
            p2_r = p2 / max(float(p2.max()), eps)
            pb = 0.5 * (p1_r + p2_r)

            r1, s1, l1 = self._cos3(p1_r, on, osn, oln)
            r2, s2, l2 = self._cos3(p2_r, on, osn, oln)
            rb, sb, lb = self._cos3(pb, on, osn, oln)

            f1 = 0.35 * r1 + 0.35 * s1 + 0.30 * l1
            fb = 0.35 * rb + 0.35 * sb + 0.30 * lb

            p1_l = np.log1p(np.maximum(p1_r, 0.0) * 100.0)
            p2_l = np.log1p(np.maximum(p2_r, 0.0) * 100.0)
            pb_l = 0.5 * (p1_l + p2_l)
            dis_l2 = float(np.sqrt(np.mean((p1_l - p2_l) ** 2)))

            s_g = float(np.dot(q_sg, mg))
            s_m = float((q_st @ mt.T).max(axis=-1).mean())
            inv_sc = (self.sg_w * s_g + self.sm_w * s_m) / (self.sg_w + self.sm_w)

            mw_diff = abs(m0 - est_mw) / 50.0

            fwd_v1_arr[i] = f1
            fwd_blend_arr[i] = fb
            inv_arr[i] = inv_sc
            base_dual[i] = 0.65 * f1 + 0.35 * inv_sc

            feats[i, 0:3] = [r1, s1, l1]
            feats[i, 3:6] = [r2, s2, l2]
            feats[i, 6] = dis_l2
            feats[i, 7] = s_g
            feats[i, 8] = s_m
            feats[i, 11] = mw_diff
            feats[i, 12] = m_plus_conf
            feats[i, 13] = mw_diff * m_plus_conf

            sq_res_mat[i] = (obs_log - pb_l) ** 2
            sq_dis_mat[i] = (p1_l - p2_l) ** 2

        # Within-query Z-scores (Method 1 & features 9, 10 for Method 2)
        z_fwd = (fwd_blend_arr - fwd_blend_arr.mean()) / (fwd_blend_arr.std() + 1e-5)
        z_inv = (inv_arr - inv_arr.mean()) / (inv_arr.std() + 1e-5)
        feats[:, 9] = z_fwd
        feats[:, 10] = z_inv

        # Reciprocal Rank Fusion (100% parameter-free!)
        rk_f = np.argsort(np.argsort(-fwd_blend_arr))
        rk_i = np.argsort(np.argsort(-inv_arr))
        rrf = 1.0 / (10.0 + rk_f) + 1.0 / (10.0 + rk_i)

        return {
            "feats": feats,
            "base_dual": base_dual,
            "fwd_v1": fwd_v1_arr,
            "fwd_blend": fwd_blend_arr,
            "inv": inv_arr,
            "z_eq": 0.5 * z_fwd + 0.5 * z_inv,
            "rrf": rrf,
            "sq_res": sq_res_mat,
            "sq_dis": sq_dis_mat,
            "m_plus_conf": np.float32(m_plus_conf),
        }


class UncertaintyMetaScorer(nn.Module):
    """Lightweight residual MLP + linear skip (~1.2k params) trained listwise on Val ONLY."""

    def __init__(self, in_dim: int = 14):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.lin = nn.Linear(in_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x)
        return (self.lin(xn) + 0.3 * self.mlp(xn)).squeeze(-1)


class CalibratedBayesScorer(nn.Module):
    """
    Method 3: Exact 1:1 Bayesian Log-Posterior
      log P(G | S_obs) = log P_heteroscedastic(S_obs | G) + log P_cal(G)
    Only 3 physical calibration scalars fitted on Val split ONLY:
      - sigma0: baseline log-intensity peak noise std
      - alpha_unc: epistemic uncertainty scale on (pred_v1 - pred_v2)^2
      - tau_inv: contrastive temperature for Peak2Graph-LI v3 log-prior
    """

    def __init__(self):
        super().__init__()
        self.log_sigma0 = nn.Parameter(torch.tensor(0.0))
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.log_tau = nn.Parameter(torch.tensor(2.0))
        self.log_fwd_scale = nn.Parameter(torch.tensor(-2.0))  # effective DOF scaling for correlated 1000 m/z bins

    def forward(self, sq_res: torch.Tensor, sq_dis: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        var = torch.exp(2.0 * self.log_sigma0) + torch.exp(self.log_alpha) * sq_dis + 1e-4
        # Heteroscedastic Gaussian log-likelihood per bin, scaled by effective DOF
        ll_fwd = -0.5 * torch.exp(self.log_fwd_scale) * (sq_res / var + torch.log(var)).sum(dim=-1)
        lp_inv = torch.exp(self.log_tau) * inv
        return ll_fwd + lp_inv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-v1-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--srmgt-v2-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v2_forward\srmgt_v2_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--sft-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_best.pt")
    parser.add_argument("--grpo-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_grpo_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor")
    parser.add_argument("--val-n", type=int, default=200)
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--ga-gens", type=int, default=2)
    parser.add_argument("--beam-k", type=int, default=4)
    parser.add_argument("--max-per-gen", type=int, default=160)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float16

    root = Path(args.data_root)
    cfp_dir, srmgt_dir = root / "cache_fwd_countfp", root / "cache_srmgt"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/4] Loading Dataset, SR-MGT v1+v2, Peak2Graph-LI v3 & RAG-Mol-Editor ({device}, {amp_dtype}) ===")
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    inv_splits = meta["split"].values
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    va_eval = np.where(inv_splits == "val")[0][: args.val_n]
    te_eval = np.where(inv_splits == "test")[0][: args.eval_n]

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

    extractor = TripleOracleExtractor(srmgt_v1, srmgt_v2, inv_model, device, amp_dtype)

    # Train-Only Retrieval Embeddings (0% test leak!)
    mm = "r" if args.mmap else None
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")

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

    all_pmz, all_pft, all_pmk = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)

    # Load SFT + GRPO RAG-Mol-Editor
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
    print(f"  Loaded {len(editors)} Editor(s) + SR-MGT v1 & v2 + Peak2Graph-LI v3")

    def generate_candidate_pool(obs_dense_1d: np.ndarray, q_pmz_1: np.ndarray, q_pft_1: np.ndarray, q_pmk_1: np.ndarray):
        """Generate unified candidate pool via RAG-Mol-Editor + Gen-2 Universal Atomic Graph Search."""
        obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            q_sg, q_st, q_aux = inv_model.spec_enc(
                torch.from_numpy(q_pmz_1[None]).to(device),
                torch.from_numpy(q_pft_1[None]).to(device),
                torch.from_numpy(q_pmk_1[None]).to(device),
                torch.from_numpy(obs_norm[None]).to(device),
            )
            top_tr_loc = torch.topk(torch.matmul(q_sg.float(), tr_mg.float().T).squeeze(0), k=4).indices.cpu().numpy()
        q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
        aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
        est_mw = estimate_mw_from_dense(obs_dense_1d, aux_mw)

        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_dense_1d[None], 4, axis=0)).to(device)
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
                    sm = tok.decode(row.tolist())
                    m = Chem.MolFromSmiles(sm)
                    if m is not None and m.GetNumAtoms() > 0:
                        ik = Chem.MolToInchiKey(m)[:14]
                        if ik not in uniq:
                            uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        cands = list(uniq.values())
        if not cands:
            return [], [], q_sg_np, q_st_np, est_mw

        # Expand 2 generations of Universal Atomic Graph Search using parameter-free Z-score beam!
        expanded: Set[str] = set()
        for _gen in range(args.ga_gens):
            cands = list(uniq.values())
            iks = list(uniq.keys())
            st = extractor.extract_candidate_features(cands, obs_dense_1d, q_sg_np, q_st_np, est_mw)
            order = np.argsort(-st["z_eq"])
            parents = []
            for idx in order:
                if iks[idx] not in expanded:
                    parents.append((iks[idx], cands[idx]))
                    expanded.add(iks[idx])
                if len(parents) >= args.beam_k:
                    break
            if not parents:
                break
            seen_iks = set(uniq.keys())
            new_pool: Dict[str, Tuple[str, float]] = {}
            for _pik, psmi in parents:
                for csmi, cik, cmw in universal_atomic_neighbors(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    if cik not in new_pool:
                        new_pool[cik] = (csmi, abs(cmw - est_mw))
            for cik, (csmi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[: args.max_per_gen]:
                uniq[cik] = csmi

        final_iks = list(uniq.keys())
        final_smis = list(uniq.values())
        return final_iks, final_smis, q_sg_np, q_st_np, est_mw

    # ==================== [2/4] Collect Val Split Data & Fit Methods 2 & 3 (0% Test Leak!) ====================
    print(f"\n=== [2/4] Collecting {len(va_eval)} Val Queries & Calibrating Methods 2 & 3 (0% Test Leak!) ===")
    t_val = time.time()
    val_records = []
    for qi, gi in enumerate(va_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        iks, smis, q_sg, q_st, est_mw = generate_candidate_pool(obs, all_pmz[gi], all_pft[gi], all_pmk[gi])
        if not smis:
            continue
        true_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles_arr[gi]))[:14]
        if true_ik not in iks:
            continue
        pos_idx = iks.index(true_ik)
        st = extractor.extract_candidate_features(smis, obs, q_sg, q_st, est_mw)
        val_records.append((st["feats"], st["sq_res"], st["sq_dis"], st["inv"], pos_idx))
        if (qi + 1) % 50 == 0:
            print(f"  Val {qi+1}/{len(va_eval)} | Hit-in-pool={len(val_records)}/{qi+1} ({len(val_records)/(qi+1)*100:.1f}%) | {time.time()-t_val:.0f}s")

    print(f"  Val calibration pool ready: {len(val_records)} positive-containing queries out of {len(va_eval)} ({len(val_records)/len(va_eval)*100:.1f}%)")

    # Fit Method 2: Uncertainty-Aware Listwise Meta-Scorer on Val ONLY
    meta_scorer = UncertaintyMetaScorer(in_dim=14).to(device)
    opt_m2 = torch.optim.AdamW(meta_scorer.parameters(), lr=5e-3, weight_decay=2e-2)
    meta_scorer.train()
    for ep in range(40):
        tot_l = 0.0
        for feats_np, _sr, _sd, _inv, pos_idx in val_records:
            x = torch.from_numpy(feats_np).to(device)
            logits = meta_scorer(x)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([pos_idx], device=device))
            opt_m2.zero_grad(); loss.backward(); opt_m2.step()
            tot_l += float(loss.item())
    meta_scorer.eval()
    print(f"  Method 2 (Uncertainty Meta-Scorer) fitted on Val! Final listwise CE={tot_l/max(len(val_records),1):.4f}")
    w_lin = meta_scorer.lin.weight.detach().cpu().numpy()[0]
    feat_names = ["v1_raw", "v1_ss", "v1_log", "v2_raw", "v2_ss", "v2_log", "v1v2_dis", "p2g_g", "p2g_m", "z_fwd", "z_inv", "mw_diff", "m+_conf", "mw*m+"]
    print("  Learned linear skip weights:", {k: round(float(v), 3) for k, v in zip(feat_names, w_lin)})

    # Fit Method 3: Calibrated Bayesian Heteroscedastic Log-Likelihood on Val ONLY (4 physical scalars!)
    bayes_scorer = CalibratedBayesScorer().to(device)
    opt_m3 = torch.optim.Adam(bayes_scorer.parameters(), lr=3e-2)
    for ep in range(35):
        tot_l3 = 0.0
        for _fn, sr_np, sd_np, inv_np, pos_idx in val_records:
            logits = bayes_scorer(
                torch.from_numpy(sr_np).to(device),
                torch.from_numpy(sd_np).to(device),
                torch.from_numpy(inv_np).to(device),
            )
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([pos_idx], device=device))
            opt_m3.zero_grad(); loss.backward(); opt_m3.step()
            tot_l3 += float(loss.item())
    bayes_scorer.eval()
    print(
        f"  Method 3 (Calibrated Bayes 1:1) fitted on Val! CE={tot_l3/max(len(val_records),1):.4f} | "
        f"sigma0={torch.exp(bayes_scorer.log_sigma0).item():.3f}, alpha_unc={torch.exp(bayes_scorer.log_alpha).item():.3f}, "
        f"tau_inv={torch.exp(bayes_scorer.log_tau).item():.3f}, dof_scale={torch.exp(bayes_scorer.log_fwd_scale).item():.4f}"
    )
    del val_records

    def score_all_methods(st: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            s_m2 = meta_scorer(torch.from_numpy(st["feats"]).to(device)).cpu().numpy()
            s_m3 = bayes_scorer(
                torch.from_numpy(st["sq_res"]).to(device),
                torch.from_numpy(st["sq_dis"]).to(device),
                torch.from_numpy(st["inv"]).to(device),
            ).cpu().numpy()
        return {
            "0_fixed_065_035": st["base_dual"],
            "1a_zscore_50_50": st["z_eq"],
            "1b_rrf_rank": st["rrf"],
            "2_meta_uncertainty": s_m2,
            "3_bayes_loglik": s_m3,
        }

    # ==================== [3/4] Benchmark A: Exact Same 400 Independent Unseen Test Mols ====================
    print(f"\n=== [3/4] Benchmark A: 4-Way Scoring Comparison on {len(te_eval)} Unseen Test Mols ===")
    t_ev = time.time()
    m_names = ["0_fixed_065_035", "1a_zscore_50_50", "1b_rrf_rank", "2_meta_uncertainty", "3_bayes_loglik"]
    stats = {m: {"exact": 0, "form": 0, "maccs": [], "weak_m_exact": 0, "weak_m_n": 0, "strong_m_exact": 0, "strong_m_n": 0} for m in m_names}
    oracle_upper = 0

    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        iks, smis, q_sg, q_st, est_mw = generate_candidate_pool(obs, all_pmz[gi], all_pft[gi], all_pmk[gi])
        true_mol = Chem.MolFromSmiles(smiles_arr[gi])
        true_ik = Chem.MolToInchiKey(true_mol)[:14]
        true_form = rdMolDescriptors.CalcMolFormula(true_mol)
        true_mac = MACCSkeys.GenMACCSKeys(true_mol)

        if not smis:
            for m in m_names:
                stats[m]["maccs"].append(0.0)
            continue

        if true_ik in iks:
            oracle_upper += 1
        st = extractor.extract_candidate_features(smis, obs, q_sg, q_st, est_mw)
        is_weak_m = float(st["m_plus_conf"]) < 0.05
        scores_dict = score_all_methods(st)

        for m in m_names:
            best_i = int(np.argmax(scores_dict[m]))
            bm = Chem.MolFromSmiles(smis[best_i])
            ex = (iks[best_i] == true_ik)
            if ex:
                stats[m]["exact"] += 1
            if rdMolDescriptors.CalcMolFormula(bm) == true_form:
                stats[m]["form"] += 1
            stats[m]["maccs"].append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(bm)))
            if is_weak_m:
                stats[m]["weak_m_n"] += 1
                stats[m]["weak_m_exact"] += int(ex)
            else:
                stats[m]["strong_m_n"] += 1
                stats[m]["strong_m_exact"] += int(ex)

        if (qi + 1) % 100 == 0:
            c = qi + 1
            line = f"  Eval {c:3d}/{len(te_eval)} (PoolRecall={oracle_upper/c*100:.1f}%) | "
            line += " | ".join(f"{m[:6]}={stats[m]['exact']/c*100:.2f}%" for m in m_names)
            print(line + f" | {time.time()-t_ev:.0f}s")

    n_ev = len(te_eval)
    bench_a = {"n": n_ev, "pool_recall": oracle_upper / n_ev, "methods": {}}
    print(f"\n=== [Benchmark A Final Summary] n={n_ev} Unseen Test (Candidate Pool Recall={oracle_upper/n_ev*100:.2f}%) ===")
    for m in m_names:
        d = stats[m]
        rec = {
            "exact_top1": d["exact"] / n_ev,
            "formula_top1": d["form"] / n_ev,
            "maccs_tan1": float(np.mean(d["maccs"])),
            "strong_m_exact": d["strong_m_exact"] / max(d["strong_m_n"], 1),
            "weak_m_exact": d["weak_m_exact"] / max(d["weak_m_n"], 1),
            "strong_m_n": d["strong_m_n"],
            "weak_m_n": d["weak_m_n"],
        }
        bench_a["methods"][m] = rec
        print(
            f"  {m:20s} | Exact@1={rec['exact_top1']*100:.2f}% | Form={rec['formula_top1']*100:.2f}% "
            f"| MACCS={rec['maccs_tan1']:.4f} | StrongM+={rec['strong_m_exact']*100:.1f}% | WeakM+={rec['weak_m_exact']*100:.1f}%"
        )

    # ==================== [4/4] Benchmark B: Real Unseen Cannabinoids (0% PubChem, 0 Domain Rules) ====================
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
    print("\n=== [4/4] Benchmark B: 4-Way Scoring on Real Unseen Cannabinoids (0% PubChem, 0 Rules) ===")
    for cname, plist, tsmi in real_cases:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        nz = np.where(obs > 0)[0]
        p_ind = np.array([0, len(nz)], dtype=np.int64)
        pmz_r, pft_r, pmk_r = extract_hybrid_peak_tensors(p_ind, (nz + 1).astype(np.int32), obs[nz], max_peaks=80, top_int=48)
        iks, smis, q_sg, q_st, est_mw = generate_candidate_pool(obs, pmz_r[0], pft_r[0], pmk_r[0])
        st = extractor.extract_candidate_features(smis, obs, q_sg, q_st, est_mw)
        scores_dict = score_all_methods(st)

        tmol = Chem.MolFromSmiles(tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)
        in_pool = (tik in iks)
        print(f"\n  Target: {cname} (Pool size={len(smis)}, Exact-in-pool={in_pool})")
        case_out = {"target": cname, "pool_size": len(smis), "exact_in_pool": in_pool, "methods": {}}
        for m in m_names:
            order = np.argsort(-scores_dict[m])
            exact_rank = int(np.where(np.array([iks[k] == tik for k in order]))[0][0]) + 1 if in_pool else -1
            top3 = []
            for rk, k in enumerate(order[:3], 1):
                mol = Chem.MolFromSmiles(smis[k])
                mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol))
                etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol))
                form = rdMolDescriptors.CalcMolFormula(mol)
                ex = (iks[k] == tik)
                top3.append({"rank": rk, "smiles": smis[k], "formula": form, "score": float(scores_dict[m][k]), "maccs": mtan, "ecfp4": etan, "exact": ex})
            case_out["methods"][m] = {"exact_rank": exact_rank, "top3": top3}
            t1 = top3[0]
            print(f"    {m:20s} | ExactRank={exact_rank:3d} | #1: {t1['formula']:10s} MACCS={t1['maccs']:.3f} ECFP4={t1['ecfp4']:.3f} {'EXACT #1!' if t1['exact'] else ''}")
        bench_b.append(case_out)

    summary = {
        "val_n": args.val_n,
        "eval_n": args.eval_n,
        "benchmark_a_unseen400": bench_a,
        "benchmark_b_real_cannabinoids": bench_b,
        "meta_linear_weights": {k: round(float(v), 4) for k, v in zip(feat_names, w_lin)},
        "bayes_params": {
            "sigma0": round(float(torch.exp(bayes_scorer.log_sigma0).item()), 4),
            "alpha_unc": round(float(torch.exp(bayes_scorer.log_alpha).item()), 4),
            "tau_inv": round(float(torch.exp(bayes_scorer.log_tau).item()), 4),
            "dof_scale": round(float(torch.exp(bayes_scorer.log_fwd_scale).item()), 5),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "adaptive_scoring_3methods_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
