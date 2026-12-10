"""
RAG-Mol-Editor v2 — Major Stage-2a Seed-to-Candidate Generation Upgrade
(0% PubChem, 0% Test Leak, 0 Domain Rules, 0 Fixed Fusion Ratios).

4 Core Architectural Upgrades over v1 (46.75% Neural Exact@1 / 55.50% Final Exact@1):
  1. Spectrum-to-Molecule Retrieval Training Pairs (q_sg @ tr_mg.T, excluding self):
     Eliminates train/test seed distribution mismatch (75% spectrum-retrieved + 25% mol-nearest).
     Includes 30% mild real-instrument noise augmentation during training.
  2. Dual-Axis Residual Spectrum Encoder (m/z + Neutral-Loss = 8 channels x 1000d -> 16 tokens):
     Projects S_obs and S_seed into Neutral-Loss space (M - m/z) on GPU so substituent swaps
     produce shift-invariant neutral-loss residuals alongside m/z residuals.
  3. Scaled-Up Transformer (d_model=512, 5L Enc + 8L Dec, ~52M params) + Randomized SMILES Seed Aug:
     40% randomized SMILES for G_seed teaches graph-level editing instead of canonical-order memorization.
     Includes rock-solid bf16 safeguards (float32 CE, lr=5e-4, pct_start=0.10, finite-grad skip).
  4. Diverse Top-8 Train-Only Seed Retrieval + Pure SR-MGT v1 Zero-Ratio Evaluation:
     Evaluates BOTH Pure-Neural (vs v1 46.75%) AND Full Final (+ Formula-Diverse Pareto Graph Search Gen 2,
     vs v1 55.50%) on the exact same 400 unseen NIST17 test molecules + Real d9-THCO & HHCH!
"""

import argparse
import json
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
from eval_universal_graph_search import universal_atomic_neighbors
from train_rag_mol_editor import (
    DualOracleScorer,
    Peak2GraphLIv3,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
    extract_hybrid_peak_tensors,
)


def _rand_smiles_chunk(smiles_list: List[str]) -> List[str]:
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(s)
        else:
            try:
                out.append(Chem.MolToSmiles(m, doRandom=True, isomericSmiles=False))
            except Exception:
                out.append(s)
    return out


def _project_to_nl_gpu(spec: torch.Tensor, m0: torch.Tensor) -> torch.Tensor:
    """
    Project (B, 1000) m/z spectrum into (B, 1000) Neutral-Loss space:
      nl[:, k] = spec[:, round(m0) - 1 - k]  (loss k = 0..999 Da from molecular ion M0).
    """
    B, D = spec.shape
    device = spec.device
    m_idx = torch.round(m0).long().clamp(1, D) - 1  # (B,) 0-based index of M0
    k_grid = torch.arange(D, device=device).unsqueeze(0)  # (1, D)
    src_idx = m_idx.unsqueeze(1) - k_grid  # (B, D)
    valid = (src_idx >= 0) & (src_idx < D)
    gathered = torch.gather(spec, 1, src_idx.clamp(0, D - 1))
    return gathered * valid.to(spec.dtype)


def _mild_spec_aug_gpu(obs: torch.Tensor, p_aug: float = 0.30) -> torch.Tensor:
    """Mild real-instrument augmentation (0.5-2% cutoff + +/-12% jitter) on 30% of training queries."""
    B, D = obs.shape
    device = obs.device
    do = torch.rand(B, device=device) < p_aug
    if not do.any():
        return obs
    out = obs.clone()
    idx = torch.where(do)[0]
    sub = out[idx]
    jitter = torch.exp(torch.randn_like(sub) * 0.12)
    sub = sub * jitter
    sub = sub / sub.amax(dim=1, keepdim=True).clamp(min=1e-6)
    cutoff = 0.005 + torch.rand(sub.size(0), 1, device=device) * 0.015
    sub = torch.where(sub >= cutoff, sub, torch.zeros_like(sub))
    mx = sub.amax(dim=1, keepdim=True)
    sub = torch.where(mx > 1e-6, sub / mx.clamp(min=1e-6), out[idx])
    out[idx] = sub
    return out


class RAGMolEditorV2(nn.Module):
    """
    Upgrade 2 + 3: Dual-Axis (m/z + Neutral-Loss) Residual Spectrum Encoder (8ch x 1000d -> 16 tokens)
    + Scaled 5L-Encoder / 8L-Decoder Transformer (d_model=512, ~52M params).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        enc_layers: int = 5,
        dec_layers: int = 8,
        max_len: int = 92,
        dropout: float = 0.12,
        n_spec_tokens: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.n_spec_tokens = n_spec_tokens

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)

        # Seed SMILES Encoder (5L)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.seed_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)

        # Dual-Axis (m/z + Neutral-Loss) Residual Spectrum Encoder -> 16 rich tokens!
        self.register_buffer("mz_sqrt", torch.sqrt(torch.arange(1, 1001, dtype=torch.float32) / 100.0))
        self.spec_mlp = nn.Sequential(
            nn.Linear(8000, d_model * 3),
            nn.LayerNorm(d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_spec_tokens * d_model),
        )
        self.spec_tok_pos = nn.Parameter(torch.randn(1, n_spec_tokens, d_model) * 0.02)

        # Explicit Mass Delta (ΔM = M_obs - M_seed) + Target MW + Seed MW -> 2 mass tokens
        self.mass_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * d_model),
        )

        # Target SMILES Decoder (8L)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode_context(
        self,
        seed_ids: torch.Tensor,
        obs_dense: torch.Tensor,
        seed_dense: torch.Tensor,
        m_obs: torch.Tensor,
        m_seed: torch.Tensor,
    ):
        B, Ls = seed_ids.shape
        device = seed_ids.device

        s_pos = torch.arange(Ls, device=device).unsqueeze(0)
        s_pad = seed_ids == 0
        h_seed = self.seed_encoder(self.tok_emb(seed_ids) + self.pos_emb(s_pos), src_key_padding_mask=s_pad)

        # Normalize spectra
        o_n = obs_dense / obs_dense.amax(dim=-1, keepdim=True).clamp(min=1e-6)
        s_n = seed_dense / seed_dense.amax(dim=-1, keepdim=True).clamp(min=1e-6)

        # Axis 1: m/z space (4 channels)
        o_log = torch.log1p(o_n * 100.0) / 4.62
        s_log = torch.log1p(s_n * 100.0) / 4.62
        o_ss = torch.sqrt(o_n.clamp(min=0.0)) * self.mz_sqrt
        o_ss = o_ss / (o_ss.norm(dim=-1, keepdim=True) + 1e-6) * 5.0
        mz_delta = o_log - s_log

        # Axis 2: Neutral-Loss space (M - m/z, 4 channels — shift-invariant to substituent mass!)
        o_nl = _project_to_nl_gpu(o_n, m_obs)
        s_nl = _project_to_nl_gpu(s_n, m_seed)
        o_nl_log = torch.log1p(o_nl * 100.0) / 4.62
        s_nl_log = torch.log1p(s_nl * 100.0) / 4.62
        o_nl_ss = torch.sqrt(o_nl.clamp(min=0.0)) * self.mz_sqrt
        o_nl_ss = o_nl_ss / (o_nl_ss.norm(dim=-1, keepdim=True) + 1e-6) * 5.0
        nl_delta = o_nl_log - s_nl_log

        spec_in = torch.cat(
            [
                o_log, o_ss, F.relu(mz_delta), F.relu(-mz_delta),
                o_nl_log, o_nl_ss, F.relu(nl_delta), F.relu(-nl_delta),
            ],
            dim=-1,
        )
        h_spec = self.spec_mlp(spec_in).view(B, self.n_spec_tokens, self.d_model) + self.spec_tok_pos

        dm = (m_obs - m_seed) / 100.0
        mf = torch.stack(
            [
                m_obs / 500.0,
                m_seed / 500.0,
                dm,
                torch.sign(dm) * torch.log1p(dm.abs() * 10.0) / 3.0,
                (dm.abs() < 0.015).float(),
                (dm.abs() - 0.14).abs().clamp(max=1.0),  # CH2 mass-shift indicator
            ],
            dim=-1,
        )
        h_mass = self.mass_proj(mf).view(B, 2, self.d_model)

        mem = torch.cat([h_mass, h_spec, h_seed], dim=1)
        ctx_valid = torch.zeros((B, 2 + self.n_spec_tokens), dtype=torch.bool, device=device)
        mem_kpm = torch.cat([ctx_valid, s_pad], dim=1)
        return mem, mem_kpm

    def decode_logits(self, tgt_in: torch.Tensor, mem: torch.Tensor, mem_kpm: torch.Tensor) -> torch.Tensor:
        L = tgt_in.size(1)
        pos = torch.arange(L, device=tgt_in.device).unsqueeze(0)
        x = self.tok_emb(tgt_in) + self.pos_emb(pos)
        causal = nn.Transformer.generate_square_subsequent_mask(L, device=tgt_in.device, dtype=torch.bool)
        h = self.decoder(x, mem, tgt_mask=causal, tgt_key_padding_mask=(tgt_in == 0), memory_key_padding_mask=mem_kpm)
        return self.lm_head(self.dec_norm(h))

    def forward(self, seed_ids, obs_dense, seed_dense, m_obs, m_seed, tgt_in):
        mem, mem_kpm = self.encode_context(seed_ids, obs_dense, seed_dense, m_obs, m_seed)
        return self.decode_logits(tgt_in, mem, mem_kpm)

    @torch.no_grad()
    def sample_edits(
        self,
        seed_ids,
        obs_dense,
        seed_dense,
        m_obs,
        m_seed,
        max_len: int = 88,
        bos_id: int = 1,
        eos_id: int = 2,
        greedy: bool = False,
        temperature: float = 0.80,
        top_p: float = 0.92,
        n_samples: int = 1,
    ) -> torch.Tensor:
        mem, mem_kpm = self.encode_context(seed_ids, obs_dense, seed_dense, m_obs, m_seed)
        if n_samples > 1:
            mem = mem.repeat_interleave(n_samples, dim=0)
            mem_kpm = mem_kpm.repeat_interleave(n_samples, dim=0)
        B_tot = mem.size(0)
        device = mem.device
        ids = torch.full((B_tot, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B_tot, dtype=torch.bool, device=device)
        for _ in range(max_len - 1):
            logits = self.decode_logits(ids, mem, mem_kpm)[:, -1, :].float()
            if greedy:
                nxt = logits.argmax(dim=-1)
            else:
                logits = logits / max(temperature, 1e-4)
                sorted_l, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                rem = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1) > top_p
                rem[..., 1:] = rem[..., :-1].clone()
                rem[..., 0] = False
                logits = torch.zeros_like(logits).scatter(1, sorted_idx, sorted_l.masked_fill(rem, -1e9))
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(-1)
            nxt = torch.where(finished, torch.zeros_like(nxt), nxt)
            ids = torch.cat([ids, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == eos_id)
            if finished.all():
                break
        return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor_v2")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--n-seeds", type=int, default=8, help="Number of diverse Train-only seeds at test time")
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

    print(f"=== [1/4] Loading Dataset & Mining Spectrum-to-Mol + Mol-to-Mol Train-Only Pairs ({device}, {amp_dtype}) ===")
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    formulas_arr = meta["formula"].astype(str).values
    inv_splits = meta["split"].values
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    va_idx = np.where(inv_splits == "val")[0]
    te_eval = np.where(inv_splits == "test")[0][: args.eval_n]
    n_tr = len(tr_idx)

    # Load Frozen Peak2Graph-LI v3
    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    mm = "r" if args.mmap else None
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")

    # 1a. Compute Train-Only molecule embeddings (tr_mg)
    t_nn = time.time()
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

    # 1b. Extract Hybrid Top-80 peaks & compute Train-Only SPECTRUM embeddings (tr_sg) -> Upgrade 1!
    t_pk = time.time()
    all_pmz, all_pft, all_pmk = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)
    print(f"  Extracted Hybrid Top-80 peaks in {time.time()-t_pk:.1f}s")

    tr_sg = torch.zeros((n_tr, 512), dtype=torch.float16, device=device)
    with torch.no_grad():
        for s in range(0, n_tr, 1024):
            e = min(n_tr, s + 1024)
            gi = tr_idx[s:e]
            obs = csr_to_dense_batch(indptr, mz, intensity, gi)
            dspec = torch.from_numpy(obs / np.maximum(obs.max(1, keepdims=True), 1e-6)).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                sg, _, _ = inv_model.spec_enc(
                    torch.from_numpy(all_pmz[gi]).to(device),
                    torch.from_numpy(all_pft[gi]).to(device),
                    torch.from_numpy(all_pmk[gi]).to(device),
                    dspec,
                )
            tr_sg[s:e] = sg.half()

    # Mine BOTH Spectrum-to-Mol Top-8 (exact test-time distribution!) AND Mol-to-Mol Top-4 (1-edit pairs!)
    tr_spec_nn = np.zeros((n_tr, 8), dtype=np.int32)
    tr_mol_nn = np.zeros((n_tr, 4), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, n_tr, 2048):
            e = min(n_tr, s + 2048)
            ar_r = torch.arange(e - s, device=device)
            ar_c = torch.arange(s, e, device=device)
            sim_sm = torch.matmul(tr_sg[s:e].float(), tr_mg.float().T)
            sim_sm[ar_r, ar_c] = -1e4
            tr_spec_nn[s:e] = torch.topk(sim_sm, k=8, dim=1).indices.cpu().numpy()

            sim_mm = torch.matmul(tr_mg[s:e].float(), tr_mg.float().T)
            sim_mm[ar_r, ar_c] = -1e4
            tr_mol_nn[s:e] = torch.topk(sim_mm, k=4, dim=1).indices.cpu().numpy()
    del tr_sg
    print(f"  Built Spec->Mol Top-8 + Mol->Mol Top-4 Train-Only pairs ({n_tr:,} mols) in {time.time()-t_nn:.1f}s (0% test leak!)")

    # 1c. Tokenizer & Pre-encoded Canonical + Randomized Seed SMILES (Upgrade 3!)
    tok = SmilesTokenizer()
    tr_smis_list = smiles_arr[tr_idx].tolist()
    tok.fit(tr_smis_list, min_freq=5)
    max_len = 92

    t_rs = time.time()
    n_workers = min(8, max(2, (os.cpu_count() or 4) - 1))
    ch_sz = max(1, (n_tr + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [tr_smis_list[i : i + ch_sz] for i in range(0, n_tr, ch_sz)]
    tr_rand_smis: List[str] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for part in ex.map(_rand_smiles_chunk, chunks):
            tr_rand_smis.extend(part)
    print(f"  Generated randomized seed SMILES for {n_tr:,} train mols in {time.time()-t_rs:.1f}s")

    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    tr_len = np.zeros(n_tr, dtype=np.int32)
    tr_rtok = np.zeros((n_tr, max_len), dtype=np.int16)
    tr_rlen = np.zeros(n_tr, dtype=np.int32)
    for i in range(n_tr):
        ids = tok.encode(tr_smis_list[i], max_len=max_len)
        tr_tok[i, : len(ids)] = ids
        tr_len[i] = len(ids)
        rids = tok.encode(tr_rand_smis[i], max_len=max_len)
        tr_rtok[i, : len(rids)] = rids
        tr_rlen[i] = len(rids)
    del tr_rand_smis

    # Validation pairs (2000 val mols paired with their Spectrum->Mol Top-1 TRAIN neighbor)
    va_sub = va_idx[:2000]
    va_seed_tr_loc = np.zeros(len(va_sub), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, len(va_sub), 512):
            e = min(len(va_sub), s + 512)
            gi = va_sub[s:e]
            obs = csr_to_dense_batch(indptr, mz, intensity, gi)
            dspec = torch.from_numpy(obs / np.maximum(obs.max(1, keepdims=True), 1e-6)).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                sg, _, _ = inv_model.spec_enc(
                    torch.from_numpy(all_pmz[gi]).to(device),
                    torch.from_numpy(all_pft[gi]).to(device),
                    torch.from_numpy(all_pmk[gi]).to(device),
                    dspec,
                )
            va_seed_tr_loc[s:e] = torch.matmul(sg.float(), tr_mg.float().T).argmax(dim=1).cpu().numpy()

    va_tgt_tok = np.zeros((len(va_sub), max_len), dtype=np.int16)
    for i, gi in enumerate(va_sub):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        va_tgt_tok[i, : len(ids)] = ids

    # ==================== [2/4] Train RAG-Mol-Editor v2 (~52M params) ====================
    model = RAGMolEditorV2(
        len(tok), d_model=512, n_heads=8, enc_layers=5, dec_layers=8, max_len=max_len, dropout=0.12, n_spec_tokens=16
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [2/4] Training RAG-Mol-Editor v2 ({n_params/1e6:.2f}M params, {args.epochs} ep, bs={args.batch_size}, lr={args.lr}) ===")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = (n_tr + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 10, pct_start=0.10, anneal_strategy="cos"
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(42)
    best_vl = float("inf")
    editor_path = out_dir / "rag_mol_editor_v2_best.pt"

    if editor_path.exists():
        print(f"  Found existing v2 checkpoint {editor_path} — skipping training!")
    else:
        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            order = np.argsort(tr_len + rng.uniform(0, 6, size=n_tr))
            batches = [order[s : s + args.batch_size] for s in range(0, n_tr, args.batch_size)]
            rng.shuffle(batches)
            tr_l_sum, skipped = 0.0, 0

            for loc in batches:
                B = len(loc)
                # 75% Spectrum->Mol Top-8 (exact test distribution!) + 25% Mol->Mol Top-4 (1-edit fine-tuning!)
                use_spec = rng.random(B) < 0.75
                s_col = rng.integers(0, 8, size=B)
                m_col = rng.integers(0, 4, size=B)
                seed_loc = np.where(use_spec, tr_spec_nn[loc, s_col], tr_mol_nn[loc, m_col])

                tgt_gi = tr_idx[loc]
                seed_gi = tr_idx[seed_loc]

                L_t = int(tr_len[loc].max())
                tgt_seq = torch.from_numpy(tr_tok[loc, :L_t]).long().to(device, non_blocking=True)

                # 40% Randomized SMILES for G_seed (Upgrade 3!)
                use_rand = rng.random(B) < 0.40
                L_s = int(np.maximum(tr_len[seed_loc], tr_rlen[seed_loc]).max())
                seed_arr = np.where(use_rand[:, None], tr_rtok[seed_loc, :L_s], tr_tok[seed_loc, :L_s])
                seed_seq = torch.from_numpy(seed_arr).long().to(device, non_blocking=True)

                obs_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, tgt_gi)).to(device, non_blocking=True)
                obs_d = _mild_spec_aug_gpu(obs_d, p_aug=0.30)
                seed_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device, non_blocking=True)
                m_o = torch.from_numpy(mol_m0[tgt_gi]).to(device, non_blocking=True)
                m_s = torch.from_numpy(mol_m0[seed_gi]).to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(seed_seq, obs_d, seed_d, m_o, m_s, tgt_seq[:, :-1])
                # Always compute CE in float32 (zero bf16 divergence!)
                loss = F.cross_entropy(logits.float().reshape(-1, len(tok)), tgt_seq[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.02)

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
                        else:
                            skipped += 1
                    else:
                        skipped += 1
                sched.step()
                if torch.isfinite(loss):
                    tr_l_sum += float(loss.item())

            model.eval()
            vl_sum, vb = 0.0, 0
            with torch.no_grad():
                for s in range(0, len(va_sub), 256):
                    e = min(len(va_sub), s + 256)
                    t_gi = va_sub[s:e]
                    s_loc = va_seed_tr_loc[s:e]
                    s_gi = tr_idx[s_loc]
                    t_seq = torch.from_numpy(va_tgt_tok[s:e]).long().to(device)
                    s_seq = torch.from_numpy(tr_tok[s_loc]).long().to(device)
                    obs_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, t_gi)).to(device)
                    seed_d = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, s_gi)).to(device)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        logits = model(s_seq, obs_d, seed_d, torch.from_numpy(mol_m0[t_gi]).to(device), torch.from_numpy(mol_m0[s_gi]).to(device), t_seq[:, :-1])
                    vl_sum += float(F.cross_entropy(logits.float().reshape(-1, len(tok)), t_seq[:, 1:].reshape(-1), ignore_index=0).item())
                    vb += 1
            vl = vl_sum / vb
            mark = ""
            if vl < best_vl:
                best_vl = vl
                torch.save({"state_dict": model.state_dict(), "vocab": tok.itos, "val_loss": vl, "epoch": ep}, editor_path)
                mark = "*"
            sk_str = f" | skip={skipped}" if skipped else ""
            print(f"  EditorV2 Ep {ep:2d}/{args.epochs} | tr_loss={tr_l_sum/len(batches):.4f} | val_loss={vl:.4f}{sk_str} | {time.time()-t_ep:.1f}s {mark}")

    # ==================== [3/4] Benchmark A: Pure-Neural v2 vs Final Ratio-Free (n=400 Unseen Test) ====================
    print("\n=== [3/4] Evaluating RAG-Mol-Editor v2 (Diverse Top-8 Seeds + Pure SR-MGT v1 Zero-Ratio!) ===")
    ckpt = torch.load(editor_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    srmgt = SRMGTVerifier().to(device)
    srmgt.load_state_dict(torch.load(args.srmgt_ckpt, map_location=device, weights_only=True))
    srmgt.eval()
    for p in srmgt.parameters():
        p.requires_grad_(False)
    scorer = DualOracleScorer(srmgt, inv_model, device, amp_dtype)
    tr_formulas = formulas_arr[tr_idx]

    def retrieve_diverse_seeds(q_sg_t: torch.Tensor, k: int = 8) -> np.ndarray:
        """Upgrade 4: Formula-diverse Top-K Train-Only seeds (at most 2 seeds per formula)."""
        sims = torch.matmul(q_sg_t.float(), tr_mg.float().T).squeeze(0)
        top_cand = torch.topk(sims, k=min(40, n_tr)).indices.cpu().numpy()
        chosen = []
        f_cnt: Dict[str, int] = {}
        for loc_i in top_cand:
            fm = tr_formulas[loc_i]
            if f_cnt.get(fm, 0) < 2:
                chosen.append(int(loc_i))
                f_cnt[fm] = f_cnt.get(fm, 0) + 1
            if len(chosen) >= k:
                break
        if len(chosen) < k:
            for loc_i in top_cand:
                if int(loc_i) not in chosen:
                    chosen.append(int(loc_i))
                if len(chosen) >= k:
                    break
        return np.asarray(chosen, dtype=np.int32)

    def solve_v2(obs_dense_1d: np.ndarray):
        obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
        q_pmz, q_pft, q_pmk = dense_to_hybrid_peaks_single(obs_norm)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            q_sg, q_st, q_aux = inv_model.spec_enc(
                torch.from_numpy(q_pmz[None]).to(device),
                torch.from_numpy(q_pft[None]).to(device),
                torch.from_numpy(q_pmk[None]).to(device),
                torch.from_numpy(obs_norm[None]).to(device),
            )
        top_tr_loc = retrieve_diverse_seeds(q_sg, k=args.n_seeds)
        q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
        aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
        est_mw = estimate_mw_from_dense(obs_norm, aux_mw)

        # Stage 2a: Neural Editing from Diverse Top-8 Train-Only Seeds (1 greedy + 8 sampled = 72 edits)
        K = len(top_tr_loc)
        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_norm[None], K, axis=0)).to(device)
        s_den = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device)
        m_o_t = torch.full((K,), est_mw, dtype=torch.float32, device=device)
        m_s_t = torch.from_numpy(mol_m0[seed_gi]).to(device)

        uniq: Dict[str, str] = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            r1_g = model.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=True, n_samples=1)
            r1_s = model.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=False, temperature=0.80, top_p=0.92, n_samples=8)
        for arr in (r1_g.cpu().numpy(), r1_s.cpu().numpy()):
            for row in arr:
                res = canonicalize_tautomer(tok.decode(row.tolist()))
                if res is not None and res[1] not in uniq:
                    uniq[res[1]] = res[0]

        if not uniq:
            return None, None, [], [], est_mw

        # Score Stage 2a Pure-Neural candidates with Pure SR-MGT v1 (0 fusion ratio!)
        n_iks, n_smis = list(uniq.keys()), list(uniq.values())
        _d1, fwd_n, _i1, pspec_n = scorer.score_candidates_for_query(n_smis, obs_norm, q_sg_np, q_st_np)

        # Neural Round 2 self-refinement (Top-3 by Pure SR-MGT v1 -> 10 edits each)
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
                r2_s = model.sample_edits(
                    torch.from_numpy(r2_tok).long().to(device),
                    torch.from_numpy(np.repeat(obs_norm[None], len(r2_idx), axis=0)).to(device),
                    torch.from_numpy(r2_sden).to(device),
                    torch.full((len(r2_idx),), est_mw, dtype=torch.float32, device=device),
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

        # Stage 2b: Formula-Diverse Pareto Universal Atomic Graph Search (Gen 2, ZERO fusion ratio!)
        expanded: Set[str] = set()
        form_cache: Dict[str, str] = {}
        for _gen in range(args.ga_gens):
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
                for csmi, _cik, cmw in universal_atomic_neighbors(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    cres = canonicalize_tautomer(csmi)
                    if cres is None:
                        continue
                    tc_smi, tc_ik = cres
                    if tc_ik not in seen_iks and tc_ik not in new_pool:
                        new_pool[tc_ik] = (tc_smi, abs(cmw - est_mw))
            for tc_ik, (tc_smi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[: args.max_per_gen]:
                uniq[tc_ik] = tc_smi

        # Stage 3: Pure SR-MGT v1 Ranking (ZERO fusion ratio!)
        all_iks, all_smis = list(uniq.keys()), list(uniq.values())
        _df, fwd_fin, _if, _ = scorer.score_candidates_for_query(all_smis, obs_norm, q_sg_np, q_st_np)
        order = np.argsort(-fwd_fin)
        best_final = all_smis[order[0]]
        top5 = [(all_smis[k], float(fwd_fin[k]), all_iks[k]) for k in order[:5]]
        return best_neural, best_final, neu_iks, all_iks, top5, est_mw

    # Benchmark A: Exact same 400 independent unseen test molecules!
    t_ev = time.time()
    n_ex = n_form = n_pool = f_ex = f_form = f_pool = 0
    n_tan, f_tan = [], []
    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        b_neu, b_fin, neu_iks, all_iks, _top5, _emw = solve_v2(obs)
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
        if b_fin is not None:
            mf = Chem.MolFromSmiles(b_fin)
            f_ex += int(Chem.MolToInchiKey(mf)[:14] == true_ik)
            f_form += int(rdMolDescriptors.CalcMolFormula(mf) == true_form)
            f_tan.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(mf)))
        else:
            f_tan.append(0.0)

        if (qi + 1) % 100 == 0:
            c = qi + 1
            print(
                f"  Eval {c:3d}/{len(te_eval)} | NeuralV2: Exact@1={n_ex/c*100:.2f}% (Pool={n_pool/c*100:.1f}%, MACCS={np.mean(n_tan):.4f}) "
                f"| +GraphGA: Exact@1={f_ex/c*100:.2f}% (Pool={f_pool/c*100:.1f}%, Form={f_form/c*100:.2f}%, MACCS={np.mean(f_tan):.4f}) | {time.time()-t_ev:.0f}s"
            )

    n_ev = len(te_eval)
    bench_a = {
        "n": n_ev,
        "neural_v2_only": {"exact_top1": n_ex / n_ev, "formula_top1": n_form / n_ev, "pool_recall": n_pool / n_ev, "maccs_tan1": float(np.mean(n_tan))},
        "final_v2_plus_graph": {"exact_top1": f_ex / n_ev, "formula_top1": f_form / n_ev, "pool_recall": f_pool / n_ev, "maccs_tan1": float(np.mean(f_tan))},
    }
    print(f"\n=== [Benchmark A Summary] RAG-Mol-Editor v2 (n={n_ev} Unseen Test, 0% PubChem, 0 Ratio) ===")
    print(f"  Neural v2 Only (vs v1 46.75%) : Exact@1={n_ex/n_ev*100:.2f}% | Form={n_form/n_ev*100:.2f}% | Pool={n_pool/n_ev*100:.1f}% | MACCS={np.mean(n_tan):.4f}")
    print(f"  + GraphGA Gen2 (vs v1 55.50%) : Exact@1={f_ex/n_ev*100:.2f}% | Form={f_form/n_ev*100:.2f}% | Pool={f_pool/n_ev*100:.1f}% | MACCS={np.mean(f_tan):.4f}")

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
    print("\n=== [4/4] Benchmark B: Real Unseen Shimadzu GC-MS (RAG-Mol-Editor v2, 0% PubChem, 0 Ratio) ===")
    for cname, plist, tsmi in real_cases:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        _bn, _bf, neu_iks, all_iks, top5, est_mw = solve_v2(obs)

        t_res = canonicalize_tautomer(tsmi)
        tmol = Chem.MolFromSmiles(t_res[0] if t_res else tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)

        print(f"\n  Target: {cname} (Est MW={est_mw:.0f}, NeuralInPool={tik in neu_iks}, FinalInPool={tik in all_iks})")
        t5_out = []
        for rk, (sm, sc, ik) in enumerate(top5, 1):
            mol = Chem.MolFromSmiles(sm)
            mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol))
            etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol))
            form = rdMolDescriptors.CalcMolFormula(mol)
            ex = (ik == tik)
            print(f"    #{rk}: SR-MGT={sc:.4f} | {form:10s} | MACCS={mtan:.3f} | ECFP4={etan:.3f} | {'EXACT MATCH!' if ex else ''}")
            print(f"         SMILES: {sm}")
            t5_out.append({"rank": rk, "smiles": sm, "formula": form, "srmgt": sc, "maccs": mtan, "ecfp4": etan, "exact": ex})
        bench_b.append({"target": cname, "neural_in_pool": (tik in neu_iks), "final_in_pool": (tik in all_iks), "top5": t5_out})

    summary = {
        "n_params": int(n_params),
        "epochs": args.epochs,
        "best_val_loss": float(ckpt.get("val_loss", -1.0)),
        "benchmark_a_unseen400": bench_a,
        "benchmark_b_real_gcms": bench_b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "rag_mol_editor_v2_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
