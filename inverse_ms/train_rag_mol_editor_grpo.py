"""
Pure-Neural Dual-Oracle GRPO Fine-Tuning for RAG-Mol-Editor (100% PubChem-Free, 0 Hand-Crafted Rules).

Starts directly from pretrained SFT checkpoint `rag_mol_editor_best.pt` (46.75% Exact@1 on 400 unseen test)
and optimizes the neural editing policy via Group Relative Policy Optimization (GRPO) using ONLY
general spectrum-driven Dual-Oracle rewards:
    R(G_gen | S_obs, M_obs, G_seed) =
        0.65 * SR-MGT(G_gen, S_obs)
      + 0.35 * Peak2Graph-LI-v3(G_gen, S_obs)
      + 0.08 * exp(-|MW(G_gen) - M_obs| / 2.0)
      - 0.05 * I[InChIKey14(G_gen) == InChIKey14(G_seed)]
    (Invalid SMILES -> -0.35)

Also aligns Round-2 self-refinement by feeding SR-MGT predicted seed spectra 25% of the time during GRPO.
Evaluates apples-to-apples on:
  - Benchmark A: Exact same 400 independent unseen NIST17 test molecules (SFT=46.75% / Spec2Mol-GRPO=38.25%)
  - Benchmark B: Real unseen Shimadzu GC-MS cannabinoids (d9-THCO & HHCH) — 100% PubChem-free, 0 rules!
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure sibling module `train_rag_mol_editor.py` is importable both locally and on Colab `/content/`
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
from meta_io import load_meta
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from train_rag_mol_editor import (
    DualOracleScorer,
    Peak2GraphLIv3,
    RAGMolEditorTransformer,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
    extract_hybrid_peak_tensors,
)


def _canon_ik14(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() == 0:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def compute_seq_logps(
    model: RAGMolEditorTransformer,
    seed_ids: torch.Tensor,
    obs_dense: torch.Tensor,
    seed_dense: torch.Tensor,
    m_obs: torch.Tensor,
    m_seed: torch.Tensor,
    gen_ids: torch.Tensor,
    amp_dtype: torch.dtype,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-token log-probs (N, L-1) and non-pad mask (N, L-1) in memory-safe chunks."""
    N = gen_ids.size(0)
    tgt_in = gen_ids[:, :-1]
    tgt_out = gen_ids[:, 1:]
    mask = (tgt_out != 0).float()
    logp_chunks = []
    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(gen_ids.device.type == "cuda")):
            logits = model(
                seed_ids[s:e], obs_dense[s:e], seed_dense[s:e],
                m_obs[s:e], m_seed[s:e], tgt_in[s:e],
            )
        lp = F.log_softmax(logits.float(), dim=-1)
        tok_lp = lp.gather(-1, tgt_out[s:e].unsqueeze(-1)).squeeze(-1)
        logp_chunks.append(tok_lp)
    return torch.cat(logp_chunks, dim=0), mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--sft-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor")
    parser.add_argument("--grpo-steps", type=int, default=400)
    parser.add_argument("--grpo-batch", type=int, default=12)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--eval-n", type=int, default=400)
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

    print(f"=== [1/4] Loading Dataset, Frozen Dual Oracles & Pretrained SFT Editor ({device}, {amp_dtype}) ===")
    meta = load_meta(root / "cache_full")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    inv_splits = meta["split"].values
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    va_idx = np.where(inv_splits == "val")[0]
    te_eval = np.where(inv_splits == "test")[0][: args.eval_n]

    # Load Frozen Dual Oracles
    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    srmgt = SRMGTVerifier().to(device)
    srmgt.load_state_dict(torch.load(args.srmgt_ckpt, map_location=device, weights_only=True))
    srmgt.eval()
    for p in srmgt.parameters():
        p.requires_grad_(False)

    oracle = DualOracleScorer(srmgt, inv_model, device, amp_dtype)

    # Compute Train-Only molecule embeddings & Top-6 nearest training neighbors (0% test leak!)
    mm = "r" if args.mmap else None
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")

    t_nn = time.time()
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

    tr_nn = np.zeros((n_tr, 6), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, n_tr, 2048):
            e = min(n_tr, s + 2048)
            sim = torch.matmul(tr_mg[s:e].float(), tr_mg.float().T)
            sim[torch.arange(e - s, device=device), torch.arange(s, e, device=device)] = -1e4
            tr_nn[s:e] = torch.topk(sim, k=6, dim=1).indices.cpu().numpy()
    print(f"  Built Train-only Top-6 neighbors ({n_tr:,} mols) in {time.time()-t_nn:.1f}s (0% test leak!)")
    del fp_u8, topo_u8

    # Extract peak tensors for Peak2Graph-LI v3 spectrum encoding
    t_pk = time.time()
    all_pmz, all_pft, all_pmk = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)
    print(f"  Extracted Hybrid Top-80 peaks in {time.time()-t_pk:.1f}s")

    # Load Pretrained SFT RAG-Mol-Editor & Vocabulary
    ckpt = torch.load(args.sft_ckpt, map_location=device, weights_only=False)
    tok = SmilesTokenizer(vocab=ckpt["vocab"])
    max_len = 88
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    tr_len = np.zeros(n_tr, dtype=np.int32)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids
        tr_len[i] = len(ids)

    model = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.10).to(device)
    model.load_state_dict(ckpt["state_dict"])
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded SFT RAG-Mol-Editor ({n_params/1e6:.2f}M params, vocab={len(tok)}) from {args.sft_ckpt}")

    # ==================== [2/4] Pure-Neural Dual-Oracle GRPO ====================
    grpo_ckpt_path = out_dir / "rag_mol_editor_grpo_best.pt"
    if grpo_ckpt_path.exists():
        print(f"\n=== [2/4] Found existing GRPO checkpoint {grpo_ckpt_path} — skipping GRPO training! ===")
        model.load_state_dict(torch.load(grpo_ckpt_path, map_location=device, weights_only=False)["state_dict"])
    else:
        print(f"\n=== [2/4] Dual-Oracle GRPO ({args.grpo_steps} steps, B={args.grpo_batch}, G={args.group_size}, lr={args.lr}, beta_kl={args.beta_kl}) ===")
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.grpo_steps, eta_min=args.lr * 0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        rng = np.random.default_rng(123)

        B, G = args.grpo_batch, args.group_size
        t_grpo = time.time()
        rew_hist, dual_hist, valid_hist, kl_hist = [], [], [], []

        for step in range(1, args.grpo_steps + 1):
            # 1. Sample B training targets & random Top-6 training neighbor as seed
            loc = rng.integers(0, n_tr, size=B)
            nn_col = rng.integers(0, 6, size=B)
            seed_loc = tr_nn[loc, nn_col]
            tgt_gi = tr_idx[loc]
            seed_gi = tr_idx[seed_loc]

            obs_d_np = csr_to_dense_batch(indptr, mz, intensity, tgt_gi)
            seed_d_np = csr_to_dense_batch(indptr, mz, intensity, seed_gi)
            m_o_np = mol_m0[tgt_gi]
            m_s_np = mol_m0[seed_gi]

            # 25% Round-2 alignment: use SR-MGT predicted spectrum for seed instead of real NIST17 seed spectrum!
            use_pred_mask = rng.random(B) < 0.25
            if np.any(use_pred_mask):
                pred_seed_smis = [smiles_arr[seed_gi[i]] for i in range(B) if use_pred_mask[i]]
                oracle.ensure_cached(pred_seed_smis)
                for i in range(B):
                    if use_pred_mask[i]:
                        cval = oracle.cache.get(smiles_arr[seed_gi[i]], None)
                        if cval is not None:
                            seed_d_np[i] = cval[0]

            # Encode query spectra with frozen Peak2Graph-LI v3 for Dual-Oracle reward
            obs_norm = obs_d_np / np.maximum(obs_d_np.max(axis=1, keepdims=True), 1e-6)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                q_sg, q_st, _ = inv_model.spec_enc(
                    torch.from_numpy(all_pmz[tgt_gi]).to(device),
                    torch.from_numpy(all_pft[tgt_gi]).to(device),
                    torch.from_numpy(all_pmk[tgt_gi]).to(device),
                    torch.from_numpy(obs_norm).to(device),
                )
            q_sg_np = q_sg.float().cpu().numpy()
            q_st_np = q_st.float().cpu().numpy()

            # 2. Sample G rollouts per target from current policy
            seed_ids = torch.from_numpy(tr_tok[seed_loc]).long().to(device)
            obs_t = torch.from_numpy(obs_d_np).to(device)
            seed_t = torch.from_numpy(seed_d_np).to(device)
            m_o_t = torch.from_numpy(m_o_np).to(device)
            m_s_t = torch.from_numpy(m_s_np).to(device)

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                gen_ids = model.sample_edits(
                    seed_ids, obs_t, seed_t, m_o_t, m_s_t,
                    greedy=False, temperature=0.85, top_p=0.94, n_samples=G,
                )  # (B*G, L_gen)

            # 3. Decode & compute 100% general Dual-Oracle rewards
            gen_np = gen_ids.cpu().numpy()
            gen_smis = [tok.decode(row.tolist()) for row in gen_np]
            seed_iks = [_canon_ik14(smiles_arr[gi]) for gi in seed_gi]

            # Batch cache all valid generated SMILES once
            canon_smis: List[Optional[str]] = []
            gen_iks: List[Optional[str]] = []
            gen_mws: List[float] = []
            uniq_valid: List[str] = []
            seen_u = set()
            for sm in gen_smis:
                m = Chem.MolFromSmiles(sm)
                if m is not None and m.GetNumAtoms() > 0:
                    cs = Chem.MolToSmiles(m, isomericSmiles=False)
                    ik = _canon_ik14(cs)
                    mw = float(Descriptors.ExactMolWt(m))
                    canon_smis.append(cs)
                    gen_iks.append(ik)
                    gen_mws.append(mw)
                    if cs not in seen_u:
                        seen_u.add(cs)
                        uniq_valid.append(cs)
                else:
                    canon_smis.append(None)
                    gen_iks.append(None)
                    gen_mws.append(0.0)

            oracle.ensure_cached(uniq_valid)

            rewards = np.zeros((B, G), dtype=np.float32)
            dual_sum, n_val = 0.0, 0
            for bi in range(B):
                cands_b = []
                idx_map = []
                for gi_k in range(G):
                    flat_i = bi * G + gi_k
                    if canon_smis[flat_i] is not None:
                        cands_b.append(canon_smis[flat_i])
                        idx_map.append((gi_k, flat_i))
                    else:
                        rewards[bi, gi_k] = -0.35
                if cands_b:
                    d_arr, _f_arr, _i_arr, _ = oracle.score_candidates_for_query(
                        cands_b, obs_d_np[bi], q_sg_np[bi], q_st_np[bi]
                    )
                    for k_c, (gi_k, flat_i) in enumerate(idx_map):
                        d_sc = float(d_arr[k_c])
                        mw_bon = 0.08 * float(np.exp(-abs(gen_mws[flat_i] - float(m_o_np[bi])) / 2.0))
                        copy_pen = 0.05 if (gen_iks[flat_i] is not None and gen_iks[flat_i] == seed_iks[bi]) else 0.0
                        rewards[bi, gi_k] = d_sc + mw_bon - copy_pen
                        dual_sum += d_sc
                        n_val += 1

            # Group-relative advantages
            r_mean = rewards.mean(axis=1, keepdims=True)
            r_std = rewards.std(axis=1, keepdims=True) + 1e-4
            adv = np.clip((rewards - r_mean) / r_std, -3.0, 3.0).reshape(-1)
            adv_t = torch.from_numpy(adv).to(device)

            # 4. Policy Gradient + KL Penalty + Tiny SFT Anchor
            seed_ids_rep = seed_ids.repeat_interleave(G, dim=0)
            obs_rep = obs_t.repeat_interleave(G, dim=0)
            seed_rep = seed_t.repeat_interleave(G, dim=0)
            m_o_rep = m_o_t.repeat_interleave(G, dim=0)
            m_s_rep = m_s_t.repeat_interleave(G, dim=0)

            with torch.no_grad():
                ref_lp, mask = compute_seq_logps(ref_model, seed_ids_rep, obs_rep, seed_rep, m_o_rep, m_s_rep, gen_ids, amp_dtype)

            model.train()
            opt.zero_grad(set_to_none=True)
            new_lp, _ = compute_seq_logps(model, seed_ids_rep, obs_rep, seed_rep, m_o_rep, m_s_rep, gen_ids, amp_dtype)

            tok_cnt = mask.sum(dim=1).clamp(min=1.0)
            seq_new_lp = (new_lp * mask).sum(dim=1) / tok_cnt
            seq_ref_lp = (ref_lp * mask).sum(dim=1) / tok_cnt

            # Exact on-policy GRPO objective (ratio=1 at update, detach-normalized for stability) + Schulman KL
            kl_tok = torch.exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1.0
            kl_seq = (kl_tok.clamp(max=20.0) * mask).sum(dim=1) / tok_cnt
            pg_loss = -(adv_t * seq_new_lp).mean() + args.beta_kl * kl_seq.mean()

            # Tiny SFT anchor (bs=48) to preserve SMILES grammar & broad coverage
            a_loc = rng.integers(0, n_tr, size=48)
            a_seed_loc = tr_nn[a_loc, rng.integers(0, 6, size=48)]
            a_tgi, a_sgi = tr_idx[a_loc], tr_idx[a_seed_loc]
            L_t = int(tr_len[a_loc].max())
            L_s = int(tr_len[a_seed_loc].max())
            a_tseq = torch.from_numpy(tr_tok[a_loc, :L_t]).long().to(device)
            a_sseq = torch.from_numpy(tr_tok[a_seed_loc, :L_s]).long().to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                a_logits = model(
                    a_sseq,
                    torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, a_tgi)).to(device),
                    torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, a_sgi)).to(device),
                    torch.from_numpy(mol_m0[a_tgi]).to(device),
                    torch.from_numpy(mol_m0[a_sgi]).to(device),
                    a_tseq[:, :-1],
                )
                sft_loss = F.cross_entropy(a_logits.reshape(-1, len(tok)), a_tseq[:, 1:].reshape(-1), ignore_index=0)

            loss = pg_loss + 0.05 * sft_loss
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            rew_hist.append(float(rewards.mean()))
            dual_hist.append(dual_sum / max(n_val, 1))
            valid_hist.append(n_val / (B * G))
            kl_hist.append(float(kl_seq.mean().item()))

            if step % 25 == 0 or step == 1:
                w = min(25, len(rew_hist))
                print(
                    f"  GRPO {step:3d}/{args.grpo_steps} | R={np.mean(rew_hist[-w:]):.4f} "
                    f"| Dual={np.mean(dual_hist[-w:]):.4f} | Valid={np.mean(valid_hist[-w:])*100:.1f}% "
                    f"| KL={np.mean(kl_hist[-w:]):.4f} | {time.time()-t_grpo:.0f}s"
                )

        torch.save({"state_dict": model.state_dict(), "vocab": tok.itos}, grpo_ckpt_path)
        print(f"  Saved GRPO checkpoint to {grpo_ckpt_path} ({time.time()-t_grpo:.1f}s)")

    # ==================== [3/4] Pure-Neural 2-Round Evaluation (0 Hand-Crafted Rules!) ====================
    model.eval()

    def run_pure_neural_denovo(obs_dense_1d: np.ndarray, q_pmz_1: np.ndarray, q_pft_1: np.ndarray, q_pmk_1: np.ndarray):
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

        # Round 1: Pure Neural Editing from Top-4 Train-Only Seeds
        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_dense_1d[None], 4, axis=0)).to(device)
        s_den = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device)
        m_o_t = torch.full((4,), est_mw, dtype=torch.float32, device=device)
        m_s_t = torch.from_numpy(mol_m0[seed_gi]).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            r1_g = model.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=True, n_samples=1)
            r1_s = model.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=False, temperature=0.80, top_p=0.92, n_samples=12)

        uniq: Dict[str, str] = {}
        for arr in (r1_g.cpu().numpy(), r1_s.cpu().numpy()):
            for row in arr:
                sm = tok.decode(row.tolist())
                m = Chem.MolFromSmiles(sm)
                if m is not None and m.GetNumAtoms() > 0:
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik not in uniq:
                        uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        cands_r1 = list(uniq.values())
        if not cands_r1:
            return None, None, [], est_mw
        dual_r1, fwd_r1, inv_r1, pspec_r1 = oracle.score_candidates_for_query(cands_r1, obs_dense_1d, q_sg_np, q_st_np)
        r1_best = cands_r1[int(np.argmax(dual_r1))]

        # Round 2: Pure Neural Self-Refinement from Top-3 generated structures + SR-MGT predicted spectra
        top3_r1 = np.argsort(-dual_r1)[: min(3, len(cands_r1))]
        r2_seed_smis = [cands_r1[k] for k in top3_r1 if pspec_r1[k] is not None]
        if r2_seed_smis:
            r2_tok = np.zeros((len(r2_seed_smis), max_len), dtype=np.int16)
            r2_ms = np.zeros(len(r2_seed_smis), dtype=np.float32)
            r2_sden = np.zeros((len(r2_seed_smis), 1000), dtype=np.float32)
            for ri_i, k_idx in enumerate(top3_r1[: len(r2_seed_smis)]):
                ids = tok.encode(cands_r1[k_idx], max_len=max_len)
                r2_tok[ri_i, : len(ids)] = ids
                r2_ms[ri_i] = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(cands_r1[k_idx])))
                r2_sden[ri_i] = pspec_r1[k_idx]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                r2_s = model.sample_edits(
                    torch.from_numpy(r2_tok).long().to(device),
                    torch.from_numpy(np.repeat(obs_dense_1d[None], len(r2_seed_smis), axis=0)).to(device),
                    torch.from_numpy(r2_sden).to(device),
                    torch.full((len(r2_seed_smis),), est_mw, dtype=torch.float32, device=device),
                    torch.from_numpy(r2_ms).to(device),
                    greedy=False, temperature=0.75, top_p=0.90, n_samples=10,
                )
            for row in r2_s.cpu().numpy():
                sm = tok.decode(row.tolist())
                m = Chem.MolFromSmiles(sm)
                if m is not None and m.GetNumAtoms() > 0:
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik not in uniq:
                        uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        cands_all = list(uniq.values())
        dual_all, fwd_all, inv_all, _ = oracle.score_candidates_for_query(cands_all, obs_dense_1d, q_sg_np, q_st_np)
        order = np.argsort(-dual_all)
        ranked = [(cands_all[k], float(dual_all[k]), float(fwd_all[k]), float(inv_all[k])) for k in order[:5]]
        return cands_all[order[0]], r1_best, ranked, est_mw

    print(f"\n=== [3/4] Benchmark A: Exact Same 400 Unseen Test Molecules (SFT=46.75%) ===")
    t_ev = time.time()
    exact_hits = r1_exact_hits = form_hits = valid_hits = 0
    tan_list = []
    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        best_smi, r1_smi, _ranked, _emw = run_pure_neural_denovo(obs, all_pmz[gi], all_pft[gi], all_pmk[gi])
        true_mol = Chem.MolFromSmiles(smiles_arr[gi])
        true_ik = Chem.MolToInchiKey(true_mol)[:14]
        true_form = rdMolDescriptors.CalcMolFormula(true_mol)
        true_mac = MACCSkeys.GenMACCSKeys(true_mol)
        if r1_smi is not None and _canon_ik14(r1_smi) == true_ik:
            r1_exact_hits += 1
        if best_smi is not None:
            m = Chem.MolFromSmiles(best_smi)
            valid_hits += 1
            if Chem.MolToInchiKey(m)[:14] == true_ik:
                exact_hits += 1
            if rdMolDescriptors.CalcMolFormula(m) == true_form:
                form_hits += 1
            tan_list.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(m)))
        else:
            tan_list.append(0.0)
        if (qi + 1) % 100 == 0:
            print(
                f"  Eval {qi+1}/{len(te_eval)}: R1-Exact={r1_exact_hits/(qi+1)*100:.2f}% "
                f"| R2-Exact@1={exact_hits/(qi+1)*100:.2f}% | Formula@1={form_hits/(qi+1)*100:.2f}% "
                f"| MACCS={np.mean(tan_list):.4f} | {time.time()-t_ev:.0f}s"
            )

    n_ev = len(te_eval)
    res_400 = {
        "n": n_ev,
        "valid": valid_hits / n_ev,
        "r1_exact_top1": r1_exact_hits / n_ev,
        "exact_top1": exact_hits / n_ev,
        "formula_top1": form_hits / n_ev,
        "maccs_tan1": float(np.mean(tan_list)),
    }
    print(f"\n=== [Benchmark A] RAG-Mol-Editor + Dual-Oracle GRPO (n={n_ev} Unseen Test) ===")
    print(f"  Valid={res_400['valid']*100:.1f}% | R1-Exact={res_400['r1_exact_top1']*100:.2f}% | R2-Exact@1={res_400['exact_top1']*100:.2f}% | Formula@1={res_400['formula_top1']*100:.2f}% | MACCS={res_400['maccs_tan1']:.4f}")

    # ==================== [4/4] Benchmark B: Real Unseen Cannabinoids (100% PubChem-Free, 0 Rules!) ====================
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
        ("delta9-THCO (C23H32O3, MW 356)", SPEC1_PEAKS, "CCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)OC(=O)C"),
        ("HHCH (C22H34O2, MW 330)", SPEC2_PEAKS, "CCCCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)O"),
    ]
    real_results = []
    print("\n=== [4/4] Benchmark B: 100% PubChem-Free & Rule-Free De Novo on Real Cannabinoids ===")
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
        _best_smi, _r1, ranked, est_mw = run_pure_neural_denovo(obs, pmz_r[0], pft_r[0], pmk_r[0])

        tmol = Chem.MolFromSmiles(tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)
        print(f"\n  Target: {cname} (Est MW={est_mw:.0f})")
        top_list = []
        for rk, (sm, dsc, fsc, isc) in enumerate(ranked, 1):
            m = Chem.MolFromSmiles(sm)
            ik = Chem.MolToInchiKey(m)[:14]
            mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(m))
            etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(m))
            form = rdMolDescriptors.CalcMolFormula(m)
            ex = (ik == tik)
            print(f"    #{rk}: Dual={dsc:.4f} (Fwd={fsc:.4f}, Inv={isc:.4f}) | {form:10s} | MACCS={mtan:.3f} | ECFP4={etan:.3f} | {'EXACT MATCH!' if ex else ''}")
            print(f"         SMILES: {sm}")
            top_list.append({"rank": rk, "smiles": sm, "formula": form, "dual": dsc, "fwd": fsc, "inv": isc, "maccs_tan": mtan, "ecfp4_tan": etan, "exact": ex})
        real_results.append({"target": cname, "top5": top_list})

    summary = {
        "n_params": int(n_params),
        "grpo_steps": args.grpo_steps,
        "group_size": args.group_size,
        "beta_kl": args.beta_kl,
        "benchmark_a_unseen400": res_400,
        "benchmark_b_real_cannabinoids_pubchem_free": real_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "rag_mol_editor_grpo_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
