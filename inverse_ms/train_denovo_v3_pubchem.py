"""
De Novo V3: PubChem Pretraining (400k leak-free molecules) -> NIST17 Fine-Tuning (236k) -> Eval.

Tests Hypothesis #2 directly against De Novo V2 (NIST17-only) on the EXACT SAME 200
Double-Unseen Independent Test molecules (seed=42, ZERO library / ZERO formula / ZERO MW):
  - Stage A: Pretrain FP2SmilesGRU-V3 (2,278d) on 400k PubChem molecules (6 epochs, pure FP32).
             Analytical molecular proxies fill stats[0, 1, 13, 18, 19]; other 59 dims = 0.0.
  - Stage B: Fine-tune from PubChem checkpoint on NIST17 Train 236,036 molecules with real
             64-dim spectrum stats (8 epochs, lr=1.5e-3).
  - Stage C: Evaluate on the exact same 200 Double-Unseen Test molecules (K=128, T=1.25)
             with Closed-Loop Dual (Inverse 256k + EXP-V022/r04).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import torch
import torch.nn.functional as F

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.denovo_smiles import FP2SmilesGRU, SmilesTokenizer, corrupt_fp_batch
from inverse_ms.eval_denovo_v2 import run_eval_v2
from inverse_ms.features import extract_v2_domain


def build_pubchem_64d_stats(proxies: np.ndarray, s_mean: np.ndarray, s_std: np.ndarray) -> np.ndarray:
    """Map 4 analytical proxies [mw/500, n_N%2, m1_proxy, m2_proxy] into standardized 64-dim stats."""
    n = len(proxies)
    stats = np.zeros((n, 64), dtype=np.float32)
    # Fill standardized proxies for indices 0 (app_m+/500), 1 (max_mz/500), 13 (parity), 18 (M+1), 19 (M+2)
    stats[:, 0] = (proxies[:, 0] - s_mean[0, 0]) / s_std[0, 0]
    stats[:, 1] = (proxies[:, 0] - s_mean[0, 1]) / s_std[0, 1]
    stats[:, 13] = (proxies[:, 1] - s_mean[0, 13]) / s_std[0, 13]
    stats[:, 18] = (proxies[:, 2] - s_mean[0, 18]) / s_std[0, 18]
    stats[:, 19] = (proxies[:, 3] - s_mean[0, 19]) / s_std[0, 19]
    return np.clip(stats, -8.0, 8.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-epochs", type=int, default=6)
    parser.add_argument("--finetune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    t_total = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_full = Path(r"D:\NExtIMS_scale\exp_full")
    out_path = Path(r"D:\NExtIMS_scale\exp_denovo_v3")
    out_path.mkdir(parents=True, exist_ok=True)

    tok = SmilesTokenizer.load(r"D:\NExtIMS_scale\exp_denovo_v2\tokenizer.json")
    tok.save(str(out_path / "tokenizer.json"))

    scaler = np.load(exp_full / "v2_scaler.npz")
    s_mean = scaler["x_mean"][:, -64:]
    s_std = scaler["x_std"][:, -64:]

    # ------------------------------------------------------------------
    # Stage A: Pretrain on 400k Leak-Free PubChem Structures
    # ------------------------------------------------------------------
    print(f"=== Stage A: Pretraining FP2SmilesGRU-V3 on PubChem 400k ({args.pretrain_epochs} epochs) ===")
    pc = np.load(r"D:\NExtIMS_scale\pubchem_400k\pubchem_pretrain.npz")
    pc_fp_packed = pc["fp_packed"]
    pc_seqs = pc["seqs"]
    pc_stats = build_pubchem_64d_stats(pc["proxies"], s_mean, s_std)
    n_pc = len(pc_seqs)
    print(f"  Loaded PubChem N={n_pc:,} | Unpacking FPs...")
    pc_fp = np.unpackbits(pc_fp_packed, axis=1)[:, :2214]
    del pc_fp_packed

    bit_prior_pc = torch.from_numpy(pc_fp[:50000].mean(axis=0).astype(np.float32)).to(device).unsqueeze(0)

    model = FP2SmilesGRU(
        vocab_size=len(tok.vocab),
        fp_dim=2278,
        emb_dim=128,
        cond_dim=192,
        hidden_dim=384,
        num_layers=2,
        dropout=0.15,
    ).to(device)
    print(f"  Model FP2SmilesGRU-V3: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    steps_per_ep = (n_pc + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=3.0e-3, epochs=args.pretrain_epochs, steps_per_epoch=steps_per_ep, pct_start=0.1
    )
    rng = np.random.default_rng(42)
    pc_lens = (pc_seqs != tok.pad_id).sum(axis=1).astype(np.float32)

    for ep in range(1, args.pretrain_epochs + 1):
        t_ep = time.time()
        model.train()
        order = np.argsort(pc_lens + rng.normal(0.0, 4.0, size=n_pc))
        batches = [order[s : s + args.batch_size] for s in range(0, n_pc, args.batch_size)]
        rng.shuffle(batches)
        loss_sum = 0.0
        for bi in batches:
            fp_b = torch.from_numpy(pc_fp[bi]).to(device, non_blocking=True).float()
            st_b = torch.from_numpy(pc_stats[bi]).to(device, non_blocking=True)
            if rng.random() < 0.85:
                fp_b = corrupt_fp_batch(fp_b, bit_prior_pc)
                st_b = st_b + 0.08 * torch.randn_like(st_b)
            seq_b = torch.from_numpy(pc_seqs[bi]).to(device, non_blocking=True).long()
            max_t = int((seq_b != tok.pad_id).sum(dim=1).max().item())
            opt.zero_grad(set_to_none=True)
            logits = model(torch.cat([fp_b, st_b], dim=-1), seq_b[:, : max_t - 1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq_b[:, 1:max_t].reshape(-1), ignore_index=tok.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
        print(f"  [PubChem Pretrain] Ep {ep}/{args.pretrain_epochs} | tr_ce={loss_sum/len(batches):.4f} | {time.time()-t_ep:.1f}s")

    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out_path / "pubchem_pretrained.pt")
    del pc_fp, pc_seqs, pc_stats

    # ------------------------------------------------------------------
    # Stage B: Fine-Tune on NIST17 Train 236,036 with Real 64-dim Spectrum Stats
    # ------------------------------------------------------------------
    print(f"\n=== Stage B: Fine-Tuning on NIST17 236k Real Spectrum Stats ({args.finetune_epochs} epochs) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(r"D:\NExtIMS_scale\cache_full")
    tr_idx = np.where(meta["split"].values == "train")[0]
    va_idx = np.where(meta["split"].values == "val")[0]
    smiles = meta["smiles"].values

    X_v2 = extract_v2_domain(indptr, mz, intensity)
    spec_stats = np.clip((X_v2[:, -64:] - s_mean) / s_std, -8.0, 8.0).astype(np.float32)
    del X_v2

    def encode_subset(indices):
        kept, seqs = [], []
        for gi in indices:
            ids = tok.encode(str(smiles[gi]), max_len=96)
            if len(ids) <= 96 and tok.unk_id not in ids:
                kept.append(gi)
                arr = np.zeros(96, dtype=np.uint8)
                arr[: len(ids)] = ids
                seqs.append(arr)
        return np.asarray(kept, dtype=np.int64), np.vstack(seqs)

    tr_kept, tr_seqs = encode_subset(tr_idx)
    va_kept, va_seqs = encode_subset(va_idx)
    bit_prior = torch.from_numpy(y_all[tr_kept].mean(axis=0).astype(np.float32)).to(device).unsqueeze(0)

    opt_ft = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    steps_ft = (len(tr_kept) + args.batch_size - 1) // args.batch_size
    sched_ft = torch.optim.lr_scheduler.OneCycleLR(
        opt_ft, max_lr=1.5e-3, epochs=args.finetune_epochs, steps_per_epoch=steps_ft, pct_start=0.1
    )
    tr_lens = (tr_seqs != tok.pad_id).sum(axis=1).astype(np.float32)
    best_val_noisy = float("inf")

    for ep in range(1, args.finetune_epochs + 1):
        t_ep = time.time()
        model.train()
        order = np.argsort(tr_lens + rng.normal(0.0, 4.0, size=len(tr_lens)))
        batches = [order[s : s + args.batch_size] for s in range(0, len(order), args.batch_size)]
        rng.shuffle(batches)
        tr_loss_sum = 0.0
        for b_local in batches:
            b_global = tr_kept[b_local]
            fp_b = torch.from_numpy(y_all[b_global]).to(device, non_blocking=True).float()
            st_b = torch.from_numpy(spec_stats[b_global]).to(device, non_blocking=True)
            if rng.random() < 0.85:
                fp_b = corrupt_fp_batch(fp_b, bit_prior)
                st_b = st_b + 0.05 * torch.randn_like(st_b)
            seq_b = torch.from_numpy(tr_seqs[b_local]).to(device, non_blocking=True).long()
            max_t = int((seq_b != tok.pad_id).sum(dim=1).max().item())
            opt_ft.zero_grad(set_to_none=True)
            logits = model(torch.cat([fp_b, st_b], dim=-1), seq_b[:, : max_t - 1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq_b[:, 1:max_t].reshape(-1), ignore_index=tok.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_ft.step()
            sched_ft.step()
            tr_loss_sum += float(loss.item())

        model.eval()
        vlc, vln, vb = 0.0, 0.0, 0
        with torch.no_grad():
            for s in range(0, len(va_kept), 256):
                b_global = va_kept[s : s + 256]
                fp_b = torch.from_numpy(y_all[b_global]).to(device).float()
                st_b = torch.from_numpy(spec_stats[b_global]).to(device)
                seq_b = torch.from_numpy(va_seqs[s : s + 256]).to(device).long()
                max_t = int((seq_b != tok.pad_id).sum(dim=1).max().item())
                seq_in, seq_tgt = seq_b[:, : max_t - 1], seq_b[:, 1:max_t]
                lg_c = model(torch.cat([fp_b, st_b], dim=-1), seq_in)
                lg_n = model(torch.cat([corrupt_fp_batch(fp_b, bit_prior), st_b], dim=-1), seq_in)
                vlc += float(F.cross_entropy(lg_c.reshape(-1, lg_c.size(-1)), seq_tgt.reshape(-1), ignore_index=tok.pad_id).item())
                vln += float(F.cross_entropy(lg_n.reshape(-1, lg_n.size(-1)), seq_tgt.reshape(-1), ignore_index=tok.pad_id).item())
                vb += 1
        vlc /= vb
        vln /= vb
        mark = ""
        if vln < best_val_noisy:
            best_val_noisy = vln
            torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out_path / "fp2smiles_gru_v3.pt")
            mark = "*"
        print(
            f"  [NIST FineTune] Ep {ep}/{args.finetune_epochs} | tr_ce={tr_loss_sum/len(batches):.4f} | "
            f"val_ce_clean={vlc:.4f} | val_ce_noisy={vln:.4f} | {time.time()-t_ep:.1f}s {mark}"
        )

    print(f"Finished De Novo V3 training in {time.time() - t_total:.1f}s (best val_ce_noisy={best_val_noisy:.4f})")


if __name__ == "__main__":
    main()
