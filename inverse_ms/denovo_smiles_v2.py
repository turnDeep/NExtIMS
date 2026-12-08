"""
De Novo V2: Spectrum-Conditioned FP2SmilesGRU (2,214-bit FP + 64-dim Spectrum Stats -> SMILES).

Fixes the V1 chain-length / molecular-size blindspot WITHOUT leaking true MW or formula:
  - Concatenates the 64-dim standardized EI-MS global physical statistics extracted PURELY
    from the mass spectrum peaks (apparent M+, max m/z, base peak, M+1 carbon isotope ratio,
    M+2 Cl/Br/S isotope ratio, nitrogen-rule parity, mod-14 homologous series) to the 2,214-bit FP.
  - Trains on 236,036 Train molecules with FP noise augmentation + mild Gaussian jitter on stats.
  - Pure FP32 + Length-Bucketed Batching for fast GTX 1650 Ti training (~14 min for 12 epochs).
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import torch
import torch.nn.functional as F

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.denovo_smiles import FP2SmilesGRU, SmilesTokenizer, corrupt_fp_batch
from inverse_ms.features import extract_v2_domain


def train_decoder_v2(
    cache_dir: str = r"D:\NExtIMS_scale\cache_full",
    exp_full_dir: str = r"D:\NExtIMS_scale\exp_full",
    out_dir: str = r"D:\NExtIMS_scale\exp_denovo_v2",
    epochs: int = 12,
    batch_size: int = 256,
    max_len: int = 96,
):
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training De Novo V2 (FP 2214 + SpecStats 64 = 2278d) on {device} ===")

    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    tr_idx = np.where(meta["split"].values == "train")[0]
    va_idx = np.where(meta["split"].values == "val")[0]
    smiles = meta["smiles"].values

    # Extract 64-dim global spectrum stats using the exact V2 scaler from exp_full
    print("Extracting 64-dim spectrum global stats (apparent M+, isotopes, nitrogen rule, mod14)...")
    t_fe = time.time()
    X_v2 = extract_v2_domain(indptr, mz, intensity)
    scaler = np.load(Path(exp_full_dir) / "v2_scaler.npz")
    s_mean = scaler["x_mean"][:, -64:]
    s_std = scaler["x_std"][:, -64:]
    spec_stats = ((X_v2[:, -64:] - s_mean) / s_std).astype(np.float32)
    del X_v2
    # Clip extreme outliers for stable conditioning
    spec_stats = np.clip(spec_stats, -8.0, 8.0)
    print(f"  Extracted spec_stats {spec_stats.shape} in {time.time() - t_fe:.1f}s")

    tok = SmilesTokenizer.fit([str(smiles[i]) for i in tr_idx], min_freq=5)
    tok.save(str(out_path / "tokenizer.json"))

    def encode_subset(indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        kept_idx, seqs = [], []
        for gi in indices:
            ids = tok.encode(str(smiles[gi]), max_len=max_len)
            if len(ids) <= max_len and tok.unk_id not in ids:
                kept_idx.append(gi)
                arr = np.zeros(max_len, dtype=np.uint8)
                arr[: len(ids)] = ids
                seqs.append(arr)
        return np.asarray(kept_idx, dtype=np.int64), np.vstack(seqs)

    tr_kept, tr_seqs = encode_subset(tr_idx)
    va_kept, va_seqs = encode_subset(va_idx)
    print(f"Encoded Train={len(tr_kept):,} | Val={len(va_kept):,} | Vocab={len(tok.vocab)}")

    bit_prior = torch.from_numpy(y_all[tr_kept].mean(axis=0).astype(np.float32)).to(device).unsqueeze(0)
    in_dim = y_all.shape[1] + spec_stats.shape[1]  # 2214 + 64 = 2278

    model = FP2SmilesGRU(
        vocab_size=len(tok.vocab),
        fp_dim=in_dim,
        emb_dim=128,
        cond_dim=192,
        hidden_dim=384,
        num_layers=2,
        dropout=0.15,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model FP2SmilesGRU-V2 (FP32, in_dim={in_dim}): {n_params:.2f}M params | epochs={epochs}, bs={batch_size}")

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    steps_per_ep = (len(tr_kept) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3.0e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.08)

    best_val_loss = float("inf")
    rng = np.random.default_rng(42)
    tr_lens = (tr_seqs != tok.pad_id).sum(axis=1).astype(np.float32)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        noisy_order = np.argsort(tr_lens + rng.normal(0.0, 4.0, size=len(tr_lens)))
        batches = [noisy_order[s : s + batch_size] for s in range(0, len(noisy_order), batch_size)]
        rng.shuffle(batches)
        tr_loss_sum = 0.0
        n_batches = 0

        for b_local in batches:
            b_global = tr_kept[b_local]
            fp_b = torch.from_numpy(y_all[b_global]).to(device, non_blocking=True).float()
            st_b = torch.from_numpy(spec_stats[b_global]).to(device, non_blocking=True)
            if rng.random() < 0.85:
                fp_b = corrupt_fp_batch(fp_b, bit_prior)
                st_b = st_b + 0.05 * torch.randn_like(st_b)

            cond_in = torch.cat([fp_b, st_b], dim=-1)
            seq_b = torch.from_numpy(tr_seqs[b_local]).to(device, non_blocking=True).long()
            max_t = int((seq_b != tok.pad_id).sum(dim=1).max().item())
            seq_in, seq_tgt = seq_b[:, : max_t - 1], seq_b[:, 1:max_t]

            opt.zero_grad(set_to_none=True)
            logits = model(cond_in, seq_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq_tgt.reshape(-1), ignore_index=tok.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1

        model.eval()
        val_loss_clean, val_loss_noisy, v_batches = 0.0, 0.0, 0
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
                val_loss_clean += float(F.cross_entropy(lg_c.reshape(-1, lg_c.size(-1)), seq_tgt.reshape(-1), ignore_index=tok.pad_id).item())
                val_loss_noisy += float(F.cross_entropy(lg_n.reshape(-1, lg_n.size(-1)), seq_tgt.reshape(-1), ignore_index=tok.pad_id).item())
                v_batches += 1

        vlc, vln = val_loss_clean / v_batches, val_loss_noisy / v_batches
        mark = ""
        if vln < best_val_loss:
            best_val_loss = vln
            torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out_path / "fp2smiles_gru_v2.pt")
            mark = "*"
        print(
            f"  Ep {ep:2d}/{epochs} | tr_ce={tr_loss_sum/n_batches:.4f} | "
            f"val_ce_clean={vlc:.4f} | val_ce_noisy={vln:.4f} | {time.time()-t_ep:.1f}s {mark}"
        )

    print(f"Finished De Novo V2 training in {time.time() - t0:.1f}s (best val_ce_noisy={best_val_loss:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    train_decoder_v2(epochs=args.epochs, batch_size=args.batch_size)
