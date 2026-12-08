"""
Direct Head-to-Head Comparison at Epoch 12:
  Ultra-Simple GNN (8L GINEConv H=384 + Fixed NL 0.30 + Pure FP32 + Final-3-Epoch SWA)
  vs
  EXP-V022/r04 (14L GATv2 H=768 51.96M + ACT4 + SAM + ~36 hours training)

Fixes Windows multiprocessing deadlock by returning ONLY pure NumPy concatenated arrays
(never PyTorch tensors) from worker processes, with per-chunk progress logging!
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from torch_geometric.data import Batch, Data

from inverse_ms.ablate_forward_gnn import ModularForwardGNN
from inverse_ms.train_forward_v085 import (
    build_neutral_loss_target,
    compute_metrics_batch,
    csr_to_dense_batch,
)

RDLogger.DisableLog("rdApp.*")

ELEMENTS_15 = ["C", "O", "H", "N", "S", "Si", "P", "Cl", "F", "I", "Se", "As", "B", "Br", "Sn"]


def _extract_graph_chunk_numpy(args_tuple):
    """Pure NumPy/RDKit worker (ZERO torch imports/tensors -> zero Windows IPC deadlock!)."""
    indices, smiles_chunk = args_tuple
    if V022_SCRIPTS not in sys.path:
        sys.path.insert(0, V022_SCRIPTS)
    from spectral_feedback_support.features import QCGNFeaturizer

    RDLogger.DisableLog("rdApp.*")
    feat = QCGNFeaturizer(use_bde=False)

    xs, eis, eas, gfs, mions, sids, n_nodes, n_edges = [], [], [], [], [], [], [], []
    for gi, smi in zip(indices, smiles_chunk):
        mol = Chem.MolFromSmiles(smi)
        valid, _ = feat.validate_molecule(mol)
        if not valid:
            continue
        nodes = np.asarray([feat.get_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
        edges, edge_attrs = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            ef = feat.get_edge_features(bond)
            edges.append((i, j))
            edges.append((j, i))
            edge_attrs.append(ef)
            edge_attrs.append(ef)
        if not edges:
            continue
        ei = np.asarray(edges, dtype=np.int32).T  # (2, E)
        ea = np.asarray(edge_attrs, dtype=np.float32)  # (E, 10)

        emw = float(rdMolDescriptors.CalcExactMolWt(mol))
        counts = dict.fromkeys(ELEMENTS_15, 0.0)
        for atom in mol.GetAtoms():
            sym = atom.GetSymbol()
            if sym in counts:
                counts[sym] += 1.0
            if sym != "H":
                counts["H"] += atom.GetTotalNumHs()
        gf = np.asarray(
            [emw / 1000.0, float(Descriptors.MolWt(mol)) / 1000.0] + [counts[e] / 100.0 for e in ELEMENTS_15],
            dtype=np.float32,
        )
        xs.append(nodes)
        eis.append(ei)
        eas.append(ea)
        gfs.append(gf)
        mions.append(max(1, int(round(emw))))
        sids.append(int(gi))
        n_nodes.append(len(nodes))
        n_edges.append(ea.shape[0])

    if not xs:
        return None
    return (
        np.vstack(xs),
        np.hstack(eis),
        np.vstack(eas),
        np.vstack(gfs),
        np.asarray(mions, dtype=np.int32),
        np.asarray(sids, dtype=np.int64),
        np.asarray(n_nodes, dtype=np.int32),
        np.asarray(n_edges, dtype=np.int32),
    )


class CompactGraphStore:
    """Memory-efficient flat-array graph store (205k graphs in ~1.8 GB RAM, instant batching)."""

    def __init__(self, x, ei, ea, gf, mion, sid, n_nodes, n_edges):
        self.x = x
        self.ei = ei
        self.ea = ea
        self.gf = gf
        self.mion = mion
        self.sid = sid
        self.n_ptr = np.zeros(len(n_nodes) + 1, dtype=np.int64)
        np.cumsum(n_nodes, out=self.n_ptr[1:])
        self.e_ptr = np.zeros(len(n_edges) + 1, dtype=np.int64)
        np.cumsum(n_edges, out=self.e_ptr[1:])

    def __len__(self):
        return len(self.sid)

    def make_batch(self, local_indices: np.ndarray, device: torch.device) -> Tuple[Data, np.ndarray]:
        xs, eis, eas, batch_vec = [], [], [], []
        node_off = 0
        for b_i, idx in enumerate(local_indices):
            ns, ne = int(self.n_ptr[idx]), int(self.n_ptr[idx + 1])
            es, ee = int(self.e_ptr[idx]), int(self.e_ptr[idx + 1])
            nn_i = ne - ns
            xs.append(self.x[ns:ne])
            eis.append(self.ei[:, es:ee] + node_off)
            eas.append(self.ea[es:ee])
            batch_vec.append(np.full(nn_i, b_i, dtype=np.int64))
            node_off += nn_i

        data = Data(
            x=torch.from_numpy(np.vstack(xs)).to(device, non_blocking=True),
            edge_index=torch.from_numpy(np.hstack(eis).astype(np.int64)).to(device, non_blocking=True),
            edge_attr=torch.from_numpy(np.vstack(eas)).to(device, non_blocking=True),
            batch=torch.from_numpy(np.concatenate(batch_vec)).to(device, non_blocking=True),
        )
        data.graph_features = torch.from_numpy(self.gf[local_indices]).to(device, non_blocking=True)
        data.molecular_ion_mz = torch.from_numpy(self.mion[local_indices].astype(np.int64)).to(device, non_blocking=True)
        return data, self.sid[local_indices]


def build_store_parallel(label: str, indices: np.ndarray, smiles_arr: np.ndarray, n_workers: int = 8) -> CompactGraphStore:
    t0 = time.time()
    n = len(indices)
    chunk_size = 5000
    chunks = [
        (indices[i : i + chunk_size].tolist(), [str(smiles_arr[j]) for j in indices[i : i + chunk_size]])
        for i in range(0, n, chunk_size)
    ]
    xs, eis, eas, gfs, mions, sids, nns, nes = [], [], [], [], [], [], [], []
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_extract_graph_chunk_numpy, chunks):
            done += 1
            if res is not None:
                xs.append(res[0]); eis.append(res[1]); eas.append(res[2]); gfs.append(res[3])
                mions.append(res[4]); sids.append(res[5]); nns.append(res[6]); nes.append(res[7])
            if done % 10 == 0 or done == len(chunks):
                print(f"  [{label}] {min(done*chunk_size, n):,}/{n:,} ({time.time()-t0:.1f}s)")
    store = CompactGraphStore(
        np.vstack(xs), np.hstack(eis), np.vstack(eas), np.vstack(gfs),
        np.concatenate(mions), np.concatenate(sids), np.concatenate(nns), np.concatenate(nes),
    )
    print(f"  [{label}] Built {len(store):,} graphs in {time.time() - t0:.1f}s")
    return store


@torch.no_grad()
def eval_store(model, store: CompactGraphStore, indptr, mz, intensity, device, batch_size=128) -> Dict[str, float]:
    model.eval()
    cos_s = t5_s = t10_s = t20_s = 0.0
    n = len(store)
    all_idx = np.arange(n, dtype=np.int64)
    for s in range(0, n, batch_size):
        b_idx = all_idx[s : s + batch_size]
        batch, sids = store.make_batch(b_idx, device)
        yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, sids)).to(device)
        pred, _, _, _ = model(batch)
        c, r5, r10, r20 = compute_metrics_batch(pred, yt)
        cos_s += c; t5_s += r5; t10_s += r10; t20_s += r20
    return {"cosine": cos_s / n, "top5": t5_s / n, "top10": t10_s / n, "top20": t20_s / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tag", default="ep12")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    spec_dir = Path(r"D:\NExtIMS_scale\cache_full")
    out_dir = Path(r"D:\NExtIMS_scale\exp_fwd_simple_gine")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Ultra-Simple GINE (8L H=384 + Fixed NL 0.30 + Pure FP32 + SWA) vs EXP-V022/r04 @ Epoch {args.epochs} ===")
    meta = pd.read_parquet(spec_dir / "meta.parquet")
    splits = np.load(cfp_dir / "v022_splits.npy")
    spec = np.load(spec_dir / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles = meta["smiles"].values

    tr_idx = np.where(splits == "train")[0]
    va_idx = np.where(splits == "validation")[0]
    te_idx = np.where(splits == "test")[0]

    rng = np.random.default_rng(42)
    _ = np.sort(rng.choice(va_idx, size=3000, replace=False))
    te_sub5k = np.sort(rng.choice(te_idx, size=5000, replace=False))

    print(f"[1/3] Building compact NumPy graph stores with {args.workers} workers...")
    tr_store = build_store_parallel("Train", tr_idx, smiles, n_workers=args.workers)
    va_store = build_store_parallel("Val", va_idx, smiles, n_workers=args.workers)
    te_store = build_store_parallel("Test5k", te_sub5k, smiles, n_workers=args.workers)

    torch.manual_seed(42)
    model = ModularForwardGNN(
        backbone="gine",
        hidden_dim=384,
        num_layers=8,
        num_heads=8,
        nl_mode="fixed",
        use_act=False,
        dropout=0.12,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    n_tr = len(tr_store)
    steps_per_ep = (n_tr + args.batch_size - 1) // args.batch_size
    print(f"\n[2/3] Training Simple GINE ({n_params:.2f}M params, N_tr={n_tr:,}, bs={args.batch_size}, pure FP32, {args.epochs} ep)...")

    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1.0e-3, epochs=args.epochs, steps_per_epoch=steps_per_ep, pct_start=0.1
    )

    history = []
    best_val_cos = -1.0
    best_state = None
    swa_states = []
    t_train_start = time.time()
    rng_tr = np.random.default_rng(42)

    for ep in range(1, args.epochs + 1):
        torch.cuda.synchronize()
        t_ep = time.time()
        model.train()
        perm = rng_tr.permutation(n_tr)
        tr_cos_sum = 0.0

        for step_i, s in enumerate(range(0, n_tr, args.batch_size), 1):
            b_idx = perm[s : s + args.batch_size]
            batch, sids = tr_store.make_batch(b_idx, device)
            yt = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, sids)).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            pred, _, nl_raw, _ = model(batch)
            cos_main = F.cosine_similarity(pred, yt, dim=-1).mean()
            nl_tgt = build_neutral_loss_target(yt, batch.molecular_ion_mz.view(-1))
            cos_nl = F.cosine_similarity(nl_raw, nl_tgt, dim=-1).mean()
            loss = (1.0 - cos_main) + 0.05 * (1.0 - cos_nl)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tr_cos_sum += float(cos_main.item()) * len(b_idx)
            if step_i % 500 == 0:
                print(
                    f"    [Ep {ep:2d} step {step_i:4d}/{steps_per_ep}] "
                    f"running_tr_cos={tr_cos_sum / (s + len(b_idx)):.4f} | {time.time() - t_ep:.0f}s",
                    flush=True,
                )

        torch.cuda.synchronize()
        ep_sec = time.time() - t_ep
        val_m = eval_store(model, va_store, indptr, mz, intensity, device)
        history.append({"epoch": ep, "sec": round(ep_sec, 1), "tr_cos": tr_cos_sum / n_tr, **val_m})

        mark = ""
        if val_m["cosine"] > best_val_cos:
            best_val_cos = val_m["cosine"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, out_dir / "simple_gine_best.pt")
            mark = "*"
        if ep >= args.epochs - 2:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

        print(
            f"  Ep {ep:2d}/{args.epochs} | tr_cos={tr_cos_sum/n_tr:.4f} | "
            f"val_cos={val_m['cosine']:.5f} | top5={val_m['top5']:.4f} | top10={val_m['top10']:.4f} | "
            f"top20={val_m['top20']:.4f} | {ep_sec:.1f}s {mark}"
        )

    total_train_sec = time.time() - t_train_start

    swa_state = {}
    for k in swa_states[0]:
        if swa_states[0][k].is_floating_point():
            swa_state[k] = sum(st[k] for st in swa_states) / len(swa_states)
        else:
            swa_state[k] = swa_states[-1][k]

    model.load_state_dict(swa_state)
    swa_val = eval_store(model, va_store, indptr, mz, intensity, device)
    swa_test5k = eval_store(model, te_store, indptr, mz, intensity, device)

    model.load_state_dict(best_state)
    best_test5k = eval_store(model, te_store, indptr, mz, intensity, device)

    use_swa = swa_val["cosine"] >= best_val_cos
    torch.save(swa_state if use_swa else best_state, out_dir / f"simple_gine_{args.tag}.pt")

    print(f"\n=== [3/3] Head-to-Head Summary @ Epoch {args.epochs} (Exact Same EXP-V022 Split) ===")
    print(f"  EXP-V022/r04 (14L GATv2 51.96M, ACT4+SAM, ~36h)  | Val Cos=0.80692 | Test5k Cos=0.79339 | Top10=0.5792 | Top20=0.5879")
    print(f"  Simple GINE  (8L GINE   {n_params:4.2f}M, Best Ep, {total_train_sec/60:.1f}m) | Val Cos={best_val_cos:.5f} | Test5k Cos={best_test5k['cosine']:.5f} | Top10={best_test5k['top10']:.4f} | Top20={best_test5k['top20']:.4f}")
    print(f"  Simple GINE  (8L GINE   {n_params:4.2f}M, SWA-3ep, {total_train_sec/60:.1f}m) | Val Cos={swa_val['cosine']:.5f} | Test5k Cos={swa_test5k['cosine']:.5f} | Top10={swa_test5k['top10']:.4f} | Top20={swa_test5k['top20']:.4f}")

    summary = {
        "params_m": round(n_params, 2),
        "epochs": args.epochs,
        "total_train_sec": round(total_train_sec, 1),
        "avg_sec_per_ep": round(float(np.mean([h["sec"] for h in history])), 1),
        "best_val_cos": best_val_cos,
        "best_test5k": best_test5k,
        "swa3_val": swa_val,
        "swa3_test5k": swa_test5k,
        "history": history,
    }
    out_json = Path(f"results/inverse_ms/simple_gine_{args.tag}_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t_start:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
