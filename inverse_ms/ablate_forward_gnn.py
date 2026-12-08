"""
Controlled Forward GNN Component Ablation on GTX 1650 Ti (Speed vs Accuracy).

Tests each architectural / training component one-by-one on the EXACT same leak-free
EXP-V022 split subset (Train=25,000 / Val=4,000, pre-built graphs in RAM so dataloader
overhead is zero and pure GPU speed + generalization accuracy are measured cleanly):

  A0: Clean Base GNN (8L GATv2Conv, H=384, 8h, Direct Head, AdamW, FP32, bs=64)
  A1: A0 + Fixed Neutral-Loss Head (fusion=0.30, aux=0.05)
  A2: A0 + Dynamic Per-m/z Neutral-Loss Gate + 1D-Conv Isotope Refiner
  A3: A1 + NExtIMS Stable ACT Recurrent Refinement (4 steps + ponder loss)
  A4: A1 + SAM (rho=0.02, 2x forward/backward)
  A5: A1 + EMA (no SAM, ~0 compute overhead)
  A6: A2 + EMA + FP16 AMP (bs=128)
  A7: GINEConv Backbone (8L GINEConv, H=384) + A2 + EMA + FP16 AMP (bs=128)
"""

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import RDLogger
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, GINEConv, global_add_pool, global_max_pool, global_mean_pool

from spectral_feedback_support.data import make_graph

from inverse_ms.nextims_ablation_60k import (
    StableACTRecurrentRefinementBlock,
    fuse_neutral_loss_prediction,
    neutral_loss_to_mz_spectrum,
)
from inverse_ms.train_forward_v085 import (
    build_neutral_loss_target,
    compute_metrics_batch,
    csr_to_dense_batch,
)

RDLogger.DisableLog("rdApp.*")


class ModularForwardGNN(nn.Module):
    """Clean, modular GNN for apples-to-apples component ablations."""

    def __init__(
        self,
        backbone: str = "gatv2",  # "gatv2" or "gine"
        hidden_dim: int = 384,
        num_layers: int = 8,
        num_heads: int = 8,
        nl_mode: str = "none",  # "none", "fixed", "dynamic"
        use_act: bool = False,
        act_steps: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.backbone = backbone
        self.nl_mode = nl_mode
        self.use_act = use_act
        self.dropout = dropout

        self.node_enc = nn.Linear(34, hidden_dim)
        self.edge_enc = nn.Linear(10, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if backbone == "gatv2":
                self.convs.append(
                    GATv2Conv(
                        hidden_dim,
                        hidden_dim // num_heads,
                        heads=num_heads,
                        edge_dim=hidden_dim,
                        dropout=dropout,
                        add_self_loops=True,
                    )
                )
            elif backbone == "gine":
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINEConv(mlp, edge_dim=hidden_dim, train_eps=True))
            else:
                raise ValueError(backbone)
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Mean + Add + Max pooling (3*H) + 17 graph features
        self.pool_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 17, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
        )
        head_dim = hidden_dim * 2

        if use_act:
            self.act_block = StableACTRecurrentRefinementBlock(head_dim, max_steps=act_steps, dropout=dropout)

        self.direct_head = nn.Linear(head_dim, 1000)
        if nl_mode in ("fixed", "dynamic"):
            self.nl_head = nn.Linear(head_dim, 1000)
        if nl_mode == "dynamic":
            self.gate_head = nn.Linear(head_dim, 1000)
            self.spec_conv = nn.Sequential(
                nn.Conv1d(2, 16, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(16, 1, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.spec_conv[-1].weight)
            nn.init.zeros_(self.spec_conv[-1].bias)

    def forward(self, batch):
        x = F.gelu(self.node_enc(batch.x))
        e = F.gelu(self.edge_enc(batch.edge_attr))

        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, batch.edge_index, edge_attr=e)
            x = norm(x + F.dropout(F.gelu(h), p=self.dropout, training=self.training))

        g = torch.cat(
            [
                global_mean_pool(x, batch.batch),
                global_add_pool(x, batch.batch),
                global_max_pool(x, batch.batch),
                batch.graph_features,
            ],
            dim=-1,
        )
        h = self.pool_proj(g)

        ponder = h.new_zeros(())
        if self.use_act:
            h, ponder, _ = self.act_block(h)

        mol_ion = batch.molecular_ion_mz.view(-1).long().clamp(1, 1000)
        direct = F.softplus(self.direct_head(h))
        nl_raw = None

        if self.nl_mode == "none":
            pred = direct
        elif self.nl_mode == "fixed":
            nl_raw = F.softplus(self.nl_head(h))
            pred = fuse_neutral_loss_prediction(direct, nl_raw, mol_ion, fusion_weight=0.30)
        elif self.nl_mode == "dynamic":
            nl_raw = F.softplus(self.nl_head(h))
            nl_mz = neutral_loss_to_mz_spectrum(nl_raw, mol_ion)
            gate = torch.sigmoid(self.gate_head(h))
            coarse = (1.0 - gate) * direct + gate * nl_mz
            delta = self.spec_conv(torch.stack([coarse, gate], dim=1)).squeeze(1)
            pred = F.relu(coarse + delta)

        mz_grid = torch.arange(1, 1001, device=pred.device).unsqueeze(0)
        mask = (mz_grid <= (mol_ion.unsqueeze(1) + 4)).to(pred.dtype)
        return pred * mask, direct * mask, nl_raw, ponder


def run_ablation_condition(
    name: str,
    cfg: Dict,
    train_graphs: List,
    val_graphs: List,
    device: torch.device,
    epochs: int = 10,
):
    torch.manual_seed(42)
    np.random.seed(42)
    bs = cfg["batch_size"]
    use_amp = cfg["amp"]
    use_sam = cfg["sam"]
    use_ema = cfg["ema"]

    model = ModularForwardGNN(
        backbone=cfg["backbone"],
        hidden_dim=384,
        num_layers=8,
        num_heads=8,
        nl_mode=cfg["nl_mode"],
        use_act=cfg["use_act"],
        act_steps=4,
        dropout=0.15,
    ).to(device)
    ema_model = copy.deepcopy(model).eval() if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    tr_loader = DataLoader(train_graphs, batch_size=bs, shuffle=True, num_workers=0)
    va_loader = DataLoader(val_graphs, batch_size=128, shuffle=False, num_workers=0)

    lr = cfg.get("lr", 8e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(tr_loader), pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def compute_loss(batch):
        pred, direct, nl_raw, ponder = model(batch)
        yt = batch.y
        cos_main = F.cosine_similarity(pred, yt, dim=-1).mean()
        loss = 1.0 - cos_main
        if nl_raw is not None:
            nl_tgt = build_neutral_loss_target(yt, batch.molecular_ion_mz.view(-1))
            loss = loss + 0.05 * (1.0 - F.cosine_similarity(nl_raw, nl_tgt, dim=-1).mean())
            if cfg["nl_mode"] == "dynamic":
                loss = loss + 0.05 * (1.0 - F.cosine_similarity(direct, yt, dim=-1).mean())
        if cfg["use_act"]:
            loss = loss + 0.001 * ponder
        return loss, cos_main

    ep_times = []
    best_val_cos = -1.0
    best_metrics = {}
    step = 0

    for ep in range(1, epochs + 1):
        torch.cuda.synchronize()
        t_ep = time.time()
        model.train()

        for batch in tr_loader:
            step += 1
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)

            if use_sam:
                # True SAM (2x forward/backward, FP32)
                loss1, _ = compute_loss(batch)
                loss1.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                # Perturb weights along gradient
                rho = 0.02
                grad_norm = torch.sqrt(
                    sum(p.grad.detach().pow(2).sum() for p in model.parameters() if p.grad is not None)
                ) + 1e-12
                e_ws = []
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            ew = p.grad * (rho / grad_norm)
                            p.add_(ew)
                            e_ws.append(ew)
                        else:
                            e_ws.append(None)
                opt.zero_grad(set_to_none=True)
                loss2, _ = compute_loss(batch)
                loss2.backward()
                with torch.no_grad():
                    for p, ew in zip(model.parameters(), e_ws):
                        if ew is not None:
                            p.sub_(ew)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss, _ = compute_loss(batch)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()

            sched.step()
            if ema_model is not None:
                decay = min(0.995, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(decay).add_(pm, alpha=1.0 - decay)

        torch.cuda.synchronize()
        ep_sec = time.time() - t_ep
        ep_times.append(ep_sec)

        # Eval
        eval_m = ema_model if ema_model is not None else model
        eval_m.eval()
        cos_s = t5_s = t10_s = t20_s = 0.0
        n_va = 0
        with torch.no_grad():
            for batch in va_loader:
                batch = batch.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred, _, _, _ = eval_m(batch)
                c, r5, r10, r20 = compute_metrics_batch(pred.float(), batch.y)
                bs_v = batch.y.size(0)
                cos_s += c; t5_s += r5; t10_s += r10; t20_s += r20; n_va += bs_v
        vc = cos_s / n_va
        if vc > best_val_cos:
            best_val_cos = vc
            best_metrics = {"val_cos": vc, "top5": t5_s / n_va, "top10": t10_s / n_va, "top20": t20_s / n_va, "best_ep": ep}

    avg_sec = float(np.mean(ep_times[1:])) if len(ep_times) > 1 else ep_times[0]
    est_full_min = (avg_sec * (205000.0 / len(train_graphs))) / 60.0
    print(
        f"  [{name:28s}] params={n_params:4.2f}M | sec/ep={avg_sec:5.1f}s (est 205k={est_full_min:4.1f}m) | "
        f"val_cos={best_metrics['val_cos']:.5f} | top10={best_metrics['top10']:.4f} | top20={best_metrics['top20']:.4f}"
    )
    del model, ema_model
    torch.cuda.empty_cache()
    return {
        "params_m": round(n_params, 2),
        "sec_per_ep_25k": round(avg_sec, 2),
        "est_min_per_ep_205k": round(est_full_min, 1),
        **best_metrics,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Forward GNN Component Ablation (Speed x Accuracy) on {device} ===")

    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    spec_dir = Path(r"D:\NExtIMS_scale\cache_full")
    meta = pd.read_parquet(spec_dir / "meta.parquet")
    splits = np.load(cfp_dir / "v022_splits.npy")
    spec = np.load(spec_dir / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles = meta["smiles"].values

    rng = np.random.default_rng(42)
    tr_pool = np.where(splits == "train")[0]
    va_pool = np.where(splits == "validation")[0]
    tr_idx = np.sort(rng.choice(tr_pool, size=25000, replace=False))
    va_idx = np.sort(rng.choice(va_pool, size=4000, replace=False))

    print(f"Pre-building {len(tr_idx):,} train + {len(va_idx):,} val graphs in RAM (zero dataloader overhead)...")
    t_g = time.time()

    def build_graph_list(indices):
        ys = csr_to_dense_batch(indptr, mz, intensity, indices)
        out = []
        for pos, gi in enumerate(indices):
            try:
                g = make_graph(str(smiles[gi]), sample_id=int(gi))
                g.y = torch.from_numpy(ys[pos : pos + 1])
                out.append(g)
            except Exception:
                pass
        return out

    train_graphs = build_graph_list(tr_idx)
    val_graphs = build_graph_list(va_idx)
    print(f"Built {len(train_graphs):,} train + {len(val_graphs):,} val graphs in {time.time() - t_g:.1f}s.\n")

    conditions = [
        ("A0_Base_GATv2_Clean",      dict(backbone="gatv2", nl_mode="none",    use_act=False, sam=False, ema=False, amp=False, batch_size=64,  lr=8e-4)),
        ("A1_Fixed_NL_0.30",         dict(backbone="gatv2", nl_mode="fixed",   use_act=False, sam=False, ema=False, amp=False, batch_size=64,  lr=8e-4)),
        ("A2_Dynamic_NL_Gate_Conv",  dict(backbone="gatv2", nl_mode="dynamic", use_act=False, sam=False, ema=False, amp=False, batch_size=64,  lr=8e-4)),
        ("A3_Fixed_NL_plus_ACT4",    dict(backbone="gatv2", nl_mode="fixed",   use_act=True,  sam=False, ema=False, amp=False, batch_size=64,  lr=8e-4)),
        ("A4_Fixed_NL_plus_SAM",     dict(backbone="gatv2", nl_mode="fixed",   use_act=False, sam=True,  ema=False, amp=False, batch_size=64,  lr=8e-4)),
        ("A5_Fixed_NL_plus_EMA",     dict(backbone="gatv2", nl_mode="fixed",   use_act=False, sam=False, ema=True,  amp=False, batch_size=64,  lr=8e-4)),
        ("A6_DynNL_EMA_AMP_bs128",   dict(backbone="gatv2", nl_mode="dynamic", use_act=False, sam=False, ema=True,  amp=True,  batch_size=128, lr=1.1e-3)),
        ("A7_GINE_DynNL_EMA_AMP",    dict(backbone="gine",  nl_mode="dynamic", use_act=False, sam=False, ema=True,  amp=True,  batch_size=128, lr=1.2e-3)),
    ]

    results = {}
    for cname, cfg in conditions:
        results[cname] = run_ablation_condition(cname, cfg, train_graphs, val_graphs, device, epochs=10)

    out_file = Path("results/inverse_ms/gnn_component_ablation.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll 8 GNN ablations finished in {time.time() - t0:.1f}s! Saved to {out_file}")


if __name__ == "__main__":
    main()
