r"""
Step D-3 Plan A-2: Local GTX 1650 Ti (4 GB VRAM, Windows) Pure-Physics ~320k Capacity + Depth-Separated Kinetics:
  ZERO residuals, ZERO free DAG-MP, ZERO blends, ZERO Colab CU!
  Key Physical Upgrades over `full_50k_a0` (`57/400`, `118k` params):
    1. Targeted Capacity Expansion (`~315k` params):
         - `diff_proj` (`global_emb` branch) KEPT at `448->64, Dropout(0.35)` (prevents scaffold memorization!)
         - ONLY reaction-center 2-hop (`rc_proj: 448->128`) x physical descriptors (`31-dim`) interaction MLPs
           expanded (`223 -> 256 -> 128 -> 1`, LayerNorm + SiLU + Dropout 0.20).
    2. Depth-Separated `de_shift` & Wall-Free Clock (NO hard walls!):
         - Independent `de_shift_d0` (Depth 0->1, `[-0.4, 0.6]`) vs `de_shift_d12` (Depth 1->2/3, `[-0.6, 0.6]`)
           with gentle 0-centered L2 prior (`5e-3`) -> directly fixes A-1's 3x Depth 1->2 bias!
         - `a_wr_harmZPE` expanded to `[0.01, 0.35]` (unpegs `0.25` ceiling!)
         - Soft Gaussian prior on `log_a` (`5e-3` around `[11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2]`)
           without hard walls -> stops `log_a = 8.35` drift while preserving loose > tight ordering!
    3. Depth 1->2 Overcooling Diagnostic:
         - Logs `d1_mean_residual_E_eV` (mean residual internal energy of Depth-1 ions entering Depth 1->2) + `gamma_ker`!
    4. GTX 1650 Ti (4 GB VRAM) + Windows Engineering:
         - Pure FP32 (NO AMP -> zero RRKM exp/log underflow/NaN)
         - `batch_size=32 x grad_accum=2` (`pairs_per_batch=4` per microbatch -> exact effective 64 mols / 8 pairs,
           pairs never split across microbatches, proper remainder step flush)
         - `torch.cuda.empty_cache()` between shards + every-epoch `last_resume.pt` checkpoint (`--resume`)!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_productgraph_cascade_v3 as v3
import stepc3_diag_and_ab as s3
import colab_stepd2_train_standalone_qet as d2

RING_CLASS_LO = [0.02, 0.10, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.50, 1.20, 1.80, 2.50, 1.80]
RING_CLASS_INIT = [0.10, 0.45, 0.80, 1.50, 0.85]


class StepD3A2PurePhysics320k(nn.Module):
    """
    Pure-Physics Standalone Master Equation (~315k params, ZERO residuals, ZERO free DAG-MP):
      - Expanded 2-hop reaction-center x physical-descriptor interaction (`rc_proj: 448->128`, MLP `223->256->128->1`)
      - Global context branch KEPT compact (`diff_proj: 448->64, Dropout 0.35`) to prevent scaffold memorization
      - Depth-separated `de_shift_d0` (D0->1) vs `de_shift_d12` (D1->2/3), wall-free `a_wr` in `[0.01, 0.35]`
      - Soft Gaussian `log_a` prior (`5e-3`) preventing clock collapse without hard walls!
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448, loga_prior_w: float = 1e-3):
        super().__init__()
        self.n_grid = n_grid
        self.half_dim = rc_dim // 2
        self.loga_prior_w = float(loga_prior_w)
        self.register_buffer("u_grid", torch.linspace(0.02, 1.0, n_grid))
        self.du_grid = (1.0 - 0.02) / (n_grid - 1)
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor(RING_CLASS_LO, dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor(RING_CLASS_HI, dtype=torch.float32))
        self.register_buffer("log_a_prior", torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)
        self.log_a = nn.Parameter(torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(-0.5))
        # Wall-free a_wr in [0.01, 0.35], init ~0.12
        self.raw_a_wr = nn.Parameter(torch.tensor(-0.7))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-1.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        self.raw_iso_pen_3 = nn.Parameter(torch.tensor([0.3, -0.8, -0.4], dtype=torch.float32))
        self.raw_strain_34 = nn.Parameter(torch.tensor(-0.5))

        # Depth-separated de_shift: D0->1 (OE+• primary) vs D1->2/3 (EE+ secondary/tertiary)!
        self.de_shift_d0 = nn.Parameter(torch.tensor(0.05))
        self.de_shift_d12 = nn.Parameter(torch.tensor(0.00))

        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.5))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.5))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        self.raw_w_low = nn.Parameter(torch.tensor(-1.5))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.2))

        # Expanded 2-hop reaction-center branch (448->128) + Compact global_emb branch (448->64, Dropout 0.35)
        self.rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 128), nn.SiLU(), nn.Dropout(0.20))
        self.diff_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 64), nn.SiLU(), nn.Dropout(0.35))
        in_ts = 31 + 128 + 64  # 223-dim

        self.ts_eint_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 256), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1),
        )
        self.ts_ent_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 256), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1),
        )
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)

        c0 = F.softplus(self.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        mu_e = torch.minimum((c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5), 0.60 * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.5 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        w_low = (0.45 * torch.sigmoid(self.raw_w_low) * sz_atten).clamp(0.0, 0.50).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
        pen_table = torch.cat([
            torch.zeros(1, device=device, dtype=torch.float32),
            F.softplus(self.raw_iso_pen_3).clamp(0.0, 2.0),
        ], dim=0)
        strain_34 = F.softplus(self.raw_strain_34).clamp(0.0, 1.2)
        is_br34 = ((bt["d0_br"] >= 2.5) & (bt["d0_br"] <= 4.5)).float()
        d0_de_eff = bt["d0_de"] + pen_table[bt["d0_subt"].clamp(0, 3)] - strain_34 * is_br34
        logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
        logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
        w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
        pop_d0 = w_d0 * p_e.unsqueeze(1)
        valid_d0 = bt["d0_mask"] > 0.5
        pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

        alpha = 0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.01 + 0.34 * torch.sigmoid(self.raw_a_wr)  # [0.01, 0.35] wall-free!
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof = self.log_k_tof_fixed

        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]
        d1_mean_e_ev = 0.0

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            dof_frac = eb["dof_frac"]
            src_ez = bt["e_z_harm"][src]
            src_seff = bt["s_eff_harm"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]

            # Record mean residual internal energy of Depth-1 ions entering Depth 1->2!
            if return_d1_diag and d_lv == 1:
                with torch.no_grad():
                    w_pop = pop[src]
                    tot_w = w_pop.sum().clamp(min=1e-8)
                    d1_mean_e_ev = float((w_pop * eg_e).sum().item() / tot_w.item())

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
            fts = torch.cat([eb["floc_d1"], self.rc_proj(rc), self.diff_proj(h_diff_pair)], dim=-1)

            lo, hi = self.rc_lo[rcls], self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid)).clamp(min=0.05)

            ln_g_dec = eb["floc_d1"][:, 23] / math.log(10.0)
            log_a_e = self.log_a[pidx] + ln_g_dec + 1.8 * torch.tanh(z_ent)

            a_ez = (a_wr * src_ez).unsqueeze(1)
            excess = F.softplus((eg_e - ea.unsqueeze(1)) * 4.0) / 4.0
            thr_gate = torch.log10(torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.25).clamp(min=1e-6))
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - eg_e) + thr_gate
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg_e + a_ez + 1e-4))
            s_eff = alpha * (src_seff - 1.0).clamp(min=1.0).unsqueeze(1)
            logk = log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

            log_rel = (logk - k_tof).clamp(-12.0, 12.0)
            k_rel = torch.pow(10.0, log_rel)
            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)
            denom = 1.0 + k_tot_lin
            flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))

            has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
            survived = survived + pop * (1.0 / denom) * has_out
            pop = pop * (1.0 - has_out)

            rev_b = F.relu(ea - F.relu(de))
            e_avail = F.relu(eg_e - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
            e_new = dof_frac.unsqueeze(1) * e_avail
            u_new = (e_new / emax_e.unsqueeze(1)).clamp(0.02, 1.0 - 1e-5)
            pos = ((u_new - 0.02) / self.du_grid).clamp(0.0, float(G - 1) - 1e-5)
            g_lo = pos.long()
            g_hi = (g_lo + 1).clamp(max=G - 1)
            w_hi = pos - g_lo.float()
            w_lo = 1.0 - w_hi

            flat = pop.reshape(-1).clone()
            base = (dst.unsqueeze(1) * G).expand_as(g_lo)
            flat.index_add_(0, (base + g_lo).reshape(-1), (flux_e * w_lo).reshape(-1))
            flat.index_add_(0, (base + g_hi).reshape(-1), (flux_e * w_hi).reshape(-1))
            pop = flat.view(N_tot, G)

        final_node_int = (survived + pop).sum(dim=1)
        spec_flat = torch.zeros((B * 1000,), device=device, dtype=torch.float32)
        spec_flat.index_add_(0, bt["iso_flat"], final_node_int[bt["iso_n"]] * bt["iso_w"])
        spec = spec_flat.view(B, 1000)
        spec = spec / spec.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        # Soft Gaussian prior on log_a (default 1e-3 matching full_50k_a0, avoids alpha_rrkm wall!) + gentle 0-centered prior on depth de_shifts
        prior_loss = self.loga_prior_w * (self.log_a - self.log_a_prior).pow(2).mean() + 5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2))
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev
        return spec, z_reg, prior_loss

    @torch.no_grad()
    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0).item())
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.35).item())
        gsz = float((0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)).item())
        pens = F.softplus(self.raw_iso_pen_3).clamp(0.0, 2.0).detach().cpu().numpy()
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "w_low_base": round(float((0.45 * torch.sigmoid(self.raw_w_low)).item()), 3),
            "alpha_rrkm": round(float((0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)).item()), 3),
            "a_wr_harmZPE": round(float((0.01 + 0.34 * torch.sigmoid(self.raw_a_wr)).item()), 4),
            "iso_pen_hshift_roXC_roCC": [round(float(x), 3) for x in pens],
            "strain_34_relief_eV": round(float(F.softplus(self.raw_strain_34).clamp(0.0, 1.2).item()), 3),
            "gamma_ker": round(float((0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)).item()), 3),
            "de_shift_d0_eV": round(float(self.de_shift_d0.clamp(-0.4, 0.6).item()), 3),
            "de_shift_d12_eV": round(float(self.de_shift_d12.clamp(-0.6, 0.6).item()), 3),
            "log_a_1b_vs_hshift": [round(float(self.log_a[1].item()), 2), round(float(self.log_a[2].item()), 2), round(float(self.log_a[3].item()), 2)],
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=r"D:\NExtIMS_scale\stepd2_v2_out")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\stepd3_a2_out")
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--micro-batch", type=int, default=32, help="32 fits <1.8 GB on GTX 1650 Ti (4 GB VRAM)")
    ap.add_argument("--accum-steps", type=int, default=2, help="2 -> exact effective batch_size=64")
    ap.add_argument("--pairs-per-micro", type=int, default=4, help="4 x 2 = exact 8 pairs per optimizer step")
    ap.add_argument("--iso-weight", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--loga-prior-w", type=float, default=1e-3)
    ap.add_argument("--tag", type=str, default="a2b_270k_depthshift_loga1e3_50k")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    train_shard_dir = data_dir / "train_shards_v2"
    eval_shard_dir = data_dir / "eval_shards_v2"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    print(f"=== [Step D-3 Plan A-2 Local Pure-Physics ~320k ({args.tag}) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})] ===", flush=True)
    print(f"  Config: pure FP32 | micro_batch={args.micro_batch} x accum={args.accum_steps} (eff={args.micro_batch*args.accum_steps}) | pairs/micro={args.pairs_per_micro}", flush=True)

    # 1. Load Eval Shards
    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(eval_shard_dir.glob("shard_*_topo.pkl")):
        recs, meta = d2.load_shard_pair(tf, v3)
        for r in recs:
            sp = r["_split"]
            if sp == "val300": va_recs.append(r)
            elif sp == "bench50": be_recs.append(r)
            elif sp == "ref_d8": d8_rec = r
            elif sp == "du400":
                du_uid_recs[r["id"]] = r
                uid_masses[r["id"]], uid_m0[r["id"]] = meta[r["id"]]
        gc.collect()
    uids_ordered = sorted(du_uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    pack = pickle.load(open(args.eval_pack, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    print(f"  Loaded Eval: Val300={len(va_recs)} Blind50={len(be_recs)} DU400_cands={len(uids_ordered)}", flush=True)

    # 2. Index Train Shards & Build Cross-Shard Pair Ring Buffer + Train Scaffold Counts
    train_shard_files = sorted(train_shard_dir.glob("shard_*_topo.pkl"))[: args.max_train_shards]
    assert len(train_shard_files) > 0, f"No train shards found in {train_shard_dir}"

    train_scaf_cnt = Counter()
    s0_recs, _ = d2.load_shard_pair(train_shard_files[0], v3)
    p_bkt0 = defaultdict(list)
    for r in s0_recs:
        if r["pair_id"] >= 0:
            p_bkt0[r["pair_id"]].append(r)
    comp0 = sorted(pid for pid, lst in p_bkt0.items() if len(lst) == 2)
    val_pids = set(int(p) for p in np.random.default_rng(2087).permutation(comp0)[:150])
    val_pair_flat = [r for pid in sorted(val_pids) for r in p_bkt0[pid]]
    del s0_recs, p_bkt0; gc.collect()

    global_pair_map = defaultdict(list)
    train500_recs = []
    for tf in train_shard_files:
        recs, _ = d2.load_shard_pair(tf, v3)
        for r in recs:
            train_scaf_cnt[r["_scaf"]] += 1
            pid = r["pair_id"]
            if pid in val_pids:
                continue
            if pid >= 0:
                global_pair_map[pid].append(r)
            elif len(train500_recs) < 500:
                train500_recs.append(r)
        del recs
    gc.collect()
    global_pairs = [tuple(v) for v in global_pair_map.values() if len(v) == 2]
    print(f"  Train Shards={len(train_shard_files)} | Scaffolds={len(train_scaf_cnt):,} | Global Train Pairs={len(global_pairs):,} (val_pairs={len(val_pids)}, 0 overlap)", flush=True)

    # 3. Init Model, Optimizer, Scheduler (+ Resume Support)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    mdl = StepD3A2PurePhysics320k(n_grid=32, rc_dim=448, loga_prior_w=args.loga_prior_w).to(device)
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"  Model Params: {n_params:,} (rc_proj=128, diff_proj=64[Drop 0.35], MLP 223->256->128->1)", flush=True)

    opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=4e-4)

    start_ep = 1
    best_val, best_sd = -1.0, None
    resume_p = out_dir / f"last_resume_{args.tag}.pt"
    if args.resume and resume_p.exists():
        ck = torch.load(resume_p, map_location=device, weights_only=False)
        mdl.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = int(ck["epoch"]) + 1
        best_val = float(ck["best_val"])
        best_sd = ck["best_sd"]
        print(f"  [RESUMED] Loaded {resume_p} -> continuing from Ep {start_ep}/{args.epochs} (best_val={best_val:.4f})", flush=True)

    @torch.no_grad()
    def eval_val_bench() -> dict:
        mdl.eval()
        # Chunked eval (batch 64) to stay well under 4 GB VRAM on GTX 1650 Ti!
        def _pred_recs(recs_l, want_d1=False):
            ps_l, d1_es = [], []
            for st in range(0, len(recs_l), 64):
                bt = d2.collate_super_dag_v2(recs_l[st : st + 64], device)
                if want_d1:
                    pr, _, _, d1e = mdl.forward_super_dag(bt, return_d1_diag=True)
                    if d1e > 0: d1_es.append(d1e)
                else:
                    pr = mdl.forward_super_dag(bt)[0]
                ps_l.append(pr.cpu())
            return torch.cat(ps_l, dim=0), (float(np.mean(d1_es)) if d1_es else 0.0)

        vp, d1_e_val = _pred_recs(va_recs, want_d1=True)
        v_obs = torch.from_numpy(np.stack([r["obs"] for r in va_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        vr = s3.batch_rawcos(vp, v_obs).numpy()
        vw = s3.batch_wcos(vp, v_obs, mz_cpu).numpy()
        vbp = int((vp.argmax(dim=1) == v_obs.argmax(dim=1)).sum().item())

        bp, _ = _pred_recs(be_recs)
        b_obs = torch.from_numpy(np.stack([r["obs"] for r in be_recs], axis=0))
        br = s3.batch_rawcos(bp, b_obs).numpy()
        bw = s3.batch_wcos(bp, b_obs, mz_cpu).numpy()
        bbp = int((bp.argmax(dim=1) == b_obs.argmax(dim=1)).sum().item())
        bp_np = bp.numpy() * 100.0
        s8 = _pred_recs([d8_rec])[0][0].numpy() * 100.0

        pp, _ = _pred_recs(val_pair_flat)
        p_obs = torch.from_numpy(np.stack([r["obs"] for r in val_pair_flat], axis=0))
        pA, pB = pp[0::2], pp[1::2]
        oA, oB = p_obs[0::2], p_obs[1::2]
        m_v = 0.5 * ((0.5 * (s3.batch_rawcos(pA, oA) + s3.batch_wcos(pA, oA, mz_cpu)) - 0.5 * (s3.batch_rawcos(pA, oB) + s3.batch_wcos(pA, oB, mz_cpu))) +
                     (0.5 * (s3.batch_rawcos(pB, oB) + s3.batch_wcos(pB, oB, mz_cpu)) - 0.5 * (s3.batch_rawcos(pB, oA) + s3.batch_wcos(pB, oA, mz_cpu))))

        d9_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_d9_THCO")
        hh_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_HHCH")
        p9, ph = bp_np[d9_i], bp_np[hh_i]
        d9_rat = round(float(p9[296] / max(p9[313], 1e-6)), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        return {
            "unseen300_raw": round(float(vr.mean()), 4), "unseen300_wcos": round(float(vw.mean()), 4), "unseen300_bp": vbp,
            "blind50_raw": round(float(br.mean()), 4), "blind50_med_raw": round(float(np.median(br)), 4),
            "blind50_wcos": round(float(bw.mean()), 4), "blind50_bp": bbp,
            "val150_pair_acc_pct": round(float((m_v > 0).float().mean().item()) * 100.0, 2),
            "d1_mean_residual_E_eV": round(d1_e_val, 3),
            "real_d9_raw": round(float(br[d9_i]), 4), "real_d9_p356": round(float(p9[355]), 1),
            "real_d9_p297": round(float(p9[296]), 1), "real_d9_p314": round(float(p9[313]), 1),
            "d9_d8_contrast": round(d9_rat / max(d8_rat, 1e-6), 2),
            "real_hhch_raw": round(float(br[hh_i]), 4), "real_hhch_wcos": round(float(bw[hh_i]), 4),
            "real_hhch_p330": round(float(ph[329]), 1), "real_hhch_p315": round(float(ph[314]), 1),
            "real_hhch_p287": round(float(ph[286]), 1), "real_hhch_p260": round(float(ph[259]), 1),
            "real_hhch_p193": round(float(ph[192]), 1),
        }

    # 4. Training Loop (Pure FP32, micro_batch=32 x accum=2, exact pair alignment, per-epoch resume!)
    rng_ep = random.Random(args.seed)
    np_m = min(args.pairs_per_micro, len(global_pairs))
    n_s_m = args.micro_batch - 2 * np_m
    t_tr = time.time()

    for ep in range(start_ep, args.epochs + 1):
        t_ep = time.time()
        mdl.train()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        rng_ep.shuffle(global_pairs)
        s_ord = list(range(len(train_shard_files)))
        rng_ep.shuffle(s_ord)
        p_ptr = 0
        acc_m, acc_i, n_micro, accum_cnt = 0.0, 0.0, 0, 0
        opt.zero_grad()

        for s_idx in s_ord:
            raw_r, _ = d2.load_shard_pair(train_shard_files[s_idx], v3)
            s_singles = [r for r in raw_r if r["pair_id"] < 0]
            if not s_singles:
                del raw_r, s_singles; gc.collect()
                continue
            rng_ep.shuffle(s_singles)
            s_ptr = 0
            n_b = max(1, len(s_singles) // max(1, n_s_m))
            for _ in range(n_b):
                batch_recs = []
                for _ in range(np_m):
                    pa, pb = global_pairs[p_ptr % len(global_pairs)]
                    batch_recs.extend([pa, pb]); p_ptr += 1
                for _ in range(n_s_m):
                    batch_recs.append(s_singles[s_ptr % len(s_singles)]); s_ptr += 1

                bt = d2.collate_super_dag_v2(batch_recs, device)
                pr, zr, l_prior = mdl.forward_super_dag(bt)
                l_main = 0.50 * (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 0.50 * (1.0 - s3.batch_rawcos(pr, bt["obs"])).mean()

                P_a, P_b = pr[0 : 2 * np_m : 2], pr[1 : 2 * np_m : 2]
                O_a, O_b = bt["obs"][0 : 2 * np_m : 2], bt["obs"][1 : 2 * np_m : 2]
                p_an = (P_a.clamp_min(0.0) / (P_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                p_bn = (P_b.clamp_min(0.0) / (P_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                o_an = (O_a.clamp_min(0.0) / (O_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                o_bn = (O_b.clamp_min(0.0) / (O_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                dp, do = p_an - p_bn, o_an - o_bn
                w_d = (do.abs() + 1e-8).pow(0.5) * (mz_t[None, :] >= 29.0).float()
                w_d = w_d / (w_d.sum(dim=-1, keepdim=True) + 1e-8)
                l_dl1 = (w_d * F.smooth_l1_loss(dp, do, beta=0.05, reduction="none")).sum(dim=-1).mean()
                l_mar = 0.5 * (
                    F.relu(0.10 - (s3.batch_wcos(P_a, O_a, mz_t) - s3.batch_wcos(P_a, O_b, mz_t))).mean() +
                    F.relu(0.10 - (s3.batch_wcos(P_b, O_b, mz_t) - s3.batch_wcos(P_b, O_a, mz_t))).mean()
                )
                l_iso = 0.45 * l_dl1 + 0.55 * l_mar

                loss = (l_main + args.iso_weight * l_iso + 1e-3 * zr + l_prior) / float(args.accum_steps)
                if not torch.isfinite(loss):
                    opt.zero_grad(); accum_cnt = 0
                    continue
                loss.backward()
                accum_cnt += 1
                if accum_cnt >= args.accum_steps:
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step(); opt.zero_grad(); accum_cnt = 0
                acc_m += float(l_main.item()); acc_i += float(l_iso.item()); n_micro += 1
            del raw_r, s_singles; gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Flush remainder microbatch cleanly!
        if accum_cnt > 0:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step(); opt.zero_grad()
        sched.step()

        ep_sec = time.time() - t_ep
        vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
        ps_ep = mdl.get_summary()

        if ep == 1 or ep % 2 == 0 or ep == args.epochs:
            b10 = eval_val_bench()
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                torch.save(best_sd, out_dir / f"StepD3_A2_{args.tag}_best.pt")
            eta_min = ep_sec * (args.epochs - ep) / 60.0
            print(f"  [A2-320k] Ep {ep:02d}/{args.epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB, ETA={eta_min:.0f}m) | main={acc_m/max(1,n_micro):.4f} | Val300={b10['unseen300_raw']:.4f} (WCos {b10['unseen300_wcos']:.4f}, BP {b10['unseen300_bp']}) Blind50={b10['blind50_raw']:.4f} (WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | dE_d0={ps_ep['de_shift_d0_eV']} dE_d12={ps_ep['de_shift_d12_eV']} logA={ps_ep['log_a_1b_vs_hshift']} aWR={ps_ep['a_wr_harmZPE']} d1E={b10['d1_mean_residual_E_eV']}eV", flush=True)
        else:
            print(f"  [A2-320k] Ep {ep:02d}/{args.epochs} ({ep_sec:.0f}s, VRAM={vram_gb:.2f}GB) | main={acc_m/max(1,n_micro):.4f} | dE_d0={ps_ep['de_shift_d0_eV']} dE_d12={ps_ep['de_shift_d12_eV']} logA={ps_ep['log_a_1b_vs_hshift']}", flush=True)

        # Save atomic resume checkpoint every epoch!
        tmp_r = out_dir / f"last_resume_{args.tag}.pt.tmp"
        torch.save({
            "epoch": ep, "model": mdl.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "best_val": best_val, "best_sd": best_sd,
        }, tmp_r)
        tmp_r.replace(resume_p)

    # 5. Final Full Standalone Evaluation (DU400 + Rare Slices + Train500 Gap)
    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mdl.eval()
    b_fin = eval_val_bench()

    p_du = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = d2.collate_super_dag_v2([du_uid_recs[u] for u in cu], device)
            p_du[st : st + len(cu)] = mdl.forward_super_dag(bt)[0].cpu().numpy()

    z0 = np.zeros(1, dtype=np.float32)
    du_all = s3.eval_du400_all_metrics(p_du, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=True)
    du_standalone = {
        "wcos_top1": du_all["m1_du400_wcos_top1"], "wcos_top1_pct": du_all["m1_du400_wcos_top1_pct"],
        "wcos_top3": du_all["m1_du400_wcos_top3"], "wcos_top5": du_all["m1_du400_wcos_top5"],
        "var_wcos_top1": du_all["m2_var_wcos_top1"], "var_wcos_top1_pct": du_all["m2_var_wcos_top1_pct"],
        "dispersion": du_all["m4_dispersion"], "loss_counts": du_all["loss_counts"],
        "qet_wins_where_dual_missed": du_all["m6_orthogonality"]["qet_wins_dual_miss"],
        "real2_standalone": [{"name": x["name"], "rank_wcos": x["rank_wcos"], "rank_var_wcos": x["rank_var_wcos"]} for x in du_all["real2"]],
        "diff_formula_diag": du_all.get("diff_formula_diag", {}),
    }

    # Rare Slices & Train500 Gap (chunked for 4 GB VRAM)
    @torch.no_grad()
    def _eval_slices(recs_l):
        ps_l = []
        for st in range(0, len(recs_l), 64):
            bt = d2.collate_super_dag_v2(recs_l[st : st + 64], device)
            ps_l.append(mdl.forward_super_dag(bt)[0].cpu())
        pr = torch.cat(ps_l, dim=0)
        obs = torch.from_numpy(np.stack([r["obs"] for r in recs_l], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        rc_np = s3.batch_rawcos(pr, obs).numpy()
        wc_np = s3.batch_wcos(pr, obs, mz_cpu).numpy()
        bp_np = (pr.argmax(dim=1) == obs.argmax(dim=1)).numpy().astype(np.float32)
        buckets = defaultdict(list)
        for i, r in enumerate(recs_l):
            c = train_scaf_cnt.get(r["_scaf"], 0)
            fb = "freq_0x_unseen" if c == 0 else ("freq_1_5x" if c <= 5 else ("freq_6_20x" if c <= 20 else "freq_21p_x"))
            buckets[fb].append(i)
            for sl in r["_slices"]:
                buckets[f"slice_{sl}"].append(i)
        return {bk: {"n": len(idxs), "raw": round(float(rc_np[idxs].mean()), 4), "wcos": round(float(wc_np[idxs].mean()), 4), "bp_pct": round(100.0 * float(bp_np[idxs].mean()), 1)} for bk, idxs in sorted(buckets.items())}

    rare_slices = {"unseen300": _eval_slices(va_recs), "blind50": _eval_slices(be_recs)}
    with torch.no_grad():
        tr_ps = [mdl.forward_super_dag(d2.collate_super_dag_v2(train500_recs[st : st + 64], device))[0].cpu() for st in range(0, len(train500_recs), 64)]
        tr_pr = torch.cat(tr_ps, dim=0)
        tr_obs = torch.from_numpy(np.stack([r["obs"] for r in train500_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        train500_stat = {
            "n": len(train500_recs),
            "raw": round(float(s3.batch_rawcos(tr_pr, tr_obs).mean().item()), 4),
            "wcos": round(float(s3.batch_wcos(tr_pr, tr_obs, mz_cpu).mean().item()), 4),
            "bp_pct": round(100.0 * float((tr_pr.argmax(dim=1) == tr_obs.argmax(dim=1)).float().mean().item()), 1),
        }

    ps_fin = mdl.get_summary()
    print(f"\n=== [STEP D-3 PLAN A-2 FINAL ({args.tag}, {(time.time()-t0)/60:.1f} min)] ===", flush=True)
    print(f"  DU400 Standalone : Top-1={du_standalone['wcos_top1']}/400 ({du_standalone['wcos_top1_pct']}%) | Top3={du_standalone['wcos_top3']} Top5={du_standalone['wcos_top5']} | VarWCos={du_standalone['var_wcos_top1']} | QET_only={du_standalone['qet_wins_where_dual_missed']}", flush=True)
    print(f"  Val300 / Blind50 : Val300={b_fin['unseen300_raw']:.4f} (WCos {b_fin['unseen300_wcos']:.4f}, BP {b_fin['unseen300_bp']}/300) | Blind50={b_fin['blind50_raw']:.4f} (WCos {b_fin['blind50_wcos']:.4f}, BP {b_fin['blind50_bp']}/50) | d1E={b_fin['d1_mean_residual_E_eV']}eV", flush=True)
    print(f"  Real2 Standalone : {du_standalone['real2_standalone']} | d9 p297={b_fin['real_d9_p297']} d9/d8={b_fin['d9_d8_contrast']}x | HHCH WCos={b_fin['real_hhch_wcos']}", flush=True)
    print(f"  Physics Summary  : {ps_fin}", flush=True)

    rep = {
        "tag": args.tag, "n_params": n_params, "train500_stat": train500_stat,
        "final_physics": ps_fin, "bench": b_fin, "rare_slices": rare_slices,
        "du400_standalone": du_standalone, "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"stepd3_a2_{args.tag}_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    with open(out_dir / f"stepd3_a2_{args.tag}_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"=== Saved {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
