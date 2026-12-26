r"""
Step D-3 Plan A-1: 2-Stage Frozen-Backbone Bounded Bayesian Residual + Active-Learning Error Map for Plan B:
  - Loads `StepD2_Standalone_full_50k_a0.pt` (57/400 DU400 standalone) and COMPLETELY FREEZES 100% of its parameters (LR=0)!
      -> Zero backbone co-adaptation; turning residual OFF is guaranteed to return exact 57/400!
  - Adds ONLY a compact, zero-initialized, strictly 2-hop reaction-center bounded residual head:
      `dEa = res_cap * tanh(res_mlp([floc_23, rc_proj(rc_emb_448)]))` (`res_cap = 0.50 eV`, NO global_ctx!)
      with strong Bayesian L2 prior (`--res-l2 0.12`, targeting `mean|dEa| ≈ 0.06–0.14 eV`, `sat > 0.45 eV < 5%`).
  - Evaluates strictly standalone (ZERO blends!) on `Unseen 300`, `Blind 50`, `Val 150`, `Real 2`, and `DU400`
    with exact McNemar `(n10, n01, p)` vs frozen `full_50k_a0` (`57/400`).
  - Outputs a detailed **Active-Learning Residual Error Map** grouped by:
      * Reaction primitive (`simple_1b`, `hshift_intra`, `hshift_inter`, `ring_2b`, `ring_2b_H`, `elim_4c`)
      * TS ring class (`loose_1b`, `ring56`, `ring4`, `ring3`, `ring7p`)
      * Cascade depth (`D0->1`, `D1->2`, `D2->3`)
      * Depth-0 source subtype (`root`, `hshift`, `ring_open_XC`, `ring_open_CC`)
      * Electron parity (`OE->EE`, `OE->OE`, `EE->EE`, `EE->OE`)
      * Specific `Real_d9_THCO` & `Real_HHCH` diagnostic edges!
    -> Directly guides where to focus AIMNet2-wB97M-D3 DFT calibration in Plan B!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import random
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PRIM_NAMES = {0: "iso_d0", 1: "simple_1b", 2: "hshift_intra", 3: "hshift_inter", 4: "ring_2b", 5: "ring_2b_H", 6: "elim_4c"}
RCLS_NAMES = {0: "loose_1b", 1: "ring56", 2: "ring4", 3: "ring3", 4: "ring7p"}
D0SUB_NAMES = {0: "root", 1: "hshift", 2: "ring_open_XC", 3: "ring_open_CC"}


def mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    prob = 0.0
    for i in range(0, k + 1):
        prob += math.comb(n, i) * (0.5 ** n)
    return round(min(1.0, 2.0 * prob), 5)


class FrozenBackboneResidualQET(nn.Module):
    """
    Wraps a COMPLETELY FROZEN `StepD2StandaloneHarmonicQET` (`full_50k_a0`) with a strictly local
    2-hop reaction-center bounded Bayesian residual `|dEa| <= res_cap` (ZERO global_ctx!).
    """

    def __init__(self, base: nn.Module, rc_dim: int = 448, res_cap: float = 0.50):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.res_cap = float(res_cap)
        self.res_rc_proj = nn.Sequential(
            nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 48), nn.SiLU(), nn.Dropout(0.25),
        )
        # Strictly local 23-dim reaction features + 48-dim 2-hop rc_emb = 71-dim (NO global_ctx!)
        self.res_ea_mlp = nn.Sequential(
            nn.LayerNorm(23 + 48), nn.Linear(71, 64), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        nn.init.zeros_(self.res_ea_mlp[-1].weight)
        nn.init.zeros_(self.res_ea_mlp[-1].bias)

    def forward_super_dag(self, bt: dict, disable_res: bool = False, collect_stats: bool = False):
        b = self.base
        B, N_tot, G = bt["B"], bt["N_tot"], b.n_grid
        device = b.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * b.u_grid.unsqueeze(0)

        with torch.no_grad():
            c0 = F.softplus(b.raw_c0).clamp(0.5, 5.0)
            c1 = F.softplus(b.raw_c1).clamp(0.005, 0.35)
            gamma_sz = 0.4 + 0.8 * torch.sigmoid(b.raw_gamma_sz)
            mu_e = torch.minimum((c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5), 0.60 * e_max)
            k_sh = 1.5 + 5.0 * torch.sigmoid(b.raw_k_sh)
            theta = mu_e / k_sh
            p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)
            low_sc = 0.3 + 2.5 * torch.sigmoid(b.raw_low_scale)
            p_low = torch.softmax(-e_grid / low_sc, dim=1)
            sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
            w_low = (0.45 * torch.sigmoid(b.raw_w_low) * sz_atten).clamp(0.0, 0.50).unsqueeze(1)
            p_e = (1.0 - w_low) * p_main + w_low * p_low

            pop_init = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            t_iso = (0.15 + 0.85 * torch.sigmoid(b.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
            pen_table = torch.cat([
                torch.zeros(1, device=device, dtype=torch.float32),
                F.softplus(b.raw_iso_pen_3).clamp(0.0, 2.0),
            ], dim=0)
            strain_34 = F.softplus(b.raw_strain_34).clamp(0.0, 1.2)
            is_br34 = ((bt["d0_br"] >= 2.5) & (bt["d0_br"] <= 4.5)).float()
            d0_de_eff = bt["d0_de"] + pen_table[bt["d0_subt"].clamp(0, 3)] - strain_34 * is_br34
            logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
            logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
            w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
            pop_d0 = w_d0 * p_e.unsqueeze(1)
            valid_d0 = bt["d0_mask"] > 0.5
            pop_init.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

            alpha = 0.12 + 0.43 * torch.sigmoid(b.raw_alpha_rrkm)
            a_wr = 0.01 + 0.24 * torch.sigmoid(b.raw_a_wr)
            gamma_ker = 0.02 + 0.38 * torch.sigmoid(b.raw_gamma_ker)
            de_off = b.de_shift.clamp(-0.3, 0.5)
            k_tof = b.log_k_tof_fixed
            H = b.half_dim
            mol_ctx_b = bt["mol_ctx"]

        pop = pop_init
        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        res_sq_list, dea_all_list = [], []
        edge_meta_list = []

        # Build node -> d0_subtype lookup for Depth-0 edges if collecting error map
        node_d0_subt = None
        if collect_stats:
            node_d0_subt = torch.full((N_tot,), -1, dtype=torch.long, device=device)
            node_d0_subt[bt["d0_idx"][valid_d0]] = bt["d0_subt"][valid_d0]

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + de_off
            dof_frac = eb["dof_frac"]
            src_ez = bt["e_z_harm"][src]
            src_seff = bt["s_eff_harm"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]
            rc = eb["rc_emb"]

            with torch.no_grad():
                h_src, h_ion = rc[:, :H], rc[:, H:]
                h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
                fts = torch.cat([eb["floc_d1"], b.rc_proj(rc), b.diff_proj(h_diff_pair)], dim=-1)
                lo, hi = b.rc_lo[rcls], b.rc_hi[rcls]
                e_int_base = lo + (hi - lo) * torch.sigmoid(b.eint_logit[pidx, rcls])
                z_eint = b.ts_eint_mlp(fts).squeeze(-1)
                z_ent = b.ts_ent_mlp(fts).squeeze(-1)
                e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
                four_e = 4.0 * e_int_e
                mid = e_int_e * (1.0 + de / four_e) ** 2
                ea_base = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid)).clamp(min=0.05)
                ln_g_dec = eb["floc_d1"][:, 23] / math.log(10.0)
                log_a_e = b.log_a[pidx] + ln_g_dec + 1.8 * torch.tanh(z_ent)

            if disable_res:
                dea = torch.zeros_like(ea_base)
            else:
                f_loc23 = eb["floc_d1"][:, :23]
                r_in = torch.cat([f_loc23, self.res_rc_proj(rc)], dim=-1)
                dea = self.res_cap * torch.tanh(self.res_ea_mlp(r_in).squeeze(-1))
                res_sq_list.append(dea.pow(2).mean())
                if collect_stats:
                    dea_all_list.append(dea.detach().cpu().numpy())
                    d0s = node_d0_subt[src].detach().cpu().numpy() if d_lv == 0 else np.full(len(src), -1, dtype=np.int64)
                    edge_meta_list.append({
                        "depth": d_lv,
                        "pidx": pidx.detach().cpu().numpy(),
                        "rcls": rcls.detach().cpu().numpy(),
                        "d0_subt": d0s,
                        "is_ee_src": (eb["floc_d1"][:, 9] > 0.5).detach().cpu().numpy().astype(np.int64),
                        "is_ee_dst": (eb["floc_d1"][:, 10] > 0.5).detach().cpu().numpy().astype(np.int64),
                        "dea": dea.detach().cpu().numpy(),
                    })

            ea = (ea_base + dea).clamp(min=0.05)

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
            pos = ((u_new - 0.02) / b.du_grid).clamp(0.0, float(G - 1) - 1e-5)
            g_lo = pos.long()
            g_hi = (g_lo + 1).clamp(max=G - 1)
            w_hi = pos - g_lo.float()
            w_lo = 1.0 - w_hi

            flat = pop.reshape(-1).clone()
            base_off = (dst.unsqueeze(1) * G).expand_as(g_lo)
            flat.index_add_(0, (base_off + g_lo).reshape(-1), (flux_e * w_lo).reshape(-1))
            flat.index_add_(0, (base_off + g_hi).reshape(-1), (flux_e * w_hi).reshape(-1))
            pop = flat.view(N_tot, G)

        final_node_int = (survived + pop).sum(dim=1)
        spec_flat = torch.zeros((B * 1000,), device=device, dtype=torch.float32)
        spec_flat.index_add_(0, bt["iso_flat"], final_node_int[bt["iso_n"]] * bt["iso_w"])
        spec = spec_flat.view(B, 1000)
        spec = spec / spec.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        res_l2_loss = torch.stack(res_sq_list).mean() if res_sq_list else torch.tensor(0.0, device=device)
        if collect_stats:
            return spec, res_l2_loss, edge_meta_list
        return spec, res_l2_loss


def summarize_error_map(meta_batches: List[dict]) -> dict:
    """Aggregate residual dEa across reaction primitives, ring classes, depths, D0 subtypes, and electron parity."""
    by_prim = defaultdict(list)
    by_rcls = defaultdict(list)
    by_depth = defaultdict(list)
    by_d0sub = defaultdict(list)
    by_parity = defaultdict(list)
    by_prim_rcls = defaultdict(list)
    all_dea = []

    for m in meta_batches:
        dea = m["dea"]
        all_dea.append(dea)
        d_lv = m["depth"]
        for i in range(len(dea)):
            v = float(dea[i])
            pn = PRIM_NAMES.get(int(m["pidx"][i]), str(m["pidx"][i]))
            rn = RCLS_NAMES.get(int(m["rcls"][i]), str(m["rcls"][i]))
            by_prim[pn].append(v)
            by_rcls[rn].append(v)
            by_depth[f"depth_{d_lv}_to_{d_lv+1}"].append(v)
            if d_lv == 0 and m["d0_subt"][i] >= 0:
                by_d0sub[D0SUB_NAMES.get(int(m["d0_subt"][i]), str(m["d0_subt"][i]))].append(v)
            ps = "EE" if m["is_ee_src"][i] else "OE"
            pd = "EE" if m["is_ee_dst"][i] else "OE"
            by_parity[f"{ps}_to_{pd}"].append(v)
            by_prim_rcls[f"{pn}|{rn}"].append(v)

    def _stat(vals):
        a = np.asarray(vals, dtype=np.float32)
        aa = np.abs(a)
        return {
            "n": int(len(a)),
            "mean_signed_eV": round(float(a.mean()), 4),
            "mean_abs_eV": round(float(aa.mean()), 4),
            "p90_abs_eV": round(float(np.percentile(aa, 90)), 4),
            "p95_abs_eV": round(float(np.percentile(aa, 95)), 4),
            "gt_025_pct": round(100.0 * float((aa > 0.25).mean()), 2),
            "sat_gt_045_pct": round(100.0 * float((aa > 0.45).mean()), 2),
        }

    all_a = np.concatenate(all_dea) if all_dea else np.zeros(1, dtype=np.float32)
    return {
        "overall": _stat(all_a),
        "by_primitive": {k: _stat(v) for k, v in sorted(by_prim.items(), key=lambda kv: -np.mean(np.abs(kv[1])))},
        "by_ts_ring_class": {k: _stat(v) for k, v in sorted(by_rcls.items(), key=lambda kv: -np.mean(np.abs(kv[1])))},
        "by_depth": {k: _stat(v) for k, v in sorted(by_depth.items())},
        "by_d0_source_subtype": {k: _stat(v) for k, v in sorted(by_d0sub.items(), key=lambda kv: -np.mean(np.abs(kv[1])))},
        "by_electron_parity": {k: _stat(v) for k, v in sorted(by_parity.items(), key=lambda kv: -np.mean(np.abs(kv[1])))},
        "top_prim_x_rcls": {k: _stat(v) for k, v in sorted(by_prim_rcls.items(), key=lambda kv: -np.mean(np.abs(kv[1])))[:12]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--train-shard-dir", type=str, required=True)
    ap.add_argument("--eval-shard-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pairs-per-batch", type=int, default=8)
    ap.add_argument("--iso-weight", type=float, default=0.35)
    ap.add_argument("--res-cap", type=float, default=0.50)
    ap.add_argument("--res-l2", type=float, default=0.12)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--tag", type=str, default="a1_frozen_res_l2_012")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (str(work_dir), str(work_dir / "inverse_ms")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import colab_productgraph_cascade_v3 as v3
    import stepc3_diag_and_ab as s3
    import colab_stepd2_train_standalone_qet as d2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    print(f"=== [Step D-3 Plan A-1: Frozen-Backbone Bounded Residual ({args.tag}, res_l2={args.res_l2}) on {device}] ===", flush=True)

    # 1. Load Eval Shards
    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(Path(args.eval_shard_dir).glob("shard_*_topo.pkl")):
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

    # 2. Load Frozen 50k Backbone & Wrap with Residual Head
    base_mdl = d2.StepD2StandaloneHarmonicQET(n_grid=32, rc_dim=448, disable_global_ctx=False).to(device)
    base_mdl.load_state_dict(torch.load(args.base_ckpt, map_location=device, weights_only=True), strict=True)
    base_mdl.eval()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    mdl = FrozenBackboneResidualQET(base_mdl, rc_dim=448, res_cap=args.res_cap).to(device)
    n_train_p = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
    n_tot_p = sum(p.numel() for p in mdl.parameters())
    print(f"  Frozen Base Params={n_tot_p - n_train_p:,} | Trainable Residual Params={n_train_p:,} (2-hop ONLY, NO global_ctx!)", flush=True)

    # 3. Index Train Shards & Build Cross-Shard Pair Ring Buffer (exact same val_pids split!)
    train_shard_files = sorted(Path(args.train_shard_dir).glob("shard_*_topo.pkl"))[: args.max_train_shards]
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
    for tf in train_shard_files:
        recs, _ = d2.load_shard_pair(tf, v3)
        for r in recs:
            pid = r["pair_id"]
            if pid >= 0 and pid not in val_pids:
                global_pair_map[pid].append(r)
        del recs
    gc.collect()
    global_pairs = [tuple(v) for v in global_pair_map.values() if len(v) == 2]
    print(f"  Loaded {len(global_pairs):,} train pairs across {len(train_shard_files)} shards (val_pairs={len(val_pids)}, 0 overlap)", flush=True)

    va_batch = d2.collate_super_dag_v2(va_recs, device)
    be_batch = d2.collate_super_dag_v2(be_recs, device)
    d8_batch = d2.collate_super_dag_v2([d8_rec], device)
    val_pair_batch = d2.collate_super_dag_v2(val_pair_flat, device)

    @torch.no_grad()
    def eval_bench(disable_res: bool = False) -> dict:
        mdl.eval()
        vp, _, v_meta = mdl.forward_super_dag(va_batch, disable_res=disable_res, collect_stats=True)
        vr = s3.batch_rawcos(vp, va_batch["obs"]).cpu().numpy()
        vw = s3.batch_wcos(vp, va_batch["obs"], mz_t).cpu().numpy()
        vbp = int((vp.argmax(dim=1) == va_batch["obs"].argmax(dim=1)).sum().item())

        bp, _ = mdl.forward_super_dag(be_batch, disable_res=disable_res)
        br = s3.batch_rawcos(bp, be_batch["obs"]).cpu().numpy()
        bw = s3.batch_wcos(bp, be_batch["obs"], mz_t).cpu().numpy()
        bbp = int((bp.argmax(dim=1) == be_batch["obs"].argmax(dim=1)).sum().item())
        bp_np = bp.cpu().numpy() * 100.0
        s8 = mdl.forward_super_dag(d8_batch, disable_res=disable_res)[0][0].cpu().numpy() * 100.0

        pp, _ = mdl.forward_super_dag(val_pair_batch, disable_res=disable_res)
        pA, pB = pp[0::2], pp[1::2]
        oA, oB = val_pair_batch["obs"][0::2], val_pair_batch["obs"][1::2]
        m_v = 0.5 * ((0.5 * (s3.batch_rawcos(pA, oA) + s3.batch_wcos(pA, oA, mz_t)) - 0.5 * (s3.batch_rawcos(pA, oB) + s3.batch_wcos(pA, oB, mz_t))) +
                     (0.5 * (s3.batch_rawcos(pB, oB) + s3.batch_wcos(pB, oB, mz_t)) - 0.5 * (s3.batch_rawcos(pB, oA) + s3.batch_wcos(pB, oA, mz_t))))

        d9_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_d9_THCO")
        hh_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_HHCH")
        p9, ph = bp_np[d9_i], bp_np[hh_i]
        d9_rat = round(float(p9[296] / max(p9[313], 1e-6)), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        em = summarize_error_map(v_meta)["overall"] if (not disable_res and v_meta) else {"mean_abs_eV": 0.0, "sat_gt_045_pct": 0.0}
        return {
            "unseen300_raw": round(float(vr.mean()), 4), "unseen300_wcos": round(float(vw.mean()), 4), "unseen300_bp": vbp,
            "blind50_raw": round(float(br.mean()), 4), "blind50_med_raw": round(float(np.median(br)), 4),
            "blind50_wcos": round(float(bw.mean()), 4), "blind50_bp": bbp,
            "val150_pair_acc_pct": round(float((m_v > 0).float().mean().item()) * 100.0, 2),
            "real_d9_raw": round(float(br[d9_i]), 4), "real_d9_p356": round(float(p9[355]), 1),
            "real_d9_p297": round(float(p9[296]), 1), "real_d9_p314": round(float(p9[313]), 1),
            "d9_d8_contrast": round(d9_rat / max(d8_rat, 1e-6), 2),
            "real_hhch_raw": round(float(br[hh_i]), 4), "real_hhch_wcos": round(float(bw[hh_i]), 4),
            "real_hhch_p330": round(float(ph[329]), 1), "real_hhch_p287": round(float(ph[286]), 1),
            "real_hhch_p260": round(float(ph[259]), 1),
            "val_dea_mean_abs": em["mean_abs_eV"], "val_dea_sat_pct": em["sat_gt_045_pct"],
        }

    # Baseline zero-residual check before training
    b0_ref = eval_bench(disable_res=True)
    print(f"  [Frozen Base Check] Val300={b0_ref['unseen300_raw']:.4f} (WCos {b0_ref['unseen300_wcos']:.4f}, BP {b0_ref['unseen300_bp']}) | Blind50={b0_ref['blind50_raw']:.4f} (WCos {b0_ref['blind50_wcos']:.4f}, BP {b0_ref['blind50_bp']}/50)", flush=True)

    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=args.lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-4)
    rng_ep = random.Random(args.seed)
    np_b = min(args.pairs_per_batch, len(global_pairs))
    n_s_b = args.batch_size - 2 * np_b

    best_val, best_sd = -1.0, None
    t_tr = time.time()
    for ep in range(1, args.epochs + 1):
        mdl.train()
        mdl.base.eval()  # Keep frozen base Dropout OFF!
        rng_ep.shuffle(global_pairs)
        s_ord = list(range(len(train_shard_files)))
        rng_ep.shuffle(s_ord)
        p_ptr = 0
        acc_m, acc_r, n_steps = 0.0, 0.0, 0

        for s_idx in s_ord:
            raw_r, _ = d2.load_shard_pair(train_shard_files[s_idx], v3)
            s_singles = [r for r in raw_r if r["pair_id"] < 0]
            if not s_singles:
                del raw_r, s_singles; gc.collect()
                continue
            rng_ep.shuffle(s_singles)
            s_ptr = 0
            n_b = max(1, len(s_singles) // max(1, n_s_b))
            for _ in range(n_b):
                batch_recs = []
                for _ in range(np_b):
                    pa, pb = global_pairs[p_ptr % len(global_pairs)]
                    batch_recs.extend([pa, pb]); p_ptr += 1
                for _ in range(n_s_b):
                    batch_recs.append(s_singles[s_ptr % len(s_singles)]); s_ptr += 1
                bt = d2.collate_super_dag_v2(batch_recs, device)
                opt.zero_grad()
                pr, l_res_sq = mdl.forward_super_dag(bt, disable_res=False)
                l_main = 0.50 * (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 0.50 * (1.0 - s3.batch_rawcos(pr, bt["obs"])).mean()

                P_a, P_b = pr[0 : 2 * np_b : 2], pr[1 : 2 * np_b : 2]
                O_a, O_b = bt["obs"][0 : 2 * np_b : 2], bt["obs"][1 : 2 * np_b : 2]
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
                loss = l_main + args.iso_weight * l_iso + args.res_l2 * l_res_sq
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in mdl.parameters() if p.requires_grad], 2.0)
                opt.step()
                acc_m += float(l_main.item()); acc_r += float(l_res_sq.item()); n_steps += 1
            del raw_r, s_singles; gc.collect()
        sched.step()
        if ep == 1:
            rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
            print(f"  [Ep 01] peak_host_RAM={rss_gb:.2f} GB | steps/ep={n_steps} | time={time.time()-t_tr:.0f}s", flush=True)
        if ep % 2 == 0 or ep == args.epochs:
            b10 = eval_bench(disable_res=False)
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            print(f"  [A1-Res] Ep {ep:02d}/{args.epochs} | main={acc_m/n_steps:.4f} res_rms={math.sqrt(acc_r/n_steps):.4f} | Val300={b10['unseen300_raw']:.4f} (WCos {b10['unseen300_wcos']:.4f}, BP {b10['unseen300_bp']}) Blind50={b10['blind50_raw']:.4f} (WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | |dEa|={b10['val_dea_mean_abs']:.3f} sat={b10['val_dea_sat_pct']:.1f}% ({time.time()-t_tr:.0f}s)", flush=True)

    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    ckpt_p = out_dir / f"StepD3_A1_{args.tag}.pt"
    torch.save(best_sd, ckpt_p)

    b_on = eval_bench(disable_res=False)
    b_off = eval_bench(disable_res=True)

    # 4. Evaluate DU400 Standalone (Res ON vs Frozen Base OFF) + Collect Active-Learning Error Map!
    mdl.eval()
    p_on = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    p_off = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    all_meta = []
    with torch.no_grad():
        _, _, m_va = mdl.forward_super_dag(va_batch, disable_res=False, collect_stats=True)
        _, _, m_be = mdl.forward_super_dag(be_batch, disable_res=False, collect_stats=True)
        all_meta.extend(m_va); all_meta.extend(m_be)
        for st in range(0, len(uids_ordered), 128):
            cu = uids_ordered[st : st + 128]
            bt = d2.collate_super_dag_v2([du_uid_recs[u] for u in cu], device)
            po, _, m_du = mdl.forward_super_dag(bt, disable_res=False, collect_stats=True)
            pf, _ = mdl.forward_super_dag(bt, disable_res=True)
            p_on[st : st + len(cu)] = po.cpu().numpy()
            p_off[st : st + len(cu)] = pf.cpu().numpy()
            all_meta.extend(m_du)

    err_map = summarize_error_map(all_meta)
    z0 = np.zeros(1, dtype=np.float32)
    du_on_raw = s3.eval_du400_all_metrics(p_on, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=True)
    du_off_raw = s3.eval_du400_all_metrics(p_off, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=False)

    # Exact McNemar: Residual ON vs Frozen Base OFF (57/400)
    n10, n01, n11 = 0, 0, 0
    for r in du400:
        obs = r["obs_f16"].astype(np.float32)
        cands = r["cands"]
        P1 = np.zeros((len(cands), 1000), dtype=np.float32)
        P0 = np.zeros((len(cands), 1000), dtype=np.float32)
        for ci, c in enumerate(cands):
            if c["uid"] in uid_to_pos:
                P1[ci] = p_on[uid_to_pos[c["uid"]]]
                P0[ci] = p_off[uid_to_pos[c["uid"]]]
        s1 = s3.score_pool_variance_weighted(P1, obs, s3.M_AXIS_NP)["s_wcos"]
        s0 = s3.score_pool_variance_weighted(P0, obs, s3.M_AXIS_NP)["s_wcos"]
        ok1 = cands[int(np.argmax(s1))]["ik14"] == r["truth_ik"]
        ok0 = cands[int(np.argmax(s0))]["ik14"] == r["truth_ik"]
        if ok1 and not ok0: n10 += 1
        elif ok0 and not ok1: n01 += 1
        elif ok1 and ok0: n11 += 1
    mcnemar = {
        "res_on_top1": n11 + n10, "frozen_base_top1": n11 + n01,
        "res_win_base_miss (n10)": n10, "base_win_res_miss (n01)": n01, "both_win (n11)": n11,
        "mcnemar_exact_p": mcnemar_exact_p(n10, n01),
    }

    def _pack_du(d):
        return {
            "wcos_top1": d["m1_du400_wcos_top1"], "wcos_top1_pct": d["m1_du400_wcos_top1_pct"],
            "wcos_top3": d["m1_du400_wcos_top3"], "wcos_top5": d["m1_du400_wcos_top5"],
            "var_wcos_top1": d["m2_var_wcos_top1"], "var_wcos_top1_pct": d["m2_var_wcos_top1_pct"],
            "loss_counts": d["loss_counts"],
            "qet_wins_where_dual_missed": d["m6_orthogonality"]["qet_wins_dual_miss"],
            "real2_standalone": [{"name": x["name"], "rank_wcos": x["rank_wcos"], "rank_var_wcos": x["rank_var_wcos"]} for x in d["real2"]],
        }

    du_on, du_off = _pack_du(du_on_raw), _pack_du(du_off_raw)
    print(f"\n=== [STEP D-3 PLAN A-1 FINAL SUMMARY ({args.tag}, {time.time()-t0:.1f}s)] ===", flush=True)
    print(f"  DU400 Res ON     : Top-1={du_on['wcos_top1']}/400 ({du_on['wcos_top1_pct']}%) | Top3={du_on['wcos_top3']} Top5={du_on['wcos_top5']} | VarWCos={du_on['var_wcos_top1']} | QET_only={du_on['qet_wins_where_dual_missed']}", flush=True)
    print(f"  DU400 Base OFF   : Top-1={du_off['wcos_top1']}/400 ({du_off['wcos_top1_pct']}%) | Top3={du_off['wcos_top3']} Top5={du_off['wcos_top5']} | VarWCos={du_off['var_wcos_top1']}", flush=True)
    print(f"  McNemar ON vs OFF: {mcnemar}", flush=True)
    print(f"  Bench ON vs OFF  : Val300={b_on['unseen300_raw']:.4f} (vs {b_off['unseen300_raw']:.4f}) BP={b_on['unseen300_bp']} | Blind50={b_on['blind50_raw']:.4f} (WCos {b_on['blind50_wcos']:.4f}, BP {b_on['blind50_bp']}/50) | Val150={b_on['val150_pair_acc_pct']:.1f}%", flush=True)
    print(f"  Real2 Standalone : ON={du_on['real2_standalone']} | d9 p297={b_on['real_d9_p297']} d9/d8={b_on['d9_d8_contrast']}x | HHCH WCos={b_on['real_hhch_wcos']}", flush=True)
    print(f"  Residual Stats   : {err_map['overall']}", flush=True)
    print(f"  Error Map (Prim) : { {k: (v['mean_abs_eV'], v['mean_signed_eV'], v['gt_025_pct']) for k, v in err_map['by_primitive'].items()} }", flush=True)
    print(f"  Error Map (D0Sub): { {k: (v['mean_abs_eV'], v['mean_signed_eV'], v['gt_025_pct']) for k, v in err_map['by_d0_source_subtype'].items()} }", flush=True)

    rep = {
        "tag": args.tag, "res_cap": args.res_cap, "res_l2": args.res_l2,
        "trainable_params": n_train_p, "mcnemar_on_vs_off": mcnemar,
        "bench_on": b_on, "bench_off": b_off,
        "du400_on": du_on, "du400_off": du_off,
        "active_learning_error_map": err_map,
        "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = out_dir / f"stepd3_a1_{args.tag}_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"=== Saved {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
