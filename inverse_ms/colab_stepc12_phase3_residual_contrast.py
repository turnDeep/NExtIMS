r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Step C-1 + Step C-2 (Phase 3 Staged Ablation):
Runs directly on the pre-cached 11 atomic shards (`stepb_10k_out/dag_shards/`, ~5-6 min total on Colab L4!):
  0. Baseline Audit (`StepB_10k_Base`):
     Evaluates loaded `Phase25_10k_2hopEtheta_RingTS.pt` on Unseen 300 (300/300), Blind 50 (50/50),
     150 Held-Out Unseen Isomer Pairs, Real_d9_THCO / Ref_d8_THCO / Real_HHCH, and k(E) crossover.
  1. Step C-1 (`StepC1_BoundedResidual`):
     - Initialized from Step B checkpoint with 0.1x LR on backbone/physics, 1.0x LR on zero-init residual head!
     - Strictly local 2-hop reaction-center bounded Bayesian residual `|delta_Ea| <= 0.50 eV` + strong L2!
     - ZERO auxiliary GNN sink!
     - Exact Zero-Residual Degradation Check (`disable_residual=True` -> verify smooth return to Step B!).
     - Reports `|delta_Ea|` mean, p95, and saturation rate (`> 0.45 eV`).
  2. Step C-2 (`StepC2_Residual_IsomerContrast`):
     - Same Step B init + bounded residual + 850 Train Isomer Pairs (same-batch pairing!) with
       WCos+RawCos cross-similarity margin loss (`margin = 0.12`, `lambda = 0.35`).
     - Evaluates on 150 Held-Out Unseen Isomer Pairs (`PairAcc`, `MeanMargin`), Unseen 300, Blind 50,
       Real_d9_THCO vs Ref_d8_THCO contrast, Real_HHCH non-regression, AND Zero-Residual Degradation!
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class Phase3BoundedResidualMasterEq(nn.Module):
    """
    Phase 3: Step B RingAwarePhase25MasterEq backbone + strictly LOCAL 2-hop bounded Bayesian residual
    `|delta_Ea| <= max_res_ev (0.50 eV)`. ZERO global molecule GNN, ZERO auxiliary sink!
    """

    def __init__(self, base_model: nn.Module, rc_dim: int = 448, max_res_ev: float = 0.50):
        super().__init__()
        self.base = base_model
        self.max_res_ev = float(max_res_ev)

        # Strictly local 2-hop reaction-center residual head (zero-initialized -> exact Step B at init!)
        self.res_rc_proj = nn.Sequential(
            nn.LayerNorm(rc_dim),
            nn.Linear(rc_dim, 32),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.res_ea_mlp = nn.Sequential(
            nn.Linear(23 + 32, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.res_ea_mlp[-1].weight)
        nn.init.zeros_(self.res_ea_mlp[-1].bias)

    def forward_super_dag(self, bt: dict, disable_residual: bool = False, return_res_vals: bool = False):
        m = self.base
        B, N_tot, G = bt["B"], bt["N_tot"], m.n_grid
        device = m.u_grid.device
        s0 = bt["s0"]
        e_max = bt["e_max"]
        e_grid = e_max.unsqueeze(1) * m.u_grid.unsqueeze(0)

        # 1. Size-Scaled 2-Component P(E | M)
        c0 = F.softplus(m.raw_c0).clamp(0.5, 5.0)
        c1 = F.softplus(m.raw_c1).clamp(0.005, 0.35)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(m.raw_gamma_sz)
        mu_e = torch.minimum((c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5), 0.60 * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(m.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.5 * torch.sigmoid(m.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        w_low = (0.45 * torch.sigmoid(m.raw_w_low) * sz_atten).clamp(0.0, 0.50).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        # 2. Depth-0 Reversible Curtin-Hammett Block
        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(m.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
        iso_pen = F.softplus(m.raw_iso_pen).clamp(0.15, 2.0)
        d0_de_eff = bt["d0_de"].clone()
        if d0_de_eff.shape[1] > 1:
            d0_de_eff[:, 1:] = d0_de_eff[:, 1:] + iso_pen
        logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
        logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
        w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
        pop_d0 = w_d0 * p_e.unsqueeze(1)
        valid_d0 = bt["d0_mask"] > 0.5
        pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

        # 3. Depth 0 -> 1 -> 2 -> 3 with Bounded Local Residual |delta_Ea| <= 0.50 eV
        alpha = 0.12 + 0.43 * torch.sigmoid(m.raw_alpha_rrkm)
        a_wr = 0.02 + 0.12 * torch.sigmoid(m.raw_a_wr)
        gamma_ker = torch.sigmoid(m.raw_gamma_ker)
        de_off = m.de_shift.clamp(-0.3, 0.8)
        k_tof = m.log_k_tof_fixed

        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        res_reg = torch.tensor(0.0, device=device)
        res_vals_all = []

        for eb in bt["edges_by_depth"]:
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + de_off
            dof_frac, floc = eb["dof_frac"], eb["floc"]
            src_dof = bt["dof"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]

            fts = torch.cat([floc, m.rc_proj(eb["rc_emb"])], dim=-1)
            lo, hi = m.rc_lo[rcls], m.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(m.eint_logit[pidx, rcls])
            z_eint = m.ts_eint_mlp(fts).squeeze(-1)
            z_ent = m.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea_phys = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid))

            if not disable_residual:
                f_res = torch.cat([floc, self.res_rc_proj(eb["rc_emb"])], dim=-1)
                z_res = self.res_ea_mlp(f_res).squeeze(-1)
                delta_ea = self.max_res_ev * torch.tanh(z_res)
                res_reg = res_reg + delta_ea.pow(2).mean() + 0.05 * z_res.pow(2).mean()
                ea = (ea_phys + delta_ea).clamp(min=0.05)
                if return_res_vals:
                    res_vals_all.append(delta_ea.detach().cpu().numpy())
            else:
                ea = ea_phys

            log_a_e = m.log_a[pidx] + 1.0 * torch.tanh(z_ent)

            e_z = 0.05 * src_dof
            a_ez = (a_wr * e_z).unsqueeze(1)
            excess = F.softplus((eg_e - ea.unsqueeze(1)) * 4.0) / 4.0
            thr_gate = torch.log10(torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.25).clamp(min=1e-6))
            sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - eg_e) + thr_gate
            ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg_e + a_ez + 1e-4))
            s_eff = alpha * (src_dof - 1.0).clamp(min=1.0).unsqueeze(1)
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
            pos = ((u_new - 0.02) / m.du_grid).clamp(0.0, float(G - 1) - 1e-5)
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
        if return_res_vals:
            rv = np.concatenate(res_vals_all) if res_vals_all else np.zeros(1, dtype=np.float32)
            return spec, z_reg, res_reg, rv
        return spec, z_reg, res_reg


def sim_combined(p: torch.Tensor, o: torch.Tensor, mz_w: torch.Tensor) -> torch.Tensor:
    """50:50 RawCos + WCos similarity vector (B,)."""
    rc = F.cosine_similarity(p, o, dim=1, eps=1e-8)
    wp = torch.sqrt(mz_w.unsqueeze(0) * p.clamp(min=0.0) + 1e-8)
    wo = torch.sqrt(mz_w.unsqueeze(0) * o.clamp(min=0.0) + 1e-8)
    wc = F.cosine_similarity(wp, wo, dim=1, eps=1e-8)
    return 0.50 * rc + 0.50 * wc


def isomer_contrastive_margin_loss(pred_pairs: torch.Tensor, obs_pairs: torch.Tensor, mz_w: torch.Tensor, margin: float = 0.12) -> torch.Tensor:
    """
    Pair-batched WCos+RawCos Cross-Similarity Margin Loss:
      pred_pairs: (2P, 1000) ordered [A0, B0, A1, B1, ...]
      obs_pairs : (2P, 1000) ordered [A0, B0, A1, B1, ...]
      Enforces sim(pred_A, obs_A) - sim(pred_A, obs_B) >= margin AND sim(pred_B, obs_B) - sim(pred_B, obs_A) >= margin!
    """
    pA, pB = pred_pairs[0::2], pred_pairs[1::2]
    oA, oB = obs_pairs[0::2], obs_pairs[1::2]
    sAA = sim_combined(pA, oA, mz_w)
    sAB = sim_combined(pA, oB, mz_w)
    sBB = sim_combined(pB, oB, mz_w)
    sBA = sim_combined(pB, oA, mz_w)
    lA = F.relu(margin - (sAA - sAB))
    lB = F.relu(margin - (sBB - sBA))
    return 0.5 * (lA.mean() + lB.mean())


def evaluate_model(
    mdl: Phase3BoundedResidualMasterEq,
    va_batch: dict,
    be_batch: dict,
    be_recs: List[dict],
    d8_batch: dict,
    val_pair_batch: dict,
    mz_w: torch.Tensor,
    fast_mod,
    disable_residual: bool = False,
) -> dict:
    mdl.eval()
    with torch.no_grad():
        vp, _, _ = mdl.forward_super_dag(va_batch, disable_residual=disable_residual)
        _, vrc, vwc = fast_mod.balanced_loss_batch(vp, va_batch["obs"], mz_w)
        va_raws, va_wcs = vrc.cpu().numpy(), vwc.cpu().numpy()
        va_bps = int((vp.argmax(dim=1) == va_batch["obs"].argmax(dim=1)).sum().item())

        bp, _, _, rv_be = mdl.forward_super_dag(be_batch, disable_residual=disable_residual, return_res_vals=True)
        _, brc, bwc = fast_mod.balanced_loss_batch(bp, be_batch["obs"], mz_w)
        be_raws, be_wcs = brc.cpu().numpy(), bwc.cpu().numpy()
        be_bps = int((bp.argmax(dim=1) == be_batch["obs"].argmax(dim=1)).sum().item())
        bp_np = bp.cpu().numpy() * 100.0

        recs = []
        for i, r in enumerate(be_recs):
            pnp = bp_np[i]
            recs.append({
                "id": r["id"], "raw": round(float(be_raws[i]), 4), "wcos": round(float(be_wcs[i]), 4),
                "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1),
                "p356": round(float(pnp[355]), 1), "p315": round(float(pnp[314]), 1), "p260": round(float(pnp[259]), 1),
                "top5": [(int(j + 1), round(float(pnp[j]), 1)) for j in np.argsort(-pnp)[:5] if pnp[j] >= 2.0],
            })
        s8 = mdl.forward_super_dag(d8_batch, disable_residual=disable_residual)[0][0].cpu().numpy() * 100.0

        # Held-Out 150 Unseen Isomer Pairs evaluation
        pp, _, _ = mdl.forward_super_dag(val_pair_batch, disable_residual=disable_residual)
        pA, pB = pp[0::2], pp[1::2]
        oA, oB = val_pair_batch["obs"][0::2], val_pair_batch["obs"][1::2]
        sAA = sim_combined(pA, oA, mz_w)
        sAB = sim_combined(pA, oB, mz_w)
        sBB = sim_combined(pB, oB, mz_w)
        sBA = sim_combined(pB, oA, mz_w)
        margins = 0.5 * ((sAA - sAB) + (sBB - sBA))
        pair_acc = float((margins > 0.0).float().mean().item())
        pair_margin = float(margins.mean().item())

    d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
    hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
    d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
    d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
    contrast = round(d9_rat / max(d8_rat, 1e-6), 2)
    d8_top5 = [(int(j + 1), round(float(s8[j]), 1)) for j in np.argsort(-s8)[:5] if s8[j] >= 2.0]

    # Physics diagnostics: loose vs tight log_a gap + k(E) crossover check
    ps = mdl.base.get_summary()
    la_gap = round(float(mdl.base.log_a[1] - 0.5 * (mdl.base.log_a[2] + mdl.base.log_a[3])), 3)
    e_lo_1b = ps["e_int_base_eV"]["loose_1b"]
    e_hi_56 = ps["e_int_base_eV"]["ring56"]
    ke_crossover = bool(la_gap > 0.0 and e_lo_1b < e_hi_56)

    abs_rv = np.abs(rv_be)
    res_stats = {
        "mean_abs_eV": round(float(abs_rv.mean()), 4) if not disable_residual else 0.0,
        "p95_abs_eV": round(float(np.percentile(abs_rv, 95)), 4) if not disable_residual else 0.0,
        "sat_gt_045_pct": round(float((abs_rv > 0.45).mean() * 100.0), 2) if not disable_residual else 0.0,
    }

    return {
        "disable_residual": disable_residual,
        "unseen300_mean_raw": round(float(np.mean(va_raws)), 4),
        "unseen300_median_raw": round(float(np.median(va_raws)), 4),
        "unseen300_mean_wcos": round(float(np.mean(va_wcs)), 4),
        "unseen300_bp": va_bps,
        "blind50_mean_raw": round(float(np.mean(be_raws)), 4),
        "blind50_median_raw": round(float(np.median(be_raws)), 4),
        "blind50_mean_wcos": round(float(np.mean(be_wcs)), 4),
        "blind50_bp": be_bps,
        "val150_pair_acc_pct": round(pair_acc * 100.0, 2),
        "val150_pair_mean_margin": round(pair_margin, 4),
        "real_d9_thco": d9_r,
        "real_hhch": hh_r,
        "d9_297_314": d9_rat,
        "d8_297_314": d8_rat,
        "d8_top5": d8_top5,
        "contrast": contrast,
        "res_stats": res_stats,
        "log_a_loose_minus_tight": la_gap,
        "ke_crossover": ke_crossover,
        "physics_summary": ps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--shard-dir", type=str, required=True)
    ap.add_argument("--stepb-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pair-batch", type=int, default=16)
    ap.add_argument("--res-l2", type=float, default=0.04, help="Strong L2 on bounded delta_Ea^2")
    ap.add_argument("--iso-weight", type=float, default=0.35, help="Weight on WCos+RawCos isomer margin loss")
    ap.add_argument("--iso-margin", type=float, default=0.12)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = Path(args.work_dir)
    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in (str(work_dir), str(work_dir / "inverse_ms")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import colab_productgraph_cascade_v3 as v3
    import colab_phase25_scaled_dag_and_train as fast

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Step C-1 (Bounded Residual) + Step C-2 (+ 1,000-Pair Isomer Contrast) on {device}] ===", flush=True)

    # 1. Stream all 11 atomic shards -> compact CPU records (with pair_id preserved!)
    t_s = time.time()
    all_tr_recs, va_recs, be_recs, d8_rec = [], [], [], None
    pair_buckets: Dict[int, List[dict]] = defaultdict(list)
    seen = set()
    for sf in sorted(shard_dir.glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for k, d in part.items():
            if k in seen or not d.get("dag_edges"):
                continue
            seen.add(k)
            rec = fast.prepare_cpu_dag_record(d, v3)
            rec["pair_id"] = int(d.get("pair_id", -1))
            sp = d["split"]
            if sp == "train":
                all_tr_recs.append(rec)
                if rec["pair_id"] >= 0:
                    pair_buckets[rec["pair_id"]].append(rec)
            elif sp == "val300":
                va_recs.append(rec)
            elif sp == "bench50":
                be_recs.append(rec)
            elif k == "ref_d8:Ref_d8_THCO":
                d8_rec = rec
        del part
        gc.collect()

    # Split complete isomer pairs into 850 Train Pairs + 150 Held-Out Val Pairs!
    complete_pids = sorted(pid for pid, lst in pair_buckets.items() if len(lst) == 2)
    rng = np.random.default_rng(2087)
    perm_pids = rng.permutation(complete_pids)
    val_pids = set(int(p) for p in perm_pids[:150])
    tr_pids = [int(p) for p in perm_pids[150:]]

    val_pair_flat = []
    for pid in sorted(val_pids):
        val_pair_flat.extend(pair_buckets[pid])
    tr_pair_list = [pair_buckets[pid] for pid in tr_pids]
    # Remove the 150 held-out val isomer pairs from training pool (100% unseen!)
    tr_recs = [r for r in all_tr_recs if r["pair_id"] not in val_pids]

    rc_dim = int(next(r["edges_by_depth"][0]["rc_emb"].shape[1] for r in tr_recs if r["edges_by_depth"][0] is not None))
    print(f"  Streamed in {time.time()-t_s:.1f}s | Train={len(tr_recs)} (incl. {len(tr_pair_list)} train pairs) | ValPairs={len(val_pids)} | Val300={len(va_recs)} | Blind50={len(be_recs)}", flush=True)

    va_batch = fast.collate_super_dag(va_recs, device)
    be_batch = fast.collate_super_dag(be_recs, device)
    d8_batch = fast.collate_super_dag([d8_rec], device)
    val_pair_batch = fast.collate_super_dag(val_pair_flat, device)
    mz_w = torch.arange(1, 1001, dtype=torch.float32, device=device)

    stepb_sd = torch.load(args.stepb_ckpt, map_location="cpu", weights_only=True)

    def _make_model() -> Phase3BoundedResidualMasterEq:
        base = fast.RingAwarePhase25MasterEq(n_grid=32, use_rc_emb=True, rc_dim=rc_dim)
        base.load_state_dict(stepb_sd, strict=True)
        return Phase3BoundedResidualMasterEq(base, rc_dim=rc_dim, max_res_ev=0.50).to(device)

    report = {
        "n_train": len(tr_recs), "n_train_pairs": len(tr_pair_list), "n_val_pairs": len(val_pids),
        "n_val300": len(va_recs), "n_blind50": len(be_recs), "stages": {},
    }

    # --- Stage 0: Step B Baseline Audit (exact same eval sets + 150 Val Isomer Pairs) ---
    m0 = _make_model()
    r0 = evaluate_model(m0, va_batch, be_batch, be_recs, d8_batch, val_pair_batch, mz_w, fast, disable_residual=True)
    report["stages"]["StepB_10k_Base"] = r0
    print(f"\n[StepB_10k_Base] Unseen300={r0['unseen300_mean_raw']:.4f} (BP {r0['unseen300_bp']}/300) | Blind50={r0['blind50_mean_raw']:.4f} (Med {r0['blind50_median_raw']:.4f}, WCos {r0['blind50_mean_wcos']:.4f}, BP {r0['blind50_bp']}/50) | Val150PairAcc={r0['val150_pair_acc_pct']:.1f}% (m={r0['val150_pair_mean_margin']:.4f}) | d9/d8={r0['contrast']}x | logA_gap={r0['log_a_loose_minus_tight']} kE_cross={r0['ke_crossover']}", flush=True)

    # --- Run Step C-1 (Bounded Residual ONLY) & Step C-2 (+ 850-Pair Isomer Contrast) ---
    for stage_name, use_contrast in (
        ("StepC1_BoundedResidual", False),
        ("StepC2_Residual_IsomerContrast", True),
    ):
        t_m = time.time()
        torch.manual_seed(2087)
        mdl = _make_model()
        # Guardrail 1: Differential LR (0.1x on Step B backbone/physics, 1.0x on zero-init residual head!)
        opt = torch.optim.AdamW([
            {"params": mdl.base.parameters(), "lr": 0.0012, "weight_decay": 5e-3},
            {"params": list(mdl.res_rc_proj.parameters()) + list(mdl.res_ea_mlp.parameters()), "lr": 0.012, "weight_decay": 1e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-4)

        best_val, best_sd = -1.0, None
        for ep in range(1, args.epochs + 1):
            mdl.train()
            ord_t = rng.permutation(len(tr_recs))
            ep_loss, ep_iso, nb = 0.0, 0.0, 0
            for s0 in range(0, len(tr_recs), args.batch_size):
                bi = ord_t[s0 : s0 + args.batch_size]
                bt = fast.collate_super_dag([tr_recs[i] for i in bi], device)
                opt.zero_grad()
                pr, zr, rreg = mdl.forward_super_dag(bt, disable_residual=False)
                l_spec, _, _ = fast.balanced_loss_batch(pr, bt["obs"], mz_w)
                loss = l_spec + 1e-3 * zr + args.res_l2 * rreg

                if use_contrast and tr_pair_list:
                    p_idxs = rng.choice(len(tr_pair_list), size=min(args.pair_batch, len(tr_pair_list)), replace=False)
                    p_flat = []
                    for pi in p_idxs:
                        p_flat.extend(tr_pair_list[pi])
                    p_bt = fast.collate_super_dag(p_flat, device)
                    p_pr, p_zr, p_rreg = mdl.forward_super_dag(p_bt, disable_residual=False)
                    l_iso = isomer_contrastive_margin_loss(p_pr, p_bt["obs"], mz_w, margin=args.iso_margin)
                    loss = loss + args.iso_weight * l_iso + 0.5 * args.res_l2 * p_rreg
                    ep_iso += float(l_iso.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item()); nb += 1
            sched.step()

            if ep % 4 == 0 or ep == args.epochs:
                mdl.eval()
                with torch.no_grad():
                    vp, _, _ = mdl.forward_super_dag(va_batch, disable_residual=False)
                    _, vrc, vwc = fast.balanced_loss_batch(vp, va_batch["obs"], mz_w)
                    vr, vw = float(vrc.mean()), float(vwc.mean())
                    pp, _, _ = mdl.forward_super_dag(val_pair_batch, disable_residual=False)
                    pA, pB = pp[0::2], pp[1::2]
                    oA, oB = val_pair_batch["obs"][0::2], val_pair_batch["obs"][1::2]
                    pm = float((0.5 * ((sim_combined(pA, oA, mz_w) - sim_combined(pA, oB, mz_w)) + (sim_combined(pB, oB, mz_w) - sim_combined(pB, oA, mz_w))) > 0).float().mean().item())
                    vsc = 0.5 * (vr + vw) + (0.05 * pm if use_contrast else 0.0)
                    if vsc > best_val:
                        best_val = vsc
                        best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                print(f"  [{stage_name}] Ep {ep:02d}/{args.epochs} | Loss={ep_loss/nb:.4f} Iso={ep_iso/nb:.4f} | Unseen300 Raw={vr:.4f} WCos={vw:.4f} | Val150PairAcc={pm*100:.1f}% ({time.time()-t_m:.1f}s)", flush=True)

        mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        torch.save(best_sd, out_dir / f"{stage_name}.pt")

        # Full Eval + Exact Zero-Residual Degradation Check!
        res_on = evaluate_model(mdl, va_batch, be_batch, be_recs, d8_batch, val_pair_batch, mz_w, fast, disable_residual=False)
        res_off = evaluate_model(mdl, va_batch, be_batch, be_recs, d8_batch, val_pair_batch, mz_w, fast, disable_residual=True)

        print(f"\n=== [{stage_name}] FINAL ({time.time()-t_m:.1f}s) ===", flush=True)
        print(f"  Unseen300   : Raw={res_on['unseen300_mean_raw']:.4f} (Med {res_on['unseen300_median_raw']:.4f}) | WCos={res_on['unseen300_mean_wcos']:.4f} | BP={res_on['unseen300_bp']}/300", flush=True)
        print(f"  Blind50     : Raw={res_on['blind50_mean_raw']:.4f} (Med {res_on['blind50_median_raw']:.4f}) | WCos={res_on['blind50_mean_wcos']:.4f} | BP={res_on['blind50_bp']}/50", flush=True)
        print(f"  ZeroRes Deg : Unseen300={res_off['unseen300_mean_raw']:.4f} | Blind50={res_off['blind50_mean_raw']:.4f} (vs StepB {r0['blind50_mean_raw']:.4f}) | BP={res_off['blind50_bp']}/50", flush=True)
        print(f"  Val150Pairs : Acc={res_on['val150_pair_acc_pct']:.2f}% (vs StepB {r0['val150_pair_acc_pct']:.2f}%) | Margin={res_on['val150_pair_mean_margin']:.4f}", flush=True)
        print(f"  Residual    : mean|dEa|={res_on['res_stats']['mean_abs_eV']:.4f} eV | p95={res_on['res_stats']['p95_abs_eV']:.4f} eV | sat(>0.45)={res_on['res_stats']['sat_gt_045_pct']:.1f}%", flush=True)
        print(f"  Real_d9_THCO: Raw={res_on['real_d9_thco']['raw']:.4f} WCos={res_on['real_d9_thco']['wcos']:.4f} | p356={res_on['real_d9_thco']['p356']} | 297/314={res_on['d9_297_314']} ({res_on['real_d9_thco']['p297']}/{res_on['real_d9_thco']['p314']}) | Top5={res_on['real_d9_thco']['top5']}", flush=True)
        print(f"  Cayman d8   : 297/314={res_on['d8_297_314']} | Contrast(d9/d8)={res_on['contrast']}x | Top5={res_on['d8_top5']}", flush=True)
        print(f"  Real_HHCH   : Raw={res_on['real_hhch']['raw']:.4f} WCos={res_on['real_hhch']['wcos']:.4f} | p315={res_on['real_hhch']['p315']} p260={res_on['real_hhch']['p260']} | Top5={res_on['real_hhch']['top5']}", flush=True)
        print(f"  Physics     : logA_gap={res_on['log_a_loose_minus_tight']} kE_cross={res_on['ke_crossover']} | iso_pen={res_on['physics_summary']['iso_pen_eV']} a_wr={res_on['physics_summary']['a_wr_ZPE']}", flush=True)

        report["stages"][stage_name] = res_on
        report["stages"][f"{stage_name}_ZeroResCheck"] = {
            "unseen300_mean_raw": res_off["unseen300_mean_raw"],
            "blind50_mean_raw": res_off["blind50_mean_raw"],
            "blind50_bp": res_off["blind50_bp"],
            "val150_pair_acc_pct": res_off["val150_pair_acc_pct"],
        }

    report["wall_sec"] = round(time.time() - t0, 1)
    rep_p = out_dir / "stepc12_phase3_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== Step C-1 + C-2 ALL DONE in {report['wall_sec']:.1f}s -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
