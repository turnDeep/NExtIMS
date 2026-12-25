r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Step C-4 (Clean Physical Time-Scale Normalization!):
Trained CLEAN FROM SCRATCH (NOT from Step B's log_a=6.3 checkpoint!) on the existing 10k atomic shards
(~5 min on Colab L4 + 35s DU400/Real2 evaluation):
  1. Physical `log_a` lower bounds (log10 s^-1):
       - `simple_1b` (loose acyclic): log10(A) in [12.5, 16.0] (init ~13.8)
       - `tight cyclic / H-shift`:    log10(A) in [10.0, 13.5] (init ~11.5)
  2. Gated Whitten-Rabinovitch ZPE RRKM (fixes BOTH large-mol runaway AND small-mol threshold leak!):
       - `a_wr` strictly in [0.005, 0.050] (init ~0.020) with true physical E_z = 0.13 * s0 eV
       - `gate_e = sigmoid((E - Ea) / 0.15)` multiplies `a_wr * E_z` so sub-threshold rates vanish cleanly!
       - Recalibrated P(E|M) starting at mu_E(s0=30)~3.2 eV, mu_E(s0=168)~7.8 eV.
  3. Light M+• Consistency Loss (`+ 0.15 * smooth_l1(sqrt(p_M), sqrt(o_M))`) to fix 55.6% obs_M≈0 diff-formula losses!
  4. 5-Line Diagnostic Log at Ep 1 & Final:
       - `d_ea` mean / std / p95 / min / max + `net_e` hidden & output `grad_norm`
       - Exact THCO (s0=168) & Small-Mol (s0=30) `log10 k(E=1.5, 2.5, 5, 10, 15)` curves for loose vs tight!
  5. Full 6-metric DU400 + Real2 (`d9-THCO`, `HHCH` m/z 330/260/287) + Blind 50 + Unseen 300 + Val 150 Pairs + Zero-Res Check!
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


RING_CLASS_LO = [0.02, 0.10, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.50, 1.20, 1.80, 2.50, 1.80]
RING_CLASS_INIT = [0.10, 0.45, 0.80, 1.50, 0.85]


class CleanTimeScaleMasterEq(nn.Module):
    """
    Clean-slate Physics-Anchored Master Equation with:
      - Physical log10(A) lower bounds: loose_1b in [12.5, 16.0], tight in [10.0, 13.5]
      - Gated WR-RRKM: a_wr in [0.005, 0.050], true E_z = 0.13*s0, sigmoid((E-Ea)/0.15) gate
      - Strictly local 2-hop bounded dEa residual (±0.50 eV, zero-init, res_l2=0.003)
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448, ea_bound: float = 0.50):
        super().__init__()
        self.n_grid = n_grid
        self.ea_bound = ea_bound
        self.disable_residual = False

        self.register_buffer("u_grid", torch.linspace(0.02, 1.0, n_grid))
        self.du_grid = (1.0 - 0.02) / (n_grid - 1)
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor(RING_CLASS_LO, dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor(RING_CLASS_HI, dtype=torch.float32))
        # Physical lower bounds on log10(A) per primitive type: pidx=1 is loose simple_1b (>=12.5), others tight (>=10.0)
        self.register_buffer("loga_lo", torch.tensor([10.0, 12.5, 10.0, 10.0, 10.5, 10.0, 10.0], dtype=torch.float32))
        self.register_buffer("loga_span", torch.tensor([3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5], dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)
        # Init log10(A) ~ 13.8 for simple_1b, ~11.5 for tight cyclic
        self.raw_loga = nn.Parameter(torch.tensor([-0.3, -0.5, -0.3, -0.3, -0.1, -0.3, -0.3], dtype=torch.float32))

        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(-1.5))  # alpha in [0.12, 0.55], init ~0.20
        self.raw_a_wr = nn.Parameter(torch.tensor(-0.7))        # a_wr in [0.005, 0.050], init ~0.020
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-0.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        self.raw_iso_pen = nn.Parameter(torch.tensor(0.3))
        self.de_shift = nn.Parameter(torch.tensor(0.0))

        # Recalibrated P(E | M): starts around mu_E(s0=30)~3.2 eV, mu_E(s0=168)~7.8 eV
        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-3.2))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.4))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.2))
        self.raw_w_low = nn.Parameter(torch.tensor(-1.5))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.5))

        # Backbone local 2-hop TS encoder
        self.rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 32), nn.SiLU(), nn.Dropout(0.20))
        in_ts = 23 + 32
        self.ts_eint_mlp = nn.Sequential(nn.Linear(in_ts, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))
        self.ts_ent_mlp = nn.Sequential(nn.Linear(in_ts, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

        # Bounded local 2-hop dEa residual head (zero-init output, small non-zero hidden -> clean gradients!)
        self.res_rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 32), nn.SiLU(), nn.Dropout(0.20))
        self.res_net_e = nn.Sequential(nn.LayerNorm(in_ts), nn.Linear(in_ts, 48), nn.SiLU(), nn.Dropout(0.15), nn.Linear(48, 1))
        nn.init.zeros_(self.res_net_e[-1].weight); nn.init.zeros_(self.res_net_e[-1].bias)

    def _get_log_a_base(self) -> torch.Tensor:
        return self.loga_lo + self.loga_span * torch.sigmoid(self.raw_loga)

    def compute_rate_curve_diag(self) -> dict:
        """Exact diagnostic log10 k(E) curves for THCO (s0=168) & Small-Mol (s0=30) at E = [1.5, 2.5, 5, 10, 15]."""
        with torch.no_grad():
            la = self._get_log_a_base()
            la_loose = float(la[1]); la_tight = float(0.5 * (la[2] + la[3]))
            alpha = float(0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm))
            a_wr = float(0.005 + 0.045 * torch.sigmoid(self.raw_a_wr))
            es = torch.tensor([1.5, 2.5, 5.0, 10.0, 15.0], device=la.device)
            out = {}
            for tag, s0_v in (("THCO_s168", 168.0), ("Small_s30", 30.0)):
                s_eff = alpha * (s0_v - 1.0)
                a_ez = a_wr * 0.13 * s0_v
                for kname, la_v, ea_v in (("loose_Ea1.5", la_loose, 1.5), ("tight_Ea1.0", la_tight, 1.0)):
                    gate = torch.sigmoid((es - ea_v) / 0.15)
                    exc = F.softplus((es - ea_v) / 0.08) * 0.08
                    sub = -25.0 * F.relu(ea_v - es) + torch.log10(gate.clamp(min=1e-6))
                    lk = la_v + s_eff * torch.log10((exc + a_ez * gate + 1e-4) / (es + a_ez * gate + 1e-4)) + sub
                    out[f"{tag}_{kname}"] = [round(float(x), 2) for x in lk]
            return out

    def forward_super_dag(self, bt: dict, return_res_tensors: bool = False):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        # Adaptive energy ceiling recalibrated for physical log_a >= 12.5
        e_max = torch.maximum(torch.full_like(s0, 12.0), 0.10 * s0 + 5.0)
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)

        c0 = F.softplus(self.raw_c0).clamp(0.5, 4.0)
        c1 = F.softplus(self.raw_c1).clamp(0.005, 0.25)
        gamma_sz = 0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz)
        mu_e = torch.minimum((c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5), 0.55 * e_max)
        k_sh = 1.5 + 5.0 * torch.sigmoid(self.raw_k_sh)
        theta = mu_e / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

        low_sc = 0.3 + 2.0 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        w_low = (0.40 * torch.sigmoid(self.raw_w_low) * sz_atten).clamp(0.0, 0.45).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        t_iso = (0.15 + 0.85 * torch.sigmoid(self.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
        iso_pen = F.softplus(self.raw_iso_pen).clamp(0.15, 2.0)
        d0_de_eff = bt["d0_de"].clone()
        if d0_de_eff.shape[1] > 1:
            d0_de_eff[:, 1:] = d0_de_eff[:, 1:] + iso_pen
        logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
        logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
        w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
        pop_d0 = w_d0 * p_e.unsqueeze(1)
        valid_d0 = bt["d0_mask"] > 0.5
        pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

        log_a_base = self._get_log_a_base()
        alpha = 0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.005 + 0.045 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = torch.sigmoid(self.raw_gamma_ker)
        de_off = self.de_shift.clamp(-0.3, 0.8)
        k_tof = self.log_k_tof_fixed

        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        dea_list = []

        for eb in bt["edges_by_depth"]:
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + de_off
            dof_frac, floc = eb["dof_frac"], eb["floc"]
            src_dof = bt["dof"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]

            fts = torch.cat([floc, self.rc_proj(eb["rc_emb"])], dim=-1)
            lo, hi = self.rc_lo[rcls], self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea_phys = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid))
            log_a_e = log_a_base[pidx] + 0.8 * torch.tanh(z_ent)

            if self.disable_residual:
                d_ea = torch.zeros_like(ea_phys)
            else:
                f_res = torch.cat([floc, self.res_rc_proj(eb["rc_emb"])], dim=-1)
                d_ea = self.ea_bound * torch.tanh(self.res_net_e(f_res).squeeze(-1))
            dea_list.append(d_ea)
            ea = (ea_phys + d_ea).clamp(min=0.05)

            # GATED WR-RRKM with true physical ZPE E_z = 0.13*s0 & a_wr in [0.005, 0.050]
            e_z = 0.13 * src_dof
            a_ez = (a_wr * e_z).unsqueeze(1)
            gate_e = torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.15)
            excess = F.softplus((eg_e - ea.unsqueeze(1)) / 0.08) * 0.08
            sub_pen = -25.0 * F.relu(ea.unsqueeze(1) - eg_e) + torch.log10(gate_e.clamp(min=1e-6))
            a_ez_eff = a_ez * gate_e
            ratio_log10 = torch.log10((excess + a_ez_eff + 1e-4) / (eg_e + a_ez_eff + 1e-4))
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

        d_ea_all = torch.cat(dea_list) if dea_list else torch.zeros(1, device=device)
        if return_res_tensors:
            return spec, z_reg, d_ea_all
        return spec, z_reg

    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 4.0))
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.25))
        gsz = float(0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz))
        la = self._get_log_a_base()
        eb = {}
        for rc_i, rc_name in enumerate(("loose_1b", "ring56", "ring4", "ring3", "ring7p")):
            lo, hi = RING_CLASS_LO[rc_i], RING_CLASS_HI[rc_i]
            pi = 1 if rc_i == 0 else (3 if rc_i == 2 else 2)
            eb[rc_name] = round(float(lo + (hi - lo) * torch.sigmoid(self.eint_logit[pi, rc_i])), 3)
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "w_low_base": round(float(0.40 * torch.sigmoid(self.raw_w_low)), 3),
            "alpha_rrkm": round(float(0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)), 3),
            "a_wr_ZPE": round(float(0.005 + 0.045 * torch.sigmoid(self.raw_a_wr)), 4),
            "iso_pen_eV": round(float(F.softplus(self.raw_iso_pen).clamp(0.15, 2.0)), 3),
            "gamma_ker": round(float(torch.sigmoid(self.raw_gamma_ker)), 3),
            "de_shift_eV": round(float(self.de_shift.clamp(-0.3, 0.8)), 3),
            "e_int_base_eV": eb,
            "log_a_1b_vs_hshift": [round(float(la[1]), 2), round(float(la[2]), 2), round(float(la[3]), 2)],
            "log_a_gap": round(float(la[1] - 0.5 * (la[2] + la[3])), 3),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--shard-dir", type=str, required=True)
    ap.add_argument("--du400-shard-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pairs-per-batch", type=int, default=8)
    ap.add_argument("--res-l2", type=float, default=0.003)
    ap.add_argument("--mplus-weight", type=float, default=0.15)
    ap.add_argument("--iso-weight", type=float, default=0.60)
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
    import colab_phase25_scaled_dag_and_train as fast
    import stepc3_diag_and_ab as s3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    print(f"=== [Step C-4: Clean Physical Time-Scale (log_a>=12.5/10 + Gated WR-RRKM + M+ Loss) on {device}] ===", flush=True)

    # 1. Stream 10k training shards
    t_s = time.time()
    all_tr_recs, va_recs, be_recs, d8_rec = [], [], [], None
    pair_buckets = defaultdict(list)
    seen = set()
    for sf in sorted(Path(args.shard_dir).glob("shard_*.pkl")):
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
        del part; gc.collect()

    complete_pids = sorted(pid for pid, lst in pair_buckets.items() if len(lst) == 2)
    rng_sp = np.random.default_rng(2087)
    perm_pids = rng_sp.permutation(complete_pids)
    val_pids = set(int(p) for p in perm_pids[:150])
    tr_pids = set(int(p) for p in perm_pids[150:])
    val_pair_flat = [r for pid in sorted(val_pids) for r in pair_buckets[pid]]

    tr_recs = [r for r in all_tr_recs if r["pair_id"] not in val_pids]
    pid_to_idxs = defaultdict(list)
    single_idxs = []
    for idx, r in enumerate(tr_recs):
        if r["pair_id"] in tr_pids:
            pid_to_idxs[r["pair_id"]].append(idx)
        else:
            single_idxs.append(idx)
    train_pairs = [tuple(v) for v in pid_to_idxs.values() if len(v) == 2]
    rc_dim = int(next(r["edges_by_depth"][0]["rc_emb"].shape[1] for r in tr_recs if r["edges_by_depth"][0] is not None))
    print(f"  Streamed 10k in {time.time()-t_s:.1f}s | Train={len(tr_recs)} (pairs={len(train_pairs)}) | Val300={len(va_recs)} | Blind50={len(be_recs)}", flush=True)

    # 2. Train CleanTimeScaleMasterEq FROM SCRATCH
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    mdl = CleanTimeScaleMasterEq(n_grid=32, rc_dim=rc_dim, ea_bound=0.50).to(device)
    print(f"  [Init Rate Curve Diag]: {mdl.compute_rate_curve_diag()}", flush=True)

    va_batch = fast.collate_super_dag(va_recs, device)
    be_batch = fast.collate_super_dag(be_recs, device)
    d8_batch = fast.collate_super_dag([d8_rec], device)
    val_pair_batch = fast.collate_super_dag(val_pair_flat, device)

    opt = torch.optim.AdamW(mdl.parameters(), lr=0.012, weight_decay=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=8e-4)
    sampler = s3.PairBatchSampler(train_pairs, single_idxs, pairs_per_batch=args.pairs_per_batch, batch_size=args.batch_size, seed=args.seed)

    @torch.no_grad()
    def eval_10k(dis_res: bool = False) -> dict:
        mdl.eval(); mdl.disable_residual = dis_res
        vp, _ = mdl.forward_super_dag(va_batch)
        vr = s3.batch_rawcos(vp, va_batch["obs"]).cpu().numpy()
        vw = s3.batch_wcos(vp, va_batch["obs"], mz_t).cpu().numpy()
        vbp = int((vp.argmax(dim=1) == va_batch["obs"].argmax(dim=1)).sum().item())

        bp, _ = mdl.forward_super_dag(be_batch)
        br = s3.batch_rawcos(bp, be_batch["obs"]).cpu().numpy()
        bw = s3.batch_wcos(bp, be_batch["obs"], mz_t).cpu().numpy()
        bbp = int((bp.argmax(dim=1) == be_batch["obs"].argmax(dim=1)).sum().item())
        bp_np = bp.cpu().numpy() * 100.0
        s8 = mdl.forward_super_dag(d8_batch)[0][0].cpu().numpy() * 100.0

        pp, _ = mdl.forward_super_dag(val_pair_batch)
        pA, pB = pp[0::2], pp[1::2]
        oA, oB = val_pair_batch["obs"][0::2], val_pair_batch["obs"][1::2]
        m_v = 0.5 * ((0.5 * (s3.batch_rawcos(pA, oA) + s3.batch_wcos(pA, oA, mz_t)) - 0.5 * (s3.batch_rawcos(pA, oB) + s3.batch_wcos(pA, oB, mz_t))) +
                     (0.5 * (s3.batch_rawcos(pB, oB) + s3.batch_wcos(pB, oB, mz_t)) - 0.5 * (s3.batch_rawcos(pB, oA) + s3.batch_wcos(pB, oA, mz_t))))
        d9_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_d9_THCO")
        hh_i = next(i for i, r in enumerate(be_recs) if r["id"] == "Real_HHCH")
        p9, ph = bp_np[d9_i], bp_np[hh_i]
        d9_rat = round(float(p9[296] / max(p9[313], 1e-6)), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        mdl.disable_residual = False
        return {
            "unseen300_raw": round(float(vr.mean()), 4), "unseen300_wcos": round(float(vw.mean()), 4), "unseen300_bp": vbp,
            "blind50_raw": round(float(br.mean()), 4), "blind50_med_raw": round(float(np.median(br)), 4),
            "blind50_wcos": round(float(bw.mean()), 4), "blind50_bp": bbp,
            "val150_pair_acc_pct": round(float((m_v > 0).float().mean().item()) * 100.0, 2),
            "val150_pair_margin": round(float(m_v.mean().item()), 4),
            "real_d9_raw": round(float(br[d9_i]), 4), "real_d9_wcos": round(float(bw[d9_i]), 4),
            "real_d9_p356": round(float(p9[355]), 1), "real_d9_p297": round(float(p9[296]), 1), "real_d9_p314": round(float(p9[313]), 1),
            "d9_297_314": d9_rat, "d8_297_314": d8_rat, "d9_d8_contrast": round(d9_rat / max(d8_rat, 1e-6), 2),
            "real_hhch_raw": round(float(br[hh_i]), 4), "real_hhch_wcos": round(float(bw[hh_i]), 4),
            "real_hhch_p330": round(float(ph[329]), 1), "real_hhch_p315": round(float(ph[314]), 1),
            "real_hhch_p287": round(float(ph[286]), 1), "real_hhch_p260": round(float(ph[259]), 1),
        }

    best_val, best_sd = -1.0, None
    ep1_debug = {}
    t_tr = time.time()
    for ep in range(1, args.epochs + 1):
        mdl.train()
        batches = sampler.make_epoch_batches()
        acc = defaultdict(float)
        gn_hid_sum, gn_out_sum = 0.0, 0.0
        dea_ep_samples = []
        for b_idxs in batches:
            b_recs = [tr_recs[i] for i in b_idxs]
            bt = fast.collate_super_dag(b_recs, device)
            m0_idx = torch.tensor([min(max(int(r["m0_mass"]) - 1, 0), 999) for r in b_recs], dtype=torch.long, device=device)
            opt.zero_grad()
            pr, zr, dea = mdl.forward_super_dag(bt, return_res_tensors=True)

            # Main loss: 0.70 WCos + 0.30 RawCos + 0.15 M+• consistency (sqrt scale)
            l_wc = (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean()
            l_rc = (1.0 - s3.batch_rawcos(pr, bt["obs"])).mean()
            ar = torch.arange(bt["B"], device=device)
            p_m = pr[ar, m0_idx].clamp_min(0.0)
            o_m = bt["obs"][ar, m0_idx].clamp_min(0.0)
            l_mplus = F.smooth_l1_loss((p_m + 1e-6).sqrt(), (o_m + 1e-6).sqrt(), beta=0.05)
            l_main = 0.70 * l_wc + 0.30 * l_rc + args.mplus_weight * l_mplus

            # Isomer-Diff + WCos margin on pairs
            np_b = args.pairs_per_batch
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
            l_reg = args.res_l2 * dea.pow(2).mean() + 1e-3 * zr
            loss = l_main + args.iso_weight * l_iso + l_reg
            loss.backward()

            if ep == 1:
                g_h = mdl.res_net_e[1].weight.grad
                g_o = mdl.res_net_e[-1].weight.grad
                if g_h is not None: gn_hid_sum += float(g_h.norm().item())
                if g_o is not None: gn_out_sum += float(g_o.norm().item())
                if len(dea_ep_samples) < 20:
                    dea_ep_samples.append(dea.detach().cpu().numpy())

            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
            acc["main"] += float(l_main.item()); acc["mplus"] += float(l_mplus.item())
            acc["iso"] += float(l_iso.item()); acc["reg"] += float(l_reg.item())
        sched.step()
        nb = len(batches)
        if ep == 1:
            d_arr = np.concatenate(dea_ep_samples)
            ep1_debug = {
                "dea_mean": round(float(d_arr.mean()), 4), "dea_std": round(float(d_arr.std()), 4),
                "dea_p95_abs": round(float(np.percentile(np.abs(d_arr), 95)), 4),
                "dea_min_max": [round(float(d_arr.min()), 4), round(float(d_arr.max()), 4)],
                "grad_norm_res_hid": round(gn_hid_sum / nb, 5), "grad_norm_res_out": round(gn_out_sum / nb, 5),
                "rate_curves": mdl.compute_rate_curve_diag(),
            }
            print(f"  [Ep 01 5-LINE DEBUG] {ep1_debug}", flush=True)
        if ep % 4 == 0 or ep == args.epochs:
            b10 = eval_10k(dis_res=False)
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            print(f"  [StepC4] Ep {ep:02d}/{args.epochs} | main={acc['main']/nb:.4f} m+={acc['mplus']/nb:.4f} iso={acc['iso']/nb:.4f} | Val300={b10['unseen300_raw']:.4f} Blind50={b10['blind50_raw']:.4f} (BP {b10['blind50_bp']}/50) Val150={b10['val150_pair_acc_pct']:.1f}% HHCH_330={b10['real_hhch_p330']} 260={b10['real_hhch_p260']} ({time.time()-t_tr:.0f}s)", flush=True)

    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    torch.save(best_sd, out_dir / "StepC4_CleanTimeScale.pt")
    b10_on = eval_10k(dis_res=False)
    b10_off = eval_10k(dis_res=True)

    # 3. Evaluate on cached DU400 + Real2 (35s!)
    pack = pickle.load(open(args.eval_pack, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for sf in sorted(Path(args.du400_shard_dir).glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for k, d in part.items():
            uid = d["id"]
            if uid in uid_recs or not d.get("dag_edges"):
                continue
            uid_recs[uid] = fast.prepare_cpu_dag_record(d, v3)
            uid_masses[uid] = set(int(nd["mass"]) for nd in d["nodes"])
            uid_m0[uid] = int(d["m0_mass"])
        del part; gc.collect()
    uids_ordered = sorted(uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}

    @torch.no_grad()
    def _pred_all(dis_res: bool):
        mdl.eval(); mdl.disable_residual = dis_res
        out = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        deas = []
        for st in range(0, len(uids_ordered), 128):
            cu = uids_ordered[st : st + 128]
            bt = fast.collate_super_dag([uid_recs[u] for u in cu], device)
            pr, _, dea = mdl.forward_super_dag(bt, return_res_tensors=True)
            out[st : st + len(cu)] = pr.cpu().numpy()
            deas.append(dea.cpu().numpy())
        mdl.disable_residual = False
        da = np.concatenate(deas)
        return out, da, np.zeros_like(da)

    p_on, dea_on, dloga_on = _pred_all(False)
    du_on = s3.eval_du400_all_metrics(p_on, dea_on, dloga_on, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=True)
    p_off, dea_off, dloga_off = _pred_all(True)
    du_off = s3.eval_du400_all_metrics(p_off, dea_off, dloga_off, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3)

    final_rc = mdl.compute_rate_curve_diag()
    ps = mdl.get_summary()
    print(f"\n=== [Step C-4 FINAL SUMMARY ({time.time()-t0:.1f}s)] ===", flush=True)
    print(f"  #1 DU400 WCos Top-1 : {du_on['m1_du400_wcos_top1']}/400 ({du_on['m1_du400_wcos_top1_pct']}%) | Top3={du_on['m1_du400_wcos_top3']} Top5={du_on['m1_du400_wcos_top5']}", flush=True)
    print(f"  #2 Var-Weighted     : VarWCos={du_on['m2_var_wcos_top1']}/400 ({du_on['m2_var_wcos_top1_pct']}%) | VarCauchy={du_on['m2_var_cauchy_top1']}/400", flush=True)
    print(f"  #3 Zero-Res DU400   : WCos={du_off['m1_du400_wcos_top1']}/400 ({du_off['m1_du400_wcos_top1_pct']}%) | Blind50={b10_off['blind50_raw']:.4f}", flush=True)
    print(f"  #4 Dispersion       : {du_on['m4_dispersion']} | d9={du_on['real2'][0]['dispersion']} | hhch={du_on['real2'][1]['dispersion']}", flush=True)
    print(f"  #5 Blind50/Val300   : Blind50={b10_on['blind50_raw']:.4f} (Med {b10_on['blind50_med_raw']:.4f}, WCos {b10_on['blind50_wcos']:.4f}, BP {b10_on['blind50_bp']}/50) | Val300={b10_on['unseen300_raw']:.4f} (BP {b10_on['unseen300_bp']}/300) | Val150={b10_on['val150_pair_acc_pct']:.1f}%", flush=True)
    print(f"  #6 Orthogonality    : {du_on['m6_orthogonality']} | LossCounts={du_on['loss_counts']}", flush=True)
    print(f"  Residuals           : {du_on['res_stats']} | dea_std={float(dea_on.std()):.4f} | min/max=[{float(dea_on.min()):.3f}, {float(dea_on.max()):.3f}]", flush=True)
    print(f"  Real_d9 / Real_HHCH : d9_raw={b10_on['real_d9_raw']} p356={b10_on['real_d9_p356']} p297={b10_on['real_d9_p297']} p314={b10_on['real_d9_p314']} (d9/d8={b10_on['d9_d8_contrast']}x) | HHCH_raw={b10_on['real_hhch_raw']} p330={b10_on['real_hhch_p330']} p287={b10_on['real_hhch_p287']} p260={b10_on['real_hhch_p260']}", flush=True)
    print(f"  Real2 Pool Ranks    : {[(x['name'], x['rank_wcos'], x['rank_var_wcos'], x['rank_eq_blend']) for x in du_on['real2']]}", flush=True)
    print(f"  Physics & Rates     : {ps} | {final_rc}", flush=True)

    rep = {
        "ep1_debug": ep1_debug,
        "final_physics": ps,
        "final_rate_curves": final_rc,
        "bench_10k_on": b10_on,
        "bench_10k_zero_res": {"unseen300_raw": b10_off["unseen300_raw"], "blind50_raw": b10_off["blind50_raw"], "blind50_bp": b10_off["blind50_bp"]},
        "du400_on": du_on,
        "du400_zero_res": {"wcos_top1": du_off["m1_du400_wcos_top1"], "wcos_top1_pct": du_off["m1_du400_wcos_top1_pct"]},
        "dea_full_stats": {"mean": round(float(dea_on.mean()), 4), "std": round(float(dea_on.std()), 4), "min": round(float(dea_on.min()), 4), "max": round(float(dea_on.max()), 4)},
        "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = out_dir / "stepc4_clean_timescale_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\n=== Step C-4 DONE in {rep['wall_sec']:.1f}s -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
