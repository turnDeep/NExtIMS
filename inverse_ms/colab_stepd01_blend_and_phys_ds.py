r"""
NExtIMS Physics-Anchored Neural QET Master Equation — Step D-0 (30s Complementarity Check) + Step D-1 (Physical dS‡ + Global E_theta Context):
Runs directly on the existing 10k + DU400 atomic shards (ZERO shard rebuild, ~5-6 min total on Colab L4!):
  - Step D-0 (~30s, ZERO training):
      Evaluates 50:50 prediction average of `Ref_C2` + `StepC4b` on cached DU400 (checks if the 17-vs-19
      McNemar complementarity produces a real gain above 41/400!).
  - Step D-1 (~5 min, ZERO residuals, ZERO free DAG-MP):
      Upgrades the pure-physics model (~180k params, LayerNorm + Dropout 0.20) with:
        1. Physical DeltaS‡ & topology features per edge (no hard log_a walls — soft Gaussian prior!):
             - Path degeneracy `ln(g_e)` (count of equivalent same-primitive cleavages from same src)
             - Estimated rotational DOF change `delta_N_rot` (rotors freed on cleavage vs frozen in cyclic TS)
             - Parent RDKit scaffold descriptors (n_rot, n_rings, n_arom_rings, n_aliph_rings, frac_sp3, n_hetero)
        2. Global E_theta Context Diff (NO free DAG-MP!):
             - `h_ion - h_src` (224-dim reaction-center electronic shift)
             - `h_ion - mol_global_ctx` (224-dim product vs whole-molecule E_theta context)
             -> Compressed via LayerNorm + Linear(224->48) + SiLU + Dropout(0.20)
        3. Soft Gaussian prior on `log_a` (allows natural loose-vs-tight separation without wall-pegging!)
           + balanced 50:50 WCos/RawCos + 0.35 Isomer-Diff loss.
        4. Full 4-axis Gate Check vs `Ref_C2`: Blind 50 (0.650+), Unseen 300 (0.560+), d9 p297 (18.5+), DU400 WCos Top-1 + McNemar!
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
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
for _p in (str(_THIS_DIR), str(_THIS_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


RING_CLASS_LO = [0.02, 0.10, 0.35, 0.85, 0.30]
RING_CLASS_HI = [0.50, 1.20, 1.80, 2.50, 1.80]
RING_CLASS_INIT = [0.10, 0.45, 0.80, 1.50, 0.85]


def parent_topo_vec(smi: str) -> np.ndarray:
    """Fast 6-dim parent scaffold topology descriptor (rotors, rings, arom, aliph, sp3, hetero)."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return np.zeros(6, dtype=np.float32)
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(m))
    n_r = float(m.GetRingInfo().NumRings())
    n_ar = float(rdMolDescriptors.CalcNumAromaticRings(m))
    n_al = max(0.0, n_r - n_ar)
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))
    n_het = float(rdMolDescriptors.CalcNumHeteroatoms(m))
    return np.array([
        min(n_rot, 15.0) / 10.0,
        min(n_r, 6.0) / 4.0,
        min(n_ar, 4.0) / 3.0,
        min(n_al, 4.0) / 3.0,
        fsp3,
        min(n_het, 10.0) / 6.0,
    ], dtype=np.float32)


def enrich_cpu_record_d1(rec: dict, dag: dict) -> dict:
    """Attach D-1 physical DeltaS‡ features (ln g_e, delta_N_rot, parent topo) + mol_global_ctx to CPU record."""
    p_topo = parent_topo_vec(dag.get("smi", ""))
    n_rot_p = float(p_topo[0] * 10.0)

    # Compute whole-molecule E_theta context from Depth-0 edges' h_src_2hop (first half of rc_emb!)
    eb0 = rec["edges_by_depth"][0]
    if eb0 is not None and eb0["rc_emb"].shape[0] > 0:
        half = eb0["rc_emb"].shape[1] // 2
        mol_ctx = eb0["rc_emb"][:, :half].astype(np.float32).mean(axis=0).astype(np.float16)  # (224,)
    else:
        mol_ctx = np.zeros(224, dtype=np.float16)
    rec["mol_ctx"] = mol_ctx

    for d_lv, eb in enumerate(rec["edges_by_depth"]):
        if eb is None:
            continue
        E = len(eb["src"])
        # Path degeneracy g_e: count of edges sharing (src, pidx, rcls) -> ln(g_e)
        cnts = Counter(zip(eb["src"].tolist(), eb["pidx"].tolist(), eb["rcls"].tolist()))
        ln_g = np.array([math.log(max(1, cnts[(int(s), int(p), int(rc))])) for s, p, rc in zip(eb["src"], eb["pidx"], eb["rcls"])], dtype=np.float32)

        # Estimated delta_N_rot: loose acyclic cleavage frees rotors (+1..+2), cyclic TS freezes (ts_ring - 2) rotors!
        # rcls: 0=loose_1b, 1=5/6-ring, 2=4-ring, 3=3-ring, 4=7+-ring
        rot_freeze = np.where(eb["rcls"] == 0, 1.5, np.where(eb["rcls"] == 1, -3.0, np.where(eb["rcls"] == 2, -2.0, np.where(eb["rcls"] == 3, -1.5, -4.0)))).astype(np.float32)
        d_nrot = (rot_freeze / 4.0) * (1.0 + 0.15 * min(n_rot_p, 10.0))

        # 8-dim physical DeltaS‡ + scaffold vector per edge: [ln_g, d_nrot, p_topo (6)]
        p_mat = np.broadcast_to(p_topo[None, :], (E, 6))
        ds_feat = np.concatenate([ln_g[:, None], d_nrot[:, None], p_mat], axis=1).astype(np.float32)
        eb["floc_d1"] = np.concatenate([eb["floc"], ds_feat], axis=1).astype(np.float32)  # 23 + 8 = 31-dim!
    return rec


def collate_super_dag_d1(recs: List[dict], fast_mod, device: torch.device) -> dict:
    bt = fast_mod.collate_super_dag(recs, device)
    mol_ctx = np.stack([r["mol_ctx"].astype(np.float32) for r in recs], axis=0)  # (B, 224)
    bt["mol_ctx"] = torch.from_numpy(mol_ctx).to(device)
    for d_lv in range(3):
        eb_b = bt["edges_by_depth"][d_lv]
        if eb_b is not None:
            fl_list = [r["edges_by_depth"][d_lv]["floc_d1"] for r in recs if r["edges_by_depth"][d_lv] is not None]
            eb_b["floc_d1"] = torch.from_numpy(np.vstack(fl_list)).to(device)
    return bt


class StepD1PhysDeltaSMasterEq(nn.Module):
    """
    Step D-1 Pure-Physics Master Equation (ZERO edge residuals, ZERO free DAG-MP, ~180k params):
      - Per-edge physical DeltaS‡ (ln g_e, delta_N_rot, parent scaffold topology) + soft Gaussian log_a prior!
      - Global E_theta context diff: [h_src, h_ion, h_ion - h_src, h_ion - mol_global_ctx]!
      - Unpegged physical parameters (based on Ref_C2/Step B's balanced 0.650+ backbone!).
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448):
        super().__init__()
        self.n_grid = n_grid
        self.half_dim = rc_dim // 2
        self.register_buffer("u_grid", torch.linspace(0.02, 1.0, n_grid))
        self.du_grid = (1.0 - 0.02) / (n_grid - 1)
        self.register_buffer("log_k_tof_fixed", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("rc_lo", torch.tensor(RING_CLASS_LO, dtype=torch.float32))
        self.register_buffer("rc_hi", torch.tensor(RING_CLASS_HI, dtype=torch.float32))
        # Soft Gaussian prior centers for log10(A) (NO hard walls!)
        self.register_buffer("log_a_prior", torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        init_frac = torch.zeros((7, 5), dtype=torch.float32)
        for rc_i in range(5):
            f = (RING_CLASS_INIT[rc_i] - RING_CLASS_LO[rc_i]) / (RING_CLASS_HI[rc_i] - RING_CLASS_LO[rc_i])
            init_frac[:, rc_i] = float(np.log(f / (1.0 - f)))
        self.eint_logit = nn.Parameter(init_frac)
        self.log_a = nn.Parameter(torch.tensor([11.5, 13.8, 11.2, 11.2, 11.8, 11.2, 11.2], dtype=torch.float32))

        self.raw_alpha_rrkm = nn.Parameter(torch.tensor(-0.6))
        self.raw_a_wr = nn.Parameter(torch.tensor(-0.5))
        self.raw_gamma_ker = nn.Parameter(torch.tensor(-0.5))
        self.raw_iso_temp = nn.Parameter(torch.tensor(0.0))
        self.raw_iso_pen = nn.Parameter(torch.tensor(0.0))
        self.de_shift = nn.Parameter(torch.tensor(0.10))

        self.raw_c0 = nn.Parameter(torch.tensor(1.5))
        self.raw_c1 = nn.Parameter(torch.tensor(-2.5))
        self.raw_gamma_sz = nn.Parameter(torch.tensor(0.5))
        self.raw_k_sh = nn.Parameter(torch.tensor(0.5))
        self.raw_w_low = nn.Parameter(torch.tensor(-1.5))
        self.raw_low_scale = nn.Parameter(torch.tensor(-0.2))

        # Upgraded local + global-diff E_theta encoders (~180k params total, strong LayerNorm + Dropout 0.20!)
        self.rc_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 64), nn.SiLU(), nn.Dropout(0.20))
        self.diff_proj = nn.Sequential(nn.LayerNorm(rc_dim), nn.Linear(rc_dim, 64), nn.SiLU(), nn.Dropout(0.20))
        in_ts = 31 + 64 + 64  # 159-dim!

        self.ts_eint_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.ts_ent_mlp = nn.Sequential(
            nn.LayerNorm(in_ts), nn.Linear(in_ts, 128), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.ts_eint_mlp[-1].weight); nn.init.zeros_(self.ts_eint_mlp[-1].bias)
        nn.init.zeros_(self.ts_ent_mlp[-1].weight); nn.init.zeros_(self.ts_ent_mlp[-1].bias)

    def forward_super_dag(self, bt: dict):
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

        alpha = 0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)
        a_wr = 0.02 + 0.12 * torch.sigmoid(self.raw_a_wr)
        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off = self.de_shift.clamp(-0.3, 0.8)
        k_tof = self.log_k_tof_fixed

        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]  # (B, H)

        for eb in bt["edges_by_depth"]:
            if eb is None:
                continue
            src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
            de = eb["de"] + de_off
            dof_frac = eb["dof_frac"]
            src_dof = bt["dof"][src]
            eg_e = e_grid[emol]
            emax_e = e_max[emol]

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)  # (E, 448)
            fts = torch.cat([eb["floc_d1"], self.rc_proj(rc), self.diff_proj(h_diff_pair)], dim=-1)  # (E, 159)

            lo, hi = self.rc_lo[rcls], self.rc_hi[rcls]
            e_int_base = lo + (hi - lo) * torch.sigmoid(self.eint_logit[pidx, rcls])
            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
            four_e = 4.0 * e_int_e
            mid = e_int_e * (1.0 + de / four_e) ** 2
            ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid)).clamp(min=0.05)

            # Per-edge physical DeltaS‡ modulation (up to ±1.8 decades + explicit statistical ln(g_e)/ln(10)!)
            ln_g_dec = eb["floc_d1"][:, 23] / math.log(10.0)
            log_a_e = self.log_a[pidx] + ln_g_dec + 1.8 * torch.tanh(z_ent)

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
        loga_prior_loss = 1e-3 * (self.log_a - self.log_a_prior).pow(2).mean()
        return spec, z_reg, loga_prior_loss

    def get_summary(self) -> dict:
        c0 = float(F.softplus(self.raw_c0).clamp(0.5, 5.0))
        c1 = float(F.softplus(self.raw_c1).clamp(0.005, 0.35))
        gsz = float(0.4 + 0.8 * torch.sigmoid(self.raw_gamma_sz))
        eb = {}
        for rc_i, rc_name in enumerate(("loose_1b", "ring56", "ring4", "ring3", "ring7p")):
            lo, hi = RING_CLASS_LO[rc_i], RING_CLASS_HI[rc_i]
            pi = 1 if rc_i == 0 else (3 if rc_i == 2 else 2)
            eb[rc_name] = round(float(lo + (hi - lo) * torch.sigmoid(self.eint_logit[pi, rc_i])), 3)
        return {
            "log_k_tof_FIXED": 5.0,
            "mu_E_small(s0=30)": round(c0 + c1 * (30.0 ** gsz), 2),
            "mu_E_THCO(s0=168)": round(c0 + c1 * (168.0 ** gsz), 2),
            "w_low_base": round(float(0.45 * torch.sigmoid(self.raw_w_low)), 3),
            "alpha_rrkm": round(float(0.12 + 0.43 * torch.sigmoid(self.raw_alpha_rrkm)), 3),
            "a_wr_ZPE": round(float(0.02 + 0.12 * torch.sigmoid(self.raw_a_wr)), 4),
            "iso_pen_eV": round(float(F.softplus(self.raw_iso_pen).clamp(0.15, 2.0)), 3),
            "gamma_ker": round(float(0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)), 3),
            "de_shift_eV": round(float(self.de_shift.clamp(-0.3, 0.8)), 3),
            "e_int_base_eV": eb,
            "log_a_1b_vs_hshift": [round(float(self.log_a[1]), 2), round(float(self.log_a[2]), 2), round(float(self.log_a[3]), 2)],
            "log_a_gap": round(float(self.log_a[1] - 0.5 * (self.log_a[2] + self.log_a[3])), 3),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--shard-dir", type=str, required=True)
    ap.add_argument("--du400-shard-dir", type=str, required=True)
    ap.add_argument("--eval-pack", type=str, required=True)
    ap.add_argument("--stepc2-ckpt", type=str, required=True)
    ap.add_argument("--stepc4b-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pairs-per-batch", type=int, default=8)
    ap.add_argument("--iso-weight", type=float, default=0.35)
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
    import colab_stepc12_phase3_residual_contrast as sc
    import stepc3_diag_and_ab as s3
    import colab_stepc4b_pure_physics as c4b

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    print(f"=== [Step D-0 (30s Blend) + Step D-1 (Physical DeltaS‡ + Global E_theta Diff) on {device}] ===", flush=True)

    # Load DU400 shards once (enriched for D-1 as well!)
    pack = pickle.load(open(args.eval_pack, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for sf in sorted(Path(args.du400_shard_dir).glob("shard_*.pkl")):
        part = pickle.load(open(sf, "rb"))
        for k, d in part.items():
            uid = d["id"]
            if uid in uid_recs or not d.get("dag_edges"):
                continue
            rec = fast.prepare_cpu_dag_record(d, v3)
            uid_recs[uid] = enrich_cpu_record_d1(rec, d)
            uid_masses[uid] = set(int(nd["mass"]) for nd in d["nodes"])
            uid_m0[uid] = int(d["m0_mass"])
        del part; gc.collect()
    uids_ordered = sorted(uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    rc_dim = int(next(r["edges_by_depth"][0]["rc_emb"].shape[1] for r in uid_recs.values() if r["edges_by_depth"][0] is not None))

    # ==================================================================================
    # STEP D-0: 30-SECOND ZERO-TRAINING COMPLEMENTARITY CHECK (`Ref_C2 + Step C-4b` 50:50)
    # ==================================================================================
    t_d0 = time.time()
    m_c2 = sc.Phase3BoundedResidualMasterEq(fast.RingAwarePhase25MasterEq(32, True, rc_dim), rc_dim, 0.50).to(device)
    m_c2.load_state_dict(torch.load(args.stepc2_ckpt, map_location=device, weights_only=True), strict=True)
    p_c2, _, _ = s3.predict_uid_spectra(m_c2, uids_ordered, uid_recs, fast, device, disable_res=False)

    m_4b = c4b.PurePhysicsBandMasterEq(32, rc_dim).to(device)
    m_4b.load_state_dict(torch.load(args.stepc4b_ckpt, map_location=device, weights_only=True), strict=True)
    m_4b.eval()
    p_4b = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 128):
            cu = uids_ordered[st : st + 128]
            bt = fast.collate_super_dag([uid_recs[u] for u in cu], device)
            p_4b[st : st + len(cu)] = m_4b.forward_super_dag(bt)[0].cpu().numpy()

    p_blend = 0.5 * p_c2 + 0.5 * p_4b
    z0 = np.zeros(1, dtype=np.float32)
    du_blend = s3.eval_du400_all_metrics(p_blend, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3)
    print(f"\n=== [STEP D-0: Ref_C2 + StepC4b 50:50 Blend ({time.time()-t_d0:.1f}s)] ===", flush=True)
    print(f"  Blend DU400 WCos Top-1 : {du_blend['m1_du400_wcos_top1']}/400 ({du_blend['m1_du400_wcos_top1_pct']}%) vs Ref_C2=41 & C4b=39 | Top3={du_blend['m1_du400_wcos_top3']} Top5={du_blend['m1_du400_wcos_top5']} | VarWCos={du_blend['m2_var_wcos_top1']}", flush=True)
    print(f"  Blend Orthogonality    : {du_blend['m6_orthogonality']} | LossCounts={du_blend['loss_counts']}", flush=True)
    del m_c2, m_4b, p_4b; torch.cuda.empty_cache()

    # ==================================================================================
    # STEP D-1: PHYSICAL DeltaS‡ + GLOBAL E_theta CONTEXT DIFF (ZERO RESIDUALS, ~180k PARAMS)
    # ==================================================================================
    print("\n=== [STEP D-1: Loading & Enriching 10k Shards with Physical DeltaS‡ + Global Context] ===", flush=True)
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
            rec = enrich_cpu_record_d1(fast.prepare_cpu_dag_record(d, v3), d)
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
    print(f"  Enriched 10k in {time.time()-t_s:.1f}s | Train={len(tr_recs)} (pairs={len(train_pairs)}) | Val300={len(va_recs)} | Blind50={len(be_recs)}", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    mdl = StepD1PhysDeltaSMasterEq(n_grid=32, rc_dim=rc_dim).to(device)
    print(f"  StepD1 Params: {sum(p.numel() for p in mdl.parameters()):,}", flush=True)

    va_batch = collate_super_dag_d1(va_recs, fast, device)
    be_batch = collate_super_dag_d1(be_recs, fast, device)
    d8_batch = collate_super_dag_d1([d8_rec], fast, device)
    val_pair_batch = collate_super_dag_d1(val_pair_flat, fast, device)

    opt = torch.optim.AdamW(mdl.parameters(), lr=0.010, weight_decay=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=6e-4)
    sampler = s3.PairBatchSampler(train_pairs, single_idxs, pairs_per_batch=args.pairs_per_batch, batch_size=args.batch_size, seed=args.seed)

    @torch.no_grad()
    def eval_10k_d1() -> dict:
        mdl.eval()
        vp, _, _ = mdl.forward_super_dag(va_batch)
        vr = s3.batch_rawcos(vp, va_batch["obs"]).cpu().numpy()
        vw = s3.batch_wcos(vp, va_batch["obs"], mz_t).cpu().numpy()
        vbp = int((vp.argmax(dim=1) == va_batch["obs"].argmax(dim=1)).sum().item())

        bp, _, _ = mdl.forward_super_dag(be_batch)
        br = s3.batch_rawcos(bp, be_batch["obs"]).cpu().numpy()
        bw = s3.batch_wcos(bp, be_batch["obs"], mz_t).cpu().numpy()
        bbp = int((bp.argmax(dim=1) == be_batch["obs"].argmax(dim=1)).sum().item())
        bp_np = bp.cpu().numpy() * 100.0
        s8 = mdl.forward_super_dag(d8_batch)[0][0].cpu().numpy() * 100.0

        pp, _, _ = mdl.forward_super_dag(val_pair_batch)
        pA, pB = pp[0::2], pp[1::2]
        oA, oB = val_pair_batch["obs"][0::2], val_pair_batch["obs"][1::2]
        m_v = 0.5 * ((0.5 * (s3.batch_rawcos(pA, oA) + s3.batch_wcos(pA, oA, mz_t)) - 0.5 * (s3.batch_rawcos(pA, oB) + s3.batch_wcos(pA, oB, mz_t))) +
                     (0.5 * (s3.batch_rawcos(pB, oB) + s3.batch_wcos(pB, oB, mz_t)) - 0.5 * (s3.batch_rawcos(pB, oA) + s3.batch_wcos(pB, oA, mz_t))))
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
            "val150_pair_margin": round(float(m_v.mean().item()), 4),
            "real_d9_raw": round(float(br[d9_i]), 4), "real_d9_wcos": round(float(bw[d9_i]), 4),
            "real_d9_p356": round(float(p9[355]), 1), "real_d9_p297": round(float(p9[296]), 1), "real_d9_p314": round(float(p9[313]), 1),
            "d9_297_314": d9_rat, "d8_297_314": d8_rat, "d9_d8_contrast": round(d9_rat / max(d8_rat, 1e-6), 2),
            "real_hhch_raw": round(float(br[hh_i]), 4), "real_hhch_wcos": round(float(bw[hh_i]), 4),
            "real_hhch_p330": round(float(ph[329]), 1), "real_hhch_p315": round(float(ph[314]), 1),
            "real_hhch_p287": round(float(ph[286]), 1), "real_hhch_p260": round(float(ph[259]), 1),
        }

    best_val, best_sd = -1.0, None
    t_tr = time.time()
    for ep in range(1, args.epochs + 1):
        mdl.train()
        batches = sampler.make_epoch_batches()
        acc_m, acc_i = 0.0, 0.0
        for b_idxs in batches:
            bt = collate_super_dag_d1([tr_recs[i] for i in b_idxs], fast, device)
            opt.zero_grad()
            pr, zr, l_prior = mdl.forward_super_dag(bt)
            l_wc = (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean()
            l_rc = (1.0 - s3.batch_rawcos(pr, bt["obs"])).mean()
            l_main = 0.50 * l_wc + 0.50 * l_rc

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
            loss = l_main + args.iso_weight * l_iso + 1e-3 * zr + l_prior
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
            acc_m += float(l_main.item()); acc_i += float(l_iso.item())
        sched.step()
        if ep % 4 == 0 or ep == args.epochs:
            b10 = eval_10k_d1()
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            print(f"  [StepD1] Ep {ep:02d}/{args.epochs} | main={acc_m/len(batches):.4f} iso={acc_i/len(batches):.4f} | Val300={b10['unseen300_raw']:.4f} (BP {b10['unseen300_bp']}) Blind50={b10['blind50_raw']:.4f} (WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | Val150={b10['val150_pair_acc_pct']:.1f}% d9_297={b10['real_d9_p297']} ({time.time()-t_tr:.0f}s)", flush=True)

    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    torch.save(best_sd, out_dir / "StepD1_PhysDeltaS_GlobalCtx.pt")
    b10_d1 = eval_10k_d1()

    # Evaluate Step D-1 on DU400 + Exact McNemar vs Ref_C2!
    mdl.eval()
    p_d1 = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(uids_ordered), 128):
            cu = uids_ordered[st : st + 128]
            bt = collate_super_dag_d1([uid_recs[u] for u in cu], fast, device)
            p_d1[st : st + len(cu)] = mdl.forward_super_dag(bt)[0].cpu().numpy()
    du_d1 = s3.eval_du400_all_metrics(p_d1, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=True)

    n10, n01, n11 = 0, 0, 0
    for r in du400:
        obs = r["obs_f16"].astype(np.float32)
        cands = r["cands"]
        Pd = np.zeros((len(cands), 1000), dtype=np.float32)
        P2 = np.zeros((len(cands), 1000), dtype=np.float32)
        for ci, c in enumerate(cands):
            if c["uid"] in uid_to_pos:
                Pd[ci] = p_d1[uid_to_pos[c["uid"]]]
                P2[ci] = p_c2[uid_to_pos[c["uid"]]]
        sd1 = s3.score_pool_variance_weighted(Pd, obs, s3.M_AXIS_NP)["s_wcos"]
        sc2 = s3.score_pool_variance_weighted(P2, obs, s3.M_AXIS_NP)["s_wcos"]
        okd = cands[int(np.argmax(sd1))]["ik14"] == r["truth_ik"]
        ok2 = cands[int(np.argmax(sc2))]["ik14"] == r["truth_ik"]
        if okd and not ok2: n10 += 1
        elif ok2 and not okd: n01 += 1
        elif okd and ok2: n11 += 1
    mcnemar_d1 = {
        "d1_top1": n11 + n10, "ref_c2_top1": n11 + n01,
        "d1_win_c2_miss (n10)": n10, "c2_win_d1_miss (n01)": n01, "both_win (n11)": n11,
        "mcnemar_exact_p": c4b.mcnemar_exact_p(n10, n01),
    }

    ps = mdl.get_summary()
    print(f"\n=== [STEP D-1 FINAL SUMMARY ({time.time()-t0:.1f}s)] ===", flush=True)
    print(f"  DU400 WCos Top-1 : {du_d1['m1_du400_wcos_top1']}/400 ({du_d1['m1_du400_wcos_top1_pct']}%) | Top3={du_d1['m1_du400_wcos_top3']} Top5={du_d1['m1_du400_wcos_top5']} | VarWCos={du_d1['m2_var_wcos_top1']}", flush=True)
    print(f"  McNemar vs Ref_C2: {mcnemar_d1}", flush=True)
    print(f"  Blind50/Val300   : Blind50 Raw={b10_d1['blind50_raw']:.4f} (Med {b10_d1['blind50_med_raw']:.4f}, WCos {b10_d1['blind50_wcos']:.4f}, BP {b10_d1['blind50_bp']}/50) | Val300={b10_d1['unseen300_raw']:.4f} (BP {b10_d1['unseen300_bp']}/300) | Val150={b10_d1['val150_pair_acc_pct']:.1f}%", flush=True)
    print(f"  Orthogonality    : {du_d1['m6_orthogonality']} | LossCounts={du_d1['loss_counts']}", flush=True)
    print(f"  Real_d9 / HHCH   : d9 Raw={b10_d1['real_d9_raw']} p356={b10_d1['real_d9_p356']} p297={b10_d1['real_d9_p297']} p314={b10_d1['real_d9_p314']} (d9/d8={b10_d1['d9_d8_contrast']}x) | HHCH Raw={b10_d1['real_hhch_raw']} p330={b10_d1['real_hhch_p330']} p287={b10_d1['real_hhch_p287']} p260={b10_d1['real_hhch_p260']}", flush=True)
    print(f"  Real2 Ranks      : {[(x['name'], x['rank_wcos'], x['rank_var_wcos'], x['rank_eq_blend']) for x in du_d1['real2']]}", flush=True)
    print(f"  Physics          : {ps}", flush=True)

    rep = {
        "step_d0_blend_ref_c2_plus_c4b": du_blend,
        "step_d1_phys_deltas_global_ctx": {
            "n_params": sum(p.numel() for p in mdl.parameters()),
            "final_physics": ps, "mcnemar_vs_ref_c2": mcnemar_d1,
            "bench_10k": b10_d1, "du400": du_d1,
        },
        "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = out_dir / "stepd01_report.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\n=== Step D-0 + D-1 ALL DONE in {rep['wall_sec']:.1f}s -> {rep_p} ===", flush=True)


if __name__ == "__main__":
    main()
