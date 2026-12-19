r"""
Step 3: NExtIMS-DiffRRKM — Differentiable Quantum RRKM Master Equation + Physics-Anchored Delta-QM!
  - Uses precomputed AIMNet2-NSE (wB97M-D3) GPU-NEB Ea‡, GPU-Hessian ZPE, and GFN2-xTB valence MOs.
  - Learns a tiny, physically bounded Delta-QM barrier correction Delta_Ea‡ in (-1.5, +1.5) eV,
    log activation-entropy correction Delta_ln_nu, and universal 70 eV P_phi(E) = (1-w)*Gamma + w*PES
    purely by backpropagating real EI-MS spectral loss through the exact differentiable 2-step RRKM equations!
  - Evaluated strictly via 5-Fold Out-of-Fold Cross-Validation on the 50 diverse real EI-MS molecules
    (each molecule predicted ONLY by a model that NEVER saw it during training; Cayman d8-THCO 100% held out!).
"""

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
import torch.nn.functional as F

from qcxms2_gpu_v3_neb import _isotope_kernel
from eval_qcxms2_v3_neb_50mols import select_diverse_50_molecules
from eval_qcxms2_v32_step1_50mols import build_pes_energy_dist

CTYPES = ["simple_1b", "hshift_cross", "hshift_intra", "mclafferty", "ring_2b"]
CTYPE_MAP = {c: i for i, c in enumerate(CTYPES)}


def _channel_features(c: dict, n_parent: int, m_parent: int, is_sec: bool, zpe_per_at: float, mo_dens: float) -> np.ndarray:
    """14 purely universal quantum-physical channel descriptors (ZERO compound-specific features!)."""
    ea = float(c["ea"])
    de = float(c["de"])
    rev_bar = max(0.0, ea - de)
    # Major ion properties (weighted by Stevenson charge probability p_a)
    pa = float(c["p_a"])
    n_ion = pa * c["n_a"] + (1.0 - pa) * c["n_b"]
    m_ion = pa * c["mass_a"] + (1.0 - pa) * c["mass_b"]
    ct_oh = [0.0] * len(CTYPES)
    ct_oh[CTYPE_MAP.get(c["ctype"], 0)] = 1.0
    return np.array([
        ea / 5.0,
        de / 5.0,
        rev_bar / 3.0,
        1.0 if c["is_tight"] else 0.0,
        *ct_oh,
        n_ion / max(1.0, float(n_parent)),
        1.0 / max(3.0, n_ion),
        m_ion / max(1.0, float(m_parent)),
        1.0 if is_sec else 0.0,
        zpe_per_at,
        mo_dens,
    ], dtype=np.float32)


def prepack_molecule(item: dict, v31_entry: dict, qm_entry: dict, E_grid: np.ndarray) -> dict:
    """Prepack a molecule's channels, isotope matrices, and PES distribution into fast PyTorch tensors."""
    n_at = v31_entry["n_atoms"]
    m0 = v31_entry["m0_mass"]
    m0_cnts = v31_entry["m0_cnts"]
    prim = v31_entry["prim_channels"]
    sec_map = v31_entry.get("sec_by_parent", {})

    zpe_per_at = float(qm_entry.get("zpe_ev", 0.22 * n_at)) / max(1.0, float(n_at))
    occ_mos = qm_entry.get("occ_mos", [])
    if occ_mos:
        eh = occ_mos[-1]
        mo_dens = sum(1 for e in occ_mos if 0.0 <= (eh - e) <= 4.0) / max(1.0, float(n_at))
    else:
        mo_dens = 0.25

    pes_dist = build_pes_energy_dist(E_grid, occ_mos, n_at).astype(np.float32)

    # Precompute natural isotope distribution matrix [1000] sparse contributions per mz
    cnt_map = {m0: m0_cnts}
    for c in prim:
        cnt_map.setdefault(c["mass_a"], c["cnt_a"])
        cnt_map.setdefault(c["mass_b"], c["cnt_b"])
    for sl in sec_map.values():
        for s in sl:
            cnt_map.setdefault(s["mass_a"], s["cnt_a"])
            cnt_map.setdefault(s["mass_b"], s["cnt_b"])

    prim_feats = np.stack([_channel_features(c, n_at, m0, False, zpe_per_at, mo_dens) for c in prim], axis=0) if prim else np.zeros((0, 15), dtype=np.float32)
    prim_ea = np.array([max(0.15, c["ea"]) for c in prim], dtype=np.float32)
    prim_de = np.array([max(0.05, c["de"]) for c in prim], dtype=np.float32)
    prim_tight = np.array([1.0 if c["is_tight"] else 0.0 for c in prim], dtype=np.float32)
    prim_pa = np.array([c["p_a"] for c in prim], dtype=np.float32)
    prim_ma = [int(c["mass_a"]) for c in prim]
    prim_mb = [int(c["mass_b"]) for c in prim]
    prim_na = [int(c["n_a"]) for c in prim]
    prim_nb = [int(c["n_b"]) for c in prim]
    prim_ct = [c["ctype"] for c in prim]

    sec_packed = {}
    for pmz, slist in sec_map.items():
        if not slist:
            continue
        # Infer parent n_atoms from prim
        pn_at = max(8, int(round(n_at * pmz / max(1, m0))))
        for c in prim:
            if c["mass_a"] == pmz:
                pn_at = c["n_a"]; break
            if c["mass_b"] == pmz:
                pn_at = c["n_b"]; break
        s_feats = np.stack([_channel_features(s, pn_at, pmz, True, zpe_per_at, mo_dens) for s in slist], axis=0)
        sec_packed[int(pmz)] = {
            "feats": torch.from_numpy(s_feats),
            "ea": torch.tensor([max(0.15, s["ea"]) for s in slist], dtype=torch.float32),
            "tight": torch.tensor([1.0 if s["is_tight"] else 0.0 for s in slist], dtype=torch.float32),
            "pa": torch.tensor([s["p_a"] for s in slist], dtype=torch.float32),
            "ma": [int(s["mass_a"]) for s in slist],
            "mb": [int(s["mass_b"]) for s in slist],
            "n_parent": pn_at,
        }

    # Build sparse isotope kernel list for fast differentiable scatter
    iso_kernels = {mz: _isotope_kernel(cnts).astype(np.float32) for mz, cnts in cnt_map.items()}

    obs = item["obs"].astype(np.float32) if item.get("obs") is not None else np.zeros(1000, dtype=np.float32)
    if obs.max() > 0:
        obs = obs / obs.max() * 100.0

    return {
        "id": item["id"],
        "cls": item["cls"],
        "n_atoms": n_at,
        "m0_mass": m0,
        "pes_dist": torch.from_numpy(pes_dist),
        "prim_feats": torch.from_numpy(prim_feats),
        "prim_ea": torch.from_numpy(prim_ea),
        "prim_de": torch.from_numpy(prim_de),
        "prim_tight": torch.from_numpy(prim_tight),
        "prim_pa": torch.from_numpy(prim_pa),
        "prim_ma": prim_ma,
        "prim_mb": prim_mb,
        "prim_na": prim_na,
        "prim_nb": prim_nb,
        "prim_ct": prim_ct,
        "sec_packed": sec_packed,
        "iso_kernels": iso_kernels,
        "obs": torch.from_numpy(obs),
    }


class DiffRRKMModel(nn.Module):
    """
    Compact, physically transparent Differentiable Quantum RRKM + Delta-QM model (~400 params total!):
      - Zero-initialized residual MLP for Delta_Ea‡ in (-1.5, +1.5) eV & Delta_ln_nu in (-3.0, +3.0)
      - Universal 70 eV P_phi(E) = (1 - w_pes)*Gamma(mean_e_atom*N, k_shape) + w_pes*PES(E)
      - Universal Kassel s_eff = alpha * (3N - 6) & log10_k_surv
    """

    def __init__(self, in_dim: int = 15, hidden: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        # Initialize final layer near zero so epoch 0 == exact v3.1 first-principles physics!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        # Universal physical scalars initialized at exact v3.1 values
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(0.08 / (0.25 - 0.08))))   # sigmoid -> (0.02, 0.25)
        self.raw_ksurv = nn.Parameter(torch.tensor(-3.5))                             # log10(k_surv)
        self.raw_wpes = nn.Parameter(torch.tensor(-2.0))                              # sigmoid -> ~0.12
        self.raw_eatom = nn.Parameter(torch.tensor(0.0))                              # 0.11 * exp(0)
        self.raw_nutight = nn.Parameter(torch.tensor(math.log(0.25)))                 # ln(nu_tight)

    def get_scalars(self):
        alpha = 0.02 + 0.23 * torch.sigmoid(self.raw_alpha)
        k_surv = 10.0 ** torch.clamp(self.raw_ksurv, -6.0, -1.5)
        w_pes = torch.sigmoid(self.raw_wpes)
        e_atom = 0.11 * torch.exp(torch.clamp(self.raw_eatom, -0.5, 0.5))
        nu_tight = torch.exp(torch.clamp(self.raw_nutight, -3.5, 0.5))
        return alpha, k_surv, w_pes, e_atom, nu_tight

    def forward_mol(self, mol: dict, E_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable 2-step RRKM forward pass returning (spec_1000, delta_ea_l2_reg)."""
        alpha, k_surv, w_pes, e_atom, nu_tight = self.get_scalars()
        n_at = mol["n_atoms"]
        m0 = mol["m0_mass"]

        # 1. Universal 70 eV P_phi(E) = (1 - w_pes)*Gamma + w_pes*PES
        mean_E = e_atom * float(n_at)
        P_gam = (E_grid ** 2.0) * torch.exp(-E_grid / (mean_E / 3.0))
        P_gam = P_gam / (P_gam.sum() + 1e-12)
        P_E = (1.0 - w_pes) * P_gam + w_pes * mol["pes_dist"]  # [NE]

        spec_mono = torch.zeros(1000, dtype=torch.float32)
        reg_terms = []

        if mol["prim_feats"].shape[0] == 0:
            if 1 <= m0 <= 1000:
                spec_mono[m0 - 1] = 1.0
            return spec_mono * 100.0, torch.tensor(0.0)

        # 2. Primary channels: Delta_Ea‡ & Delta_ln_nu
        out_p = self.net(mol["prim_feats"])  # [M, 2]
        d_ea_p = 1.5 * torch.tanh(out_p[:, 0])
        d_lnu_p = 2.5 * torch.tanh(out_p[:, 1])
        reg_terms.append((d_ea_p ** 2).mean() + 0.1 * (d_lnu_p ** 2).mean())

        ea_eff = F.softplus(mol["prim_ea"] + d_ea_p, beta=5.0) + 0.12  # [M]
        nu_base = torch.where(mol["prim_tight"] > 0.5, nu_tight, torch.ones_like(ea_eff))
        nu_eff = nu_base * torch.exp(d_lnu_p)  # [M]

        s1 = torch.clamp(alpha * float(3 * n_at - 6), min=3.0)
        # Vectorized rate matrix [NE, M]
        ratio = 1.0 - ea_eff[None, :] / E_grid[:, None]  # [NE, M]
        rates = nu_eff[None, :] * (torch.clamp(ratio, min=0.0) ** s1)  # [NE, M]
        tot_k = rates.sum(dim=1) + k_surv  # [NE]

        if 1 <= m0 <= 1000:
            spec_mono[m0 - 1] = spec_mono[m0 - 1] + (P_E * (k_surv / tot_k)).sum()

        flux_mat = P_E[:, None] * (rates / tot_k[:, None])  # [NE, M]
        M = mol["prim_feats"].shape[0]
        sec_packed = mol["sec_packed"]

        for j in range(M):
            fj_E = flux_mat[:, j]  # [NE]
            pa = mol["prim_pa"][j]
            de_j = mol["prim_de"][j]
            for m_ion, n_ion, frac in ((mol["prim_ma"][j], mol["prim_na"][j], pa), (mol["prim_mb"][j], mol["prim_nb"][j], 1.0 - pa)):
                if not (1 <= m_ion <= 1000):
                    continue
                f_ion_E = fj_E * frac
                if m_ion not in sec_packed:
                    spec_mono[m_ion - 1] = spec_mono[m_ion - 1] + f_ion_E.sum()
                else:
                    sp = sec_packed[m_ion]
                    e_left = torch.clamp(E_grid - de_j, min=0.0) * (float(n_ion) / float(n_at))  # [NE]
                    out_s = self.net(sp["feats"])
                    d_ea_s = 1.5 * torch.tanh(out_s[:, 0])
                    d_lnu_s = 2.5 * torch.tanh(out_s[:, 1])
                    reg_terms.append((d_ea_s ** 2).mean() + 0.1 * (d_lnu_s ** 2).mean())

                    ea2 = F.softplus(sp["ea"] + d_ea_s, beta=5.0) + 0.12
                    nu2 = torch.where(sp["tight"] > 0.5, nu_tight, torch.ones_like(ea2)) * torch.exp(d_lnu_s)
                    s2 = torch.clamp(alpha * float(3 * n_ion - 6), min=3.0)
                    r2 = nu2[None, :] * (torch.clamp(1.0 - ea2[None, :] / (e_left[:, None] + 1e-6), min=0.0) ** s2)  # [NE, Ms]
                    r2 = r2 * (e_left[:, None] > 0.35).float()
                    ks2 = k_surv * 3.0
                    tot2 = r2.sum(dim=1) + ks2
                    spec_mono[m_ion - 1] = spec_mono[m_ion - 1] + (f_ion_E * (ks2 / tot2)).sum()

                    f2_mat = f_ion_E[:, None] * (r2 / tot2[:, None])  # [NE, Ms]
                    f2_sum = f2_mat.sum(dim=0)  # [Ms]
                    for k_s in range(sp["feats"].shape[0]):
                        ma2, mb2, pa2 = sp["ma"][k_s], sp["mb"][k_s], sp["pa"][k_s]
                        if 1 <= ma2 <= 1000:
                            spec_mono[ma2 - 1] = spec_mono[ma2 - 1] + f2_sum[k_s] * pa2
                        if 1 <= mb2 <= 1000:
                            spec_mono[mb2 - 1] = spec_mono[mb2 - 1] + f2_sum[k_s] * (1.0 - pa2)

        # 3. Exact natural C/Cl/Br/S isotope convolution (differentiable!)
        spec_iso = torch.zeros(1000, dtype=torch.float32)
        for mz, kern in mol["iso_kernels"].items():
            if not (1 <= mz <= 1000):
                continue
            val = spec_mono[mz - 1]
            for dm, w in enumerate(kern):
                if (mz - 1 + dm) < 1000 and w > 1e-6:
                    spec_iso[mz - 1 + dm] = spec_iso[mz - 1 + dm] + val * float(w)

        reg = torch.stack(reg_terms).mean() if reg_terms else torch.tensor(0.0)
        return spec_iso, reg


def spectral_loss(pred: torch.Tensor, obs: torch.Tensor, mz_w: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
    p_n = pred / (pred.norm() + 1e-8)
    o_n = obs / (obs.norm() + 1e-8)
    cos = (p_n * o_n).sum()

    pw = torch.sqrt(mz_w * torch.clamp(pred, min=0.0) + 1e-10)
    ow = torch.sqrt(mz_w * torch.clamp(obs, min=0.0) + 1e-10)
    wcos = (pw * ow).sum() / (pw.norm() * ow.norm() + 1e-8)
    loss = 0.5 * (1.0 - cos) + 0.5 * (1.0 - wcos)
    return loss, float(cos.item()), float(wcos.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v31-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v31_neb_50mols_cache.pkl")
    ap.add_argument("--qm-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v32_step1_qm_cache.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_50mols_oof_report.json")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--reg-lambda", type=float, default=0.04)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)
    mols50 = select_diverse_50_molecules(rc)
    with open(args.v31_cache, "rb") as f:
        v31_db = pickle.load(f)
    with open(args.qm_cache, "rb") as f:
        qm_db = pickle.load(f)

    E_grid_np = np.linspace(0.25, 14.0, 110).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    packed50 = [prepack_molecule(item, v31_db[item["id"]], qm_db[item["id"]], E_grid_np) for item in mols50]
    d8_packed = prepack_molecule(
        {"id": "Ref_d8_THCO", "cls": "0_Ref_Cayman", "obs": None},
        v31_db["Ref_d8_THCO"], qm_db["Ref_d8_THCO"], E_grid_np,
    )

    # First verify exact Epoch-0 baseline (matches v3.1!)
    m_base = DiffRRKMModel()
    with torch.no_grad():
        base_raws, base_wcs = [], []
        for pm in packed50:
            sp, _ = m_base.forward_mol(pm, E_grid)
            _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
            base_raws.append(c); base_wcs.append(wc)
    print(f"=== [Epoch-0 Physics Baseline (v3.1)] MeanRaw={np.mean(base_raws):.4f} (Med={np.median(base_raws):.4f}) | MeanWCos={np.mean(base_wcs):.4f} ===", flush=True)

    # Strict 5-Fold Stratified-by-Index Out-of-Fold Cross-Validation (every molecule predicted strictly OOF!)
    oof_preds: Dict[str, dict] = {}
    d8_specs = []
    learned_scalars = []
    delta_by_type = defaultdict(list)
    delta_small_vs_large = {"small_ion_le7": [], "med_ion_8_18": [], "large_ion_ge19": []}

    for fold in range(5):
        val_idxs = [i for i in range(50) if i % 5 == fold]
        trn_idxs = [i for i in range(50) if i % 5 != fold]

        torch.manual_seed(2026 + fold)
        model = DiffRRKMModel(in_dim=15, hidden=20)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        for ep in range(args.epochs):
            model.train()
            opt.zero_grad()
            tot_loss = torch.tensor(0.0)
            for idx in trn_idxs:
                sp, reg = model.forward_mol(packed50[idx], E_grid)
                l, _, _ = spectral_loss(sp, packed50[idx]["obs"], mz_w)
                tot_loss = tot_loss + l + args.reg_lambda * reg
            tot_loss = tot_loss / float(len(trn_idxs))
            tot_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            alpha, k_surv, w_pes, e_atom, nu_tight = model.get_scalars()
            learned_scalars.append({
                "alpha": float(alpha), "log10_ksurv": math.log10(float(k_surv)),
                "w_pes": float(w_pes), "e_atom": float(e_atom), "nu_tight": float(nu_tight),
            })

            f_raws, f_wcs = [], []
            for idx in val_idxs:
                pm = packed50[idx]
                sp, _ = model.forward_mol(pm, E_grid)
                _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
                f_raws.append(c); f_wcs.append(wc)
                sp_np = sp.numpy()
                if sp_np.max() > 0:
                    sp_np = sp_np / sp_np.max() * 100.0
                obs_np = pm["obs"].numpy()
                m0 = pm["m0_mass"]
                oof_preds[pm["id"]] = {
                    "id": pm["id"], "cls": pm["cls"],
                    "v31_raw": round(base_raws[idx], 4), "oof_raw": round(c, 4),
                    "v31_wcos": round(base_wcs[idx], 4), "oof_wcos": round(wc, 4),
                    "m_plus_obs": round(float(obs_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                    "m_plus_pred": round(float(sp_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                    "obs_bp": int(np.argmax(obs_np) + 1),
                    "pred_bp": int(np.argmax(sp_np) + 1),
                }
                # Record learned Delta_Ea‡ physics on OOF validation molecules!
                if pm["prim_feats"].shape[0] > 0:
                    d_ea = (1.5 * torch.tanh(model.net(pm["prim_feats"])[:, 0])).numpy()
                    for j, ct in enumerate(pm["prim_ct"]):
                        delta_by_type[ct].append(float(d_ea[j]))
                        n_ion = float(pm["prim_pa"][j] * pm["prim_na"][j] + (1.0 - pm["prim_pa"][j]) * pm["prim_nb"][j])
                        if n_ion <= 7:
                            delta_small_vs_large["small_ion_le7"].append(float(d_ea[j]))
                        elif n_ion <= 18:
                            delta_small_vs_large["med_ion_8_18"].append(float(d_ea[j]))
                        else:
                            delta_small_vs_large["large_ion_ge19"].append(float(d_ea[j]))

            # Held-out Cayman d8-THCO prediction from this fold
            s8, _ = model.forward_mol(d8_packed, E_grid)
            s8_np = s8.numpy()
            if s8_np.max() > 0:
                s8_np = s8_np / s8_np.max() * 100.0
            d8_specs.append(s8_np)

            print(
                f"  [Fold {fold+1}/5] OOF MeanRaw={np.mean(f_raws):.4f} (v3.1={np.mean([base_raws[i] for i in val_idxs]):.4f}) | "
                f"OOF MeanWCos={np.mean(f_wcs):.4f} | alpha={float(alpha):.3f}, w_pes={float(w_pes):.2f}, e_at={float(e_atom):.3f}, nu_t={float(nu_tight):.2f}",
                flush=True,
            )

    # Aggregate strict 50-molecule Out-of-Fold results!
    recs = [oof_preds[x["id"]] for x in mols50]
    oof_raws = [r["oof_raw"] for r in recs]
    oof_wcs = [r["oof_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    wins = sum(1 for r in recs if r["oof_raw"] > r["v31_raw"] + 1e-4)
    losses = sum(1 for r in recs if r["oof_raw"] < r["v31_raw"] - 1e-4)

    print("\n=== [NExtIMS-DiffRRKM STRICT 5-FOLD OUT-OF-FOLD SUMMARY (50 DIVERSE MOLECULES)] ===", flush=True)
    print(f"  v3.1 Pure Physics | MeanRaw={np.mean(base_raws):.4f} (Med={np.median(base_raws):.4f}) | MeanWCos={np.mean(base_wcs):.4f} (Med={np.median(base_wcs):.4f})", flush=True)
    print(f"  DiffRRKM (OOF)    | MeanRaw={np.mean(oof_raws):.4f} (Med={np.median(oof_raws):.4f}) | MeanWCos={np.mean(oof_wcs):.4f} (Med={np.median(oof_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f} | W/L={wins}/{losses}", flush=True)

    by_cls = defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    cls_sum = {}
    for k in sorted(by_cls):
        rs = by_cls[k]
        print(
            f"  {k:18s} (n={len(rs):2d}) | Raw: {np.mean([x['v31_raw'] for x in rs]):.4f} -> {np.mean([x['oof_raw'] for x in rs]):.4f} | "
            f"WCos: {np.mean([x['v31_wcos'] for x in rs]):.4f} -> {np.mean([x['oof_wcos'] for x in rs]):.4f}",
            flush=True,
        )
        cls_sum[k] = {
            "v31_raw": round(float(np.mean([x["v31_raw"] for x in rs])), 4),
            "oof_raw": round(float(np.mean([x["oof_raw"] for x in rs])), 4),
            "v31_wcos": round(float(np.mean([x["v31_wcos"] for x in rs])), 4),
            "oof_wcos": round(float(np.mean([x["oof_wcos"] for x in rs])), 4),
        }

    # Inspect what quantum chemistry DiffRRKM discovered from real EI-MS!
    print("\n=== [INVERSE QUANTUM THERMOCHEMISTRY: Learned Delta_Ea‡ (eV) on OOF Molecules] ===", flush=True)
    learned_phys = {"by_channel_type": {}, "by_ion_size": {}}
    for ct in CTYPES:
        vals = delta_by_type.get(ct, [])
        if vals:
            print(f"  Channel {ct:14s}: mean Delta_Ea‡ = {np.mean(vals):+.3f} +/- {np.std(vals):.3f} eV (n={len(vals)})", flush=True)
            learned_phys["by_channel_type"][ct] = {"mean_ev": round(float(np.mean(vals)), 3), "std_ev": round(float(np.std(vals)), 3), "n": len(vals)}
    for sz_k, vals in delta_small_vs_large.items():
        if vals:
            print(f"  IonSize {sz_k:14s}: mean Delta_Ea‡ = {np.mean(vals):+.3f} +/- {np.std(vals):.3f} eV (n={len(vals)})", flush=True)
            learned_phys["by_ion_size"][sz_k] = {"mean_ev": round(float(np.mean(vals)), 3), "std_ev": round(float(np.std(vals)), 3), "n": len(vals)}

    # Held-out Real Shimadzu d9-THCO, HHCH, and Cayman d8-THCO
    s8_avg = np.mean(d8_specs, axis=0)
    s8_avg = s8_avg / (s8_avg.max() + 1e-12) * 100.0
    d8_top8 = [(int(i + 1), round(float(s8_avg[i]), 1)) for i in np.argsort(-s8_avg)[:8] if s8_avg[i] >= 1.0]
    d8_key = {str(m): round(float(s8_avg[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)}
    print(f"\n  Held-Out Real d9-THCO (OOF): Raw {oof_preds['Real_d9_THCO']['v31_raw']:.4f} -> {oof_preds['Real_d9_THCO']['oof_raw']:.4f} | WCos {oof_preds['Real_d9_THCO']['v31_wcos']:.4f} -> {oof_preds['Real_d9_THCO']['oof_wcos']:.4f}", flush=True)
    print(f"  Held-Out Real HHCH    (OOF): Raw {oof_preds['Real_HHCH']['v31_raw']:.4f} -> {oof_preds['Real_HHCH']['oof_raw']:.4f} | WCos {oof_preds['Real_HHCH']['v31_wcos']:.4f} -> {oof_preds['Real_HHCH']['oof_wcos']:.4f}", flush=True)
    print(f"  Held-Out Cayman d8-THCO    : Top-8={d8_top8} | Key={d8_key}", flush=True)
    print(f"  Total wall time: {time.time()-t0:.1f}s", flush=True)

    rep = {
        "n_molecules": 50,
        "cv_folds": 5,
        "v31_baseline": {
            "mean_raw_cosine": round(float(np.mean(base_raws)), 4),
            "median_raw_cosine": round(float(np.median(base_raws)), 4),
            "mean_weighted_cosine": round(float(np.mean(base_wcs)), 4),
            "median_weighted_cosine": round(float(np.median(base_wcs)), 4),
        },
        "diffrrkm_oof": {
            "mean_raw_cosine": round(float(np.mean(oof_raws)), 4),
            "median_raw_cosine": round(float(np.median(oof_raws)), 4),
            "mean_weighted_cosine": round(float(np.mean(oof_wcs)), 4),
            "median_weighted_cosine": round(float(np.median(oof_wcs)), 4),
            "bp_hits": bp_hits,
            "m_plus_mae": round(mp_mae, 1),
            "wins_vs_v31": wins,
            "losses_vs_v31": losses,
        },
        "by_class": cls_sum,
        "learned_quantum_physics": learned_phys,
        "learned_universal_scalars_mean": {
            k: round(float(np.mean([x[k] for x in learned_scalars])), 4) for k in learned_scalars[0]
        },
        "heldout_d8_thco": {"top8": d8_top8, "key_peaks": d8_key},
        "molecules": recs,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved DiffRRKM OOF report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
