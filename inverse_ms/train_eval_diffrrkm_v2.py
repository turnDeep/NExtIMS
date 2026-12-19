r"""
Stage 2 of NExtIMS-DiffRRKM v2:
  Train LocalBondDiffRRKM (Differentiable 4-Step DAG RRKM + 28-dim Local Quantum-Chemical Delta-Ea‡)
  ONLY on 500 Zero-Leak NIST17 `train` molecules (450 train / 50 internal val), and evaluate 100% BLIND on:
    - Fixed 50-Molecule Diverse Out-of-Sample Benchmark (incl. Real Shimadzu d9-THCO & HHCH)
    - Held-Out Cayman Ref d8-THCO
  Saves trained checkpoint to D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_500mols.pt
  and full report to D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_500mols_report.json.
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

CTYPES = ["simple_1b", "hshift_cross", "hshift_intra", "mclafferty", "ring_2b"]


def prepack_dag_for_torch(dag: dict, E_grid_np: np.ndarray) -> dict:
    """Prepack a 4-step DAG into fast PyTorch tensors for differentiable multi-step RRKM."""
    nodes = dag["nodes"]
    edges = dag["edges"]
    topo = sorted(nodes.keys(), key=lambda nid: -nodes[nid]["mass"])
    dE_grid = float(E_grid_np[1] - E_grid_np[0])
    nE = len(E_grid_np)

    packed_edges = {}
    for nid, elist in edges.items():
        if not elist:
            continue
        n_p = nodes[nid]["n_atoms"]
        feats = torch.from_numpy(np.stack([e["feat"] for e in elist], axis=0))
        ea = torch.tensor([max(0.15, float(e["ea"])) for e in elist], dtype=torch.float32)
        tight = torch.tensor([1.0 if e["is_tight"] else 0.0 for e in elist], dtype=torch.float32)
        frac = torch.tensor([float(e["frac"]) for e in elist], dtype=torch.float32)
        dst_ids = [int(e["dst_id"]) for e in elist]
        ctypes = [e["ctype"] for e in elist]

        # Precompute energy-bin mapping idx_l[j, e_idx] for each edge j!
        idx_l_list = []
        for e in elist:
            n_d = nodes[e["dst_id"]]["n_atoms"]
            e_left = np.maximum(0.0, E_grid_np - float(e["de"])) * (float(n_d) / float(max(1, n_p)))
            idx_l = np.clip(np.round((e_left - E_grid_np[0]) / dE_grid).astype(np.int64), 0, nE - 1)
            idx_l_list.append(torch.from_numpy(idx_l))
        packed_edges[nid] = {
            "feats": feats, "ea": ea, "tight": tight, "frac": frac,
            "dst_ids": dst_ids, "ctypes": ctypes, "idx_l": idx_l_list,
        }

    iso_kernels = {}
    for nid, nd in nodes.items():
        mz = nd["mass"]
        if 1 <= mz <= 1000 and mz not in iso_kernels:
            iso_kernels[mz] = _isotope_kernel(nd["cnts"]).astype(np.float32)

    obs = dag["obs"].astype(np.float32)
    if obs.max() > 0:
        obs = obs / obs.max() * 100.0

    return {
        "id": dag["id"], "split": dag["split"], "cls": dag["cls"],
        "n_atoms": dag["n_atoms"], "m0_mass": dag["m0_mass"],
        "nodes": nodes, "topo": topo, "packed_edges": packed_edges,
        "iso_kernels": iso_kernels, "obs": torch.from_numpy(obs),
    }


class LocalBondDiffRRKM(nn.Module):
    """
    Physically Transparent Differentiable 4-Step DAG RRKM + Local Quantum-Chemical Delta-Ea‡ (~2,500 params):
      - Epoch 0 == exact first-principles GFN2-xTB + GPU-NEB physics!
      - Bounded Delta_Ea‡ in (-2.0, +2.0) eV & Delta_ln_nu in (-3.0, +3.0)
      - Universal 70 eV P_phi(E) (e_atom, k_shape) + Kassel alpha + log10(k_surv) + nu_tight
    """

    def __init__(self, in_dim: int = 28, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        self.raw_alpha = nn.Parameter(torch.tensor(math.log(0.07 / (0.25 - 0.07))))
        self.raw_ksurv = nn.Parameter(torch.tensor(-3.5))
        self.raw_eatom = nn.Parameter(torch.tensor(math.log(0.18 / 0.11)))
        self.raw_nutight = nn.Parameter(torch.tensor(math.log(0.25)))

    def get_scalars(self):
        alpha = 0.02 + 0.23 * torch.sigmoid(self.raw_alpha)
        k_surv = 10.0 ** torch.clamp(self.raw_ksurv, -6.5, -1.5)
        e_atom = 0.11 * torch.exp(torch.clamp(self.raw_eatom, -0.5, 0.8))
        nu_tight = torch.exp(torch.clamp(self.raw_nutight, -3.5, 0.5))
        return alpha, k_surv, e_atom, nu_tight

    def forward_dag(self, pm: dict, E_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha, k_surv, e_atom, nu_tight = self.get_scalars()
        n_root = pm["n_atoms"]
        nE = E_grid.shape[0]

        mean_E = e_atom * float(n_root)
        P_E = (E_grid ** 2.0) * torch.exp(-E_grid / (mean_E / 3.0))
        P_E = P_E / (P_E.sum() + 1e-12)

        nodes = pm["nodes"]
        flux_E: Dict[int, torch.Tensor] = {nid: torch.zeros(nE, dtype=torch.float32) for nid in nodes}
        flux_E[0] = P_E
        surv_node: Dict[int, torch.Tensor] = {}
        reg_terms = []

        for nid in pm["topo"]:
            f_in = flux_E[nid]
            pe = pm["packed_edges"].get(nid)
            if pe is None:
                surv_node[nid] = f_in.sum()
                continue

            out = self.net(pe["feats"])  # [M, 2]
            d_ea = 2.0 * torch.tanh(out[:, 0])
            d_lnu = 3.0 * torch.tanh(out[:, 1])
            reg_terms.append((d_ea ** 2).mean() + 0.1 * (d_lnu ** 2).mean())

            ea_eff = F.softplus(pe["ea"] + d_ea, beta=5.0) + 0.12
            nu_base = torch.where(pe["tight"] > 0.5, nu_tight, torch.ones_like(ea_eff))
            nu_eff = nu_base * torch.exp(d_lnu)

            n_p = nodes[nid]["n_atoms"]
            s_eff = torch.clamp(alpha * float(3 * n_p - 6), min=3.0)
            ks = k_surv * (1.0 if nid == 0 else 2.5)

            rates = nu_eff[None, :] * (torch.clamp(1.0 - ea_eff[None, :] / E_grid[:, None], min=0.0) ** s_eff)  # [NE, M]
            tot_k = rates.sum(dim=1) + ks
            surv_node[nid] = (f_in * (ks / tot_k)).sum()

            out_flux = f_in[:, None] * (rates / tot_k[:, None])  # [NE, M]
            M = pe["feats"].shape[0]
            for j in range(M):
                dst = pe["dst_ids"][j]
                fj = out_flux[:, j] * pe["frac"][j]
                flux_E[dst] = flux_E[dst].scatter_add(0, pe["idx_l"][j], fj)

        spec_mono = torch.zeros(1000, dtype=torch.float32)
        for nid, fl in surv_node.items():
            mz = nodes[nid]["mass"]
            if 1 <= mz <= 1000:
                spec_mono[mz - 1] = spec_mono[mz - 1] + fl

        spec_iso = torch.zeros(1000, dtype=torch.float32)
        for mz, kern in pm["iso_kernels"].items():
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
    return 0.5 * (1.0 - cos) + 0.5 * (1.0 - wcos), float(cos.item()), float(wcos.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dags-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_551mols_dags.pkl")
    ap.add_argument("--out-ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_500mols.pt")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_500mols_report.json")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--reg-lambda", type=float, default=0.03)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)

    with open(args.dags_pkl, "rb") as f:
        db = pickle.load(f)

    E_grid_np = np.linspace(0.25, 16.0, 100).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    trn_all = [prepack_dag_for_torch(d, E_grid_np) for d in db.values() if d["split"] == "train"]
    bench50 = [prepack_dag_for_torch(d, E_grid_np) for d in db.values() if d["split"] == "bench50"]
    d8_pm = prepack_dag_for_torch(db["Ref_d8_THCO"], E_grid_np) if "Ref_d8_THCO" in db else None

    # 90/10 internal split of the 500 NIST17 train molecules (bench50 & d8-THCO 100% untouched!)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(trn_all))
    n_val = max(30, len(trn_all) // 10)
    val_mols = [trn_all[i] for i in perm[:n_val]]
    trn_mols = [trn_all[i] for i in perm[n_val:]]
    print(f"=== [NExtIMS-DiffRRKM v2] Train={len(trn_mols)} | IntVal={len(val_mols)} | BlindBench={len(bench50)} (+ d8-THCO) ===", flush=True)

    model = LocalBondDiffRRKM(in_dim=28, hidden=48)

    def _eval_set(mset):
        model.eval()
        raws, wcs = [], []
        with torch.no_grad():
            for pm in mset:
                sp, _ = model.forward_dag(pm, E_grid)
                _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
                raws.append(c); wcs.append(wc)
        return raws, wcs

    b0_raws, b0_wcs = _eval_set(bench50)
    print(f"  [Epoch 0 Pure Physics] Bench50 MeanRaw={np.mean(b0_raws):.4f} (Med={np.median(b0_raws):.4f}) | MeanWCos={np.mean(b0_wcs):.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(trn_mols))
        ep_loss = 0.0
        for s0 in range(0, len(trn_mols), args.batch_size):
            batch = [trn_mols[i] for i in order[s0:s0 + args.batch_size]]
            opt.zero_grad()
            bloss = torch.tensor(0.0)
            for pm in batch:
                sp, reg = model.forward_dag(pm, E_grid)
                l, _, _ = spectral_loss(sp, pm["obs"], mz_w)
                bloss = bloss + l + args.reg_lambda * reg
            bloss = bloss / float(len(batch))
            bloss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(bloss.item()) * len(batch)
        sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            vr, vw = _eval_set(val_mols)
            vscore = 0.5 * float(np.mean(vr)) + 0.5 * float(np.mean(vw))
            if vscore > best_val:
                best_val = vscore
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            alpha, ks, e_at, nut = model.get_scalars()
            print(
                f"  [Ep {ep:2d}/{args.epochs}] TrnLoss={ep_loss/len(trn_mols):.4f} | "
                f"IntVal Raw={np.mean(vr):.4f} WCos={np.mean(vw):.4f} | "
                f"alpha={float(alpha):.3f} e_at={float(e_at):.3f} nu_t={float(nut):.2f}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "in_dim": 28, "hidden": 48}, args.out_ckpt)

    # --- 100% BLIND Evaluation on Fixed 50-Molecule Benchmark + Cayman d8-THCO ---
    model.eval()
    recs = []
    delta_by_ct = defaultdict(list)
    delta_by_ee = {"ion_EE": [], "ion_OE": []}
    with torch.no_grad():
        for idx, pm in enumerate(bench50):
            sp, _ = model.forward_dag(pm, E_grid)
            _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
            sp_np = sp.numpy()
            if sp_np.max() > 0:
                sp_np = sp_np / sp_np.max() * 100.0
            obs_np = pm["obs"].numpy()
            m0 = pm["m0_mass"]
            recs.append({
                "id": pm["id"], "cls": pm["cls"],
                "ep0_raw": round(b0_raws[idx], 4), "v2_raw": round(c, 4),
                "ep0_wcos": round(b0_wcs[idx], 4), "v2_wcos": round(wc, 4),
                "m_plus_obs": round(float(obs_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                "m_plus_pred": round(float(sp_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                "obs_bp": int(np.argmax(obs_np) + 1), "pred_bp": int(np.argmax(sp_np) + 1),
                "obs_top5": [(int(i + 1), round(float(obs_np[i]), 1)) for i in np.argsort(-obs_np)[:5] if obs_np[i] >= 2.0],
                "pred_top5": [(int(i + 1), round(float(sp_np[i]), 1)) for i in np.argsort(-sp_np)[:5] if sp_np[i] >= 2.0],
            })
            for pe in pm["packed_edges"].values():
                d_ea = (2.0 * torch.tanh(model.net(pe["feats"])[:, 0])).numpy()
                for j, ct in enumerate(pe["ctypes"]):
                    delta_by_ct[ct].append(float(d_ea[j]))
                    if float(pe["feats"][j, 16]) > 0.5:
                        delta_by_ee["ion_EE"].append(float(d_ea[j]))
                    else:
                        delta_by_ee["ion_OE"].append(float(d_ea[j]))

        d8_rep = {}
        if d8_pm is not None:
            s8, _ = model.forward_dag(d8_pm, E_grid)
            s8_np = s8.numpy()
            if s8_np.max() > 0:
                s8_np = s8_np / s8_np.max() * 100.0
            d8_rep = {
                "top10": [(int(i + 1), round(float(s8_np[i]), 1)) for i in np.argsort(-s8_np)[:10] if s8_np[i] >= 1.0],
                "key_peaks": {str(m): round(float(s8_np[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)},
            }

    v2_raws = [r["v2_raw"] for r in recs]
    v2_wcs = [r["v2_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    wins = sum(1 for r in recs if r["v2_raw"] > r["ep0_raw"] + 1e-4)
    losses = sum(1 for r in recs if r["v2_raw"] < r["ep0_raw"] - 1e-4)

    print("\n=== [NExtIMS-DiffRRKM v2 (500-Mol Trained) 100% BLIND 50-MOLECULE BENCHMARK] ===", flush=True)
    print(f"  Ep0 Pure Physics | MeanRaw={np.mean(b0_raws):.4f} (Med={np.median(b0_raws):.4f}) | MeanWCos={np.mean(b0_wcs):.4f}", flush=True)
    print(f"  DiffRRKM v2      | MeanRaw={np.mean(v2_raws):.4f} (Med={np.median(v2_raws):.4f}) | MeanWCos={np.mean(v2_wcs):.4f} (Med={np.median(v2_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f} | W/L={wins}/{losses}", flush=True)

    by_cls = defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    cls_sum = {}
    for k in sorted(by_cls):
        rs = by_cls[k]
        print(f"  {k:18s} (n={len(rs):2d}) | Raw: {np.mean([x['ep0_raw'] for x in rs]):.4f} -> {np.mean([x['v2_raw'] for x in rs]):.4f} | WCos: {np.mean([x['ep0_wcos'] for x in rs]):.4f} -> {np.mean([x['v2_wcos'] for x in rs]):.4f}", flush=True)
        cls_sum[k] = {
            "ep0_raw": round(float(np.mean([x["ep0_raw"] for x in rs])), 4),
            "v2_raw": round(float(np.mean([x["v2_raw"] for x in rs])), 4),
            "ep0_wcos": round(float(np.mean([x["ep0_wcos"] for x in rs])), 4),
            "v2_wcos": round(float(np.mean([x["v2_wcos"] for x in rs])), 4),
        }

    print("\n=== [INVERSE QUANTUM THERMOCHEMISTRY (500-Mol Learned Delta_Ea‡)] ===", flush=True)
    lphys = {"by_ctype": {}, "by_spin": {}}
    for ct in CTYPES:
        vs = delta_by_ct.get(ct, [])
        if vs:
            print(f"  {ct:14s}: {np.mean(vs):+.3f} +/- {np.std(vs):.3f} eV (n={len(vs)})", flush=True)
            lphys["by_ctype"][ct] = {"mean_ev": round(float(np.mean(vs)), 3), "std_ev": round(float(np.std(vs)), 3)}
    for sk, vs in delta_by_ee.items():
        if vs:
            print(f"  {sk:14s}: {np.mean(vs):+.3f} +/- {np.std(vs):.3f} eV (n={len(vs)})", flush=True)
            lphys["by_spin"][sk] = {"mean_ev": round(float(np.mean(vs)), 3), "std_ev": round(float(np.std(vs)), 3)}

    for r in recs:
        if r["id"] in ("Real_d9_THCO", "Real_HHCH"):
            print(f"\n  [{r['id']}] Raw={r['v2_raw']:.4f} WCos={r['v2_wcos']:.4f} | Obs={r['obs_top5']} | Pred={r['pred_top5']}", flush=True)
    if d8_rep:
        print(f"  [Cayman d8-THCO] Top-10={d8_rep['top10']} | Key={d8_rep['key_peaks']}", flush=True)

    alpha, ks, e_at, nut = model.get_scalars()
    rep = {
        "n_train": len(trn_mols), "n_int_val": len(val_mols), "n_blind_bench": len(bench50),
        "ep0_pure_physics": {"mean_raw": round(float(np.mean(b0_raws)), 4), "mean_wcos": round(float(np.mean(b0_wcs)), 4)},
        "diffrrkm_v2_blind": {
            "mean_raw": round(float(np.mean(v2_raws)), 4), "median_raw": round(float(np.median(v2_raws)), 4),
            "mean_wcos": round(float(np.mean(v2_wcs)), 4), "median_wcos": round(float(np.median(v2_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1), "wins": wins, "losses": losses,
        },
        "scalars": {"alpha": round(float(alpha), 4), "log10_ksurv": round(math.log10(float(ks)), 3), "e_atom": round(float(e_at), 4), "nu_tight": round(float(nut), 3)},
        "by_class": cls_sum, "learned_physics": lphys, "cayman_d8_thco": d8_rep, "molecules": recs,
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved NExtIMS-DiffRRKM v2 report to {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
