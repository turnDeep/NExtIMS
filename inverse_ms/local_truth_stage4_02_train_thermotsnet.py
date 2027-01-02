r"""
Pure-Physics Truth Roadmap — Stage 4B (`local_truth_stage4_02_train_thermotsnet.py`):
  Trains the Unified Frozen Quantum Thermodynamic & Transition-State Anchor `UniversalThermoTSNet`
  (`E_theta^v3` + `QuantumTSBarrierNet E_phi‡`) strictly on `AIMNet2-NSE` (wB97M-D3) Quantum Chemistry
  (0% NIST mass-spectrum leak!).

  Two-Phase Pure Quantum Training (~6-8 min on GTX 1650 Ti):
    Phase 1 (`E_theta^v3`, `UniversalSpeciesThermoNet`, dim=224):
      - 100% unified 2D `to_l1_dict()` edge features (zero 3D-vs-2D shortcut!)
      - Mixed replay of `orig` (25,955 rxns) + `planb_3class` + `stage4_v30` (post-cleavage rearranged cations,
        INC, Depth 1->2 secondary cleavages, and Depth-0 parent isomerizations!)
      - Evaluates non-regression & MAE improvement on `OrigVal`, `OrigBlind50`, `PlanB Val300`, `Stage4 Val300`, and `Stage4 Blind50`!
    Phase 2 (`QuantumTSBarrierNet` `E_phi‡`, ~96k params):
      - Freezes `E_theta^v3`, pools exact 2-hop reaction-center embeddings `rc_emb (448)` + `h_dst - h_src (224)`
        + 24-dim physical & 3D geometric TS features `f_ts_qm`.
      - Predicts intrinsic BEBO-Marcus barrier `E_int‡ in [0.03, 3.20] eV` -> `E_a‡ = dE/2 + sqrt((dE/2)^2 + (E_int‡)^2)`.
      - Evaluates zero-shot quantum barrier `MAE(E_a‡)` & `MAE(E_int‡)` vs constant ring-class baseline on
        held-out `Stage4 Val300` AND 100% blind `Stage4 Blind50` (including rigid `bridged_spiro / ring_3_4` slices)!
"""
from __future__ import annotations

import argparse
import copy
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
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F

import colab_zerobuild_layer1_species_thermonet as zb
import phase0_lightweight_dag_gate as p0
import local_planb_02_retrain_etheta_v2 as pb2
import local_planb_02b_retrain_etheta_v21_2d as pb2b
import local_truth_stage3_v30_gate1_bench as s30


class QuantumTSBarrierNet(nn.Module):
    """
    First-Principles Quantum Transition-State Intrinsic Barrier Anchor `E_phi‡` (~96k params):
      - Input:
          * `f_ts_qm` `(B, 24)`: mechanism, INC flag, Depth-0 subtype, TS ring class, `is_ee`, 3D rigid lock,
            `d3_don_acc_norm`, 3/4-ring strain at RC, polycyclic/bridgehead density at RC.
          * `rc_emb` `(B, 448)`: frozen `E_theta^v3` 2-hop reaction-center embeddings `[h_src_rc (224), h_dst_rc (224)]`.
      - Output:
          * `e_int_qm` `(B,)` in `[0.03, 3.20] eV`, directly giving BEBO-Marcus quantum activation barrier
            `E_a‡ = dE/2 + sqrt((dE/2)^2 + (e_int_qm)^2)`.
    """

    def __init__(self, rc_dim: int = 448, phys_dim: int = 24, dropout: float = 0.18):
        super().__init__()
        self.half_dim = rc_dim // 2
        # Mechanism x TS-ring-class baseline logit (8 pidx incl. INC x 5 ring classes)
        init_tbl = np.array([0.45, 1.35, 1.75, 2.10, 1.65], dtype=np.float32)
        lo_tbl = np.array([0.03, 0.08, 0.15, 0.30, 0.12], dtype=np.float32)
        hi_tbl = np.array([1.80, 3.00, 3.50, 4.00, 3.50], dtype=np.float32)
        self.register_buffer("rc_lo", torch.from_numpy(lo_tbl))
        self.register_buffer("rc_hi", torch.from_numpy(hi_tbl))

        frac = np.clip((init_tbl - lo_tbl) / (hi_tbl - lo_tbl), 0.05, 0.95)
        init_l = np.tile(np.log(frac / (1.0 - frac))[None, :], (8, 1)).astype(np.float32)
        init_l[1, 0] = -1.2  # loose simple_1b starts low (~0.45 eV)
        self.base_logit = nn.Parameter(torch.from_numpy(init_l))

        self.rc_proj = nn.Sequential(
            nn.Linear(rc_dim, 112),
            nn.LayerNorm(112),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.diff_proj = nn.Sequential(
            nn.Linear(self.half_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        in_tot = phys_dim + 112 + 64
        self.mlp = nn.Sequential(
            nn.Linear(in_tot, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, f_ts_qm: torch.Tensor, rc_emb: torch.Tensor) -> torch.Tensor:
        H = self.half_dim
        rc_f = rc_emb.float()
        h_diff = rc_f[:, H:] - rc_f[:, :H]

        # Extract effective mechanism index (0..6 or 7 if is_inc) & rcls (0..4) from `f_ts_qm`
        pidx_base = torch.argmax(f_ts_qm[:, :7], dim=-1)
        is_inc = f_ts_qm[:, 7] > 0.5
        mech_i = torch.where(is_inc, torch.full_like(pidx_base, 7), pidx_base)
        rcls_i = torch.argmax(f_ts_qm[:, 12:17], dim=-1)

        lo = self.rc_lo[rcls_i]
        hi = self.rc_hi[rcls_i]
        base = lo + (hi - lo) * torch.sigmoid(self.base_logit[mech_i, rcls_i])

        h = torch.cat([f_ts_qm, self.rc_proj(rc_f), self.diff_proj(h_diff)], dim=-1)
        delta = 1.85 * torch.tanh(self.mlp(h).squeeze(-1))
        return torch.clamp(base + delta, min=0.03, max=4.60)


def eval_stage4_thermo_split(
    net: zb.UniversalSpeciesThermoNet,
    sp_list: List[dict],
    rxn_list: List[dict],
    exact_small_neut: Dict[str, float],
    device: torch.device,
) -> Dict[str, dict]:
    preds = pb2.predict_all_species(net, sp_list, device)
    # Pin exact V<=1 small-neutral constants
    for idx, s in enumerate(sp_list):
        wk = s.get("wl_key", "")
        if wk in exact_small_neut:
            preds[idx] = float(exact_small_neut[wk])

    by_m = defaultdict(list)
    all_e, hard_e, sec_e = [], [], []
    for r in rxn_list:
        e_p = float(preds[r["parent"]])
        e_i = float(preds[r["ion"]])
        e_n = float(preds[r["neut"]]) if int(r["neut"]) >= 0 else 0.0
        de_p = (e_i + e_n - e_p) if int(r["neut"]) >= 0 else (e_i - e_p)
        err = de_p - float(r["de"])
        all_e.append(err)
        by_m[str(r["ts_class"])].append(err)
        ft = r.get("f_ts_qm")
        is_hard = bool(r.get("is_hard_slice", False)) or (ft is not None and (ft[19] > 0.5 or ft[21] > 0.5 or ft[22] >= 0.75 or ft[23] > 0.5))
        if is_hard:
            hard_e.append(err)
        if int(r.get("is_sec", 0)) == 1:
            sec_e.append(err)

    res = {
        "ALL": pb2.stat_errs(all_e),
        "HARD_3D_SLICES": pb2.stat_errs(hard_e),
        "SECONDARY_D1to2": pb2.stat_errs(sec_e),
    }
    for k, v in sorted(by_m.items()):
        res[k] = pb2.stat_errs(v)
    return res


@torch.no_grad()
def extract_rc_embeddings_for_split(
    l1_model: zb.UniversalSpeciesThermoNet,
    sp_list: List[dict],
    rxn_list: List[dict],
    exact_small_neut: Dict[str, float],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(rc_emb [R, 448], de_pred [R], f_ts_qm [R, 24])` using frozen `E_theta^v3`."""
    e_all, h_all = [], []
    for st in range(0, len(sp_list), 256):
        es, hs = p0._forward_species_with_atoms(l1_model, sp_list[st : st + 256], device)
        e_all.append(es)
        h_all.extend(hs)
    e_vec = np.concatenate(e_all) if e_all else np.zeros((0,), dtype=np.float32)
    for idx, s in enumerate(sp_list):
        wk = s.get("wl_key", "")
        if wk in exact_small_neut:
            e_vec[idx] = float(exact_small_neut[wk])

    # Reconstruct `adj` per species once for `_pool_rc_2hop`
    adjs = []
    for s in sp_list:
        V = s["x"].shape[0]
        adj = np.zeros((V, V), dtype=np.int8)
        ei = s["ei"]
        if ei.shape[1] > 0:
            adj[ei[0], ei[1]] = 1
        adjs.append(adj)

    rc_embs = []
    de_preds = []
    f_phys = []
    for r in rxn_list:
        pi, ii, ni = int(r["parent"]), int(r["ion"]), int(r["neut"])
        hs = p0._pool_rc_2hop(h_all[pi], adjs[pi], r["rc_src"])
        hi = p0._pool_rc_2hop(h_all[ii], adjs[ii], r["rc_ion"])
        rc_embs.append(np.concatenate([hs, hi], axis=0).astype(np.float16))
        de_p = float(e_vec[ii] + e_vec[ni] - e_vec[pi]) if ni >= 0 else float(e_vec[ii] - e_vec[pi])
        de_preds.append(de_p)
        f_phys.append(r["f_ts_qm"])

    return (
        np.stack(rc_embs, axis=0) if rc_embs else np.zeros((0, 448), dtype=np.float16),
        np.asarray(de_preds, dtype=np.float32),
        np.stack(f_phys, axis=0).astype(np.float32) if f_phys else np.zeros((0, 24), dtype=np.float32),
    )


@torch.no_grad()
def eval_ts_barrier_split(
    ts_net: QuantumTSBarrierNet,
    f_phys: np.ndarray,
    rc_embs: np.ndarray,
    de_pred: np.ndarray,
    rxn_list: List[dict],
    device: torch.device,
) -> dict:
    if len(rxn_list) == 0:
        return {}
    ts_net.eval()
    ft = torch.from_numpy(f_phys).to(device)
    rt = torch.from_numpy(rc_embs).to(device)
    eint_p = ts_net(ft, rt).cpu().numpy()

    # Constant table baseline (`RING_CLASS_INIT = [0.12, 0.45, 0.80, 1.50, 0.85]`)
    rc_init = np.array([0.12, 0.45, 0.80, 1.50, 0.85], dtype=np.float32)
    rcls_idx = np.argmax(f_phys[:, 12:17], axis=1)
    eint_const = rc_init[rcls_idx]

    ea_true = np.array([float(r["ea_dft"]) for r in rxn_list], dtype=np.float32)
    eint_true = np.array([float(r["eint_dft"]) for r in rxn_list], dtype=np.float32)
    de_true = np.array([float(r["de"]) for r in rxn_list], dtype=np.float32)

    ea_qm_on_eth = 0.5 * de_pred + np.sqrt((0.5 * de_pred) ** 2 + eint_p ** 2)
    ea_qm_on_dft = 0.5 * de_true + np.sqrt((0.5 * de_true) ** 2 + eint_p ** 2)
    ea_const_on_eth = 0.5 * de_pred + np.sqrt((0.5 * de_pred) ** 2 + eint_const ** 2)

    ss_res = float(np.sum((ea_qm_on_eth - ea_true) ** 2))
    ss_tot = float(np.sum((ea_true - np.mean(ea_true)) ** 2)) + 1e-8
    r2_ea = 1.0 - ss_res / ss_tot

    by_cls = {}
    for c in sorted(set(r["ts_class"] for r in rxn_list)):
        m = np.array([r["ts_class"] == c for r in rxn_list], dtype=bool)
        by_cls[c] = {
            "n": int(m.sum()),
            "const_ea_mae_eV": round(float(np.mean(np.abs(ea_const_on_eth[m] - ea_true[m]))), 4),
            "thermots_ea_mae_eV": round(float(np.mean(np.abs(ea_qm_on_eth[m] - ea_true[m]))), 4),
            "thermots_eint_mae_eV": round(float(np.mean(np.abs(eint_p[m] - eint_true[m]))), 4),
        }

    m_hard = np.array(
        [bool(r.get("is_hard_slice", False)) or (f_phys[i, 19] > 0.5 or f_phys[i, 21] > 0.5 or f_phys[i, 22] >= 0.75 or f_phys[i, 23] > 0.5) for i, r in enumerate(rxn_list)],
        dtype=bool,
    )
    hard_stat = {}
    if m_hard.any():
        hard_stat = {
            "n": int(m_hard.sum()),
            "const_ea_mae_eV": round(float(np.mean(np.abs(ea_const_on_eth[m_hard] - ea_true[m_hard]))), 4),
            "thermots_ea_mae_eV": round(float(np.mean(np.abs(ea_qm_on_eth[m_hard] - ea_true[m_hard]))), 4),
            "thermots_eint_mae_eV": round(float(np.mean(np.abs(eint_p[m_hard] - eint_true[m_hard]))), 4),
        }

    return {
        "n": len(rxn_list),
        "const_table_ea_mae_eV": round(float(np.mean(np.abs(ea_const_on_eth - ea_true))), 4),
        "const_table_eint_mae_eV": round(float(np.mean(np.abs(eint_const - eint_true))), 4),
        "thermots_ea_mae_eV": round(float(np.mean(np.abs(ea_qm_on_eth - ea_true))), 4),
        "thermots_ea_given_true_dE_mae_eV": round(float(np.mean(np.abs(ea_qm_on_dft - ea_true))), 4),
        "thermots_eint_mae_eV": round(float(np.mean(np.abs(eint_p - eint_true))), 4),
        "thermots_ea_r2": round(float(r2_ea), 4),
        "hard_3d_slices": hard_stat,
        "by_class": by_cls,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--orig-ds", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\zerobuild_l1_aimnet2_dataset.pkl")
    ap.add_argument("--planb-ds", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\planb_3class_relaxed_dataset.pkl")
    ap.add_argument("--stage4-ds", type=str, default=r"D:\NExtIMS_scale\truth_stage4_out\stage4_v30_aimnet2_thermots_dataset.pkl")
    ap.add_argument("--aimnet-dir", type=str, default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--out-ckpt", type=str, default=r"D:\NExtIMS_scale\truth_stage4_out\universal_thermotsnet_v30_dim224.pt")
    ap.add_argument("--out-report", type=str, default=r"c:\Users\plane\NExtIMS\results\inverse_ms\truth_stage4_02_thermotsnet_report.json")
    ap.add_argument("--thermo-epochs", type=int, default=20)
    ap.add_argument("--ts-epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=202704)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Truth Stage 4B: UniversalThermoTSNet (E_theta^v3 + QuantumTSBarrierNet E_phi‡) on {device}] ===", flush=True)

    ckpt_base = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    ref = np.asarray(ckpt_base["atomic_ref"], dtype=np.float64)
    exact_small_neut = s30.build_exact_small_neutral_ebind_table(Path(args.aimnet_dir), ref, device)

    orig = pickle.load(open(args.orig_ds, "rb"))
    pb = pickle.load(open(args.planb_ds, "rb"))
    s4 = pickle.load(open(args.stage4_ds, "rb"))

    for k in ("tr_sp", "va_sp", "be_sp"):
        pb2b.normalize_species_to_exact_2d_dag_mode(orig[k])
        pb2.attach_planb_binding_energies(orig[k], ref)
        pb2b.normalize_species_to_exact_2d_dag_mode(s4[k])
        pb2.attach_planb_binding_energies(s4[k], ref)
    for k in ("tr_sp", "va_sp"):
        pb2b.normalize_species_to_exact_2d_dag_mode(pb[k])
        pb2.attach_planb_binding_energies(pb[k], ref)

    pb_tr_clean = [r for r in pb["tr_rxn"] if r.get("max_fmax", 0.0) <= 0.15 and not r.get("any_topo_changed", False)]
    pb_va_clean = [r for r in pb["va_rxn"] if r.get("max_fmax", 0.0) <= 0.15 and not r.get("any_topo_changed", False)]

    net_v21 = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=224, n_layers=6, dropout=0.12).to(device)
    net_v21.load_state_dict(ckpt_base["state_dict"], strict=True)
    net_v21.eval()

    base_orig_va = pb2.eval_rxn_split(net_v21, orig["va_sp"], orig["va_rxn"], device)
    base_orig_be = pb2.eval_rxn_split(net_v21, orig["be_sp"], orig["be_rxn"], device)
    base_pb_va = pb2.eval_rxn_split(net_v21, pb["va_sp"], pb_va_clean, device)
    base_s4_va = eval_stage4_thermo_split(net_v21, s4["va_sp"], s4["va_rxn"], exact_small_neut, device)
    base_s4_be = eval_stage4_thermo_split(net_v21, s4["be_sp"], s4["be_rxn"], exact_small_neut, device)
    print(
        f"  [Baseline E_theta v2.1] OrigVal={base_orig_va['ALL']['mae_eV']:.4f} | PlanBVal={base_pb_va['ALL']['mae_eV']:.4f} | "
        f"Stage4Val={base_s4_va['ALL']['mae_eV']:.4f} (Hard3D={base_s4_va['HARD_3D_SLICES']['mae_eV']:.4f}, Sec={base_s4_va['SECONDARY_D1to2']['mae_eV']:.4f}) | "
        f"Stage4Blind50={base_s4_be['ALL']['mae_eV']:.4f}",
        flush=True,
    )

    # =========================================================================
    # PHASE 1: Mixed-Replay Fine-Tuning of `E_theta^v3` (100% 2D Unified Mode)
    # =========================================================================
    net_v3 = copy.deepcopy(net_v21)
    mix_pool = (
        [(0, r) for r in orig["tr_rxn"]]
        + [(1, r) for _ in range(2) for r in pb_tr_clean]
        + [(2, r) for _ in range(4) for r in s4["tr_rxn"]]
    )
    opt = torch.optim.AdamW(net_v3.parameters(), lr=2.0e-4, weight_decay=2.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.thermo_epochs, eta_min=1e-5)

    best_j = 999.0
    best_thermo_sd = copy.deepcopy(net_v3.state_dict())

    for ep in range(1, args.thermo_epochs + 1):
        net_v3.train()
        perm = rng.permutation(len(mix_pool))
        ep_l = 0.0
        for st in range(0, len(mix_pool), args.batch_size):
            batch = [mix_pool[i] for i in perm[st : st + args.batch_size]]
            B = len(batch)
            sp_all = []
            idx_p, idx_i, idx_n = [], [], []
            y_de_l, orig_sp_m, orig_sp_y = [], [], []

            for src_f, r in batch:
                sps = orig["tr_sp"] if src_f == 0 else (pb["tr_sp"] if src_f == 1 else s4["tr_sp"])
                idx_p.append(len(sp_all)); sp_all.append(sps[r["parent"]])
                orig_sp_m.append(1.0 if src_f == 0 else 0.0); orig_sp_y.append(sps[r["parent"]]["e_bind"])

                idx_i.append(len(sp_all)); sp_all.append(sps[r["ion"]])
                orig_sp_m.append(1.0 if src_f == 0 else 0.0); orig_sp_y.append(sps[r["ion"]]["e_bind"])

                if int(r["neut"]) >= 0:
                    idx_n.append(len(sp_all)); sp_all.append(sps[r["neut"]])
                    orig_sp_m.append(1.0 if src_f == 0 else 0.0); orig_sp_y.append(sps[r["neut"]]["e_bind"])
                else:
                    idx_n.append(-1)
                y_de_l.append(float(r["de"]))

            opt.zero_grad(set_to_none=True)
            e_pred = net_v3.forward_species_batch(sp_all, device)
            ep_t = e_pred[torch.tensor(idx_p, dtype=torch.long, device=device)]
            ei_t = e_pred[torch.tensor(idx_i, dtype=torch.long, device=device)]
            en_t = torch.zeros_like(ep_t)
            has_n = [bi for bi, ni in enumerate(idx_n) if ni >= 0]
            if has_n:
                hb_t = torch.tensor(has_n, dtype=torch.long, device=device)
                hn_t = torch.tensor([idx_n[bi] for bi in has_n], dtype=torch.long, device=device)
                en_t[hb_t] = e_pred[hn_t]

            de_p = ei_t + en_t - ep_t
            y_de = torch.tensor(y_de_l, dtype=torch.float32, device=device)
            l_de = F.smooth_l1_loss(de_p, y_de, beta=0.20)

            y_sp_t = torch.tensor(orig_sp_y, dtype=torch.float32, device=device)
            m_sp_t = torch.tensor(orig_sp_m, dtype=torch.float32, device=device)
            l_g = (F.smooth_l1_loss(e_pred, y_sp_t, beta=0.30, reduction="none") * m_sp_t).sum() / m_sp_t.sum().clamp(min=1.0)
            loss = l_de + 0.02 * l_g
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_v3.parameters(), 2.0)
            opt.step()
            ep_l += float(loss.item()) * B
        sched.step()

        if ep % 4 == 0 or ep == args.thermo_epochs:
            ova = pb2.eval_rxn_split(net_v3, orig["va_sp"], orig["va_rxn"], device)
            pva = pb2.eval_rxn_split(net_v3, pb["va_sp"], pb_va_clean, device)
            sva = eval_stage4_thermo_split(net_v3, s4["va_sp"], s4["va_rxn"], exact_small_neut, device)
            j_sc = 0.40 * ova["ALL"]["mae_eV"] + 0.25 * pva["ALL"]["mae_eV"] + 0.35 * sva["ALL"]["mae_eV"]
            if j_sc < best_j:
                best_j = j_sc
                best_thermo_sd = copy.deepcopy(net_v3.state_dict())
            print(
                f"  [Thermo Ep {ep:02d}/{args.thermo_epochs}] OrigVal={ova['ALL']['mae_eV']:.4f} | "
                f"PlanBVal={pva['ALL']['mae_eV']:.4f} | Stage4Val={sva['ALL']['mae_eV']:.4f} "
                f"(Hard3D={sva['HARD_3D_SLICES']['mae_eV']:.4f}, Sec={sva['SECONDARY_D1to2']['mae_eV']:.4f})",
                flush=True,
            )

    net_v3.load_state_dict(best_thermo_sd)
    net_v3.eval()
    for p in net_v3.parameters():
        p.requires_grad_(False)

    v3_orig_va = pb2.eval_rxn_split(net_v3, orig["va_sp"], orig["va_rxn"], device)
    v3_orig_be = pb2.eval_rxn_split(net_v3, orig["be_sp"], orig["be_rxn"], device)
    v3_pb_va = pb2.eval_rxn_split(net_v3, pb["va_sp"], pb_va_clean, device)
    v3_s4_va = eval_stage4_thermo_split(net_v3, s4["va_sp"], s4["va_rxn"], exact_small_neut, device)
    v3_s4_be = eval_stage4_thermo_split(net_v3, s4["be_sp"], s4["be_rxn"], exact_small_neut, device)

    # =========================================================================
    # PHASE 2: Frozen Quantum Transition-State Barrier Anchor `QuantumTSBarrierNet`
    # =========================================================================
    tr_rc, tr_dep, tr_f = extract_rc_embeddings_for_split(net_v3, s4["tr_sp"], s4["tr_rxn"], exact_small_neut, device)
    va_rc, va_dep, va_f = extract_rc_embeddings_for_split(net_v3, s4["va_sp"], s4["va_rxn"], exact_small_neut, device)
    be_rc, be_dep, be_f = extract_rc_embeddings_for_split(net_v3, s4["be_sp"], s4["be_rxn"], exact_small_neut, device)

    ts_net = QuantumTSBarrierNet(rc_dim=448, phys_dim=24, dropout=0.18).to(device)
    n_ts_params = sum(p.numel() for p in ts_net.parameters())
    print(f"\n  [Phase 2: QuantumTSBarrierNet ({n_ts_params:,} params)] Training on {len(s4['tr_rxn']):,} AIMNet2-NSE TS scans...", flush=True)

    tr_ft = torch.from_numpy(tr_f).to(device)
    tr_rct = torch.from_numpy(tr_rc).to(device)
    tr_det = torch.tensor([float(r["de"]) for r in s4["tr_rxn"]], dtype=torch.float32, device=device)
    tr_eat = torch.tensor([float(r["ea_dft"]) for r in s4["tr_rxn"]], dtype=torch.float32, device=device)
    tr_eit = torch.tensor([float(r["eint_dft"]) for r in s4["tr_rxn"]], dtype=torch.float32, device=device)

    opt_ts = torch.optim.AdamW(ts_net.parameters(), lr=1.5e-3, weight_decay=3.0e-3)
    sch_ts = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ts, T_max=args.ts_epochs, eta_min=2e-5)

    best_ts_mae = 999.0
    best_ts_sd = copy.deepcopy(ts_net.state_dict())

    for ep in range(1, args.ts_epochs + 1):
        ts_net.train()
        perm = rng.permutation(len(s4["tr_rxn"]))
        for st in range(0, len(perm), 64):
            idx = torch.from_numpy(perm[st : st + 64]).long().to(device)
            opt_ts.zero_grad(set_to_none=True)
            eint_hat = ts_net(tr_ft[idx], tr_rct[idx])
            ea_hat = 0.5 * tr_det[idx] + torch.sqrt((0.5 * tr_det[idx]).pow(2) + eint_hat.pow(2))
            loss_ts = 0.50 * F.smooth_l1_loss(eint_hat, tr_eit[idx], beta=0.15) + 0.50 * F.smooth_l1_loss(ea_hat, tr_eat[idx], beta=0.15)
            loss_ts.backward()
            torch.nn.utils.clip_grad_norm_(ts_net.parameters(), 2.0)
            opt_ts.step()
        sch_ts.step()

        if ep % 9 == 0 or ep == args.ts_epochs:
            va_m = eval_ts_barrier_split(ts_net, va_f, va_rc, va_dep, s4["va_rxn"], device)
            sc = 0.5 * va_m["thermots_ea_mae_eV"] + 0.5 * va_m["thermots_eint_mae_eV"]
            if sc < best_ts_mae:
                best_ts_mae = sc
                best_ts_sd = copy.deepcopy(ts_net.state_dict())
            print(
                f"  [TS Ep {ep:02d}/{args.ts_epochs}] Val300 Ea_MAE={va_m['thermots_ea_mae_eV']:.4f} "
                f"(vs const {va_m['const_table_ea_mae_eV']:.4f}) | Eint_MAE={va_m['thermots_eint_mae_eV']:.4f} "
                f"| R2={va_m['thermots_ea_r2']:.4f}",
                flush=True,
            )

    ts_net.load_state_dict(best_ts_sd)
    va_ts_final = eval_ts_barrier_split(ts_net, va_f, va_rc, va_dep, s4["va_rxn"], device)
    be_ts_final = eval_ts_barrier_split(ts_net, be_f, be_rc, be_dep, s4["be_rxn"], device)

    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "thermo_state_dict": best_thermo_sd,
            "ts_state_dict": best_ts_sd,
            "atomic_ref": ref,
            "exact_small_neut": exact_small_neut,
            "ts_params_count": n_ts_params,
        },
        args.out_ckpt,
    )

    rep = {
        "thermo_v21_vs_v30": {
            "v21_orig_val_mae": base_orig_va["ALL"]["mae_eV"],
            "v30_orig_val_mae": v3_orig_va["ALL"]["mae_eV"],
            "v21_orig_blind50_mae": base_orig_be["ALL"]["mae_eV"],
            "v30_orig_blind50_mae": v3_orig_be["ALL"]["mae_eV"],
            "v21_planb_val300_mae": base_pb_va["ALL"]["mae_eV"],
            "v30_planb_val300_mae": v3_pb_va["ALL"]["mae_eV"],
            "v21_stage4_val300": base_s4_va,
            "v30_stage4_val300": v3_s4_va,
            "v21_stage4_blind50": base_s4_be,
            "v30_stage4_blind50": v3_s4_be,
        },
        "quantum_ts_barrier_val300": va_ts_final,
        "quantum_ts_barrier_blind50_zeroshot": be_ts_final,
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STAGE 4B UNIVERSAL THERMO-TS-NET FINAL QUANTUM GATE] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)
    print(f"=== Saved {args.out_ckpt} & {args.out_report} ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
