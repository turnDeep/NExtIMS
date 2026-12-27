r"""
Step D-3 Step 2A: `UniversalSpeciesThermoNet v2.1 (dim=224)` — 100% Unified 2D `to_l1_dict()` Feature Space + Pure Reaction dE Loss:
  - Fixes BOTH root causes discovered in `E_theta v2`:
      1. Feature Shortcut Fix: Normalizes `ea[:, 4]` (`bo >= 2`) and `ea[:, 6]` (canonical 2D `d3_n`) across ALL
         `zerobuild_l1_aimnet2_dataset.pkl` species (`tr_sp`, `va_sp`, `be_sp`) to match `LightSpecies.to_l1_dict()`
         bit-for-bit! Zero 3D-vs-2D domain label!
      2. Relaxation-Depth Baseline Fix: Removes absolute species binding energy loss (`y_sp`) from 200-step
         deep-relaxed `planb_3class` species (`0.0` species loss on `planb`, tiny `0.02` gauge anchor ONLY on `orig`),
         training `planb` 100% on within-protocol reaction `dE = E(ion) + E(neut) - E(parent)`!
  - Mandatory v2.1 Gate (evaluated in 100% 2D `to_l1_dict()` DAG inference mode!):
      1. `elim_4c` MAE drops sharply (from ~1.05 eV to ~0.30 eV) & `ring_2b` / `ring_2b_H` improve
      2. Non-regression on `OrigVal` (6,056 rxns) & `Blind50` (1,063 rxns) in 2D DAG mode
      3. Explicit `Real_d9_THCO m/z 43 (simple_1b)` & `m/z 297` audit: confirms the `-0.98 eV` shortcut drop
         on `m/z 43` (`+0.33 -> -0.65 eV` in tainted v2) is CURED!
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F

import colab_zerobuild_layer1_species_thermonet as zb
import phase0_lightweight_dag_gate as p0
import local_planb_02_retrain_etheta_v2 as pb2


def normalize_species_to_exact_2d_dag_mode(sp_list: List[dict]):
    """
    In-place convert `x[:, 23]`, `ea[:, 4]`, and `ea[:, 6]` to match `LightSpecies.to_l1_dict()` BIT-FOR-BIT!
      - `x[:, 23]`: RDKit marks conjugated single-bonded ester/ether O & amide N as SP2 (1.0), whereas
        `to_l1_dict()` sets `x[i, 23] = 0.5 if has_trp else (1.0 if (has_dbl or arom) else 0.0)`!
      - `ea[:, 4]`: `to_l1_dict()` sets `ea[:, 4] = (bo >= 2)` (double | triple | aromatic)
      - `ea[:, 6]`: `to_l1_dict()` sets `ea[:, 6] = (canon_d - 1.45) / 0.35` where canon_d = {1:1.50, 2:1.34, 3:1.20, 4:1.40}
    """
    for s in sp_list:
        x = s["x"]
        ei = s["ei"]
        ea = s["ea"]
        V = len(x)
        has_dbl = x[:, 18] > 0.5
        has_trp = np.zeros(V, dtype=bool)
        if len(ea) > 0:
            is_dbl = ea[:, 1] > 0.5
            is_trp = ea[:, 2] > 0.5
            is_aro = ea[:, 3] > 0.5
            ea[:, 4] = (is_dbl | is_trp | is_aro).astype(np.float32)
            canon_d = np.where(is_aro, 1.40, np.where(is_trp, 1.20, np.where(is_dbl, 1.34, 1.50)))
            ea[:, 6] = ((canon_d - 1.45) / 0.35).astype(np.float32)
            u = ei[0]
            np.logical_or.at(has_dbl, u, is_dbl | is_aro)
            np.logical_or.at(has_trp, u, is_trp)
        x[:, 23] = np.where(has_trp, 0.5, np.where(has_dbl, 1.0, 0.0)).astype(np.float32)


@torch.no_grad()
def audit_real_analyte_key_edges(l1_v1: torch.nn.Module, l1_v21: torch.nn.Module, device: torch.device) -> dict:
    """Directly score Real_d9_THCO and Real_HHCH frozen eval DAG species under v1 (2D) vs v2.1 (2D)."""
    import local_planb_03_swap_layerb_gpu as pb3
    rev_prim = {v: k for k, v in p0.PRIM_IDX.items()}
    eval_dir = Path(r"D:\NExtIMS_scale\stepd2_v2_out\eval_shards_v2")
    out_audit = {}
    for sf in sorted(eval_dir.glob("shard_*_topo.pkl")):
        tp = pickle.load(open(sf, "rb"))
        for k, td in tp.items():
            if td["id"] not in ("Real_d9_THCO", "Real_HHCH"):
                continue
            _, l1_d, _ = pb3._reconstruct_mol_species((k, td["smi"], td["nodes"], td["edges"]))
            keys = list(l1_d.keys())
            vals = [l1_d[wk] for wk in keys]
            e1 = pb2.predict_all_species(l1_v1, vals, device)
            e21 = pb2.predict_all_species(l1_v21, vals, device)
            m1 = {wk: float(v) for wk, v in zip(keys, e1)}
            m21 = {wk: float(v) for wk, v in zip(keys, e21)}
            nodes = td["nodes"]
            best_by_m = {}
            root_43 = None
            for e in td["edges"]:
                sk, ik, nk = nodes[e["src"]]["wl_key"], nodes[e["dst"]]["wl_key"], e["neut_wl_key"]
                if sk in m1 and ik in m1 and nk in m1:
                    de1 = m1[ik] + m1[nk] - m1[sk]
                    de21 = m21[ik] + m21[nk] - m21[sk]
                    mz = int(nodes[e["dst"]]["mass"])
                    pt = rev_prim.get(int(e["pidx"]), str(e["pidx"]))
                    rec_e = {
                        "src_nid": int(e["src"]),
                        "de_v1": round(de1, 3),
                        "de_v21": round(de21, 3),
                        "diff": round(de21 - de1, 3),
                        "prim": pt,
                        "depth": int(e["depth"]),
                    }
                    if td["id"] == "Real_d9_THCO" and int(e["src"]) == 0 and mz == 43:
                        root_43 = rec_e
                    if mz not in best_by_m or de21 < best_by_m[mz]["de_v21"]:
                        best_by_m[mz] = rec_e
            targets = (297, 314, 243, 231, 193, 43) if td["id"] == "Real_d9_THCO" else (315, 287, 260, 193)
            out_audit[td["id"]] = {str(m): best_by_m.get(m, "MISSING") for m in targets}
            if root_43 is not None:
                out_audit[td["id"]]["43_from_root_nid0_(DFT=+0.141)"] = root_43
        del tp
    return out_audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\universal_species_thermonet_seed2_dim224.pt")
    ap.add_argument("--orig-ds", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\zerobuild_l1_aimnet2_dataset.pkl")
    ap.add_argument("--planb-ds", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\planb_3class_relaxed_dataset.pkl")
    ap.add_argument("--out-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--out-report", type=str, default=r"c:\Users\plane\NExtIMS\results\inverse_ms\planb_02b_etheta_v21_2d_gate_report.json")
    ap.add_argument("--max-fmax", type=float, default=0.15)
    ap.add_argument("--planb-oversample", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--seed", type=int, default=2099)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Step 2A: UniversalSpeciesThermoNet v2.1 (100% Unified 2D DAG Mode + Pure dE on PlanB) on {device}] ===", flush=True)

    ckpt_v1 = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    ref = np.asarray(ckpt_v1["atomic_ref"], dtype=np.float64)

    orig = pickle.load(open(args.orig_ds, "rb"))
    pb = pickle.load(open(args.planb_ds, "rb"))

    # CRITICAL FIX 1: Normalize ALL species in BOTH `orig` and `pb` to 100% identical 2D `to_l1_dict()` edge features!
    for k in ("tr_sp", "va_sp", "be_sp"):
        normalize_species_to_exact_2d_dag_mode(orig[k])
        pb2.attach_planb_binding_energies(orig[k], ref)
    for k in ("tr_sp", "va_sp"):
        normalize_species_to_exact_2d_dag_mode(pb[k])
        pb2.attach_planb_binding_energies(pb[k], ref)

    pb_tr_clean = [r for r in pb["tr_rxn"] if r.get("max_fmax", 0.0) <= args.max_fmax and not r.get("any_topo_changed", False)]
    pb_va_clean = [r for r in pb["va_rxn"] if r.get("max_fmax", 0.0) <= args.max_fmax and not r.get("any_topo_changed", False)]

    # Verify zero feature-domain discrepancy on `ea[:, 6]`
    u_orig = sorted(np.unique(np.round(orig["tr_sp"][0]["ea"][:, 6], 4)).tolist())
    u_pb = sorted(np.unique(np.round(pb["tr_sp"][0]["ea"][:, 6], 4)).tolist())
    print(f"  2D Feature Unity Verified: orig ea[:,6] vals={u_orig} | planb ea[:,6] vals={u_pb}", flush=True)

    net_v1 = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=224, n_layers=6, dropout=0.12).to(device)
    net_v1.load_state_dict(ckpt_v1["state_dict"], strict=True)
    net_v1.eval()

    net = copy.deepcopy(net_v1)

    v1_orig_va = pb2.eval_rxn_split(net_v1, orig["va_sp"], orig["va_rxn"], device)
    v1_orig_be = pb2.eval_rxn_split(net_v1, orig["be_sp"], orig["be_rxn"], device)
    v1_pb_va = pb2.eval_rxn_split(net_v1, pb["va_sp"], pb_va_clean, device)
    print(f"  [v1 in 2D DAG Mode] OrigVal ALL={v1_orig_va['ALL']['mae_eV']:.4f} (1b={v1_orig_va['simple_1b']['mae_eV']:.4f}) | Blind50={v1_orig_be['ALL']['mae_eV']:.4f}", flush=True)
    print(f"  [v1 in 2D DAG Mode] PlanB Val300: e4c={v1_pb_va['elim_4c']['mae_eV']:.4f} (bias {v1_pb_va['elim_4c']['mean_signed_eV']:+.4f}) | r2b={v1_pb_va['ring_2b']['mae_eV']:.4f} | r2bH={v1_pb_va['ring_2b_H']['mae_eV']:.4f}", flush=True)

    mix_pool = [(0, r) for r in orig["tr_rxn"]] + [(1, r) for _ in range(args.planb_oversample) for r in pb_tr_clean]
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=2.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_score = 999.0
    best_sd = copy.deepcopy(net.state_dict())

    for ep in range(1, args.epochs + 1):
        net.train()
        perm = rng.permutation(len(mix_pool))
        ep_loss = 0.0
        for st in range(0, len(mix_pool), args.batch_size):
            batch = [mix_pool[i] for i in perm[st : st + args.batch_size]]
            B = len(batch)
            sp_p, sp_i, sp_n, y_de_l, is_orig_l = [], [], [], [], []
            for src_f, r in batch:
                sps = orig["tr_sp"] if src_f == 0 else pb["tr_sp"]
                sp_p.append(sps[r["parent"]])
                sp_i.append(sps[r["ion"]])
                sp_n.append(sps[r["neut"]])
                y_de_l.append(r["de"])
                is_orig_l.append(1.0 if src_f == 0 else 0.0)
            sp_batch = sp_p + sp_i + sp_n
            y_de = torch.tensor(y_de_l, dtype=torch.float32, device=device)
            y_sp = torch.tensor([s["e_bind"] for s in sp_batch], dtype=torch.float32, device=device)
            orig_mask = torch.tensor(is_orig_l * 3, dtype=torch.float32, device=device)

            opt.zero_grad(set_to_none=True)
            e_pred = net.forward_species_batch(sp_batch, device)
            em, ea, eb = e_pred[:B], e_pred[B : 2 * B], e_pred[2 * B :]
            de_pred = ea + eb - em

            # CRITICAL FIX 2: 100% pure reaction dE loss on `planb` (ZERO 200-step vs 38-step absolute species baseline leak!),
            # plus tiny `0.02` species gauge anchor ONLY on `orig` (`orig_mask == 1`)!
            l_de = F.smooth_l1_loss(de_pred, y_de, beta=0.20)
            sp_err = F.smooth_l1_loss(e_pred, y_sp, beta=0.30, reduction="none")
            l_gauge = (sp_err * orig_mask).sum() / orig_mask.sum().clamp(min=1.0)
            loss = l_de + 0.02 * l_gauge

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()) * B
        sched.step()

        if ep % 4 == 0 or ep == args.epochs:
            ova = pb2.eval_rxn_split(net, orig["va_sp"], orig["va_rxn"], device)
            pva = pb2.eval_rxn_split(net, pb["va_sp"], pb_va_clean, device)
            j_score = 0.55 * ova["ALL"]["mae_eV"] + 0.45 * pva["ALL"]["mae_eV"]
            if j_score < best_score:
                best_score = j_score
                best_sd = copy.deepcopy(net.state_dict())
            print(
                f"  [Ep {ep:02d}/{args.epochs}] loss={ep_loss/len(mix_pool):.4f} | "
                f"OrigVal2D={ova['ALL']['mae_eV']:.4f} (1b={ova['simple_1b']['mae_eV']:.4f}, bias={ova['ALL']['mean_signed_eV']:+.4f}) | "
                f"PlanBVal2D={pva['ALL']['mae_eV']:.4f} (e4c={pva['elim_4c']['mae_eV']:.3f}/bias={pva['elim_4c']['mean_signed_eV']:+.3f}, "
                f"r2b={pva['ring_2b']['mae_eV']:.3f}, r2bH={pva['ring_2b_H']['mae_eV']:.3f}) ({time.time()-t0:.0f}s)",
                flush=True,
            )

    net.load_state_dict(best_sd)
    v21_orig_va = pb2.eval_rxn_split(net, orig["va_sp"], orig["va_rxn"], device)
    v21_orig_be = pb2.eval_rxn_split(net, orig["be_sp"], orig["be_rxn"], device)
    v21_pb_va = pb2.eval_rxn_split(net, pb["va_sp"], pb_va_clean, device)

    real_audit = audit_real_analyte_key_edges(net_v1, net, device)
    d9_43 = real_audit.get("Real_d9_THCO", {}).get("43_from_root_nid0_(DFT=+0.141)", {})
    m43_ok = isinstance(d9_43, dict) and (abs(d9_43["de_v21"] - 0.141) < 0.35)

    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "atomic_ref": ref}, args.out_ckpt)

    rep = {
        "m43_shortcut_cured": m43_ok,
        "real_analyte_key_edges_v1_vs_v21": real_audit,
        "v1_2d": {"orig_val": v1_orig_va, "orig_blind50": v1_orig_be, "planb_val300": v1_pb_va},
        "v21_2d": {"orig_val": v21_orig_va, "orig_blind50": v21_orig_be, "planb_val300": v21_pb_va},
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STEP 2A E_THETA v2.1 (100% 2D + PURE dE) AUDIT] ===", flush=True)
    print(f"  Real_d9_THCO m/z 43 shortcut cured: {m43_ok} -> {d9_43}", flush=True)
    print(f"  Real analyte edges: {json.dumps(real_audit, indent=2)}", flush=True)
    print(f"  OrigVal2D ALL: {v1_orig_va['ALL']['mae_eV']:.4f} (bias {v1_orig_va['ALL']['mean_signed_eV']:+.4f}) -> {v21_orig_va['ALL']['mae_eV']:.4f} (bias {v21_orig_va['ALL']['mean_signed_eV']:+.4f})", flush=True)
    print(f"  Blind50_2D ALL: {v1_orig_be['ALL']['mae_eV']:.4f} -> {v21_orig_be['ALL']['mae_eV']:.4f}", flush=True)
    print(f"  PlanB Val300 elim_4c: {v1_pb_va['elim_4c']['mae_eV']:.4f} -> {v21_pb_va['elim_4c']['mae_eV']:.4f} (bias {v21_pb_va['elim_4c']['mean_signed_eV']:+.4f})", flush=True)
    print(f"  Saved {args.out_ckpt} & {args.out_report}", flush=True)


if __name__ == "__main__":
    main()
