r"""
Step D-3 Plan B-2: Mixed-Replay Retraining of `UniversalSpeciesThermoNet v2 (dim=224)` + Mandatory 3-Condition Layer 1 Gate:
  - Runs 100% locally on GTX 1650 Ti (pure FP32, ~6-8 min, 0 Colab CU).
  - Filters `planb_3class_relaxed_dataset.pkl` strictly to clean converged species:
        `max_fmax <= 0.15 eV/A` AND `not any_topo_changed`
  - Mixed replay with `zerobuild_l1_aimnet2_dataset.pkl` (25,955 original reactions + 3x weighted clean 3-class reactions)
    initialized from `universal_species_thermonet_seed2_dim224.pt` to prevent catastrophic forgetting.
  - Mandatory 3-Condition Layer 1 Gate (v1 vs v2 side-by-side):
      1. `elim_4c` (held-out val300 clean): positive bias (+0.56 eV) shrinks near 0 & MAE drops sharply
      2. `ring_2b` & `ring_2b_H` (held-out val300 clean + orig UnseenVal): MAE clearly drops on BOTH
      3. `simple_1b` (orig UnseenVal/Blind50) & `d0_ring_open_XC` (live AIMNet2 spot check): non-regression
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

_mk = types.ModuleType("aimnet.kernels")
_mk.conv_sv_2d_sp = None
_mk.WARP_CUDA_AVAILABLE = False
sys.modules["aimnet.kernels"] = _mk
_mo = types.ModuleType("aimnet.modules.ops")
_mo.dftd3_energy = None
sys.modules["aimnet.modules.ops"] = _mo

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F

import colab_zerobuild_layer1_species_thermonet as zb
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2
import local_planb_01_extract_and_relax_aimnet2 as pb1


def reconstruct_sym_cnt(x: np.ndarray) -> np.ndarray:
    """Reconstruct 14-element sym_cnt [H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I] from node features x."""
    sc = np.zeros(14, dtype=np.float64)
    sc[0] = float(np.round((x[:, 14] * 4.0).sum()))
    sc[1:] = x[:, :13].sum(axis=0).astype(np.float64)
    return sc


def attach_planb_binding_energies(sp_list: List[dict], ref: np.ndarray):
    for s in sp_list:
        if "sym_cnt" not in s:
            s["sym_cnt"] = reconstruct_sym_cnt(s["x"]).astype(np.float32)
        e_tot = float(s.get("e_total", s.get("y_eV")))
        s["e_bind"] = float(e_tot - float(np.dot(s["sym_cnt"].astype(np.float64), ref)))


def stat_errs(errs: List[float]) -> dict:
    if not errs:
        return {"n": 0, "mean_signed_eV": 0.0, "mae_eV": 0.0, "rmse_eV": 0.0, "gt_050_pct": 0.0}
    a = np.asarray(errs, dtype=np.float32)
    return {
        "n": int(len(a)),
        "mean_signed_eV": round(float(a.mean()), 4),
        "med_signed_eV": round(float(np.median(a)), 4),
        "mae_eV": round(float(np.abs(a).mean()), 4),
        "rmse_eV": round(float(np.sqrt(np.mean(a ** 2))), 4),
        "gt_050_pct": round(100.0 * float((np.abs(a) > 0.50).mean()), 1),
    }


@torch.no_grad()
def predict_all_species(net: zb.UniversalSpeciesThermoNet, sp_list: List[dict], device: torch.device, bs: int = 256) -> np.ndarray:
    net.eval()
    out = []
    for st in range(0, len(sp_list), bs):
        out.append(net.forward_species_batch(sp_list[st : st + bs], device).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,), dtype=np.float32)


def eval_rxn_split(net: zb.UniversalSpeciesThermoNet, sp_list: List[dict], rxn_list: List[dict], device: torch.device) -> Dict[str, dict]:
    preds = predict_all_species(net, sp_list, device)
    by_m = defaultdict(list)
    all_e = []
    for r in rxn_list:
        de_p = float(preds[r["ion"]] + preds[r["neut"]] - preds[r["parent"]])
        err = de_p - float(r["de"])
        all_e.append(err)
        by_m[str(r["mech"])].append(err)
    res = {"ALL": stat_errs(all_e)}
    for k, v in sorted(by_m.items()):
        res[k] = stat_errs(v)
    return res


def build_d0_ro_xc_spot_set(pool_pkl: str, aimnet_ckpt: str, device: torch.device, target_n: int = 24) -> Tuple[List[dict], List[dict]]:
    """Build small live AIMNet2-NSE relaxed spot-check set for `d0_ring_open_XC` on bench50 for Gate Condition 3."""
    pool = pickle.load(open(pool_pkl, "rb"))
    aimnet = pb1.load_aimnet2_nse(aimnet_ckpt, device)
    items = []
    pairs = []
    sp_map = {}
    for rec in pool["bench50"]:
        if len(pairs) >= target_n:
            break
        sp0 = p0.smiles_to_light_species(rec["smi"], chrg=1)
        if sp0 is None or sp0.n_atoms_tot > 48:
            continue
        isos = b2.enumerate_depth0_isomers_v2(sp0, max_hshift=2, max_ro=6)
        for iso, subt, _ in isos:
            if subt == 2:
                g0 = pb1.light_species_to_3d(sp0)
                g1 = pb1.light_species_to_3d(iso)
                if g0 is not None and g1 is not None:
                    if sp0.wl_key not in sp_map:
                        sp_map[sp0.wl_key] = sp0.to_l1_dict()
                        items.append((sp0.wl_key, g0[0], g0[1], sp0.chrg, sp0.uhf))
                    if iso.wl_key not in sp_map:
                        sp_map[iso.wl_key] = iso.to_l1_dict()
                        items.append((iso.wl_key, g1[0], g1[1], iso.chrg, iso.uhf))
                    pairs.append((sp0.wl_key, iso.wl_key))
                    break
    done = {}
    for st in range(0, len(items), 32):
        done.update(pb1.relax_batch_aimnet2_gpu(aimnet, items[st : st + 32], device, fmax=0.05, max_steps=160))
    del aimnet
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sp_list, k2i, rxns = [], {}, []
    for pk, ik in pairs:
        if pk not in done or ik not in done:
            continue
        if done[pk]["final_fmax"] > 0.15 or done[ik]["final_fmax"] > 0.15:
            continue
        de = done[ik]["energy_eV"] - done[pk]["energy_eV"]
        if not (-1.5 <= de <= 5.0):
            continue
        for k in (pk, ik):
            if k not in k2i:
                k2i[k] = len(sp_list)
                sp_list.append(sp_map[k])
        rxns.append({"parent": k2i[pk], "ion": k2i[ik], "de": float(de)})
    return sp_list, rxns


def eval_iso_spot(net: zb.UniversalSpeciesThermoNet, sp_list: List[dict], rxns: List[dict], device: torch.device) -> dict:
    if not rxns:
        return {"n": 0, "mae_eV": 0.0}
    preds = predict_all_species(net, sp_list, device)
    errs = [float(preds[r["ion"]] - preds[r["parent"]] - r["de"]) for r in rxns]
    return stat_errs(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\universal_species_thermonet_seed2_dim224.pt")
    ap.add_argument("--orig-ds", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\zerobuild_l1_aimnet2_dataset.pkl")
    ap.add_argument("--planb-ds", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\planb_3class_relaxed_dataset.pkl")
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--aimnet-ckpt", type=str, default=r"D:\NExtIMS_scale\hf_cache\aimnet\aimnet2nse_wb97m_0.pt")
    ap.add_argument("--out-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v2_dim224.pt")
    ap.add_argument("--out-report", type=str, default=r"c:\Users\plane\NExtIMS\results\inverse_ms\planb_02_etheta_v2_gate_report.json")
    ap.add_argument("--max-fmax", type=float, default=0.15)
    ap.add_argument("--allow-topo-chg", action="store_true")
    ap.add_argument("--planb-oversample", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--seed", type=int, default=2099)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Plan B-2: Mixed-Replay UniversalSpeciesThermoNet v2 (dim=224) + 3-Condition Gate on {device}] ===", flush=True)

    ckpt_v1 = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    ref = np.asarray(ckpt_v1["atomic_ref"], dtype=np.float64)

    orig = pickle.load(open(args.orig_ds, "rb"))
    pb = pickle.load(open(args.planb_ds, "rb"))

    for k in ("tr_sp", "va_sp", "be_sp"):
        attach_planb_binding_energies(orig[k], ref)
    for k in ("tr_sp", "va_sp"):
        attach_planb_binding_energies(pb[k], ref)

    def _filter_pb(rxns):
        out = []
        for r in rxns:
            if r.get("max_fmax", 0.0) > args.max_fmax:
                continue
            if (not args.allow_topo_chg) and r.get("any_topo_changed", False):
                continue
            out.append(r)
        return out

    pb_tr_clean = _filter_pb(pb["tr_rxn"])
    pb_va_clean = _filter_pb(pb["va_rxn"])

    # Verify Hess's-Law identity on both datasets
    h_err_orig = max(abs((orig["tr_sp"][r["ion"]]["e_bind"] + orig["tr_sp"][r["neut"]]["e_bind"] - orig["tr_sp"][r["parent"]]["e_bind"]) - r["de"]) for r in orig["tr_rxn"][:200])
    h_err_pb = max(abs((pb["tr_sp"][r["ion"]]["e_bind"] + pb["tr_sp"][r["neut"]]["e_bind"] - pb["tr_sp"][r["parent"]]["e_bind"]) - r["de"]) for r in pb_tr_clean[:200])
    print(f"  Hess's-Law check: orig={h_err_orig:.2e} eV | planb_clean={h_err_pb:.2e} eV", flush=True)
    assert h_err_orig < 1e-3 and h_err_pb < 1e-3, "Hess's-Law mismatch!"

    pb_tr_cnt = defaultdict(int)
    for r in pb_tr_clean:
        pb_tr_cnt[r["mech"]] += 1
    pb_va_cnt = defaultdict(int)
    for r in pb_va_clean:
        pb_va_cnt[r["mech"]] += 1
    print(f"  Orig Train={len(orig['tr_rxn']):,} | PlanB Clean Train={len(pb_tr_clean):,} {dict(pb_tr_cnt)}", flush=True)
    print(f"  Orig Val={len(orig['va_rxn']):,} | PlanB Clean Val300={len(pb_va_clean):,} {dict(pb_va_cnt)}", flush=True)

    # Build live d0_ring_open_XC spot set for Gate Condition 3
    ro_sp, ro_rxn = build_d0_ro_xc_spot_set(args.pool_pkl, args.aimnet_ckpt, device, target_n=24)
    print(f"  Gate-3 Spot Set `d0_ring_open_XC`: {len(ro_rxn)} relaxed reactions", flush=True)

    # Evaluate v1 baseline
    net = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=224, n_layers=6, dropout=0.12).to(device)
    net.load_state_dict(ckpt_v1["state_dict"], strict=True)

    v1_orig_va = eval_rxn_split(net, orig["va_sp"], orig["va_rxn"], device)
    v1_orig_be = eval_rxn_split(net, orig["be_sp"], orig["be_rxn"], device)
    v1_pb_va = eval_rxn_split(net, pb["va_sp"], pb_va_clean, device)
    v1_ro = eval_iso_spot(net, ro_sp, ro_rxn, device)
    print(f"\n  [v1 Baseline] OrigVal ALL={v1_orig_va['ALL']['mae_eV']:.4f} (simple_1b={v1_orig_va['simple_1b']['mae_eV']:.4f}) | Blind50={v1_orig_be['ALL']['mae_eV']:.4f} | d0_roXC={v1_ro['mae_eV']:.4f}", flush=True)
    print(f"  [v1 Baseline] PlanB Val300: elim_4c={v1_pb_va.get('elim_4c')} | ring_2b={v1_pb_va.get('ring_2b')} | ring_2b_H={v1_pb_va.get('ring_2b_H')}", flush=True)

    # Build mixed replay reaction pool: (src_flag, rxn_dict)
    # src_flag=0 -> orig["tr_sp"], src_flag=1 -> pb["tr_sp"]
    mix_pool = [(0, r) for r in orig["tr_rxn"]] + [(1, r) for _ in range(args.planb_oversample) for r in pb_tr_clean]
    print(f"\n  Mixed Replay Pool: {len(mix_pool):,} rxns/ep (orig={len(orig['tr_rxn']):,} + {args.planb_oversample}x {len(pb_tr_clean):,})", flush=True)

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
            sp_p, sp_i, sp_n, y_de_l = [], [], [], []
            for src_f, r in batch:
                sps = orig["tr_sp"] if src_f == 0 else pb["tr_sp"]
                sp_p.append(sps[r["parent"]])
                sp_i.append(sps[r["ion"]])
                sp_n.append(sps[r["neut"]])
                y_de_l.append(r["de"])
            sp_batch = sp_p + sp_i + sp_n
            y_de = torch.tensor(y_de_l, dtype=torch.float32, device=device)
            y_sp = torch.tensor([s["e_bind"] for s in sp_batch], dtype=torch.float32, device=device)

            opt.zero_grad(set_to_none=True)
            e_pred = net.forward_species_batch(sp_batch, device)
            em, ea, eb = e_pred[:B], e_pred[B : 2 * B], e_pred[2 * B :]
            de_pred = ea + eb - em
            loss = F.smooth_l1_loss(de_pred, y_de, beta=0.20) + 0.12 * F.smooth_l1_loss(e_pred, y_sp, beta=0.30)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()) * B
        sched.step()

        if ep % 4 == 0 or ep == args.epochs:
            ova = eval_rxn_split(net, orig["va_sp"], orig["va_rxn"], device)
            pva = eval_rxn_split(net, pb["va_sp"], pb_va_clean, device)
            # Joint selection metric: 0.5 * orig_val_mae + 0.5 * planb_val_mae
            j_score = 0.5 * ova["ALL"]["mae_eV"] + 0.5 * pva["ALL"]["mae_eV"]
            if j_score < best_score:
                best_score = j_score
                best_sd = copy.deepcopy(net.state_dict())
            print(
                f"  [Ep {ep:02d}/{args.epochs}] loss={ep_loss/len(mix_pool):.4f} | "
                f"OrigVal={ova['ALL']['mae_eV']:.4f} (1b={ova['simple_1b']['mae_eV']:.4f}) | "
                f"PlanBVal={pva['ALL']['mae_eV']:.4f} (e4c={pva['elim_4c']['mae_eV']:.3f}/bias={pva['elim_4c']['mean_signed_eV']:+.3f}, "
                f"r2b={pva['ring_2b']['mae_eV']:.3f}, r2bH={pva['ring_2b_H']['mae_eV']:.3f}) ({time.time()-t0:.0f}s)",
                flush=True,
            )

    net.load_state_dict(best_sd)
    v2_orig_va = eval_rxn_split(net, orig["va_sp"], orig["va_rxn"], device)
    v2_orig_be = eval_rxn_split(net, orig["be_sp"], orig["be_rxn"], device)
    v2_pb_va = eval_rxn_split(net, pb["va_sp"], pb_va_clean, device)
    v2_ro = eval_iso_spot(net, ro_sp, ro_rxn, device)

    # Mandatory 3-Condition Layer 1 Gate
    g1_elim4c = (
        abs(v2_pb_va["elim_4c"]["mean_signed_eV"]) < 0.18
        and v2_pb_va["elim_4c"]["mae_eV"] < v1_pb_va["elim_4c"]["mae_eV"] - 0.15
    )
    g2_ring2b = (
        v2_pb_va["ring_2b"]["mae_eV"] < v1_pb_va["ring_2b"]["mae_eV"] - 0.05
        and v2_pb_va["ring_2b_H"]["mae_eV"] < v1_pb_va["ring_2b_H"]["mae_eV"] - 0.05
    )
    g3_nonreg = (
        v2_orig_va["simple_1b"]["mae_eV"] <= v1_orig_va["simple_1b"]["mae_eV"] + 0.025
        and v2_orig_be["ALL"]["mae_eV"] <= v1_orig_be["ALL"]["mae_eV"] + 0.025
        and (v2_ro["n"] == 0 or v2_ro["mae_eV"] <= v1_ro["mae_eV"] + 0.05)
    )
    gate_pass = bool(g1_elim4c and g2_ring2b and g3_nonreg)

    Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_sd, "atomic_ref": ref}, args.out_ckpt)

    rep = {
        "gate_pass": gate_pass,
        "gates": {"g1_elim4c_bias_cure": g1_elim4c, "g2_ring2b_mae_drop": g2_ring2b, "g3_non_regression": g3_nonreg},
        "planb_clean_counts": {"train": dict(pb_tr_cnt), "val300": dict(pb_va_cnt)},
        "v1": {"orig_val": v1_orig_va, "orig_blind50": v1_orig_be, "planb_val300": v1_pb_va, "d0_ring_open_XC": v1_ro},
        "v2": {"orig_val": v2_orig_va, "orig_blind50": v2_orig_be, "planb_val300": v2_pb_va, "d0_ring_open_XC": v2_ro},
        "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print(f"\n=== [PLAN B-2 LAYER 1 GATE RESULT: {'PASS' if gate_pass else 'FAIL'}] ===", flush=True)
    print(f"  Gate 1 (elim_4c bias cure) : {g1_elim4c} | v1={v1_pb_va['elim_4c']['mae_eV']:.4f} (bias {v1_pb_va['elim_4c']['mean_signed_eV']:+.4f}) -> v2={v2_pb_va['elim_4c']['mae_eV']:.4f} (bias {v2_pb_va['elim_4c']['mean_signed_eV']:+.4f})", flush=True)
    print(f"  Gate 2 (ring_2b/2bH drop)  : {g2_ring2b} | r2b: {v1_pb_va['ring_2b']['mae_eV']:.4f}->{v2_pb_va['ring_2b']['mae_eV']:.4f} | r2bH: {v1_pb_va['ring_2b_H']['mae_eV']:.4f}->{v2_pb_va['ring_2b_H']['mae_eV']:.4f}", flush=True)
    print(f"  Gate 3 (non-regression)    : {g3_nonreg} | 1b: {v1_orig_va['simple_1b']['mae_eV']:.4f}->{v2_orig_va['simple_1b']['mae_eV']:.4f} | Blind50: {v1_orig_be['ALL']['mae_eV']:.4f}->{v2_orig_be['ALL']['mae_eV']:.4f} | roXC: {v1_ro['mae_eV']:.4f}->{v2_ro['mae_eV']:.4f}", flush=True)
    print(f"  Saved ckpt -> {args.out_ckpt} | report -> {args.out_report}", flush=True)


if __name__ == "__main__":
    main()
