r"""
NExtIMS-EyringNet Step 3: 100% Blind Evaluation (Fast Mode vs Test-Time Exact 3D GFN2-xTB Injection!)
  Evaluates ONE single unified model (`nextims_eyringnet_best.pt`) across:
    1. Fixed 50-molecule blind benchmark (48 NIST17 test + Real Shimadzu d9-THCO + Real HHCH) + Cayman d8-THCO:
         - Fast Mode (`1 ms/mol`): `RxnEnergyTeacherV2` fills the 4-dim physical slots `frag_rxn`
         - Exact Quantum Injection Mode (SAME single model & weights!): directly injects real 3D GFN2-xTB
           `[dE_simple, dE_rearr, dE_min, dIE_logit]` from the collision-free DAGs into `frag_rxn`!
    2. Double-Unseen 400 De Novo Structure Identification (Pure Single Forward Exact@1 + Top-3 + Real GC-MS Ranks)!
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_rag_mol_editor import _featurize_mol_dual
from precompute_exact_cut_quantum_cache import safe_boundaries
from eval_srmgt_v4_on_pools import comp_score, eval_pure, eval_real_pure
from train_rxn_energy_teacher_v2 import RxnEnergyTeacherV2, SIMPLE_MECHS, REARR_MECHS, mask_arr_to_u64
from train_nextims_eyringnet import NExtIMSEyringNet


def _build_exact_xtb_slots_for_dag(dag: dict, feat_tuple) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match a molecule's collision-free 3D GFN2-xTB DAG Depth-0 edges against `_featurize_mol_dual`'s
    exact `frag_mask` slots. Returns `(rxn_vals [K, 4], has_mask [K, 4])`.
    """
    f_masks = np.asarray(feat_tuple[6], dtype=np.uint64)
    af = feat_tuple[4]
    V = af.shape[0]
    K = len(f_masks)
    rxn_v = np.zeros((K, 4), dtype=np.float32)
    has_m = np.zeros((K, 4), dtype=np.bool_)

    e0 = dag.get("edges", {}).get(0, [])
    m0 = dag.get("edge_masks", {}).get(0, [])
    if not e0 or len(m0) != len(e0) or K == 0:
        return rxn_v, has_m

    full_mask = (1 << min(V, 64)) - 1
    u64_to_slot: Dict[int, Tuple[int, int]] = {}
    for k in range(K):
        if f_masks.ndim == 2:
            fm_k = mask_arr_to_u64(f_masks[k])
        else:
            fm_k = int(f_masks[k])
        cm_k = full_mask ^ fm_k
        if fm_k not in u64_to_slot:
            u64_to_slot[fm_k] = (k, +1)
        if cm_k not in u64_to_slot:
            u64_to_slot[cm_k] = (k, -1)

    agg: Dict[int, dict] = {}
    for e, msk in zip(e0, m0):
        im, _, _ = msk
        if len(im) != V:
            continue
        hit = u64_to_slot.get(mask_arr_to_u64(im))
        if hit is None:
            continue
        k_loc, sign = hit
        de_v = float(np.clip(e["de"], 0.10, 8.5))
        fr = float(np.clip(e["frac"], 0.02, 0.98))
        p_f = fr if sign > 0 else (1.0 - fr)
        logit_ie = float(np.clip(math.log(p_f / (1.0 - p_f)), -4.5, 4.5))
        mech = e.get("mech", e.get("ctype", ""))

        rec = agg.setdefault(k_loc, {"simp": 99.0, "rearr": 99.0, "best_de": 99.0, "best_ie": 0.0})
        if mech in SIMPLE_MECHS:
            rec["simp"] = min(rec["simp"], de_v)
        elif mech in REARR_MECHS:
            rec["rearr"] = min(rec["rearr"], de_v)
        if de_v < rec["best_de"]:
            rec["best_de"] = de_v
            rec["best_ie"] = logit_ie

    for k_loc, rec in agg.items():
        if rec["simp"] < 50.0:
            rxn_v[k_loc, 0] = rec["simp"]
            has_m[k_loc, 0] = True
        if rec["rearr"] < 50.0:
            rxn_v[k_loc, 1] = rec["rearr"]
            has_m[k_loc, 1] = True
        rxn_v[k_loc, 2] = rec["best_de"]
        has_m[k_loc, 2] = True
        rxn_v[k_loc, 3] = rec["best_ie"]
        has_m[k_loc, 3] = True
    return rxn_v, has_m


@torch.no_grad()
def predict_smiles_eyringnet(
    model: NExtIMSEyringNet,
    rxn_teacher: RxnEnergyTeacherV2,
    bde_t: BDETeacherGNN,
    rc_t: RadicalCationTeacherGNN,
    smiles_list: List[str],
    device: torch.device,
    amp_dtype,
    exact_dags_by_smi: Optional[Dict[str, dict]] = None,
) -> Dict[str, np.ndarray]:
    """
    Predict spectra for any SMILES list using ONE unified NExtIMS-EyringNet.
    If `exact_dags_by_smi` is provided, directly injects real 3D GFN2-xTB reaction thermochemistry
    into the matching physical slots `frag_rxn` (Test-Time Exact Quantum Injection!).
    """
    model.eval()
    rxn_teacher.eval()
    bde_t.eval()
    rc_t.eval()
    bit_shifts = np.arange(64, dtype=np.uint64)

    valid = [(s, f) for s in dict.fromkeys(smiles_list) if (f := _featurize_mol_dual(s)) is not None]
    out: Dict[str, np.ndarray] = {}

    for st in range(0, len(valid), 64):
        chunk = valid[st : st + 64]
        B = len(chunk)
        N_max = max(f[4].shape[0] for _, f in chunk)
        K_max = max(1, max(len(f[6]) for _, f in chunk))

        af = np.zeros((B, N_max, 14), dtype=np.uint8)
        ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        fm_u64 = np.zeros((B, K_max), dtype=np.uint64)
        fv = np.zeros((B, K_max), dtype=np.bool_)
        m1 = np.zeros((B, K_max), dtype=np.int32)
        m2 = np.zeros((B, K_max), dtype=np.int32)
        m0 = np.array([f[10] for _, f in chunk], dtype=np.int64)
        form12 = np.vstack([f[3] for _, f in chunk]).astype(np.float32)
        ecuts = np.zeros((B, K_max, 5), dtype=np.int64)
        cu = np.zeros((B, K_max, 2), dtype=np.int64)
        cv = np.zeros((B, K_max, 2), dtype=np.int64)

        for bi, (_, f) in enumerate(chunk):
            ln = f[4].shape[0]
            af[bi, :ln] = f[4]
            ac[bi, :ln, :ln] = f[5]
            am[bi, :ln] = True
            lf = len(f[6])
            if lf > 0:
                fm_u64[bi, :lf] = f[6]
                fv[bi, :lf] = True
                m1[bi, :lf] = f[7]
                m2[bi, :lf] = f[8]
                u_k, v_k, val_k, _ = safe_boundaries(f[5], np.array(f[6], dtype=np.uint64))
                cu[bi, :lf] = u_k
                cv[bi, :lf] = v_k
                ecuts[bi, :lf, 0] = u_k[:, 0]
                ecuts[bi, :lf, 1] = v_k[:, 0]
                ecuts[bi, :lf, 2] = u_k[:, 1]
                ecuts[bi, :lf, 3] = v_k[:, 1]
                ecuts[bi, :lf, 4] = val_k.sum(axis=1)

        f_bin = ((fm_u64[..., None] >> bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)
        af_t = torch.from_numpy(af).to(device)
        ac_t = torch.from_numpy(ac).long().to(device)
        am_t = torch.from_numpy(am).to(device)
        fb_t = torch.from_numpy(f_bin).to(device)
        fv_t = torch.from_numpy(fv).to(device)
        m1_t = torch.from_numpy(m1).long().to(device)
        m2_t = torch.from_numpy(m2).long().to(device)
        m0_t = torch.from_numpy(m0).to(device)
        form_t = torch.from_numpy(form12).to(device)
        ecuts_t = torch.from_numpy(ecuts).to(device)
        u_flat = torch.from_numpy(cu.reshape(B, K_max * 2)).to(device)
        v_flat = torch.from_numpy(cv.reshape(B, K_max * 2)).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            hb, hgb = bde_t.encode_atoms(af_t, ac_t, am_t)
            axh_t = bde_t.predict_xh(hb, hgb).float()
            bde2 = bde_t.predict_bonds(hb, hgb, ac_t, u_flat, v_flat).float().view(B, K_max, 2)

            hr, hrm, hrx = rc_t.encode_atoms(af_t, ac_t, am_t)
            ie_t, arc_t = rc_t.predict_mol_and_atoms(hr, hrm, hrx, am_t)
            rc2 = rc_t.predict_bonds(hr, hrm, ac_t, u_flat, v_flat).float().view(B, K_max, 2, 2)
            eq_t = torch.cat([bde2, rc2[..., 0], rc2[..., 1]], dim=-1)

            # 1) Predict 4-dim physical slots via RxnEnergyTeacherV2
            rxn_t = rxn_teacher(af_t, ac_t, am_t, fb_t, fv_t, m1_t, m2_t, m0_t, form_t, axh_t, ie_t.float(), arc_t.float(), ecuts_t, eq_t).float()

            # 2) Optional Test-Time Exact Quantum Injection: overwrite matched slots with REAL 3D GFN2-xTB!
            if exact_dags_by_smi is not None:
                rxn_np = rxn_t.cpu().numpy()
                for bi, (s, f) in enumerate(chunk):
                    dag = exact_dags_by_smi.get(s)
                    if dag is not None:
                        ev, hm = _build_exact_xtb_slots_for_dag(dag, f)
                        lk = ev.shape[0]
                        rxn_np[bi, :lk] = np.where(hm, ev, rxn_np[bi, :lk])
                rxn_t = torch.from_numpy(rxn_np).to(device)

            pred = model(af_t, ac_t, am_t, fb_t, fv_t, m1_t, m2_t, m0_t, form_t, axh_t, ie_t.float(), arc_t.float(), ecuts_t, eq_t, frag_rxn=rxn_t)

        pf = pred.float().cpu().numpy()
        for bi, (s, _) in enumerate(chunk):
            v = pf[bi]
            mx = float(v.max())
            out[s] = (v / mx).astype(np.float32) if mx > 1e-8 else np.zeros(1000, dtype=np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\NExtIMS_scale")
    ap.add_argument("--ckpt", default=r"D:\NExtIMS_scale\exp_eyringnet\nextims_eyringnet_best.pt")
    ap.add_argument("--rxn-ckpt", default=r"D:\NExtIMS_scale\exp_eyringnet\rxn_energy_teacher_v2.pt")
    ap.add_argument("--bench-pack", default=r"D:\NExtIMS_scale\exp_qsf\qsf_bench51_pack.pkl")
    ap.add_argument("--pools-cache", default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_eyringnet\nextims_eyringnet_blind_eval.json")
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

    model = NExtIMSEyringNet(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()

    rxn_t = RxnEnergyTeacherV2(d_model=128, n_layers=4, n_heads=4, dropout=0.10).to(device)
    rxn_t.load_state_dict(torch.load(args.rxn_ckpt, map_location=device, weights_only=True))
    rxn_t.eval()

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(root / "exp_bde_teacher" / "bde_teacher_best.pt", map_location=device, weights_only=True))
    bde_t.eval()

    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(root / "exp_xtb_teacher" / "rc_teacher_best.pt", map_location=device, weights_only=True))
    rc_t.eval()

    with open(args.bench_pack, "rb") as f:
        bench_db = pickle.load(f)

    smis51 = list({d["smi"] for d in bench_db.values()})
    dag_by_smi = {d["smi"]: d for d in bench_db.values()}

    mz_arr = np.arange(1, 1001, dtype=np.float32)
    def rcos(a, b): return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    def wcos(a, b): return rcos((mz_arr ** 0.5) * (np.maximum(a, 0) ** 0.5), (mz_arr ** 0.5) * (np.maximum(b, 0) ** 0.5))

    report = {"modes": {}}
    for mode_name, inject_map in (("Fast_TeacherSlots", None), ("Exact_3D_GFN2xTB_Injection", dag_by_smi)):
        pmap = predict_smiles_eyringnet(model, rxn_t, bde_t, rc_t, smis51, device, amp_dtype, exact_dags_by_smi=inject_map)
        raws, wcs, bps, maes, pg_raws = [], [], 0, [], []
        recs = []
        for mid, d in bench_db.items():
            if d["split"] != "bench50":
                continue
            obs = d["obs"].astype(np.float32)
            obs = obs / (obs.max() + 1e-12) * 100.0
            pg = d["pg_pred"].astype(np.float32)
            pg = pg / (pg.max() + 1e-12) * 100.0
            pr = pmap[d["smi"]] * 100.0
            rc, wc = rcos(pr, obs), wcos(pr, obs)
            raws.append(rc); wcs.append(wc); pg_raws.append(rcos(pg, obs))
            if int(np.argmax(pr)) == int(np.argmax(obs)): bps += 1
            m0 = int(d["m0_mass"])
            maes.append(abs(float(obs[m0 - 1]) - float(pr[m0 - 1])) if 1 <= m0 <= 1000 else 0.0)
            recs.append({
                "id": mid, "raw": round(rc, 4), "wcos": round(wc, 4),
                "p297": round(float(pr[296]), 1), "p314": round(float(pr[313]), 1), "p260": round(float(pr[259]), 1),
                "top5": [(int(i + 1), round(float(pr[i]), 1)) for i in np.argsort(-pr)[:5] if pr[i] >= 2.0],
            })
        d8_p = pmap[bench_db["Ref_d8_THCO"]["smi"]] * 100.0
        d8_rat = round(float(d8_p[296] / max(d8_p[313], 1e-6)), 3)
        d8_keys = {str(m): round(float(d8_p[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)}
        d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
        hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
        d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
        contrast = round(d9_rat / max(d8_rat, 1e-6), 2)
        wins = sum(1 for a, b in zip(raws, pg_raws) if a > b + 1e-4)
        losses = sum(1 for a, b in zip(raws, pg_raws) if a < b - 1e-4)

        print(f"\n=== [NExtIMS-EyringNet | {mode_name}] (100% BLIND 50 MOLS + d8-THCO) ===", flush=True)
        print(f"  MeanRaw={np.mean(raws):.4f} (Med={np.median(raws):.4f}) | MeanWCos={np.mean(wcs):.4f} | BP={bps}/50 | M+_MAE={np.mean(maes):.1f} | vs PG W/L={wins}/{losses}", flush=True)
        print(f"  [Real_d9_THCO] Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
        print(f"  [Real_HHCH   ] Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
        print(f"  [Cayman d8   ] 297/314={d8_rat:.3f} | Contrast(d9/d8)={contrast:.2f}x | Key={d8_keys}", flush=True)

        report["modes"][mode_name] = {
            "mean_raw": round(float(np.mean(raws)), 4), "median_raw": round(float(np.median(raws)), 4),
            "mean_wcos": round(float(np.mean(wcs)), 4), "bp": bps, "m_plus_mae": round(float(np.mean(maes)), 1),
            "vs_pg_wins": wins, "vs_pg_losses": losses,
            "real_d9_thco": d9_r, "real_hhch": hh_r,
            "d9_297_314": d9_rat, "d8_297_314": d8_rat, "contrast_d9_d8": contrast, "d8_keys": d8_keys,
        }

    # Double-Unseen 400 Single-Model Structure Identification (Fast Teacher Mode!)
    print("\n=== [Double-Unseen 400 Pure Single-Model Structure Identification] ===", flush=True)
    with open(args.pools_cache, "rb") as f:
        cache = pickle.load(f)
    all_smis = sorted({s for sk in ("test_records", "real_records") for r in cache[sk] for s in r["smiles"]})
    t_p = time.time()
    p_all = predict_smiles_eyringnet(model, rxn_t, bde_t, rc_t, all_smis, device, amp_dtype, exact_dags_by_smi=None)
    print(f"  Predicted {len(p_all):,} Double-Unseen candidate SMILES in {time.time()-t_p:.1f}s", flush=True)
    for sk in ("test_records", "real_records"):
        for r in cache[sk]:
            r["eyr"] = np.stack([p_all.get(s, np.zeros(1000, dtype=np.float32)) for s in r["smiles"]]).astype(np.float32)

    pure = eval_pure(cache["test_records"], lambda r: comp_score(r["obs"], r["eyr"]))
    real_pure = eval_real_pure(cache["real_records"], lambda r: comp_score(r["obs"], r["eyr"]))
    print(
        f"  [EyringNet PURE SINGLE] Double-Unseen 400 Exact@1={pure['hits']}/400 ({pure['exact_top1']*100:.2f}%) | "
        f"Top3={pure['top3']*100:.2f}% | Real={[(x['name'].split()[0], x['rank']) for x in real_pure]}",
        flush=True,
    )
    report["double_unseen_400_pure_single"] = {
        "hits": pure["hits"], "exact_top1": round(pure["exact_top1"], 4), "top3": round(pure["top3"], 4),
        "real_ranks": real_pure,
    }
    report["wall_sec"] = round(time.time() - t0, 1)
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved EyringNet blind evaluation report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
