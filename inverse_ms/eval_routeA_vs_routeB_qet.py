r"""
Direct Head-to-Head Comparison (Strictly SINGLE Zero-FP Model PureGraph-RSE-Single):
  1. Baseline Single: PureGraph-RSE-Single (no QET)
  2. Route B (Offline): PureGraph-RSE-Single + Offline ReactionEnergyTeacherGNN QET (beta=4.0, TS_OE=+0.80 eV)
  3. Route A (Real xTB): PureGraph-RSE-Single + Real GFN2-xTB Top-5 QET (beta=4.0, TS_OE=+0.80 eV)
Evaluates exact 297/314 ratio & contrast on delta9-THCO vs delta8-THCO, plus Top-5 reranking on Real delta9-THCO & HHCH!
"""

import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import rank_v31
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_rxn_teacher import ReactionEnergyTeacherGNN
from train_puregraph_rse_single import PureGraphRSESingle
from train_puregraph_spd_quantum import predict_smiles_puregraph
from train_rag_mol_editor import _featurize_mol_dual
from precompute_exact_cut_quantum_cache import safe_boundaries
from eval_qet_xtb_top5 import auto_select_high_mass_peaks, enumerate_pathways_for_masses, nominal_mass, xtb_energy_ev


def score_qet_with_ts_xtb(smi: str, target_masses: List[int], obs_int: Dict[int, float], beta: float = 4.0, ts_oe: float = 0.80) -> dict:
    """Universal GFN2-xTB QET-Boltzmann with RRKM tight-TS OE barrier (+0.80 eV)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {"ok": False, "qet_cos": 0.0, "qet_probs": {}, "best_dG": {}}
    e_mp = xtb_energy_ev(mol, chrg=1, uhf=1)
    if e_mp is None:
        return {"ok": False, "qet_cos": 0.0, "qet_probs": {}, "best_dG": {}}
    pathways = enumerate_pathways_for_masses(mol, set(target_masses))
    best_dg: Dict[int, float] = {}
    for m in target_masses:
        min_dg = None
        for ptype, ion_m, ic, iu, neut_m, nc, nu in pathways.get(m, [])[:6]:
            ei = xtb_energy_ev(ion_m, chrg=ic, uhf=iu)
            en = xtb_energy_ev(neut_m, chrg=nc, uhf=nu)
            if ei is None or en is None:
                continue
            dg = (ei + en - e_mp) + (ts_oe if ptype == "OE" else 0.0)
            if min_dg is None or dg < min_dg:
                min_dg = dg
        if min_dg is not None:
            best_dg[m] = round(float(min_dg), 4)
    matched = [m for m in target_masses if m in best_dg]
    if len(matched) < 2:
        return {"ok": True, "qet_cos": 0.0, "qet_probs": {}, "best_dG": best_dg}
    dgs = np.array([best_dg[m] for m in matched], dtype=np.float64)
    probs = np.exp(-beta * (dgs - dgs.min()))
    probs /= probs.sum()
    obs_v = np.array([obs_int[m] for m in matched], dtype=np.float64)
    obs_v /= (obs_v.sum() + 1e-8)
    qet_cos = float(np.dot(probs, obs_v) / (np.linalg.norm(probs) * np.linalg.norm(obs_v) + 1e-8))
    return {"ok": True, "qet_cos": round(qet_cos, 4), "qet_probs": {int(m): round(float(p), 4) for m, p in zip(matched, probs)}, "best_dG": best_dg}


@torch.no_grad()
def score_qet_offline_gnn(smi: str, target_masses: List[int], obs_int: Dict[int, float], rxn_t, bde_t, rc_t, device, beta: float = 4.0, ts_oe: float = 0.80) -> dict:
    """100% Offline ReactionEnergyTeacherGNN QET-Boltzmann (ZERO xTB at inference!)."""
    f = _featurize_mol_dual(smi)
    if f is None:
        return {"ok": False, "qet_cos": 0.0, "qet_probs": {}, "best_dG": {}}
    N, K = f[4].shape[0], len(f[6])
    af_t = torch.from_numpy(f[4])[None].to(device)
    ac_t = torch.from_numpy(f[5])[None].long().to(device)
    am_t = torch.ones((1, N), dtype=torch.bool, device=device)
    hb, hgb = bde_t.encode_atoms(af_t, ac_t, am_t)
    axh_t = bde_t.predict_xh(hb, hgb).float()
    hr, hrm, hrx = rc_t.encode_atoms(af_t, ac_t, am_t)
    ie_p, arc_p = rc_t.predict_mol_and_atoms(hr, hrm, hrx, am_t)
    ha, spd, cat_r, axh_r, dq_r = rxn_t.encode_mol(af_t, ac_t, am_t, axh_t, arc_p.float())

    fm = np.array(f[6], dtype=np.uint64)
    u_k, v_k, val_k, _ = safe_boundaries(f[5], fm)
    bit_s = np.arange(64, dtype=np.uint64)
    tset = set(target_masses)
    best_dg: Dict[int, float] = {}

    for ki in range(K):
        if int(val_k[ki].sum()) != 1:
            continue
        m1, m2 = int(f[7][ki]), int(f[8][ki])
        cu_t = torch.tensor([[int(u_k[ki, 0])]], device=device)
        cv_t = torch.tensor([[int(v_k[ki, 0])]], device=device)
        bde_ev = bde_t.predict_bonds(hb, hgb, ac_t, cu_t, cv_t).float() / 23.0605
        for side_m, is_m1 in ((m1, True), (m2, False)):
            mask_f = ((fm[ki] >> bit_s[:N]) & 1).astype(np.float32) if is_m1 else (1.0 - ((fm[ki] >> bit_s[:N]) & 1).astype(np.float32))
            fmb = torch.from_numpy(mask_f)[None, None].to(device)
            if side_m in tset:
                de = rxn_t.predict_rxn(ha, spd, cat_r, axh_r, dq_r, am_t, fmb, cu_t, cv_t, torch.tensor([[0]], device=device), ie_p.float(), bde_ev).item()
                if side_m not in best_dg or de < best_dg[side_m]:
                    best_dg[side_m] = round(float(de), 4)
            if (side_m + 1) in tset:
                de = rxn_t.predict_rxn(ha, spd, cat_r, axh_r, dq_r, am_t, fmb, cu_t, cv_t, torch.tensor([[1]], device=device), ie_p.float(), bde_ev).item() + ts_oe
                if (side_m + 1) not in best_dg or de < best_dg[side_m + 1]:
                    best_dg[side_m + 1] = round(float(de), 4)

    matched = [m for m in target_masses if m in best_dg]
    if len(matched) < 2:
        return {"ok": True, "qet_cos": 0.0, "qet_probs": {}, "best_dG": best_dg}
    dgs = np.array([best_dg[m] for m in matched], dtype=np.float64)
    probs = np.exp(-beta * (dgs - dgs.min()))
    probs /= probs.sum()
    obs_v = np.array([obs_int[m] for m in matched], dtype=np.float64)
    obs_v /= (obs_v.sum() + 1e-8)
    qet_cos = float(np.dot(probs, obs_v) / (np.linalg.norm(probs) * np.linalg.norm(obs_v) + 1e-8))
    return {"ok": True, "qet_cos": round(qet_cos, 4), "qet_probs": {int(m): round(float(p), 4) for m, p in zip(matched, probs)}, "best_dG": best_dg}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"=== [Head-to-Head: Baseline Single vs Route A (Real xTB QET) vs Route B (Offline RxnTeacher QET)] ===", flush=True)

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        cache = pickle.load(f)

    bde_t = BDETeacherGNN().to(device); bde_t.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt", map_location=device, weights_only=True)); bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device); rc_t.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt", map_location=device, weights_only=True)); rc_t.eval()
    rxn_t = ReactionEnergyTeacherGNN().to(device); rxn_t.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_rxn_teacher\rxn_teacher_best.pt", map_location=device, weights_only=True)); rxn_t.eval()
    pg_m = PureGraphRSESingle().to(device); pg_m.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_best.pt", map_location=device, weights_only=True)); pg_m.eval()

    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"
    w_v = np.array([0.35, 0.35, 0.30])
    out = {}

    for r in cache["real_records"]:
        name = r["name"]
        obs = r["obs"]
        tik = r["truth_ik"]
        ti = r["ids"].index(tik)
        m0 = nominal_mass(Chem.MolFromSmiles(r["smiles"][ti]))
        peaks, p_int = auto_select_high_mass_peaks(obs, m0, max_peaks=6)

        # Strictly SINGLE Zero-FP model PureGraph-RSE-Single predictions!
        pg_map = predict_smiles_puregraph(pg_m, bde_t, rc_t, r["smiles"], device, amp_dtype)
        pg_preds = np.stack([pg_map.get(s, np.zeros(1000, dtype=np.float32)) for s in r["smiles"]])
        sc = rank_v31.views(obs, pg_preds) @ w_v
        order = np.argsort(-sc, kind="stable")
        orig_rk = int(np.where(order == ti)[0][0]) + 1
        top5 = list(order[:5])
        if ti not in top5:
            top5[-1] = ti

        print(f"\n--- {name} | Single PureGraph-RSE Orig Rank=#{orig_rk} | Peaks={peaks} ---", flush=True)
        rows = []
        for ci in top5:
            smi = r["smiles"][ci]
            qa = score_qet_with_ts_xtb(smi, peaks, p_int, beta=4.0, ts_oe=0.80)
            qb = score_qet_offline_gnn(smi, peaks, p_int, rxn_t, bde_t, rc_t, device, beta=4.0, ts_oe=0.80)
            rows.append({
                "orig_rank": int(np.where(order == ci)[0][0]) + 1,
                "is_truth": bool(ci == ti),
                "fwd_single": round(float(sc[ci]), 4),
                "routeA_qet_cos": qa["qet_cos"],
                "routeA_comb": round(float(sc[ci]) + 0.12 * qa["qet_cos"], 4),
                "routeA_probs": qa["qet_probs"],
                "routeB_qet_cos": qb["qet_cos"],
                "routeB_comb": round(float(sc[ci]) + 0.12 * qb["qet_cos"], 4),
                "routeB_probs": qb["qet_probs"],
            })
        rk_a = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda x: -x["routeA_comb"])) if x["is_truth"])
        rk_b = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda x: -x["routeB_comb"])) if x["is_truth"])
        for x in rows:
            mk = " <--- TRUTH" if x["is_truth"] else ""
            print(f"  Orig#{x['orig_rank']} | Single={x['fwd_single']:.4f} | RouteA(xTB)={x['routeA_qet_cos']:.3f}(comb={x['routeA_comb']:.4f}) | RouteB(GNN)={x['routeB_qet_cos']:.3f}(comb={x['routeB_comb']:.4f}){mk}", flush=True)
        print(f"  ==> {name}: Baseline Single=#{orig_rk} | +RouteA(xTB QET)=#{rk_a} | +RouteB(Offline RxnTeacher)=#{rk_b}", flush=True)

        d9_d8 = None
        if "356" in name:
            t_smi = r["smiles"][ti]
            qa9 = score_qet_with_ts_xtb(t_smi, [297, 314], {297: 1.0, 314: 0.113}, beta=4.0, ts_oe=0.80)
            qa8 = score_qet_with_ts_xtb(d8_smi, [297, 314], {297: 1.0, 314: 0.113}, beta=4.0, ts_oe=0.80)
            qb9 = score_qet_offline_gnn(t_smi, [297, 314], {297: 1.0, 314: 0.113}, rxn_t, bde_t, rc_t, device, beta=4.0, ts_oe=0.80)
            qb8 = score_qet_offline_gnn(d8_smi, [297, 314], {297: 1.0, 314: 0.113}, rxn_t, bde_t, rc_t, device, beta=4.0, ts_oe=0.80)
            ra9 = qa9["qet_probs"].get(297, 0) / max(qa9["qet_probs"].get(314, 1e-6), 1e-6)
            ra8 = qa8["qet_probs"].get(297, 0) / max(qa8["qet_probs"].get(314, 1e-6), 1e-6)
            rb9 = qb9["qet_probs"].get(297, 0) / max(qb9["qet_probs"].get(314, 1e-6), 1e-6)
            rb8 = qb8["qet_probs"].get(297, 0) / max(qb8["qet_probs"].get(314, 1e-6), 1e-6)
            d9_d8 = {
                "routeA_xTB_d9_297_314": round(ra9, 3), "routeA_xTB_d8_297_314": round(ra8, 3), "routeA_contrast": round(ra9 / max(ra8, 1e-6), 2),
                "routeB_GNN_d9_297_314": round(rb9, 3), "routeB_GNN_d8_297_314": round(rb8, 3), "routeB_contrast": round(rb9 / max(rb8, 1e-6), 2),
            }
            print(f"  [297/314 Reversal Proof] RouteA(xTB): d9={ra9:.3f} vs d8={ra8:.3f} ({ra9/max(ra8,1e-6):.2f}x) | RouteB(GNN): d9={rb9:.3f} vs d8={rb8:.3f} ({rb9/max(rb8,1e-6):.2f}x)", flush=True)

        out[name] = {"orig_rank": orig_rk, "routeA_rank": rk_a, "routeB_rank": rk_b, "d9_vs_d8": d9_d8, "candidates": rows}

    out_path = Path(r"D:\NExtIMS_scale\exp_qet_xtb\routeA_vs_routeB_head2head.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": round(time.time() - t0, 1), "results": out}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Head-to-Head comparison to {out_path}", flush=True)


if __name__ == "__main__":
    main()
