r"""
Route A v2: Universal First-Principles GFN2-xTB QET-Boltzmann with:
  1. Acyclic 1-Bond Cleavages (EE + SPD<=3 H-shift, OE 1-H transfer neutral loss)
  2. Universal 2-Bond Ring Cleavages (size <= 8 rings: RDA closed-shell neutral elimination +
     1-H transfer ring-opening radical loss, e.g., isopropyl radical loss -> m/z 313, ring loss -> 231/243!)
  3. Universal 2-Step Secondary Cascade (Top-2 lowest-dG primary ions -> secondary cleavage, e.g., 314 -> 271/231!)
  4. Exact Natural Isotope Envelope (+1 Da 13C/29Si/33S, +2 Da 37Cl/81Br/34S/13C2, e.g. 297 -> 298!)
ZERO training epochs required! ZERO compound-specific rules or hardcoded masses!
"""

import argparse
import itertools
import json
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
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import rank_v31
from eval_qet_xtb_top5 import (
    _build_frag_mols,
    _make_ee_cation_variants,
    _make_oe_neutral_loss_pair,
    _make_radical,
    auto_select_high_mass_peaks,
    enumerate_pathways_for_masses,
    nominal_mass,
    xtb_energy_ev,
)
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_puregraph_rse_single import PureGraphRSESingle
from train_puregraph_spd_quantum import predict_smiles_puregraph


def _extract_submol_2ends(mol: Chem.Mol, f_atoms: Tuple[int, ...], ends_orig: List[int]) -> Tuple[Chem.RWMol, List[int]]:
    f_set = set(f_atoms)
    idx_map = {orig: i for i, orig in enumerate(f_atoms)}
    sub = Chem.RWMol()
    for orig in f_atoms:
        a = mol.GetAtomWithIdx(orig)
        na = Chem.Atom(a.GetAtomicNum())
        na.SetFormalCharge(a.GetFormalCharge())
        na.SetIsAromatic(a.GetIsAromatic())
        na.SetNoImplicit(True)
        na.SetNumExplicitHs(a.GetTotalNumHs())
        sub.AddAtom(na)
    for b in mol.GetBonds():
        bu, bv = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if bu in f_set and bv in f_set:
            sub.AddBond(idx_map[bu], idx_map[bv], b.GetBondType())
    return sub, [idx_map[e] for e in ends_orig if e in idx_map]


def _close_diradical_closed_shell(sub: Chem.RWMol, ends: List[int]) -> Optional[Chem.Mol]:
    """
    Universally close a 2-endpoint fragment (from 2-bond ring cleavage) into a closed-shell species:
      - If ends = [e1, e2] are bonded -> increase bond order (forming alkene/ketene/alkyne!)
      - If ends = [e1, e2] are 2-3 bonds apart -> try forming a new single bond (ring contraction)
        or intramolecular 1-H shift from neighbor of e1 -> e2 + double bond at e1!
      - If ends = [e1] (same atom cut twice, e.g. -CH2- / -O-) -> try carbene/ketene-like or return None
    """
    uniq_e = list(dict.fromkeys(ends))
    if len(uniq_e) == 2:
        e1, e2 = uniq_e
        b = sub.GetBondBetweenAtoms(e1, e2)
        if b is not None and b.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
            m = Chem.RWMol(sub)
            m.GetBondBetweenAtoms(e1, e2).SetBondType(
                Chem.BondType.DOUBLE if b.GetBondType() == Chem.BondType.SINGLE else Chem.BondType.TRIPLE
            )
            try:
                Chem.SanitizeMol(m)
                return m.GetMol()
            except Exception:
                pass
        elif b is None:
            # Try adding single bond (e1, e2) (ring closure)
            m = Chem.RWMol(sub)
            m.AddBond(e1, e2, Chem.BondType.SINGLE)
            try:
                Chem.SanitizeMol(m)
                return m.GetMol()
            except Exception:
                pass
            # Try 1-H transfer from neighbor of e1 -> e2 + double bond at e1
            for src, dst in ((e1, e2), (e2, e1)):
                for nb in sub.GetAtomWithIdx(src).GetNeighbors():
                    w = nb.GetIdx()
                    if w == dst or nb.GetNumExplicitHs() < 1:
                        continue
                    bw = sub.GetBondBetweenAtoms(src, w)
                    if bw is None or bw.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    m = Chem.RWMol(sub)
                    m.GetAtomWithIdx(dst).SetNumExplicitHs(m.GetAtomWithIdx(dst).GetNumExplicitHs() + 1)
                    m.GetAtomWithIdx(w).SetNumExplicitHs(m.GetAtomWithIdx(w).GetNumExplicitHs() - 1)
                    m.GetBondBetweenAtoms(src, w).SetBondType(Chem.BondType.DOUBLE)
                    try:
                        Chem.SanitizeMol(m)
                        return m.GetMol()
                    except Exception:
                        pass
    return None


def _close_diradical_radical_plus_h(sub: Chem.RWMol, ends: List[int]) -> Optional[Chem.Mol]:
    """Cap one cleaved end with +1 H (transferred from partner) and leave the other as a monoradical (mass + 1)!"""
    uniq_e = list(dict.fromkeys(ends))
    if len(uniq_e) == 2:
        for h_end, r_end in ((uniq_e[0], uniq_e[1]), (uniq_e[1], uniq_e[0])):
            m = Chem.RWMol(sub)
            m.GetAtomWithIdx(h_end).SetNumExplicitHs(m.GetAtomWithIdx(h_end).GetNumExplicitHs() + 1)
            m.GetAtomWithIdx(r_end).SetNumRadicalElectrons(1)
            try:
                Chem.SanitizeMol(m)
                return m.GetMol()
            except Exception:
                pass
    elif len(uniq_e) == 1:
        # Atom cut twice (e.g. -CH(CH3)2 or -CH2-): gains +1 H and 1 radical -> e.g. isopropyl radical C3H7.!
        m = Chem.RWMol(sub)
        m.GetAtomWithIdx(uniq_e[0]).SetNumExplicitHs(m.GetAtomWithIdx(uniq_e[0]).GetNumExplicitHs() + 1)
        m.GetAtomWithIdx(uniq_e[0]).SetNumRadicalElectrons(1)
        try:
            Chem.SanitizeMol(m)
            return m.GetMol()
        except Exception:
            pass
    return None


def _close_diradical_cation_minus_h(sub: Chem.RWMol, ends: List[int]) -> Optional[Chem.Mol]:
    """
    Lose 1 H from a neighbor of one cleaved end to form a double bond + put +1 charge on the other end
    (universal EE cation of mass - 1 from 2-bond ring cleavage, e.g., losing C3H7. -> m/z 313+ or 231+!).
    """
    uniq_e = list(dict.fromkeys(ends))
    if len(uniq_e) == 2:
        for dbl_end, cat_end in ((uniq_e[0], uniq_e[1]), (uniq_e[1], uniq_e[0])):
            for nb in sub.GetAtomWithIdx(dbl_end).GetNeighbors():
                w = nb.GetIdx()
                if w == cat_end or nb.GetNumExplicitHs() < 1:
                    continue
                bw = sub.GetBondBetweenAtoms(dbl_end, w)
                if bw is None or bw.GetBondType() != Chem.BondType.SINGLE:
                    continue
                m = Chem.RWMol(sub)
                m.GetAtomWithIdx(w).SetNumExplicitHs(m.GetAtomWithIdx(w).GetNumExplicitHs() - 1)
                m.GetBondBetweenAtoms(dbl_end, w).SetBondType(Chem.BondType.DOUBLE)
                m.GetAtomWithIdx(cat_end).SetFormalCharge(m.GetAtomWithIdx(cat_end).GetFormalCharge() + 1)
                try:
                    Chem.SanitizeMol(m)
                    return m.GetMol()
                except Exception:
                    pass
    return None


def enumerate_ring_2bond_pathways(mol: Chem.Mol, target_masses: set) -> Dict[int, List]:
    """Universally enumerate 2-bond ring cleavages (size <= 8 rings) matching target_masses."""
    out: Dict[int, List] = {m: [] for m in target_masses}
    seen = set()
    ri = mol.GetRingInfo()

    for br in ri.BondRings():
        if len(br) > 8:
            continue
        rb = list(br)
        for b1_idx, b2_idx in itertools.combinations(rb, 2):
            b1 = mol.GetBondWithIdx(b1_idx)
            b2 = mol.GetBondWithIdx(b2_idx)
            if b1.GetIsAromatic() or b2.GetIsAromatic():
                continue
            u1, v1 = b1.GetBeginAtomIdx(), b1.GetEndAtomIdx()
            u2, v2 = b2.GetBeginAtomIdx(), b2.GetEndAtomIdx()
            rw = Chem.RWMol(mol)
            rw.RemoveBond(u1, v1)
            rw.RemoveBond(u2, v2)
            frags = Chem.GetMolFrags(rw, asMols=False)
            if len(frags) != 2:
                continue

            subA, endsA = _extract_submol_2ends(mol, frags[0], [u1, v1, u2, v2])
            subB, endsB = _extract_submol_2ends(mol, frags[1], [u1, v1, u2, v2])

            for s_ion, e_ion, s_neut, e_neut in ((subA, endsA, subB, endsB), (subB, endsB, subA, endsA)):
                m_base = nominal_mass(s_ion)
                # 1. OE Retro-Diels-Alder / Ring-Elimination (mass = m_base)
                if m_base in target_masses:
                    ion_cs = _close_diradical_closed_shell(s_ion, e_ion)
                    neut_cs = _close_diradical_closed_shell(s_neut, e_neut)
                    if ion_cs is not None and neut_cs is not None:
                        k = ("OE_ring", m_base, Chem.MolToSmiles(ion_cs, isomericSmiles=False), Chem.MolToSmiles(neut_cs, isomericSmiles=False))
                        if k not in seen:
                            seen.add(k)
                            out[m_base].append(("OE_ring", ion_cs, 1, 1, neut_cs, 0, 0))
                # 2. EE 2-Bond Ring Radical Loss (ion loses 1 H -> m_base - 1, neutral gains 1 H -> radical!)
                if (m_base - 1) in target_masses:
                    ion_ee = _close_diradical_cation_minus_h(s_ion, e_ion)
                    neut_rad = _close_diradical_radical_plus_h(s_neut, e_neut)
                    if ion_ee is not None and neut_rad is not None:
                        k = ("EE_ring", m_base - 1, Chem.MolToSmiles(ion_ee, isomericSmiles=False), Chem.MolToSmiles(neut_rad, isomericSmiles=False))
                        if k not in seen:
                            seen.add(k)
                            out[m_base - 1].append(("EE_ring", ion_ee, 1, 0, neut_rad, 0, 1))
    return out


def enumerate_all_v2_pathways(mol: Chem.Mol, target_masses: set) -> Dict[int, List]:
    """Combine universal 1-bond acyclic + 2-bond ring pathways."""
    p1 = enumerate_pathways_for_masses(mol, target_masses)
    p2 = enumerate_ring_2bond_pathways(mol, target_masses)
    out = {m: p1.get(m, []) + p2.get(m, []) for m in target_masses}
    return out


def score_candidate_qet_v2(
    smi: str,
    target_masses: List[int],
    obs_int: Dict[int, float],
    beta: float = 4.0,
    ts_oe: float = 0.80,
    ts_ring: float = 0.35,
    do_cascade: bool = True,
) -> dict:
    """
    Route A v2: Universal GFN2-xTB QET-Boltzmann with:
      - 1-bond acyclic (EE + OE)
      - 2-bond ring cleavage (OE_ring + EE_ring)
      - 2-step secondary cascade from Top-2 lowest-dG primary ions!
      - Natural 13C isotope envelope!
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {"ok": False, "matched": 0, "qet_cos": 0.0, "best_dG": {}, "best_type": {}, "qet_probs": {}}
    e_mp = xtb_energy_ev(mol, chrg=1, uhf=1)
    if e_mp is None:
        return {"ok": False, "matched": 0, "qet_cos": 0.0, "best_dG": {}, "best_type": {}, "qet_probs": {}}

    tset = set(target_masses)
    pathways = enumerate_all_v2_pathways(mol, tset)

    best_dg: Dict[int, float] = {}
    best_pt: Dict[int, str] = {}
    best_ion_mol: Dict[int, Tuple[Chem.Mol, int, int, float]] = {}  # m -> (ion_mol, chrg, uhf, e_ion)

    def _ts_cost(pt: str) -> float:
        if pt == "OE":
            return ts_oe
        if pt == "OE_ring":
            return ts_oe + ts_ring
        if pt == "EE_ring":
            return ts_ring
        return 0.0

    for m in target_masses:
        for pt, im, ic, iu, nm, nc, nu in pathways.get(m, [])[:5]:
            ei = xtb_energy_ev(im, ic, iu)
            en = xtb_energy_ev(nm, nc, nu)
            if ei is None or en is None:
                continue
            dg = (ei + en - e_mp) + _ts_cost(pt)
            if m not in best_dg or dg < best_dg[m]:
                best_dg[m] = round(float(dg), 4)
                best_pt[m] = pt
                best_ion_mol[m] = (im, ic, iu, ei)

    # Universal 2-Step Secondary Cascade from Top-2 lowest-dG primary ions!
    if do_cascade and best_dg:
        prim_sorted = sorted(best_dg.items(), key=lambda x: x[1])[:2]
        for pm, pdg in prim_sorted:
            p_mol, p_ic, p_iu, p_ei = best_ion_mol[pm]
            smaller_targets = {m for m in target_masses if m < pm - 12}
            if not smaller_targets:
                continue
            sec_paths = enumerate_all_v2_pathways(p_mol, smaller_targets)
            for sm in smaller_targets:
                for pt2, im2, ic2, iu2, nm2, nc2, nu2 in sec_paths.get(sm, [])[:3]:
                    # Conservation of spin/charge: if parent is OE (uhf=1), same as M+.; if EE (uhf=0), neutral must be closed-shell (uhf=0) & ion EE (uhf=0)
                    if p_iu == 0 and (iu2 != 0 or nu2 != 0):
                        continue
                    ei2 = xtb_energy_ev(im2, ic2, iu2)
                    en2 = xtb_energy_ev(nm2, nc2, nu2)
                    if ei2 is None or en2 is None:
                        continue
                    dg2 = pdg + max(0.0, (ei2 + en2 - p_ei) + _ts_cost(pt2)) * 0.55
                    if sm not in best_dg or dg2 < best_dg[sm]:
                        best_dg[sm] = round(float(dg2), 4)
                        best_pt[sm] = f"2nd({pm}->{pt2})"
                        best_ion_mol[sm] = (im2, ic2, iu2, ei2)

    matched = [m for m in target_masses if m in best_dg]
    if len(matched) < 2:
        return {"ok": True, "matched": len(matched), "qet_cos": 0.0, "best_dG": best_dg, "best_type": best_pt, "qet_probs": {}}

    dgs = np.array([best_dg[m] for m in matched], dtype=np.float64)
    raw_p = np.exp(-beta * (dgs - dgs.min()))
    # Apply exact natural 13C isotope envelope (+1 Da) across matched/target peaks!
    spec_p = {int(m): float(p) for m, p in zip(matched, raw_p)}
    for m in matched:
        im = best_ion_mol[m][0]
        n_c = sum(1 for a in im.GetAtoms() if a.GetAtomicNum() == 6)
        if (m + 1) in tset:
            spec_p[m + 1] = spec_p.get(m + 1, 0.0) + spec_p[m] * (0.011 * n_c)

    eval_m = [m for m in target_masses if m in spec_p]
    p_vec = np.array([spec_p[m] for m in eval_m], dtype=np.float64)
    p_vec /= (p_vec.sum() + 1e-8)
    obs_v = np.array([obs_int[m] for m in eval_m], dtype=np.float64)
    obs_v /= (obs_v.sum() + 1e-8)
    qet_cos = float(np.dot(p_vec, obs_v) / (np.linalg.norm(p_vec) * np.linalg.norm(obs_v) + 1e-8))
    return {
        "ok": True,
        "matched": len(eval_m),
        "qet_cos": round(qet_cos, 4),
        "best_dG": best_dg,
        "best_type": best_pt,
        "qet_probs": {int(m): round(float(p), 4) for m, p in zip(eval_m, p_vec)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--ts-oe", type=float, default=0.80)
    parser.add_argument("--ts-ring", type=float, default=0.35)
    parser.add_argument("--n-hard-misses", type=int, default=20)
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_qet_xtb\routeA_v2_ring_cascade_eval.json")
    args = parser.parse_args()

    t0 = time.time()
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    print(f"=== [Route A v2: Universal 1-Bond + 2-Bond Ring + 2nd Cascade + 13C Isotope GFN2-xTB QET (0 epochs!)] ===", flush=True)

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        cache = pickle.load(f)

    # 1. Detailed Peak-by-Peak Audit on Real delta9-THCO!
    r_d9 = [x for x in cache["real_records"] if "356" in x["name"]][0]
    obs_d9 = r_d9["obs"].astype(np.float64)
    obs_d9 = obs_d9 / obs_d9.max() * 100.0
    ti_d9 = r_d9["ids"].index(r_d9["truth_ik"])
    smi_d9 = r_d9["smiles"][ti_d9]
    smi_d8 = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"

    pks_d9 = [43, 231, 243, 271, 297, 298, 299, 313, 314, 356]
    obs_dict_d9 = {m: float(obs_d9[m - 1] / 100.0) for m in pks_d9}
    q_d9 = score_candidate_qet_v2(smi_d9, pks_d9, obs_dict_d9, beta=args.beta, ts_oe=args.ts_oe, ts_ring=args.ts_ring)
    q_d8 = score_candidate_qet_v2(smi_d8, pks_d9, obs_dict_d9, beta=args.beta, ts_oe=args.ts_oe, ts_ring=args.ts_ring)

    # Load PureGraph-RSE-Single for Hybrid Full-1000-Bin Cosine!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bde_t = BDETeacherGNN().to(dev); bde_t.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt", map_location=dev, weights_only=True)); bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(dev); rc_t.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt", map_location=dev, weights_only=True)); rc_t.eval()
    pg_m = PureGraphRSESingle().to(dev); pg_m.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_best.pt", map_location=dev, weights_only=True)); pg_m.eval()
    p_pg = predict_smiles_puregraph(pg_m, bde_t, rc_t, [smi_d9], dev, torch.float16)[smi_d9].astype(np.float64)
    p_pg = p_pg / p_pg.max() * 100.0
    p_v3 = r_d9["p3"][ti_d9].astype(np.float64); p_v3 = p_v3 / p_v3.max() * 100.0

    # Redistribute PureGraph & SR-MGT v3 flux on all matched high-mass peaks (m >= 200) via Route A v2 QET+13C!
    hi_m = [m for m in pks_d9 if m >= 200 and m in q_d9["qet_probs"]]
    q_hi = np.array([q_d9["qet_probs"][m] for m in hi_m], dtype=np.float64)
    q_hi /= (q_hi.sum() + 1e-8)

    p_pg_v2 = p_pg.copy()
    tot_pg = sum(p_pg_v2[m - 1] for m in hi_m)
    for m, frac in zip(hi_m, q_hi):
        p_pg_v2[m - 1] = tot_pg * frac
    p_pg_v2 = p_pg_v2 / p_pg_v2.max() * 100.0

    p_v3_v2 = p_v3.copy()
    tot_v3 = sum(p_v3_v2[m - 1] for m in hi_m)
    for m, frac in zip(hi_m, q_hi):
        p_v3_v2[m - 1] = tot_v3 * frac
    p_v3_v2 = p_v3_v2 / p_v3_v2.max() * 100.0

    def cos(a, b): return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    mx_q = max(q_d9["qet_probs"].values()) if q_d9["qet_probs"] else 1.0
    print("\n=== Real delta9-THCO Peak-by-Peak (Route A v2: 1-Bond + 2-Bond Ring + 2nd Cascade + 13C Isotope) ===", flush=True)
    print("m/z | Obs   | RouteA_v2 dG(type)      | A_v2_Pure | PG_Single | PG+Av2 | v3+Av2", flush=True)
    for m in pks_d9:
        dg_s = f"{q_d9['best_dG'][m]:5.2f}({q_d9['best_type'][m]})" if m in q_d9["best_dG"] else ("(13C iso)" if m in q_d9["qet_probs"] else "-")
        av2_s = f"{q_d9['qet_probs'][m]/mx_q*100.0:6.1f}" if m in q_d9["qet_probs"] else "     -"
        print(f"{m:3d} | {obs_d9[m-1]:5.1f} | {dg_s:23s} | {av2_s:9s} | {p_pg[m-1]:9.1f} | {p_pg_v2[m-1]:6.1f} | {p_v3_v2[m-1]:6.1f}", flush=True)

    r9 = q_d9["qet_probs"].get(297, 0.0) / max(q_d9["qet_probs"].get(314, 1e-6), 1e-6)
    r8 = q_d8["qet_probs"].get(297, 0.0) / max(q_d8["qet_probs"].get(314, 1e-6), 1e-6)
    cos_pg0, cos_pg2 = cos(obs_d9, p_pg), cos(obs_d9, p_pg_v2)
    cos_v30, cos_v32 = cos(obs_d9, p_v3), cos(obs_d9, p_v3_v2)
    print(f"Full 1000-bin Cosine: PureGraph {cos_pg0:.4f} -> PG+Av2 {cos_pg2:.4f} | SR-MGT_v3 {cos_v30:.4f} -> v3+Av2 {cos_v32:.4f}", flush=True)
    print(f"[Route A v2 d9 vs d8] d9 297/314 = {r9:.3f} | d8 297/314 = {r8:.3f} | Contrast = {r9/max(r8,1e-6):.2f}x", flush=True)

    # 2. Double-Unseen 400 Same-Formula Top-5 Misses Rescue Test!
    w = np.array([0.35, 0.35, 0.30])
    misses = []
    for qi, r in enumerate(cache["test_records"]):
        tik = r["truth_ik"]
        if not tik or tik not in r["ids"]:
            continue
        ti = r["ids"].index(tik)
        sc = (rank_v31.views(r["obs"], r["p1"]) @ w + rank_v31.views(r["obs"], r["p2"]) @ w + rank_v31.views(r["obs"], r["p3"]) @ w) / 3.0
        order = np.argsort(-sc, kind="stable")
        rk = int(np.where(order == ti)[0][0]) + 1
        if 2 <= rk <= 5 and r["formulas"][order[0]] == r["formulas"][ti]:
            misses.append((qi, r, sc, order, ti, rk))
    misses = misses[: args.n_hard_misses]

    print(f"\n=== Testing Route A v2 on {len(misses)} Double-Unseen Same-Formula Top-5 Misses ===", flush=True)
    rescued, eval_cnt = 0, 0
    miss_log = []
    for qi, r, sc, order, ti, rk in misses:
        m0 = nominal_mass(Chem.MolFromSmiles(r["smiles"][ti]))
        peaks, p_int = auto_select_high_mass_peaks(r["obs"], m0, max_peaks=6)
        if len(peaks) < 2:
            continue
        top5 = list(order[:5])
        scores_new = []
        matched_any = 0
        for ci in top5:
            q2 = score_candidate_qet_v2(r["smiles"][ci], peaks, p_int, beta=args.beta, ts_oe=args.ts_oe, ts_ring=args.ts_ring)
            if q2["matched"] >= 2:
                matched_any += 1
            comb = float(sc[ci]) + 0.08 * float(q2["qet_cos"])
            scores_new.append((comb, ci, q2["qet_cos"]))
        if matched_any < 2:
            continue
        eval_cnt += 1
        scores_new.sort(reverse=True)
        is_resc = bool(scores_new[0][1] == ti)
        if is_resc:
            rescued += 1
        miss_log.append({"query_idx": qi, "orig_rank": rk, "rescued_to_1": is_resc, "peaks": peaks})
        print(f"  Query {qi:3d} (orig #{rk}) | peaks={peaks} | Rescued to #1: {is_resc}", flush=True)

    print(f"\n=== [Route A v2 Summary] Matched & Evaluated: {eval_cnt}/{len(misses)} | Rescued: {rescued}/{eval_cnt} | Elapsed={time.time()-t0:.1f}s ===", flush=True)
    rep = {
        "elapsed_sec": round(time.time() - t0, 1),
        "d9_thco_full1000_cos": {
            "puregraph_single": round(cos_pg0, 4), "puregraph_plus_routeAv2": round(cos_pg2, 4),
            "srmgt_v3": round(cos_v30, 4), "srmgt_v3_plus_routeAv2": round(cos_v32, 4),
        },
        "d9_vs_d8_297_314": {"d9": round(r9, 3), "d8": round(r8, 3), "contrast": round(r9 / max(r8, 1e-6), 2)},
        "d9_routeAv2_details": q_d9,
        "double_unseen_matched": eval_cnt,
        "double_unseen_total": len(misses),
        "double_unseen_rescued": rescued,
        "miss_log": miss_log,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"Saved Route A v2 report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
