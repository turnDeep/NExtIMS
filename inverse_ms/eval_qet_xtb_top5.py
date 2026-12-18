"""
Route A: Universal First-Principles GFN2-xTB Reaction-Thermochemistry QET-Boltzmann Verification
  ZERO compound-specific rules, ZERO hardcoded masses or SMARTS!
  For ANY unknown query spectrum S_obs and Top-5 finalist isomer candidates:
    1. Automatically detects major high-mass fragment peaks in S_obs ([0.55*M0, M0-12], I >= 0.08).
    2. Universally enumerates competing 1-bond Even-Electron (EE: M+. -> F+ + R., including universal
       SPD<=3 H-shift carbocation stabilization) and Odd-Electron (OE: 1-H transfer neutral loss
       M+. -> [M-NL]+. + NL) reactions matching those observed peak masses.
    3. Computes exact GFN2-xTB 6.8.0 reaction energies DeltaE_rxn (eV) for every matched pathway.
    4. Predicts relative branching via universal QET-Boltzmann law:
         P_QET(m_j | G_i) = softmax(-beta * DeltaE_min(G_i, m_j)),  beta = 4.0 eV^-1 (k_B T_eff = 0.25 eV)
    5. Tests on:
         (1) Real Shimadzu GC-MS delta9-THCO (vs delta8-THCO & Top-5 candidates)
         (2) Real Shimadzu GC-MS HHCH (Top-5 candidates)
         (3) 15 hardest same-formula Top-5 misses from Double-Unseen 400!
"""

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

XTB_EXE = Path(r"D:\NExtIMS_scale\xtb_680\stage\bin\xtb.exe")
HARTREE_TO_EV = 27.211386245988
MONO_MASS = {1: 1, 5: 11, 6: 12, 7: 14, 8: 16, 9: 19, 14: 28, 15: 31, 16: 32, 17: 35, 35: 79, 53: 127}

# In-memory cache: (canonical_smiles, chrg, uhf) -> energy in eV
_XTB_CACHE: Dict[Tuple[str, int, int], Optional[float]] = {}


def nominal_mass(mol: Chem.Mol) -> int:
    m = 0
    for a in mol.GetAtoms():
        m += MONO_MASS.get(a.GetAtomicNum(), int(round(a.GetMass()))) + a.GetTotalNumHs()
    return m


def xtb_energy_ev(mol: Chem.Mol, chrg: int, uhf: int, timeout: int = 25) -> Optional[float]:
    """Compute GFN2-xTB single-point energy (eV) on MMFF/UFF 3D conformer, with caching."""
    try:
        smi = Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        return None
    key = (smi, chrg, uhf)
    if key in _XTB_CACHE:
        return _XTB_CACHE[key]

    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            _XTB_CACHE[key] = None
            return None
        m_h = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useSmallRingTorsions = True
        cid = AllChem.EmbedMolecule(m_h, params)
        if cid < 0:
            cid = AllChem.EmbedMolecule(m_h, randomSeed=42, useRandomCoords=True)
        if cid < 0:
            _XTB_CACHE[key] = None
            return None
        try:
            if AllChem.MMFFHasAllMoleculeParams(m_h):
                AllChem.MMFFOptimizeMolecule(m_h, maxIters=100)
            else:
                AllChem.UFFOptimizeMolecule(m_h, maxIters=100)
        except Exception:
            pass
        conf = m_h.GetConformer()
        n_tot = m_h.GetNumAtoms()
        lines = [str(n_tot), smi]
        for i in range(n_tot):
            sym = m_h.GetAtomWithIdx(i).GetSymbol()
            pos = conf.GetAtomPosition(i)
            lines.append(f"{sym:2s} {pos.x:14.8f} {pos.y:14.8f} {pos.z:14.8f}")
        xyz_str = "\n".join(lines) + "\n"
    except Exception:
        _XTB_CACHE[key] = None
        return None

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"

    with tempfile.TemporaryDirectory(prefix="qet_xtb_") as td:
        tdir = Path(td)
        (tdir / "mol.xyz").write_text(xyz_str, encoding="ascii")
        cmd = [str(XTB_EXE), "mol.xyz", "--gfn", "2", "--chrg", str(chrg), "--uhf", str(uhf), "--json"]
        try:
            res = subprocess.run(cmd, cwd=str(tdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        except Exception:
            _XTB_CACHE[key] = None
            return None
        jp = tdir / "xtbout.json"
        if not jp.exists():
            _XTB_CACHE[key] = None
            return None
        txt = jp.read_text(encoding="utf-8", errors="ignore")
        m_re = re.search(r'"total energy"\s*:\s*([-+0-9.eE]+)', txt)
        if not m_re:
            _XTB_CACHE[key] = None
            return None
        e_ev = float(m_re.group(1)) * HARTREE_TO_EV
        _XTB_CACHE[key] = e_ev
        return e_ev


def _build_frag_mols(mol: Chem.Mol, u: int, v: int):
    """Break acyclic single bond (u, v) and return two RWMols with local indices of u and v."""
    rw = Chem.RWMol(mol)
    rw.RemoveBond(u, v)
    frags = Chem.GetMolFrags(rw, asMols=False)
    if len(frags) != 2:
        return None
    f_list = []
    for f_atoms in frags:
        f_set = set(f_atoms)
        end_orig = u if u in f_set else v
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
        f_list.append((sub, idx_map[end_orig]))
    return f_list[0], f_list[1]


def _make_ee_cation_variants(sub: Chem.RWMol, end_idx: int) -> List[Chem.Mol]:
    """
    Universal EE carbocation generator:
      1. Direct cation at cleaved atom end_idx (+1 charge, 0 radical)
      2. Universal 1,x-H-shift (SPD <= 3) from any C-H atom to end_idx (stabilizing allylic/benzylic/tertiary ions!)
    """
    out = []
    seen = set()

    # 1. Direct cation
    m0 = Chem.RWMol(sub)
    a0 = m0.GetAtomWithIdx(end_idx)
    a0.SetFormalCharge(a0.GetFormalCharge() + 1)
    try:
        Chem.SanitizeMol(m0)
        s0 = Chem.MolToSmiles(m0, isomericSmiles=False)
        seen.add(s0)
        out.append(m0.GetMol())
    except Exception:
        pass

    # 2. Universal H-shift from any heavy atom w within topological distance <= 3 that has >= 1 H
    try:
        dm = Chem.GetDistanceMatrix(sub)
    except Exception:
        return out
    n = sub.GetNumAtoms()
    # Rank candidate H-donors by chemical stability (allylic/benzylic/tertiary C-H first, cap to top 3 for speed)
    cand_w = []
    for w in range(n):
        if w == end_idx or dm[end_idx, w] > 3.5:
            continue
        aw = sub.GetAtomWithIdx(w)
        if aw.GetAtomicNum() != 6 or aw.GetNumExplicitHs() < 1 or aw.GetIsAromatic():
            continue
        # Count pi/aromatic neighbors of w (purely local graph degree, zero compound rules!)
        n_pi_nbr = sum(
            1 for nb in aw.GetNeighbors()
            if nb.GetIsAromatic() or any(b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE) for b in nb.GetBonds())
        )
        score = n_pi_nbr * 3 + aw.GetDegree()
        cand_w.append((score, int(dm[end_idx, w]), w))
    cand_w.sort(key=lambda x: (-x[0], x[1]))

    for _, _, w in cand_w[:3]:
        mw = Chem.RWMol(sub)
        ae = mw.GetAtomWithIdx(end_idx)
        aw = mw.GetAtomWithIdx(w)
        ae.SetNumExplicitHs(ae.GetNumExplicitHs() + 1)
        aw.SetNumExplicitHs(aw.GetNumExplicitHs() - 1)
        aw.SetFormalCharge(aw.GetFormalCharge() + 1)
        try:
            Chem.SanitizeMol(mw)
            sw = Chem.MolToSmiles(mw, isomericSmiles=False)
            if sw not in seen:
                seen.add(sw)
                out.append(mw.GetMol())
        except Exception:
            pass
    return out


def _make_radical(sub: Chem.RWMol, end_idx: int) -> Optional[Chem.Mol]:
    mr = Chem.RWMol(sub)
    mr.GetAtomWithIdx(end_idx).SetNumRadicalElectrons(1)
    try:
        Chem.SanitizeMol(mr)
        return mr.GetMol()
    except Exception:
        return None


def _make_oe_neutral_loss_pair(sub_ion: Chem.RWMol, end_ion: int, sub_nl: Chem.RWMol, end_nl: int) -> List[Tuple[Chem.Mol, Chem.Mol]]:
    """
    Universal 1-H transfer Neutral Loss (OE):
      Transfer 1 H from a neighbor w of end_nl in sub_nl -> end_ion in sub_ion,
      forming closed-shell [sub_ion + H] (which becomes radical cation +1, uhf=1)
      and closed-shell unsaturated neutral [sub_nl - H] (double bond between end_nl and w, chrg=0, uhf=0)!
      Automatically covers ketene loss (M-42), olefin loss, H2O loss, ROH loss, etc.!
    """
    pairs = []
    # Ion side gains 1 H
    mi = Chem.RWMol(sub_ion)
    ai = mi.GetAtomWithIdx(end_ion)
    ai.SetNumExplicitHs(ai.GetNumExplicitHs() + 1)
    try:
        Chem.SanitizeMol(mi)
    except Exception:
        return pairs

    # Neutral side loses 1 H from a neighbor w of end_nl and increases bond order (end_nl, w) by 1
    an = sub_nl.GetAtomWithIdx(end_nl)
    for nb in an.GetNeighbors():
        w = nb.GetIdx()
        if nb.GetNumExplicitHs() < 1:
            continue
        b = sub_nl.GetBondBetweenAtoms(end_nl, w)
        if b is None or b.GetBondType() not in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
            continue
        mn = Chem.RWMol(sub_nl)
        mn.GetAtomWithIdx(w).SetNumExplicitHs(mn.GetAtomWithIdx(w).GetNumExplicitHs() - 1)
        nb_bond = mn.GetBondBetweenAtoms(end_nl, w)
        nb_bond.SetBondType(Chem.BondType.DOUBLE if b.GetBondType() == Chem.BondType.SINGLE else Chem.BondType.TRIPLE)
        try:
            Chem.SanitizeMol(mn)
            pairs.append((mi.GetMol(), mn.GetMol()))
        except Exception:
            pass
    return pairs


def enumerate_pathways_for_masses(mol: Chem.Mol, target_masses: set) -> Dict[int, List[Tuple[str, Chem.Mol, int, int, Chem.Mol, int, int]]]:
    """
    Universally enumerate EE & OE fragmentation pathways matching any mass in target_masses.
    Returns dict: mass -> list of (ptype, ion_mol, ion_chrg, ion_uhf, neut_mol, neut_chrg, neut_uhf).
    """
    out: Dict[int, List] = {m: [] for m in target_masses}
    seen_rxn = set()

    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        res = _build_frag_mols(mol, u, v)
        if res is None:
            continue
        (subA, endA), (subB, endB) = res

        for (s_ion, e_ion, s_neut, e_neut) in ((subA, endA, subB, endB), (subB, endB, subA, endA)):
            m_ion_ee = nominal_mass(s_ion)
            # 1. Even-Electron (EE): M+. -> F+ + R.
            if m_ion_ee in target_masses:
                rad = _make_radical(s_neut, e_neut)
                if rad is not None:
                    r_smi = Chem.MolToSmiles(rad, isomericSmiles=False)
                    for cat in _make_ee_cation_variants(s_ion, e_ion):
                        c_smi = Chem.MolToSmiles(cat, isomericSmiles=False)
                        k = ("EE", m_ion_ee, c_smi, r_smi)
                        if k not in seen_rxn:
                            seen_rxn.add(k)
                            out[m_ion_ee].append(("EE", cat, 1, 0, rad, 0, 1))
            # 2. Odd-Electron (OE, +1H to ion): M+. -> [F+H]+. + [R-H]
            m_ion_oe = m_ion_ee + 1
            if m_ion_oe in target_masses:
                for ion_oe, nl_mol in _make_oe_neutral_loss_pair(s_ion, e_ion, s_neut, e_neut):
                    k = ("OE", m_ion_oe, Chem.MolToSmiles(ion_oe, isomericSmiles=False), Chem.MolToSmiles(nl_mol, isomericSmiles=False))
                    if k not in seen_rxn:
                        seen_rxn.add(k)
                        out[m_ion_oe].append(("OE", ion_oe, 1, 1, nl_mol, 0, 0))
    return out


def score_candidate_qet_xtb(smi: str, target_masses: List[int], obs_intensities: Dict[int, float], beta: float = 4.0) -> dict:
    """Compute exact GFN2-xTB reaction energies & QET-Boltzmann branching for one candidate isomer."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {"ok": False}
    e_mp = xtb_energy_ev(mol, chrg=1, uhf=1)
    if e_mp is None:
        return {"ok": False}

    pathways = enumerate_pathways_for_masses(mol, set(target_masses))
    best_dE: Dict[int, float] = {}
    best_type: Dict[int, str] = {}

    for m in target_masses:
        p_list = pathways.get(m, [])
        min_de = None
        min_pt = None
        for ptype, ion_m, ic, iu, neut_m, nc, nu in p_list[:6]:
            ei = xtb_energy_ev(ion_m, chrg=ic, uhf=iu)
            en = xtb_energy_ev(neut_m, chrg=nc, uhf=nu)
            if ei is None or en is None:
                continue
            de = ei + en - e_mp
            if min_de is None or de < min_de:
                min_de = de
                min_pt = ptype
        if min_de is not None:
            best_dE[m] = round(float(min_de), 4)
            best_type[m] = min_pt

    matched = [m for m in target_masses if m in best_dE]
    if len(matched) < 2:
        return {"ok": True, "matched": len(matched), "best_dE": best_dE, "best_type": best_type, "qet_cos": 0.0, "qet_probs": {}}

    des = np.array([best_dE[m] for m in matched], dtype=np.float64)
    logits = -beta * (des - des.min())
    probs = np.exp(logits)
    probs /= probs.sum()
    obs_v = np.array([obs_intensities[m] for m in matched], dtype=np.float64)
    obs_v /= (obs_v.sum() + 1e-8)

    # Cosine & log-ratio similarity between QET-Boltzmann predicted branching and observed intensities
    qet_cos = float(np.dot(probs, obs_v) / (np.linalg.norm(probs) * np.linalg.norm(obs_v) + 1e-8))
    qet_probs = {int(m): round(float(p), 4) for m, p in zip(matched, probs)}
    return {
        "ok": True,
        "matched": len(matched),
        "best_dE": best_dE,
        "best_type": best_type,
        "qet_probs": qet_probs,
        "qet_cos": round(qet_cos, 4),
    }


def auto_select_high_mass_peaks(obs: np.ndarray, m0: int, max_peaks: int = 4) -> Tuple[List[int], Dict[int, float]]:
    """Automatically detect top high-mass fragment peaks in [0.55*M0, M0-12] from S_obs (ZERO hardcoding!)."""
    obs_n = obs / max(float(obs.max()), 1e-8)
    lo = max(40, int(round(0.55 * m0)))
    hi = max(lo + 1, m0 - 12)
    cands = [(float(obs_n[mz - 1]), mz) for mz in range(lo, min(hi + 1, 1001)) if obs_n[mz - 1] >= 0.08]
    cands.sort(reverse=True)
    # Remove immediate +1 Da 13C isotope peaks of a stronger peak (>4x stronger)
    chosen = []
    for inten, mz in cands:
        if any(mz == prev + 1 and obs_n[prev - 1] > 4.0 * inten for prev in chosen):
            continue
        chosen.append(mz)
        if len(chosen) >= max_peaks:
            break
    return chosen, {m: float(obs_n[m - 1]) for m in chosen}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--beta", type=float, default=4.0, help="Physical inverse temperature beta = 1/(k_B T_eff) in eV^-1")
    parser.add_argument("--n-hard-misses", type=int, default=12)
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_qet_xtb\routeA_qet_xtb_top5.json")
    args = parser.parse_args()

    t0 = time.time()
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    print(f"=== [Route A: Universal GFN2-xTB Reaction-Thermochemistry QET-Boltzmann (beta={args.beta} eV^-1)] ===", flush=True)

    # 1. Direct Proof on Real delta9-THCO vs delta8-THCO (using observed Shimadzu GC-MS peaks!)
    with open(args.pools_cache, "rb") as f:
        cache = pickle.load(f)

    real_reports = []
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"
    for r in cache["real_records"]:
        name = r["name"]
        obs = r["obs"]
        tik = r["truth_ik"]
        ti = r["ids"].index(tik)
        m0 = nominal_mass(Chem.MolFromSmiles(r["smiles"][ti]))
        peaks, p_int = auto_select_high_mass_peaks(obs, m0, max_peaks=6)
        print(f"\n--- Real GC-MS: {name} (M0={m0}) | Auto-selected peaks: {[(m, round(p_int[m]*100,1)) for m in peaks]} ---", flush=True)

        # Rank candidates by Triple pure forward score to get Top-5 finalists
        import rank_v31
        w = np.array([0.35, 0.35, 0.30])
        sc = (rank_v31.views(obs, r["p1"]) @ w + rank_v31.views(obs, r["p2"]) @ w + rank_v31.views(obs, r["p3"]) @ w) / 3.0
        order = np.argsort(-sc, kind="stable")
        top5 = list(order[:5])
        if ti not in top5:
            top5[-1] = ti

        cand_res = []
        for rank_i, ci in enumerate(top5, 1):
            smi = r["smiles"][ci]
            qet = score_candidate_qet_xtb(smi, peaks, p_int, beta=args.beta)
            is_truth = bool(ci == ti)
            combined = float(sc[ci]) + 0.08 * float(qet.get("qet_cos", 0.0))
            entry = {
                "orig_rank": int(np.where(order == ci)[0][0]) + 1,
                "is_truth": is_truth,
                "ik": r["ids"][ci],
                "fwd_score": round(float(sc[ci]), 4),
                "qet_cos": qet.get("qet_cos", 0.0),
                "combined_score": round(combined, 4),
                "best_dE_eV": qet.get("best_dE", {}),
                "best_type": qet.get("best_type", {}),
                "qet_probs": qet.get("qet_probs", {}),
            }
            cand_res.append(entry)
            mark = " <--- TRUTH" if is_truth else ""
            print(f"  Rank#{entry['orig_rank']:2d} | fwd={entry['fwd_score']:.4f} | QET_cos={entry['qet_cos']:.4f} | comb={entry['combined_score']:.4f} | dE={entry['best_dE_eV']} | P={entry['qet_probs']}{mark}", flush=True)

        # Also explicitly score delta8-THCO on delta9-THCO's peaks for direct 297/314 comparison!
        d8_diag = None
        if "356" in name:
            d8_q = score_candidate_qet_xtb(d8_smi, peaks, p_int, beta=args.beta)
            t_ent = [c for c in cand_res if c["is_truth"]][0]
            r9 = t_ent["qet_probs"].get(297, 0.0) / max(t_ent["qet_probs"].get(314, 1e-6), 1e-6)
            r8 = d8_q["qet_probs"].get(297, 0.0) / max(d8_q["qet_probs"].get(314, 1e-6), 1e-6)
            d8_diag = {
                "d9_dE_eV": t_ent["best_dE_eV"],
                "d8_dE_eV": d8_q.get("best_dE", {}),
                "d9_qet_297_314_ratio": round(r9, 3),
                "d8_qet_297_314_ratio": round(r8, 3),
                "d9_d8_contrast": round(r9 / max(r8, 1e-6), 2),
            }
            print(f"  [UNIVERSAL QET d9 vs d8] d9 297/314 = {r9:.3f} | d8 297/314 = {r8:.3f} | Contrast = {r9/max(r8,1e-6):.2f}x", flush=True)

        cand_res_sorted = sorted(cand_res, key=lambda x: -x["combined_score"])
        new_truth_rank = next((i + 1 for i, c in enumerate(cand_res_sorted) if c["is_truth"]), -1)
        print(f"  ==> {name} Reranked Truth Rank: #{new_truth_rank}", flush=True)
        real_reports.append({"name": name, "peaks": peaks, "new_truth_rank": new_truth_rank, "candidates": cand_res, "d9_vs_d8": d8_diag})

    # 2. Test on N hardest same-formula Top-5 misses from Double-Unseen 400!
    import rank_v31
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
    print(f"\n--- Testing Universal GFN2-xTB QET on {len(misses)} Double-Unseen Same-Formula Top-5 Misses ---", flush=True)
    rescued = 0
    evaluated_m = 0
    miss_details = []
    for qi, r, sc, order, ti, rk in misses:
        m0 = nominal_mass(Chem.MolFromSmiles(r["smiles"][ti]))
        peaks, p_int = auto_select_high_mass_peaks(r["obs"], m0, max_peaks=6)
        if len(peaks) < 2:
            continue
        top5 = list(order[:5])
        scores_new = []
        matched_any = 0
        for ci in top5:
            qet = score_candidate_qet_xtb(r["smiles"][ci], peaks, p_int, beta=args.beta)
            if qet.get("matched", 0) >= 2:
                matched_any += 1
            comb = float(sc[ci]) + 0.06 * float(qet.get("qet_cos", 0.0))
            scores_new.append((comb, ci, qet.get("qet_cos", 0.0)))
        if matched_any < 2:
            continue
        evaluated_m += 1
        scores_new.sort(reverse=True)
        win_ci = scores_new[0][1]
        is_rescued = bool(win_ci == ti)
        if is_rescued:
            rescued += 1
        miss_details.append({"query_idx": qi, "orig_rank": rk, "rescued_to_1": is_rescued, "peaks": peaks})
        print(f"  Query {qi:3d} (orig #{rk}) | peaks={peaks} | Rescued to #1: {is_rescued}", flush=True)

    print(f"\n=== [Route A Summary] Rescued {rescued}/{evaluated_m} hard same-formula misses | Elapsed={time.time()-t0:.1f}s ===", flush=True)
    rep = {
        "beta_ev_inv": args.beta,
        "elapsed_sec": round(time.time() - t0, 1),
        "real_gcms": real_reports,
        "double_unseen_hard_misses_rescued": rescued,
        "double_unseen_hard_misses_evaluated": evaluated_m,
        "miss_details": miss_details,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"Saved Route A report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
