"""
Fast Native-Windows GFN2-xTB Radical-Cation (M+.) Electronic-State Extractor.
For any SMILES, computes 2 single-point GFN2-xTB calculations (Neutral M + Radical Cation M+.)
on a fast RDKit ETKDGv3+MMFF94 3D conformer (preserving exact heavy-atom indices 0..N_heavy-1):
  - Vertical Ionization Energy: IE (eV) = (E(M+.) - E(M)) * 27.211386
  - Per-heavy-atom hole/charge shift: dq_i = q_i(M+.) - q_i(M)  (radical-cation charge/spin localization!)
  - Per-heavy-atom neutral charge: q0_i = q_i(M)
  - Per-heavy-atom weakest X-H WBO & ionization-induced X-H weakening: min_xh_wbo, min_xh_dwbo
  - Per-heavy-bond Wiberg Bond Order & ionization weakening: wbo_uv(M), dwbo_uv = wbo_uv(M+.) - wbo_uv(M)
"""

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

XTB_EXE = Path(r"D:\NExtIMS_scale\xtb_680\stage\bin\xtb.exe")
HARTREE_TO_EV = 27.211386245988


def smiles_to_xyz(smiles: str) -> Optional[Tuple[str, int, int, list]]:
    """
    Generate 3D XYZ string with heavy atoms strictly at indices 0..N_heavy-1
    and explicit hydrogens at N_heavy..N_total-1.
    Returns (xyz_str, n_heavy, n_total, h_parent_list).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_heavy = mol.GetNumAtoms()
    if n_heavy < 2 or n_heavy > 64:
        return None
    mol_h = Chem.AddHs(mol)
    n_total = mol_h.GetNumAtoms()
    # Map each H atom index (>= n_heavy) to its parent heavy atom (< n_heavy)
    h_parents = []
    for hi in range(n_heavy, n_total):
        nbrs = mol_h.GetAtomWithIdx(hi).GetNeighbors()
        h_parents.append(nbrs[0].GetIdx() if nbrs else -1)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    try:
        cid = AllChem.EmbedMolecule(mol_h, params)
    except Exception:
        cid = -1
    if cid < 0:
        try:
            cid = AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
        except Exception:
            cid = -1
    if cid < 0:
        return None
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=120)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=120)
    except Exception:
        pass

    conf = mol_h.GetConformer()
    lines = [str(n_total), smiles]
    for i in range(n_total):
        sym = mol_h.GetAtomWithIdx(i).GetSymbol()
        pos = conf.GetAtomPosition(i)
        lines.append(f"{sym:2s} {pos.x:14.8f} {pos.y:14.8f} {pos.z:14.8f}")
    return "\n".join(lines) + "\n", n_heavy, n_total, h_parents


def _run_xtb_sp(xyz_path: Path, cwd: Path, chrg: int, uhf: int, timeout: int = 30) -> Optional[Tuple[float, np.ndarray, Dict[Tuple[int, int], float]]]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"

    cmd = [str(XTB_EXE), str(xyz_path.name), "--gfn", "2", "--chrg", str(chrg), "--uhf", str(uhf), "--json"]
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    except Exception:
        return None
    if proc.returncode != 0:
        return None

    jpath = cwd / "xtbout.json"
    cpath = cwd / "charges"
    wbo_path = cwd / "wbo"
    if not jpath.exists() or not cpath.exists():
        return None
    try:
        jtxt = jpath.read_text(encoding="utf-8", errors="ignore")
        m_e = re.search(r'"total energy"\s*:\s*([-0-9.eE+]+)', jtxt)
        if not m_e:
            return None
        energy = float(m_e.group(1))
        charges = np.asarray([float(x) for x in cpath.read_text(encoding="utf-8").split()], dtype=np.float32)
    except Exception:
        return None

    wbo_dict: Dict[Tuple[int, int], float] = {}
    if wbo_path.exists():
        for line in wbo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 3:
                try:
                    u = int(parts[0]) - 1
                    v = int(parts[1]) - 1
                    val = float(parts[2])
                    key = (min(u, v), max(u, v))
                    wbo_dict[key] = val
                except ValueError:
                    pass
    return energy, charges, wbo_dict


def compute_xtb_radical_cation(smiles: str, tmp_root: Optional[Path] = None, n_hydride: int = 2, seed: int = 42) -> Optional[dict]:
    """
    Compute Neutral M + Radical Cation M+. + up to `n_hydride` hydride-abstraction carbocation
    stabilities dE_H-(u) = (E([M-H]_u^+) - E(M)) * 27.2114 eV for one SMILES!
    """
    res = smiles_to_xyz(smiles)
    if res is None:
        return None
    xyz_str, n_heavy, n_total, h_parents = res
    xyz_lines = xyz_str.splitlines()

    with tempfile.TemporaryDirectory(dir=str(tmp_root) if tmp_root else None) as td:
        tdir = Path(td)
        xyz_p = tdir / "mol.xyz"
        xyz_p.write_text(xyz_str, encoding="utf-8")

        # 1. Neutral M (chrg=0, uhf=0)
        r0 = _run_xtb_sp(xyz_p, tdir, chrg=0, uhf=0)
        if r0 is None:
            return None
        e0, q0, wbo0 = r0

        for fn in ("xtbout.json", "wbo", "charges", "xtbrestart", "xtbtopo.mol"):
            p = tdir / fn
            if p.exists():
                p.unlink()

        # 2. Radical Cation M+. (chrg=1, uhf=1)
        r1 = _run_xtb_sp(xyz_p, tdir, chrg=1, uhf=1)
        if r1 is None:
            return None
        e1, q1, wbo1 = r1

        # 3. Product-ion Carbocation Stability dE_H-(u) for up to `n_hydride` distinct heavy atoms with H!
        hydride_u = []
        hydride_de = []
        if n_hydride > 0 and len(h_parents) > 0:
            # Map each heavy atom with H to one of its H indices
            heavy_to_h = {}
            for idx_h, p_heavy in enumerate(h_parents):
                if 0 <= p_heavy < n_heavy and p_heavy not in heavy_to_h:
                    heavy_to_h[p_heavy] = n_heavy + idx_h
            cand_u = list(heavy_to_h.keys())
            rng = np.random.default_rng(seed)
            if len(cand_u) > n_hydride:
                picks = rng.choice(cand_u, size=n_hydride, replace=False).tolist()
            else:
                picks = cand_u
            for u_pick in picks:
                hi_del = heavy_to_h[u_pick]
                # Delete line (2 + hi_del) from xyz_lines
                sub_lines = [str(n_total - 1), f"cat_{u_pick}"] + xyz_lines[2 : 2 + hi_del] + xyz_lines[3 + hi_del :]
                cat_p = tdir / f"cat_{u_pick}.xyz"
                cat_p.write_text("\n".join(sub_lines) + "\n", encoding="utf-8")
                for fn in ("xtbout.json", "wbo", "charges", "xtbrestart", "xtbtopo.mol"):
                    p = tdir / fn
                    if p.exists():
                        p.unlink()
                rc = _run_xtb_sp(cat_p, tdir, chrg=1, uhf=0, timeout=20)
                if rc is not None:
                    de_ev = float((rc[0] - e0) * HARTREE_TO_EV)
                    if np.isfinite(de_ev) and 5.0 < de_ev < 30.0:
                        hydride_u.append(int(u_pick))
                        hydride_de.append(de_ev)

    ie_ev = float((e1 - e0) * HARTREE_TO_EV)
    if not np.isfinite(ie_ev) or ie_ev < 2.0 or ie_ev > 20.0:
        return None

    # Heavy-atom condensed charge & hole/spin localization (include attached H's dq into heavy atom!)
    dq_all = q1 - q0  # sums to +1.0 across entire molecule!
    q0_heavy = q0[:n_heavy].copy()
    dq_heavy = dq_all[:n_heavy].copy()
    min_xh_wbo = np.full(n_heavy, 1.0, dtype=np.float32)
    min_xh_dwbo = np.zeros(n_heavy, dtype=np.float32)

    for idx_h, p_heavy in enumerate(h_parents):
        hi = n_heavy + idx_h
        if 0 <= p_heavy < n_heavy:
            # Condense H's charge shift into its parent heavy atom (CH_n group hole density!)
            dq_heavy[p_heavy] += dq_all[hi]
            w0_xh = wbo0.get((p_heavy, hi), 0.92)
            w1_xh = wbo1.get((p_heavy, hi), w0_xh)
            dw_xh = w1_xh - w0_xh
            if w0_xh < min_xh_wbo[p_heavy]:
                min_xh_wbo[p_heavy] = w0_xh
            if dw_xh < min_xh_dwbo[p_heavy]:
                min_xh_dwbo[p_heavy] = dw_xh

    # Heavy-heavy bond WBO & ionization weakening dWBO
    heavy_bonds = []
    for (u, v), w0 in wbo0.items():
        if u < n_heavy and v < n_heavy and w0 >= 0.3:
            w1 = wbo1.get((u, v), w0)
            heavy_bonds.append((u, v, float(w0), float(w1 - w0)))

    return {
        "smiles": smiles,
        "n_heavy": n_heavy,
        "ie_ev": round(ie_ev, 4),
        "q0_heavy": q0_heavy.astype(np.float32),
        "dq_heavy": dq_heavy.astype(np.float32),
        "min_xh_wbo": min_xh_wbo.astype(np.float32),
        "min_xh_dwbo": min_xh_dwbo.astype(np.float32),
        "heavy_bonds": heavy_bonds,
        "hydride_u": hydride_u,
        "hydride_de": hydride_de,
    }


if __name__ == "__main__":
    tmp = Path(r"D:\NExtIMS_scale\tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    cases = {
        "delta9_THCO": "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21",
        "delta8_THCO": "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21",
    }
    for name, smi in cases.items():
        t0 = time.time()
        out = compute_xtb_radical_cation(smi, tmp_root=tmp)
        dt = time.time() - t0
        mol = Chem.MolFromSmiles(smi)
        print(f"\n=== [{name}] ({dt:.2f}s) | Vertical IE = {out['ie_ev']:.3f} eV ===")
        dq = out["dq_heavy"]
        top_hole = np.argsort(-dq)[:6]
        print("  Top-6 Hole-Localized Heavy Atoms (dq = q(M+.) - q(M)):")
        for idx in top_hole:
            a = mol.GetAtomWithIdx(int(idx))
            print(f"    atom {int(idx):2d} ({a.GetSymbol()}, deg={a.GetDegree()}, aro={int(a.GetIsAromatic())}, ring={int(a.IsInRing())}): dq={dq[idx]:+.4f} | min_xh_dwbo={out['min_xh_dwbo'][idx]:+.4f}")
        print("  Most Weakened Heavy Bonds upon Ionization (dWBO < 0):")
        weak_b = sorted(out["heavy_bonds"], key=lambda x: x[3])[:6]
        for u, v, w0, dw in weak_b:
            au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
            print(f"    bond ({u:2d}-{v:2d}, {au.GetSymbol()}-{av.GetSymbol()}, ring={int(mol.GetBondBetweenAtoms(u,v).IsInRing()) if mol.GetBondBetweenAtoms(u,v) else 0}): WBO0={w0:.3f} -> dWBO={dw:+.4f}")
        print("  Ester bonds (Ar-OAc vs ArO-Ac):")
        for u, v, w0, dw in out["heavy_bonds"]:
            au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
            if {au.GetAtomicNum(), av.GetAtomicNum()} == {6, 8}:
                o_at = au if au.GetAtomicNum() == 8 else av
                c_at = av if au.GetAtomicNum() == 8 else au
                if not o_at.IsInRing() and w0 < 1.5:
                    tag = "Ar-OAc (M-59)" if c_at.GetIsAromatic() else "ArO-Ac (M-42)"
                    print(f"    {tag:15s} ({u:2d}-{v:2d}): WBO0={w0:.3f} -> dWBO={dw:+.4f}")
