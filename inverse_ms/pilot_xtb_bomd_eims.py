r"""
Template-Free GFN2-xTB Born-Oppenheimer Molecular Dynamics (BOMD / QCxMS-style) EI-MS Pilot:
  ZERO bond-cut templates! ZERO ring-cut rules! ZERO rearrangement templates!
  Runs native Windows GFN2-xTB 6.8.0 (--md) on M+. (chrg=+1, uhf=1) with 70 eV EI-scale internal energy
  (T = 3200..4400 K, shake=0 so C-H & C-C bonds freely cleave, shift, and rearrange under quantum forces F = -grad E!).
  Detects naturally emerged fragments purely from 3D covalent distances and assigns charge via Mulliken charges!
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

XTB_EXE = Path(r"D:\NExtIMS_scale\xtb_680\stage\bin\xtb.exe")
COV_RAD = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "S": 1.05, "Cl": 1.02, "P": 1.07, "Br": 1.20}
MONO_MASS = {"H": 1, "C": 12, "N": 14, "O": 16, "F": 19, "S": 32, "Cl": 35, "P": 31, "Br": 79}


def parse_trj_frames(trj_path: Path) -> List[Tuple[List[str], np.ndarray]]:
    """Parse multi-frame XYZ file (xtb.trj) into list of (symbols, coords [N, 3])."""
    lines = trj_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    frames = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        try:
            n = int(s)
        except ValueError:
            break
        if i + 2 + n > len(lines):
            break
        syms = []
        coords = np.zeros((n, 3), dtype=np.float64)
        for k in range(n):
            parts = lines[i + 2 + k].split()
            syms.append(parts[0])
            coords[k] = [float(parts[1]), float(parts[2]), float(parts[3])]
        frames.append((syms, coords))
        i += 2 + n
    return frames


def detect_fragments_3d(syms: List[str], coords: np.ndarray, scale: float = 1.35) -> List[List[int]]:
    """Detect disconnected molecular fragments purely from 3D interatomic distances (ZERO templates!)."""
    n = len(syms)
    radii = np.array([COV_RAD.get(s, 0.80) for s in syms], dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    thresh = scale * (radii[:, None] + radii[None, :])
    adj = (dist < thresh) & (dist > 0.1)

    vis = [False] * n
    comps = []
    for i in range(n):
        if vis[i]:
            continue
        stk = [i]
        vis[i] = True
        comp = []
        while stk:
            u = stk.pop()
            comp.append(u)
            for v in np.nonzero(adj[u])[0]:
                v = int(v)
                if not vis[v]:
                    vis[v] = True
                    stk.append(v)
        comps.append(comp)
    return comps


def frag_mass_formula(syms: List[str], comp: List[int]) -> Tuple[int, str]:
    cnt = Counter(syms[i] for i in comp)
    mass = sum(MONO_MASS.get(el, 12) * k for el, k in cnt.items())
    parts = []
    for el in ("C", "H", "N", "O", "F", "S", "Cl"):
        if cnt[el] > 0:
            parts.append(f"{el}{cnt[el] if cnt[el] > 1 else ''}")
    return mass, "".join(parts)


def run_one_trajectory(job: Tuple[str, str, int, float, float]) -> dict:
    """Run one independent GFN2-xTB Born-Oppenheimer MD trajectory on M+. (chrg=+1, uhf=1)."""
    name, smi, seed, temp_k, time_ps = job
    t0 = time.time()
    mol = Chem.MolFromSmiles(smi)
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed * 137 + 7
    params.useSmallRingTorsions = True
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=seed * 137 + 7, useRandomCoords=True)
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=100)
    except Exception:
        pass
    conf = mol_h.GetConformer()
    n_tot = mol_h.GetNumAtoms()
    xyz_lines = [str(n_tot), f"{name}_seed{seed}"]
    for i in range(n_tot):
        sym = mol_h.GetAtomWithIdx(i).GetSymbol()
        p = conf.GetAtomPosition(i)
        xyz_lines.append(f"{sym:2s} {p.x:14.8f} {p.y:14.8f} {p.z:14.8f}")
    xyz_str = "\n".join(xyz_lines) + "\n"

    # Microcanonical/NVT high-T EI-MS MD (shake=0 so C-H bonds can freely break & migrate!)
    md_inp = (
        "$md\n"
        f"  temp={temp_k:.1f}\n"
        f"  time={time_ps:.2f}\n"
        "  dump=100.0\n"
        "  step=1.0\n"
        "  shake=0\n"
        "  hmass=1\n"
        "$end\n"
        "$scc\n"
        "  temp=1000.0\n"
        "$end\n"
    )

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"

    with tempfile.TemporaryDirectory(prefix=f"bomd_{seed}_") as td:
        tdir = Path(td)
        (tdir / "mol.xyz").write_text(xyz_str, encoding="ascii")
        (tdir / "md.inp").write_text(md_inp, encoding="ascii")
        cmd = [
            str(XTB_EXE), "mol.xyz", "--gfn", "2", "--chrg", "1", "--uhf", "1",
            "--md", "--input", "md.inp", "--acc", "2.0",
        ]
        try:
            subprocess.run(cmd, cwd=str(tdir), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
        except Exception as e:
            return {"name": name, "seed": seed, "temp_k": temp_k, "ok": False, "error": str(e)}

        trj = tdir / "xtb.trj"
        if not trj.exists():
            return {"name": name, "seed": seed, "temp_k": temp_k, "ok": False, "error": "no xtb.trj"}

        frames = parse_trj_frames(trj)
        if not frames:
            return {"name": name, "seed": seed, "temp_k": temp_k, "ok": False, "error": "empty trj"}

        # Read final-frame Mulliken atomic charges if available
        charges = None
        cp = tdir / "charges"
        if cp.exists():
            try:
                charges = np.array([float(x) for x in cp.read_text().split()], dtype=np.float64)
            except Exception:
                charges = None

        # Track fragmentation timeline across frames
        timeline = []
        for fi, (syms, coords) in enumerate(frames):
            comps = detect_fragments_3d(syms, coords)
            m_list = sorted([frag_mass_formula(syms, c)[0] for c in comps], reverse=True)
            if not timeline or timeline[-1]["masses"] != m_list:
                timeline.append({"frame": fi, "masses": m_list})

        # Final frame fragments & charged ion assignment (highest positive Mulliken charge!)
        f_syms, f_coords = frames[-1]
        f_comps = detect_fragments_3d(f_syms, f_coords)
        frags_info = []
        for comp in f_comps:
            m, form = frag_mass_formula(f_syms, comp)
            q = float(charges[comp].sum()) if (charges is not None and len(charges) == len(f_syms)) else 0.0
            frags_info.append({"mass": m, "formula": form, "mulliken_q": round(q, 3)})
        frags_info.sort(key=lambda x: (-x["mulliken_q"], -x["mass"]))
        ion_mz = frags_info[0]["mass"] if frags_info else 0

        return {
            "name": name,
            "seed": seed,
            "temp_k": temp_k,
            "ok": True,
            "n_frames": len(frames),
            "elapsed_sec": round(time.time() - t0, 1),
            "ion_mz": ion_mz,
            "final_fragments": frags_info,
            "timeline": timeline,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-ps", type=float, default=1.0, help="MD duration in ps per trajectory")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_qet_xtb\pilot_bomd_eims.json")
    args = parser.parse_args()

    t0 = time.time()
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"

    temps_d9 = [3200, 3400, 3600, 3800, 4000, 4200, 3500, 3700, 3900, 4100, 4300, 4500]
    temps_d8 = [3400, 3600, 3800, 4000, 4200, 4400]
    jobs = [("d9-THCO", d9_smi, i + 1, float(T), args.time_ps) for i, T in enumerate(temps_d9)] + [
        ("d8-THCO", d8_smi, i + 1, float(T), args.time_ps) for i, T in enumerate(temps_d8)
    ]

    print(f"=== [Template-Free GFN2-xTB BOMD Pilot: {len(jobs)} trajectories ({args.time_ps} ps each, {args.workers} workers)] ===", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one_trajectory, jobs):
            results.append(r)
            if r["ok"]:
                f_str = " + ".join(f"{x['mass']}({x['formula']},q={x['mulliken_q']:+.2f})" for x in r["final_fragments"])
                tl_str = " -> ".join(str(x["masses"]) for x in r["timeline"][:4])
                print(f"  [{r['name']} #{r['seed']:2d} T={r['temp_k']:.0f}K] ion=m/z {r['ion_mz']:3d} | {f_str} | {r['elapsed_sec']}s", flush=True)
            else:
                print(f"  [{r['name']} #{r['seed']:2d} T={r['temp_k']:.0f}K] FAILED: {r.get('error')}", flush=True)

    for nm in ("d9-THCO", "d8-THCO"):
        sub = [r for r in results if r["name"] == nm and r["ok"]]
        ion_cnt = Counter(r["ion_mz"] for r in sub)
        all_m = Counter(f["mass"] for r in sub for f in r["final_fragments"] if f["mass"] >= 15)
        print(f"\n=== [{nm} BOMD Summary ({len(sub)} ok trajectories)] ===", flush=True)
        print(f"  Charged ions (m/z): {dict(ion_cnt.most_common())}", flush=True)
        print(f"  All emerged fragments (mass>=15): {dict(all_m.most_common(12))}", flush=True)

    rep = {"elapsed_sec": round(time.time() - t0, 1), "time_ps": args.time_ps, "trajectories": results}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"\nSaved BOMD pilot results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
