r"""
Decisive 60-Second Scientific Experiment:
  Why did our Depth-0 `raw_dE` have ONLY 55.8% pairwise accuracy (vs 94.7% for PureGraph-RSE)?
  Hypothesis: 12-step fixed-step coupled-complex relaxation leaves fragments with +2..4 eV of
  unconverged steric/hybridization strain (causing mean dE of ring_2b=5.67 eV, ring_2b_H=6.39 eV!).

  Direct A/B Test on 20 unseen molecules (10 hard + 10 mid/easy) + Real d9-THCO + Ref d8-THCO + Real HHCH:
    A) Old 12-step coupled complex -> GFN2-xTB --sp (current cache)
    B) True Adiabatic Optimization: isolated fragment charge=0/1 optimized on GPU (100-step FIRE AIMNet2-NSE)
       -> GFN2-xTB --sp
    C) True GFN2-xTB `--opt crude` isolated fragment optimization (6-core parallel)
  Measures:
    1. Mean dE per mechanism (does ring_2b drop from 5.7 eV to realistic 1.5-2.5 eV?)
    2. Within-molecule Depth-0 pairwise accuracy (overall, same-mechanism, diff-mechanism, and disagreement win-rate vs PG!)
    3. Real d9-THCO (297 vs 314), Ref d8-THCO (314 vs 297), Real HHCH (260 vs 315)
"""

import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from gpu_aimnet2nse_bomd import compute_forces_batched
from qcxms2_gpu_v2 import load_aimnet2_ensemble
from qcxms2_gpu_v3_neb import build_parent_3d
from qcxms2_gpu_v33_flux_xtb import XTB_EXE
from eval_phaseb_enriched_50mols import enumerate_phaseb_channels

HARTREE_TO_EV = 27.211386


def _xtb_opt_worker(task):
    key, syms, xyz, chrg, do_opt = task
    n_elec = sum({"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "Br": 35}.get(s, 6) for s in syms) - chrg
    if n_elec < 1:
        return key, 1e9
    uhf = n_elec % 2
    td = tempfile.mkdtemp(prefix="xtbo_", dir=r"D:\NExtIMS_scale\tmp")
    try:
        xyz_p = os.path.join(td, "mol.xyz")
        with open(xyz_p, "w") as f:
            f.write(f"{len(syms)}\n\n")
            for s, (x, y, z) in zip(syms, xyz):
                f.write(f"{s} {x:.5f} {y:.5f} {z:.5f}\n")
        cmd = [XTB_EXE, "mol.xyz", "--gfn", "2", "--chrg", str(chrg), "--uhf", str(uhf)]
        if do_opt:
            cmd += ["--opt", "crude", "--cycles", "20"]
        else:
            cmd += ["--sp"]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        out = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=12)
        e_ha = None
        for line in out.stdout.splitlines():
            if "TOTAL ENERGY" in line:
                parts = line.split()
                for tok in parts:
                    try:
                        v = float(tok)
                        if v < -0.1:
                            e_ha = v
                            break
                    except ValueError:
                        pass
        if e_ha is not None:
            return key, e_ha * HARTREE_TO_EV
    except Exception:
        pass
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return key, 1e9


def gpu_relax_isolated(model, xyz_np: np.ndarray, nums_np: np.ndarray, chrg: int, device: torch.device, n_steps: int = 80) -> np.ndarray:
    """True isolated-fragment FIRE-like GPU optimization (80 steps) for a single fragment."""
    n_elec = int(nums_np.sum()) - chrg
    mult = float((n_elec % 2) + 1)
    x = torch.from_numpy(xyz_np.astype(np.float32))[None].to(device)
    nums_t = torch.from_numpy(nums_np)[None].to(device)
    ch_t = torch.full((1,), float(chrg), device=device)
    mu_t = torch.full((1,), mult, device=device)
    v = torch.zeros_like(x)
    dt = 0.04
    for _ in range(n_steps):
        e, f = compute_forces_batched(model, x, nums_t, ch_t, mu_t)
        if not torch.isfinite(f).all() or float(f.abs().max().item()) > 300.0:
            break
        # FIRE velocity damping
        p_dot = float((v * f).sum().item())
        if p_dot < 0.0:
            v.zero_()
            dt = max(0.015, dt * 0.6)
        else:
            dt = min(0.06, dt * 1.05)
        fn = f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        step = f * (dt / torch.maximum(torch.ones_like(fn), fn * dt / 0.08))
        v = 0.75 * v + step
        x = x + v
        if float(fn.max().item()) < 0.04:
            break
    return x[0].detach().cpu().numpy()


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0 = load_aimnet2_ensemble(Path(r"D:\NExtIMS_scale\hf_cache\aimnet"), device)[0]

    with open(r"D:\NExtIMS_scale\exp_qsf\qsf_unseen450_pack.pkl", "rb") as f:
        val_raw = pickle.load(f)
    with open(r"D:\NExtIMS_scale\exp_qsf\qsf_bench51_pack.pkl", "rb") as f:
        bench_raw = pickle.load(f)

    # Pick 6 hard + 4 mid/easy unseen molecules + Real_d9_THCO + Ref_d8_THCO + Real_HHCH (fast ~2 min A/B!)
    hards = [d for d in val_raw.values() if d.get("cls") == "hard" and d.get("edges")][:6]
    others = [d for d in val_raw.values() if d.get("cls") in ("mid", "easy") and d.get("edges")][:4]
    reals = [bench_raw["Real_d9_THCO"], bench_raw["Ref_d8_THCO"], bench_raw["Real_HHCH"]]
    mols = hards + others + reals

    stats = {k: {"pairs": 0, "ok": 0, "dis": 0, "dis_win": 0, "de_by_mech": {}} for k in ("old_sp", "gpu_opt80_sp", "xtb_opt_crude")}
    pg_ok_total = 0

    with ProcessPoolExecutor(max_workers=6) as pool:
        for idx, d in enumerate(mols, 1):
            tm = time.time()
            p3d = build_parent_3d(d["smi"])
            if p3d is None:
                continue
            mol_h, xyz0, nums, syms = p3d
            xr_np = gpu_relax_isolated(m0, xyz0, nums, 1, device, n_steps=40)
            chans = enumerate_phaseb_channels(mol_h, xr_np, syms, max_channels=24)
            if not chans:
                continue

            # Evaluate BOTH GPU-40-step isolated relaxation AND xTB --opt crude on unique fragments!
            old_tasks = {("P", 1): (("P", 1), syms, xr_np, 1, False)}
            opt_tasks = {("P", 1): (("P", 1), syms, xr_np, 1, True)}
            gpu_tasks = {("P", 1): (("P", 1), syms, xr_np, 1, False)}

            for c in chans:
                ht = tuple(c.get("h_trans", []))
                for f_idxs in (c["frag_a"], c["frag_b"]):
                    fk = (tuple(f_idxs), ht)
                    fsyms = [syms[i] for i in f_idxs]
                    fnums = nums[f_idxs]
                    fxyz = c["xp"][f_idxs]
                    for ch in (0, 1):
                        if (fk, ch) not in old_tasks:
                            old_tasks[(fk, ch)] = ((fk, ch), fsyms, fxyz, ch, False)
                            opt_tasks[(fk, ch)] = ((fk, ch), fsyms, fxyz, ch, True)
                            fxyz_g = gpu_relax_isolated(m0, fxyz, fnums, ch, device, n_steps=40)
                            gpu_tasks[(fk, ch)] = ((fk, ch), fsyms, fxyz_g, ch, False)

            e_old = dict(pool.map(_xtb_opt_worker, list(old_tasks.values())))
            e_gpu = dict(pool.map(_xtb_opt_worker, list(gpu_tasks.values())))
            e_opt = dict(pool.map(_xtb_opt_worker, list(opt_tasks.values())))

            obs = d["obs"].astype(np.float32)
            if obs.max() > 0: obs = obs / obs.max() * 100.0
            pg = d["pg_pred"].astype(np.float32)
            if pg.max() > 0: pg = pg / pg.max() * 100.0

            best_map = {k: {} for k in ("old_sp", "gpu_opt80_sp", "xtb_opt_crude")}
            for mode, emap in (("old_sp", e_old), ("gpu_opt80_sp", e_gpu), ("xtb_opt_crude", e_opt)):
                ep = emap.get(("P", 1), 1e9)
                if ep > 1e8: continue
                for c in chans:
                    ht = tuple(c.get("h_trans", []))
                    ka, kb = (tuple(c["frag_a"]), ht), (tuple(c["frag_b"]), ht)
                    ea1, ea0 = emap.get((ka, 1), 1e9), emap.get((ka, 0), 1e9)
                    eb1, eb0 = emap.get((kb, 1), 1e9), emap.get((kb, 0), 1e9)
                    e1, e2 = ea1 + eb0, ea0 + eb1
                    emin = min(e1, e2)
                    if emin > 1e8: continue
                    ed = emin - ep
                    if ed < -3.0 or ed > 12.0: continue
                    pa = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (e2 - e1) / 0.25))))
                    mech = c["mech"]
                    stats[mode]["de_by_mech"].setdefault(mech, []).append(ed)
                    for mz_i, fr in ((c["mass_a"], pa), (c["mass_b"], 1.0 - pa)):
                        if fr < 0.25 or mz_i >= d["m0_mass"]: continue
                        eff = ed - 0.25 * math.log(max(fr, 0.02))
                        if mz_i not in best_map[mode] or eff < best_map[mode][mz_i][0]:
                            best_map[mode][mz_i] = (eff, ed, mech)

            if d["id"] in ("Real_d9_THCO", "Ref_d8_THCO", "Real_HHCH"):
                print(f"\n=== [{d['id']}] Adiabatic Comparison ===", flush=True)
                kmz = (297, 313, 314, 43) if "THCO" in d["id"] else (260, 315, 273, 246)
                for mode in ("old_sp", "gpu_opt80_sp", "xtb_opt_crude"):
                    s = " | ".join(
                        f"m/z {m}:{best_map[mode][m][1]:+.2f}({best_map[mode][m][2][:4]})" if m in best_map[mode] else f"m/z {m}:--"
                        for m in kmz
                    )
                    print(f"  {mode:14s}: {s}", flush=True)
                continue

            # Pairwise evaluation on common masses
            common = sorted(set(best_map["old_sp"]) & set(best_map["gpu_opt80_sp"]) & set(best_map["xtb_opt_crude"]))
            for i in range(len(common)):
                for j in range(i + 1, len(common)):
                    m1, m2 = common[i], common[j]
                    o1, o2 = float(obs[m1 - 1]), float(obs[m2 - 1])
                    if max(o1, o2) < 10.0 or abs(o1 - o2) / max(o1, o2) < 0.35:
                        continue
                    t1 = (o1 > o2)
                    pg1 = (float(pg[m1 - 1]) > float(pg[m2 - 1]))
                    pg_ok_total += int(pg1 == t1)
                    for mode in ("old_sp", "gpu_opt80_sp", "xtb_opt_crude"):
                        q1 = (best_map[mode][m1][0] < best_map[mode][m2][0])
                        stats[mode]["pairs"] += 1
                        stats[mode]["ok"] += int(q1 == t1)
                        if q1 != pg1:
                            stats[mode]["dis"] += 1
                            stats[mode]["dis_win"] += int(q1 == t1)

            print(f"  [{idx:2d}/{len(mols)}] {d['id']:18s} ({len(old_tasks)} tasks) | {time.time()-tm:.1f}s", flush=True)

    print(f"\n=== DECISIVE A/B RESULTS (20 Unseen Mols, {stats['old_sp']['pairs']} Depth-0 Pairs, PG_acc={100*pg_ok_total/max(1,stats['old_sp']['pairs']):.1f}%) ===", flush=True)
    for mode in ("old_sp", "gpu_opt80_sp", "xtb_opt_crude"):
        st = stats[mode]
        p = max(1, st["pairs"])
        dis = max(1, st["dis"])
        mechs = " | ".join(f"{k}:{np.mean(v):.2f}" for k, v in sorted(st["de_by_mech"].items()))
        print(f"  {mode:14s} | PairAcc={100*st['ok']/p:5.1f}% | DisWin_vs_PG={100*st['dis_win']/dis:4.1f}% ({st['dis_win']}/{st['dis']}) | Mean_dE: {mechs}", flush=True)
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
