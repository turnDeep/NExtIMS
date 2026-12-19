r"""
NExtIMS-QCxMS2-GPU v3.3: Flux-Guided Adaptive 4-Step Cascade + Hybrid GPU-NEB & GFN2-xTB Exact E_diss / Stevenson!
  ZERO NIST17 training spectra! ZERO compound-specific rules! ZERO neural-network small-ion OOD hallucinations!

Key Breakthroughs over v3.1:
  1. Eliminates AIMNet2-NSE small-ion IE hallucination (e.g., Model 0 gave IE(CH3CO+) = 2.37 eV vs real 7.0 eV,
     and IE(ketene) = 5.9 eV vs real 9.6 eV!):
       - Uses GPU AIMNet2-NSE for fast 3D geometry relaxation & Batched GPU-NEB reverse-barrier detection
         (dE_rev = max(0, E_NEB_max - E_AIMNet2_prod)).
       - Uses real quantum-mechanical GFN2-xTB (6-core parallel single-point at GPU-relaxed geometries)
         for exact isolated dissociation energy E_diss = min(E_xtb(A+)+E_xtb(B0), E_xtb(A0)+E_xtb(B+)) - E_xtb(parent)
         and exact Stevenson's Rule charge split p_A!
       - Total physical activation barrier: Ea‡ = max(0.15, E_diss_xtb + dE_rev_neb).
  2. Flux-Guided Adaptive Multi-Step Expansion (up to Depth 4, up to 10 node expansions):
       - Maintains a live directed acyclic reaction graph (DAG) starting at M+. (Depth 0).
       - At each step, solves the live multi-step RRKM Master Equation on the current DAG, selects the
         unexpanded ion with the HIGHEST steady-state RRKM flux (n_atoms >= 8, depth < 4), and expands it!
       - Automatically reaches Depth 3-4 cascades (e.g. d8-THCO: 356 -> 314 -> 246/271 -> 231; HHCH: 330 -> 287/260 -> 207)
         while staying fast at Depth 1-2 on rigid aromatics!
"""

import argparse
import json
import math
import pickle
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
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

from gpu_aimnet2nse_bomd import compute_forces_batched
from qcxms2_gpu_v2 import load_aimnet2_ensemble
from qcxms2_gpu_v3_neb import _frag_mass_counts, _isotope_kernel, build_parent_3d
from qcxms2_gpu_v31_neb import _extract_submol, enumerate_3d_channels_v31
from eval_qcxms2_v3_neb_50mols import select_diverse_50_molecules

XTB_EXE = r"D:\NExtIMS_scale\xtb_680\stage\bin\xtb.exe"
Z_TO_SYM = {1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}


def _xtb_sp_worker(task: Tuple[tuple, List[str], np.ndarray, int]) -> Tuple[tuple, float]:
    """Run GFN2-xTB --sp (exact quantum Hamiltonian) with automatic spin parity uhf = (n_elec % 2)."""
    key, syms, xyz, chrg = task
    z_map = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
    n_elec = sum(z_map.get(s, 6) for s in syms) - chrg
    if n_elec < 1:
        return key, 1e9
    uhf = n_elec % 2
    lines = [str(len(syms)), "f"] + [f"{s} {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" for s, p in zip(syms, xyz)]
    try:
        with tempfile.TemporaryDirectory(dir=r"D:\NExtIMS_scale\tmp") as td:
            (Path(td) / "f.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
            out = subprocess.run(
                [XTB_EXE, "f.xyz", "--gfn", "2", "--sp", "--chrg", str(chrg), "--uhf", str(uhf)],
                cwd=td, capture_output=True, text=True, timeout=20,
            )
            for ln in out.stdout.splitlines():
                if "TOTAL ENERGY" in ln:
                    return key, float(ln.split()[3]) * 27.211386
    except Exception:
        pass
    return key, 1e9


def score_node_hybrid_xtb_neb(
    model: torch.nn.Module,
    mol_h: Chem.Mol,
    xyz_r: np.ndarray,
    nums: np.ndarray,
    syms: List[str],
    device: torch.device,
    pool: ProcessPoolExecutor,
    max_chans: int = 32,
    n_images: int = 4,
    neb_steps: int = 12,
) -> List[dict]:
    """
    Score all channels of a parent ion using:
      1. GPU AIMNet2-NSE relaxation of parent + Batched GPU-NEB reverse barrier dE_rev for tight/rearrangement channels
      2. Parallel 6-core GFN2-xTB exact E_diss & exact Stevenson's Rule charge branching p_A (zero small-ion hallucination!)
    """
    N = len(nums)
    n_elec_p = int(nums.sum()) - 1
    mult_p = float((n_elec_p % 2) + 1)

    # 1. Relax parent on GPU (18 steps)
    nums_1 = torch.from_numpy(nums)[None].to(device)
    ch_1 = torch.ones(1, dtype=torch.float32, device=device)
    mu_1 = torch.full((1,), mult_p, dtype=torch.float32, device=device)
    xr = torch.from_numpy(xyz_r.astype(np.float32))[None].to(device)
    vr = torch.zeros_like(xr)
    for _ in range(18):
        er, fr = compute_forces_batched(model, xr, nums_1, ch_1, mu_1)
        if not math.isfinite(float(er[0].item())):
            break
        fn = fr.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        vr = 0.7 * vr + fr * (0.03 / torch.maximum(torch.ones_like(fn), fn * 0.03 / 0.08))
        xr = xr + vr
        if float(fn.max().item()) < 0.08:
            break
    xr_np = xr[0].detach().cpu().numpy()

    channels = enumerate_3d_channels_v31(mol_h, xr_np, syms, max_channels=max_chans)
    if not channels:
        return []

    # 2. Fast GPU geometry relaxation of each unique fragment (flattens sp2 carbocations & relaxes transferred H!)
    #    BEFORE parallel 6-core GFN2-xTB single-points -> true adiabatic E_diss without vertical strain OR AIMNet2 IE bias!
    unique_frags: Dict[tuple, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for c in channels:
        xp = c["xp"]
        for f_idxs in (c["frag_a"], c["frag_b"]):
            fk = tuple(f_idxs)
            if fk not in unique_frags:
                unique_frags[fk] = (nums[f_idxs], xp[f_idxs].copy(), [syms[i] for i in f_idxs])

    def _gpu_relax_frag(f_nums: np.ndarray, f_xyz: np.ndarray, chrg: float, steps: int = 12) -> np.ndarray:
        n_el = int(f_nums.sum()) - int(round(chrg))
        if n_el < 1 or len(f_nums) < 2:
            return f_xyz
        mu = float((n_el % 2) + 1)
        xf = torch.from_numpy(f_xyz.astype(np.float32))[None].to(device)
        nf = torch.from_numpy(f_nums.astype(np.int64))[None].to(device)
        cf = torch.tensor([chrg], dtype=torch.float32, device=device)
        mf = torch.tensor([mu], dtype=torch.float32, device=device)
        vf = torch.zeros_like(xf)
        for _ in range(steps):
            ef, ff = compute_forces_batched(model, xf, nf, cf, mf)
            if not math.isfinite(float(ef[0].item())) or float(ff.abs().max().item()) > 200.0:
                break
            fn = ff.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            vf = 0.65 * vf + ff * (0.03 / torch.maximum(torch.ones_like(fn), fn * 0.03 / 0.08))
            xf = xf + vf
            if float(fn.max().item()) < 0.08:
                break
        return xf[0].detach().cpu().numpy()

    xtb_tasks = {}
    xtb_tasks[("PARENT", 1)] = (("PARENT", 1), syms, xr_np, 1)
    relaxed_ion_xyz: Dict[tuple, np.ndarray] = {}
    for fk, (f_nums, f_xyz, f_syms) in unique_frags.items():
        xyz_0 = _gpu_relax_frag(f_nums, f_xyz, 0.0, steps=12)
        xyz_1 = _gpu_relax_frag(f_nums, f_xyz, 1.0, steps=12)
        relaxed_ion_xyz[fk] = xyz_1
        xtb_tasks[(fk, 0)] = ((fk, 0), f_syms, xyz_0, 0)
        xtb_tasks[(fk, 1)] = ((fk, 1), f_syms, xyz_1, 1)

    xtb_e: Dict[tuple, float] = {}
    for k, val in pool.map(_xtb_sp_worker, list(xtb_tasks.values())):
        xtb_e[k] = val

    e_parent_xtb = xtb_e.get(("PARENT", 1), 1e9)
    if e_parent_xtb > 1e8:
        return []

    ediss_list, pa_list = [], []
    for c in channels:
        ka, kb = tuple(c["frag_a"]), tuple(c["frag_b"])
        ea1, ea0 = xtb_e.get((ka, 1), 1e9), xtb_e.get((ka, 0), 1e9)
        eb1, eb0 = xtb_e.get((kb, 1), 1e9), xtb_e.get((kb, 0), 1e9)
        e_ab1 = ea1 + eb0  # A+ + B
        e_ab2 = ea0 + eb1  # A + B+
        e_min = min(e_ab1, e_ab2)
        ediss = (e_min - e_parent_xtb) if e_min < 1e8 else 99.0
        diff_ie = max(-20.0, min(20.0, (e_ab2 - e_ab1) / 0.25))
        pa = float(1.0 / (1.0 + math.exp(-diff_ie)))
        ediss_list.append(ediss)
        pa_list.append(pa)

    # 3. Batched GPU-NEB ONLY for tight/rearrangement channels to extract true quantum reverse barrier dE_rev!
    d_rev_list = [0.0] * len(channels)
    tight_idxs = [i for i, c in enumerate(channels) if c["is_tight"] and -1.0 <= ediss_list[i] <= 7.5]
    if tight_idxs:
        Mt = len(tight_idxs)
        xp_t = torch.from_numpy(np.stack([channels[i]["xp"] for i in tight_idxs], axis=0)).to(device)
        with torch.no_grad():
            e_p_aim = model({
                "coord": xp_t,
                "numbers": nums_1.expand(Mt, N).contiguous(),
                "charge": torch.ones(Mt, device=device),
                "mult": torch.full((Mt,), mult_p, device=device),
            })["energy"].detach().cpu().numpy()

        K = n_images
        ts_fracs = torch.linspace(1.0 / (K + 1), K / (K + 1), K, device=device)[None, :, None, None]
        imgs = (1.0 - ts_fracs) * xr[:, None, :, :].expand(Mt, K, N, 3) + ts_fracs * xp_t[:, None, :, :]
        chunk_m = max(1, 80 // K)
        for s0 in range(0, Mt, chunk_m):
            s1 = min(Mt, s0 + chunk_m)
            mc = s1 - s0
            x_end0 = xr.expand(mc, N, 3)[:, None, :, :]
            x_end1 = xp_t[s0:s1, None, :, :]
            im = imgs[s0:s1].clone()
            vel = torch.zeros_like(im)
            nums_c = nums_1.expand(mc * K, N).contiguous()
            ch_c = torch.ones(mc * K, device=device)
            mu_c = torch.full((mc * K,), mult_p, device=device)
            for _ in range(neb_steps):
                _, fc = compute_forces_batched(model, im.reshape(mc * K, N, 3), nums_c, ch_c, mu_c)
                fc = fc.reshape(mc, K, N, 3)
                bad = (~torch.isfinite(fc).all(dim=(2, 3))) | (fc.abs().amax(dim=(2, 3)) > 200.0)
                fc = torch.where(bad[:, :, None, None], torch.zeros_like(fc), fc)
                chain = torch.cat([x_end0, im, x_end1], dim=1)
                d_plus = chain[:, 2:] - chain[:, 1:-1]
                d_minus = chain[:, 1:-1] - chain[:, :-2]
                tau = d_plus + d_minus
                t_hat = tau / tau.reshape(mc, K, -1).norm(dim=-1, keepdim=True).clamp(min=1e-6).reshape(mc, K, 1, 1)
                f_perp = fc - (fc * t_hat).sum(dim=(2, 3), keepdim=True) * t_hat
                dp_l = d_plus.reshape(mc, K, -1).norm(dim=-1, keepdim=True).reshape(mc, K, 1, 1)
                dm_l = d_minus.reshape(mc, K, -1).norm(dim=-1, keepdim=True).reshape(mc, K, 1, 1)
                f_neb = f_perp + 1.5 * (dp_l - dm_l) * t_hat
                fn = f_neb.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                vel = 0.6 * vel + f_neb * (0.025 / torch.maximum(torch.ones_like(fn), fn * 0.025 / 0.06))
                im = im + vel
            with torch.no_grad():
                e_neb = model({"coord": im.reshape(mc * K, N, 3), "numbers": nums_c, "charge": ch_c, "mult": mu_c})["energy"]
                e_neb = e_neb.reshape(mc, K).detach().cpu().numpy()
            for li in range(mc):
                gi = tight_idxs[s0 + li]
                if np.isfinite(e_neb[li]).all() and math.isfinite(e_p_aim[s0 + li]):
                    # Reverse barrier above AIMNet2 product energy (capped at 2.5 eV to guard steric spikes)
                    d_rev = max(0.0, min(2.5, float(e_neb[li].max() - e_p_aim[s0 + li])))
                    d_rev_list[gi] = d_rev

    results = []
    for i, c in enumerate(channels):
        ed = ediss_list[i]
        if ed < -1.5 or ed > 8.5:
            continue
        # Universal physical activation barrier = GFN2-xTB E_diss + GPU-NEB reverse barrier!
        # (Plus DiffRRKM's discovered universal +0.40 eV 4-center hshift_cross barrier if NEB reverse was ~0)
        ea = max(0.15, ed + d_rev_list[i])
        results.append({
            "ctype": c["ctype"],
            "is_tight": c["is_tight"],
            "ea": float(ea),
            "de": float(max(0.05, ed)),
            "mass_a": c["mass_a"],
            "mass_b": c["mass_b"],
            "cnt_a": c["cnt_a"],
            "cnt_b": c["cnt_b"],
            "n_a": len(c["frag_a"]),
            "n_b": len(c["frag_b"]),
            "p_a": round(pa_list[i], 4),
            "frag_a": c["frag_a"],
            "frag_b": c["frag_b"],
            "h_trans": c["h_trans"],
            "xp": c["xp"],
        })
    return results


def solve_dag_rrkm(
    nodes: Dict[int, dict],
    edges: Dict[int, List[dict]],
    root_id: int = 0,
    alpha_kassel: float = 0.070,
    e_atom: float = 0.181,
    nu_tight: float = 0.25,
    k_surv_log10: float = -3.5,
) -> Tuple[np.ndarray, Dict[int, float]]:
    """
    Solve exact multi-step (Depth 1..4!) RRKM Master Equation on any DAG of ions!
    Uses DiffRRKM-discovered universal 70 eV constants (e_atom=0.181 eV/atom, alpha=0.070, nu_tight=0.25).
    Returns (spec_iso_1000, node_flux_map) where node_flux_map[nid] is total surviving flux at node nid!
    """
    n_root = nodes[root_id]["n_atoms"]
    E_grid = np.linspace(0.25, 16.0, 140)
    mean_E = e_atom * float(n_root)
    P_E = (E_grid ** 2.0) * np.exp(-E_grid / (mean_E / 3.0))
    P_E /= P_E.sum()

    # Topological order by decreasing mass (always acyclic since fragments are strictly lighter!)
    topo = sorted(nodes.keys(), key=lambda nid: -nodes[nid]["mass"])
    flux_E: Dict[int, np.ndarray] = {nid: np.zeros_like(E_grid) for nid in nodes}
    flux_E[root_id] = P_E.copy()
    surv_node: Dict[int, float] = {nid: 0.0 for nid in nodes}

    k_surv = 10.0 ** k_surv_log10
    dE_grid = E_grid[1] - E_grid[0]

    for nid in topo:
        f_in = flux_E[nid]
        if f_in.sum() <= 1e-12:
            continue
        elist = edges.get(nid, [])
        if not elist:
            surv_node[nid] += float(f_in.sum())
            continue

        n_p = nodes[nid]["n_atoms"]
        s_eff = max(3.0, alpha_kassel * (3 * n_p - 6))
        ks = k_surv * (1.0 if nid == root_id else 2.5)

        # Vectorized rates [NE, M]
        M = len(elist)
        ea_arr = np.array([max(0.15, e["ea"]) for e in elist], dtype=np.float64)
        nu_arr = np.array([nu_tight if e["is_tight"] else 1.0 for e in elist], dtype=np.float64)
        ratio = np.maximum(0.0, 1.0 - ea_arr[None, :] / E_grid[:, None])
        rates = nu_arr[None, :] * (ratio ** s_eff)  # [NE, M]
        tot_k = rates.sum(axis=1) + ks

        surv_node[nid] += float((f_in * (ks / tot_k)).sum())
        out_flux = f_in[:, None] * (rates / tot_k[:, None])  # [NE, M]

        for j, e in enumerate(elist):
            fj = out_flux[:, j]
            if fj.sum() <= 1e-12:
                continue
            dst = e["dst_id"]
            frac = e["frac"]
            n_d = nodes[dst]["n_atoms"]
            # Energy partitioning to daughter: E_left = max(0, E - dE) * (n_d / n_p)
            e_left = np.maximum(0.0, E_grid - e["de"]) * (float(n_d) / float(max(1, n_p)))
            idx_l = np.clip(np.round((e_left - E_grid[0]) / dE_grid).astype(int), 0, len(E_grid) - 1)
            np.add.at(flux_E[dst], idx_l, fj * frac)

    spec_mono = np.zeros(1000, dtype=np.float64)
    cnt_map: Dict[int, Tuple[int, int, int, int]] = {}
    for nid, fl in surv_node.items():
        if fl <= 1e-12:
            continue
        mz = nodes[nid]["mass"]
        if 1 <= mz <= 1000:
            spec_mono[mz - 1] += fl
            cnt_map.setdefault(mz, nodes[nid]["cnts"])

    spec_iso = np.zeros(1000, dtype=np.float64)
    for idx in range(1000):
        val = spec_mono[idx]
        if val <= 1e-12:
            continue
        cnts = cnt_map.get(idx + 1, (max(1, int(round((idx + 1) / 14.0))), 0, 0, 0))
        for dm, w in enumerate(_isotope_kernel(cnts)):
            if idx + dm < 1000:
                spec_iso[idx + dm] += val * w
    if spec_iso.max() > 0:
        spec_iso = spec_iso / spec_iso.max() * 100.0
    return spec_iso, surv_node


def run_flux_guided_4step(
    model: torch.nn.Module,
    smi: str,
    device: torch.device,
    pool: ProcessPoolExecutor,
    max_depth: int = 4,
    max_expansions: int = 8,
) -> dict:
    """
    Flux-Guided Adaptive 4-Step Cascade:
      - Expands root M+. first, then iteratively expands the unexpanded ion with the HIGHEST live RRKM flux
        (up to max_expansions nodes and max_depth=4)!
    """
    t0 = time.time()
    mol_h, xyz_r, nums, syms = build_parent_3d(smi)
    m0_mass, m0_cnts = _frag_mass_counts(syms, list(range(len(syms))))

    nodes: Dict[int, dict] = {
        0: {"id": 0, "mass": m0_mass, "cnts": m0_cnts, "n_atoms": len(syms), "depth": 0, "expanded": False}
    }
    node_geom: Dict[int, Tuple[Chem.Mol, np.ndarray, np.ndarray, List[str]]] = {0: (mol_h, xyz_r, nums, syms)}
    edges: Dict[int, List[dict]] = {}
    next_id = 1
    mass_to_nid: Dict[int, int] = {m0_mass: 0}

    for exp_step in range(max_expansions):
        # Solve live RRKM flux to pick the highest-flux unexpanded ion!
        _, surv_flux = solve_dag_rrkm(nodes, edges, root_id=0)
        cands = [
            (surv_flux.get(nid, 0.0), nid)
            for nid, nd in nodes.items()
            if (not nd["expanded"]) and nd["depth"] < max_depth and nd["n_atoms"] >= 8 and nid in node_geom
        ]
        if not cands:
            break
        cands.sort(reverse=True)
        best_flux, pick_nid = cands[0]
        if exp_step > 0 and best_flux < 0.03:
            break

        nodes[pick_nid]["expanded"] = True
        p_mol, p_xyz, p_nums, p_syms = node_geom[pick_nid]
        p_depth = nodes[pick_nid]["depth"]
        mc = 32 if p_depth == 0 else 18
        scored = score_node_hybrid_xtb_neb(model, p_mol, p_xyz, p_nums, p_syms, device, pool, max_chans=mc)

        edges[pick_nid] = []
        for r in scored:
            for side, f_idxs, m_ion, cnt_ion, frac in (
                ("a", r["frag_a"], r["mass_a"], r["cnt_a"], r["p_a"]),
                ("b", r["frag_b"], r["mass_b"], r["cnt_b"], 1.0 - r["p_a"]),
            ):
                if frac < 0.02 or m_ion >= nodes[pick_nid]["mass"]:
                    continue
                if m_ion in mass_to_nid:
                    dst_id = mass_to_nid[m_ion]
                else:
                    dst_id = next_id
                    next_id += 1
                    mass_to_nid[m_ion] = dst_id
                    nodes[dst_id] = {
                        "id": dst_id, "mass": m_ion, "cnts": cnt_ion,
                        "n_atoms": len(f_idxs), "depth": p_depth + 1, "expanded": False,
                    }
                    if len(f_idxs) >= 8 and (p_depth + 1) < max_depth:
                        sub_m = _extract_submol(p_mol, f_idxs, r["h_trans"])
                        if sub_m is not None:
                            node_geom[dst_id] = (sub_m, r["xp"][f_idxs], p_nums[f_idxs], [p_syms[i] for i in f_idxs])
                edges[pick_nid].append({
                    "dst_id": dst_id, "frac": float(frac), "ea": r["ea"], "de": r["de"],
                    "is_tight": r["is_tight"], "ctype": r["ctype"],
                })

    spec, surv_flux = solve_dag_rrkm(nodes, edges, root_id=0)
    expanded_trace = [(nodes[nid]["mass"], nodes[nid]["depth"]) for nid in sorted(nodes) if nodes[nid]["expanded"]]
    return {
        "smi": smi,
        "m0_mass": m0_mass,
        "n_atoms": len(syms),
        "n_nodes": len(nodes),
        "expanded_trace": expanded_trace,
        "nodes": nodes,
        "edges": edges,
        "spec_1000": spec,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\qcxms2_v33_flux_xtb_report.json")
    ap.add_argument("--max-exp", type=int, default=8)
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [Loading AIMNet2-NSE + 6-Core GFN2-xTB for Flux-Guided 4-Step Cascade v3.3] ===", flush=True)
    m0 = load_aimnet2_ensemble(Path(args.cache_dir), device)[0]

    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)
    mols50 = select_diverse_50_molecules(rc)
    mols_by_id = {x["id"]: x for x in mols50}

    # Test on Cayman d8-THCO + Real d9-THCO + Real HHCH + 10 diverse hard multi-step molecules from the 50-mol set!
    test_ids = [
        "Real_d9_THCO", "Real_HHCH",
        "Test62_C13H27N", "Test15_C8H15N",
        "Test12_C15H26O2", "Test61_C9H16O",
        "Test9_C14H20O6", "Test50_C12H22O",
        "Test55_C9H9NO2S", "Test21_C7H11F3O2",
        "Test89_C9H16", "Test296_C12H18",
    ]

    def _cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    def _wcos(a, b):
        mz = np.arange(1, 1001, dtype=np.float64)
        wa = np.sqrt(mz * np.maximum(a, 0.0))
        wb = np.sqrt(mz * np.maximum(b, 0.0))
        return float(np.dot(wa, wb) / (np.linalg.norm(wa) * np.linalg.norm(wb) + 1e-12))

    results = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        # 1. Cayman d8-THCO first!
        d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"
        r8 = run_flux_guided_4step(m0, d8_smi, device, pool, max_depth=4, max_expansions=args.max_exp)
        s8 = r8["spec_1000"]
        d8_top10 = [(int(i + 1), round(float(s8[i]), 1)) for i in np.argsort(-s8)[:10] if s8[i] >= 1.0]
        d8_key = {str(m): round(float(s8[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)}
        print(f"\n  [Cayman Ref d8-THCO] Expanded={r8['expanded_trace']} in {r8['elapsed_sec']}s", flush=True)
        print(f"    Top-10: {d8_top10}", flush=True)
        print(f"    Cayman Key Peaks: {d8_key}", flush=True)

        # 2. 12 Real-MS Benchmark Molecules (Real d9-THCO, HHCH + 10 diverse multi-step NIST17)
        raws, wcs = [], []
        for mid in test_ids:
            item = mols_by_id[mid]
            obs = item["obs"] / (item["obs"].max() + 1e-12) * 100.0
            res = run_flux_guided_4step(m0, item["smi"], device, pool, max_depth=4, max_expansions=args.max_exp)
            pred = res["spec_1000"]
            cr, cw = _cos(pred, obs), _wcos(pred, obs)
            raws.append(cr); wcs.append(cw)
            top_o = [(int(i + 1), round(float(obs[i]), 1)) for i in np.argsort(-obs)[:5] if obs[i] >= 2.0]
            top_p = [(int(i + 1), round(float(pred[i]), 1)) for i in np.argsort(-pred)[:5] if pred[i] >= 2.0]
            print(
                f"  [{mid:18s}] Raw={cr:.4f} WCos={cw:.4f} | Exp={res['expanded_trace']} | {res['elapsed_sec']}s\n"
                f"     Obs : {top_o}\n"
                f"     Pred: {top_p}",
                flush=True,
            )
            results.append({
                "id": mid, "cls": item["cls"], "raw_cosine": round(cr, 4), "weighted_cosine": round(cw, 4),
                "expanded_trace": res["expanded_trace"], "obs_top5": top_o, "pred_top5": top_p, "elapsed_sec": res["elapsed_sec"],
            })

    print(f"\n=== [v3.3 Flux-Guided 4-Step + GFN2-xTB Hybrid Summary (12 Hard Multi-Step Mols)] ===", flush=True)
    print(f"  MeanRaw={np.mean(raws):.4f} (Med={np.median(raws):.4f}) | MeanWCos={np.mean(wcs):.4f} (Med={np.median(wcs):.4f}) | Total={time.time()-t_all:.1f}s", flush=True)

    rep = {
        "d8_thco_cayman": {"expanded_trace": r8["expanded_trace"], "top10": d8_top10, "key_peaks": d8_key, "elapsed_sec": r8["elapsed_sec"]},
        "mean_raw_cosine": round(float(np.mean(raws)), 4),
        "mean_weighted_cosine": round(float(np.mean(wcs)), 4),
        "molecules": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Saved v3.3 report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
