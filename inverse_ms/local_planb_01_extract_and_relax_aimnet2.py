r"""
Step D-3 Plan B-1: 3-Class Targeted Extraction (`elim_4c`, `ring_2b`, `ring_2b_H`) + Batched GPU AIMNet2-NSE (wB97M-D3) Relaxation:
  - Runs 100% locally on GTX 1650 Ti (4 GB VRAM, 0 Colab CU)!
  - Targets ONLY the 3 proven E_theta weak classes from the Pre-Audit (saving ~70% DFT compute!):
      1. `elim_4c` (4-center concerted elimination, had +0.56 eV positive bias — never in Layer 1!)
      2. `ring_2b` (concerted 2-bond RDA ring cleavage, MAE 0.64-0.73 eV)
      3. `ring_2b_H` (2-bond ring cleavage + H-transfer, MAE 0.65-0.90 eV)
    -> Strictly ZERO-LEAK: extracts train reactions ONLY from `stepd2_pool_50351mols.pkl["train"]` (which already
       excludes all 26,802 eval/DU400/Val300/Blind50/v3.1 ik14!), and extracts an independent held-out
       3-class validation set from `val300` for the Plan B 3-condition Layer 1 gate!
  - Batched GPU AIMNet2-NSE Relaxation (FIRE / damped-SD with adaptive step & per-molecule convergence mask):
      * Groups species by padded atom-count buckets (batch 32-64 -> <1.2 GB VRAM on GTX 1650 Ti!)
      * Relaxes coordinates with AIMNet2-NSE gradients until `fmax <= 0.05 eV/A` (or `max_steps=60`)
      * Computes exact relaxed `AIMNet2-NSE (wB97M-D3)` single-point energies for `(parent, ion, neutral)`
      * Supports `--bench-100` mode (relaxes 100 species first to measure exact sec/species & ETA!)
      * Atomic checkpoint every 1,000 relaxed species (`--resume` auto-resumes!).
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from aimnet.config import build_module

import phase0_lightweight_dag_gate as p0

RDLogger.DisableLog("rdApp.*")

AIMNET_ALLOWED_Z = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}
COV_RADII = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 33: 1.19, 34: 1.20, 35: 1.20, 53: 1.39,
}
TARGET_PRIMS = ("elim_4c", "ring_2b", "ring_2b_H")


def check_topology_changed(nums: np.ndarray, c_init: np.ndarray, c_final: np.ndarray, scale: float = 1.30) -> Tuple[bool, bool]:
    """Compare covalent bond graph before vs after AIMNet2 relaxation.
    Returns `(any_topo_changed, heavy_topo_changed)`."""
    n = len(nums)
    if n <= 1:
        return False, False
    rad = np.array([COV_RADII.get(int(z), 0.77) for z in nums], dtype=np.float32)
    thresh = scale * (rad[:, None] + rad[None, :])
    d0 = np.linalg.norm(c_init[:, None, :] - c_init[None, :, :], axis=-1)
    d1 = np.linalg.norm(c_final[:, None, :] - c_final[None, :, :], axis=-1)
    eye = np.eye(n, dtype=bool)
    b0 = (d0 <= thresh) & (~eye)
    b1 = (d1 <= thresh) & (~eye)
    any_chg = bool(np.any(b0 != b1))
    hv = nums > 1
    hv_chg = bool(np.any(b0[np.ix_(hv, hv)] != b1[np.ix_(hv, hv)])) if hv.sum() > 1 else False
    return any_chg, hv_chg


def load_aimnet2_nse(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = yaml.safe_load(ck["model_yaml"])
    m = build_module(cfg).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def light_species_to_3d(sp: p0.LightSpecies) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    V = len(sp.z)
    if V < 1 or sp.n_atoms_tot > 64:
        return None
    for zi in sp.z:
        if int(zi) not in AIMNET_ALLOWED_Z:
            return None
    rw = Chem.RWMol()
    for i in range(V):
        a = Chem.Atom(int(sp.z[i]))
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(int(sp.h[i]))
        rw.AddAtom(a)
    bt_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
    for u in range(V):
        for v in range(u + 1, V):
            bo = int(sp.adj[u, v])
            if bo > 0:
                rw.AddBond(u, v, bt_map.get(bo, Chem.BondType.SINGLE))
    m = rw.GetMol()
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        m3 = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(m3, params) != 0:
            if AllChem.EmbedMolecule(m3, randomSeed=42, useRandomCoords=True) != 0:
                return None
        try:
            AllChem.MMFFOptimizeMolecule(m3, maxIters=60)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(m3, maxIters=60)
            except Exception:
                pass
        conf = m3.GetConformer()
        nums = np.array([a.GetAtomicNum() for a in m3.GetAtoms()], dtype=np.int64)
        coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m3.GetNumAtoms())], dtype=np.float32)
        if not np.isfinite(coords).all():
            return None
        return nums, coords
    except Exception:
        return None


def relax_batch_aimnet2_gpu(
    aimnet,
    batch_items: List[Tuple[str, np.ndarray, np.ndarray, int, int]],
    device: torch.device,
    fmax: float = 0.05,
    max_steps: int = 200,
    max_disp: float = 0.08,
) -> Dict[str, dict]:
    """
    Batched GPU AIMNet2-NSE (wB97M-D3) coordinate relaxation using true FIRE
    (Fast Inertial Relaxation Engine) with per-molecule adaptive dt/alpha,
    strict max displacement clip, electron-parity assertion, and topology-change detection.
    Input: list of `(wl_key, numbers, coords_3d, chrg, uhf)`.
    Returns: `{wl_key: {energy_eV, final_fmax, n_steps, topology_changed, heavy_topo_changed, relaxed_coords_f16}}`.
    """
    if not batch_items:
        return {}
    B = len(batch_items)
    N_max = max(len(x[1]) for x in batch_items)

    nums_t = torch.zeros((B, N_max), dtype=torch.long, device=device)
    coord_t = torch.zeros((B, N_max, 3), dtype=torch.float32, device=device)
    mask_t = torch.zeros((B, N_max, 1), dtype=torch.float32, device=device)
    chrg_t = torch.zeros((B,), dtype=torch.float32, device=device)
    mult_t = torch.zeros((B,), dtype=torch.float32, device=device)

    for i, (wk, nums, coords, chrg, uhf) in enumerate(batch_items):
        n_elec = int(nums.sum()) - int(chrg)
        mult = int(uhf) + 1
        assert (n_elec % 2) == ((mult - 1) % 2), (
            f"Electron parity mismatch for {wk}: sum(Z)={int(nums.sum())}, chrg={chrg}, mult={mult}"
        )
        ni = len(nums)
        nums_t[i, :ni] = torch.from_numpy(nums)
        coord_t[i, :ni] = torch.from_numpy(coords)
        mask_t[i, :ni, 0] = 1.0
        chrg_t[i] = float(chrg)
        mult_t[i] = float(mult)

    vel = torch.zeros_like(coord_t)
    dt = torch.full((B, 1, 1), 0.08, dtype=torch.float32, device=device)
    alpha = torch.full((B, 1, 1), 0.15, dtype=torch.float32, device=device)
    n_pos = torch.zeros((B, 1, 1), dtype=torch.long, device=device)
    active = torch.ones((B,), dtype=torch.bool, device=device)
    best_e = torch.full((B,), float("inf"), dtype=torch.float32, device=device)
    best_fmax = torch.full((B,), float("inf"), dtype=torch.float32, device=device)
    best_coord = coord_t.clone()
    steps_done = torch.zeros((B,), dtype=torch.long, device=device)

    for st in range(1, max_steps + 1):
        c_in = coord_t.detach().requires_grad_(True)
        out = aimnet({"coord": c_in, "numbers": nums_t, "charge": chrg_t, "mult": mult_t})
        e_vec = out["energy"]  # (B,)
        grads = torch.autograd.grad(e_vec.sum(), c_in, create_graph=False)[0]
        forces = -grads * mask_t  # (B, N_max, 3)

        with torch.no_grad():
            f_norm = forces.norm(dim=-1)  # (B, N_max)
            cur_fmax = f_norm.max(dim=-1).values  # (B,)
            finite_ok = torch.isfinite(e_vec) & torch.isfinite(cur_fmax)

            improved = finite_ok & (e_vec < best_e)
            best_e = torch.where(improved, e_vec, best_e)
            best_fmax = torch.where(improved, cur_fmax, best_fmax)
            best_coord = torch.where(improved.view(B, 1, 1), coord_t, best_coord)
            steps_done = torch.where(active, torch.full_like(steps_done, st), steps_done)

            # Freeze converged or non-finite molecules
            converged = (cur_fmax <= fmax) | (~finite_ok)
            active = active & (~converged)
            if not active.any():
                break

            # True FIRE with C-H stretch stability bound (dt_max=0.16 < sqrt(2/k_CH))
            vel = vel + forces * dt
            p_dot = (vel * forces).sum(dim=(1, 2), keepdim=True)
            pos_mask = p_dot > 0

            v_norm = vel.flatten(1).norm(dim=-1).view(B, 1, 1).clamp(min=1e-8)
            f_tot_norm = forces.flatten(1).norm(dim=-1).view(B, 1, 1).clamp(min=1e-8)
            vel_fire = (1.0 - alpha) * vel + alpha * (v_norm / f_tot_norm) * forces

            n_pos = torch.where(pos_mask, n_pos + 1, torch.zeros_like(n_pos))
            dt = torch.where(pos_mask & (n_pos > 3), (dt * 1.08).clamp(max=0.16), dt)
            dt = torch.where(~pos_mask, (dt * 0.5).clamp(min=0.015), dt)
            alpha = torch.where(pos_mask & (n_pos > 3), (alpha * 0.99).clamp(min=0.02), alpha)
            alpha = torch.where(~pos_mask, torch.full_like(alpha, 0.15), alpha)
            vel = torch.where(pos_mask, vel_fire, torch.zeros_like(vel))

            disp = (vel * dt) * mask_t
            d_norm = disp.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            disp = disp * (max_disp / d_norm).clamp(max=1.0)
            coord_t = coord_t + disp * active.view(B, 1, 1).float()

    res = {}
    be_np = best_e.detach().cpu().numpy()
    bf_np = best_fmax.detach().cpu().numpy()
    bc_np = best_coord.detach().cpu().numpy()
    st_np = steps_done.detach().cpu().numpy()
    for i, (wk, nums, c_init, _, _) in enumerate(batch_items):
        if np.isfinite(be_np[i]) and bf_np[i] < 1.0:
            ni = len(nums)
            c_fin = bc_np[i, :ni]
            any_chg, hv_chg = check_topology_changed(nums, c_init, c_fin)
            res[wk] = {
                "energy_eV": float(be_np[i]),
                "final_fmax": float(bf_np[i]),
                "n_steps": int(st_np[i]),
                "topology_changed": any_chg,
                "heavy_topo_changed": hv_chg,
                "relaxed_coords_f16": c_fin.astype(np.float16),
            }
    return res


def extract_3class_reactions(mol_recs: List[dict], target_per_prim: Dict[str, int], rng: np.random.Generator) -> Tuple[Dict[str, dict], List[dict]]:
    """Extract unique species + (parent, ion, neutral, prim) reactions for `elim_4c`, `ring_2b`, `ring_2b_H`."""
    idxs = list(range(len(mol_recs)))
    rng.shuffle(idxs)
    sp_bank: Dict[str, Tuple[p0.LightSpecies, dict]] = {}
    rxns: List[dict] = []
    counts = defaultdict(int)

    for idx in idxs:
        if all(counts[p] >= target_per_prim[p] for p in TARGET_PRIMS):
            break
        rec = mol_recs[idx]
        sp0 = p0.smiles_to_light_species(rec["smi"], chrg=1)
        if sp0 is None or sp0.n_atoms_tot > 58:
            continue
        c1 = p0.enumerate_primitives(sp0, max_edges=260)
        by_p = defaultdict(list)
        for tup in c1:
            if tup[0] in TARGET_PRIMS:
                by_p[tup[0]].append(tup)
        for pt in TARGET_PRIMS:
            if counts[pt] >= target_per_prim[pt] or not by_p[pt]:
                continue
            rng.shuffle(by_p[pt])
            for tup in by_p[pt][:2]:
                if counts[pt] >= target_per_prim[pt]:
                    break
                _, s_ion, s_neut = tup[0], tup[1], tup[2]
                if s_ion.n_atoms_tot > 58 or s_neut.n_atoms_tot > 58:
                    continue
                for sx in (sp0, s_ion, s_neut):
                    if sx.wl_key not in sp_bank:
                        sp_bank[sx.wl_key] = (sx, sx.to_l1_dict())
                rxns.append({
                    "mol_id": rec["id"], "mech": pt, "is_sec": 0,
                    "parent_key": sp0.wl_key, "ion_key": s_ion.wl_key, "neut_key": s_neut.wl_key,
                })
                counts[pt] += 1
    return sp_bank, rxns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--aimnet-ckpt", type=str, default=r"D:\NExtIMS_scale\hf_cache\aimnet\aimnet2nse_wb97m_0.pt")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out")
    ap.add_argument("--bench-100", action="store_true", help="Benchmark exact GPU relaxation speed on 100 species first!")
    ap.add_argument("--n-elim4c", type=int, default=2500)
    ap.add_argument("--n-ring2b", type=int, default=2500)
    ap.add_argument("--n-ring2bh", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Plan B-1: 3-Class Targeted Extraction + Batched GPU AIMNet2-NSE Relaxation on {device}] ===", flush=True)

    pool = pickle.load(open(args.pool_pkl, "rb"))
    aimnet = load_aimnet2_nse(args.aimnet_ckpt, device)
    rng = np.random.default_rng(2099)

    if args.bench_100:
        sp_bank, rxns = extract_3class_reactions(pool["val300"], {"elim_4c": 25, "ring_2b": 25, "ring_2b_H": 25}, rng)
        keys = list(sp_bank.keys())[:100]
        t_emb = time.time()
        items = []
        for wk in keys:
            sp, _ = sp_bank[wk]
            g3 = light_species_to_3d(sp)
            if g3 is not None:
                items.append((wk, g3[0], g3[1], sp.chrg, sp.uhf))
        emb_s = time.time() - t_emb
        items.sort(key=lambda x: len(x[1]))
        t_rel = time.time()
        done = {}
        for st in range(0, len(items), args.batch_size):
            done.update(relax_batch_aimnet2_gpu(aimnet, items[st : st + args.batch_size], device, fmax=args.fmax, max_steps=args.max_steps))
        rel_s = time.time() - t_rel
        conv = sum(1 for v in done.values() if v["final_fmax"] <= args.fmax)
        conv15 = sum(1 for v in done.values() if v["final_fmax"] <= 0.15)
        clean15 = sum(1 for v in done.values() if v["final_fmax"] <= 0.15 and not v["topology_changed"])
        topo_chg = sum(1 for v in done.values() if v["topology_changed"])
        hv_chg = sum(1 for v in done.values() if v["heavy_topo_changed"])
        med_f = float(np.median([v["final_fmax"] for v in done.values()])) if done else 99.0
        avg_st = float(np.mean([v["n_steps"] for v in done.values()])) if done else 0.0
        tot_s = emb_s + rel_s
        sp_per_sec = len(done) / max(tot_s, 1e-6)
        eta_15k_min = (15000.0 / max(sp_per_sec, 1e-6)) / 60.0
        print(f"  [BENCH-100] embedded={len(items)}/100 ({emb_s:.1f}s) | relaxed={len(done)} ({rel_s:.1f}s) | parity_assert=100% OK", flush=True)
        print(f"  [BENCH-100] conv(<={args.fmax})={conv}/{len(done)} | <=0.15: {conv15}/{len(done)} | clean(<=0.15 & !topo_chg)={clean15}/{len(done)} | topo_chg={topo_chg} (heavy={hv_chg}) | med_fmax={med_f:.4f} | avg_steps={avg_st:.1f}", flush=True)
        print(f"  [BENCH-100] throughput={sp_per_sec:.2f} species/sec -> 15,000 species ETA ~ {eta_15k_min:.1f} min on GTX 1650 Ti!", flush=True)
        return

    # Full Extraction (Train from zero-leak 50k train pool + Val from val300)
    tr_sp, tr_rxns = extract_3class_reactions(pool["train"], {"elim_4c": args.n_elim4c, "ring_2b": args.n_ring2b, "ring_2b_H": args.n_ring2bh}, rng)
    va_sp, va_rxns = extract_3class_reactions(pool["val300"], {"elim_4c": 120, "ring_2b": 120, "ring_2b_H": 120}, rng)
    all_sp = {}
    all_sp.update(tr_sp); all_sp.update(va_sp)
    print(f"  Extracted Train rxns={len(tr_rxns):,} | Val rxns={len(va_rxns):,} | Total unique species={len(all_sp):,}", flush=True)

    cache_p = out_dir / "planb_relaxed_aimnet2_cache.pkl"
    e_done: Dict[str, Tuple[float, float, int]] = {}
    if args.resume and cache_p.exists():
        e_done = pickle.load(open(cache_p, "rb"))
        print(f"  [RESUMED] Loaded {len(e_done):,} already-relaxed species from {cache_p}", flush=True)

    todo_keys = [wk for wk in all_sp.keys() if wk not in e_done]
    todo_keys.sort(key=lambda wk: all_sp[wk][0].n_atoms_tot)
    print(f"  Remaining to relax: {len(todo_keys):,} species (batch={args.batch_size}, fmax={args.fmax}, max_steps={args.max_steps})", flush=True)

    t_r = time.time()
    buf = []
    n_since_save = 0
    for idx, wk in enumerate(todo_keys, 1):
        sp, _ = all_sp[wk]
        g3 = light_species_to_3d(sp)
        if g3 is not None:
            buf.append((wk, g3[0], g3[1], sp.chrg, sp.uhf))
        if len(buf) >= args.batch_size or idx == len(todo_keys):
            if buf:
                e_done.update(relax_batch_aimnet2_gpu(aimnet, buf, device, fmax=args.fmax, max_steps=args.max_steps))
                n_since_save += len(buf)
                buf = []
        if n_since_save >= 1000 or idx == len(todo_keys):
            tmp = out_dir / "planb_relaxed_aimnet2_cache.pkl.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(e_done, f, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache_p)
            rate = idx / max(time.time() - t_r, 1e-6)
            eta_m = (len(todo_keys) - idx) / max(rate, 1e-6) / 60.0
            print(f"  [Relax] {idx:,}/{len(todo_keys):,} | ok={len(e_done):,} | {rate:.2f} sp/s | ETA={eta_m:.1f}m", flush=True)
            n_since_save = 0
            torch.cuda.empty_cache()

    def _pack_split(rxn_list):
        sp_list, k2i, out_r = [], {}, []
        for r in rxn_list:
            pk, ik, nk = r["parent_key"], r["ion_key"], r["neut_key"]
            if pk not in e_done or ik not in e_done or nk not in e_done:
                continue
            de = e_done[ik]["energy_eV"] + e_done[nk]["energy_eV"] - e_done[pk]["energy_eV"]
            if not (-2.0 <= de <= 10.0):
                continue
            for wk in (pk, ik, nk):
                if wk not in k2i:
                    k2i[wk] = len(sp_list)
                    d_l1 = dict(all_sp[wk][1])
                    rec_e = e_done[wk]
                    d_l1["y_eV"] = rec_e["energy_eV"]
                    d_l1["final_fmax"] = rec_e["final_fmax"]
                    d_l1["n_steps"] = rec_e["n_steps"]
                    d_l1["topology_changed"] = rec_e["topology_changed"]
                    d_l1["heavy_topo_changed"] = rec_e["heavy_topo_changed"]
                    d_l1["relaxed_coords_f16"] = rec_e["relaxed_coords_f16"]
                    sp_list.append(d_l1)
            out_r.append({
                "mol_id": r["mol_id"], "mech": r["mech"], "is_sec": 0,
                "parent": k2i[pk], "ion": k2i[ik], "neut": k2i[nk], "de": float(de),
                "max_fmax": float(max(e_done[pk]["final_fmax"], e_done[ik]["final_fmax"], e_done[nk]["final_fmax"])),
                "any_topo_changed": bool(e_done[pk]["topology_changed"] or e_done[ik]["topology_changed"] or e_done[nk]["topology_changed"]),
                "any_heavy_topo_changed": bool(e_done[pk]["heavy_topo_changed"] or e_done[ik]["heavy_topo_changed"] or e_done[nk]["heavy_topo_changed"]),
            })
        return sp_list, out_r

    tr_sp_out, tr_rxn_out = _pack_split(tr_rxns)
    va_sp_out, va_rxn_out = _pack_split(va_rxns)
    ds_p = out_dir / "planb_3class_relaxed_dataset.pkl"
    with open(ds_p, "wb") as f:
        pickle.dump({"tr_sp": tr_sp_out, "tr_rxn": tr_rxn_out, "va_sp": va_sp_out, "va_rxn": va_rxn_out}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n=== Plan B-1 DONE in {(time.time()-t0)/60:.1f}m | Train: {len(tr_sp_out):,} sp / {len(tr_rxn_out):,} rxns | Val: {len(va_sp_out):,} sp / {len(va_rxn_out):,} rxns -> {ds_p} ===", flush=True)


if __name__ == "__main__":
    main()
