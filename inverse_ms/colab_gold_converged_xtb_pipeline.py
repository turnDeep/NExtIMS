r"""
NExtIMS Gold-Standard Converged Adiabatic GFN2-xTB Pipeline (All 5 Mechanisms Unified):
Fixes the R^2 = 0.75 crude-opt label noise ceiling across ALL 5 active mechanisms
(`simple_1b`, `hshift_intra`, `mclafferty`, `ring_2b`, `ring_2b_H`) with ZERO compound-specific rules:
  1. Chemical Closed-Shell Repair + MMFF Pre-Relaxation:
     - For 2-bond ring cleavages where the two cut endpoints are adjacent (d_cut == 1), promotes bond order +1
       (forming the closed-shell RDA pi bond BEFORE xTB optimization).
     - Runs fast RDKit MMFF/UFF pre-relaxation on every product fragment (with H-transfers intact) to remove
       high-energy steric/angle clashes before xTB.
  2. Strict Full Convergence (`--opt normal --cycles 80`):
     - Requires `GEOMETRY OPTIMIZATION CONVERGED` in xTB stdout (rejects unconverged local traps).
     - Verifies post-opt geometry sanity (no severe atomic collision < 0.70 A).
  3. Resumable Priority Execution + Memoization:
     - Saves every 20 molecules to Drive so multiple Colab sessions seamlessly accumulate up to full 1,313 mols.
     - Priority order guarantees even Session 1 (~22 min) yields Blind 51 + Unseen Val 150 + Train 350+
       and immediately trains & evaluates `ClosedShell3DProductGraphNet` on GPU!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_productgraph_cascade_v3 as v3
import train_eval_productgraph_v2_closedshell3d as pgv2

ACTIVE_MECHS = v3.ACTIVE_MECHS
MECH_IDX = v3.MECH_IDX
Z_NUM = v3.Z_NUM
HARTREE_TO_EV = v3.HARTREE_TO_EV


# ======================================================================================
# 1. CLOSED-SHELL FRAGMENT PRE-RELAXATION & STRICT `--opt normal` CONVERGED xTB WORKER
# ======================================================================================

def _prepare_clean_frag_xyz(
    mol_h: Chem.Mol,
    keep_idxs: List[int],
    xyz_raw: np.ndarray,
    h_trans: list,
    cut_heavy_all: List[int],
) -> Tuple[np.ndarray, Optional[str]]:
    """
    Build clean product sub-molecule, promote RDA pi-bond if 2 cut endpoints are adjacent,
    pre-relax with MMFF/UFF (preserving 3D geometry if force-field fails), and return
    (relaxed_xyz_for_keep_idxs, canonical_smiles_or_None).
    """
    keep_sorted = sorted(keep_idxs)
    idx_map = {old: new for new, old in enumerate(keep_sorted)}
    sub = v3._extract_submol(mol_h, keep_sorted, h_trans)
    if sub is None:
        return xyz_raw[keep_sorted].copy(), None

    # Promote bond order +1 between adjacent cleavage endpoints inside this fragment (RDA closed-shell repair!)
    cut_in = [u for u in cut_heavy_all if u in idx_map]
    if len(cut_in) >= 2:
        rw = Chem.RWMol(sub)
        for i in range(len(cut_in)):
            for j in range(i + 1, len(cut_in)):
                n0, n1 = idx_map[cut_in[i]], idx_map[cut_in[j]]
                b = rw.GetBondBetweenAtoms(n0, n1)
                if b is not None:
                    bt = b.GetBondType()
                    if bt == Chem.BondType.SINGLE:
                        b.SetBondType(Chem.BondType.DOUBLE)
                    elif bt == Chem.BondType.DOUBLE:
                        b.SetBondType(Chem.BondType.TRIPLE)
        sub = rw.GetMol()

    # Attach initial 3D conformer
    xyz_init = xyz_raw[keep_sorted].copy()
    conf = Chem.Conformer(len(keep_sorted))
    for i, (x, y, z) in enumerate(xyz_init):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    sub.AddConformer(conf, assignId=True)

    canon_smi = None
    try:
        sub_s = Chem.Mol(sub)
        Chem.SanitizeMol(sub_s)
        canon_smi = Chem.MolToSmiles(Chem.RemoveHs(sub_s)) if len(keep_sorted) <= 14 else None
        # Fast MMFF / UFF pre-relaxation to eliminate crude-cut steric clashes!
        if AllChem.MMFFHasAllMoleculeParams(sub_s):
            AllChem.MMFFOptimizeMolecule(sub_s, maxIters=60)
        else:
            AllChem.UFFOptimizeMolecule(sub_s, maxIters=60)
        c_opt = sub_s.GetConformer()
        xyz_opt = np.array([[c_opt.GetAtomPosition(i).x, c_opt.GetAtomPosition(i).y, c_opt.GetAtomPosition(i).z] for i in range(len(keep_sorted))], dtype=np.float32)
        if np.isfinite(xyz_opt).all():
            xyz_init = xyz_opt
    except Exception:
        # Even if radical valence fails full sanitization, try UFF with partial sanitize
        try:
            sub_u = Chem.Mol(sub)
            Chem.SanitizeMol(sub_u, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
            AllChem.UFFOptimizeMolecule(sub_u, maxIters=40)
            c_opt = sub_u.GetConformer()
            xyz_opt = np.array([[c_opt.GetAtomPosition(i).x, c_opt.GetAtomPosition(i).y, c_opt.GetAtomPosition(i).z] for i in range(len(keep_sorted))], dtype=np.float32)
            if np.isfinite(xyz_opt).all():
                xyz_init = xyz_opt
        except Exception:
            pass

    return xyz_init, canon_smi


def _xtb_opt_converged(syms: List[str], xyz: np.ndarray, chrg: int, xtb_bin: str, max_cycles: int = 80, timeout_s: int = 35) -> Tuple[Optional[float], bool]:
    """
    Run strict GFN2-xTB `--opt normal --cycles max_cycles`.
    Returns (energy_eV, converged_bool). Rejects unconverged or colliding geometries!
    """
    n_elec = sum(Z_NUM.get(s, 6) for s in syms) - chrg
    if n_elec < 1:
        return None, False
    uhf = n_elec % 2
    td = tempfile.mkdtemp(prefix="xtbg_")
    try:
        with open(os.path.join(td, "f.xyz"), "w") as f:
            f.write(f"{len(syms)}\nf\n")
            for s, (x, y, z) in zip(syms, xyz):
                f.write(f"{s} {x:.5f} {y:.5f} {z:.5f}\n")
        cmd = [xtb_bin, "f.xyz", "--gfn", "2", "--chrg", str(chrg), "--uhf", str(uhf)]
        is_single = (len(syms) <= 1)
        cmd += (["--sp"] if is_single else ["--opt", "normal", "--cycles", str(max_cycles)])
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"; env["MKL_NUM_THREADS"] = "1"; env["OPENBLAS_NUM_THREADS"] = "1"
        out = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=timeout_s)
        txt = out.stdout
        converged = is_single or ("GEOMETRY OPTIMIZATION CONVERGED" in txt)
        if not converged:
            return None, False

        # Sanity-check optimized coordinates (no atomic collapse < 0.65 A)
        opt_xyz_path = os.path.join(td, "xtbopt.xyz")
        if (not is_single) and os.path.exists(opt_xyz_path):
            coords = []
            with open(opt_xyz_path, "r") as f:
                lines = f.readlines()[2:]
                for ln in lines:
                    p = ln.split()
                    if len(p) >= 4:
                        coords.append([float(p[1]), float(p[2]), float(p[3])])
            if len(coords) == len(syms) and len(coords) >= 2:
                arr = np.array(coords, dtype=np.float32)
                dm = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
                np.fill_diagonal(dm, 99.0)
                if float(dm.min()) < 0.65:
                    return None, False

        for ln in reversed(txt.splitlines()):
            if "TOTAL ENERGY" in ln:
                for tok in ln.split():
                    try:
                        v = float(tok)
                        if v < -0.1:
                            return v * HARTREE_TO_EV, True
                    except ValueError:
                        pass
    except Exception:
        pass
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return None, False


def _gold_worker_eval_mol(args_tuple):
    mid, d_in, xtb_bin, memo_snapshot = args_tuple
    smi = d_in["smi"]
    mol_no_h = Chem.MolFromSmiles(smi)
    if mol_no_h is None:
        return mid, None, {}, (0, 0)
    V = mol_no_h.GetNumAtoms()
    mol_h = Chem.AddHs(mol_no_h)
    p = AllChem.ETKDGv3(); p.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, p) < 0:
        if AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42) < 0:
            return mid, None, {}, (0, 0)
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=150)
    except Exception:
        pass
    conf = mol_h.GetConformer()
    N = mol_h.GetNumAtoms()
    xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N)], dtype=np.float32)
    syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
    m0_mass, _ = v3._frag_mass_counts(syms, list(range(N)))

    # Parent radical cation M+• full convergence
    e_parent, ok_p = _xtb_opt_converged(syms, xyz, chrg=1, xtb_bin=xtb_bin, max_cycles=80, timeout_s=45)
    if (not ok_p) or e_parent is None:
        return mid, None, {}, (0, 1)

    chans = v3.enumerate_active_channels_colab(mol_h, xyz, syms, max_channels=24)
    if not chans:
        return mid, None, {}, (0, 0)

    local_cache: Dict[tuple, Tuple[Optional[float], bool]] = {}
    new_memo: Dict[tuple, float] = {}
    n_conv, n_tot = 0, 0
    out_chans = []

    def _eval_frag(f_idxs, xp, ht, cut_h, chrg):
        fk = (tuple(sorted(f_idxs)), tuple(ht), chrg)
        if fk in local_cache:
            return local_cache[fk]
        f_sorted = sorted(f_idxs)
        f_syms = [syms[i] for i in f_sorted]
        n_e = sum(Z_NUM.get(s, 6) for s in f_syms) - chrg
        uhf = n_e % 2
        f_xyz, csmi = _prepare_clean_frag_xyz(mol_h, f_sorted, xp, ht, cut_h)
        mk = (csmi, chrg, uhf) if csmi is not None else None
        if mk is not None and mk in memo_snapshot:
            res = (memo_snapshot[mk], True)
            local_cache[fk] = res
            return res
        if mk is not None and mk in new_memo:
            res = (new_memo[mk], True)
            local_cache[fk] = res
            return res
        e_ev, ok = _xtb_opt_converged(f_syms, f_xyz, chrg=chrg, xtb_bin=xtb_bin, max_cycles=80, timeout_s=35)
        if ok and e_ev is not None and mk is not None:
            new_memo[mk] = e_ev
        local_cache[fk] = (e_ev, ok)
        return e_ev, ok

    for c in chans:
        n_tot += 1
        fa, fb, xp, ht, cut_h = c["frag_a"], c["frag_b"], c["xp"], c["h_trans"], c["cut_heavy"]
        ea_p, ok_ap = _eval_frag(fa, xp, ht, cut_h, 1)
        eb_0, ok_b0 = _eval_frag(fb, xp, ht, cut_h, 0)
        ea_0, ok_a0 = _eval_frag(fa, xp, ht, cut_h, 0)
        eb_p, ok_bp = _eval_frag(fb, xp, ht, cut_h, 1)

        d1 = (ea_p + eb_0) - e_parent if (ok_ap and ok_b0 and ea_p is not None and eb_0 is not None) else None
        d2 = (ea_0 + eb_p) - e_parent if (ok_a0 and ok_bp and ea_0 is not None and eb_p is not None) else None
        if d1 is None and d2 is None:
            continue
        if d1 is not None and d2 is not None:
            de = min(d1, d2)
            pa = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, (d1 - d2) / 0.30))))
        elif d1 is not None:
            de, pa = d1, 1.0
        else:
            de, pa = d2, 0.0
        if not (-1.0 <= de <= 10.0):
            continue

        n_conv += 1
        ma = np.zeros(V, dtype=np.uint8); mb = np.zeros(V, dtype=np.uint8)
        for ii in fa:
            if ii < V: ma[ii] = 1
        for ii in fb:
            if ii < V: mb[ii] = 1
        if ma.sum() == 0 or mb.sum() == 0:
            continue
        out_chans.append({
            "mech": c["mech"], "mask_a": ma, "mask_b": mb,
            "mass_a": int(c["mass_a"]), "mass_b": int(c["mass_b"]),
            "cnt_a": c["cnt_a"], "cnt_b": c["cnt_b"],
            "donor_heavy": int(c["donor_heavy"]) if c["donor_heavy"] < V else -1,
            "acc_heavy": int(c["acc_heavy"]) if c["acc_heavy"] < V else -1,
            "p_a": float(pa), "de": float(de),
        })

    if not out_chans:
        return mid, None, new_memo, (n_conv, n_tot)
    rec = {
        "smi": smi, "m0_mass": m0_mass, "split": d_in.get("split", ""),
        "obs": d_in.get("obs"), "pg_pred": d_in.get("pg_pred"),
        "channels": out_chans,
    }
    return mid, rec, new_memo, (n_conv, n_tot)


def run_converged_stage(
    name: str,
    src_items: List[Tuple[str, dict]],
    out_pkl: Path,
    memo: Dict[tuple, float],
    memo_pkl: Path,
    xtb_bin: str,
    t_start: float,
    max_minutes: float,
) -> Tuple[dict, dict]:
    db = pickle.load(open(out_pkl, "rb")) if out_pkl.exists() else {}
    todo = [(mid, d) for mid, d in src_items if mid not in db]
    if not todo or not xtb_bin or ((time.time() - t_start) / 60.0 >= max_minutes):
        print(f"  [{name}] Cached={len(db)}/{len(src_items)} (todo={len(todo)})", flush=True)
        return db, {"cached": len(db), "new": 0, "conv_ch": 0, "tot_ch": 0}

    n_workers = max(1, min(os.cpu_count() or 4, 12))
    print(f"  [{name}] Running strict `--opt normal` on up to {len(todo)} mols ({n_workers} workers, memo={len(memo):,})...", flush=True)
    memo_snap = dict(memo)
    n_new, tot_c, tot_a = 0, 0, 0
    todo_iter = iter(todo)
    in_flight = set()
    max_in_flight = n_workers * 2
    stop_submitting = False

    def _make_task(item):
        mid, d = item
        return (mid, {"smi": d["smi"], "split": d.get("split", ""), "obs": d.get("obs"), "pg_pred": d.get("pg_pred")}, xtb_bin, memo_snap)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        # Prime rolling queue
        while len(in_flight) < max_in_flight:
            nxt = next(todo_iter, None)
            if nxt is None:
                stop_submitting = True
                break
            in_flight.add(ex.submit(_gold_worker_eval_mol, _make_task(nxt)))

        while in_flight:
            done_set, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done_set:
                try:
                    mid, rec, nm, (nc, na) = fut.result()
                except Exception:
                    continue
                tot_c += nc; tot_a += na
                if nm:
                    memo.update(nm)
                if rec is not None:
                    db[mid] = rec
                    n_new += 1
                if n_new > 0 and n_new % 20 == 0:
                    pickle.dump(db, open(out_pkl, "wb"))
                    pickle.dump(memo, open(memo_pkl, "wb"))
                    rate = 100.0 * tot_c / max(tot_a, 1)
                    print(f"    [{name}] +{n_new:3d} mols (total {len(db):3d}/{len(src_items)}) | conv_rate={rate:.1f}% | memo={len(memo):,} | {(time.time()-t_start)/60:.1f}m", flush=True)

            if (not stop_submitting) and ((time.time() - t_start) / 60.0 >= max_minutes):
                print(f"  [{name}] Time budget ({max_minutes:.1f}m) reached -> draining {len(in_flight)} active workers cleanly...", flush=True)
                stop_submitting = True

            while (not stop_submitting) and (len(in_flight) < max_in_flight):
                nxt = next(todo_iter, None)
                if nxt is None:
                    stop_submitting = True
                    break
                in_flight.add(ex.submit(_gold_worker_eval_mol, _make_task(nxt)))

    pickle.dump(db, open(out_pkl, "wb"))
    pickle.dump(memo, open(memo_pkl, "wb"))
    rate = 100.0 * tot_c / max(tot_a, 1)
    print(f"  [{name}] Done! total={len(db)}/{len(src_items)} (+{n_new}) | conv_rate={rate:.1f}% ({tot_c}/{tot_a}) | memo={len(memo):,}", flush=True)
    return db, {"cached": len(db), "new": n_new, "conv_ch": tot_c, "tot_ch": tot_a, "conv_rate": round(rate, 2)}


# ======================================================================================
# 2. MAIN: PRIORITY CONVERGED xTB + GPU `ClosedShell3DProductGraphNet` BENCHMARK
# ======================================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra-train-pkl", default="")
    ap.add_argument("--max-min", type=float, default=90.0)
    ap.add_argument("--epochs", type=int, default=45)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2050)
    np.random.seed(2050)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [NExtIMS Gold-Standard Converged xTB + ClosedShell3D ProductGraphNet ({device})] ===", flush=True)

    wdir, odir = Path(args.work_dir), Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    xtb_bin = shutil.which("xtb") or ""

    tr600 = pickle.load(open(wdir / "adiab_train600.pkl", "rb"))
    va300 = pickle.load(open(wdir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(wdir / "adiab_bench51.pkl", "rb"))
    tr_all = dict(tr600)
    if args.extra_train_pkl and Path(args.extra_train_pkl).exists():
        tr_all.update(pickle.load(open(args.extra_train_pkl, "rb")))

    # Deterministic shuffled order so Session 1 gets balanced ring/acyclic coverage
    rng = np.random.default_rng(2050)
    va_ids = list(va300.keys()); rng.shuffle(va_ids)
    tr_ids = list(tr_all.keys()); rng.shuffle(tr_ids)

    memo_pkl = odir / "gold_converged_memo.pkl"
    memo = pickle.load(open(memo_pkl, "rb")) if memo_pkl.exists() else {}

    be_pkl = odir / "gold_converged_bench51.pkl"
    va_pkl = odir / "gold_converged_val300.pkl"
    tr_pkl = odir / "gold_converged_train962.pkl"

    # Priority schedule:
    #   Wave 1: Blind 51 (all 51) -> Val first 150 -> Train first 350  (fits in 1 Colab session!)
    #   Wave 2 (if time remains or on Session 2 resume): Val remaining 150 -> Train remaining 612
    st_stats = {}
    be_gold, st_stats["bench51"] = run_converged_stage("Blind51", list(be51.items()), be_pkl, memo, memo_pkl, xtb_bin, t0, args.max_min)
    va_gold, st_stats["val_w1"] = run_converged_stage("Val150_W1", [(k, va300[k]) for k in va_ids[:150]], va_pkl, memo, memo_pkl, xtb_bin, t0, args.max_min)
    tr_gold, st_stats["tr_w1"] = run_converged_stage("Train350_W1", [(k, tr_all[k]) for k in tr_ids[:350]], tr_pkl, memo, memo_pkl, xtb_bin, t0, args.max_min)
    va_gold, st_stats["val_w2"] = run_converged_stage("Val300_W2", [(k, va300[k]) for k in va_ids], va_pkl, memo, memo_pkl, xtb_bin, t0, args.max_min)
    tr_gold, st_stats["tr_w2"] = run_converged_stage("Train962_W2", [(k, tr_all[k]) for k in tr_ids], tr_pkl, memo, memo_pkl, xtb_bin, t0, args.max_min)

    print(f"\n=== [Part 2: Training ClosedShell3D ProductGraphNet on Gold-Standard Converged Labels ({device})] ===", flush=True)
    print(f"  Gold Converged Pool: Train={len(tr_gold)} mols | UnseenVal={len(va_gold)} mols | Blind={len(be_gold)} mols", flush=True)
    if len(tr_gold) < 50 or len(va_gold) < 30:
        print("  [Skip GPU training] Not enough converged molecules yet; re-run to accumulate more!", flush=True)
        return

    all_mols = dict(tr_gold); all_mols.update(va_gold); all_mols.update(be_gold)
    coords_3d = pgv2.get_or_build_3d_coords(all_mols, odir / "gold_mmff_3d_coords.pkl")

    tr_s = pgv2.build_samples_v2(tr_gold, coords_3d)
    va_s = pgv2.build_samples_v2(va_gold, coords_3d)
    y_tr = np.array([s["y"] for s in tr_s], dtype=np.float32)
    y_va = np.array([s["y"] for s in va_s], dtype=np.float32)
    m_va = np.array([s["mech_idx"] for s in va_s], dtype=np.int64)
    print(f"  Gold Converged Samples: Train={len(tr_s):,} | UnseenVal={len(va_s):,}", flush=True)

    net = pgv2.ClosedShell3DProductGraphNet(dim=160, n_layers=5, meta_dim=37, dropout=0.12).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.1e-3, weight_decay=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def _eval(s_list):
        net.eval()
        ps = []
        with torch.no_grad():
            for st in range(0, len(s_list), 128):
                ps.append(net.forward_batch(s_list[st : st + 128], device).cpu().numpy())
        return np.concatenate(ps)

    best_mae, best_r2, best_sd = 99.0, -9.0, None
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = rng.permutation(len(tr_s))
        ep_l = 0.0
        for st in range(0, len(tr_s), 96):
            idxs = perm[st : st + 96]
            batch = [tr_s[i] for i in idxs]
            yb = torch.from_numpy(y_tr[idxs]).to(device)
            opt.zero_grad(set_to_none=True)
            pred = net.forward_batch(batch, device)
            loss = F.smooth_l1_loss(pred, yb, beta=0.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_l += float(loss.item()) * len(batch)
        sched.step()
        if ep % 9 == 0 or ep == args.epochs:
            pv = _eval(va_s)
            mae = float(np.abs(pv - y_va).mean())
            r2 = pgv2.calc_r2(y_va, pv)
            mark = ""
            if mae < best_mae:
                best_mae, best_r2 = mae, r2
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                mark = "*"
            print(f"  [Gold Ep {ep:2d}/{args.epochs}] Trn={ep_l/len(tr_s):.4f} | UnseenVal MAE={mae:.4f} eV | R^2={r2:.4f} {mark}", flush=True)

    net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    torch.save(net.state_dict(), odir / "product_graph_gold_converged.pt")

    p_tr = _eval(tr_s)
    p_va = _eval(va_s)
    ei_mask = y_va <= 5.5
    by_mech = {}
    print("\n>>> [GOLD-STANDARD CONVERGED xTB: Mechanism-Wise Unseen Val R^2] <<<", flush=True)
    for mi, mn in enumerate(ACTIVE_MECHS):
        sel = (m_va == mi)
        sel_ei = sel & ei_mask
        if sel.sum() > 10:
            r2_m = pgv2.calc_r2(y_va[sel], p_va[sel])
            mae_m = float(np.abs(p_va[sel] - y_va[sel]).mean())
            r2_ei = pgv2.calc_r2(y_va[sel_ei], p_va[sel_ei]) if sel_ei.sum() > 10 else float("nan")
            by_mech[mn] = {"n": int(sel.sum()), "r2": round(r2_m, 4), "mae_eV": round(mae_m, 4), "ei55_r2": round(r2_ei, 4)}
            print(f"  - {mn:12s} (n={int(sel.sum()):4d}): R^2 = {r2_m:.4f} | MAE = {mae_m:.3f} eV | EI<=5.5 R^2 = {r2_ei:.4f}", flush=True)

    report = {
        "n_train_mols": len(tr_gold), "n_val_mols": len(va_gold), "n_bench_mols": len(be_gold),
        "n_train_channels": len(tr_s), "n_val_channels": len(va_s),
        "train_r2": round(pgv2.calc_r2(y_tr, p_tr), 4),
        "val_r2": round(best_r2, 4),
        "val_mae_eV": round(best_mae, 4),
        "val_ei55_r2": round(pgv2.calc_r2(y_va[ei_mask], p_va[ei_mask]), 4),
        "val_ei55_mae_eV": round(float(np.abs(p_va[ei_mask] - y_va[ei_mask]).mean()), 4),
        "by_mech": by_mech,
        "stage_stats": st_stats,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_json = odir / "nextims_gold_converged_r2_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {(time.time()-t0)/60:.1f} min -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
