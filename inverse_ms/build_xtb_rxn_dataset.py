r"""
Route B (Step 1): Build Real GFN2-xTB Fragmentation Reaction-Energy Dataset from NIST17 Train (0% Val/Test leak)
  Computes ACTUAL EI-MS reaction energies DeltaE_rxn (in eV) using native Windows GFN2-xTB 6.8.0:
    - Even-Electron (EE, ptype=0): M+. -> F+ (lowest-energy including universal SPD<=3 H-shift!) + R.
    - Odd-Electron  (OE, ptype=1): M+. -> [F+H]+. + [R-H] (1-H transfer neutral loss: ketene, olefin, H2O, etc.)
  Saves D:\NExtIMS_scale\exp_rxn_teacher\xtb_rxn_energy_dataset.npz aligned with cache_srmgt molecule indices!
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from eval_qet_xtb_top5 import (
    _build_frag_mols,
    _make_ee_cation_variants,
    _make_oe_neutral_loss_pair,
    _make_radical,
    xtb_energy_ev,
)


def _worker_mol_rxns(job: Tuple[int, str]) -> List[Tuple[int, int, int, int, int, float]]:
    """
    Compute up to 4 competing EE & OE GFN2-xTB reaction energies for one NIST17 Train molecule.
    Returns list of (mol_idx, frag_mask_u64, cut_u, cut_v, ptype_oe, delta_e_ev).
    """
    RDLogger.DisableLog("rdApp.*")
    mol_idx, smi = job
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 6 or mol.GetNumAtoms() > 30:
        return []
    e_mp = xtb_energy_ev(mol, chrg=1, uhf=1, timeout=20)
    if e_mp is None:
        return []

    acyclic = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if (not b.IsInRing()) and b.GetBondType() == Chem.BondType.SINGLE
    ]
    if not acyclic:
        return []

    # Deterministically pick up to 3 diverse acyclic bonds (preferring heteroatom-adjacent / central bonds)
    scored_b = []
    for u, v in acyclic:
        au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
        het = int(au.GetAtomicNum() != 6) + int(av.GetAtomicNum() != 6)
        scored_b.append((het, u, v))
    scored_b.sort(reverse=True)
    picked = [(u, v) for _, u, v in scored_b[:3]]

    results = []
    for u, v in picked:
        # Find exact atom-index mask of each fragment in the original molecule!
        rw = Chem.RWMol(mol)
        rw.RemoveBond(u, v)
        frags = Chem.GetMolFrags(rw, asMols=False)
        if len(frags) != 2:
            continue
        res = _build_frag_mols(mol, u, v)
        if res is None:
            continue
        (subA, endA), (subB, endB) = res
        maskA = 0
        for ai in frags[0]:
            maskA |= (1 << ai)
        maskB = 0
        for ai in frags[1]:
            maskB |= (1 << ai)

        # Evaluate larger side as ion (most informative in EI-MS)
        if len(frags[0]) >= len(frags[1]):
            s_ion, e_ion, m_ion, s_neut, e_neut = subA, endA, maskA, subB, endB
        else:
            s_ion, e_ion, m_ion, s_neut, e_neut = subB, endB, maskB, subA, endA

        # 1. EE cleavage: M+. -> F+ (best of direct & SPD<=3 H-shift!) + R.
        rad = _make_radical(s_neut, e_neut)
        if rad is not None:
            en = xtb_energy_ev(rad, chrg=0, uhf=1, timeout=15)
            if en is not None:
                best_ei = None
                for cat in _make_ee_cation_variants(s_ion, e_ion)[:2]:
                    ei = xtb_energy_ev(cat, chrg=1, uhf=0, timeout=15)
                    if ei is not None and (best_ei is None or ei < best_ei):
                        best_ei = ei
                if best_ei is not None:
                    de = best_ei + en - e_mp
                    if -1.0 <= de <= 10.0:
                        results.append((mol_idx, int(m_ion), int(u), int(v), 0, float(de)))

        # 2. OE 1-H transfer neutral loss: M+. -> [F+H]+. + [R-H]
        oe_pairs = _make_oe_neutral_loss_pair(s_ion, e_ion, s_neut, e_neut)
        if oe_pairs:
            best_oe = None
            for ion_oe, nl_mol in oe_pairs[:2]:
                ei = xtb_energy_ev(ion_oe, chrg=1, uhf=1, timeout=15)
                en = xtb_energy_ev(nl_mol, chrg=0, uhf=0, timeout=15)
                if ei is not None and en is not None:
                    de = ei + en - e_mp
                    if best_oe is None or de < best_oe:
                        best_oe = de
            if best_oe is not None and -1.0 <= best_oe <= 10.0:
                results.append((mol_idx, int(m_ion), int(u), int(v), 1, float(best_oe)))

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--n-mols", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-npz", type=str, default=r"D:\NExtIMS_scale\exp_rxn_teacher\xtb_rxn_energy_dataset.npz")
    args = parser.parse_args()

    t0 = time.time()
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)
    print(f"=== [Route B Step 1: Build GFN2-xTB Fragmentation Reaction Energy Dataset ({args.n_mols} Train mols)] ===", flush=True)

    import pandas as pd
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    mol_valid = np.load(root / "cache_srmgt" / "mol_valid.npy")
    node_ptr = np.load(root / "cache_srmgt" / "node_ptr.npy")

    n_atoms = np.diff(node_ptr)
    cand_idx = np.where((splits == "train") & (mol_valid > 0) & (n_atoms >= 8) & (n_atoms <= 28))[0]
    rng = np.random.default_rng(2026)
    chosen = np.sort(rng.choice(cand_idx, size=min(args.n_mols, len(cand_idx)), replace=False))
    smiles_col = meta["smiles"].values
    jobs = [(int(gi), str(smiles_col[gi])) for gi in chosen]

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, rows in enumerate(ex.map(_worker_mol_rxns, jobs, chunksize=4)):
            all_rows.extend(rows)
            if (i + 1) % 200 == 0 or (i + 1) == len(jobs):
                n_ee = sum(1 for r in all_rows if r[4] == 0)
                n_oe = sum(1 for r in all_rows if r[4] == 1)
                print(f"  Processed {i+1:4d}/{len(jobs)} mols ({time.time()-t0:.1f}s) | Reactions: {len(all_rows):,} (EE={n_ee:,}, OE={n_oe:,})", flush=True)

    mol_idx = np.array([r[0] for r in all_rows], dtype=np.int64)
    frag_mask = np.array([r[1] for r in all_rows], dtype=np.uint64)
    cut_u = np.array([r[2] for r in all_rows], dtype=np.uint8)
    cut_v = np.array([r[3] for r in all_rows], dtype=np.uint8)
    ptype_oe = np.array([r[4] for r in all_rows], dtype=np.uint8)
    delta_e = np.array([r[5] for r in all_rows], dtype=np.float32)

    np.savez_compressed(
        args.out_npz,
        mol_idx=mol_idx,
        frag_mask=frag_mask,
        cut_u=cut_u,
        cut_v=cut_v,
        ptype_oe=ptype_oe,
        delta_e=delta_e,
    )
    print(f"Saved {len(all_rows):,} real GFN2-xTB fragmentation reactions to {args.out_npz} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
