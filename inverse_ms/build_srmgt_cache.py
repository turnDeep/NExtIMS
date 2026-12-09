"""
Zero-Build Step 1: Precompute compact, pure-NumPy Molecular Graph + Cleavage Subgraph Cache
for SR-MGT (Subgraph-Routed Molecular Graph Transformer) on D:/NExtIMS_scale/cache_srmgt/.

For every molecule (N=256,036) in cache_full/meta.parquet:
  - Compact padded/flat heavy-atom features (max 64 heavy atoms):
      * atom_feat: 14 dims (atomic_num_idx, degree, formal_charge, total_H, hybridization,
        is_aromatic, is_in_ring, ring_size_min, mass_int, electronegativity_q, valence, radical_e, is_hetero, ch_group)
      * atom_iso_idx: element isotope group (0=other, 1=C, 2=Cl, 3=Br, 4=S, 5=Si)
      * adj_bond_type: bond order & ring/conj code between (u, v) + shortest-path distance matrix (dist_mat)
  - Candidate Cleavage Subgraphs (up to K=48 per molecule):
      * All 1-bond acyclic cleavages (splitting G into S_k and complement)
      * Ring 2-bond cleavages (pairs of bonds in the same ring that disconnect G into 2 components)
      * Stored compactly as:
          - frag_mask_u64 (uint64 bitmask of atoms in S_k; complement is ~mask & valid_mask)
          - frag_mass_u16 (exact integer monoisotopic mass of S_k)
          - comp_mass_u16 (exact integer monoisotopic mass of complement)
          - cut_meta_u8   (cut_u, cut_v, cut_type[0=acyclic, 1=ring], bond_order)
  - Exact Molecular Formula Heavy/H Counts & Integer Monoisotopic Mass M0.

Zero PyTorch objects in multiprocessing workers (prevents Windows pipe deadlocks).
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from meta_io import load_meta

RDLogger.DisableLog("rdApp.*")

MAX_ATOMS = 64
MAX_FRAGS = 48

ATOM_NUMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 14, 5]  # C,N,O,F,P,S,Cl,Br,I,Si,B
ATOM_TO_IDX = {z: i for i, z in enumerate(ATOM_NUMS)}
# Integer monoisotopic masses of common elements (Da)
MONO_MASS = {
    1: 1, 5: 11, 6: 12, 7: 14, 8: 16, 9: 19,
    14: 28, 15: 31, 16: 32, 17: 35, 35: 79, 53: 127,
}
# Pauling electronegativity * 10 (uint8)
ELECTRONEG = {
    1: 22, 5: 20, 6: 25, 7: 30, 8: 34, 9: 40,
    14: 19, 15: 22, 16: 26, 17: 32, 35: 30, 53: 27,
}
ISO_MAP = {6: 1, 17: 2, 35: 3, 16: 4, 14: 5}


def _bond_code(bond) -> int:
    bt = bond.GetBondType()
    if bt == Chem.BondType.SINGLE:
        c = 1
    elif bt == Chem.BondType.DOUBLE:
        c = 2
    elif bt == Chem.BondType.TRIPLE:
        c = 3
    elif bt == Chem.BondType.AROMATIC:
        c = 4
    else:
        c = 1
    if bond.IsInRing():
        c += 4  # 5..8 = in-ring
    return c


def _bfs_component(adj: List[List[int]], start: int, blocked_edges: set, n_atoms: int) -> int:
    """Return uint64 bitmask of connected component containing `start` without `blocked_edges`."""
    visited = 1 << start
    stack = [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if (visited >> v) & 1:
                continue
            e = (u, v) if u < v else (v, u)
            if e in blocked_edges:
                continue
            visited |= (1 << v)
            stack.append(v)
    return visited


def _process_chunk(args: Tuple[int, np.ndarray, List[str]]):
    chunk_id, indices, smiles_list = args
    n_mols = len(indices)

    # Flat CSR outputs for nodes, edges, and cleavage fragments
    node_ptr = np.zeros(n_mols + 1, dtype=np.int64)
    edge_ptr = np.zeros(n_mols + 1, dtype=np.int64)
    frag_ptr = np.zeros(n_mols + 1, dtype=np.int64)

    mol_m0 = np.zeros(n_mols, dtype=np.int32)
    mol_valid = np.zeros(n_mols, dtype=np.uint8)
    mol_formula = np.zeros((n_mols, 12), dtype=np.uint8)  # C,H,N,O,F,P,S,Cl,Br,I,Si,B

    nodes_list = []
    edges_u_list = []
    edges_v_list = []
    edges_c_list = []
    frag_mask_list = []
    frag_mass_list = []
    comp_mass_list = []
    frag_meta_list = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            node_ptr[i + 1] = node_ptr[i]
            edge_ptr[i + 1] = edge_ptr[i]
            frag_ptr[i + 1] = frag_ptr[i]
            continue

        n_atoms = mol.GetNumAtoms()
        if n_atoms == 0 or n_atoms > MAX_ATOMS:
            node_ptr[i + 1] = node_ptr[i]
            edge_ptr[i + 1] = edge_ptr[i]
            frag_ptr[i + 1] = frag_ptr[i]
            continue

        ri = mol.GetRingInfo()
        atom_rings = ri.AtomRings()
        min_ring_sz = [0] * n_atoms
        for ring in atom_rings:
            rsz = len(ring)
            for aidx in ring:
                if min_ring_sz[aidx] == 0 or rsz < min_ring_sz[aidx]:
                    min_ring_sz[aidx] = min(rsz, 15)

        nf = np.zeros((n_atoms, 14), dtype=np.uint8)
        atom_mass_with_h = np.zeros(n_atoms, dtype=np.int32)
        f_counts = np.zeros(12, dtype=np.int32)
        total_m0 = 0

        for a_idx in range(n_atoms):
            a = mol.GetAtomWithIdx(a_idx)
            z = a.GetAtomicNum()
            z_idx = ATOM_TO_IDX.get(z, 11)
            deg = min(a.GetDegree(), 7)
            fc = int(np.clip(a.GetFormalCharge() + 2, 0, 4))
            th = min(a.GetTotalNumHs(), 4)
            hyb = int(a.GetHybridization())
            hyb = min(hyb, 7)
            arom = 1 if a.GetIsAromatic() else 0
            in_ring = 1 if a.IsInRing() else 0
            rsz = min_ring_sz[a_idx]
            base_m = MONO_MASS.get(z, int(round(a.GetMass())))
            am_h = base_m + th
            atom_mass_with_h[a_idx] = am_h
            total_m0 += am_h
            en = ELECTRONEG.get(z, 22)
            val = min(a.GetTotalValence(), 7)
            rad = min(a.GetNumRadicalElectrons(), 3)
            iso_g = ISO_MAP.get(z, 0)

            nf[a_idx, 0] = z_idx
            nf[a_idx, 1] = deg
            nf[a_idx, 2] = fc
            nf[a_idx, 3] = th
            nf[a_idx, 4] = hyb
            nf[a_idx, 5] = arom
            nf[a_idx, 6] = in_ring
            nf[a_idx, 7] = rsz
            nf[a_idx, 8] = min(am_h, 255)
            nf[a_idx, 9] = en
            nf[a_idx, 10] = val
            nf[a_idx, 11] = rad
            nf[a_idx, 12] = 0 if z == 6 else 1
            nf[a_idx, 13] = iso_g

            # Formula counts: C,H,N,O,F,P,S,Cl,Br,I,Si,B
            if z == 6: f_counts[0] += 1
            elif z == 7: f_counts[2] += 1
            elif z == 8: f_counts[3] += 1
            elif z == 9: f_counts[4] += 1
            elif z == 15: f_counts[5] += 1
            elif z == 16: f_counts[6] += 1
            elif z == 17: f_counts[7] += 1
            elif z == 35: f_counts[8] += 1
            elif z == 53: f_counts[9] += 1
            elif z == 14: f_counts[10] += 1
            elif z == 5: f_counts[11] += 1
            f_counts[1] += th

        mol_m0[i] = total_m0
        mol_valid[i] = 1
        mol_formula[i] = np.clip(f_counts, 0, 255).astype(np.uint8)
        nodes_list.append(nf)
        node_ptr[i + 1] = node_ptr[i] + n_atoms

        # Build adjacency + edges
        adj: List[List[int]] = [[] for _ in range(n_atoms)]
        eu, ev, ec = [], [], []
        acyclic_bonds = []
        bond_order_map: Dict[Tuple[int, int], int] = {}

        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            code = _bond_code(b)
            adj[u].append(v)
            adj[v].append(u)
            eu.extend([u, v])
            ev.extend([v, u])
            ec.extend([code, code])
            key = (u, v) if u < v else (v, u)
            bond_order_map[key] = code
            if not b.IsInRing():
                acyclic_bonds.append((u, v, code))

        if eu:
            edges_u_list.append(np.asarray(eu, dtype=np.uint8))
            edges_v_list.append(np.asarray(ev, dtype=np.uint8))
            edges_c_list.append(np.asarray(ec, dtype=np.uint8))
        edge_ptr[i + 1] = edge_ptr[i] + len(eu)

        # Enumerate cleavage subgraphs:
        # 1) All 1-bond acyclic cleavages
        full_mask = (1 << n_atoms) - 1
        seen_masks = set()
        f_masks, f_m1, f_m2, f_meta = [], [], [], []

        def _add_cut(mask: int, u: int, v: int, ctype: int, bcode: int):
            if mask == 0 or mask == full_mask:
                return
            comp = full_mask ^ mask
            canon = mask if mask < comp else comp
            if canon in seen_masks:
                return
            seen_masks.add(canon)
            # Compute exact integer mass of mask
            m_sum = 0
            tmp = mask
            while tmp:
                lsb = tmp & -tmp
                idx_a = lsb.bit_length() - 1
                m_sum += int(atom_mass_with_h[idx_a])
                tmp ^= lsb
            c_sum = total_m0 - m_sum
            if m_sum < 12 or c_sum < 12:
                return
            f_masks.append(mask)
            f_m1.append(min(m_sum, 65535))
            f_m2.append(min(c_sum, 65535))
            f_meta.append((u, v, ctype, bcode))

        for u, v, bcode in acyclic_bonds:
            if len(f_masks) >= MAX_FRAGS:
                break
            e = (u, v) if u < v else (v, u)
            mask = _bfs_component(adj, u, {e}, n_atoms)
            _add_cut(mask, u, v, 0, bcode)

        # 2) Same-ring 2-bond cleavages (retro-Diels-Alder / ring openings)
        if len(f_masks) < MAX_FRAGS:
            bond_rings = ri.BondRings()
            for br in bond_rings:
                if len(f_masks) >= MAX_FRAGS:
                    break
                if len(br) > 8:
                    continue
                rbonds = []
                for bidx in br:
                    b = mol.GetBondWithIdx(bidx)
                    u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                    rbonds.append(((u, v) if u < v else (v, u), _bond_code(b)))
                nb = len(rbonds)
                for a_i in range(nb):
                    if len(f_masks) >= MAX_FRAGS:
                        break
                    for b_i in range(a_i + 1, nb):
                        if len(f_masks) >= MAX_FRAGS:
                            break
                        e1, bc1 = rbonds[a_i]
                        e2, _bc2 = rbonds[b_i]
                        mask = _bfs_component(adj, e1[0], {e1, e2}, n_atoms)
                        if mask != full_mask:
                            _add_cut(mask, e1[0], e2[0], 1, bc1)

        if f_masks:
            frag_mask_list.append(np.asarray(f_masks, dtype=np.uint64))
            frag_mass_list.append(np.asarray(f_m1, dtype=np.uint16))
            comp_mass_list.append(np.asarray(f_m2, dtype=np.uint16))
            frag_meta_list.append(np.asarray(f_meta, dtype=np.uint8))
        frag_ptr[i + 1] = frag_ptr[i] + len(f_masks)

    return (
        chunk_id,
        mol_m0,
        mol_valid,
        mol_formula,
        node_ptr,
        np.vstack(nodes_list) if nodes_list else np.zeros((0, 14), dtype=np.uint8),
        edge_ptr,
        np.concatenate(edges_u_list) if edges_u_list else np.zeros(0, dtype=np.uint8),
        np.concatenate(edges_v_list) if edges_v_list else np.zeros(0, dtype=np.uint8),
        np.concatenate(edges_c_list) if edges_c_list else np.zeros(0, dtype=np.uint8),
        frag_ptr,
        np.concatenate(frag_mask_list) if frag_mask_list else np.zeros(0, dtype=np.uint64),
        np.concatenate(frag_mass_list) if frag_mass_list else np.zeros(0, dtype=np.uint16),
        np.concatenate(comp_mass_list) if comp_mass_list else np.zeros(0, dtype=np.uint16),
        np.vstack(frag_meta_list) if frag_meta_list else np.zeros((0, 4), dtype=np.uint8),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=str, default=r"D:\NExtIMS_scale", help="Root dir containing cache_full/")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(args.cache_root)
    out_dir = root / "cache_srmgt"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_meta(root / "cache_full")
    smiles = meta["smiles"].astype(str).tolist()
    n_total = len(smiles)
    n_workers = args.workers
    chunk_size = 8000

    tasks = []
    for cid, s in enumerate(range(0, n_total, chunk_size)):
        e = min(n_total, s + chunk_size)
        tasks.append((cid, np.arange(s, e, dtype=np.int64), smiles[s:e]))

    print(f"=== Building SR-MGT Graph & Cleavage Cache for {n_total:,} molecules ({len(tasks)} chunks, {n_workers} workers) ===")
    results = [None] * len(tasks)
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_process_chunk, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results[res[0]] = res
            done += 1
            if done % 8 == 0 or done == len(tasks):
                print(f"  Completed {done}/{len(tasks)} chunks ({time.time() - t0:.1f}s)")

    # Stitch chunks cleanly
    mol_m0 = np.concatenate([r[1] for r in results])
    mol_valid = np.concatenate([r[2] for r in results])
    mol_formula = np.vstack([r[3] for r in results])

    node_ptr = np.zeros(n_total + 1, dtype=np.int64)
    edge_ptr = np.zeros(n_total + 1, dtype=np.int64)
    frag_ptr = np.zeros(n_total + 1, dtype=np.int64)
    pos = 0
    for r in results:
        ln = len(r[1])
        node_ptr[pos + 1 : pos + 1 + ln] = r[4][1:] + node_ptr[pos]
        edge_ptr[pos + 1 : pos + 1 + ln] = r[6][1:] + edge_ptr[pos]
        frag_ptr[pos + 1 : pos + 1 + ln] = r[10][1:] + frag_ptr[pos]
        pos += ln

    nodes = np.vstack([r[5] for r in results])
    edges_u = np.concatenate([r[7] for r in results])
    edges_v = np.concatenate([r[8] for r in results])
    edges_c = np.concatenate([r[9] for r in results])
    frag_mask = np.concatenate([r[11] for r in results])
    frag_mass = np.concatenate([r[12] for r in results])
    comp_mass = np.concatenate([r[13] for r in results])
    frag_meta = np.vstack([r[14] for r in results])

    np.save(out_dir / "mol_m0.npy", mol_m0)
    np.save(out_dir / "mol_valid.npy", mol_valid)
    np.save(out_dir / "mol_formula.npy", mol_formula)
    np.save(out_dir / "node_ptr.npy", node_ptr)
    np.save(out_dir / "nodes.npy", nodes)
    np.save(out_dir / "edge_ptr.npy", edge_ptr)
    np.save(out_dir / "edges_u.npy", edges_u)
    np.save(out_dir / "edges_v.npy", edges_v)
    np.save(out_dir / "edges_c.npy", edges_c)
    np.save(out_dir / "frag_ptr.npy", frag_ptr)
    np.save(out_dir / "frag_mask.npy", frag_mask)
    np.save(out_dir / "frag_mass.npy", frag_mass)
    np.save(out_dir / "comp_mass.npy", comp_mass)
    np.save(out_dir / "frag_meta.npy", frag_meta)

    avg_atoms = nodes.shape[0] / max(1, int(mol_valid.sum()))
    avg_frags = frag_mask.shape[0] / max(1, int(mol_valid.sum()))
    print(
        f"Done in {time.time() - t0:.1f}s! Valid={int(mol_valid.sum()):,}/{n_total:,} | "
        f"Avg atoms={avg_atoms:.1f} | Avg cleavage pairs={avg_frags:.1f} | Saved to {out_dir}"
    )


if __name__ == "__main__":
    main()
