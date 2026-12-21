r"""
Fast Deterministic Heavy-Atom Mask Recovery for Existing 2,046 4-Step Quantum DAGs
  (1,995 zero-leak NIST17 train DAGs + 51 Phase B benchmark DAGs, ZERO xtb/GPU recompute!):

For every edge (parent -> child) in the DAG, recovers 3 exact binary masks over the parent molecule's
V heavy atoms:
  1. `ion_mask`  [V]: exact heavy atoms belonging to the charged daughter ion
  2. `neut_mask` [V]: exact heavy atoms belonging to the departing neutral fragment
  3. `cut_mask`  [V]: exact heavy atoms at the cleaved bond endpoints (and H-transfer donor/acceptor!)

Allows GraphDiffRRKM v4 to pool exact per-atom GNN embeddings h_v directly over:
  h_ion = mean/max(H[ion_mask]), h_neut = mean/max(H[neut_mask]), h_cut = mean(H[cut_mask])!
"""

import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

from qcxms2_gpu_v3_neb import build_parent_3d
from qcxms2_gpu_v31_neb import _extract_submol
from eval_phaseb_enriched_50mols import enumerate_phaseb_channels


def _heavy_mask_from_all_idxs(mol_h: Chem.Mol, all_idxs: List[int], h_to_orig_heavy: Dict[int, int], n_orig_heavy: int) -> np.ndarray:
    m = np.zeros(n_orig_heavy, dtype=np.float32)
    for idx in all_idxs:
        if idx in h_to_orig_heavy:
            m[h_to_orig_heavy[idx]] = 1.0
    return m


def _cut_mask_from_split(mol_h: Chem.Mol, fa: List[int], fb: List[int], h_trans: List[Tuple[int, int]], h_to_orig_heavy: Dict[int, int], n_orig_heavy: int) -> np.ndarray:
    """Identify the exact heavy atoms at the boundary (cleaved bond endpoints + H-transfer sites)."""
    m = np.zeros(n_orig_heavy, dtype=np.float32)
    fa_set, fb_set = set(fa), set(fb)
    for b in mol_h.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (u in fa_set and v in fb_set) or (v in fa_set and u in fb_set):
            if u in h_to_orig_heavy:
                m[h_to_orig_heavy[u]] = 1.0
            if v in h_to_orig_heavy:
                m[h_to_orig_heavy[v]] = 1.0
    for h_i, dst in h_trans:
        if dst in h_to_orig_heavy:
            m[h_to_orig_heavy[dst]] = 1.0
        for nb in mol_h.GetAtomWithIdx(h_i).GetNeighbors():
            if nb.GetIdx() in h_to_orig_heavy:
                m[h_to_orig_heavy[nb.GetIdx()]] = 1.0
    return m


def recover_masks_for_dag(dag: dict) -> Tuple[dict, int, int]:
    """
    Deterministically recover (ion_mask, neut_mask, cut_mask) over the V heavy atoms of the parent molecule
    for every edge in `dag`. Returns (edge_masks_by_nid, n_matched, n_total).
    """
    smi = dag["smi"]
    mol_no_h = Chem.MolFromSmiles(smi)
    if mol_no_h is None:
        return {}, 0, 0
    n_orig_heavy = mol_no_h.GetNumAtoms()

    mol_h, xyz_r, _, syms = build_parent_3d(smi)
    # In Chem.AddHs(mol_no_h), heavy atoms keep exact indices 0..n_orig_heavy-1!
    root_map = {i: i for i in range(n_orig_heavy)}

    nodes = dag["nodes"]
    edges = dag["edges"]
    node_state = {0: (mol_h, xyz_r, syms, root_map)}

    # Process nodes in topological order (decreasing mass)
    topo = sorted(edges.keys(), key=lambda nid: -nodes[nid]["mass"])
    masks_by_nid: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    n_matched = 0
    n_total = 0

    for nid in topo:
        elist = edges[nid]
        if not elist:
            continue
        p_depth = nodes[nid]["depth"]
        mc = 36 if p_depth == 0 else 18

        cand_lookup: Dict[Tuple[int, str], List[dict]] = {}
        cand_by_mass: Dict[int, List[dict]] = {}
        st = node_state.get(nid)
        if st is not None:
            p_mol, p_xyz, p_syms, p_map = st
            chans = enumerate_phaseb_channels(p_mol, p_xyz, p_syms, max_channels=mc)
            for c in chans:
                for side, fa, fb, ma in (("a", c["frag_a"], c["frag_b"], c["mass_a"]), ("b", c["frag_b"], c["frag_a"], c["mass_b"])):
                    rec = {"ion_idxs": fa, "neut_idxs": fb, "h_trans": c["h_trans"], "xp": c["xp"], "ctype": c["ctype"]}
                    cand_lookup.setdefault((ma, c["ctype"]), []).append(rec)
                    cand_by_mass.setdefault(ma, []).append(rec)

        out_masks = []
        p_full_mask = np.zeros(n_orig_heavy, dtype=np.float32)
        if st is not None:
            for orig_h in st[3].values():
                p_full_mask[orig_h] = 1.0
        else:
            p_full_mask[:] = 1.0

        for e in elist:
            n_total += 1
            dst_id = e["dst_id"]
            dst_m = nodes[dst_id]["mass"]
            ct = e["ctype"]

            hit = None
            if st is not None:
                lst = cand_lookup.get((dst_m, ct)) or cand_by_mass.get(dst_m)
                if lst:
                    hit = lst[0]

            if hit is not None:
                n_matched += 1
                p_mol, _, p_syms, p_map = st
                im = _heavy_mask_from_all_idxs(p_mol, hit["ion_idxs"], p_map, n_orig_heavy)
                nm = _heavy_mask_from_all_idxs(p_mol, hit["neut_idxs"], p_map, n_orig_heavy)
                cm = _cut_mask_from_split(p_mol, hit["ion_idxs"], hit["neut_idxs"], hit["h_trans"], p_map, n_orig_heavy)
                out_masks.append((im, nm, cm))

                # Propagate sub-molecule state to dst_id if dst_id is expanded later!
                if dst_id in edges and dst_id not in node_state and len(hit["ion_idxs"]) >= 6:
                    sub_m = _extract_submol(p_mol, hit["ion_idxs"], hit["h_trans"])
                    if sub_m is not None:
                        sub_map = {}
                        for new_i, old_i in enumerate(hit["ion_idxs"]):
                            if old_i in p_map:
                                sub_map[new_i] = p_map[old_i]
                        sub_xyz = hit["xp"][hit["ion_idxs"]]
                        sub_syms = [p_syms[i] for i in hit["ion_idxs"]]
                        node_state[dst_id] = (sub_m, sub_xyz, sub_syms, sub_map)
            else:
                # Fallback: parent full mask (e.g. MD-discovered edge)
                out_masks.append((p_full_mask.copy(), np.zeros(n_orig_heavy, dtype=np.float32), np.zeros(n_orig_heavy, dtype=np.float32)))

        masks_by_nid[nid] = out_masks
    return masks_by_nid, n_matched, n_total


def attach_masks_to_pkl(in_pkl: Path, out_pkl: Path):
    t0 = time.time()
    with open(in_pkl, "rb") as f:
        db = pickle.load(f)
    tot_m, tot_e = 0, 0
    for idx, (mid, dag) in enumerate(db.items(), 1):
        masks, nm, ne = recover_masks_for_dag(dag)
        dag["edge_masks"] = masks
        tot_m += nm
        tot_e += ne
        if idx % 200 == 0 or idx == len(db):
            print(f"  [{idx:4d}/{len(db)}] {in_pkl.name} | exact mask match = {tot_m}/{tot_e} ({100.0*tot_m/max(1,tot_e):.1f}%) in {time.time()-t0:.1f}s", flush=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(db, f)
    print(f"Saved enriched DAGs with exact atom masks to {out_pkl} in {time.time()-t0:.1f}s\n", flush=True)


if __name__ == "__main__":
    attach_masks_to_pkl(
        Path(r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags.pkl"),
        Path(r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags_masked.pkl"),
    )
    attach_masks_to_pkl(
        Path(r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags.pkl"),
        Path(r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags_masked.pkl"),
    )
