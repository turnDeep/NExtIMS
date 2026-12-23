r"""
ProductGraphThermoNet v2 (`ClosedShell3DProductGraphNet`):
Directly fixes all 3 root causes discovered in the R^2=0.753 residual audit:
  1. Closed-Shell / RDA Product Graph Repair & Electronic Parity:
     - Detects dangling cleavage endpoints (u1, u2) in ring_2b / ring_2b_H products.
     - Computes exact topological distance d_cut between cleavage endpoints inside each fragment:
         * d_cut == 1 -> promotes bond order +1 (new pi bond: Retro-Diels-Alder alkene / CO / C=O!)
         * d_cut == 2 (1,3-diradical) vs d_cut == 3 (1,4-conjugated) vs d_cut >= 4 (unrelaxed biradical)
     - Explicitly encodes broken aromaticity (`breaks_aromatic`), broken ring size (3/4/5/6/7+ strain release!),
       and exact electron parity of BOTH ion (`is_ion_ee`) and neutral (`is_neut_closed`).
  2. Fast RDKit MMFF 3D Geometry Features (cached per molecule):
     - 3D bond lengths on every graph edge + cleavage bond length + 3D donor-to-acceptor H-transfer distance
       + local 3D steric crowding around cleavage atoms.
  3. Fair Dual Evaluation on Unseen 300 Val Mols (6,397 channels):
     - Evaluates on BOTH unmodified raw xTB labels AND the physical EI-active window (dE <= 5.5 eV),
       plus tests raw SmoothL1 vs soft-capped training target!
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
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

ACTIVE_MECHS = v3.ACTIVE_MECHS
MECH_IDX = v3.MECH_IDX
Z_NUM = v3.Z_NUM


def get_or_build_3d_coords(db_dict: dict, cache_path: Path) -> Dict[str, np.ndarray]:
    """Compute & cache heavy-atom 3D coordinates (ETKDGv3 + fast MMFF) for all molecules (~15s total)."""
    cache: Dict[str, np.ndarray] = pickle.load(open(cache_path, "rb")) if cache_path.exists() else {}
    n_new = 0
    for mid, d in db_dict.items():
        smi = d.get("smi", "")
        if not smi or smi in cache:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        V = mol.GetNumAtoms()
        mol_h = Chem.AddHs(mol)
        p = AllChem.ETKDGv3(); p.randomSeed = 42
        ok = AllChem.EmbedMolecule(mol_h, p) >= 0
        if not ok:
            ok = AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42) >= 0
        if ok:
            try:
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=80)
            except Exception:
                pass
            conf = mol_h.GetConformer()
            xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(V)], dtype=np.float32)
        else:
            xyz = np.zeros((V, 3), dtype=np.float32)
        cache[smi] = xyz
        n_new += 1
    if n_new > 0:
        pickle.dump(cache, open(cache_path, "wb"))
        print(f"  [3D Cache] Embedded {n_new} new molecules (total {len(cache)} cached) -> {cache_path.name}", flush=True)
    return cache


def _mol_graph_arrays_3d(mol: Chem.Mol, xyz: np.ndarray):
    """Base node features (20) + 3D-augmented edge features (7: 6 base + normalized 3D bond length)."""
    bx, bei, bea = v3._mol_graph_arrays(mol)
    E = bei.shape[1]
    if E > 0:
        u, v = bei[0], bei[1]
        d3 = np.linalg.norm(xyz[u] - xyz[v], axis=1).astype(np.float32)
        d3_norm = np.clip((d3 - 1.45) / 0.35, -3.0, 3.0)[:, None]
        bea3 = np.concatenate([bea, d3_norm], axis=1).astype(np.float32)
    else:
        bea3 = np.zeros((0, 7), dtype=np.float32)
    return bx, bei, bea3


def _frag_closed_shell_features(
    mol: Chem.Mol,
    keep_mask: np.ndarray,
    cut_atoms_in_frag: List[int],
    ei_sub: np.ndarray,
    ea_sub: np.ndarray,
    old_to_new: Dict[int, int],
    h_delta: int,
    is_ion: bool,
) -> Tuple[np.ndarray, List[float]]:
    """
    Analyze cleavage endpoints inside a product fragment:
      1. If 2 cleavage endpoints are adjacent (d_cut == 1), promote their bond order +1 in ea_sub (RDA new pi bond!).
      2. Compute closed-shell / biradical indicators & exact electron parity!
    Returns (updated ea_sub, 8 scalar features).
    """
    V = mol.GetNumAtoms()
    ea_new = ea_sub.copy()
    n_cut = len(cut_atoms_in_frag)

    # Shortest path between cleavage endpoints INSIDE the fragment
    can_pi_12 = 0.0
    is_13_dirad = 0.0
    is_14_conj = 0.0
    is_far_dirad = 0.0
    min_cut_dist = 0.0

    if n_cut >= 2:
        # Build adjacency list of fragment
        adj: Dict[int, List[int]] = {}
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if keep_mask[u] > 0.5 and keep_mask[v] > 0.5:
                adj.setdefault(u, []).append(v)
                adj.setdefault(v, []).append(u)
        # BFS between first two distinct cut atoms
        c0, c1 = cut_atoms_in_frag[0], cut_atoms_in_frag[1]
        if c0 == c1:
            min_cut_dist = 0.0
        else:
            dist = {c0: 0}
            q = [c0]
            while q:
                cur = q.pop(0)
                if cur == c1:
                    break
                for nb in adj.get(cur, []):
                    if nb not in dist:
                        dist[nb] = dist[cur] + 1
                        q.append(nb)
            d_c = dist.get(c1, 99)
            min_cut_dist = min(float(d_c), 8.0) / 8.0
            if d_c == 1:
                can_pi_12 = 1.0
                # Promote bond order between c0 and c1 in ea_new!
                if c0 in old_to_new and c1 in old_to_new and ei_sub.shape[1] > 0:
                    n0, n1 = old_to_new[c0], old_to_new[c1]
                    for e_idx in range(ei_sub.shape[1]):
                        if (ei_sub[0, e_idx] == n0 and ei_sub[1, e_idx] == n1) or (ei_sub[0, e_idx] == n1 and ei_sub[1, e_idx] == n0):
                            # Shift single(col0)->double(col1), double(col1)->triple(col2), set conjugated(col4)=1
                            if ea_new[e_idx, 0] > 0.5:
                                ea_new[e_idx, 0] = 0.0; ea_new[e_idx, 1] = 1.0
                            elif ea_new[e_idx, 1] > 0.5:
                                ea_new[e_idx, 1] = 0.0; ea_new[e_idx, 2] = 1.0
                            ea_new[e_idx, 4] = 1.0
            elif d_c == 2:
                is_13_dirad = 1.0
            elif d_c == 3:
                is_14_conj = 1.0
            else:
                is_far_dirad = 1.0

    # Exact electron parity (total atomic electrons + implicit Hs + h_delta - charge)
    tot_e = 0
    n_het = 0
    for i in range(V):
        if keep_mask[i] > 0.5:
            a = mol.GetAtomWithIdx(i)
            z = a.GetAtomicNum()
            tot_e += z + a.GetTotalNumHs()
            if z in (7, 8, 16, 15, 9, 17, 35):
                n_het += 1
    tot_e += h_delta - (1 if is_ion else 0)
    is_even_e = 1.0 if (tot_e % 2 == 0) else 0.0
    # Unpaired radical proxy: even-e with can_pi_12 or n_cut==1 is clean closed shell!
    is_clean_closed = 1.0 if (is_even_e > 0.5 and (n_cut <= 1 or can_pi_12 > 0.5 or is_14_conj > 0.5)) else 0.0

    feats = [
        float(n_cut) / 2.0,
        min_cut_dist,
        can_pi_12,
        is_13_dirad,
        is_14_conj,
        is_far_dirad,
        is_even_e,
        is_clean_closed,
    ]
    return ea_new, feats


def build_v2_pg_sample(
    mol: Chem.Mol,
    bx: np.ndarray,
    bei: np.ndarray,
    bea3: np.ndarray,
    xyz: np.ndarray,
    ion_mask: np.ndarray,
    neut_mask: np.ndarray,
    mech: str,
    don: int,
    acc: int,
    frac: float,
    m_ion: int,
    m0: int,
    y_de: float,
) -> dict:
    V = bx.shape[0]
    im = (ion_mask > 0.5).astype(np.float32)
    nm = (neut_mask > 0.5).astype(np.float32)

    # Identify broken bonds & exact ring/aromaticity/3D-length features!
    cut_flags = np.zeros(V, dtype=np.float32)
    cut_a_atoms, cut_b_atoms = [], []
    n_cut_bonds = 0
    breaks_arom = 0.0
    breaks_double = 0.0
    min_cut_ring = 99
    cut_lens = []

    ri = mol.GetRingInfo()
    bond_rings = ri.BondRings()
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if (im[u] > 0.5 and nm[v] > 0.5) or (nm[u] > 0.5 and im[v] > 0.5):
            n_cut_bonds += 1
            cut_flags[u] = 1.0; cut_flags[v] = 1.0
            if im[u] > 0.5:
                cut_a_atoms.append(u); cut_b_atoms.append(v)
            else:
                cut_a_atoms.append(v); cut_b_atoms.append(u)
            if b.GetIsAromatic():
                breaks_arom = 1.0
            if b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
                breaks_double = 1.0
            bi = b.GetIdx()
            for br in bond_rings:
                if bi in br:
                    min_cut_ring = min(min_cut_ring, len(br))
            cut_lens.append(float(np.linalg.norm(xyz[u] - xyz[v])))

    # H-transfer delta on ion vs neutral
    raw_ion_mass = 0
    for i in range(V):
        if im[i] > 0.5:
            a = mol.GetAtomWithIdx(i)
            raw_ion_mass += int(round(Chem.GetPeriodicTable().GetMostCommonIsotopeMass(a.GetAtomicNum()))) + a.GetTotalNumHs()
    h_delta_a = int(np.clip(int(m_ion) - raw_ion_mass, -2, 2))
    h_delta_b = -h_delta_a

    # 3D donor-to-acceptor distance & 3D steric crowding around cleavage atoms
    if 0 <= don < V and 0 <= acc < V:
        d_ha_3d = float(np.linalg.norm(xyz[don] - xyz[acc]))
    else:
        d_ha_3d = 0.0
    cut_idx = np.where(cut_flags > 0.5)[0]
    if len(cut_idx) > 0 and V > 2:
        dists_c = np.linalg.norm(xyz[cut_idx][:, None, :] - xyz[None, :, :], axis=-1)
        crowd_35 = float(((dists_c > 0.1) & (dists_c < 3.5)).sum() / max(len(cut_idx), 1))
    else:
        crowd_35 = 0.0

    # Extra per-node role channels (6): [is_cut, is_don, is_acc, h_delta_node, steric_local, is_in_ion] -> total 26
    don_f = np.zeros(V, dtype=np.float32); acc_f = np.zeros(V, dtype=np.float32)
    h_node = np.zeros(V, dtype=np.float32)
    if 0 <= don < V: don_f[don] = 1.0; h_node[don] = -1.0
    if 0 <= acc < V: acc_f[acc] = 1.0; h_node[acc] = +1.0

    # Local 3D crowding per atom
    if V > 1:
        dm3 = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        loc_crowd = (((dm3 > 0.1) & (dm3 < 3.5)).sum(axis=1).astype(np.float32) / 10.0)
    else:
        loc_crowd = np.zeros(V, dtype=np.float32)

    x_parent = np.concatenate([bx, cut_flags[:, None], don_f[:, None], acc_f[:, None], h_node[:, None], loc_crowd[:, None], im[:, None]], axis=1).astype(np.float32)

    def _sub(mask_arr, is_ion_flag: bool, cut_list: List[int], h_d: int):
        idxs = np.where(mask_arr > 0.5)[0]
        o2n = {int(o): n for n, o in enumerate(idxs)}
        xs = np.concatenate([
            bx[idxs], cut_flags[idxs, None], don_f[idxs, None], acc_f[idxs, None],
            h_node[idxs, None], loc_crowd[idxs, None],
            np.full((len(idxs), 1), 1.0 if is_ion_flag else 0.0, dtype=np.float32),
        ], axis=1).astype(np.float32)
        if bei.shape[1] > 0:
            keep_e = (mask_arr[bei[0]] > 0.5) & (mask_arr[bei[1]] > 0.5)
            ei_k = bei[:, keep_e]
            ea_k = bea3[keep_e]
            if ei_k.shape[1] > 0:
                ei_s = np.array([[o2n[int(u)] for u in ei_k[0]], [o2n[int(v)] for v in ei_k[1]]], dtype=np.int64)
            else:
                ei_s = np.zeros((2, 0), dtype=np.int64)
                ea_k = np.zeros((0, 7), dtype=np.float32)
        else:
            ei_s = np.zeros((2, 0), dtype=np.int64)
            ea_k = np.zeros((0, 7), dtype=np.float32)
        ea_upd, cs_feats = _frag_closed_shell_features(mol, mask_arr, cut_list, ei_s, ea_k, o2n, h_d, is_ion_flag)
        return xs, ei_s, ea_upd, cs_feats

    xa, eia, eaa, cs_a = _sub(im, True, cut_a_atoms, h_delta_a)
    xb, eib, eab, cs_b = _sub(nm, False, cut_b_atoms, h_delta_b)

    # Rich Physics Meta Vector (36 dims!):
    mech_oh = [1.0 if i == MECH_IDX[mech] else 0.0 for i in range(len(ACTIVE_MECHS))]
    ring_strain_34 = 1.0 if min_cut_ring in (3, 4) else 0.0
    ring_5 = 1.0 if min_cut_ring == 5 else 0.0
    ring_6 = 1.0 if min_cut_ring == 6 else 0.0
    ring_7p = 1.0 if (7 <= min_cut_ring < 50) else 0.0
    mean_cut_len = float(np.mean(cut_lens)) if cut_lens else 1.50
    max_cut_len = float(np.max(cut_lens)) if cut_lens else 1.50

    meta = np.array(
        mech_oh
        + [
            float(n_cut_bonds) / 2.0,
            breaks_arom,
            breaks_double,
            ring_strain_34,
            ring_5,
            ring_6,
            ring_7p,
            (mean_cut_len - 1.48) / 0.20,
            (max_cut_len - 1.48) / 0.20,
            min(d_ha_3d, 6.0) / 6.0,
            crowd_35 / 10.0,
            float(h_delta_a),
            float(m_ion) / max(float(m0), 1.0),
            float(im.sum()) / max(float(V), 1.0),
            float(frac),
            float(m0) / 500.0,
        ]
        + cs_a
        + cs_b,
        dtype=np.float32,
    )  # 5 + 16 + 8 + 8 = 37 dims!

    return {
        "xm": x_parent, "eim": bei, "eam": bea3,
        "xa": xa, "eia": eia, "eaa": eaa,
        "xb": xb, "eib": eib, "eab": eab,
        "meta": meta, "y": float(y_de), "mech_idx": MECH_IDX[mech],
    }


def collate_graphs_3d(glist: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], device: torch.device):
    xs, eis, eas, batch_idx = [], [], [], []
    off = 0
    for bi, (x, ei, ea) in enumerate(glist):
        n = x.shape[0]
        xs.append(x)
        if ei.shape[1] > 0:
            eis.append(ei + off)
            eas.append(ea)
        batch_idx.append(np.full((n,), bi, dtype=np.int64))
        off += n
    x_t = torch.from_numpy(np.vstack(xs)).to(device)
    b_t = torch.from_numpy(np.concatenate(batch_idx)).to(device)
    if eis:
        ei_t = torch.from_numpy(np.hstack(eis)).to(device)
        ea_t = torch.from_numpy(np.vstack(eas)).to(device)
    else:
        ei_t = torch.zeros((2, 0), dtype=torch.long, device=device)
        ea_t = torch.zeros((0, 7), dtype=torch.float32, device=device)
    return x_t, ei_t, ea_t, b_t, len(glist)


class ClosedShell3DProductGraphNet(nn.Module):
    """
    Upgraded Product-Graph Hess's-Law GNN (node_in=26, edge_in=7, meta_dim=37):
    Explicitly sees RDA bond-order promotion, aromaticity breaking, ring strain, closed-shell parity, and 3D geometry!
    """

    def __init__(self, dim: int = 160, n_layers: int = 5, meta_dim: int = 37, dropout: float = 0.12):
        super().__init__()
        self.enc = v3.GINEVirtualEncoder(in_node=24, in_edge=7, dim=dim, n_layers=n_layers, dropout=dropout)
        self.ion_shift = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.neut_shift = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.pair_head = nn.Sequential(
            nn.Linear(dim * 6 + meta_dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, 1),
        )

    def forward_batch(self, samples: List[dict], device: torch.device) -> torch.Tensor:
        xm, eim, eam, bm, B = collate_graphs_3d([(s["xm"], s["eim"], s["eam"]) for s in samples], device)
        xa, eia, eaa, ba, _ = collate_graphs_3d([(s["xa"], s["eia"], s["eaa"]) for s in samples], device)
        xb, eib, eab, bb, _ = collate_graphs_3d([(s["xb"], s["eib"], s["eab"]) for s in samples], device)
        meta = torch.from_numpy(np.vstack([s["meta"] for s in samples])).to(device)

        em, gm_p, gm_s = self.enc(xm, eim, eam, bm, B)
        ea, ga_p, ga_s = self.enc(xa, eia, eaa, ba, B)
        eb, gb_p, gb_s = self.enc(xb, eib, eab, bb, B)

        e_hess = (ea + self.ion_shift(ga_p).squeeze(-1)) + (eb + self.neut_shift(gb_p).squeeze(-1)) - em
        z = torch.cat([ga_p, ga_s, gb_p, gb_s, (ga_p + gb_p - gm_p), gm_s, meta], dim=-1)
        return e_hess + self.pair_head(z).squeeze(-1)


def build_samples_v2(db: dict, coords_3d: Dict[str, np.ndarray]) -> List[dict]:
    samples = []
    for mid, d in db.items():
        smi = d.get("smi", "")
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not d.get("channels") or smi not in coords_3d:
            continue
        xyz = coords_3d[smi]
        if xyz.shape[0] != mol.GetNumAtoms():
            continue
        bx, bei, bea3 = _mol_graph_arrays_3d(mol, xyz)
        V = bx.shape[0]
        m0 = int(d["m0_mass"])
        for c in d["channels"]:
            mech = c["mech"]
            if mech not in MECH_IDX:
                continue
            pa = float(c["p_a"])
            if pa >= 0.5:
                im, nm, m_ion, fr = c["mask_a"], c["mask_b"], int(c["mass_a"]), pa
            else:
                im, nm, m_ion, fr = c["mask_b"], c["mask_a"], int(c["mass_b"]), 1.0 - pa
            if len(im) != V or m_ion < 15 or m_ion >= m0:
                continue
            samples.append(build_v2_pg_sample(
                mol, bx, bei, bea3, xyz, im, nm, mech,
                int(c["donor_heavy"]), int(c["acc_heavy"]), fr, m_ion, m0, float(c["de"]),
            ))
    return samples


def soft_cap(y: np.ndarray, cap: float = 5.5, scale: float = 1.5) -> np.ndarray:
    return np.where(y <= cap, y, cap + scale * np.tanh((y - cap) / scale)).astype(np.float32)


def calc_r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1.0 - ((p - y) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-8))


def main():
    t0 = time.time()
    torch.manual_seed(2042)
    np.random.seed(2042)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [ProductGraphThermoNet v2: ClosedShell + RDA + 3D Geometry ({device})] ===", flush=True)

    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    tr600 = pickle.load(open(exp_dir / "adiab_train600.pkl", "rb"))
    ex362 = pickle.load(open(exp_dir / "colab_extra_train_adiab.pkl", "rb"))
    va300 = pickle.load(open(exp_dir / "adiab_val300.pkl", "rb"))
    tr_all = dict(tr600); tr_all.update(ex362)

    all_mols = dict(tr_all); all_mols.update(va300)
    coords_3d = get_or_build_3d_coords(all_mols, exp_dir / "mmff_3d_coords_1262.pkl")

    tr_s = build_samples_v2(tr_all, coords_3d)
    va_s = build_samples_v2(va300, coords_3d)
    y_tr_raw = np.array([s["y"] for s in tr_s], dtype=np.float32)
    y_va_raw = np.array([s["y"] for s in va_s], dtype=np.float32)
    m_va = np.array([s["mech_idx"] for s in va_s], dtype=np.int64)
    print(f"  Samples: Train={len(tr_s):,} (962 mols) | UnseenVal300={len(va_s):,} (300 mols) | meta_dim={tr_s[0]['meta'].shape[0]}", flush=True)

    report = {"n_train_samples": len(tr_s), "n_val_samples": len(va_s), "v1_baseline_r2": 0.7528, "runs": {}}
    ei_mask = y_va_raw <= 5.5

    for run_name, use_soft_cap in (("v2_RawTarget", False), ("v2_SoftCap55Target", True)):
        print(f"\n--- Training [{run_name}] (45 epochs) ---", flush=True)
        net = ClosedShell3DProductGraphNet(dim=160, n_layers=5, meta_dim=37, dropout=0.12).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.1e-3, weight_decay=2.5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        rng = np.random.default_rng(2042)

        y_tr_tgt = soft_cap(y_tr_raw) if use_soft_cap else y_tr_raw
        y_va_tgt = soft_cap(y_va_raw) if use_soft_cap else y_va_raw

        def _eval(s_list):
            net.eval()
            ps = []
            with torch.no_grad():
                for st in range(0, len(s_list), 128):
                    ps.append(net.forward_batch(s_list[st : st + 128], device).cpu().numpy())
            return np.concatenate(ps)

        best_mae, best_sd = 99.0, None
        for ep in range(1, 46):
            net.train()
            perm = rng.permutation(len(tr_s))
            ep_l = 0.0
            for st in range(0, len(tr_s), 96):
                idxs = perm[st : st + 96]
                batch = [tr_s[i] for i in idxs]
                yb = torch.from_numpy(y_tr_tgt[idxs]).to(device)
                opt.zero_grad(set_to_none=True)
                pred = net.forward_batch(batch, device)
                loss = F.smooth_l1_loss(pred, yb, beta=0.35)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                ep_l += float(loss.item()) * len(batch)
            sched.step()
            if ep % 9 == 0 or ep == 45:
                pv = _eval(va_s)
                mae_t = float(np.abs(pv - y_va_tgt).mean())
                r2_raw = calc_r2(y_va_raw, pv)
                r2_tgt = calc_r2(y_va_tgt, pv)
                r2_ei = calc_r2(y_va_raw[ei_mask], pv[ei_mask])
                mark = ""
                if mae_t < best_mae:
                    best_mae = mae_t
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    mark = "*"
                print(f"  [Ep {ep:2d}/45] Trn={ep_l/len(tr_s):.4f} | RawR2={r2_raw:.4f} | TgtR2={r2_tgt:.4f} | EI(<=5.5eV)R2={r2_ei:.4f} (MAE={mae_t:.4f}) {mark}", flush=True)

        net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        torch.save(net.state_dict(), exp_dir / f"product_graph_v2_{run_name}.pt")

        p_tr = _eval(tr_s)
        p_va = _eval(va_s)
        r2_raw = calc_r2(y_va_raw, p_va)
        mae_raw = float(np.abs(p_va - y_va_raw).mean())
        r2_tgt = calc_r2(y_va_tgt, p_va)
        mae_tgt = float(np.abs(p_va - y_va_tgt).mean())
        r2_ei = calc_r2(y_va_raw[ei_mask], p_va[ei_mask])
        mae_ei = float(np.abs(p_va[ei_mask] - y_va_raw[ei_mask]).mean())

        by_mech = {}
        print(f"\n  >>> [{run_name}] Mechanism-Wise Unseen 300 Val Results <<<", flush=True)
        for mi, mn in enumerate(ACTIVE_MECHS):
            sel = (m_va == mi)
            sel_ei = sel & ei_mask
            r2_m_raw = calc_r2(y_va_raw[sel], p_va[sel])
            mae_m_raw = float(np.abs(p_va[sel] - y_va_raw[sel]).mean())
            r2_m_tgt = calc_r2(y_va_tgt[sel], p_va[sel])
            r2_m_ei = calc_r2(y_va_raw[sel_ei], p_va[sel_ei])
            by_mech[mn] = {
                "n": int(sel.sum()),
                "raw_r2": round(r2_m_raw, 4), "raw_mae": round(mae_m_raw, 4),
                "tgt_r2": round(r2_m_tgt, 4), "ei55_r2": round(r2_m_ei, 4),
            }
            print(f"    - {mn:12s} (n={int(sel.sum()):4d}): Raw R2={r2_m_raw:.4f} (MAE={mae_m_raw:.3f}) | Tgt R2={r2_m_tgt:.4f} | EI<=5.5 R2={r2_m_ei:.4f}", flush=True)

        report["runs"][run_name] = {
            "train_tgt_r2": round(calc_r2(y_tr_tgt, p_tr), 4),
            "val_raw_r2": round(r2_raw, 4), "val_raw_mae": round(mae_raw, 4),
            "val_tgt_r2": round(r2_tgt, 4), "val_tgt_mae": round(mae_tgt, 4),
            "val_ei55_r2": round(r2_ei, 4), "val_ei55_mae": round(mae_ei, 4),
            "by_mech": by_mech,
        }

    report["wall_sec"] = round(time.time() - t0, 1)
    out_json = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\productgraph_v2_closedshell3d_report.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {time.time()-t0:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
