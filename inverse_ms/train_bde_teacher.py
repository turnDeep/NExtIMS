"""
Lightweight Pure-PyTorch DFT BDE-Teacher GNN trained on NREL BDE-db2 (831,871 DFT bonds, 65,540 mols).
Uses the EXACT same 14-dim heavy-atom features & adj_code as SR-MGT (zero extra RDKit dependencies!):
  - Predicts heavy-heavy bond BDE (kcal/mol) for every bond (u, v)
  - Predicts weakest X-H bond BDE (kcal/mol) for every heavy atom u with H
  - Verifies delta9-THCO vs delta8-THCO bridgehead C-H & ester bond BDEs
  - Precomputes exact DFT-distilled (frag_cut_bde, atom_xh_bde) for ALL NIST17 molecules in cache_srmgt!
"""

import argparse
import csv
import gzip
import json
import math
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from train_rag_mol_editor import _featurize_mol_dual
from train_srmgt_forward import BatchedGraphTransformerLayer


def _extract_heavy_graph(smiles: str):
    """Byte-for-byte exact match with build_srmgt_cache.py & _featurize_mol_dual!"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    if n < 2 or n > 64:
        return None
    Z_MAP = {6: 0, 7: 1, 8: 2, 9: 3, 15: 4, 16: 5, 17: 6, 35: 7, 53: 8, 14: 9, 5: 10}
    MONO_MASS = {1: 1, 5: 11, 6: 12, 7: 14, 8: 16, 9: 19, 14: 28, 15: 31, 16: 32, 17: 35, 35: 79, 53: 127}
    ELECTRONEG = {1: 22, 5: 20, 6: 25, 7: 30, 8: 34, 9: 40, 14: 19, 15: 22, 16: 26, 17: 32, 35: 30, 53: 27}
    ISO_MAP = {6: 1, 17: 2, 35: 3, 16: 4, 14: 5}
    BOND_MAP = {
        Chem.rdchem.BondType.SINGLE: 1,
        Chem.rdchem.BondType.DOUBLE: 2,
        Chem.rdchem.BondType.TRIPLE: 3,
        Chem.rdchem.BondType.AROMATIC: 4,
    }
    ri = mol.GetRingInfo()
    min_ring_sz = [0] * n
    for ring in ri.AtomRings():
        rsz = len(ring)
        for aidx in ring:
            if min_ring_sz[aidx] == 0 or rsz < min_ring_sz[aidx]:
                min_ring_sz[aidx] = min(rsz, 15)

    atom_feat = np.zeros((n, 14), dtype=np.uint8)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        z_idx = Z_MAP.get(z, 11)
        deg = min(a.GetDegree(), 7)
        fc = int(np.clip(a.GetFormalCharge() + 2, 0, 4))
        nh = min(a.GetTotalNumHs(), 4)
        hyb = min(int(a.GetHybridization()), 7)
        aro = 1 if a.GetIsAromatic() else 0
        in_r = 1 if a.IsInRing() else 0
        min_r = min_ring_sz[i]
        am_h = min(MONO_MASS.get(z, int(round(a.GetMass()))) + nh, 255)
        en = ELECTRONEG.get(z, 22)
        val = min(a.GetTotalValence(), 7)
        rad = min(a.GetNumRadicalElectrons(), 3)
        is_het = 0 if z == 6 else 1
        iso_g = ISO_MAP.get(z, 0)
        atom_feat[i] = [z_idx, deg, fc, nh, hyb, aro, in_r, min_r, am_h, en, val, rad, is_het, iso_g]

    adj_code = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bc = BOND_MAP.get(b.GetBondType(), 1)
        if b.IsInRing():
            bc += 4
        adj_code[u, v] = bc
        adj_code[v, u] = bc
    return mol, atom_feat, adj_code


def build_bde_db2_cache(csv_gz: Path, cache_path: Path):
    if cache_path.exists():
        print(f"  Loading cached BDE-db2 tensors from {cache_path}...", flush=True)
        with np.load(cache_path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}

    print(f"  Parsing {csv_gz} (831k DFT bonds)...", flush=True)
    t0 = time.time()
    mol_groups: Dict[str, List[Tuple[int, float, str]]] = {}
    mol_split: Dict[str, str] = {}
    with gzip.open(csv_gz, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            smi = row["molecule"]
            bidx = int(row["bond_index"])
            bde = float(row["bde"])
            if not math.isfinite(bde) or bde < 10.0 or bde > 250.0:
                continue
            mol_groups.setdefault(smi, []).append((bidx, bde, row["bond_type"]))
            if smi not in mol_split:
                mol_split[smi] = row["set"]

    # Pack ragged arrays for instant loading & fast batching
    smiles_list = list(mol_groups.keys())
    af_list, ac_list, splits_list = [], [], []
    # Per molecule: bond targets (u, v, bde) and atom X-H min-BDE targets (u, min_bde)
    b_u, b_v, b_y, b_ptr = [], [], [], [0]
    h_u, h_y, h_ptr = [], [], [0]
    a_ptr = [0]

    for smi in smiles_list:
        res = _extract_heavy_graph(smi)
        if res is None:
            continue
        mol, af, ac = res
        n_heavy = mol.GetNumAtoms()
        mol_h = Chem.AddHs(mol)
        n_bonds_h = mol_h.GetNumBonds()

        heavy_b: Dict[Tuple[int, int], List[float]] = {}
        atom_h: Dict[int, List[float]] = {}
        for bidx, bde, _ in mol_groups[smi]:
            if bidx < 0 or bidx >= n_bonds_h:
                continue
            bond = mol_h.GetBondWithIdx(bidx)
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if u < n_heavy and v < n_heavy:
                key = (min(u, v), max(u, v))
                heavy_b.setdefault(key, []).append(bde)
            elif u < n_heavy and v >= n_heavy:
                atom_h.setdefault(u, []).append(bde)
            elif v < n_heavy and u >= n_heavy:
                atom_h.setdefault(v, []).append(bde)

        if not heavy_b and not atom_h:
            continue

        af_list.append(af)
        ac_list.append(ac.reshape(-1))
        a_ptr.append(a_ptr[-1] + n_heavy)
        splits_list.append(mol_split[smi])

        for (u, v), vals in heavy_b.items():
            b_u.append(u)
            b_v.append(v)
            b_y.append(float(np.mean(vals)))
        b_ptr.append(len(b_y))

        for u, vals in atom_h.items():
            h_u.append(u)
            h_y.append(float(np.min(vals)))  # Weakest X-H bond on heavy atom u!
        h_ptr.append(len(h_y))

    af_cat = np.vstack(af_list).astype(np.uint8)
    ac_cat = np.concatenate(ac_list).astype(np.uint8)
    ac_ptr = np.zeros(len(a_ptr), dtype=np.int64)
    for i in range(len(af_list)):
        n = a_ptr[i + 1] - a_ptr[i]
        ac_ptr[i + 1] = ac_ptr[i] + n * n

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        af=af_cat,
        a_ptr=np.asarray(a_ptr, dtype=np.int64),
        ac=ac_cat,
        ac_ptr=ac_ptr,
        splits=np.asarray(splits_list),
        b_u=np.asarray(b_u, dtype=np.uint8),
        b_v=np.asarray(b_v, dtype=np.uint8),
        b_y=np.asarray(b_y, dtype=np.float32),
        b_ptr=np.asarray(b_ptr, dtype=np.int64),
        h_u=np.asarray(h_u, dtype=np.uint8),
        h_y=np.asarray(h_y, dtype=np.float32),
        h_ptr=np.asarray(h_ptr, dtype=np.int64),
    )
    print(
        f"  Parsed {len(af_list):,} mols ({len(b_y):,} heavy-heavy bonds, {len(h_y):,} heavy-atom min X-H targets) in {time.time()-t0:.1f}s",
        flush=True,
    )
    with np.load(cache_path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


class BDETeacherGNN(nn.Module):
    """
    Lightweight padding-invariant Graphormer + Edge-MPNN BDE Teacher (~1.3M params).
    Takes SR-MGT's exact (atom_feat, adj_code, atom_mask) and predicts:
      - atom_xh_bde: (B, N) weakest X-H bond BDE (kcal/mol) on each heavy atom
      - bond_bde(u, v): symmetric heavy-heavy bond BDE (kcal/mol) for any pair (u, v)
    """

    def __init__(self, d_model: int = 128, n_layers: int = 4, dropout: float = 0.08):
        super().__init__()
        self.d_model = d_model
        self.z_emb = nn.Embedding(16, 32)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.cont_proj = nn.Linear(11, 32)
        self.atom_in = nn.Sequential(nn.Linear(96, d_model), nn.LayerNorm(d_model), nn.SiLU())

        self.bond_hist_proj = nn.Linear(9, d_model)
        self.mpnn_msg = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.mpnn_upd = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model), nn.SiLU())
            for _ in range(3)
        ])
        self.gt_layers = nn.ModuleList([
            BatchedGraphTransformerLayer(d_model, n_heads=4, dropout=dropout) for _ in range(n_layers)
        ])
        self.bond_code_emb = nn.Embedding(9, 16)

        # Heavy-heavy bond BDE head (symmetric in u, v: [h_u + h_v, |h_u - h_v|, h_global, bond_code])
        self.bond_head = nn.Sequential(
            nn.Linear(d_model * 3 + 16, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        # Weakest X-H bond BDE head per heavy atom ([h_u, h_global])
        self.xh_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def encode_atoms(self, atom_feat: torch.Tensor, adj_code: torch.Tensor, atom_mask: torch.Tensor):
        z_idx = atom_feat[..., 0].long().clamp(0, 15)
        hyb_idx = atom_feat[..., 4].long().clamp(0, 7)
        ring_idx = atom_feat[..., 7].long().clamp(0, 15)
        cont = torch.stack([
            atom_feat[..., 1].float() / 4.0,
            (atom_feat[..., 2].float() - 2.0),
            atom_feat[..., 3].float() / 4.0,
            atom_feat[..., 5].float(),
            atom_feat[..., 6].float(),
            atom_feat[..., 8].float() / 100.0,
            atom_feat[..., 9].float() / 40.0,
            atom_feat[..., 10].float() / 6.0,
            atom_feat[..., 11].float(),
            atom_feat[..., 12].float(),
            (atom_feat[..., 13].float() > 0).float(),
        ], dim=-1)
        h = self.atom_in(torch.cat([self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx), self.cont_proj(cont)], dim=-1))
        h = h * atom_mask.unsqueeze(-1).to(h.dtype)

        adj_bin = (adj_code > 0).to(h.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        # Padding-invariant bond histogram!
        bond_hist = F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(h.dtype)
        bond_hist = (bond_hist * atom_mask[:, None, :, None].to(h.dtype)).sum(dim=2)
        b_ctx = self.bond_hist_proj(bond_hist)
        for i in range(3):
            nbr = (torch.bmm(adj_bin, self.mpnn_msg[i](h)) + b_ctx) / deg
            h = (h + self.mpnn_upd[i](torch.cat([h, nbr], dim=-1))) * atom_mask.unsqueeze(-1).to(h.dtype)

        for layer in self.gt_layers:
            h = layer(h, adj_code, atom_mask)

        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        h_g = h.sum(dim=1) / denom
        return h, h_g

    def predict_xh(self, h: torch.Tensor, h_g: torch.Tensor) -> torch.Tensor:
        hg_exp = h_g.unsqueeze(1).expand(-1, h.size(1), -1)
        return 100.0 + 30.0 * self.xh_head(torch.cat([h, hg_exp], dim=-1)).squeeze(-1)

    def predict_bonds(self, h: torch.Tensor, h_g: torch.Tensor, adj_code: torch.Tensor, u_idx: torch.Tensor, v_idx: torch.Tensor) -> torch.Tensor:
        """u_idx, v_idx: (B, K) long -> returns (B, K) predicted BDE in kcal/mol."""
        B, K = u_idx.shape
        D = h.size(-1)
        hu = torch.gather(h, 1, u_idx.unsqueeze(-1).expand(-1, -1, D))
        hv = torch.gather(h, 1, v_idx.unsqueeze(-1).expand(-1, -1, D))
        # Gather bond code adj_code[b, u, v]
        b_idx = torch.arange(B, device=h.device).unsqueeze(1).expand(B, K)
        bc = adj_code[b_idx, u_idx, v_idx].long().clamp(0, 8)
        hg_exp = h_g.unsqueeze(1).expand(-1, K, -1)
        feat = torch.cat([hu + hv, torch.abs(hu - hv), hg_exp, self.bond_code_emb(bc)], dim=-1)
        return 90.0 + 30.0 * self.bond_head(feat).squeeze(-1)


def make_bde_batch(data, mol_ids: np.ndarray, device: torch.device):
    B = len(mol_ids)
    a_ptr, ac_ptr = data["a_ptr"], data["ac_ptr"]
    b_ptr, h_ptr = data["b_ptr"], data["h_ptr"]
    ns = a_ptr[mol_ids + 1] - a_ptr[mol_ids]
    N_max = int(ns.max())
    Kb_max = max(1, int((b_ptr[mol_ids + 1] - b_ptr[mol_ids]).max()))

    af = np.zeros((B, N_max, 14), dtype=np.uint8)
    ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
    am = np.zeros((B, N_max), dtype=np.bool_)

    bu = np.zeros((B, Kb_max), dtype=np.int64)
    bv = np.zeros((B, Kb_max), dtype=np.int64)
    by = np.zeros((B, Kb_max), dtype=np.float32)
    bm = np.zeros((B, Kb_max), dtype=np.bool_)

    hy = np.zeros((B, N_max), dtype=np.float32)
    hm = np.zeros((B, N_max), dtype=np.bool_)

    for bi, gi in enumerate(mol_ids):
        as0, as1 = int(a_ptr[gi]), int(a_ptr[gi + 1])
        n = as1 - as0
        af[bi, :n] = data["af"][as0:as1]
        ac[bi, :n, :n] = data["ac"][int(ac_ptr[gi]) : int(ac_ptr[gi + 1])].reshape(n, n)
        am[bi, :n] = True

        bs0, bs1 = int(b_ptr[gi]), int(b_ptr[gi + 1])
        kb = bs1 - bs0
        if kb > 0:
            bu[bi, :kb] = data["b_u"][bs0:bs1]
            bv[bi, :kb] = data["b_v"][bs0:bs1]
            by[bi, :kb] = data["b_y"][bs0:bs1]
            bm[bi, :kb] = True

        hs0, hs1 = int(h_ptr[gi]), int(h_ptr[gi + 1])
        if hs1 > hs0:
            us = data["h_u"][hs0:hs1]
            hy[bi, us] = data["h_y"][hs0:hs1]
            hm[bi, us] = True

    return (
        torch.from_numpy(af).to(device, non_blocking=True),
        torch.from_numpy(ac).long().to(device, non_blocking=True),
        torch.from_numpy(am).to(device, non_blocking=True),
        torch.from_numpy(bu).to(device, non_blocking=True),
        torch.from_numpy(bv).to(device, non_blocking=True),
        torch.from_numpy(by).to(device, non_blocking=True),
        torch.from_numpy(bm).to(device, non_blocking=True),
        torch.from_numpy(hy).to(device, non_blocking=True),
        torch.from_numpy(hm).to(device, non_blocking=True),
    )


@torch.no_grad()
def diagnose_delta9_vs_delta8(model: BDETeacherGNN, device: torch.device) -> dict:
    """Verify whether the DFT BDE-Teacher predicts the ~15 kcal/mol allylic+benzylic C-H drop on delta9-THCO!"""
    model.eval()
    cases = {
        "delta9_THCO": "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21",
        "delta8_THCO": "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21",
    }
    report = {}
    for name, smi in cases.items():
        f = _featurize_mol_dual(smi)
        af = torch.from_numpy(f[4]).unsqueeze(0).to(device)
        ac = torch.from_numpy(f[5]).long().unsqueeze(0).to(device)
        am = torch.ones((1, f[4].shape[0]), dtype=torch.bool, device=device)
        h, hg = model.encode_atoms(af, ac, am)
        xh = model.predict_xh(h, hg)[0].cpu().numpy()

        mol = Chem.MolFromSmiles(smi)
        # Find ester C(aryl)-O and O-C(=O) bonds + bridgehead C-H (allylic/benzylic)
        ester_bonds = {}
        weakest_ch = []
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() > 0:
                weakest_ch.append((float(xh[idx]), idx, a.IsInRing(), a.GetDegree(), [nb.GetSymbol() for nb in a.GetNeighbors()]))
        weakest_ch.sort()
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
            if {au.GetAtomicNum(), av.GetAtomicNum()} == {6, 8} and b.GetBondType() == Chem.rdchem.BondType.SINGLE:
                c_at = au if au.GetAtomicNum() == 6 else av
                o_at = av if au.GetAtomicNum() == 6 else au
                if not o_at.IsInRing():
                    bu_t = torch.tensor([[u]], dtype=torch.long, device=device)
                    bv_t = torch.tensor([[v]], dtype=torch.long, device=device)
                    bde_v = float(model.predict_bonds(h, hg, ac, bu_t, bv_t)[0, 0].item())
                    tag = "Ar-OAc (M-59 cut)" if c_at.GetIsAromatic() else "ArO-Ac (M-42 ketene side)"
                    ester_bonds[tag] = round(bde_v, 2)

        report[name] = {
            "weakest_3_CH_bde_kcal": [
                {"atom_idx": idx, "bde_kcal": round(val, 2), "in_ring": ir, "deg": deg, "nbrs": nbrs}
                for val, idx, ir, deg, nbrs in weakest_ch[:3]
            ],
            "ester_bonds_kcal": ester_bonds,
        }
    return report


@torch.no_grad()
def precompute_nist17_bde_cache(model: BDETeacherGNN, srmgt_dir: Path, device: torch.device, out_path: Path):
    """Precompute exact (frag_cut_bde, atom_xh_bde) aligned to cache_srmgt/nodes.npy & frag_meta.npy!"""
    model.eval()
    t0 = time.time()
    nodes = np.load(srmgt_dir / "nodes.npy", mmap_mode="r")
    node_ptr = np.load(srmgt_dir / "node_ptr.npy")
    edges_u = np.load(srmgt_dir / "edges_u.npy", mmap_mode="r")
    edges_v = np.load(srmgt_dir / "edges_v.npy", mmap_mode="r")
    edges_c = np.load(srmgt_dir / "edges_c.npy", mmap_mode="r")
    edge_ptr = np.load(srmgt_dir / "edge_ptr.npy")
    frag_meta = np.load(srmgt_dir / "frag_meta.npy", mmap_mode="r")
    frag_ptr = np.load(srmgt_dir / "frag_ptr.npy")
    mol_valid = np.load(srmgt_dir / "mol_valid.npy")

    valid_ids = np.where(mol_valid > 0)[0]
    all_atom_xh = np.full(len(nodes), 125.0, dtype=np.float16)
    all_frag_bde = np.full(len(frag_meta), 90.0, dtype=np.float16)

    bs = 256
    for st in range(0, len(valid_ids), bs):
        mids = valid_ids[st : st + bs]
        B = len(mids)
        ns = node_ptr[mids + 1] - node_ptr[mids]
        ks = frag_ptr[mids + 1] - frag_ptr[mids]
        N_max = int(ns.max())
        K_max = max(1, int(ks.max()))

        af = np.zeros((B, N_max, 14), dtype=np.uint8)
        ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        fu = np.zeros((B, K_max), dtype=np.int64)
        fv = np.zeros((B, K_max), dtype=np.int64)

        for bi, gi in enumerate(mids):
            a0, a1 = int(node_ptr[gi]), int(node_ptr[gi + 1])
            n = a1 - a0
            af[bi, :n] = nodes[a0:a1]
            am[bi, :n] = True
            e0, e1 = int(edge_ptr[gi]), int(edge_ptr[gi + 1])
            if e1 > e0:
                eu = edges_u[e0:e1]
                ev = edges_v[e0:e1]
                ec = edges_c[e0:e1]
                ac[bi, eu, ev] = ec
                ac[bi, ev, eu] = ec
            f0, f1 = int(frag_ptr[gi]), int(frag_ptr[gi + 1])
            k = f1 - f0
            if k > 0:
                fm = frag_meta[f0:f1]
                fu[bi, :k] = np.clip(fm[:, 0], 0, n - 1)
                fv[bi, :k] = np.clip(fm[:, 1], 0, n - 1)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            h, hg = model.encode_atoms(
                torch.from_numpy(af).to(device, non_blocking=True),
                torch.from_numpy(ac).long().to(device, non_blocking=True),
                torch.from_numpy(am).to(device, non_blocking=True),
            )
            xh = model.predict_xh(h, hg).float().cpu().numpy()
            fb = model.predict_bonds(
                h, hg,
                torch.from_numpy(ac).long().to(device, non_blocking=True),
                torch.from_numpy(fu).to(device, non_blocking=True),
                torch.from_numpy(fv).to(device, non_blocking=True),
            ).float().cpu().numpy()

        for bi, gi in enumerate(mids):
            a0, a1 = int(node_ptr[gi]), int(node_ptr[gi + 1])
            n = a1 - a0
            has_h = nodes[a0:a1, 3] > 0
            all_atom_xh[a0:a1] = np.where(has_h, xh[bi, :n], 125.0).astype(np.float16)
            f0, f1 = int(frag_ptr[gi]), int(frag_ptr[gi + 1])
            k = f1 - f0
            if k > 0:
                all_frag_bde[f0:f1] = fb[bi, :k].astype(np.float16)

    np.save(out_path / "atom_xh_bde_f16.npy", all_atom_xh)
    np.save(out_path / "frag_cut_bde_f16.npy", all_frag_bde)
    print(f"  Precomputed NIST17 BDE cache ({len(valid_ids):,} mols) to {out_path} in {time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bde-csv", type=str, default=r"D:\NExtIMS_scale\external_data\bde-db2.csv.gz")
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "bde_teacher_best.pt"

    print(f"=== [BDE-db2 PyTorch Teacher GNN] ({device}, {amp_dtype}) ===", flush=True)
    data = build_bde_db2_cache(Path(args.bde_csv), out_dir / "bde_db2_parsed.npz")
    splits = data["splits"]
    tr_idx = np.where(splits == "train")[0]
    va_idx = np.where(splits == "valid")[0]
    if len(va_idx) == 0:
        va_idx = np.where(splits != "train")[0]
    print(f"  BDE-db2 Train={len(tr_idx):,} mols | Val={len(va_idx):,} mols", flush=True)

    model = BDETeacherGNN(d_model=128, n_layers=4, dropout=0.06).to(device)
    print(f"  BDETeacherGNN params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, (len(tr_idx) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 5, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.default_rng(42)

    best_mae = 1e9
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(tr_idx)
        tr_loss = 0.0
        n_b = 0
        for st in range(0, len(perm), args.batch_size):
            mids = perm[st : st + args.batch_size]
            af, ac, am, bu, bv, by, bm, hy, hm = make_bde_batch(data, mids, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                h, hg = model.encode_atoms(af, ac, am)
                pb = model.predict_bonds(h, hg, ac, bu, bv)
                ph = model.predict_xh(h, hg)
                lb = F.smooth_l1_loss(pb[bm].float(), by[bm].float(), beta=2.0) if bm.any() else torch.tensor(0.0, device=device)
                lh = F.smooth_l1_loss(ph[hm].float(), hy[hm].float(), beta=2.0) if hm.any() else torch.tensor(0.0, device=device)
                loss = lb + lh
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            tr_loss += float(loss.item())
            n_b += 1

        # Validation MAE (kcal/mol)
        model.eval()
        b_abs, b_cnt, h_abs, h_cnt = 0.0, 0, 0.0, 0
        with torch.no_grad():
            for st in range(0, len(va_idx), args.batch_size):
                mids = va_idx[st : st + args.batch_size]
                af, ac, am, bu, bv, by, bm, hy, hm = make_bde_batch(data, mids, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    h, hg = model.encode_atoms(af, ac, am)
                    pb = model.predict_bonds(h, hg, ac, bu, bv).float()
                    ph = model.predict_xh(h, hg).float()
                if bm.any():
                    b_abs += float((pb[bm] - by[bm]).abs().sum().item())
                    b_cnt += int(bm.sum().item())
                if hm.any():
                    h_abs += float((ph[hm] - hy[hm]).abs().sum().item())
                    h_cnt += int(hm.sum().item())
        b_mae = b_abs / max(b_cnt, 1)
        h_mae = h_abs / max(h_cnt, 1)
        avg_mae = 0.5 * (b_mae + h_mae)
        mark = ""
        if avg_mae < best_mae:
            best_mae = avg_mae
            torch.save(model.state_dict(), best_ckpt)
            mark = "*"
        if ep in (1, 5, 10, 15, args.epochs) or mark:
            print(f"  BDE Ep {ep:2d}/{args.epochs} | tr_loss={tr_loss/max(n_b,1):.3f} | Val Heavy-Bond MAE={b_mae:.2f} kcal/mol | Val X-H MAE={h_mae:.2f} kcal/mol | {time.time()-t_ep:.1f}s {mark}", flush=True)

    # Load best & diagnose delta9-THCO vs delta8-THCO!
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    diag = diagnose_delta9_vs_delta8(model, device)
    print("\n=== [Delta9-THCO vs Delta8-THCO Predicted DFT BDEs] ===", flush=True)
    print(json.dumps(diag, indent=2), flush=True)

    # Precompute NIST17 full cache!
    srmgt_dir = Path(args.data_root) / "cache_srmgt"
    precompute_nist17_bde_cache(model, srmgt_dir, device, srmgt_dir)

    report = {
        "best_val_avg_mae_kcal": round(best_mae, 3),
        "elapsed_sec": round(time.time() - t0, 1),
        "delta9_vs_delta8_bde": diag,
    }
    with open(out_dir / "bde_teacher_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved BDE teacher report to {out_dir / 'bde_teacher_report.json'}", flush=True)


if __name__ == "__main__":
    main()
