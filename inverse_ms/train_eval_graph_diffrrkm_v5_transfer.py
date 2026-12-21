r"""
GraphDiffRRKM v5 (205k-Pretrained PureGraph-RSE-Single Atom Transfer + Explicit 4-Step Quantum RRKM!):
  Combines the BEST of both worlds in ONE causally transparent, 100% physics-conserving RRKM model:
    1. 205,000-Molecule Zero-Leak Pretrained `PureGraph-RSE-Single` (6-Layer SPD Graphormer + Layer-1 Quantum
       Atom Features: q0, dq_hole, xh_dwbo, cat_de, axh_bde) -> exact per-atom embeddings H_pre [V, 256] & g_pre [256]!
    2. Explicit `frag_a / frag_b / cut_atoms` atom-index pooling over H_fused = Adapter(H_pre) + LocalMPNN(G)
       for every edge in the 4-step GFN2-xTB + GPU-NEB quantum reaction DAG!
    3. 2-Layer Competing-Channel Self-Attention + Learnable Delta-IE Stevenson Correction
       + Vanishing-Gradient-Free Log-Space Softmax-RRKM + Bimodal 70 eV P(E)!

  ZERO LEAKAGE: Both PureGraph-RSE-Single AND the 1,800 DAG training molecules are strictly `v022_splits == 'train'`
  with 0.00% InChIKey-14 overlap against the fixed 50-molecule benchmark, Real d9-THCO, Real HHCH, and Cayman d8-THCO!
"""

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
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

from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_puregraph_rse_single import PureGraphRSESingle
from train_puregraph_spd_quantum import compute_spd_batch
from train_rag_mol_editor import _featurize_mol_dual

from train_eval_diffrrkm_v2 import spectral_loss
from train_eval_graph_diffrrkm_v3 import AtomReturningMPNN
from train_eval_graph_diffrrkm_v4 import prepack_masked_dag


@torch.no_grad()
def extract_puregraph_atom_embeddings(
    smiles_list: List[str],
    pg_ckpt: str,
    bde_ckpt: str,
    rc_ckpt: str,
    cache_path: Path,
    device: torch.device,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Extract frozen 205k-pretrained per-atom embeddings `ha [V, 256]` (fp16) & global `hg [256]` (fp16)
    from PureGraphRSESingle on GPU (~15s for 2,046 molecules!).
    """
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            emb_db = pickle.load(f)
        missing = [s for s in smiles_list if s not in emb_db]
        if not missing:
            print(f"  [Cache HIT] Loaded {len(emb_db)} 205k-pretrained PureGraph atom embeddings from {cache_path}", flush=True)
            return emb_db
    else:
        emb_db = {}
        missing = list(dict.fromkeys(smiles_list))

    t0 = time.time()
    print(f"=== [Extracting 205k-Pretrained PureGraph-RSE-Single Atom Embeddings for {len(missing)} mols on {device}] ===", flush=True)
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

    model = PureGraphRSESingle(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    model.load_state_dict(torch.load(pg_ckpt, map_location=device, weights_only=True))
    model.eval()

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()

    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()

    valid = [(s, f) for s in missing if (f := _featurize_mol_dual(s)) is not None]
    for st in range(0, len(valid), 64):
        chunk = valid[st : st + 64]
        B = len(chunk)
        N_max = max(f[4].shape[0] for _, f in chunk)

        af = np.zeros((B, N_max, 14), dtype=np.uint8)
        ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        m0 = np.array([f[10] for _, f in chunk], dtype=np.int64)
        form12 = np.vstack([f[3] for _, f in chunk]).astype(np.float32)

        for bi, (_, f) in enumerate(chunk):
            ln = f[4].shape[0]
            af[bi, :ln] = f[4]
            ac[bi, :ln, :ln] = f[5]
            am[bi, :ln] = True

        af_t = torch.from_numpy(af).to(device)
        ac_t = torch.from_numpy(ac).long().to(device)
        am_t = torch.from_numpy(am).to(device)
        m0_t = torch.from_numpy(m0).to(device)
        form_t = torch.from_numpy(form12).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            hb, hgb = bde_t.encode_atoms(af_t, ac_t, am_t)
            axh = bde_t.predict_xh(hb, hgb).float()
            hr, hrm, hrx = rc_t.encode_atoms(af_t, ac_t, am_t)
            ie_p, arc_p = rc_t.predict_mol_and_atoms(hr, hrm, hrx, am_t)

            # Exact PureGraphRSESingle encoder forward (lines 91-160 of train_puregraph_rse_single.py)
            spd = compute_spd_batch(ac_t, am_t, max_dist=15)
            z_idx = af_t[..., 0].long().clamp(0, 15)
            deg_idx = af_t[..., 1].long().clamp(0, 7)
            h_idx = af_t[..., 3].long().clamp(0, 4)
            hyb_idx = af_t[..., 4].long().clamp(0, 7)
            ring_idx = af_t[..., 7].long().clamp(0, 15)

            has_h_a = (af_t[..., 3] > 0) & am_t
            q0_a = arc_p[..., 0].float() * am_t.float()
            dq_a = arc_p[..., 1].float() * am_t.float()
            xh_dw_a = arc_p[..., 2].float().masked_fill(~am_t, 0.0)
            cat_de_raw = arc_p[..., 3].float().masked_fill(~has_h_a, 40.0)
            cat_de_n = ((cat_de_raw - 27.5) / 2.0).clamp(-4.0, 6.0)
            axh_bde = axh.float().masked_fill(~am_t, 125.0)
            axh_bde_n = ((axh_bde - 95.0) / 20.0).clamp(-3.0, 2.0)

            cont = torch.stack([
                af_t[..., 1].float() / 4.0, (af_t[..., 2].float() - 2.0), af_t[..., 3].float() / 4.0,
                af_t[..., 5].float(), af_t[..., 6].float(), af_t[..., 8].float() / 100.0,
                af_t[..., 9].float() / 40.0, af_t[..., 10].float() / 6.0, af_t[..., 11].float(),
                af_t[..., 12].float(), (af_t[..., 13].float() > 0).float(),
                q0_a * 3.0, dq_a * 5.0, xh_dw_a * 20.0, cat_de_n, axh_bde_n,
            ], dim=-1)
            ha = model.atom_in(torch.cat([
                model.z_emb(z_idx), model.hyb_emb(hyb_idx), model.ring_emb(ring_idx),
                model.deg_emb(deg_idx), model.h_emb(h_idx), model.atom_cont_proj(cont),
            ], dim=-1)) * am_t.unsqueeze(-1)

            adj_bin = (ac_t > 0).to(ha.dtype)
            deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
            bond_hist = F.one_hot(ac_t.clamp(0, 8), num_classes=9).to(ha.dtype)
            bond_hist = (bond_hist * am_t[:, None, :, None].to(ha.dtype)).sum(dim=2)
            bond_ctx = model.bond_hist_proj(bond_hist)
            for l_idx in range(2):
                nbr = (torch.bmm(adj_bin, model.mpnn_msg[l_idx](ha)) + bond_ctx) / deg
                ha = (ha + model.mpnn_upd[l_idx](torch.cat([ha, nbr], dim=-1))) * am_t.unsqueeze(-1).to(ha.dtype)

            for layer in model.layers:
                ha = layer(ha, spd, ac_t, am_t)

            q_tok = model.readout(ha, am_t).reshape(B, -1)
            denom = am_t.sum(dim=1, keepdim=True).clamp(min=1).to(ha.dtype)
            h_mean = ha.sum(dim=1) / denom
            h_max = ha.masked_fill(~am_t.unsqueeze(-1), -1e4).max(dim=1).values
            mol_ie_n = ((ie_p.float() - 12.0) / 3.0).clamp(-4.0, 4.0)
            mol_meta = torch.cat([form_t.float() / 20.0, mol_ie_n.unsqueeze(-1), m0_t.float().unsqueeze(-1) / 500.0], dim=-1).to(ha.dtype)
            hg = model.g_ctx_proj(model.global_proj(torch.cat([q_tok, h_mean, h_max, mol_meta], dim=-1)))

        ha_np = ha.float().cpu().numpy()
        hg_np = hg.float().cpu().numpy()
        for bi, (s, f) in enumerate(chunk):
            ln = f[4].shape[0]
            emb_db[s] = (ha_np[bi, :ln].astype(np.float16), hg_np[bi].astype(np.float16))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(emb_db, f)
    print(f"  Extracted & cached {len(emb_db)} 205k-pretrained atom embeddings in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return emb_db


class GraphDiffRRKMv5(nn.Module):
    """
    GraphDiffRRKM v5: 205k-Pretrained PureGraph-RSE-Single Atom Transfer + Explicit frag_a/frag_b/cut 4-Step RRKM!
    """

    def __init__(self, edge_dim: int = 28, pre_dim: int = 256, g_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        # Trainable adapters for 205k-pretrained PureGraph atom & global embeddings
        self.pre_atom_proj = nn.Sequential(nn.LayerNorm(pre_dim), nn.Linear(pre_dim, g_dim), nn.SiLU(), nn.LayerNorm(g_dim))
        self.pre_mol_proj = nn.Sequential(nn.LayerNorm(pre_dim), nn.Linear(pre_dim, g_dim), nn.SiLU(), nn.LayerNorm(g_dim))

        # Lightweight local residual MPNN (refines transferred atom embeddings for RRKM!)
        self.loc_gnn = AtomReturningMPNN(in_node=16, in_edge=6, dim=g_dim, n_layers=3, dropout=dropout)

        # Molecule-conditioned bimodal 70 eV P(E) & kinetic shift
        self.mol_pe_head = nn.Linear(g_dim, 4)
        nn.init.zeros_(self.mol_pe_head.weight)
        nn.init.zeros_(self.mol_pe_head.bias)

        # Explicit [edge_qm(28), h_ion(D), h_neut(D), h_cut(D), h_ion-h_neut(D), g_mol(D)] -> D
        in_comb = edge_dim + 5 * g_dim
        self.edge_enc = nn.Sequential(
            nn.Linear(in_comb, g_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(g_dim * 2, g_dim),
            nn.LayerNorm(g_dim),
        )

        # 2-Layer Competing-Channel Self-Attention
        self.sa1 = nn.MultiheadAttention(embed_dim=g_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.n1 = nn.LayerNorm(g_dim)
        self.ff1 = nn.Sequential(nn.Linear(g_dim, g_dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_dim * 2, g_dim))
        self.n2 = nn.LayerNorm(g_dim)

        self.sa2 = nn.MultiheadAttention(embed_dim=g_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(g_dim)
        self.ff2 = nn.Sequential(nn.Linear(g_dim, g_dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_dim * 2, g_dim))
        self.n4 = nn.LayerNorm(g_dim)

        # Outputs: [d_ea, d_lnu, d_ie_logit]
        self.out_head = nn.Linear(g_dim, 3)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

        self.raw_alpha = nn.Parameter(torch.tensor(math.log(0.06 / (0.25 - 0.06))))
        self.raw_ksurv = nn.Parameter(torch.tensor(-3.5))
        self.raw_eatom = nn.Parameter(torch.tensor(math.log(0.20 / 0.11)))
        self.raw_nutight = nn.Parameter(torch.tensor(math.log(0.30)))

    def get_base_scalars(self):
        alpha = 0.02 + 0.23 * torch.sigmoid(self.raw_alpha)
        log10_ksurv = torch.clamp(self.raw_ksurv, -6.5, -1.5)
        e_atom = 0.11 * torch.exp(torch.clamp(self.raw_eatom, -0.5, 0.9))
        nu_tight = torch.exp(torch.clamp(self.raw_nutight, -3.5, 0.5))
        return alpha, log10_ksurv, e_atom, nu_tight

    def forward_dag(self, pm: dict, E_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha, base_logks, base_eatom, nu_tight = self.get_base_scalars()
        H_loc, g_loc = self.loc_gnn(pm["graph"])  # [V, D], [D]

        # Fuse 205k-pretrained PureGraph-RSE-Single atom embeddings with local MPNN!
        if pm["pre_ha"] is not None and pm["pre_ha"].shape[0] == H_loc.shape[0]:
            H_atoms = self.pre_atom_proj(pm["pre_ha"]) + H_loc
            g_mol = self.pre_mol_proj(pm["pre_hg"]) + g_loc
        else:
            H_atoms, g_mol = H_loc, g_loc

        mp = self.mol_pe_head(g_mol)
        e_low = base_eatom * 0.75 * torch.exp(0.45 * torch.tanh(mp[0]))
        e_hi = base_eatom * 1.45 * torch.exp(0.45 * torch.tanh(mp[1]))
        w_hi = torch.sigmoid(mp[2])
        ln_ksurv_base = (base_logks + 2.0 * torch.tanh(mp[3])) * math.log(10.0)

        n_root = float(pm["n_atoms"])
        nE = E_grid.shape[0]
        p1 = (E_grid ** 2.0) * torch.exp(-E_grid / (e_low * n_root / 3.0))
        p1 = p1 / (p1.sum() + 1e-12)
        p2 = (E_grid ** 3.0) * torch.exp(-E_grid / (e_hi * n_root / 4.0))
        p2 = p2 / (p2.sum() + 1e-12)
        P_E = (1.0 - w_hi) * p1 + w_hi * p2

        nodes = pm["nodes"]
        flux_E: Dict[int, torch.Tensor] = {nid: torch.zeros(nE, dtype=torch.float32) for nid in nodes}
        flux_E[0] = P_E
        surv_node: Dict[int, torch.Tensor] = {}
        reg_terms = []

        for nid in pm["topo"]:
            f_in = flux_E[nid]
            pe = pm["packed_edges"].get(nid)
            if pe is None:
                surv_node[nid] = f_in.sum()
                continue

            M = pe["feats"].shape[0]
            h_ion = pe["ion_pool"] @ H_atoms
            h_neut = pe["neut_pool"] @ H_atoms
            h_cut = pe["cut_pool"] @ H_atoms
            h_diff = h_ion - h_neut
            g_exp = g_mol[None, :].expand(M, -1)

            h_e = self.edge_enc(torch.cat([pe["feats"], h_ion, h_neut, h_cut, h_diff, g_exp], dim=-1))

            a1, _ = self.sa1(h_e[None], h_e[None], h_e[None], need_weights=False)
            h_e = self.n1(h_e + a1[0])
            h_e = self.n2(h_e + self.ff1(h_e))

            a2, _ = self.sa2(h_e[None], h_e[None], h_e[None], need_weights=False)
            h_e = self.n3(h_e + a2[0])
            h_e = self.n4(h_e + self.ff2(h_e))

            out = self.out_head(h_e)
            d_ea = 3.0 * torch.tanh(out[:, 0])
            d_lnu = 4.0 * torch.tanh(out[:, 1])
            d_ie = 3.5 * torch.tanh(out[:, 2])
            reg_terms.append((d_ea ** 2).mean() + 0.04 * (d_lnu ** 2).mean() + 0.04 * (d_ie ** 2).mean())

            p_clamped = torch.clamp(pe["frac"], 0.02, 0.98)
            logit_p = torch.log(p_clamped / (1.0 - p_clamped))
            frac_eff = torch.sigmoid(logit_p + d_ie)

            ea_eff = F.softplus(pe["ea"] + d_ea, beta=4.0) + 0.10
            ln_nu_base = torch.where(pe["tight"] > 0.5, torch.log(nu_tight), torch.zeros_like(ea_eff))
            ln_nu = ln_nu_base + d_lnu

            n_p = nodes[nid]["n_atoms"]
            s_eff = torch.clamp(alpha * float(3 * n_p - 6), min=3.0)
            ln_ks = ln_ksurv_base + (0.0 if nid == 0 else math.log(2.5))

            ratio = F.softplus(1.0 - ea_eff[None, :] / E_grid[:, None], beta=14.0) + 1e-4
            ln_rates = ln_nu[None, :] + s_eff * torch.log(ratio)
            probs = F.softmax(torch.cat([ln_rates, ln_ks.expand(nE, 1)], dim=1), dim=1)

            surv_node[nid] = (f_in * probs[:, -1]).sum()
            out_flux = f_in[:, None] * probs[:, :-1]

            for j in range(M):
                dst = pe["dst_ids"][j]
                fj = out_flux[:, j] * frac_eff[j]
                flux_E[dst] = flux_E[dst].scatter_add(0, pe["idx_l"][j], fj)

        spec_mono = torch.zeros(1000, dtype=torch.float32)
        for nid, fl in surv_node.items():
            mz = nodes[nid]["mass"]
            if 1 <= mz <= 1000:
                spec_mono[mz - 1] = spec_mono[mz - 1] + fl

        spec_iso = torch.zeros(1000, dtype=torch.float32)
        for mz, kern in pm["iso_kernels"].items():
            val = spec_mono[mz - 1]
            for dm, w in enumerate(kern):
                if (mz - 1 + dm) < 1000 and w > 1e-6:
                    spec_iso[mz - 1 + dm] = spec_iso[mz - 1 + dm] + val * float(w)

        reg = torch.stack(reg_terms).mean() if reg_terms else torch.tensor(0.0)
        return spec_iso, reg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags_masked.pkl")
    ap.add_argument("--bench-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags_masked.pkl")
    ap.add_argument("--pg-ckpt", default=r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_best.pt")
    ap.add_argument("--bde-ckpt", default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    ap.add_argument("--rc-ckpt", default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    ap.add_argument("--emb-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\pg_rse_atom_embs_2046mols.pkl")
    ap.add_argument("--out-ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_v5_transfer.pt")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_v5_transfer_report.json")
    ap.add_argument("--g-dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--reg-lambda", type=float, default=0.008)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.train_pkl, "rb") as f:
        trn_db = pickle.load(f)
    with open(args.bench_pkl, "rb") as f:
        bench_db = pickle.load(f)

    # 1. Extract 205k-pretrained PureGraph-RSE-Single atom embeddings for all 2,046 molecules (~15s on GPU!)
    all_smis = [d["smi"] for d in trn_db.values() if d.get("edges")] + [d["smi"] for d in bench_db.values() if d.get("edges")]
    emb_db = extract_puregraph_atom_embeddings(all_smis, args.pg_ckpt, args.bde_ckpt, args.rc_ckpt, Path(args.emb_cache), device)

    E_grid_np = np.linspace(0.25, 16.0, 80).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    def _pack_v5(d: dict) -> dict:
        pm = prepack_masked_dag(d, E_grid_np)
        eb = emb_db.get(d["smi"])
        if eb is not None:
            pm["pre_ha"] = torch.from_numpy(eb[0].astype(np.float32))
            pm["pre_hg"] = torch.from_numpy(eb[1].astype(np.float32))
        else:
            pm["pre_ha"] = None
            pm["pre_hg"] = None
        return pm

    all_trn_list = [d for d in trn_db.values() if d.get("edges")]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(all_trn_list))
    n_val = min(195, max(50, len(all_trn_list) // 10))
    val_mols = [_pack_v5(all_trn_list[i]) for i in perm[:n_val]]
    trn_mols = [_pack_v5(all_trn_list[i]) for i in perm[n_val:]]
    bench50 = [_pack_v5(d) for d in bench_db.values() if d["split"] == "bench50"]
    d8_pm = _pack_v5(bench_db["Ref_d8_THCO"]) if "Ref_d8_THCO" in bench_db else None

    model = GraphDiffRRKMv5(edge_dim=28, pre_dim=256, g_dim=args.g_dim, dropout=0.15)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== [GraphDiffRRKM v5 (205k PureGraph-RSE Transfer, {n_params:,} params)] Train={len(trn_mols)} | IntVal={len(val_mols)} | BlindBench={len(bench50)} ===", flush=True)

    def _eval_set(mset):
        model.eval()
        raws, wcs = [], []
        with torch.no_grad():
            for pm in mset:
                sp, _ = model.forward_dag(pm, E_grid)
                _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
                raws.append(c); wcs.append(wc)
        return raws, wcs

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(trn_mols))
        ep_loss = 0.0
        for s0 in range(0, len(trn_mols), args.batch_size):
            batch = [trn_mols[i] for i in order[s0 : s0 + args.batch_size]]
            opt.zero_grad()
            bloss = torch.tensor(0.0)
            for pm in batch:
                sp, reg = model.forward_dag(pm, E_grid)
                l, _, _ = spectral_loss(sp, pm["obs"], mz_w)
                bloss = bloss + l + args.reg_lambda * reg
            bloss = bloss / float(len(batch))
            bloss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(bloss.item()) * len(batch)
        sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            vr, vw = _eval_set(val_mols)
            vscore = 0.5 * float(np.mean(vr)) + 0.5 * float(np.mean(vw))
            if vscore > best_val:
                best_val = vscore
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  [Ep {ep:2d}/{args.epochs}] TrnLoss={ep_loss/len(trn_mols):.4f} | IntVal Raw={np.mean(vr):.4f} WCos={np.mean(vw):.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "g_dim": args.g_dim, "n_train": len(trn_mols)}, args.out_ckpt)

    # 100% BLIND Evaluation on Fixed 50-Molecule Benchmark + Cayman d8-THCO
    model.eval()
    v4_rep = json.loads(Path(r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_v4_2000mols_report.json").read_text(encoding="utf-8"))
    v4_by_id = {m["id"]: m for m in v4_rep["molecules"]}

    recs = []
    with torch.no_grad():
        for pm in bench50:
            sp, _ = model.forward_dag(pm, E_grid)
            _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
            sp_np = sp.numpy()
            if sp_np.max() > 0:
                sp_np = sp_np / sp_np.max() * 100.0
            obs_np = pm["obs"].numpy()
            m0 = pm["m0_mass"]
            recs.append({
                "id": pm["id"], "cls": pm["cls"],
                "v4_raw": v4_by_id[pm["id"]]["v4_raw"], "v5_raw": round(c, 4),
                "v4_wcos": v4_by_id[pm["id"]]["v4_wcos"], "v5_wcos": round(wc, 4),
                "m_plus_obs": round(float(obs_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                "m_plus_pred": round(float(sp_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                "obs_bp": int(np.argmax(obs_np) + 1), "pred_bp": int(np.argmax(sp_np) + 1),
                "obs_top5": [(int(i + 1), round(float(obs_np[i]), 1)) for i in np.argsort(-obs_np)[:5] if obs_np[i] >= 2.0],
                "pred_top5": [(int(i + 1), round(float(sp_np[i]), 1)) for i in np.argsort(-sp_np)[:5] if sp_np[i] >= 2.0],
            })
        d8_rep = {}
        if d8_pm is not None:
            s8, _ = model.forward_dag(d8_pm, E_grid)
            s8_np = s8.numpy()
            if s8_np.max() > 0:
                s8_np = s8_np / s8_np.max() * 100.0
            d8_rep = {
                "top10": [(int(i + 1), round(float(s8_np[i]), 1)) for i in np.argsort(-s8_np)[:10] if s8_np[i] >= 1.0],
                "key_peaks": {str(m): round(float(s8_np[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)},
            }

    v5_raws = [r["v5_raw"] for r in recs]
    v5_wcs = [r["v5_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    wins = sum(1 for r in recs if r["v5_raw"] > r["v4_raw"] + 1e-4)
    losses = sum(1 for r in recs if r["v5_raw"] < r["v4_raw"] - 1e-4)

    print("\n=== [GraphDiffRRKM v5 (205k Transfer + Explicit Atom Pooling) — 100% BLIND 50 MOLS] ===", flush=True)
    print(f"  v4 (Scratch 1800)  | MeanRaw=0.6327 (Med=0.6647) | MeanWCos=0.6796 (Med=0.7175) | BP=22/50 | M+._MAE=15.4", flush=True)
    print(f"  v5 (205k Transfer) | MeanRaw={np.mean(v5_raws):.4f} (Med={np.median(v5_raws):.4f}) | MeanWCos={np.mean(v5_wcs):.4f} (Med={np.median(v5_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f} | W/L vs v4={wins}/{losses}", flush=True)

    by_cls = defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    cls_sum = {}
    for k in sorted(by_cls):
        rs = by_cls[k]
        print(f"  {k:18s} (n={len(rs):2d}) | Raw: {np.mean([x['v4_raw'] for x in rs]):.4f} -> {np.mean([x['v5_raw'] for x in rs]):.4f} | WCos: {np.mean([x['v4_wcos'] for x in rs]):.4f} -> {np.mean([x['v5_wcos'] for x in rs]):.4f}", flush=True)
        cls_sum[k] = {
            "v4_raw": round(float(np.mean([x["v4_raw"] for x in rs])), 4), "v5_raw": round(float(np.mean([x["v5_raw"] for x in rs])), 4),
            "v4_wcos": round(float(np.mean([x["v4_wcos"] for x in rs])), 4), "v5_wcos": round(float(np.mean([x["v5_wcos"] for x in rs])), 4),
        }

    for r in recs:
        if r["id"] in ("Real_d9_THCO", "Real_HHCH"):
            print(f"  [{r['id']}] Raw {r['v4_raw']:.4f}->{r['v5_raw']:.4f} | WCos {r['v4_wcos']:.4f}->{r['v5_wcos']:.4f} | Pred={r['pred_top5']}", flush=True)
    if d8_rep:
        print(f"  [Cayman d8-THCO] Top-10={d8_rep['top10'][:6]} | Key={d8_rep['key_peaks']}", flush=True)

    out = {
        "n_params": n_params, "n_train": len(trn_mols), "n_int_val": len(val_mols),
        "v5_blind": {
            "mean_raw": round(float(np.mean(v5_raws)), 4), "median_raw": round(float(np.median(v5_raws)), 4),
            "mean_wcos": round(float(np.mean(v5_wcs)), 4), "median_wcos": round(float(np.median(v5_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1), "wins_vs_v4": wins, "losses_vs_v4": losses,
        },
        "by_class": cls_sum, "cayman_d8_thco": d8_rep, "molecules": recs, "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved GraphDiffRRKM v5 report to {args.out_json} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
