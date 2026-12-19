r"""
Phase A: GraphDiffRRKM — 3-Layer Edge-Aware Molecular GNN + Competing-Channel Attention + Differentiable 4-Step RRKM!
  - Uses the EXACT SAME 550-molecule 4-step GFN2-xTB + GPU-NEB DAG cache (diffrrkm_v2_551mols_dags.pkl)
    and the EXACT SAME 450/49 train/val split & 50-molecule blind benchmark (+ Cayman d8-THCO) as DiffRRKM v2!
  - Upgrades over DiffRRKM v2 (28-dim independent edge MLP):
      1. 3-Layer Edge-Aware Residual MPNN encoding parent molecular electronic/topological graph -> g_mol (48-dim)
      2. Molecule-aware 70 eV P_phi(E | g_mol) & kinetic shift k_surv(g_mol) (bounded around universal physics!)
      3. FiLM-conditioned + Competing-Channel Self-Attention over all M edges leaving each DAG node
         -> predicts physically bounded Delta_Ea‡ in (-2.0, +2.0) eV & Delta_ln_nu in (-3.0, +3.0)!
  - Strict zero-leak evaluation on the fixed 50-molecule benchmark (+ Real d9-THCO, HHCH, Cayman d8-THCO).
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
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

from train_eval_diffrrkm_v2 import prepack_dag_for_torch, spectral_loss

ELEMS = ["C", "N", "O", "S", "F", "Cl", "Br"]
HYBS = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3]
BTYPES = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]


def smiles_to_graph_tensors(smi: str) -> dict:
    """Convert SMILES to clean heavy-atom molecular graph tensors (node_x [V,16], edge_index [2,E], edge_attr [E,6])."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {
            "x": torch.zeros((1, 16), dtype=torch.float32),
            "src": torch.zeros((0,), dtype=torch.long),
            "dst": torch.zeros((0,), dtype=torch.long),
            "e_attr": torch.zeros((0, 6), dtype=torch.float32),
        }
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    xs = []
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        e_oh = [1.0 if sym == el else 0.0 for el in ELEMS] + [1.0 if sym not in ELEMS else 0.0]  # 8
        hyb = a.GetHybridization()
        h_oh = [1.0 if hyb == hb else 0.0 for hb in HYBS]  # 3
        try:
            gq = float(a.GetProp("_GasteigerCharge"))
            if not math.isfinite(gq):
                gq = 0.0
        except Exception:
            gq = 0.0
        xs.append(e_oh + h_oh + [
            a.GetDegree() / 4.0,
            a.GetTotalNumHs() / 4.0,
            1.0 if a.GetIsAromatic() else 0.0,
            1.0 if a.IsInRing() else 0.0,
            max(-1.0, min(1.0, gq)),
        ])  # 16 dims

    srcs, dsts, eattrs = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        bf = [1.0 if bt == t else 0.0 for t in BTYPES] + [
            1.0 if b.GetIsConjugated() else 0.0,
            1.0 if b.IsInRing() else 0.0,
        ]
        srcs.extend([u, v])
        dsts.extend([v, u])
        eattrs.extend([bf, bf])

    return {
        "x": torch.tensor(xs, dtype=torch.float32),
        "src": torch.tensor(srcs, dtype=torch.long),
        "dst": torch.tensor(dsts, dtype=torch.long),
        "e_attr": torch.tensor(eattrs, dtype=torch.float32) if eattrs else torch.zeros((0, 6), dtype=torch.float32),
    }


class EdgeAwareMPNN(nn.Module):
    """Lightweight 3-Layer Edge-Aware Gated MPNN (~15k params) encoding molecular electronic context g_mol."""

    def __init__(self, in_node: int = 16, in_edge: int = 6, dim: int = 48, n_layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.node_in = nn.Linear(in_node, dim)
        self.edge_in = nn.Linear(in_edge, dim)
        self.msg_mlps = nn.ModuleList([nn.Sequential(nn.Linear(dim * 3, dim), nn.SiLU(), nn.Linear(dim, dim)) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.pool_proj = nn.Sequential(nn.Linear(dim * 2, dim), nn.SiLU(), nn.LayerNorm(dim))

    def forward(self, g: dict) -> torch.Tensor:
        h = F.silu(self.node_in(g["x"]))  # [V, D]
        V, D = h.shape
        if g["src"].numel() > 0:
            e = F.silu(self.edge_in(g["e_attr"]))  # [E, D]
            src, dst = g["src"], g["dst"]
            for mlp, norm in zip(self.msg_mlps, self.norms):
                m = mlp(torch.cat([h[src], h[dst], e], dim=-1))  # [E, D]
                agg = torch.zeros((V, D), dtype=h.dtype, device=h.device)
                agg.index_add_(0, dst, m)
                h = norm(h + self.drop(agg))
        g_mean = h.mean(dim=0)
        g_max = h.max(dim=0).values
        return self.pool_proj(torch.cat([g_mean, g_max], dim=-1))  # [D]


class GraphDiffRRKM(nn.Module):
    """
    Phase A: GraphDiffRRKM (~42k params total)
      - 3-Layer EdgeAwareMPNN -> g_mol (48-dim)
      - Molecule-conditioned 70 eV e_atom(g_mol) & k_surv(g_mol) bounded around physical constants
      - FiLM(g_mol)-modulated edge embeddings + Competing-Channel Self-Attention over all M edges at each node
      - Exact differentiable 4-step DAG RRKM Master Equation!
    """

    def __init__(self, edge_dim: int = 28, g_dim: int = 48, dropout: float = 0.20):
        super().__init__()
        self.gnn = EdgeAwareMPNN(in_node=16, in_edge=6, dim=g_dim, n_layers=3, dropout=dropout)

        # Molecule-aware physical scalar modulators (zero-initialized -> Epoch 0 == exact pure physics!)
        self.mol_scalar_head = nn.Linear(g_dim, 2)
        nn.init.zeros_(self.mol_scalar_head.weight)
        nn.init.zeros_(self.mol_scalar_head.bias)

        # Edge encoder + FiLM modulation from g_mol
        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, g_dim), nn.SiLU(), nn.LayerNorm(g_dim))
        self.film = nn.Linear(g_dim, g_dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        # Competing-Channel Self-Attention across all M edges leaving the same parent node!
        self.attn = nn.MultiheadAttention(embed_dim=g_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(g_dim)
        self.ffn = nn.Sequential(nn.Linear(g_dim, g_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_dim, g_dim))
        self.ffn_norm = nn.LayerNorm(g_dim)

        self.out_head = nn.Linear(g_dim, 2)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

        # Universal physical baseline scalars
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
        g_mol = self.gnn(pm["graph"])  # [D]

        # Molecule-specific smooth physical modulation of e_atom & k_surv
        ms = self.mol_scalar_head(g_mol)
        e_atom = base_eatom * torch.exp(0.45 * torch.tanh(ms[0]))
        k_surv = 10.0 ** torch.clamp(base_logks + 1.5 * torch.tanh(ms[1]), -6.5, -1.0)

        # FiLM parameters from g_mol
        fb = self.film(g_mol)
        gamma, beta = fb[:g_mol.shape[0]], fb[g_mol.shape[0]:]

        n_root = pm["n_atoms"]
        nE = E_grid.shape[0]
        mean_E = e_atom * float(n_root)
        P_E = (E_grid ** 2.0) * torch.exp(-E_grid / (mean_E / 3.0))
        P_E = P_E / (P_E.sum() + 1e-12)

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

            # 1. Local edge encoding + FiLM molecular electronic conditioning
            h_e = self.edge_enc(pe["feats"])  # [M, D]
            h_e = h_e * (1.0 + 0.5 * torch.tanh(gamma[None, :])) + 0.5 * torch.tanh(beta[None, :])

            # 2. Competing-Channel Self-Attention across all M edges leaving node nid!
            h_seq = h_e[None, :, :]  # [1, M, D]
            a_out, _ = self.attn(h_seq, h_seq, h_seq, need_weights=False)
            h_e = self.attn_norm(h_e + a_out[0])
            h_e = self.ffn_norm(h_e + self.ffn(h_e))

            out = self.out_head(h_e)  # [M, 2]
            d_ea = 2.0 * torch.tanh(out[:, 0])
            d_lnu = 3.0 * torch.tanh(out[:, 1])
            reg_terms.append((d_ea ** 2).mean() + 0.1 * (d_lnu ** 2).mean())

            ea_eff = F.softplus(pe["ea"] + d_ea, beta=5.0) + 0.12
            nu_base = torch.where(pe["tight"] > 0.5, nu_tight, torch.ones_like(ea_eff))
            nu_eff = nu_base * torch.exp(d_lnu)

            n_p = nodes[nid]["n_atoms"]
            s_eff = torch.clamp(alpha * float(3 * n_p - 6), min=3.0)
            ks = k_surv * (1.0 if nid == 0 else 2.5)

            rates = nu_eff[None, :] * (torch.clamp(1.0 - ea_eff[None, :] / E_grid[:, None], min=0.0) ** s_eff)
            tot_k = rates.sum(dim=1) + ks
            surv_node[nid] = (f_in * (ks / tot_k)).sum()

            out_flux = f_in[:, None] * (rates / tot_k[:, None])
            for j in range(pe["feats"].shape[0]):
                dst = pe["dst_ids"][j]
                fj = out_flux[:, j] * pe["frac"][j]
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
    ap.add_argument("--dags-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_551mols_dags.pkl")
    ap.add_argument("--out-ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_500mols.pt")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_500mols_report.json")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.004)
    ap.add_argument("--reg-lambda", type=float, default=0.03)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)

    with open(args.dags_pkl, "rb") as f:
        db = pickle.load(f)

    E_grid_np = np.linspace(0.25, 16.0, 100).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    def _pack_with_graph(d: dict) -> dict:
        pm = prepack_dag_for_torch(d, E_grid_np)
        pm["graph"] = smiles_to_graph_tensors(d["smi"])
        return pm

    trn_all = [_pack_with_graph(d) for d in db.values() if d["split"] == "train"]
    bench50 = [_pack_with_graph(d) for d in db.values() if d["split"] == "bench50"]
    d8_pm = _pack_with_graph(db["Ref_d8_THCO"]) if "Ref_d8_THCO" in db else None

    # Exact same 90/10 internal split as DiffRRKM v2!
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(trn_all))
    n_val = max(30, len(trn_all) // 10)
    val_mols = [trn_all[i] for i in perm[:n_val]]
    trn_mols = [trn_all[i] for i in perm[n_val:]]

    model = GraphDiffRRKM(edge_dim=28, g_dim=48, dropout=0.20)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== [Phase A: GraphDiffRRKM ({n_params:,} params)] Train={len(trn_mols)} | IntVal={len(val_mols)} | BlindBench={len(bench50)} ===", flush=True)

    def _eval_set(mset):
        model.eval()
        raws, wcs = [], []
        with torch.no_grad():
            for pm in mset:
                sp, _ = model.forward_dag(pm, E_grid)
                _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
                raws.append(c); wcs.append(wc)
        return raws, wcs

    b0_raws, b0_wcs = _eval_set(bench50)
    print(f"  [Epoch 0 Pure Physics] Bench50 MeanRaw={np.mean(b0_raws):.4f} | MeanWCos={np.mean(b0_wcs):.4f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(trn_mols))
        ep_loss = 0.0
        for s0 in range(0, len(trn_mols), args.batch_size):
            batch = [trn_mols[i] for i in order[s0:s0 + args.batch_size]]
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
    torch.save({"state_dict": model.state_dict()}, args.out_ckpt)

    # Strict 100% Blind Evaluation on Fixed 50-Molecule Benchmark + Cayman d8-THCO
    model.eval()
    recs = []
    with torch.no_grad():
        for idx, pm in enumerate(bench50):
            sp, _ = model.forward_dag(pm, E_grid)
            _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
            sp_np = sp.numpy()
            if sp_np.max() > 0:
                sp_np = sp_np / sp_np.max() * 100.0
            obs_np = pm["obs"].numpy()
            m0 = pm["m0_mass"]
            recs.append({
                "id": pm["id"], "cls": pm["cls"],
                "raw": round(c, 4), "wcos": round(wc, 4),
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

    g_raws = [r["raw"] for r in recs]
    g_wcs = [r["wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))

    # Compare head-to-head vs DiffRRKM v2 (28-dim MLP) on the exact same 50 molecules!
    v2_rep = json.loads(Path(r"D:\NExtIMS_scale\exp_qet_xtb\diffrrkm_v2_500mols_report.json").read_text(encoding="utf-8"))
    v2_by_id = {m["id"]: m for m in v2_rep["molecules"]}
    wins_vs_v2 = sum(1 for r in recs if r["raw"] > v2_by_id[r["id"]]["v2_raw"] + 1e-4)
    losses_vs_v2 = sum(1 for r in recs if r["raw"] < v2_by_id[r["id"]]["v2_raw"] - 1e-4)

    print("\n=== [Phase A: GraphDiffRRKM vs DiffRRKM v2 — 100% BLIND 50-MOLECULE BENCHMARK] ===", flush=True)
    print(f"  DiffRRKM v2 (2.5k MLP) | MeanRaw=0.5333 (Med=0.5247) | MeanWCos=0.5986 (Med=0.6098) | BP=18/50 | M+._MAE=30.1", flush=True)
    print(f"  GraphDiffRRKM (GNN+SA) | MeanRaw={np.mean(g_raws):.4f} (Med={np.median(g_raws):.4f}) | MeanWCos={np.mean(g_wcs):.4f} (Med={np.median(g_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f} | W/L vs v2={wins_vs_v2}/{losses_vs_v2}", flush=True)

    by_cls = defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    cls_sum = {}
    for k in sorted(by_cls):
        rs = by_cls[k]
        v2_r = np.mean([v2_by_id[x["id"]]["v2_raw"] for x in rs])
        v2_w = np.mean([v2_by_id[x["id"]]["v2_wcos"] for x in rs])
        print(f"  {k:18s} (n={len(rs):2d}) | Raw: {v2_r:.4f} -> {np.mean([x['raw'] for x in rs]):.4f} | WCos: {v2_w:.4f} -> {np.mean([x['wcos'] for x in rs]):.4f}", flush=True)
        cls_sum[k] = {
            "v2_raw": round(float(v2_r), 4), "graph_raw": round(float(np.mean([x["raw"] for x in rs])), 4),
            "v2_wcos": round(float(v2_w), 4), "graph_wcos": round(float(np.mean([x["wcos"] for x in rs])), 4),
        }

    for r in recs:
        if r["id"] in ("Real_d9_THCO", "Real_HHCH"):
            print(f"\n  [{r['id']}] Raw={r['raw']:.4f} WCos={r['wcos']:.4f} | Obs={r['obs_top5']} | Pred={r['pred_top5']}", flush=True)
    if d8_rep:
        print(f"  [Cayman d8-THCO] Top-10={d8_rep['top10']} | Key={d8_rep['key_peaks']}", flush=True)

    out = {
        "n_params": n_params,
        "graph_diffrrkm_blind": {
            "mean_raw": round(float(np.mean(g_raws)), 4), "median_raw": round(float(np.median(g_raws)), 4),
            "mean_wcos": round(float(np.mean(g_wcs)), 4), "median_wcos": round(float(np.median(g_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1),
            "wins_vs_v2": wins_vs_v2, "losses_vs_v2": losses_vs_v2,
        },
        "by_class": cls_sum, "cayman_d8_thco": d8_rep, "molecules": recs, "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase A GraphDiffRRKM report to {args.out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
