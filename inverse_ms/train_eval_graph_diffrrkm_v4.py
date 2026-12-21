r"""
GraphDiffRRKM v4: TRUE Explicit `frag_a / frag_b / cut_atoms` GNN Atom-Index Pooling
  + Learnable Delta-IE Stevenson Correction + Smooth Log-Space Softmax-RRKM + Bimodal 70 eV P(E)!

For every edge in the 4-step quantum DAG, pools the 4-Layer Edge-Aware GNN's exact per-atom embeddings H [V, D]
over the EXACT recovered heavy-atom masks:
  - h_ion  = mean(H[ion_mask])       (exact daughter ion electronic structure!)
  - h_neut = mean(H[neut_mask])      (exact departing neutral/radical structure!)
  - h_cut  = mean(H[cut_mask])       (exact cleaved bond endpoints & H-transfer atoms!)
  - h_diff = h_ion - h_neut          (exact Stevenson IE contrast!)
Combined with 28-dim QM features -> 2-Layer Competing-Channel Self-Attention -> Delta_Ea‡, Delta_ln_nu, Delta_IE!

Trained on ALL 1,995 zero-leak NIST17 4-step DAGs (1,796 train / 199 int-val) and evaluated 100% BLIND on
the fixed 50-molecule diverse benchmark (+ Real d9-THCO, HHCH, and Cayman d8-THCO)!
"""

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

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

from train_eval_diffrrkm_v2 import prepack_dag_for_torch, spectral_loss
from train_eval_graph_diffrrkm import smiles_to_graph_tensors
from train_eval_graph_diffrrkm_v3 import AtomReturningMPNN


def prepack_masked_dag(dag: dict, E_grid_np: np.ndarray) -> dict:
    """Attach exact normalized pooling matrices [M, V] for (ion_mask, neut_mask, cut_mask) to each DAG node."""
    pm = prepack_dag_for_torch(dag, E_grid_np)
    pm["graph"] = smiles_to_graph_tensors(dag["smi"])
    V = pm["graph"]["x"].shape[0]
    edge_masks = dag.get("edge_masks", {})

    for nid, pe in pm["packed_edges"].items():
        M = pe["feats"].shape[0]
        mlist = edge_masks.get(nid)
        im_mat = np.zeros((M, V), dtype=np.float32)
        nm_mat = np.zeros((M, V), dtype=np.float32)
        cm_mat = np.zeros((M, V), dtype=np.float32)
        if mlist is not None and len(mlist) == M:
            for j, (im, nm, cm) in enumerate(mlist):
                if len(im) == V:
                    s_i = float(im.sum())
                    s_n = float(nm.sum())
                    s_c = float(cm.sum())
                    if s_i > 0:
                        im_mat[j] = im / s_i
                    if s_n > 0:
                        nm_mat[j] = nm / s_n
                    if s_c > 0:
                        cm_mat[j] = cm / s_c
        pe["ion_pool"] = torch.from_numpy(im_mat)   # [M, V]
        pe["neut_pool"] = torch.from_numpy(nm_mat)  # [M, V]
        pe["cut_pool"] = torch.from_numpy(cm_mat)   # [M, V]
    return pm


class GraphDiffRRKMv4(nn.Module):
    def __init__(self, edge_dim: int = 28, g_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.gnn = AtomReturningMPNN(in_node=16, in_edge=6, dim=g_dim, n_layers=4, dropout=dropout)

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

        # 2-Layer Competing-Channel Self-Attention over all M edges leaving node nid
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
        H_atoms, g_mol = self.gnn(pm["graph"])  # [V, D], [D]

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
            # TRUE EXPLICIT ATOM-INDEX POOLING via matrix multiply [M, V] @ [V, D] -> [M, D]!
            h_ion = pe["ion_pool"] @ H_atoms
            h_neut = pe["neut_pool"] @ H_atoms
            h_cut = pe["cut_pool"] @ H_atoms
            h_diff = h_ion - h_neut
            g_exp = g_mol[None, :].expand(M, -1)

            h_e = self.edge_enc(torch.cat([pe["feats"], h_ion, h_neut, h_cut, h_diff, g_exp], dim=-1))  # [M, D]

            # 2-Layer Competing-Channel Self-Attention
            a1, _ = self.sa1(h_e[None], h_e[None], h_e[None], need_weights=False)
            h_e = self.n1(h_e + a1[0])
            h_e = self.n2(h_e + self.ff1(h_e))

            a2, _ = self.sa2(h_e[None], h_e[None], h_e[None], need_weights=False)
            h_e = self.n3(h_e + a2[0])
            h_e = self.n4(h_e + self.ff2(h_e))

            out = self.out_head(h_e)  # [M, 3]
            d_ea = 3.0 * torch.tanh(out[:, 0])
            d_lnu = 4.0 * torch.tanh(out[:, 1])
            d_ie = 3.5 * torch.tanh(out[:, 2])
            reg_terms.append((d_ea ** 2).mean() + 0.05 * (d_lnu ** 2).mean() + 0.05 * (d_ie ** 2).mean())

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
    ap.add_argument("--out-ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_v4_2000mols.pt")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_v4_2000mols_report.json")
    ap.add_argument("--n-train", type=int, default=1800)
    ap.add_argument("--g-dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--reg-lambda", type=float, default=0.01)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)

    with open(args.train_pkl, "rb") as f:
        trn_db = pickle.load(f)
    with open(args.bench_pkl, "rb") as f:
        bench_db = pickle.load(f)

    E_grid_np = np.linspace(0.25, 16.0, 80).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    all_trn_list = [d for d in trn_db.values() if d.get("edges")]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(all_trn_list))
    n_val = min(195, max(50, len(all_trn_list) // 10))
    val_mols = [prepack_masked_dag(all_trn_list[i], E_grid_np) for i in perm[:n_val]]
    trn_mols = [prepack_masked_dag(all_trn_list[i], E_grid_np) for i in perm[n_val : n_val + args.n_train]]
    bench50 = [prepack_masked_dag(d, E_grid_np) for d in bench_db.values() if d["split"] == "bench50"]
    d8_pm = prepack_masked_dag(bench_db["Ref_d8_THCO"], E_grid_np) if "Ref_d8_THCO" in bench_db else None

    model = GraphDiffRRKMv4(edge_dim=28, g_dim=args.g_dim, dropout=0.15)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== [GraphDiffRRKM v4 (Explicit frag_a/frag_b/cut Pooling, {n_params:,} params)] Train={len(trn_mols)} | IntVal={len(val_mols)} | BlindBench={len(bench50)} ===", flush=True)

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
    v3_rep = json.loads(Path(r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_v3_small_report.json").read_text(encoding="utf-8"))
    v3_by_id = {m["id"]: m for m in v3_rep["molecules"]}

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
                "v3_raw": v3_by_id[pm["id"]]["v3_raw"], "v4_raw": round(c, 4),
                "v3_wcos": v3_by_id[pm["id"]]["v3_wcos"], "v4_wcos": round(wc, 4),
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

    v4_raws = [r["v4_raw"] for r in recs]
    v4_wcs = [r["v4_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    wins = sum(1 for r in recs if r["v4_raw"] > r["v3_raw"] + 1e-4)
    losses = sum(1 for r in recs if r["v4_raw"] < r["v3_raw"] - 1e-4)

    print("\n=== [GraphDiffRRKM v4 (Explicit Atom-Index Pooling, 1800 mols) — 100% BLIND 50 MOLS] ===", flush=True)
    print(f"  v3 (CrossAttn, 450) | MeanRaw=0.5619 (Med=0.5787) | MeanWCos=0.6355 (Med=0.6518) | BP=15/50 | M+._MAE=19.6", flush=True)
    print(f"  v4 (Explicit, {len(trn_mols):4d}) | MeanRaw={np.mean(v4_raws):.4f} (Med={np.median(v4_raws):.4f}) | MeanWCos={np.mean(v4_wcs):.4f} (Med={np.median(v4_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f} | W/L vs v3={wins}/{losses}", flush=True)

    by_cls = defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    cls_sum = {}
    for k in sorted(by_cls):
        rs = by_cls[k]
        print(f"  {k:18s} (n={len(rs):2d}) | Raw: {np.mean([x['v3_raw'] for x in rs]):.4f} -> {np.mean([x['v4_raw'] for x in rs]):.4f} | WCos: {np.mean([x['v3_wcos'] for x in rs]):.4f} -> {np.mean([x['v4_wcos'] for x in rs]):.4f}", flush=True)
        cls_sum[k] = {
            "v3_raw": round(float(np.mean([x["v3_raw"] for x in rs])), 4), "v4_raw": round(float(np.mean([x["v4_raw"] for x in rs])), 4),
            "v3_wcos": round(float(np.mean([x["v3_wcos"] for x in rs])), 4), "v4_wcos": round(float(np.mean([x["v4_wcos"] for x in rs])), 4),
        }

    for r in recs:
        if r["id"] in ("Real_d9_THCO", "Real_HHCH"):
            print(f"  [{r['id']}] Raw {r['v3_raw']:.4f}->{r['v4_raw']:.4f} | WCos {r['v3_wcos']:.4f}->{r['v4_wcos']:.4f} | Pred={r['pred_top5']}", flush=True)
    if d8_rep:
        print(f"  [Cayman d8-THCO] Top-10={d8_rep['top10'][:6]} | Key={d8_rep['key_peaks']}", flush=True)

    out = {
        "n_params": n_params, "n_train": len(trn_mols), "n_int_val": len(val_mols),
        "v4_blind": {
            "mean_raw": round(float(np.mean(v4_raws)), 4), "median_raw": round(float(np.median(v4_raws)), 4),
            "mean_wcos": round(float(np.mean(v4_wcs)), 4), "median_wcos": round(float(np.median(v4_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1), "wins_vs_v3": wins, "losses_vs_v3": losses,
        },
        "by_class": cls_sum, "cayman_d8_thco": d8_rep, "molecules": recs, "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved GraphDiffRRKM v4 report to {args.out_json} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
