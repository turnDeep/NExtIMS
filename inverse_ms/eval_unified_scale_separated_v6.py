r"""
NExtIMS-Unified-GraphDiffRRKM v6: ONE Single General-Purpose Algorithm!
  1. Rebuilds the 51 benchmark DAGs (fixed 50-mol benchmark + Cayman d8-THCO) with BOTH bug fixes:
       - `fk = (tuple(f_idxs), ht_key)` cache key (fixes hshift_intra energy collision!)
       - `sp3`-only C-H hydride-shift donors + `max_chans = 48` (no allylic H-shift truncation!)
     and attaches exact recovered heavy-atom masks `(ion_mask, neut_mask, cut_mask)`.
  2. Trains ONE Unified Scale-Separated `GraphDiffRRKM v6` on all 1,800 zero-leak NIST17 DAGs with
     STRICT PHYSICAL BOUNDS (`|d_ea| <= 0.75 eV`, `|d_lnu| <= 1.5`, `|d_ie| <= 1.5`) so NIST17
     statistical priors CANNOT overwrite 1.5-2.0 eV stereoelectronic quantum barriers!
  3. Evaluates 100% BLIND on the fixed 50-molecule benchmark + Real d9-THCO + Real HHCH + Cayman d8-THCO!
"""

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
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
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from qcxms2_gpu_v2 import load_aimnet2_ensemble
from eval_qcxms2_v3_neb_50mols import select_diverse_50_molecules
from eval_phaseb_enriched_50mols import build_phaseb_dag
from recover_atom_masks import recover_masks_for_dag
from train_eval_diffrrkm_v2 import spectral_loss
from train_eval_graph_diffrrkm_v3 import AtomReturningMPNN
from train_eval_graph_diffrrkm_v4 import prepack_masked_dag
from train_eval_graph_diffrrkm_v5_transfer import extract_puregraph_atom_embeddings


class UnifiedBoundedGraphDiffRRKM(nn.Module):
    """
    ONE Single Unified Algorithm with Strict Scale-Separated Delta-QM Bounds:
      - |Delta_Ea‡| <= max_dea (default 0.75 eV -> true QM error bar; CANNOT overwrite 1.5-2.0 eV isomer physics!)
      - |Delta_ln_nu| <= max_dlnu (default 1.5)
      - |Delta_IE| <= max_die (default 1.5)
      - Optional 205k PureGraph-RSE atom embedding transfer (use_transfer=True/False)
    """

    def __init__(
        self,
        edge_dim: int = 28,
        pre_dim: int = 256,
        g_dim: int = 64,
        dropout: float = 0.15,
        use_transfer: bool = True,
        max_dea: float = 0.75,
        max_dlnu: float = 1.5,
        max_die: float = 1.5,
    ):
        super().__init__()
        self.use_transfer = use_transfer
        self.max_dea = max_dea
        self.max_dlnu = max_dlnu
        self.max_die = max_die

        if use_transfer:
            self.pre_atom_proj = nn.Sequential(nn.LayerNorm(pre_dim), nn.Linear(pre_dim, g_dim), nn.SiLU(), nn.LayerNorm(g_dim))
            self.pre_mol_proj = nn.Sequential(nn.LayerNorm(pre_dim), nn.Linear(pre_dim, g_dim), nn.SiLU(), nn.LayerNorm(g_dim))

        self.loc_gnn = AtomReturningMPNN(in_node=16, in_edge=6, dim=g_dim, n_layers=3, dropout=dropout)

        self.mol_pe_head = nn.Linear(g_dim, 4)
        nn.init.zeros_(self.mol_pe_head.weight)
        nn.init.zeros_(self.mol_pe_head.bias)

        in_comb = edge_dim + 5 * g_dim
        self.edge_enc = nn.Sequential(
            nn.Linear(in_comb, g_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(g_dim * 2, g_dim),
            nn.LayerNorm(g_dim),
        )

        self.sa1 = nn.MultiheadAttention(embed_dim=g_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.n1 = nn.LayerNorm(g_dim)
        self.ff1 = nn.Sequential(nn.Linear(g_dim, g_dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_dim * 2, g_dim))
        self.n2 = nn.LayerNorm(g_dim)

        self.sa2 = nn.MultiheadAttention(embed_dim=g_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(g_dim)
        self.ff2 = nn.Sequential(nn.Linear(g_dim, g_dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(g_dim * 2, g_dim))
        self.n4 = nn.LayerNorm(g_dim)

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
        H_loc, g_loc = self.loc_gnn(pm["graph"])

        if self.use_transfer and pm["pre_ha"] is not None and pm["pre_ha"].shape[0] == H_loc.shape[0]:
            H_atoms = self.pre_atom_proj(pm["pre_ha"]) + H_loc
            g_mol = self.pre_mol_proj(pm["pre_hg"]) + g_loc
        else:
            H_atoms, g_mol = H_loc, g_loc

        mp = self.mol_pe_head(g_mol)
        e_low = base_eatom * 0.75 * torch.exp(0.40 * torch.tanh(mp[0]))
        e_hi = base_eatom * 1.45 * torch.exp(0.40 * torch.tanh(mp[1]))
        w_hi = torch.sigmoid(mp[2])
        ln_ksurv_base = (base_logks + 1.5 * torch.tanh(mp[3])) * math.log(10.0)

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
            # STRICT PHYSICAL SCALE SEPARATION!
            d_ea = self.max_dea * torch.tanh(out[:, 0])
            d_lnu = self.max_dlnu * torch.tanh(out[:, 1])
            d_ie = self.max_die * torch.tanh(out[:, 2])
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


def rebuild_fixed_51_benchmark(cache_dir: str, out_pkl: Path, device: torch.device) -> dict:
    if out_pkl.exists():
        with open(out_pkl, "rb") as f:
            db = pickle.load(f)
        if len(db) >= 51:
            print(f"  [Cache HIT] Loaded {len(db)} fixed benchmark DAGs from {out_pkl}", flush=True)
            return db

    t0 = time.time()
    print("=== [Step 1: Rebuilding 51 Benchmark DAGs with Fixed hshift_intra + sp3 Donors (use_md=False)] ===", flush=True)
    m0 = load_aimnet2_ensemble(Path(cache_dir), device)[0]
    with open(r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        rc = pickle.load(f)
    mols50 = select_diverse_50_molecules(rc)
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"

    all_items = (
        [{"id": x["id"], "split": "bench50", "cls": x["cls"], "smi": x["smi"], "obs": (x["obs"] / (x["obs"].max() + 1e-12) * 100.0).astype(np.float32)} for x in mols50]
        + [{"id": "Ref_d8_THCO", "split": "heldout_d8", "cls": "0_Ref_Cayman", "smi": d8_smi, "obs": np.zeros(1000, dtype=np.float32)}]
    )

    db = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for idx, item in enumerate(all_items, 1):
            dag = build_phaseb_dag(m0, item["smi"], device, pool, max_depth=4, max_expansions=6, use_md=False)
            dag["id"], dag["split"], dag["cls"], dag["obs"] = item["id"], item["split"], item["cls"], item["obs"]
            masks, _, _ = recover_masks_for_dag(dag)
            dag["edge_masks"] = masks
            db[item["id"]] = dag
            if idx % 10 == 0 or idx == len(all_items):
                print(f"  [{idx:2d}/51] Fixed {item['id']:20s} | nodes={len(dag['nodes']):2d} | {dag['elapsed_sec']}s", flush=True)

    with open(out_pkl, "wb") as f:
        pickle.dump(db, f)
    print(f"  Built & masked 51 fixed benchmark DAGs in {(time.time()-t0)/60:.1f} min -> {out_pkl}", flush=True)
    return db


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--train-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags_masked.pkl")
    ap.add_argument("--bench-fixed-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags_fixed_masked.pkl")
    ap.add_argument("--emb-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\pg_rse_atom_embs_2046mols.pkl")
    ap.add_argument("--out-ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\unified_diffrrkm_v6.pt")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\unified_diffrrkm_v6_report.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-dea", type=float, default=0.75)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bench_db = rebuild_fixed_51_benchmark(args.cache_dir, Path(args.bench_fixed_pkl), device)
    with open(args.train_pkl, "rb") as f:
        trn_db = pickle.load(f)
    with open(args.emb_cache, "rb") as f:
        emb_db = pickle.load(f)

    E_grid_np = np.linspace(0.25, 16.0, 80).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    def _pack(d: dict) -> dict:
        pm = prepack_masked_dag(d, E_grid_np)
        eb = emb_db.get(d["smi"])
        pm["pre_ha"] = torch.from_numpy(eb[0].astype(np.float32)) if eb is not None else None
        pm["pre_hg"] = torch.from_numpy(eb[1].astype(np.float32)) if eb is not None else None
        return pm

    all_trn = [d for d in trn_db.values() if d.get("edges")]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(all_trn))
    n_val = 195
    val_mols = [_pack(all_trn[i]) for i in perm[:n_val]]
    trn_mols = [_pack(all_trn[i]) for i in perm[n_val:]]
    bench50 = [_pack(d) for d in bench_db.values() if d["split"] == "bench50"]
    d8_pm = _pack(bench_db["Ref_d8_THCO"])

    model = UnifiedBoundedGraphDiffRRKM(
        edge_dim=28, pre_dim=256, g_dim=64, dropout=0.15,
        use_transfer=True, max_dea=args.max_dea, max_dlnu=1.5, max_die=1.5,
    )
    print(f"\n=== [Step 2: Training Unified Scale-Separated GraphDiffRRKM v6 (|d_ea|<={args.max_dea} eV)] ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def _eval(mset):
        model.eval()
        rs, ws = [], []
        with torch.no_grad():
            for pm in mset:
                sp, _ = model.forward_dag(pm, E_grid)
                _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
                rs.append(c); ws.append(wc)
        return rs, ws

    best_val, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(trn_mols))
        ep_loss = 0.0
        for s0 in range(0, len(trn_mols), 32):
            batch = [trn_mols[i] for i in order[s0 : s0 + 32]]
            opt.zero_grad()
            bloss = torch.tensor(0.0)
            for pm in batch:
                sp, reg = model.forward_dag(pm, E_grid)
                l, _, _ = spectral_loss(sp, pm["obs"], mz_w)
                bloss = bloss + l + 0.02 * reg
            bloss = bloss / float(len(batch))
            bloss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(bloss.item()) * len(batch)
        sched.step()
        if ep % 5 == 0 or ep == args.epochs:
            vr, vw = _eval(val_mols)
            vs = 0.5 * float(np.mean(vr)) + 0.5 * float(np.mean(vw))
            if vs > best_val:
                best_val = vs
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  [Ep {ep:2d}/{args.epochs}] TrnLoss={ep_loss/len(trn_mols):.4f} | IntVal Raw={np.mean(vr):.4f} WCos={np.mean(vw):.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "max_dea": args.max_dea}, args.out_ckpt)

    # 100% BLIND Evaluation on Fixed 50-Molecule Benchmark + Real d9/HHCH + Cayman d8-THCO
    model.eval()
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
                "v6_raw": round(c, 4), "v6_wcos": round(wc, 4),
                "m_plus_obs": round(float(obs_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                "m_plus_pred": round(float(sp_np[m0 - 1]), 1) if 1 <= m0 <= 1000 else 0.0,
                "obs_bp": int(np.argmax(obs_np) + 1), "pred_bp": int(np.argmax(sp_np) + 1),
                "pred_top5": [(int(i + 1), round(float(sp_np[i]), 1)) for i in np.argsort(-sp_np)[:5] if sp_np[i] >= 2.0],
                "p297": round(float(sp_np[296]), 1), "p314": round(float(sp_np[313]), 1),
            })
        s8, _ = model.forward_dag(d8_pm, E_grid)
        s8_np = s8.numpy()
        if s8_np.max() > 0:
            s8_np = s8_np / s8_np.max() * 100.0
        d8_rep = {
            "top8": [(int(i + 1), round(float(s8_np[i]), 1)) for i in np.argsort(-s8_np)[:8] if s8_np[i] >= 1.0],
            "key_peaks": {str(m): round(float(s8_np[m - 1]), 1) for m in (43, 231, 246, 258, 271, 297, 313, 314, 356)},
            "r297_314": round(float(s8_np[296] / max(s8_np[313], 1e-6)), 3),
        }

    v6_raws = [r["v6_raw"] for r in recs]
    v6_wcs = [r["v6_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    d9_rec = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
    hhch_rec = [r for r in recs if r["id"] == "Real_HHCH"][0]
    d9_rat = round(d9_rec["p297"] / max(d9_rec["p314"], 1e-6), 3)

    print("\n=== [Unified Scale-Separated GraphDiffRRKM v6 (|d_ea|<=0.75 eV) — 100% BLIND 50 MOLS] ===", flush=True)
    print(f"  v5 (Unbounded +-3.0 eV) | MeanRaw=0.6683 (Med=0.7087) | MeanWCos=0.6922 (Med=0.7326) | BP=23/50 | M+._MAE=15.1", flush=True)
    print(f"  v6 (Bounded  +-0.75 eV) | MeanRaw={np.mean(v6_raws):.4f} (Med={np.median(v6_raws):.4f}) | MeanWCos={np.mean(v6_wcs):.4f} (Med={np.median(v6_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f}", flush=True)
    print(f"  [Real_d9_THCO] Raw={d9_rec['v6_raw']:.4f} WCos={d9_rec['v6_wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_rec['p297']}/{d9_rec['p314']}) | Pred={d9_rec['pred_top5']}", flush=True)
    print(f"  [Real_HHCH   ] Raw={hhch_rec['v6_raw']:.4f} WCos={hhch_rec['v6_wcos']:.4f} | Pred={hhch_rec['pred_top5']}", flush=True)
    print(f"  [Cayman d8   ] 297/314={d8_rep['r297_314']:.3f} | Contrast(d9/d8)={d9_rat/max(d8_rep['r297_314'],1e-6):.2f}x | Key={d8_rep['key_peaks']}", flush=True)

    out = {
        "max_dea": args.max_dea,
        "v6_blind": {
            "mean_raw": round(float(np.mean(v6_raws)), 4), "median_raw": round(float(np.median(v6_raws)), 4),
            "mean_wcos": round(float(np.mean(v6_wcs)), 4), "median_wcos": round(float(np.median(v6_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1),
        },
        "d9_vs_d8": {"d9_297_314": d9_rat, "d8_297_314": d8_rep["r297_314"], "contrast": round(d9_rat / max(d8_rep["r297_314"], 1e-6), 2)},
        "cayman_d8_thco": d8_rep, "molecules": recs, "wall_sec": round(time.time() - t_all, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Unified v6 report to {args.out_json} in {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
