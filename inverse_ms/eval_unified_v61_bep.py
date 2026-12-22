r"""
NExtIMS-Unified-GraphDiffRRKM v6.1: Bell-Evans-Polanyi (BEP) Barrier Normalization
  Fixes the mathematical sign-inversion bug in `Ea = dE_xTB + 1.0 * dRev_NEB`, where
  coarse 10-step NEB (`E_NEB_max - E_prod`) penalized MORE STABLE products (lower E_prod)
  with ceiling-clipped `dRev = +2.50 eV` while giving unstable products `dRev = 0.00 eV`!

  Instead, ONE unified general-purpose algorithm learns physically bounded BEP kinetics:
    Ea_eff = softplus(dE_xTB + beta_mech * dRev_NEB + b_mech + d_ea_GNN) + 0.10
      - dE_xTB: exact GFN2-xTB reaction thermochemistry (1.0x preserved!)
      - beta_mech in (0, 0.45): learned per-mechanism NEB reverse-barrier weight
      - b_mech in (-0.60, +0.60) eV: learned per-mechanism intrinsic reverse barrier
      - |d_ea_GNN| <= 0.75 eV: strict scale-separated local GNN correction (205k PureGraph-RSE transfer)

  Zero compound-specific rules. Trained on 1,800 zero-leak NIST17 DAGs (~1.5 min) and evaluated
  100% BLIND on the fixed 50-molecule benchmark + Real d9-THCO + Real HHCH + Cayman d8-THCO!
"""

import argparse
import json
import math
import pickle
import sys
import time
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
from eval_phaseb_enriched_50mols import build_phaseb_dag
from recover_atom_masks import recover_masks_for_dag
from train_eval_diffrrkm_v2 import spectral_loss
from train_eval_graph_diffrrkm_v3 import AtomReturningMPNN
from train_eval_graph_diffrrkm_v4 import prepack_masked_dag

MECH_LIST = ["simple_1b", "hshift_intra", "hshift_cross", "mclafferty", "ring_2b", "ring_2b_H", "other"]
MECH_TO_IDX = {m: i for i, m in enumerate(MECH_LIST)}


def prepack_bep_dag(dag: dict, E_grid_np: np.ndarray, emb_db: dict) -> dict:
    pm = prepack_masked_dag(dag, E_grid_np)
    eb = emb_db.get(dag["smi"])
    pm["pre_ha"] = torch.from_numpy(eb[0].astype(np.float32)) if eb is not None else None
    pm["pre_hg"] = torch.from_numpy(eb[1].astype(np.float32)) if eb is not None else None

    for nid, pe in pm["packed_edges"].items():
        elist = dag["edges"][nid]
        pe["de"] = torch.tensor([float(e["de"]) for e in elist], dtype=torch.float32)
        pe["d_rev"] = torch.tensor([max(0.0, float(e.get("d_rev", 0.0))) for e in elist], dtype=torch.float32)
        pe["mech_idx"] = torch.tensor(
            [MECH_TO_IDX.get(e.get("mech", e.get("ctype", "other")), len(MECH_LIST) - 1) for e in elist],
            dtype=torch.long,
        )
    return pm


class UnifiedBEPGraphDiffRRKM(nn.Module):
    """
    ONE Unified Scale-Separated GraphDiffRRKM v6.1 with Bell-Evans-Polanyi (BEP) Barrier Physics.
    """

    def __init__(
        self,
        edge_dim: int = 28,
        pre_dim: int = 256,
        g_dim: int = 64,
        dropout: float = 0.15,
        max_dea: float = 0.75,
        max_dlnu: float = 1.5,
        max_die: float = 1.5,
        max_beta_rev: float = 0.45,
        max_b_mech: float = 0.60,
    ):
        super().__init__()
        self.max_dea = max_dea
        self.max_dlnu = max_dlnu
        self.max_die = max_die
        self.max_beta_rev = max_beta_rev
        self.max_b_mech = max_b_mech

        self.pre_atom_proj = nn.Sequential(nn.LayerNorm(pre_dim), nn.Linear(pre_dim, g_dim), nn.SiLU(), nn.LayerNorm(g_dim))
        self.pre_mol_proj = nn.Sequential(nn.LayerNorm(pre_dim), nn.Linear(pre_dim, g_dim), nn.SiLU(), nn.LayerNorm(g_dim))
        self.loc_gnn = AtomReturningMPNN(in_node=16, in_edge=6, dim=g_dim, n_layers=3, dropout=dropout)

        self.mol_pe_head = nn.Linear(g_dim, 4)
        nn.init.zeros_(self.mol_pe_head.weight)
        nn.init.zeros_(self.mol_pe_head.bias)

        # Universal BEP mechanism parameters (7 mechanisms -> 14 scalars total!)
        self.raw_beta_rev = nn.Parameter(torch.full((len(MECH_LIST),), -0.8))  # sigmoid(-0.8)*0.45 ~= 0.14
        self.raw_b_mech = nn.Parameter(torch.zeros(len(MECH_LIST)))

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
        beta_rev = self.max_beta_rev * torch.sigmoid(self.raw_beta_rev)
        b_mech = self.max_b_mech * torch.tanh(self.raw_b_mech)
        return alpha, log10_ksurv, e_atom, nu_tight, beta_rev, b_mech

    def forward_dag(self, pm: dict, E_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha, base_logks, base_eatom, nu_tight, beta_rev, b_mech = self.get_base_scalars()
        H_loc, g_loc = self.loc_gnn(pm["graph"])

        if pm["pre_ha"] is not None and pm["pre_ha"].shape[0] == H_loc.shape[0]:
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
            d_ea = self.max_dea * torch.tanh(out[:, 0])
            d_lnu = self.max_dlnu * torch.tanh(out[:, 1])
            d_ie = self.max_die * torch.tanh(out[:, 2])
            reg_terms.append((d_ea ** 2).mean() + 0.05 * (d_lnu ** 2).mean() + 0.05 * (d_ie ** 2).mean())

            p_clamped = torch.clamp(pe["frac"], 0.02, 0.98)
            logit_p = torch.log(p_clamped / (1.0 - p_clamped))
            frac_eff = torch.sigmoid(logit_p + d_ie)

            # BEP-normalized activation barrier: GFN2-xTB dE is the primary thermodynamic axis!
            m_idx = pe["mech_idx"]
            ea_base = pe["de"] + beta_rev[m_idx] * pe["d_rev"] + b_mech[m_idx]
            ea_eff = F.softplus(ea_base + d_ea, beta=4.0) + 0.10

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
    ap.add_argument("--cache-dir", default=r"D:\NExtIMS_scale\hf_cache\aimnet")
    ap.add_argument("--train-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags_masked.pkl")
    ap.add_argument("--bench-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags_fixed_masked.pkl")
    ap.add_argument("--emb-cache", default=r"D:\NExtIMS_scale\exp_qet_xtb\pg_rse_atom_embs_2046mols.pkl")
    ap.add_argument("--out-ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\unified_diffrrkm_v61_bep.pt")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\unified_diffrrkm_v61_bep_report.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-dea", type=float, default=0.75)
    ap.add_argument("--skip-refresh", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.bench_pkl, "rb") as f:
        bench_db = pickle.load(f)
    with open(args.train_pkl, "rb") as f:
        trn_db = pickle.load(f)
    with open(args.emb_cache, "rb") as f:
        emb_db = pickle.load(f)

    # Refresh ONLY Real_d9_THCO and Ref_d8_THCO unless already patched (--skip-refresh)
    if not args.skip_refresh:
        print("=== [Step 1: Refreshing d9-THCO & d8-THCO DAGs with Collision-Free H-Transfer Enumerator] ===", flush=True)
        m0 = load_aimnet2_ensemble(Path(args.cache_dir), device)[0]
        with ProcessPoolExecutor(max_workers=6) as pool:
            for mid in ("Real_d9_THCO", "Ref_d8_THCO"):
                old = bench_db[mid]
                dag = build_phaseb_dag(m0, old["smi"], device, pool, max_depth=4, max_expansions=6, use_md=False)
                dag["id"], dag["split"], dag["cls"], dag["obs"] = old["id"], old["split"], old["cls"], old["obs"]
                masks, _, _ = recover_masks_for_dag(dag)
                dag["edge_masks"] = masks
                bench_db[mid] = dag
                print(f"  Refreshed {mid:14s} | nodes={len(dag['nodes']):2d} | {dag['elapsed_sec']}s", flush=True)

    E_grid_np = np.linspace(0.25, 16.0, 80).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    all_trn = [d for d in trn_db.values() if d.get("edges")]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(all_trn))
    n_val = 195
    val_mols = [prepack_bep_dag(all_trn[i], E_grid_np, emb_db) for i in perm[:n_val]]
    trn_mols = [prepack_bep_dag(all_trn[i], E_grid_np, emb_db) for i in perm[n_val:]]
    bench50 = [prepack_bep_dag(d, E_grid_np, emb_db) for d in bench_db.values() if d["split"] == "bench50"]
    d8_pm = prepack_bep_dag(bench_db["Ref_d8_THCO"], E_grid_np, emb_db)

    model = UnifiedBEPGraphDiffRRKM(
        edge_dim=28, pre_dim=256, g_dim=64, dropout=0.15,
        max_dea=args.max_dea, max_dlnu=1.5, max_die=1.5,
    )
    print(f"\n=== [Step 2: Training Unified BEP GraphDiffRRKM v6.1 (|d_ea|<={args.max_dea} eV, Train={len(trn_mols)})] ===", flush=True)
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

    # Print learned universal BEP physics parameters
    alpha, logks, eatom, nut, beta_rev, b_mech = model.get_base_scalars()
    bep_params = {
        "alpha": round(float(alpha), 4),
        "log10_ksurv": round(float(logks), 3),
        "e_atom": round(float(eatom), 4),
        "nu_tight": round(float(nut), 4),
        "beta_rev": {m: round(float(beta_rev[i]), 3) for i, m in enumerate(MECH_LIST)},
        "b_mech": {m: round(float(b_mech[i]), 3) for i, m in enumerate(MECH_LIST)},
    }
    print("\n=== [Learned Universal BEP Physics Parameters (from 1,800 NIST17 Mols)] ===", flush=True)
    print(f"  beta_rev (NEB weight): {bep_params['beta_rev']}", flush=True)
    print(f"  b_mech   (eV offset) : {bep_params['b_mech']}", flush=True)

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
            m0_m = pm["m0_mass"]
            recs.append({
                "id": pm["id"], "cls": pm["cls"],
                "v61_raw": round(c, 4), "v61_wcos": round(wc, 4),
                "m_plus_obs": round(float(obs_np[m0_m - 1]), 1) if 1 <= m0_m <= 1000 else 0.0,
                "m_plus_pred": round(float(sp_np[m0_m - 1]), 1) if 1 <= m0_m <= 1000 else 0.0,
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

    v61_raws = [r["v61_raw"] for r in recs]
    v61_wcs = [r["v61_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    d9_rec = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
    hhch_rec = [r for r in recs if r["id"] == "Real_HHCH"][0]
    d9_rat = round(d9_rec["p297"] / max(d9_rec["p314"], 1e-6), 3)
    contrast = round(d9_rat / max(d8_rep["r297_314"], 1e-6), 2)

    print("\n=== [Unified BEP GraphDiffRRKM v6.1 — 100% BLIND 50 MOLS] ===", flush=True)
    print(f"  v6.0 (dE + 1.0*dRev) | MeanRaw=0.6677 (Med=0.6929) | MeanWCos=0.6844 (Med=0.7198) | BP=25/50 | M+._MAE=16.5", flush=True)
    print(f"  v6.1 (BEP dE-axis ) | MeanRaw={np.mean(v61_raws):.4f} (Med={np.median(v61_raws):.4f}) | MeanWCos={np.mean(v61_wcs):.4f} (Med={np.median(v61_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f}", flush=True)
    print(f"  [Real_d9_THCO] Raw={d9_rec['v61_raw']:.4f} WCos={d9_rec['v61_wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_rec['p297']}/{d9_rec['p314']}) | Pred={d9_rec['pred_top5']}", flush=True)
    print(f"  [Real_HHCH   ] Raw={hhch_rec['v61_raw']:.4f} WCos={hhch_rec['v61_wcos']:.4f} | Pred={hhch_rec['pred_top5']}", flush=True)
    print(f"  [Cayman d8   ] 297/314={d8_rep['r297_314']:.3f} | Contrast(d9/d8)={contrast:.2f}x | Key={d8_rep['key_peaks']}", flush=True)

    out = {
        "max_dea": args.max_dea,
        "bep_params": bep_params,
        "v61_blind": {
            "mean_raw": round(float(np.mean(v61_raws)), 4), "median_raw": round(float(np.median(v61_raws)), 4),
            "mean_wcos": round(float(np.mean(v61_wcs)), 4), "median_wcos": round(float(np.median(v61_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1),
        },
        "d9_vs_d8": {"d9_297_314": d9_rat, "d8_297_314": d8_rep["r297_314"], "contrast": contrast},
        "cayman_d8_thco": d8_rep, "molecules": recs, "wall_sec": round(time.time() - t_all, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Unified v6.1 BEP report to {args.out_json} in {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
