r"""
Phase C — Stage 2: Train Scaled GraphDiffRRKM-64 (~95k params) on 2,000 Zero-Leak Stratified 6-Mechanism DAGs
  and Evaluate 100% BLIND on the Fixed Phase B 50-Molecule Benchmark (+ Real d9-THCO, HHCH, Cayman d8-THCO)!
"""

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from train_eval_diffrrkm_v2 import prepack_dag_for_torch, spectral_loss
from train_eval_graph_diffrrkm import GraphDiffRRKM, smiles_to_graph_tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags.pkl")
    ap.add_argument("--bench-pkl", default=r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags.pkl")
    ap.add_argument("--out-ckpt", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_phasec_2000mols.pt")
    ap.add_argument("--out-json", default=r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_phasec_2000mols_report.json")
    ap.add_argument("--g-dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--reg-lambda", type=float, default=0.025)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)

    with open(args.train_pkl, "rb") as f:
        trn_db = pickle.load(f)
    with open(args.bench_pkl, "rb") as f:
        bench_db = pickle.load(f)

    E_grid_np = np.linspace(0.25, 16.0, 100).astype(np.float32)
    E_grid = torch.from_numpy(E_grid_np)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)

    def _pack(d: dict) -> dict:
        pm = prepack_dag_for_torch(d, E_grid_np)
        pm["graph"] = smiles_to_graph_tensors(d["smi"])
        return pm

    trn_all = [_pack(d) for d in trn_db.values() if d.get("edges")]
    bench50 = [_pack(d) for d in bench_db.values() if d["split"] == "bench50"]
    d8_pm = _pack(bench_db["Ref_d8_THCO"]) if "Ref_d8_THCO" in bench_db else None

    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(trn_all))
    n_val = max(100, len(trn_all) // 10)
    val_mols = [trn_all[i] for i in perm[:n_val]]
    trn_mols = [trn_all[i] for i in perm[n_val:]]

    model = GraphDiffRRKM(edge_dim=28, g_dim=args.g_dim, dropout=0.15)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"=== [Phase C: GraphDiffRRKM-{args.g_dim} ({n_params:,} params)] Train={len(trn_mols)} | IntVal={len(val_mols)} | BlindBench={len(bench50)} ===", flush=True)

    def _eval_set(mset):
        model.eval()
        raws, wcs = [], []
        with torch.no_grad():
            for pm in mset:
                sp, _ = model.forward_dag(pm, E_grid)
                _, c, wc = spectral_loss(sp, pm["obs"], mz_w)
                raws.append(c); wcs.append(wc)
        return raws, wcs

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-3)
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

        if ep % 3 == 0 or ep == args.epochs:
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
    pa_rep = json.loads(Path(r"D:\NExtIMS_scale\exp_qet_xtb\graph_diffrrkm_500mols_report.json").read_text(encoding="utf-8"))
    pa_by_id = {m["id"]: m for m in pa_rep["molecules"]}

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
                "pa_raw": pa_by_id[pm["id"]]["raw"], "pc_raw": round(c, 4),
                "pa_wcos": pa_by_id[pm["id"]]["wcos"], "pc_wcos": round(wc, 4),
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

    pc_raws = [r["pc_raw"] for r in recs]
    pc_wcs = [r["pc_wcos"] for r in recs]
    bp_hits = sum(1 for r in recs if r["obs_bp"] == r["pred_bp"])
    mp_mae = float(np.mean([abs(r["m_plus_obs"] - r["m_plus_pred"]) for r in recs]))
    wins = sum(1 for r in recs if r["pc_raw"] > r["pa_raw"] + 1e-4)
    losses = sum(1 for r in recs if r["pc_raw"] < r["pa_raw"] - 1e-4)

    print("\n=== [Phase C (2,000-Mol GraphDiffRRKM-64) vs Phase A (450-Mol) — 100% BLIND 50 MOLS] ===", flush=True)
    print(f"  Phase A (450 mols)  | MeanRaw=0.5808 (Med=0.5714) | MeanWCos=0.6186 (Med=0.6363) | BP=19/50 | M+._MAE=21.7", flush=True)
    print(f"  Phase C ({len(trn_mols):4d} mols) | MeanRaw={np.mean(pc_raws):.4f} (Med={np.median(pc_raws):.4f}) | MeanWCos={np.mean(pc_wcs):.4f} (Med={np.median(pc_wcs):.4f}) | BP={bp_hits}/50 | M+._MAE={mp_mae:.1f} | W/L={wins}/{losses}", flush=True)

    by_cls = defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    cls_sum = {}
    for k in sorted(by_cls):
        rs = by_cls[k]
        print(f"  {k:18s} (n={len(rs):2d}) | Raw: {np.mean([x['pa_raw'] for x in rs]):.4f} -> {np.mean([x['pc_raw'] for x in rs]):.4f} | WCos: {np.mean([x['pa_wcos'] for x in rs]):.4f} -> {np.mean([x['pc_wcos'] for x in rs]):.4f}", flush=True)
        cls_sum[k] = {
            "pa_raw": round(float(np.mean([x["pa_raw"] for x in rs])), 4),
            "pc_raw": round(float(np.mean([x["pc_raw"] for x in rs])), 4),
            "pa_wcos": round(float(np.mean([x["pa_wcos"] for x in rs])), 4),
            "pc_wcos": round(float(np.mean([x["pc_wcos"] for x in rs])), 4),
        }

    for r in recs:
        if r["id"] in ("Real_d9_THCO", "Real_HHCH"):
            print(f"  [{r['id']}] Raw={r['pc_raw']:.4f} WCos={r['pc_wcos']:.4f} | Pred={r['pred_top5']}", flush=True)
    if d8_rep:
        print(f"  [Cayman d8-THCO] Top-10={d8_rep['top10']} | Key={d8_rep['key_peaks']}", flush=True)

    out = {
        "n_params": n_params, "n_train": len(trn_mols), "n_int_val": len(val_mols),
        "phasec_blind": {
            "mean_raw": round(float(np.mean(pc_raws)), 4), "median_raw": round(float(np.median(pc_raws)), 4),
            "mean_wcos": round(float(np.mean(pc_wcs)), 4), "median_wcos": round(float(np.median(pc_wcs)), 4),
            "bp_hits": bp_hits, "m_plus_mae": round(mp_mae, 1), "wins_vs_phasea": wins, "losses_vs_phasea": losses,
        },
        "by_class": cls_sum, "cayman_d8_thco": d8_rep, "molecules": recs, "wall_sec": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Phase C report to {args.out_json} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
