"""
Strictly SINGLE-MODEL Evaluation + 1-to-1 Causal RSE Ablation on Double-Unseen 400 + Real Shimadzu GC-MS:
  - Evaluates ONLY PureGraph-RSE-Single (11.9M, ZERO 10,430-dim FP, NO Triple/Multi ensemble!)
  - Compares:
      1. PureGraph-RSE-Single (RSE ON  = full cleavage-endpoint RSE + cation stability)
      2. PureGraph-RSE-Single (RSE OFF = exact 1-to-1 causal ablation zeroing rse_charge_proj & rse_cleave_proj)
    both in Pure Forward AND with aligned Peak2Graph-LI v3 (same-F & ALL-F), plus Real delta9-THCO & HHCH!
"""

import argparse
import json
import pickle
import sys
import time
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
import rank_v31
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_puregraph_spd_quantum import make_puregraph_batch, predict_smiles_puregraph
from train_puregraph_rse_single import PureGraphRSESingle
from train_srmgt_v8 import SRMGTv8DataStore
from train_srmgt_v3 import csr_to_dense_batch
from train_inverse_peak2graph_v3 import Peak2GraphLIv3
import eval_v33_bias_corrected_scorer as v33
from eval_srmgt_v4_on_pools import comp_score, eval_pure, eval_real_pure
from eval_puregraph_spd_on_pools import build_pg_pairwise_features


def eval_one_toggle(
    tag: str,
    use_rse: bool,
    model: PureGraphRSESingle,
    bde_t: BDETeacherGNN,
    rc_t: RadicalCationTeacherGNN,
    p2g: Peak2GraphLIv3,
    mol_embs: dict,
    obs_g: np.ndarray,
    obs_t: np.ndarray,
    sg: float,
    sm: float,
    store: SRMGTv8DataStore,
    va_idx: np.ndarray,
    indptr, mz, intensity,
    cache: dict,
    all_smis: list,
    device: torch.device,
    amp_dtype,
) -> dict:
    model.use_rse = use_rse
    model.eval()

    va_pred = np.zeros((len(va_idx), 1000), dtype=np.float32)
    va_true = np.zeros((len(va_idx), 1000), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(va_idx), 96):
            ed = min(len(va_idx), st + 96)
            b = make_puregraph_batch(store, va_idx[st:ed], device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                p = model(*b)
            pf = p.float().cpu().numpy()
            va_pred[st:ed] = pf / np.maximum(pf.max(axis=1, keepdims=True), 1e-8)
            tr = csr_to_dense_batch(indptr, mz, intensity, va_idx[st:ed])
            va_true[st:ed] = tr / np.maximum(tr.max(axis=1, keepdims=True), 1e-8)
    scale = rank_v31.fit_error_scale(
        [(va_true[i], va_pred[i], None) for i in range(len(va_idx)) if va_true[i].max() > 0 and va_pred[i].max() > 0]
    )

    t_p = time.time()
    pg_map = predict_smiles_puregraph(model, bde_t, rc_t, all_smis, device, amp_dtype)
    print(f"  [{tag}] Predicted {len(pg_map):,} SMILES in {time.time()-t_p:.1f}s", flush=True)

    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in cache[sk]:
            r["pg"] = np.stack([pg_map.get(s, np.zeros(1000, dtype=np.float32)) for s in r["smiles"]]).astype(np.float32)

    # Real GC-MS diagnostics (including delta9 vs delta8 297/314 ratio!)
    d9_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21"
    p_iso = predict_smiles_puregraph(model, bde_t, rc_t, [d9_smi, d8_smi], device, amp_dtype)
    r9 = float(p_iso[d9_smi][296] / max(p_iso[d9_smi][313], 1e-8))
    r8 = float(p_iso[d8_smi][296] / max(p_iso[d8_smi][313], 1e-8))

    real_diag = []
    for r in cache["real_records"]:
        ti = r["ids"].index(r["truth_ik"])
        obs = v33._unit(r["obs"])
        pr = v33._unit(r["pg"][ti])
        rcos = float(np.dot(obs, pr) / (np.linalg.norm(obs) * np.linalg.norm(pr) + 1e-8))
        real_diag.append({"name": r["name"], "raw_cosine": round(rcos, 4)})

    pure = eval_pure(cache["test_records"], lambda r: comp_score(r["obs"], r["pg"]))
    real_pure = eval_real_pure(cache["real_records"], lambda r: comp_score(r["obs"], r["pg"]))
    print(
        f"  [{tag} PURE SINGLE] Exact@1={pure['hits']}/400 ({pure['exact_top1']*100:.2f}%) | Top3={pure['top3']*100:.2f}% "
        f"| d9/d8_297_314={r9:.4f}/{r8:.4f} ({r9/max(r8,1e-6):.2f}x) | Real={[(x['name'].split()[0], x['rank']) for x in real_pure]}",
        flush=True,
    )

    # Aligned Peak2Graph-LI v3 bias-corrected reranking (Single model only!)
    all_pred, rec_refs = [], []
    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in cache[sk]:
            all_pred.append(r["pg"])
            rec_refs.append((r, len(r["smiles"])))
    pred_g, pred_t = v33.encode_spectra_p2g(p2g, np.vstack(all_pred), device, amp_dtype)
    off = 0
    for idx_r, (r, nc) in enumerate(rec_refs):
        zm_g = np.zeros((nc, 512), dtype=np.float32)
        zm_t = np.zeros((nc, 8, 96), dtype=np.float32)
        for ci, smi in enumerate(r["smiles"]):
            if smi in mol_embs:
                zm_g[ci], zm_t[ci] = mol_embs[smi][0].astype(np.float32), mol_embs[smi][1].astype(np.float32)
        og, om, oc = v33.compute_p2g_sim_matrix(obs_g[idx_r : idx_r + 1], obs_t[idx_r : idx_r + 1], zm_g, zm_t, sg, sm)
        pg_, pm_, pc = v33.compute_p2g_sim_matrix(pred_g[off : off + nc], pred_t[off : off + nc], zm_g, zm_t, sg, sm)
        off += nc
        r["p2g_raw_pg_single"] = oc[0].astype(np.float32)
        r["p2g_debias_pg_single"] = (oc[0] - pc.mean(axis=0)).astype(np.float32)
        r["p2g_debias_g_pg_single"] = (og[0] - pg_.mean(axis=0)).astype(np.float32)
        r["p2g_debias_m_pg_single"] = (om[0] - pm_.mean(axis=0)).astype(np.float32)
        r["p2g_self_gap_pg_single"] = (oc[0] - np.diag(pc)).astype(np.float32)

    reranked = {}
    for all_f in (False, True):
        label = f"{tag} Single ({'ALL-F' if all_f else 'same-F'})"
        pools = {
            sk: [build_pg_pairwise_features(r, scale, "pg_single", allow_all_formulas=all_f) for r in cache[sk]]
            for sk in ("fit_records", "gate_records", "test_records", "real_records")
        }
        res = v33.tune_and_eval_v33(label, pools["fit_records"], pools["gate_records"], pools["test_records"], pools["real_records"], ridge=0.25)
        reranked[label] = res
        r_str = " | ".join(f"{x['name'].split()[0]}:{'#1' if x['selected_exact'] else 'MISS'}" for x in res["real_gcms"])
        print(
            f"  [{label:34s}] Base={res['baseline_hits']}/400 ({res['baseline_exact_top1']*100:5.2f}%) -> "
            f"{res['reranked_hits']:3d}/400 ({res['reranked_exact_top1']*100:5.2f}%, {res['delta_pt']:+5.2f}pt, +{res['gains']}/-{res['losses']}) "
            f"| InPool@1={res['in_pool_top1']*100:5.2f}% | Real: {r_str}",
            flush=True,
        )

    return {
        "real_diag": real_diag,
        "delta9_297_314_ratio": round(r9, 4),
        "delta8_297_314_ratio": round(r8, 4),
        "d9_d8_contrast": round(r9 / max(r8, 1e-6), 2),
        "pure_single": pure,
        "real_pure": real_pure,
        "reranked_single": reranked,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--ckpt", type=str, default=r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--pools-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_puregraph_rse\puregraph_rse_single_eval.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"=== [Strictly SINGLE-MODEL Eval + 1-to-1 RSE Causal Ablation] ({device}) ===", flush=True)

    with open(args.pools_cache, "rb") as f:
        cache = pickle.load(f)

    root = Path(args.data_root)
    store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
    splits_arr = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
    va_idx = np.sort(np.random.default_rng(7).choice(np.where((splits_arr == "validation") & (store.mol_valid > 0))[0], size=2000, replace=False))

    model = PureGraphRSESingle(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))

    all_smis = sorted({s for sk in ("fit_records", "gate_records", "test_records", "real_records") for r in cache[sk] for s in r["smiles"]})

    p2g = Peak2GraphLIv3().to(device)
    p2g.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    p2g.eval()
    mol_embs = v33.encode_all_molecules_p2g(p2g, all_smis, device, amp_dtype)
    obs_specs = np.stack([r["obs"] for sk in ("fit_records", "gate_records", "test_records", "real_records") for r in cache[sk]])
    obs_g, obs_t = v33.encode_spectra_p2g(p2g, obs_specs, device, amp_dtype)
    sg = float(p2g.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm = float(p2g.log_scale_m.exp().clamp(8.0, 28.0).item())

    res_on = eval_one_toggle("RSE-ON", True, model, bde_t, rc_t, p2g, mol_embs, obs_g, obs_t, sg, sm, store, va_idx, indptr, mz, intensity, cache, all_smis, device, amp_dtype)
    res_off = eval_one_toggle("RSE-OFF", False, model, bde_t, rc_t, p2g, mol_embs, obs_g, obs_t, sg, sm, store, va_idx, indptr, mz, intensity, cache, all_smis, device, amp_dtype)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "rse_on": res_on,
        "rse_off_causal_ablation": res_off,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Strictly SINGLE-MODEL RSE evaluation to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
