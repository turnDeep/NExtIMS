"""
Step 2 (Part ③ + Forward Ensemble Verification):
  - Trains Model F5 (10,430d Topo-SwiGLU, 5 blocks, H=1536, strong regularization,
    full 242,656 Train spectra, up to 40 epochs with Early Stopping & EMA).
  - Evaluates the new 6-model & 7-model Forward Ensembles combining:
      F1 (ResNet 5k) + F2 (SwiGLU 5k) + F3 (TopoSwiGLU-Wide 10k) + F4 (TopoSwiGLU-Deep 10k)
      + F5 (TopoSwiGLU-5B 40ep) + Simple GINE (6.60M, 40ep) [+ EXP-V022/r04 GATv2]
    on the EXACT same 3,000 Val (weight tuning) & 5,000 strict Independent Test molecules!
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
V022_RUN_DIR = Path(
    r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\verification\v022_r04_full_continuation_20261014\run"
)
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from torch_geometric.loader import DataLoader

from inverse_ms.ablate_forward_gnn import ModularForwardGNN
from inverse_ms.train_forward_v085 import (
    BiDirCountFPModel,
    compute_metrics_batch,
    csr_to_dense_batch,
    predict_spectra_subset,
)
from inverse_ms.train_forward_v085_push import (
    BiDirTopoSwiGLU,
    evaluate_topo_model,
    predict_topo_subset,
    train_topo_model,
)
from inverse_ms.train_simple_gine_ep12 import build_store_parallel


@torch.no_grad()
def predict_gine_subset(model, store, device, batch_size=128) -> np.ndarray:
    model.eval()
    n = len(store)
    outs = []
    all_idx = np.arange(n, dtype=np.int64)
    for s in range(0, n, batch_size):
        b_idx = all_idx[s : s + batch_size]
        batch, _ = store.make_batch(b_idx, device)
        pred, _, _, _ = model(batch)
        p = pred / (torch.norm(pred, dim=-1, keepdim=True) + 1e-8)
        outs.append(p.cpu().numpy())
    return np.vstack(outs).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    spec_dir = Path(r"D:\NExtIMS_scale\cache_full")
    out_dir = Path(r"D:\NExtIMS_scale\exp_fwd_v085")
    gine_ckpt = Path(r"D:\NExtIMS_scale\exp_fwd_simple_gine\simple_gine_ep40.pt")

    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode="r")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode="r")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    exact_mw = np.load(cfp_dir / "exact_mw_f32.npy")
    splits = np.load(cfp_dir / "v022_splits.npy")
    meta = pd.read_parquet(spec_dir / "meta.parquet")
    spec = np.load(spec_dir / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles = meta["smiles"].values

    extra = np.load(cfp_dir / "extra_train_spectra.npz")
    tr_base = np.where(splits == "train")[0]
    va_idx = np.where(splits == "validation")[0]
    te_idx = np.where(splits == "test")[0]

    n_base_spec = len(indptr) - 1
    n_extra = len(extra["mol_idx"])
    comb_indptr = np.concatenate([indptr, extra["indptr"][1:] + indptr[-1]])
    comb_mz = np.concatenate([mz, extra["mz"]])
    comb_int = np.concatenate([intensity, extra["intensity"]])
    tr_mol_ids = np.concatenate([tr_base, extra["mol_idx"]])
    tr_spec_ids = np.concatenate([tr_base, np.arange(n_base_spec, n_base_spec + n_extra, dtype=np.int64)])

    # 1. Train Model F5: 5-block 10,430d SwiGLU (strong regularization, 40 epochs)
    m_f5, val_cos_f5 = train_topo_model(
        "ModelF5_TopoSwiGLU_5B_40ep",
        1536, 5, 0.28, 0.18, 1.2e-3, 2026,
        tr_mol_ids, tr_spec_ids, va_idx,
        fp_u8, topo_u8, desc_f32, exact_mw,
        comb_indptr, comb_mz, comb_int, indptr, mz, intensity,
        device=device, epochs=args.epochs, batch_size=args.batch_size, lr=1.3e-3,
        ckpt_path=str(out_dir / "model_f5_topo_swiglu_5b_40ep.pt"),
    )
    te_m_f5 = evaluate_topo_model(m_f5, te_idx, fp_u8, topo_u8, desc_f32, exact_mw, indptr, mz, intensity, device)
    print(f"  [ModelF5 Full Test n={len(te_idx):,}] Cosine={te_m_f5['cosine']:.5f} | Top5={te_m_f5['top5']:.4f} | Top10={te_m_f5['top10']:.4f} | Top20={te_m_f5['top20']:.4f}")

    # 2. Evaluate new 7-Model Ensemble on exact same 3k Val / 5k Test
    rng = np.random.default_rng(42)
    va_sub = np.sort(rng.choice(va_idx, size=3000, replace=False))
    te_sub = np.sort(rng.choice(te_idx, size=5000, replace=False))

    p5_va = predict_topo_subset(m_f5, va_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
    p5_te = predict_topo_subset(m_f5, te_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
    del m_f5; torch.cuda.empty_cache()

    def _load_and_pred(cls, kwargs, ckpt, is_topo):
        m = cls(**kwargs).to(device)
        m.load_state_dict(torch.load(out_dir / ckpt, map_location=device, weights_only=True))
        if is_topo:
            pv = predict_topo_subset(m, va_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
            pt = predict_topo_subset(m, te_sub, fp_u8, topo_u8, desc_f32, exact_mw, device)
        else:
            pv = predict_spectra_subset(m, va_sub, fp_u8, desc_f32, exact_mw, device)
            pt = predict_spectra_subset(m, te_sub, fp_u8, desc_f32, exact_mw, device)
        del m; torch.cuda.empty_cache()
        return pv, pt

    p1_va, p1_te = _load_and_pred(BiDirCountFPModel, dict(in_dim=5310, spec_dim=1000, hidden_dim=1536, n_blocks=4, block_type="resnet"), "model_f1_resnet.pt", False)
    p2_va, p2_te = _load_and_pred(BiDirCountFPModel, dict(in_dim=5310, spec_dim=1000, hidden_dim=1280, n_blocks=4, block_type="swiglu"), "model_f2_swiglu.pt", False)
    p3_va, p3_te = _load_and_pred(BiDirTopoSwiGLU, dict(in_dim=10430, spec_dim=1000, hidden_dim=1536, n_blocks=4), "model_f3_topo_swiglu_wide.pt", True)
    p4_va, p4_te = _load_and_pred(BiDirTopoSwiGLU, dict(in_dim=10430, spec_dim=1000, hidden_dim=1280, n_blocks=6), "model_f4_topo_swiglu_deep.pt", True)

    # Simple GINE (40 ep)
    va_store = build_store_parallel("Val3k", va_sub, smiles, n_workers=8)
    te_store = build_store_parallel("Test5k", te_sub, smiles, n_workers=8)
    m_gine = ModularForwardGNN(backbone="gine", hidden_dim=384, num_layers=8, num_heads=8, nl_mode="fixed", use_act=False, dropout=0.12).to(device)
    m_gine.load_state_dict(torch.load(gine_ckpt, map_location=device, weights_only=True))
    pg_va_raw = predict_gine_subset(m_gine, va_store, device)
    pg_te_raw = predict_gine_subset(m_gine, te_store, device)
    del m_gine; torch.cuda.empty_cache()

    # Align GINE predictions back to full va_sub / te_sub indices
    def align_store(sub_idx, store, arr):
        pos_map = {int(g): i for i, g in enumerate(sub_idx)}
        out = np.zeros((len(sub_idx), 1000), dtype=np.float32)
        for row_i, sid in enumerate(store.sid):
            out[pos_map[int(sid)]] = arr[row_i]
        return out

    pg_va = align_store(va_sub, va_store, pg_va_raw)
    pg_te = align_store(te_sub, te_store, pg_te_raw)

    # EXP-V022/r04 (14L GATv2)
    import run_full_feedback_off_experiment as FULL
    from spectral_feedback_support.data import make_graph

    state = torch.load(V022_RUN_DIR / "best_model.pth", map_location="cpu", weights_only=False)
    v022 = FULL.COMPONENT.ComponentModel(**state["model_config"]).to(device)
    v022.load_state_dict(state["model_state_dict"], strict=True)
    v022.eval()

    def infer_v022(indices):
        graphs, vpos = [], []
        for pos, gi in enumerate(indices):
            try:
                graphs.append(make_graph(str(smiles[gi]), sample_id=int(gi)))
                vpos.append(pos)
            except Exception:
                pass
        out = np.zeros((len(indices), 1000), dtype=np.float32)
        ptr = 0
        with torch.no_grad(), FULL.COMPONENT.installed(FULL.RECIPE):
            for batch in DataLoader(graphs, batch_size=48, shuffle=False):
                pred, _, _ = FULL.BASE.forward(v022, batch.to(device))
                p = pred.detach().cpu().numpy().astype(np.float32)
                p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
                for row in p:
                    out[vpos[ptr]] = row
                    ptr += 1
        return out

    pv_va = infer_v022(va_sub)
    pv_te = infer_v022(te_sub)
    del v022; torch.cuda.empty_cache()

    yt_va = csr_to_dense_batch(indptr, mz, intensity, va_sub)
    yt_va_n = yt_va / (np.linalg.norm(yt_va, axis=1, keepdims=True) + 1e-8)
    yt_te = csr_to_dense_batch(indptr, mz, intensity, te_sub)

    va_stack = [p1_va, p2_va, p3_va, p4_va, p5_va, pg_va, pv_va]
    te_stack = [p1_te, p2_te, p3_te, p4_te, p5_te, pg_te, pv_te]
    names = ["F1_ResNet", "F2_SwiGLU", "F3_TopoWide", "F4_TopoDeep", "F5_Topo5B_40ep", "SimpleGINE_40ep", "V022_GATv2"]

    def neg_val_cos(params):
        w = np.maximum(params[:7], 0.0)
        gamma = float(np.clip(params[7], 0.7, 1.5))
        if w.sum() < 1e-6:
            return 0.0
        w = w / w.sum()
        p = sum(wi * pi for wi, pi in zip(w, va_stack))
        p = np.power(np.maximum(p, 0.0), gamma)
        pn = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
        return -float(np.mean(np.sum(pn * yt_va_n, axis=1)))

    res_opt = minimize(neg_val_cos, np.array([0.06, 0.12, 0.18, 0.16, 0.22, 0.16, 0.10, 0.96]), method="Nelder-Mead", options={"maxiter": 1000})
    w7 = np.maximum(res_opt.x[:7], 0.0)
    w7 = w7 / w7.sum()
    g7 = float(np.clip(res_opt.x[7], 0.7, 1.5))

    def eval_np(p_pred):
        c, r5, r10, r20 = compute_metrics_batch(torch.from_numpy(p_pred), torch.from_numpy(yt_te))
        n = len(yt_te)
        return {"cosine": c / n, "top5": r5 / n, "top10": r10 / n, "top20": r20 / n}

    p_gine_only = eval_np(pg_te)
    p_7m_sh = eval_np(np.power(np.maximum(sum(wi * pi for wi, pi in zip(w7, te_stack)), 0.0), g7))

    print("\n=== Final 7-Model Forward Ensemble Results (Strict 5,000 Independent Test) ===")
    for nm, wi in zip(names, w7):
        print(f"  Weight {nm:16s}: {wi:.4f}")
    print(f"  gamma={g7:.4f} | Val Cosine (7-Model) = {-res_opt.fun:.5f}")
    print(f"  Simple GINE (40 ep, 6.60M) Only : Cosine={p_gine_only['cosine']:.5f} | Top5={p_gine_only['top5']:.4f} | Top10={p_gine_only['top10']:.4f} | Top20={p_gine_only['top20']:.4f}")
    print(f"  7-Model Ensemble + Sharpening   : Cosine={p_7m_sh['cosine']:.5f} | Top5={p_7m_sh['top5']:.4f} | Top10={p_7m_sh['top10']:.4f} | Top20={p_7m_sh['top20']:.4f}")

    np.savez_compressed(out_dir / "het7_weights.npz", weights=w7.astype(np.float32), gamma=np.array([g7], dtype=np.float32), names=np.array(names))
    summary = {
        "model_f5_val_cos": val_cos_f5,
        "model_f5_full_test": te_m_f5,
        "simple_gine_40ep_test5k": p_gine_only,
        "val_cos_7model": float(-res_opt.fun),
        "test5k_7model": p_7m_sh,
        "weights_7model": dict(zip(names, [float(x) for x in w7])),
        "gamma": g7,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open("results/inverse_ms/forward_7model_verification.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to results/inverse_ms/forward_7model_verification.json")


if __name__ == "__main__":
    main()
