"""
Direct Before/After Evaluation: De Novo V2 (FP + 64d Spectrum Stats) vs De Novo V1 (FP only).

Evaluated on the EXACT SAME 200 Double-Unseen Independent Test molecules (seed=42)
with ZERO candidate library, ZERO molecular formula, ZERO true MW!
Also reports an optional practical scenario where generated candidates are filtered by
exact nominal MW (when MW is known from MS), for comparison.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
V022_RUN_DIR = Path(
    r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\verification\v022_r04_full_continuation_20261014\run"
)
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from torch_geometric.loader import DataLoader

import run_full_feedback_off_experiment as FULL
from spectral_feedback_support.data import make_graph, split_for_smiles

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.denovo_smiles import FP2SmilesGRU, SmilesTokenizer
from inverse_ms.eval_denovo import mol_to_fp2214
from inverse_ms.eval_v022_rerank import (
    build_obs_spectra_1000,
    predict_inverse_ensemble,
    spectral_similarities,
)
from inverse_ms.features import extract_v2_domain
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates

RDLogger.DisableLog("rdApp.*")


def run_eval_v2(
    n_test: int = 200,
    n_samples: int = 128,
    temperature: float = 1.25,
    seed: int = 42,
    model_dir: str = r"D:\NExtIMS_scale\exp_denovo_v2",
    ckpt_name: str = "fp2smiles_gru_v2.pt",
    out_json: str = "results/inverse_ms/denovo_v2_verification.json",
    label: str = "De Novo V2",
):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_full = Path(r"D:\NExtIMS_scale\exp_full")
    exp_dn2 = Path(model_dir)
    cache_dir = r"D:\NExtIMS_scale\cache_full"

    print(f"=== {label} Verification (FP + 64d SpecStats, n_test={n_test}, K={n_samples}, T={temperature}) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    smiles_arr = meta["smiles"].values
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])

    du_test_all = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(du_test_all, size=min(n_test, len(du_test_all)), replace=False))

    # Stage 1: Inverse 256k 3-Arch Ensemble + 64-dim standardized spectrum stats
    p_pred = predict_inverse_ensemble(chosen, indptr, mz, intensity, exp_full, device)
    cal = np.load(exp_full / "ensemble_calibration.npz")
    bit_prior, bit_weight = cal["bit_prior"], cal["bit_weight"]
    dual_w = np.load(exp_full / "v022_dual_fusion_weights.npz")["weights"]
    scaler = np.load(exp_full / "v2_scaler.npz")

    # Compute 64-dim spectrum stats only for chosen queries
    sub_lens = np.array([int(indptr[i + 1] - indptr[i]) for i in chosen], dtype=np.int64)
    sub_indptr = np.zeros(len(chosen) + 1, dtype=np.int64)
    np.cumsum(sub_lens, out=sub_indptr[1:])
    sub_mz = np.concatenate([mz[indptr[i] : indptr[i + 1]] for i in chosen])
    sub_int = np.concatenate([intensity[indptr[i] : indptr[i + 1]] for i in chosen])
    X_sub = extract_v2_domain(sub_indptr, sub_mz, sub_int)
    raw_app_m = X_sub[:, -64] * 500.0  # apparent M+ (purely from spectrum)
    spec_stats = np.clip((X_sub[:, -64:] - scaler["x_mean"][:, -64:]) / scaler["x_std"][:, -64:], -8.0, 8.0).astype(np.float32)

    # Stage 2: De Novo V2 Generation
    t_gen = time.time()
    tok = SmilesTokenizer.load(str(exp_dn2 / "tokenizer.json"))
    decoder = FP2SmilesGRU(vocab_size=len(tok.vocab), fp_dim=2278, emb_dim=128, cond_dim=192, hidden_dim=384, num_layers=2).to(device)
    decoder.load_state_dict(torch.load(exp_dn2 / ckpt_name, map_location=device, weights_only=True))
    decoder.eval()

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    total_raw, total_valid = 0, 0
    per_query_cands = []
    unique_gen_smis: Dict[str, int] = {}

    for li in range(len(chosen)):
        cond_vec = np.concatenate([p_pred[li], spec_stats[li]], axis=0)[None, :]
        cond_t = torch.from_numpy(cond_vec).to(device)
        seq_ids, mean_lps = decoder.sample_batch(
            cond_t, tok.bos_id, tok.eos_id, n_samples=n_samples, max_len=92, temperature=temperature, top_p=0.95
        )
        seen_ik14: Dict[str, Dict] = {}
        for ids, lp in zip(seq_ids, mean_lps):
            total_raw += 1
            smi_raw = tok.decode(ids)
            if not smi_raw:
                continue
            mol = Chem.MolFromSmiles(smi_raw)
            if mol is None or mol.GetNumHeavyAtoms() < 3:
                continue
            total_valid += 1
            try:
                ik14 = Chem.MolToInchiKey(mol)[:14]
                can_smi = Chem.MolToSmiles(mol, canonical=True)
                formula = rdMolDescriptors.CalcMolFormula(mol)
                mw_gen = float(Descriptors.ExactMolWt(mol))
            except Exception:
                continue
            if ik14 not in seen_ik14 or float(lp) > seen_ik14[ik14]["dec_lp"]:
                seen_ik14[ik14] = {
                    "smi": can_smi,
                    "ik14": ik14,
                    "formula": formula,
                    "mw": mw_gen,
                    "fp": mol_to_fp2214(mol, mfg),
                    "dec_lp": float(lp),
                }
                if can_smi not in unique_gen_smis:
                    unique_gen_smis[can_smi] = len(unique_gen_smis)
        per_query_cands.append(list(seen_ik14.values()))

    valid_rate = total_valid / max(1, total_raw)
    avg_unique = float(np.mean([len(c) for c in per_query_cands]))
    print(
        f"  Generated {total_raw:,} SMILES in {time.time() - t_gen:.1f}s | "
        f"Valid Rate={valid_rate*100:.2f}% | Avg Unique Valid/Mol={avg_unique:.1f} (total unique={len(unique_gen_smis):,})"
    )
    del decoder
    torch.cuda.empty_cache()

    # Stage 3: EXP-V022/r04 Forward Verification
    t_fwd = time.time()
    state = torch.load(V022_RUN_DIR / "best_model.pth", map_location="cpu", weights_only=False)
    v022 = FULL.COMPONENT.ComponentModel(**state["model_config"]).to(device)
    v022.load_state_dict(state["model_state_dict"], strict=True)
    v022.eval()

    smi_list = list(unique_gen_smis.keys())
    graphs, valid_smis = [], []
    for smi in smi_list:
        try:
            graphs.append(make_graph(smi, sample_id=0))
            valid_smis.append(smi)
        except Exception:
            pass

    fwd_pred_map: Dict[str, np.ndarray] = {}
    loader = DataLoader(graphs, batch_size=48, shuffle=False, num_workers=0)
    ptr = 0
    with torch.no_grad(), FULL.COMPONENT.installed(FULL.RECIPE):
        for batch in loader:
            batch = batch.to(device)
            pred, _, _ = FULL.BASE.forward(v022, batch)
            for row in pred.detach().cpu().numpy().astype(np.float32):
                fwd_pred_map[valid_smis[ptr]] = row
                ptr += 1
    print(f"  EXP-V022/r04 predicted {len(fwd_pred_map):,} novel spectra in {time.time() - t_fwd:.1f}s")
    del v022
    torch.cuda.empty_cache()

    obs_specs = build_obs_spectra_1000(indptr, mz, intensity, chosen)
    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    modes = ("decoder_only", "inverse_fp", "closed_loop_dual", "closed_loop_dual_mw_known")
    stats = {
        m: {"exact1": [], "exact5": [], "exact10": [], "formula1": [], "tan1": [], "maccs1": [], "mw_mae": []}
        for m in modes
    }
    any_exact, max_tan_any = [], []
    examples = []

    for li, gi in enumerate(chosen):
        gi = int(gi)
        true_ik14 = str(meta.iloc[gi]["ik14"])
        true_formula = str(meta.iloc[gi]["formula"])
        true_smi = str(meta.iloc[gi]["smiles"])
        true_name = str(meta.iloc[gi]["name"])
        true_mw = float(meta.iloc[gi]["mw"])
        true_fp = y_all[gi]
        cands = per_query_cands[li]

        if not cands:
            any_exact.append(0.0)
            max_tan_any.append(0.0)
            for m in modes:
                for k in stats[m]:
                    stats[m][k].append(0.0)
            continue

        cand_fps = np.vstack([c["fp"] for c in cands])
        dec_lps = np.array([c["dec_lp"] for c in cands], dtype=np.float32)
        s_inv = score_candidates(p_pred[li], cand_fps, "bayesian_llr_full", bit_prior, bit_weight)

        obs = obs_specs[gi]
        c_raw = np.zeros(len(cands), dtype=np.float32)
        c_ss = np.zeros(len(cands), dtype=np.float32)
        c_log = np.zeros(len(cands), dtype=np.float32)
        for k, c in enumerate(cands):
            if c["smi"] in fwd_pred_map:
                c_raw[k], c_ss[k], c_log[k] = spectral_similarities(fwd_pred_map[c["smi"]], obs, mz_sqrt)

        if len(cands) >= 2:
            mat = np.column_stack([s_inv, c_raw, c_ss, c_log]).astype(np.float32)
            z_mat = (mat - mat.mean(axis=0, keepdims=True)) / (mat.std(axis=0, keepdims=True) + 1e-6)
            s_dual = z_mat @ dual_w
        else:
            s_dual = s_inv

        # Optional reference: when nominal MW is known (bonus for |mw_gen - true_mw| <= 1.5 Da)
        mw_errs = np.array([abs(c["mw"] - true_mw) for c in cands], dtype=np.float32)
        s_dual_mw = s_dual + np.where(mw_errs <= 1.5, 5.0, -0.05 * mw_errs)

        all_tans = [_binary_tanimoto_1_to_1(true_fp[:2048], c["fp"][:2048]) for c in cands]
        any_exact.append(1.0 if any(c["ik14"] == true_ik14 for c in cands) else 0.0)
        max_tan_any.append(float(max(all_tans)))

        score_map = {
            "decoder_only": dec_lps,
            "inverse_fp": s_inv,
            "closed_loop_dual": s_dual,
            "closed_loop_dual_mw_known": s_dual_mw,
        }
        for m in modes:
            order = np.argsort(-score_map[m])
            top1 = cands[int(order[0])]
            top5_iks = {cands[int(i)]["ik14"] for i in order[:5]}
            top10_iks = {cands[int(i)]["ik14"] for i in order[:10]}
            stats[m]["exact1"].append(1.0 if top1["ik14"] == true_ik14 else 0.0)
            stats[m]["exact5"].append(1.0 if true_ik14 in top5_iks else 0.0)
            stats[m]["exact10"].append(1.0 if true_ik14 in top10_iks else 0.0)
            stats[m]["formula1"].append(1.0 if top1["formula"] == true_formula else 0.0)
            stats[m]["tan1"].append(_binary_tanimoto_1_to_1(true_fp[:2048], top1["fp"][:2048]))
            stats[m]["maccs1"].append(_binary_tanimoto_1_to_1(true_fp[2048:], top1["fp"][2048:]))
            stats[m]["mw_mae"].append(abs(top1["mw"] - true_mw))

            if m == "closed_loop_dual" and (true_name.startswith("Ethyl tridecanoate") or (len(examples) < 10 and top1["ik14"] == true_ik14)):
                examples.append(
                    {
                        "name": true_name,
                        "true_formula": true_formula,
                        "true_smiles": true_smi,
                        "gen_formula": top1["formula"],
                        "gen_smiles": top1["smi"],
                        "exact_match": top1["ik14"] == true_ik14,
                        "ecfp4_tan": round(_binary_tanimoto_1_to_1(true_fp[:2048], top1["fp"][:2048]), 4),
                        "mw_err": round(abs(top1["mw"] - true_mw), 2),
                        "v022_cos": round(float(c_raw[int(order[0])]), 4),
                    }
                )

    print("\n=== De Novo V2 Results (Exact Same 200 Double-Unseen Test Mols as V1) ===")
    print(f"  Valid SMILES Rate : {valid_rate*100:.2f}% | Avg Unique Valid / Mol : {avg_unique:.1f}")
    print(f"  Oracle Any-in-{n_samples} Exact 2D Match : {np.mean(any_exact)*100:.2f}% | Max ECFP4 Tanimoto@K : {np.mean(max_tan_any):.4f}")
    summary = {
        "n_test": len(chosen),
        "n_samples": n_samples,
        "valid_smiles_rate": valid_rate,
        "avg_unique_valid": avg_unique,
        "oracle_any_exact_ik14": float(np.mean(any_exact)),
        "oracle_max_ecfp4_tan": float(np.mean(max_tan_any)),
        "modes": {},
        "examples": examples,
    }
    for m in modes:
        res_m = {k: float(np.mean(v)) for k, v in stats[m].items()}
        summary["modes"][m] = res_m
        print(
            f"  [{m:25s}] Exact Top-1={res_m['exact1']*100:5.2f}% | Top-5={res_m['exact5']*100:5.2f}% | "
            f"Formula@1={res_m['formula1']*100:5.2f}% | ECFP4 Tan@1={res_m['tan1']:.4f} | "
            f"MACCS Tan@1={res_m['maccs1']:.4f} | MW MAE={res_m['mw_mae']:.1f} Da"
        )

    print("\nSample V2 Recoveries (incl. Ethyl tridecanoate check!):")
    for ex in examples[:8]:
        tag = "EXACT" if ex["exact_match"] else f"TAN={ex['ecfp4_tan']:.2f}"
        print(
            f"  [{tag:8s}] {ex['name'][:34]:34s} | MW_err={ex['mw_err']:4.1f} | "
            f"True: {ex['true_smiles']} -> Gen: {ex['gen_smiles']} (V022={ex['v022_cos']:.3f})"
        )

    out_file = Path(out_json)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.25)
    parser.add_argument("--model-dir", default=r"D:\NExtIMS_scale\exp_denovo_v2")
    parser.add_argument("--ckpt-name", default="fp2smiles_gru_v2.pt")
    parser.add_argument("--out-json", default="results/inverse_ms/denovo_v2_verification.json")
    parser.add_argument("--label", default="De Novo V2")
    args = parser.parse_args()
    run_eval_v2(
        n_test=args.n_test,
        n_samples=args.n_samples,
        temperature=args.temperature,
        model_dir=args.model_dir,
        ckpt_name=args.ckpt_name,
        out_json=args.out_json,
        label=args.label,
    )
