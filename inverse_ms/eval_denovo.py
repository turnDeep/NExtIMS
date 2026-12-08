"""
Library-Free De Novo Chemical Structure Elucidation & Closed-Loop Verification.

Zero candidate library, zero molecular formula, zero MW given to the model!
Pipeline for each Double-Unseen Independent Test spectrum (Inv=test & EXP-V022=test):
  1. Stage 1 (Inverse 256k 3-Arch Ensemble): Spectrum -> Predicted 2,214-bit FP prob p_hat
  2. Stage 2 (De Novo FP2SmilesGRU): p_hat -> Generate K=64 novel SMILES from scratch
  3. RDKit Validation & Deduplication (by 2D InChIKey[:14])
  4. Stage 3 (Closed-Loop Verification & Ranking) comparing 3 modes:
     - Mode 1 (Decoder Only): Rank generated molecules by decoder log-probability
     - Mode 2 (Inverse FP Rerank): Compute actual 2,214-bit FP of each generated molecule
       and rank by Weighted Full Bayesian LLR against p_hat
     - Mode 3 (Closed-Loop Dual + EXP-V022/r04): Predict EI-MS spectrum of each generated
       novel molecule with EXP-V022/r04 (51.96M GATv2) and fuse Inverse FP + Forward Spectrum
       Cosine (Raw + Log) using the validation-tuned Dual weights!

Reports standard MassSpecGym / MSNovelist De Novo metrics:
  - Valid SMILES rate & Unique valid molecules per spectrum
  - Exact 2D Structure Recovery (IK14 Match): Top-1, Top-5, Top-10, Any-in-K
  - Exact Molecular Formula Recovery (Top-1) — without ever being given the formula!
  - Mean Structural Similarity: ECFP4 Tanimoto@1, MACCS Tanimoto@1, Max Tanimoto@K
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from torch_geometric.loader import DataLoader

import run_full_feedback_off_experiment as FULL
from spectral_feedback_support.data import make_graph, split_for_smiles

from inverse_ms.build_full_dataset import load_full_dataset
from inverse_ms.denovo_smiles import FP2SmilesGRU, SmilesTokenizer
from inverse_ms.eval_v022_rerank import (
    build_obs_spectra_1000,
    predict_inverse_ensemble,
    spectral_similarities,
)
from inverse_ms.metrics import _binary_tanimoto_1_to_1, score_candidates

RDLogger.DisableLog("rdApp.*")


def mol_to_fp2214(mol: Chem.Mol, mfg) -> np.ndarray:
    ecfp = mfg.GetFingerprintAsNumPy(mol).astype(np.uint8)
    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    maccs = np.zeros(166, dtype=np.uint8)
    for b in maccs_bv.GetOnBits():
        if 1 <= b <= 166:
            maccs[b - 1] = 1
    return np.concatenate([ecfp, maccs])


def run_denovo_verification(
    n_test: int = 200,
    n_samples: int = 64,
    temperature: float = 0.85,
    seed: int = 42,
):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_full = Path(r"D:\NExtIMS_scale\exp_full")
    exp_dn = Path(r"D:\NExtIMS_scale\exp_denovo")
    cache_dir = r"D:\NExtIMS_scale\cache_full"

    print(f"=== Library-Free De Novo Verification (n_test={n_test}, K={n_samples} samples/mol) ===")
    meta, indptr, mz, intensity, y_all = load_full_dataset(cache_dir)
    smiles_arr = meta["smiles"].values
    inv_splits = meta["split"].values
    v022_splits = np.array([split_for_smiles(str(s), 42, 0.1, 0.1) for s in smiles_arr])

    # Strictly Double-Unseen Independent Test molecules (Inv=test & V022=test)
    du_test_all = np.where((inv_splits == "test") & (v022_splits == "test"))[0]
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(du_test_all, size=min(n_test, len(du_test_all)), replace=False))
    print(f"Selected {len(chosen)} Double-Unseen Independent Test molecules (from {len(du_test_all)} total).")

    # Stage 1: Inverse 256k 3-Arch Ensemble -> predicted 2,214-bit FP probabilities
    print("\n[Stage 1] Predicting 2,214-bit FP from Mass Spectra alone...")
    p_pred = predict_inverse_ensemble(chosen, indptr, mz, intensity, exp_full, device)
    cal = np.load(exp_full / "ensemble_calibration.npz")
    bit_prior, bit_weight = cal["bit_prior"], cal["bit_weight"]
    dual_w = np.load(exp_full / "v022_dual_fusion_weights.npz")["weights"]

    # Stage 2: De Novo SMILES Generation via FP2SmilesGRU (zero candidate library!)
    print(f"\n[Stage 2] Generating {n_samples} novel SMILES per spectrum with FP2SmilesGRU...")
    t_gen = time.time()
    tok = SmilesTokenizer.load(str(exp_dn / "tokenizer.json"))
    decoder = FP2SmilesGRU(vocab_size=len(tok.vocab), fp_dim=2214, emb_dim=128, cond_dim=192, hidden_dim=384, num_layers=2).to(device)
    decoder.load_state_dict(torch.load(exp_dn / "fp2smiles_gru.pt", map_location=device, weights_only=True))
    decoder.eval()

    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    total_raw = 0
    total_valid = 0
    per_query_cands = []  # List of lists of dicts: {smi, ik14, formula, fp, dec_lp}
    unique_gen_smis: Dict[str, int] = {}

    for li, gi in enumerate(chosen):
        fp_t = torch.from_numpy(p_pred[li : li + 1]).to(device)
        seq_ids, mean_lps = decoder.sample_batch(
            fp_t, tok.bos_id, tok.eos_id, n_samples=n_samples, max_len=92, temperature=temperature, top_p=0.95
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
            except Exception:
                continue
            if ik14 not in seen_ik14 or float(lp) > seen_ik14[ik14]["dec_lp"]:
                fp_vec = mol_to_fp2214(mol, mfg)
                seen_ik14[ik14] = {
                    "smi": can_smi,
                    "ik14": ik14,
                    "formula": formula,
                    "fp": fp_vec,
                    "dec_lp": float(lp),
                }
                if can_smi not in unique_gen_smis:
                    unique_gen_smis[can_smi] = len(unique_gen_smis)

        cands = list(seen_ik14.values())
        per_query_cands.append(cands)

    valid_rate = total_valid / max(1, total_raw)
    avg_unique = float(np.mean([len(c) for c in per_query_cands]))
    print(
        f"  Generated {total_raw:,} SMILES in {time.time() - t_gen:.1f}s | "
        f"Valid Rate={valid_rate*100:.2f}% | Avg Unique Valid Molecules/Spectrum={avg_unique:.1f} "
        f"(total unique={len(unique_gen_smis):,})"
    )
    del decoder
    torch.cuda.empty_cache()

    # Stage 3: EXP-V022/r04 Closed-Loop Forward Spectrum Prediction on all generated novel molecules
    print(f"\n[Stage 3] Running EXP-V022/r04 Forward Verification on {len(unique_gen_smis):,} generated molecules...")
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

    # Evaluate 3 ranking modes over the library-free generated candidates
    modes = ("decoder_only", "inverse_fp", "closed_loop_dual")
    stats = {
        m: {"exact1": [], "exact5": [], "exact10": [], "formula1": [], "tan1": [], "maccs1": []}
        for m in modes
    }
    any_exact = []
    max_tan_any = []
    examples = []

    for li, gi in enumerate(chosen):
        gi = int(gi)
        true_ik14 = str(meta.iloc[gi]["ik14"])
        true_formula = str(meta.iloc[gi]["formula"])
        true_smi = str(meta.iloc[gi]["smiles"])
        true_name = str(meta.iloc[gi]["name"])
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

        all_tans = [_binary_tanimoto_1_to_1(true_fp[:2048], c["fp"][:2048]) for c in cands]
        any_exact.append(1.0 if any(c["ik14"] == true_ik14 for c in cands) else 0.0)
        max_tan_any.append(float(max(all_tans)))

        score_map = {"decoder_only": dec_lps, "inverse_fp": s_inv, "closed_loop_dual": s_dual}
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

            if m == "closed_loop_dual" and len(examples) < 12:
                t1 = _binary_tanimoto_1_to_1(true_fp[:2048], top1["fp"][:2048])
                if top1["ik14"] == true_ik14 or t1 >= 0.75:
                    examples.append(
                        {
                            "name": true_name,
                            "true_formula": true_formula,
                            "true_smiles": true_smi,
                            "gen_formula": top1["formula"],
                            "gen_smiles": top1["smi"],
                            "exact_match": top1["ik14"] == true_ik14,
                            "ecfp4_tan": round(t1, 4),
                            "v022_cos": round(float(c_raw[int(order[0])]), 4),
                        }
                    )

    print("\n=== Library-Free De Novo Results (Double-Unseen Test, ZERO library / ZERO formula / ZERO MW) ===")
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
            f"  [{m:16s}] Exact Top-1={res_m['exact1']*100:5.2f}% | Top-5={res_m['exact5']*100:5.2f}% | "
            f"Top-10={res_m['exact10']*100:5.2f}% | Formula@1={res_m['formula1']*100:5.2f}% | "
            f"ECFP4 Tan@1={res_m['tan1']:.4f} | MACCS Tan@1={res_m['maccs1']:.4f}"
        )

    print("\nSample Library-Free De Novo Recoveries (Closed-Loop Dual):")
    for ex in examples[:6]:
        tag = "EXACT" if ex["exact_match"] else f"TAN={ex['ecfp4_tan']:.2f}"
        print(f"  [{tag:8s}] {ex['name'][:36]:36s} | True: {ex['true_smiles']} -> Gen: {ex['gen_smiles']} (V022 cos={ex['v022_cos']:.3f})")

    out_file = Path("results/inverse_ms/denovo_verification.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.85)
    args = parser.parse_args()
    run_denovo_verification(n_test=args.n_test, n_samples=args.n_samples, temperature=args.temperature)
