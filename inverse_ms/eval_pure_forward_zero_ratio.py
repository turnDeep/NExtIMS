"""
Final Ratio-Free Architecture Verification: Clean Role Separation (ZERO Fusion Ratio!)
  - Retrieval & Seed Lookup : Peak2Graph-LI v3 (Inverse)
  - Exploration Beam        : Pareto Dual-Front (Top-2 Forward + Top-2 Inverse) + Layer 2 Tautomer Canonicalization
  - Final Ranking           : PURE SR-MGT Forward Physics ONLY (100% Forward, ZERO cross-model fusion ratio!)

Compares on the exact same candidate pools across ALL 3 benchmarks (0% PubChem, 0% Test Leak, 0 Domain Rules):
  - Ref_fixed_065_035   : Old manual fixed 0.65 * v1 + 0.35 * inv (reference only)
  - Pure_SRMGT_v1       : Single SR-MGT v1 forward cosine ONLY (0 fusion ratio!)
  - Pure_SRMGT_v1v2     : Averaged predicted spectrum 0.5*(pred_v1 + pred_v2) cosine ONLY (0 fusion ratio!)
  - Pure_SRMGT_v1v2_sym : Same pure forward v1+v2 with Layer 1 Symmetric Noise-Floor Alignment (0 fusion ratio!)

Benchmarks:
  1. BenchA-Clean   : 400 independent unseen NIST17 test molecules (clean)
  2. BenchA-RealSim : Exact same 400 unseen test molecules with simulated real GC-MS degradation
  3. BenchB-Real    : Real unseen Shimadzu GC-MS cannabinoids (d9-THCO & HHCH) — 100% PubChem-free!
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
from meta_io import load_meta
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from compare_ratio_free_a_vs_b import (
    canonicalize_tautomer,
    degrade_spectrum_realsim,
    dense_to_hybrid_peaks_single,
)
from eval_adaptive_scoring_3methods import TripleOracleExtractor
from eval_universal_graph_search import universal_atomic_neighbors
from train_rag_mol_editor import (
    Peak2GraphLIv3,
    RAGMolEditorTransformer,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
)
from train_srmgt_v2 import SRMGTForwardV2


def score_pure_forward(ext: TripleOracleExtractor, smis: List[str], obs_dense: np.ndarray, q_sg: np.ndarray, q_st: np.ndarray):
    ext.ensure_cached(smis)
    eps = 1e-8
    obs_rel = obs_dense / max(float(obs_dense.max()), eps)

    # Full (un-cut) normalized views
    on = obs_rel / (np.linalg.norm(obs_rel) + eps)
    os_ = np.sqrt(np.maximum(obs_rel, 0.0)) * ext.mz_sqrt
    osn = os_ / (np.linalg.norm(os_) + eps)
    ol = np.log1p(np.maximum(obs_rel, 0.0) * 100.0)
    oln = ol / (np.linalg.norm(ol) + eps)

    # Layer 1 symmetric noise-floor-aligned views
    nz = obs_rel[obs_rel > 0]
    floor = float(max(0.005, float(np.percentile(nz, 5)) if len(nz) > 0 else 0.005))
    obs_cut = np.where(obs_rel >= 0.8 * floor, obs_rel, 0.0)
    on_c = obs_cut / (np.linalg.norm(obs_cut) + eps)
    os_c = np.sqrt(np.maximum(obs_cut, 0.0)) * ext.mz_sqrt
    osn_c = os_c / (np.linalg.norm(os_c) + eps)
    ol_c = np.log1p(np.maximum(obs_cut, 0.0) * 100.0)
    oln_c = ol_c / (np.linalg.norm(ol_c) + eps)

    N = len(smis)
    f_v1 = np.full(N, -1.0, dtype=np.float32)
    f_v1v2 = np.full(N, -1.0, dtype=np.float32)
    f_v1v2_sym = np.full(N, -1.0, dtype=np.float32)
    inv_sc = np.full(N, -10.0, dtype=np.float32)

    for i, s in enumerate(smis):
        val = ext.cache.get(s, None)
        if val is None:
            continue
        p1, p2, mg, mt, _m0 = val
        p1r = p1 / max(float(p1.max()), eps)
        p2r = p2 / max(float(p2.max()), eps)
        pb = 0.5 * (p1r + p2r)

        r1, s1, l1 = ext._cos3(p1r, on, osn, oln)
        rb, sb, lb = ext._cos3(pb, on, osn, oln)
        pb_cut = np.where(pb >= 0.8 * floor, pb, 0.0)
        rc, sc, lc = ext._cos3(pb_cut, on_c, osn_c, oln_c)

        f_v1[i] = 0.35 * r1 + 0.35 * s1 + 0.30 * l1
        f_v1v2[i] = 0.35 * rb + 0.35 * sb + 0.30 * lb
        f_v1v2_sym[i] = 0.35 * rc + 0.35 * sc + 0.30 * lc
        inv_sc[i] = (ext.sg_w * float(np.dot(q_sg, mg)) + ext.sm_w * float((q_st @ mt.T).max(axis=-1).mean())) / (ext.sg_w + ext.sm_w)

    return {
        "Ref_fixed_065_035": 0.65 * f_v1 + 0.35 * inv_sc,
        "Pure_SRMGT_v1": f_v1,
        "Pure_SRMGT_v1v2": f_v1v2,
        "Pure_SRMGT_v1v2_sym": f_v1v2_sym,
        "inv": inv_sc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-v1-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--srmgt-v2-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v2_forward\srmgt_v2_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--sft-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_best.pt")
    parser.add_argument("--grpo-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_grpo_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor")
    parser.add_argument("--out-name", type=str, default="final_ratio_free_formula_diverse_verification.json")
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--ga-gens", type=int, default=2)
    parser.add_argument("--max-per-gen", type=int, default=160)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else torch.float16

    root = Path(args.data_root)
    cfp_dir, srmgt_dir = root / "cache_fwd_countfp", root / "cache_srmgt"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/3] Loading Dataset & Models ({device}, {amp_dtype}) ===")
    meta = load_meta(root / "cache_full")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    inv_splits = meta["split"].values
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    te_eval = np.where(inv_splits == "test")[0][: args.eval_n]

    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()
    for p in inv_model.parameters():
        p.requires_grad_(False)

    srmgt_v1 = SRMGTVerifier().to(device)
    srmgt_v1.load_state_dict(torch.load(args.srmgt_v1_ckpt, map_location=device, weights_only=True))
    srmgt_v1.eval()
    for p in srmgt_v1.parameters():
        p.requires_grad_(False)

    srmgt_v2 = SRMGTForwardV2().to(device)
    srmgt_v2.load_state_dict(torch.load(args.srmgt_v2_ckpt, map_location=device, weights_only=True))
    srmgt_v2.eval()
    for p in srmgt_v2.parameters():
        p.requires_grad_(False)

    ext = TripleOracleExtractor(srmgt_v1, srmgt_v2, inv_model, device, amp_dtype)

    mm = "r" if args.mmap else None
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy", mmap_mode=mm)
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy", mmap_mode=mm)
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")

    n_tr = len(tr_idx)
    tr_mg = torch.zeros((n_tr, 512), dtype=torch.float16, device=device)
    with torch.no_grad():
        for s in range(0, n_tr, 1024):
            e = min(n_tr, s + 1024)
            gi = tr_idx[s:e]
            mx = torch.cat([
                torch.log1p(torch.from_numpy(np.array(fp_u8[gi])).to(device).float()),
                torch.log1p(torch.from_numpy(np.array(topo_u8[gi])).to(device).float()),
                torch.from_numpy(desc_f32[gi]).to(device),
                torch.from_numpy(mol_formula[gi] / 20.0).to(device),
                torch.from_numpy((mol_m0[gi] / 500.0)[:, None]).to(device),
            ], dim=1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                mg, _ = inv_model.mol_enc(mx)
            tr_mg[s:e] = mg.half()
    del fp_u8, topo_u8

    ckpt_sft = torch.load(args.sft_ckpt, map_location=device, weights_only=False)
    tok = SmilesTokenizer(vocab=ckpt_sft["vocab"])
    max_len = 88
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids

    editors = []
    m_sft = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.10).to(device)
    m_sft.load_state_dict(ckpt_sft["state_dict"])
    m_sft.eval()
    editors.append(m_sft)
    if args.grpo_ckpt and Path(args.grpo_ckpt).exists():
        ckpt_grpo = torch.load(args.grpo_ckpt, map_location=device, weights_only=False)
        m_grpo = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.10).to(device)
        m_grpo.load_state_dict(ckpt_grpo["state_dict"])
        m_grpo.eval()
        editors.append(m_grpo)
    print(f"  Loaded {len(editors)} Editor(s) + SR-MGT v1 & v2 + Peak2Graph-LI v3")

    def generate_pareto_pool(obs_dense_1d: np.ndarray):
        obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
        q_pmz, q_pft, q_pmk = dense_to_hybrid_peaks_single(obs_norm)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            q_sg, q_st, q_aux = inv_model.spec_enc(
                torch.from_numpy(q_pmz[None]).to(device),
                torch.from_numpy(q_pft[None]).to(device),
                torch.from_numpy(q_pmk[None]).to(device),
                torch.from_numpy(obs_norm[None]).to(device),
            )
            top_tr_loc = torch.topk(torch.matmul(q_sg.float(), tr_mg.float().T).squeeze(0), k=4).indices.cpu().numpy()
        q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
        aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
        est_mw = estimate_mw_from_dense(obs_norm, aux_mw)

        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_norm[None], 4, axis=0)).to(device)
        s_den = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device)
        m_o_t = torch.full((4,), est_mw, dtype=torch.float32, device=device)
        m_s_t = torch.from_numpy(mol_m0[seed_gi]).to(device)

        uniq: Dict[str, str] = {}
        for ed in editors:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                r1_g = ed.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=True, n_samples=1)
                r1_s = ed.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=False, temperature=0.80, top_p=0.92, n_samples=8)
            for arr in (r1_g.cpu().numpy(), r1_s.cpu().numpy()):
                for row in arr:
                    res = canonicalize_tautomer(tok.decode(row.tolist()))
                    if res is not None and res[1] not in uniq:
                        uniq[res[1]] = res[0]

        if not uniq:
            return [], [], q_sg_np, q_st_np, est_mw

        # Formula-Diverse Pareto Dual-Front Beam (ZERO fusion ratio, ZERO domain rules!):
        # Pick up to 2 from Pure_SRMGT_v1 + up to 2 from Peak2Graph-LI v3 with at most 1 parent per molecular formula!
        expanded: Set[str] = set()
        form_cache: Dict[str, str] = {}
        for _gen in range(args.ga_gens):
            cands = list(uniq.values())
            iks = list(uniq.keys())
            sc = score_pure_forward(ext, cands, obs_norm, q_sg_np, q_st_np)
            for ik, sm in zip(iks, cands):
                if ik not in form_cache:
                    m_f = Chem.MolFromSmiles(sm)
                    form_cache[ik] = rdMolDescriptors.CalcMolFormula(m_f) if m_f is not None else ""
            parents = []
            used_forms: Set[str] = set()
            ord_f = np.argsort(-sc["Pure_SRMGT_v1"])
            ord_i = np.argsort(-sc["inv"])
            for ord_arr in (ord_f, ord_i):
                picked = 0
                for idx in ord_arr:
                    ik = iks[idx]
                    fm = form_cache[ik]
                    if ik not in expanded and fm not in used_forms:
                        parents.append((ik, cands[idx]))
                        expanded.add(ik)
                        used_forms.add(fm)
                        picked += 1
                    if picked >= 2:
                        break
            # Fallback if fewer than 4 distinct formulas exist
            if len(parents) < 4:
                for idx in ord_f:
                    ik = iks[idx]
                    if ik not in expanded:
                        parents.append((ik, cands[idx]))
                        expanded.add(ik)
                    if len(parents) >= 4:
                        break
            if not parents:
                break
            seen_iks = set(uniq.keys())
            new_pool: Dict[str, Tuple[str, float]] = {}
            for _pik, psmi in parents:
                for csmi, _cik, cmw in universal_atomic_neighbors(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    cres = canonicalize_tautomer(csmi)
                    if cres is None:
                        continue
                    tc_smi, tc_ik = cres
                    if tc_ik not in seen_iks and tc_ik not in new_pool:
                        new_pool[tc_ik] = (tc_smi, abs(cmw - est_mw))
            for tc_ik, (tc_smi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[: args.max_per_gen]:
                uniq[tc_ik] = tc_smi

        return list(uniq.keys()), list(uniq.values()), q_sg_np, q_st_np, est_mw

    m_names = ["Ref_fixed_065_035", "Pure_SRMGT_v1", "Pure_SRMGT_v1v2", "Pure_SRMGT_v1v2_sym"]

    def run_bench_a(label: str, degraded: bool):
        print(f"\n=== [2/3] {label} (n={len(te_eval)} Unseen Test, degraded={degraded}) ===")
        t_ev = time.time()
        rng_d = np.random.default_rng(777)
        stats = {m: {"exact": 0, "form": 0, "maccs": []} for m in m_names}
        pool_hits = 0

        for qi, gi in enumerate(te_eval):
            obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
            if degraded:
                obs = degrade_spectrum_realsim(obs, rng_d)
            iks, smis, q_sg, q_st, _emw = generate_pareto_pool(obs)

            t_res = canonicalize_tautomer(smiles_arr[gi])
            true_smi = t_res[0] if t_res else smiles_arr[gi]
            true_mol = Chem.MolFromSmiles(true_smi)
            true_ik = Chem.MolToInchiKey(true_mol)[:14]
            true_form = rdMolDescriptors.CalcMolFormula(true_mol)
            true_mac = MACCSkeys.GenMACCSKeys(true_mol)

            if not smis:
                for m in m_names:
                    stats[m]["maccs"].append(0.0)
                continue
            if true_ik in iks:
                pool_hits += 1
            sc = score_pure_forward(ext, smis, obs, q_sg, q_st)
            for m in m_names:
                bi = int(np.argmax(sc[m]))
                bm = Chem.MolFromSmiles(smis[bi])
                stats[m]["exact"] += int(iks[bi] == true_ik)
                stats[m]["form"] += int(rdMolDescriptors.CalcMolFormula(bm) == true_form)
                stats[m]["maccs"].append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(bm)))
            if (qi + 1) % 100 == 0:
                c = qi + 1
                print(
                    f"  {label} {c:3d}/{len(te_eval)} (Pool={pool_hits/c*100:.1f}%) | "
                    + " | ".join(f"{m}={stats[m]['exact']/c*100:.2f}%" for m in m_names)
                    + f" | {time.time()-t_ev:.0f}s"
                )

        n_ev = len(te_eval)
        out = {"n": n_ev, "pool_recall": pool_hits / n_ev, "methods": {}}
        for m in m_names:
            d = stats[m]
            out["methods"][m] = {
                "exact_top1": d["exact"] / n_ev,
                "formula_top1": d["form"] / n_ev,
                "maccs_tan1": float(np.mean(d["maccs"])),
            }
            print(f"  {label} | {m:20s} | Exact@1={d['exact']/n_ev*100:.2f}% | Form={d['form']/n_ev*100:.2f}% | MACCS={np.mean(d['maccs']):.4f}")
        return out

    res_clean = run_bench_a("BenchA-Clean", degraded=False)
    res_realsim = run_bench_a("BenchA-RealSim", degraded=True)

    SPEC1_PEAKS = [
        (39.00, 3.57), (41.00, 20.90), (42.05, 4.01), (43.00, 71.18), (44.00, 1.93), (53.05, 3.89), (55.05, 8.36),
        (65.05, 2.98), (67.05, 6.14), (69.10, 7.98), (77.05, 7.08), (79.10, 6.05), (81.10, 10.72), (91.05, 11.30),
        (93.05, 4.18), (95.10, 6.99), (105.10, 7.38), (107.10, 4.99), (109.10, 2.72), (115.05, 6.81), (119.10, 4.36),
        (121.10, 3.09), (128.10, 6.40), (129.10, 4.80), (131.10, 3.35), (133.10, 3.65), (141.10, 4.44), (145.10, 3.19),
        (147.10, 4.49), (153.10, 3.34), (161.10, 3.31), (165.10, 5.39), (173.10, 3.32), (174.10, 6.46), (175.10, 4.54),
        (187.10, 3.74), (193.10, 4.07), (201.10, 5.74), (213.05, 3.36), (217.10, 2.66), (228.15, 2.45), (231.15, 17.91),
        (232.15, 3.21), (243.15, 13.49), (244.15, 2.94), (257.15, 3.15), (258.20, 4.32), (271.20, 10.40), (272.20, 2.45),
        (285.20, 5.57), (296.25, 2.83), (297.25, 100.00), (298.25, 22.09), (299.25, 20.35), (300.20, 4.13), (313.25, 28.78),
        (314.25, 11.29), (315.25, 2.00), (341.25, 1.71), (356.25, 5.72), (357.25, 1.40),
    ]
    SPEC2_PEAKS = [
        (29.10, 19.08), (39.10, 5.09), (41.10, 40.44), (42.15, 3.79), (43.10, 55.32), (53.10, 5.70), (55.10, 26.32),
        (57.10, 6.21), (65.05, 3.74), (67.10, 12.42), (69.10, 21.81), (77.10, 9.44), (79.10, 10.50), (81.10, 20.27),
        (83.10, 3.64), (91.10, 13.55), (93.10, 11.70), (95.10, 10.77), (105.10, 5.44), (107.10, 14.04), (108.10, 4.22),
        (109.10, 15.01), (115.10, 6.14), (121.15, 19.54), (122.15, 5.10), (123.10, 25.67), (124.10, 9.67), (131.10, 4.56),
        (133.10, 4.53), (135.15, 6.63), (136.10, 29.97), (137.15, 13.87), (145.10, 4.51), (147.10, 9.66), (149.10, 13.53),
        (150.10, 10.28), (160.10, 5.73), (161.10, 10.08), (163.10, 7.93), (173.10, 5.32), (174.10, 7.80), (175.10, 7.30),
        (177.15, 4.10), (178.10, 4.00), (187.10, 4.68), (191.20, 8.74), (203.10, 5.49), (207.10, 60.07), (208.10, 9.13),
        (221.15, 5.59), (231.15, 6.47), (245.15, 22.31), (246.15, 4.58), (247.20, 16.54), (259.25, 10.39), (260.20, 100.00),
        (261.20, 20.74), (273.20, 12.64), (274.25, 7.83), (287.25, 83.59), (288.25, 29.32), (289.25, 4.72), (315.30, 6.59),
        (330.30, 62.95), (331.25, 14.69), (332.25, 1.97),
    ]
    real_cases = [
        ("delta9-THCO (C23H32O3, MW 356)", SPEC1_PEAKS, "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"),
        ("HHCH (C22H34O2, MW 330)", SPEC2_PEAKS, "CCCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)CC21"),
    ]
    bench_b = []
    print("\n=== [3/3] Benchmark B: Real Unseen Shimadzu GC-MS (PURE SR-MGT ZERO RATIO!) ===")
    for cname, plist, tsmi in real_cases:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        iks, smis, q_sg, q_st, _emw = generate_pareto_pool(obs)
        sc = score_pure_forward(ext, smis, obs, q_sg, q_st)

        t_res = canonicalize_tautomer(tsmi)
        tmol = Chem.MolFromSmiles(t_res[0] if t_res else tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)
        in_pool = (tik in iks)
        print(f"\n  Target: {cname} (Pool={len(smis)}, Exact-in-pool={in_pool})")
        case_out = {"target": cname, "pool_size": len(smis), "exact_in_pool": in_pool, "methods": {}}
        for m in m_names:
            order = np.argsort(-sc[m])
            exact_rank = int(np.where(np.array([iks[k] == tik for k in order]))[0][0]) + 1 if in_pool else -1
            top3 = []
            for rk, k in enumerate(order[:3], 1):
                mol = Chem.MolFromSmiles(smis[k])
                mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol))
                etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol))
                form = rdMolDescriptors.CalcMolFormula(mol)
                top3.append({"rank": rk, "smiles": smis[k], "formula": form, "score": float(sc[m][k]), "maccs": mtan, "ecfp4": etan, "exact": (iks[k] == tik)})
            case_out["methods"][m] = {"exact_rank": exact_rank, "top3": top3}
            t1 = top3[0]
            print(f"    {m:20s} | ExactRank={exact_rank:3d} | #1: {t1['formula']:10s} MACCS={t1['maccs']:.3f} ECFP4={t1['ecfp4']:.3f} {'EXACT #1!' if t1['exact'] else ''}")
        bench_b.append(case_out)

    summary = {
        "benchmark_a_clean": res_clean,
        "benchmark_a_realsim": res_realsim,
        "benchmark_b_real_gcms": bench_b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / args.out_name
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
