r"""
NExtIMS v3.1 Pairwise Discriminative-Peak Reranker — Strict Zero-Leak Verification
==================================================================================
Trains & evaluates `rank_v31.py` (Peak Reliability Weighting w_m = V_m / (V_m + U_m)
+ Cauchy Robust Residual + 5-Param Convex Bradley-Terry + Conservative Margin Gate)
on ACTUAL v3.0 generated candidate pools with 100% strict partition separation:

  1. Error-Scale Calibration (50 bins):
       1,000 held-out SR-MGT-unseen molecules from (meta['split']=='train' & v022_splits=='validation')
  2. Bradley-Terry Pairwise Fit (fit):
       200 actual v3.0 pools from Double-Unseen Val (meta['split']=='val' & v022_splits=='validation')[:200]
  3. Conservative Margin Gate Tuning (tune_gate):
       150 separate actual v3.0 pools from Double-Unseen Val [200:350]
  4. Final Blind Evaluation (evaluate):
       - Exact same Double-Unseen 400 Test (meta['split']=='test' & v022_splits=='test', seed=42)
       - Real Unseen Shimadzu GC-MS (delta9-THCO & HHCH)

Compares `same_formula=True` vs `same_formula=False` and `dual (v1+v2)` vs `single (v1)` on identical pools!
Caches generated pools to D:\NExtIMS_scale\exp_nextims_v31\ so interrupted runs resume cleanly.
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if os.path.isdir(PYLIBS) and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

import rank_v31 as R
from compare_ratio_free_a_vs_b import canonicalize_tautomer, dense_to_hybrid_peaks_single
from plausibility_critic import load_plausibility_critic
from train_nextims_v3_from_scratch import (
    REAL_CASES,
    ChimeraMolSynthesizer,
    Spec2FormulaNet,
    TripleOracleEngine,
    regio_safe_neighbors,
)
from train_rag_mol_editor import (
    Peak2GraphLIv3,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
)
from train_srmgt_v2 import SRMGTForwardV2


def generate_v30_pool_record(
    obs_dense_1d: np.ndarray,
    true_smi: Optional[str],
    s2f: Spec2FormulaNet,
    synth: ChimeraMolSynthesizer,
    tok: SmilesTokenizer,
    inv_model: Peak2GraphLIv3,
    oracle: TripleOracleEngine,
    tr_idx: np.ndarray,
    tr_tok: np.ndarray,
    tr_mg: torch.Tensor,
    mol_m0: np.ndarray,
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    device: torch.device,
    amp_dtype,
    keep_top_m: int = 32,
) -> Dict:
    """
    Runs the EXACT v3.0 candidate generator (Spec2Formula + Chimera R1/R2 + RegioPlausibleExplorer)
    and returns a compact record containing the union of Top-M candidates by Dual & v1 (plus truth if in pool)
    along with their SR-MGT v1/v2 predicted spectra, formulas, and neural-origin flags!
    """
    obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
    obs_t1 = torch.from_numpy(obs_norm[None]).to(device)

    top_forms = s2f.predict_top_formulas(obs_t1, beam_size=8, top_k=5)
    q_pmz, q_pft, q_pmk = dense_to_hybrid_peaks_single(obs_norm)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        q_sg, q_st, q_aux = inv_model.spec_enc(
            torch.from_numpy(q_pmz[None]).to(device),
            torch.from_numpy(q_pft[None]).to(device),
            torch.from_numpy(q_pmk[None]).to(device),
            obs_t1,
        )
        top4_loc = torch.topk(torch.matmul(q_sg.float(), tr_mg.float().T).squeeze(0), k=4).indices.cpu().numpy()
    q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
    aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
    est_mw = estimate_mw_from_dense(obs_norm, aux_mw)
    if top_forms:
        f0 = top_forms[0][0]
        f0_mw = float(12*f0[0] + f0[1] + 14*f0[2] + 16*f0[3] + 19*f0[4] + 31*f0[5] + 32*f0[6] + 35*f0[7] + 79*f0[8] + 127*f0[9] + 28*f0[10] + 11*f0[11])
        if 40.0 <= f0_mw <= 950.0:
            est_mw = 0.5 * est_mw + 0.5 * f0_mw

    # Stage 2a: Chimera Round 1 + Round 2
    max_seed_L = 68
    seed_gi = tr_idx[top4_loc]
    s_ids_1 = torch.from_numpy(tr_tok[top4_loc, :max_seed_L]).long().to(device).unsqueeze(0)
    s_den_1 = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device).unsqueeze(0)
    s_m0_1 = torch.from_numpy(mol_m0[seed_gi]).to(device).unsqueeze(0)

    hyp_f12 = [f12 for f12, _ in top_forms[:4]]
    hyp_has = [True] * len(hyp_f12) + [False]
    hyp_f12.append(np.zeros(12, dtype=np.int32))
    M = len(hyp_f12)
    f12_t = torch.from_numpy(np.stack(hyp_f12, axis=0)).long().to(device)
    hf_t = torch.tensor(hyp_has, dtype=torch.bool, device=device)

    uniq: Dict[str, str] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        b_seqs, _ = synth.beam_decode(
            s_ids_1.expand(M, -1, -1), obs_t1.expand(M, -1), s_den_1.expand(M, -1, -1), s_m0_1.expand(M, -1),
            f12_t, hf_t, beam_width=6, max_len=88,
        )
    for m_i in range(M):
        for w_i in range(b_seqs.size(1)):
            res = canonicalize_tautomer(tok.decode(b_seqs[m_i, w_i].cpu().tolist()))
            if res is not None and res[1] not in uniq:
                uniq[res[1]] = res[0]

    r1_smis = list(uniq.values())
    if len(r1_smis) >= 4:
        _, v12_r1, _, p1_r1, _, _, _, _ = oracle.build_verifier_features_for_pool(r1_smis, obs_norm, q_sg_np, q_st_np, {})
        valid_r1 = [idx for idx in np.argsort(-v12_r1) if p1_r1[idx] is not None][:4]
        if len(valid_r1) == 4:
            r2_ids = np.zeros((1, 4, max_seed_L), dtype=np.int16)
            r2_den = np.zeros((1, 4, 1000), dtype=np.float32)
            r2_m0 = np.zeros((1, 4), dtype=np.float32)
            for k_i, idx in enumerate(valid_r1):
                ids = tok.encode(r1_smis[idx], max_len=max_seed_L)
                r2_ids[0, k_i, : len(ids)] = ids
                r2_den[0, k_i] = p1_r1[idx]
                r2_m0[0, k_i] = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(r1_smis[idx])))
            f2_idx = list(range(min(2, len(top_forms)))) + [M - 1]
            M2 = len(f2_idx)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                b2_seqs, _ = synth.beam_decode(
                    torch.from_numpy(r2_ids).long().to(device).expand(M2, -1, -1),
                    obs_t1.expand(M2, -1),
                    torch.from_numpy(r2_den).to(device).expand(M2, -1, -1),
                    torch.from_numpy(r2_m0).to(device).expand(M2, -1),
                    f12_t[f2_idx], hf_t[f2_idx], beam_width=4, max_len=88,
                )
            for m_i in range(M2):
                for w_i in range(b2_seqs.size(1)):
                    res = canonicalize_tautomer(tok.decode(b2_seqs[m_i, w_i].cpu().tolist()))
                    if res is not None and res[1] not in uniq:
                        uniq[res[1]] = res[0]

    neural_iks: Set[str] = set(uniq.keys())

    # Stage 2b: RegioPlausibleExplorer (exact same Gen 2, max_per_gen=90, critic_thresh=0.42)
    expanded: Set[str] = set()
    form_cache: Dict[str, str] = {}
    for _gen in range(2):
        cands, iks = list(uniq.values()), list(uniq.keys())
        _, v12_g, inv_g, _, _, _, _, _ = oracle.build_verifier_features_for_pool(cands, obs_norm, q_sg_np, q_st_np, {})
        for ik, sm in zip(iks, cands):
            if ik not in form_cache:
                mf = Chem.MolFromSmiles(sm)
                form_cache[ik] = rdMolDescriptors.CalcMolFormula(mf) if mf is not None else ""
        parents, used_forms = [], set()
        for ord_arr in (np.argsort(-v12_g), np.argsort(-inv_g)):
            picked = 0
            for idx in ord_arr:
                ik, fm = iks[idx], form_cache[iks[idx]]
                if ik not in expanded and fm not in used_forms:
                    parents.append((ik, cands[idx]))
                    expanded.add(ik)
                    used_forms.add(fm)
                    picked += 1
                if picked >= 2:
                    break
        if len(parents) < 4:
            for idx in np.argsort(-v12_g):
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
            for csmi, _cik, cmw in regio_safe_neighbors(psmi, est_mw, seen_iks, max_mw_diff=20.0):
                cres = canonicalize_tautomer(csmi)
                if cres is None:
                    continue
                tc_smi, tc_ik = cres
                if tc_ik not in seen_iks and tc_ik not in new_pool:
                    new_pool[tc_ik] = (tc_smi, abs(cmw - est_mw))
        if not new_pool:
            continue
        if oracle.critic is not None:
            items = list(new_pool.items())
            probs = oracle.critic.score_batch([v[0] for _, v in items], device)
            kept = [(ik, sm, float(pr), dm) for (ik, (sm, dm)), pr in zip(items, probs) if pr >= 0.42]
            kept.sort(key=lambda t: (-t[2], t[3]))
            for tc_ik, tc_smi, _pr, _dm in kept[:90]:
                uniq[tc_ik] = tc_smi
        else:
            for tc_ik, (tc_smi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[:90]:
                uniq[tc_ik] = tc_smi

    # Score full pool & extract compact top candidates for rank_v31 (saving p1/p2 in float16!)
    all_iks, all_smis = list(uniq.keys()), list(uniq.values())
    oracle.ensure_cached(all_smis)
    v1_f, v12_f, _, _, _, _, _, _ = oracle.build_verifier_features_for_pool(all_smis, obs_norm, q_sg_np, q_st_np, {})

    truth_ik = ""
    if true_smi is not None:
        t_res = canonicalize_tautomer(true_smi)
        tm = Chem.MolFromSmiles(t_res[0] if t_res else true_smi)
        truth_ik = Chem.MolToInchiKey(tm)[:14] if tm is not None else ""

    # Keep union of top_m by v12 and top_m by v1 (plus truth if present in pool, though rank_v31 only sees top-k!)
    valid_mask = [oracle.cache.get(s) is not None and float(oracle.cache[s][0].max()) > 0 and float(oracle.cache[s][1].max()) > 0 for s in all_smis]
    valid_idx = [i for i, ok in enumerate(valid_mask) if ok]
    ord12 = sorted(valid_idx, key=lambda i: -v12_f[i])
    ord1 = sorted(valid_idx, key=lambda i: -v1_f[i])
    keep_set = set(ord12[:keep_top_m]) | set(ord1[:keep_top_m])
    keep_list = [i for i in ord12 if i in keep_set]

    sub_ids, sub_smis, sub_forms, sub_p1, sub_p2, sub_neu = [], [], [], [], [], []
    for i in keep_list:
        ik, sm = all_iks[i], all_smis[i]
        val = oracle.cache[sm]
        mf = Chem.MolFromSmiles(sm)
        fm = rdMolDescriptors.CalcMolFormula(mf) if mf is not None else ""
        if not fm:
            continue
        sub_ids.append(ik)
        sub_smis.append(sm)
        sub_forms.append(fm)
        sub_p1.append(val[0].astype(np.float16))
        sub_p2.append(val[1].astype(np.float16))
        sub_neu.append(1 if ik in neural_iks else 0)

    return {
        "obs": obs_norm.astype(np.float16),
        "truth_ik": truth_ik,
        "truth_in_full_pool": (truth_ik in uniq) if truth_ik else False,
        "full_pool_size": len(uniq),
        "ids": sub_ids,
        "smiles": sub_smis,
        "formulas": sub_forms,
        "p1": np.stack(sub_p1, axis=0) if sub_p1 else np.zeros((0, 1000), dtype=np.float16),
        "p2": np.stack(sub_p2, axis=0) if sub_p2 else np.zeros((0, 1000), dtype=np.float16),
        "neural": np.asarray(sub_neu, dtype=np.int8),
    }


def main():
    parser = argparse.ArgumentParser(description="NExtIMS v3.1 Pairwise Reranker Verification (Zero-Leak)")
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_nextims_v31")
    parser.add_argument("--cal-n", type=int, default=1000)
    parser.add_argument("--fit-n", type=int, default=200)
    parser.add_argument("--gate-n", type=int, default=150)
    parser.add_argument("--test-n", type=int, default=400)
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_pkl = out_dir / "v31_pools_cache.pkl"

    print(f"=== [NExtIMS v3.1] Zero-Leak Pairwise Reranker Verification (device={device}) ===", flush=True)
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    smiles_arr = meta["smiles"].astype(str).to_numpy()
    inv_splits = meta["split"].to_numpy()
    fwd_splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]
    mol_m0 = np.load(root / "cache_srmgt" / "mol_m0.npy").astype(np.float32)
    mol_form = np.load(root / "cache_srmgt" / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    # 1. Calibration split (SR-MGT unseen, strictly disjoint from Val & Test!)
    cal_pool_idx = np.where((inv_splits == "train") & (fwd_splits == "validation"))[0]
    cal_idx = np.random.default_rng(101).choice(cal_pool_idx, size=min(args.cal_n, len(cal_pool_idx)), replace=False)

    # 2 & 3. Double-Unseen Val (unseen by ALL models!) -> split cleanly into Fit (200) & Gate (150)
    du_val_all = np.where((inv_splits == "val") & (fwd_splits == "validation"))[0]
    du_val_perm = np.random.default_rng(202).permutation(du_val_all)
    fit_idx = du_val_perm[: args.fit_n]
    gate_idx = du_val_perm[args.fit_n : args.fit_n + args.gate_n]

    # 4. Exact Blind Double-Unseen Test 400 (identical to nextims_v3_verification.json!)
    du_test_all = np.where((inv_splits == "test") & (fwd_splits == "test"))[0]
    test_idx = np.random.default_rng(42).choice(du_test_all, size=min(args.test_n, len(du_test_all)), replace=False)

    # Strict disjointness assertion!
    assert len(set(cal_idx) & set(fit_idx)) == 0
    assert len(set(fit_idx) & set(gate_idx)) == 0
    assert len((set(cal_idx) | set(fit_idx) | set(gate_idx)) & set(test_idx)) == 0
    print(f"  Partitions verified 100% DISJOINT: cal={len(cal_idx)} | fit={len(fit_idx)} | gate={len(gate_idx)} | blind_test={len(test_idx)}", flush=True)

    # Load existing cached pools if available
    stored = pickle.loads(cache_pkl.read_bytes()) if cache_pkl.exists() else {}

    need_gpu = any(k not in stored for k in ("scale_dual", "scale_single", "fit_records", "gate_records", "test_records", "real_records"))
    if need_gpu:
        inv_model = Peak2GraphLIv3().to(device)
        inv_model.load_state_dict(torch.load(root / "exp_peak2graph_inverse_v3/peak2graph_li_v3_best.pt", map_location=device, weights_only=True))
        inv_model.eval()

        srmgt_v1 = SRMGTVerifier().to(device)
        srmgt_v1.load_state_dict(torch.load(root / "exp_srmgt_forward/srmgt_forward_best.pt", map_location=device, weights_only=True))
        srmgt_v1.eval()

        srmgt_v2 = SRMGTForwardV2().to(device)
        ck2 = torch.load(root / "exp_srmgt_v2/srmgt_v2_best.pt", map_location=device, weights_only=False)
        srmgt_v2.load_state_dict(ck2["state_dict"] if isinstance(ck2, dict) and "state_dict" in ck2 else ck2)
        srmgt_v2.eval()

        critic = load_plausibility_critic(root / "exp_plausibility/chem_plausibility_critic.pt", device)
        oracle = TripleOracleEngine(srmgt_v1, srmgt_v2, inv_model, critic, device, amp_dtype)

        # ---- Step 1: Fit 50-bin Empirical Error Scale on 1,000 SR-MGT-unseen Calibration Molecules ----
        if "scale_dual" not in stored or "scale_single" not in stored:
            print(f"\n=== [1/4] Calibrating 50-bin SR-MGT Error Scales (n={len(cal_idx)} SR-MGT-unseen mols) ===", flush=True)
            cal_smis = [smiles_arr[gi] for gi in cal_idx]
            oracle.ensure_cached(cal_smis)
            ex_dual, ex_single = [], []
            for gi, sm in zip(cal_idx, cal_smis):
                val = oracle.cache.get(sm)
                if val is None or float(val[0].max()) <= 0 or float(val[1].max()) <= 0:
                    continue
                obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
                if float(obs.max()) <= 0:
                    continue
                p1, p2 = val[0], val[1]
                ex_dual.append((obs, 0.5 * (p1 + p2), 0.005))
                ex_single.append((obs, p1, 0.005))
            stored["scale_dual"] = R.fit_error_scale(ex_dual, shrink=100.0)
            stored["scale_single"] = R.fit_error_scale(ex_single, shrink=100.0)
            cache_pkl.write_bytes(pickle.dumps(stored))
            print(f"  Calibrated error scales on {len(ex_dual)} mols | dual range=[{stored['scale_dual'].min():.3f}, {stored['scale_dual'].max():.3f}]", flush=True)

        # Load Spec2Formula + Chimera + Train Bank for actual v3.0 pool generation
        s2f = Spec2FormulaNet(d_model=256, n_heads=8, n_layers=4, dropout=0.12).to(device)
        s2f.load_state_dict(torch.load(root / "exp_nextims_v3/v3_spec2formula_best.pt", map_location=device, weights_only=True))
        s2f.eval()

        ck_ch = torch.load(root / "exp_nextims_v3/v3_chimera_synthesizer_best.pt", map_location=device, weights_only=False)
        tok = SmilesTokenizer(vocab=ck_ch["vocab"])
        synth = ChimeraMolSynthesizer(len(tok), d_model=384, n_heads=8, ion_layers=3, enc_layers=3, dec_layers=6, max_len=92, dropout=0.12).to(device)
        synth.load_state_dict(ck_ch["state_dict"])
        synth.eval()

        mm = "r" if args.mmap else None
        fp_u8 = np.load(root / "cache_fwd_countfp/count_fp_u8.npy", mmap_mode=mm)
        topo_u8 = np.load(root / "cache_fwd_countfp/extra_topo_fp_u8.npy", mmap_mode=mm)
        desc_f32 = np.load(root / "cache_fwd_countfp/chem_desc_f32.npy").astype(np.float32)
        n_tr = len(tr_idx)
        tr_mg = torch.empty((n_tr, 512), dtype=torch.float16, device=device)
        with torch.no_grad():
            for s in range(0, n_tr, 1024):
                e = min(n_tr, s + 1024)
                gi = tr_idx[s:e]
                mx = torch.cat([
                    torch.log1p(torch.from_numpy(np.array(fp_u8[gi])).to(device).float()),
                    torch.log1p(torch.from_numpy(np.array(topo_u8[gi])).to(device).float()),
                    torch.from_numpy(desc_f32[gi]).to(device),
                    torch.from_numpy(mol_form[gi] / 20.0).to(device),
                    torch.from_numpy((mol_m0[gi] / 500.0)[:, None]).to(device),
                ], dim=1)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    mg, _ = inv_model.mol_enc(mx)
                tr_mg[s:e] = mg.half()
        del fp_u8, topo_u8

        tr_tok = np.zeros((n_tr, 92), dtype=np.int16)
        for i, gi in enumerate(tr_idx):
            ids = tok.encode(smiles_arr[gi], max_len=92)
            tr_tok[i, : len(ids)] = ids

        def _gen_split(key_name: str, indices: np.ndarray, label: str):
            recs = stored.get(key_name, [])
            start_i = len(recs)
            if start_i >= len(indices):
                print(f"  [Skip] {label} already cached ({start_i}/{len(indices)})", flush=True)
                return recs
            print(f"\n=== Generating actual v3.0 pools for {label} ({start_i}..{len(indices)}) ===", flush=True)
            t_s = time.time()
            for qi in range(start_i, len(indices)):
                gi = indices[qi]
                obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
                rec = generate_v30_pool_record(
                    obs, smiles_arr[gi], s2f, synth, tok, inv_model, oracle,
                    tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, device, amp_dtype,
                )
                recs.append(rec)
                if (qi + 1) % 50 == 0 or (qi + 1) == len(indices):
                    stored[key_name] = recs
                    cache_pkl.write_bytes(pickle.dumps(stored))
                    in_p = sum(1 for r in recs if r["truth_in_full_pool"])
                    print(f"  [{label}] {qi+1:3d}/{len(indices)} | PoolRecall={in_p/(qi+1)*100:.1f}% | {time.time()-t_s:.0f}s", flush=True)
            return recs

        _gen_split("fit_records", fit_idx, "Dev-Fit (Double-Unseen Val 200)")
        _gen_split("gate_records", gate_idx, "Dev-Gate (Double-Unseen Val 150)")
        _gen_split("test_records", test_idx, "Blind Test (Double-Unseen 400)")

        if "real_records" not in stored:
            print("\n=== Generating actual v3.0 pools for Real Shimadzu GC-MS (d9-THCO & HHCH) ===", flush=True)
            r_recs = []
            for cname, plist, tsmi in REAL_CASES:
                obs = np.zeros(1000, dtype=np.float32)
                for m, v in plist:
                    mi = int(round(m))
                    if 1 <= mi <= 1000:
                        obs[mi - 1] = max(obs[mi - 1], float(v))
                obs /= max(float(obs.max()), 1e-6)
                rec = generate_v30_pool_record(
                    obs, tsmi, s2f, synth, tok, inv_model, oracle,
                    tr_idx, tr_tok, tr_mg, mol_m0, indptr, mz, intensity, device, amp_dtype,
                )
                rec["name"] = cname
                rec["target_smi"] = tsmi
                r_recs.append(rec)
            stored["real_records"] = r_recs
            cache_pkl.write_bytes(pickle.dumps(stored))

    # ==================== [4/4] Fit, Gate-Tune & Blind-Evaluate ALL rank_v31 Variants! ====================
    print("\n=== [4/4] Fitting Bradley-Terry + Tuning Conservative Gate + Evaluating on Blind Double-Unseen 400 ===", flush=True)
    scale_dual = stored["scale_dual"]
    scale_single = stored["scale_single"]
    fit_recs = stored["fit_records"]
    gate_recs = stored["gate_records"]
    test_recs = stored["test_records"]
    real_recs = stored["real_records"]

    def _to_pools(recs, dual: bool, same_formula: bool, k: int, use_floor: bool):
        rows = []
        sc = scale_dual if dual else scale_single
        for r in recs:
            if len(r["ids"]) == 0:
                continue
            obs = r["obs"].astype(np.float64)
            p1 = r["p1"].astype(np.float64)
            p2 = r["p2"].astype(np.float64) if dual else None
            fl = 0.005 if use_floor else None
            pool = R.prepare(
                r["ids"], r["formulas"], obs, p1, sc,
                p2=p2, neural=r["neural"], floor=fl, k=k, same_formula=same_formula,
            )
            rows.append((pool, r["truth_ik"]))
        return rows

    variants = [
        ("dual_sameForm_k10", True, True, 10, True),
        ("dual_anyForm_k10", True, False, 10, True),
        ("dual_anyForm_k15", True, False, 15, True),
        ("single_sameForm_k10", False, True, 10, True),
        ("single_anyForm_k10", False, False, 10, True),
        ("dual_anyForm_k10_noFloor", True, False, 10, False),
    ]

    summary = {"cal_n": int(args.cal_n), "fit_n": len(fit_recs), "gate_n": len(gate_recs), "test_n": len(test_recs), "variants": {}}
    print(f"\n{'Variant':<26s} | {'BaseEx@1':>8s} | {'v3.1Ex@1':>8s} | {'Delta':>7s} | {'Swaps':>5s} | {'Gain':>4s} | {'Loss':>4s} | {'ValNet':>6s} | {'Tau':>7s} | {'THCO':>5s} | {'HHCH':>5s}")
    print("-" * 114)

    for vname, dual, sf, kk, ufl in variants:
        fit_rows = _to_pools(fit_recs, dual, sf, kk, ufl)
        gate_rows = _to_pools(gate_recs, dual, sf, kk, ufl)
        test_rows = _to_pools(test_recs, dual, sf, kk, ufl)

        model = R.fit(fit_rows, ridge=0.1)
        gated = R.tune_gate(gate_rows, model)
        ev_gate = R.evaluate(gate_rows, gated)
        ev_test = R.evaluate(test_rows, gated)

        # Also evaluate ungated (tau=0) on blind test for diagnostic visibility
        ungated = dict(gated, threshold=0.0)
        ev_ungated = R.evaluate(test_rows, ungated)

        # Real GC-MS 2 cases (auto-detect ~1.4% floor for Shimadzu GC-MS when ufl=True)
        real_eval = []
        sc = scale_dual if dual else scale_single
        for rr in real_recs:
            obs = rr["obs"].astype(np.float64)
            nz = obs[obs > 0]
            fl = float(max(0.005, np.percentile(nz, 5))) if (ufl and len(nz) > 0) else None
            pool = R.prepare(
                rr["ids"], rr["formulas"], obs, rr["p1"].astype(np.float64), sc,
                p2=(rr["p2"].astype(np.float64) if dual else None),
                neural=rr["neural"], floor=fl, k=kk, same_formula=sf,
            )
            dec = R.decide(pool, gated)
            dec_ug = R.decide(pool, ungated)
            id_to_smi = dict(zip(rr["ids"], rr["smiles"]))
            real_eval.append({
                "target": rr["name"],
                "baseline_exact": dec["baseline"] == rr["truth_ik"],
                "winner_exact": dec["winner"] == rr["truth_ik"],
                "ungated_exact": dec_ug["winner"] == rr["truth_ik"],
                "swapped": dec["swapped"],
                "margin": dec["margin"],
                "winner_smiles": id_to_smi.get(dec["winner"], ""),
                "baseline_smiles": id_to_smi.get(dec["baseline"], ""),
            })

        n_t = max(1, ev_test["n"])
        b_pct = ev_test["base_hits"] / n_t * 100
        v_pct = ev_test["hits"] / n_t * 100
        d_pct = v_pct - b_pct
        th_s = "EXACT" if real_eval[0]["winner_exact"] else ("Swap" if real_eval[0]["swapped"] else "Keep")
        hh_s = "EXACT" if real_eval[1]["winner_exact"] else ("Swap" if real_eval[1]["swapped"] else "Keep")
        tau_s = f"{gated['threshold']:.4f}" if gated["threshold"] is not None else "None"
        print(
            f"{vname:<26s} | {b_pct:7.2f}% | {v_pct:7.2f}% | {d_pct:+6.2f}% | {ev_test['swaps']:5d} | "
            f"{ev_test['gains']:4d} | {ev_test['losses']:4d} | {gated['validation_net']:+6d} | {tau_s:>7s} | {th_s:>5s} | {hh_s:>5s}",
            flush=True,
        )

        summary["variants"][vname] = {
            "model": gated,
            "gate_val_eval": ev_gate,
            "blind_test_gated": ev_test,
            "blind_test_ungated": ev_ungated,
            "real_gcms": real_eval,
        }

    out_json = out_dir / "v31_pairwise_ranker_verification.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.1f}s! Saved full v3.1 report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
