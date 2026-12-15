"""
NExtIMS v3.1 Final Architecture — PubChem-Free, Zero-Rule
De Novo EI-MS Structure Elucidation CLI
(Spec2FormulaNet + ChimeraMolSynthesizer + RegioPlausibleExplorer + v3.1 Pairwise Discriminative-Peak Reranker).

Verified Performance (0% PubChem, 0 Domain Rules, Audit-Patched):
  - Standard Unseen 400 : Exact@1 = 64.25% (Pure v1: 64.00%) | Formula@1 = 86.00% | PoolRecall = 73.50%
  - Double-Unseen 400   : Exact@1 = 42.25% (noFloor, +2.00 pt) / 43.50% (floor, +3.25 pt) | PoolRecall = 64.75%
  - Real Shimadzu GC-MS : BOTH HHCH (#1 EXACT MATCH!) AND delta9-THCO (#1 EXACT MATCH!) with 0% PubChem!

Usage:
  python inverse_ms/elucidate_denovo_final.py \
      --spectrum path/to/spectrum.txt \
      --data-root paper_runs/v2_final \
      --p2g-ckpt paper_runs/v2_final/exp_peak2graph_inverse_v3/peak2graph_li_v3_best.pt \
      --srmgt-ckpt paper_runs/v2_final/exp_srmgt_forward/srmgt_forward_best.pt \
      --s2f-ckpt paper_runs/v2_final/exp_nextims_v3/v3_spec2formula_best.pt \
      --chimera-ckpt paper_runs/v2_final/exp_nextims_v3/v3_chimera_synthesizer_best.pt \
      --top-k 10 \
      --out-json prediction.json
"""

import argparse
import json
import os
import re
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

import rank_v31 as R31
from compare_ratio_free_a_vs_b import canonicalize_tautomer, dense_to_hybrid_peaks_single
from plausibility_critic import load_plausibility_critic
from train_nextims_v3_from_scratch import (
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


def parse_spectrum_file(path: Path) -> np.ndarray:
    """
    Parse EI-MS peak list into a max-normalized 1000-bin vector.
    Supports:
      - 2-column (m/z, intensity) separated by space / tab / comma / semicolon (.txt/.csv/.tsv/.msp)
      - 3-column Shimadzu GC-MS export (m/z, Absolute Intensity, Relative Intensity) with headers & Shift-JIS/UTF-8
    """
    obs = np.zeros(1000, dtype=np.float32)
    row_re = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[,;\t ]+\s*(\d+(?:\.\d+)?)(?:\s*[,;\t ]+\s*(\d+(?:\.\d+)?))?\s*$")
    raw = path.read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8", "cp932", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="ignore")

    for line in text.splitlines():
        m = row_re.match(line)
        if not m:
            continue
        mz_val = int(round(float(m.group(1))))
        inten = float(m.group(3)) if m.group(3) is not None else float(m.group(2))
        if 1 <= mz_val <= 1000 and inten > 0:
            obs[mz_val - 1] = max(obs[mz_val - 1], inten)
    mx = float(obs.max())
    if mx <= 0:
        raise ValueError(f"No valid (m/z, intensity) peaks found in {path}")
    return obs / mx


def main():
    parser = argparse.ArgumentParser(description="NExtIMS v3.1 Final PubChem-Free De Novo Elucidation (noFloor Pairwise Reranker)")
    parser.add_argument("--spectrum", type=str, required=True, help="Path to peak list (.txt/.csv/.tsv)")
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--srmgt-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--srmgt-v2-ckpt", type=str, default="", help="Optional SR-MGT v2 checkpoint for 0.5*(v1+v2) forward consensus")
    parser.add_argument("--s2f-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_nextims_v3\v3_spec2formula_best.pt")
    parser.add_argument("--chimera-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_nextims_v3\v3_chimera_synthesizer_best.pt")
    parser.add_argument("--critic-ckpt", type=str, default="", help="Optional chem_plausibility_critic_int8.pt (auto-detected if bundled)")
    parser.add_argument("--ranker-json", type=str, default="", help="Optional v31_ranker_nofloor.json (auto-detected if bundled)")
    parser.add_argument("--critic-thresh", type=float, default=0.42)
    parser.add_argument("--ga-gens", type=int, default=2)
    parser.add_argument("--max-per-gen", type=int, default=90)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--mmap", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

    obs = parse_spectrum_file(Path(args.spectrum))
    n_peaks = int((obs > 0).sum())
    print(f"[NExtIMS v3.1 Final De Novo] Spectrum: {args.spectrum} ({n_peaks} peaks, device={device})")

    root = Path(args.data_root)
    cfp_dir, srmgt_dir = root / "cache_fwd_countfp", root / "cache_srmgt"
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    tr_idx = np.where(meta["split"].values == "train")[0]
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    # Load Stage 1 (Peak2Graph-LI v3 + Spec2FormulaNet)
    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    inv_model.eval()

    s2f = Spec2FormulaNet(d_model=256, n_heads=8, n_layers=4, dropout=0.12).to(device)
    s2f.load_state_dict(torch.load(args.s2f_ckpt, map_location=device, weights_only=True))
    s2f.eval()

    # Load Stage 2a (ChimeraMolSynthesizer, 21.8M)
    ck_ch = torch.load(args.chimera_ckpt, map_location=device, weights_only=False)
    tok = SmilesTokenizer(vocab=ck_ch["vocab"])
    max_len = 92
    synth = ChimeraMolSynthesizer(len(tok), d_model=384, n_heads=8, ion_layers=3, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.12).to(device)
    synth.load_state_dict(ck_ch["state_dict"])
    synth.eval()

    # Load Stage 3 (Pure Forward Physics: SR-MGT v1 + optional SR-MGT v2)
    srmgt_v1 = SRMGTVerifier().to(device)
    srmgt_v1.load_state_dict(torch.load(args.srmgt_ckpt, map_location=device, weights_only=True))
    srmgt_v1.eval()

    srmgt_v2 = None
    v2_path = Path(args.srmgt_v2_ckpt) if args.srmgt_v2_ckpt else (root / "exp_srmgt_v2" / "srmgt_v2_best.pt")
    if v2_path.exists():
        srmgt_v2 = SRMGTForwardV2().to(device)
        ck2 = torch.load(v2_path, map_location=device, weights_only=False)
        srmgt_v2.load_state_dict(ck2["state_dict"] if isinstance(ck2, dict) and "state_dict" in ck2 else ck2)
        srmgt_v2.eval()
        print(f"  [Physics] Loaded Dual Forward Consensus: SR-MGT v1 + SR-MGT v2 ({v2_path})")

    # Auto-detect bundled offline INT8 Plausibility Critic (ChEMBL 37 + COCONUT 2.0)
    critic = None
    critic_candidates = ([Path(args.critic_ckpt)] if args.critic_ckpt else []) + [
        Path(_THIS_DIR) / "weights" / "chem_plausibility_critic_int8.pt",
        root / "chem_plausibility_critic_int8.pt",
        root / "chem_plausibility_critic.pt",
    ]
    for cp in critic_candidates:
        if cp.exists():
            critic = load_plausibility_critic(cp, device)
            print(f"  [Critic] Loaded Chemical Plausibility Critic: {cp} (thresh={args.critic_thresh:.2f})")
            break

    oracle = TripleOracleEngine(srmgt_v1, srmgt_v2, inv_model, critic, device, amp_dtype)

    # Encode Train-Only NIST17 retrieval pool (0% PubChem, 0% test leak)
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

    # ==================== Stage 1: Spec2FormulaNet + Peak2Graph-LI v3 Top-4 Seeds ====================
    obs_t1 = torch.from_numpy(obs[None]).to(device)
    top_forms = s2f.predict_top_formulas(obs_t1, beam_size=8, top_k=5)

    q_pmz, q_pft, q_pmk = dense_to_hybrid_peaks_single(obs)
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
    est_mw = estimate_mw_from_dense(obs, aux_mw)
    if top_forms:
        f0 = top_forms[0][0]
        f0_mw = float(12*f0[0] + f0[1] + 14*f0[2] + 16*f0[3] + 19*f0[4] + 31*f0[5] + 32*f0[6] + 35*f0[7] + 79*f0[8] + 127*f0[9] + 28*f0[10] + 11*f0[11])
        if 40.0 <= f0_mw <= 950.0:
            est_mw = 0.5 * est_mw + 0.5 * f0_mw
    print(f"  [Stage 1] Retrieved 4 Train-only seeds + {len(top_forms)} valence-exact formulas | Est MW = {est_mw:.1f} Da")

    # ==================== Stage 2a: ChimeraMolSynthesizer (4-Seed Batched Beam Search + Round 2) ====================
    max_seed_L = 68
    seed_gi = tr_idx[top4_loc]
    s_tok = np.zeros((1, 4, max_seed_L), dtype=np.int16)
    for k_i, gi in enumerate(seed_gi):
        ids = tok.encode(smiles_arr[gi], max_len=max_seed_L)
        s_tok[0, k_i, : len(ids)] = ids
    s_ids_1 = torch.from_numpy(s_tok).long().to(device)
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

    # Round 2 Multi-Seed Chimera Self-Refinement
    r1_smis = list(uniq.values())
    if len(r1_smis) >= 4:
        _, v12_r1, _, p1_r1, _, _, _, _ = oracle.build_verifier_features_for_pool(r1_smis, obs, q_sg_np, q_st_np, {})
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

    # ==================== Stage 2b: RegioPlausibleExplorer ====================
    expanded: Set[str] = set()
    form_cache: Dict[str, str] = {}
    for _gen in range(args.ga_gens):
        cands, iks = list(uniq.values()), list(uniq.keys())
        _, v12_g, inv_g, _, _, _, _, _ = oracle.build_verifier_features_for_pool(cands, obs, q_sg_np, q_st_np, {})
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
        if critic is not None:
            items = list(new_pool.items())
            probs = critic.score_batch([v[0] for _, v in items], device)
            kept = [(ik, sm, float(pr), dm) for (ik, (sm, dm)), pr in zip(items, probs) if pr >= args.critic_thresh]
            kept.sort(key=lambda t: (-t[2], t[3]))
            for tc_ik, tc_smi, _pr, _dm in kept[: args.max_per_gen]:
                uniq[tc_ik] = tc_smi
        else:
            for tc_ik, (tc_smi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[: args.max_per_gen]:
                uniq[tc_ik] = tc_smi

    # ==================== Stage 3: Pure Forward Physics + v3.1 noFloor Pairwise Gate ====================
    all_iks, all_smis = list(uniq.keys()), list(uniq.values())
    oracle.ensure_cached(all_smis)
    v1_final, v12_final, _, _, _, _, _, _ = oracle.build_verifier_features_for_pool(all_smis, obs, q_sg_np, q_st_np, {})
    rank_scores = v12_final if srmgt_v2 is not None else v1_final
    rank_label = "Dual SR-MGT v1+v2" if srmgt_v2 is not None else "Pure SR-MGT v1"
    order = np.argsort(-rank_scores).tolist()

    # Auto-detect bundled v3.1 noFloor pairwise discriminative-peak reranker (~3 KB JSON!)
    v31_decision = None
    rk_candidates = ([Path(args.ranker_json)] if args.ranker_json else []) + [
        Path(_THIS_DIR) / "weights" / "v31_ranker_nofloor.json",
        root / "v31_ranker_nofloor.json",
    ]
    rk_cfg = None
    for rp in rk_candidates:
        if rp.exists():
            rk_cfg = json.loads(rp.read_text(encoding="utf-8"))
            break
    if rk_cfg is not None:
        branch = rk_cfg["dual"] if srmgt_v2 is not None else rk_cfg["single"]
        valid_i = [
            i for i in order
            if oracle.cache.get(all_smis[i]) is not None
            and float(oracle.cache[all_smis[i]][0].max()) > 0
            and float(oracle.cache[all_smis[i]][1].max()) > 0
        ]
        if len(valid_i) >= 2:
            sub_ids, sub_forms, sub_p1, sub_p2, sub_neu, sub_orig_idx = [], [], [], [], [], []
            for i in valid_i:
                sm = all_smis[i]
                mf = Chem.MolFromSmiles(sm)
                fm = rdMolDescriptors.CalcMolFormula(mf) if mf is not None else ""
                if not fm:
                    continue
                val = oracle.cache[sm]
                sub_ids.append(all_iks[i])
                sub_forms.append(fm)
                sub_p1.append(val[0].astype(np.float64))
                sub_p2.append(val[1].astype(np.float64))
                sub_neu.append(1 if all_iks[i] in neural_iks else 0)
                sub_orig_idx.append(i)
            if len(sub_ids) >= 2:
                pool_v31 = R31.prepare(
                    sub_ids, sub_forms, obs.astype(np.float64), np.stack(sub_p1, axis=0),
                    np.asarray(branch["error_scale"], dtype=np.float64),
                    p2=(np.stack(sub_p2, axis=0) if srmgt_v2 is not None else None),
                    neural=np.asarray(sub_neu, dtype=np.int8),
                    floor=None, k=int(rk_cfg.get("k", 10)), same_formula=bool(rk_cfg.get("same_formula", False)),
                )
                v31_decision = R31.decide(pool_v31, branch["model"])
                if v31_decision["swapped"]:
                    win_ik = v31_decision["winner"]
                    win_idx = next((sub_orig_idx[j] for j, ik in enumerate(sub_ids) if ik == win_ik), None)
                    if win_idx is not None and win_idx in order:
                        order.remove(win_idx)
                        order.insert(0, win_idx)
                        rank_label += f" + v3.1 noFloor Reranker (SWAPPED Top-1, margin={v31_decision['margin']:.3f})"
                else:
                    rank_label += f" + v3.1 noFloor Reranker (kept Top-1, margin={v31_decision['margin']:.3f})"

    top_indices = order[: args.top_k]
    top_smis = [all_smis[i] for i in top_indices]
    top_plaus = critic.score_batch(top_smis, device) if critic is not None else np.full(len(top_smis), -1.0, dtype=np.float32)

    print(f"  [Stage 2+3] Evaluated {len(all_smis)} candidates via {rank_label} ({time.time()-t0:.1f}s)")
    print(f"\n=== Top-{args.top_k} Predicted Structures (NExtIMS v3.1 — PubChem-Free, Zero-Rule) ===")
    results = []
    for rk, (idx, pl_sc) in enumerate(zip(top_indices, top_plaus), 1):
        sm = all_smis[idx]
        mol = Chem.MolFromSmiles(sm)
        form = rdMolDescriptors.CalcMolFormula(mol)
        mw = float(Descriptors.ExactMolWt(mol))
        ik = Chem.MolToInchiKey(mol)
        sc = float(rank_scores[idx])
        pl_str = f" | Plaus={pl_sc:.2f}" if pl_sc >= 0 else ""
        print(f"  #{rk:2d} | SR-MGT={sc:.4f}{pl_str} | {form:12s} | MW={mw:7.2f} | {sm}")
        entry = {"rank": rk, "srmgt_score": sc, "formula": form, "exact_mw": round(mw, 4), "inchikey": ik, "smiles": sm}
        if pl_sc >= 0:
            entry["plausibility"] = round(float(pl_sc), 4)
        results.append(entry)

    if args.out_json:
        out_payload = {"version": "v3.1_nofloor", "ranker": rank_label, "spectrum": args.spectrum, "est_mw": est_mw, "pool_size": len(all_smis), "top_k": results}
        if v31_decision is not None:
            out_payload["v31_reranker"] = v31_decision
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2)
        print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
