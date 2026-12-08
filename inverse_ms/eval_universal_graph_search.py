"""
100% General, Zero-Domain-Rule Universal Atomic Graph Search (Graph-GA / Beam)
on top of Pretrained RAG-Mol-Editor (SFT + GRPO) + Dual-Oracle (SR-MGT v1 + Peak2Graph-LI v3).

STRICT SCIENTIFIC FAIRNESS:
  - 0% PubChem, 0% Test Leak (retrieval pool = NIST17 Train 236,036 mols ONLY).
  - ZERO domain-specific or functional-group rules!
  - Uses ONLY the 5 universal atomic/bond primitives of all organic graphs:
      (1) Add 1 atom ({C, N, O, F, S, Cl}) to any valid valence site
      (2) Delete 1 degree-1 (terminal) atom
      (3) Swap 1 atom element ({C, N, O, S, F, Cl})
      (4) Change 1 bond order (1 <-> 2 <-> 3)
      (5) 1-hop bond-order shift along adjacent edges (u=v-w -> u-v=w)
          & 1-atom terminal relocation (regioisomer move)
  - Evaluated strictly apples-to-apples with the exact same Dual-Oracle as SFT (46.75%) on:
      Benchmark A: Exact same 400 independent unseen NIST17 test molecules
                   (reports Neural-Only vs Gen-1 vs Gen-2 Exact@1 / Formula@1 / MACCS-Tan)
      Benchmark B: Real unseen Shimadzu GC-MS cannabinoids (d9-THCO & HHCH) — 100% PubChem-free!
"""

import argparse
import json
import os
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

from train_rag_mol_editor import (
    DualOracleScorer,
    Peak2GraphLIv3,
    RAGMolEditorTransformer,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
    extract_hybrid_peak_tensors,
)


def _try_sanitize_canon(rw: Chem.RWMol) -> Optional[Tuple[str, str, float]]:
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        if m.GetNumAtoms() < 2 or m.GetNumAtoms() > 64:
            return None
        # Ensure single connected component
        if len(Chem.GetMolFrags(m)) != 1:
            return None
        smi = Chem.MolToSmiles(m, isomericSmiles=False)
        ik = Chem.MolToInchiKey(m)[:14]
        mw = float(Descriptors.ExactMolWt(m))
        return smi, ik, mw
    except Exception:
        return None


def universal_atomic_neighbors(
    smi: str,
    est_mw: float,
    seen_iks: Set[str],
    max_mw_diff: float = 18.0,
) -> List[Tuple[str, str, float]]:
    """
    Generate 1-step universal atomic/bond graph neighbors of `smi`.
    100% domain-agnostic: uses ONLY atomic add/delete/swap, bond-order change,
    1-hop bond-order shift, and 1-atom terminal relocation.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    # Kekulize so bond orders are explicit single/double/triple for uniform graph edits
    mol_k = Chem.Mol(mol)
    try:
        Chem.Kekulize(mol_k, clearAromaticFlags=True)
    except Exception:
        mol_k = Chem.Mol(mol)

    parent_mw = float(Descriptors.ExactMolWt(mol))
    parent_diff = abs(parent_mw - est_mw)
    n_atoms = mol_k.GetNumAtoms()

    out: List[Tuple[str, str, float]] = []
    local_seen: Set[str] = set()

    def _accept(res: Optional[Tuple[str, str, float]]):
        if res is None:
            return
        csmi, ik, mw = res
        if ik in seen_iks or ik in local_seen:
            return
        diff = abs(mw - est_mw)
        # General mass-spectrometry filter: keep if within window OR strictly closer to est_mw
        if diff <= max_mw_diff or diff < parent_diff - 0.5:
            local_seen.add(ik)
            out.append((csmi, ik, mw))

    # Determine which heteroatoms make sense given mass delta (general periodic-table filter)
    add_elems = [6, 7, 8]  # C, N, O always
    if est_mw - parent_mw >= 15.0:
        add_elems += [9, 16, 17]  # F, S, Cl if mass needs >= 15 Da

    swap_elems = [6, 7, 8, 16, 9, 17]

    # (1) Add 1 atom to any site with implicit H (free valence)
    if parent_mw <= est_mw + 4.0:
        for i in range(n_atoms):
            atom = mol_k.GetAtomWithIdx(i)
            if atom.GetTotalNumHs() < 1:
                continue
            for z in add_elems:
                rw = Chem.RWMol(mol_k)
                new_idx = rw.AddAtom(Chem.Atom(z))
                rw.AddBond(i, new_idx, Chem.BondType.SINGLE)
                _accept(_try_sanitize_canon(rw))
                # Also double-bond O or C if site has >= 2 Hs (e.g. =O or =CH2)
                if z in (6, 8) and atom.GetTotalNumHs() >= 2:
                    rw2 = Chem.RWMol(mol_k)
                    new_idx2 = rw2.AddAtom(Chem.Atom(z))
                    rw2.AddBond(i, new_idx2, Chem.BondType.DOUBLE)
                    _accept(_try_sanitize_canon(rw2))

    # (2) Delete 1 degree-1 (terminal) atom
    if parent_mw >= est_mw - 4.0:
        for i in range(n_atoms):
            if mol_k.GetAtomWithIdx(i).GetDegree() == 1:
                rw = Chem.RWMol(mol_k)
                rw.RemoveAtom(i)
                _accept(_try_sanitize_canon(rw))

    # (3) Swap 1 atom element
    for i in range(n_atoms):
        cur_z = mol_k.GetAtomWithIdx(i).GetAtomicNum()
        for z in swap_elems:
            if z == cur_z:
                continue
            rw = Chem.RWMol(mol_k)
            rw.GetAtomWithIdx(i).SetAtomicNum(z)
            _accept(_try_sanitize_canon(rw))

    # (4) Change 1 bond order (1 <-> 2 <-> 3)
    for b in mol_k.GetBonds():
        bi, u, v = b.GetIdx(), b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = b.GetBondType()
        if bt == Chem.BondType.SINGLE:
            if mol_k.GetAtomWithIdx(u).GetTotalNumHs() >= 1 and mol_k.GetAtomWithIdx(v).GetTotalNumHs() >= 1:
                rw = Chem.RWMol(mol_k)
                rw.GetBondWithIdx(bi).SetBondType(Chem.BondType.DOUBLE)
                _accept(_try_sanitize_canon(rw))
        elif bt == Chem.BondType.DOUBLE:
            rw = Chem.RWMol(mol_k)
            rw.GetBondWithIdx(bi).SetBondType(Chem.BondType.SINGLE)
            _accept(_try_sanitize_canon(rw))
            if mol_k.GetAtomWithIdx(u).GetTotalNumHs() >= 1 and mol_k.GetAtomWithIdx(v).GetTotalNumHs() >= 1:
                rw2 = Chem.RWMol(mol_k)
                rw2.GetBondWithIdx(bi).SetBondType(Chem.BondType.TRIPLE)
                _accept(_try_sanitize_canon(rw2))
        elif bt == Chem.BondType.TRIPLE:
            rw = Chem.RWMol(mol_k)
            rw.GetBondWithIdx(bi).SetBondType(Chem.BondType.DOUBLE)
            _accept(_try_sanitize_canon(rw))

    # (5a) 1-hop bond-order shift along adjacent edges (u=v-w -> u-v=w)
    for b in mol_k.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for pivot, other in ((u, v), (v, u)):
            for nb_b in mol_k.GetAtomWithIdx(pivot).GetBonds():
                if nb_b.GetIdx() == b.GetIdx() or nb_b.GetBondType() != Chem.BondType.SINGLE:
                    continue
                w = nb_b.GetOtherAtomIdx(pivot)
                if mol_k.GetAtomWithIdx(w).GetTotalNumHs() < 1:
                    continue
                rw = Chem.RWMol(mol_k)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                rw.GetBondWithIdx(nb_b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                _accept(_try_sanitize_canon(rw))

    # (5b) 1-atom terminal relocation (move a degree-1 atom to another valid site)
    term_atoms = [i for i in range(n_atoms) if mol_k.GetAtomWithIdx(i).GetDegree() == 1]
    if len(term_atoms) <= 12:
        for ti in term_atoms:
            b_t = mol_k.GetAtomWithIdx(ti).GetBonds()[0]
            old_u = b_t.GetOtherAtomIdx(ti)
            bt = b_t.GetBondType()
            need_h = 2 if bt == Chem.BondType.DOUBLE else 1
            for new_v in range(n_atoms):
                if new_v == ti or new_v == old_u:
                    continue
                if mol_k.GetAtomWithIdx(new_v).GetTotalNumHs() < need_h:
                    continue
                rw = Chem.RWMol(mol_k)
                rw.RemoveBond(ti, old_u)
                rw.AddBond(ti, new_v, bt)
                _accept(_try_sanitize_canon(rw))

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--sft-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_best.pt")
    parser.add_argument("--grpo-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_grpo_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor")
    parser.add_argument("--out-name", type=str, default="universal_graph_search_verification.json")
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--ga-gens", type=int, default=2)
    parser.add_argument("--beam-k", type=int, default=4)
    parser.add_argument("--max-per-gen", type=int, default=180)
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

    print(f"=== [1/3] Loading Dataset, Dual Oracle & Pretrained RAG-Mol-Editor(s) ({device}, {amp_dtype}) ===")
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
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

    srmgt = SRMGTVerifier().to(device)
    srmgt.load_state_dict(torch.load(args.srmgt_ckpt, map_location=device, weights_only=True))
    srmgt.eval()
    for p in srmgt.parameters():
        p.requires_grad_(False)

    oracle = DualOracleScorer(srmgt, inv_model, device, amp_dtype)

    # Train-Only Retrieval Embeddings (0% test leak!)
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

    # Extract peak tensors for test eval only (fast!)
    all_pmz, all_pft, all_pmk = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)

    # Load SFT (+ optional GRPO) RAG-Mol-Editor
    ckpt_sft = torch.load(args.sft_ckpt, map_location=device, weights_only=False)
    tok = SmilesTokenizer(vocab=ckpt_sft["vocab"])
    max_len = 88
    tr_tok = np.zeros((n_tr, max_len), dtype=np.int16)
    for i, gi in enumerate(tr_idx):
        ids = tok.encode(smiles_arr[gi], max_len=max_len)
        tr_tok[i, : len(ids)] = ids

    editors: List[RAGMolEditorTransformer] = []
    m_sft = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.10).to(device)
    m_sft.load_state_dict(ckpt_sft["state_dict"])
    m_sft.eval()
    editors.append(m_sft)
    print(f"  Loaded SFT Editor from {args.sft_ckpt}")

    if args.grpo_ckpt and Path(args.grpo_ckpt).exists():
        ckpt_grpo = torch.load(args.grpo_ckpt, map_location=device, weights_only=False)
        m_grpo = RAGMolEditorTransformer(len(tok), d_model=384, n_heads=8, enc_layers=3, dec_layers=6, max_len=max_len, dropout=0.10).to(device)
        m_grpo.load_state_dict(ckpt_grpo["state_dict"])
        m_grpo.eval()
        editors.append(m_grpo)
        print(f"  Loaded GRPO Editor from {args.grpo_ckpt} (SFT + GRPO ensemble neural seeds!)")

    def solve_query(obs_dense_1d: np.ndarray, q_pmz_1: np.ndarray, q_pft_1: np.ndarray, q_pmk_1: np.ndarray):
        obs_norm = obs_dense_1d / max(float(obs_dense_1d.max()), 1e-6)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            q_sg, q_st, q_aux = inv_model.spec_enc(
                torch.from_numpy(q_pmz_1[None]).to(device),
                torch.from_numpy(q_pft_1[None]).to(device),
                torch.from_numpy(q_pmk_1[None]).to(device),
                torch.from_numpy(obs_norm[None]).to(device),
            )
            top_tr_loc = torch.topk(torch.matmul(q_sg.float(), tr_mg.float().T).squeeze(0), k=4).indices.cpu().numpy()
        q_sg_np, q_st_np = q_sg.float().cpu().numpy()[0], q_st.float().cpu().numpy()[0]
        aux_mw = float(q_aux.float().cpu().numpy()[0, 12] * 500.0)
        est_mw = estimate_mw_from_dense(obs_dense_1d, aux_mw)

        # ---- Stage A: Pure Neural RAG-Mol-Editor (SFT + GRPO) ----
        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_dense_1d[None], 4, axis=0)).to(device)
        s_den = torch.from_numpy(csr_to_dense_batch(indptr, mz, intensity, seed_gi)).to(device)
        m_o_t = torch.full((4,), est_mw, dtype=torch.float32, device=device)
        m_s_t = torch.from_numpy(mol_m0[seed_gi]).to(device)

        uniq: Dict[str, str] = {}
        n_samp = 8 if len(editors) > 1 else 12
        for ed in editors:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                r1_g = ed.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=True, n_samples=1)
                r1_s = ed.sample_edits(s_ids, o_rep, s_den, m_o_t, m_s_t, greedy=False, temperature=0.80, top_p=0.92, n_samples=n_samp)
            for arr in (r1_g.cpu().numpy(), r1_s.cpu().numpy()):
                for row in arr:
                    sm = tok.decode(row.tolist())
                    m = Chem.MolFromSmiles(sm)
                    if m is not None and m.GetNumAtoms() > 0:
                        ik = Chem.MolToInchiKey(m)[:14]
                        if ik not in uniq:
                            uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        cands_r1 = list(uniq.values())
        if not cands_r1:
            return None, None, None, [], est_mw
        dual_r1, fwd_r1, inv_r1, pspec_r1 = oracle.score_candidates_for_query(cands_r1, obs_dense_1d, q_sg_np, q_st_np)

        # Neural Round 2 (same as baseline)
        top3_r1 = np.argsort(-dual_r1)[: min(3, len(cands_r1))]
        r2_seed_smis = [cands_r1[k] for k in top3_r1 if pspec_r1[k] is not None]
        if r2_seed_smis:
            r2_tok = np.zeros((len(r2_seed_smis), max_len), dtype=np.int16)
            r2_ms = np.zeros(len(r2_seed_smis), dtype=np.float32)
            r2_sden = np.zeros((len(r2_seed_smis), 1000), dtype=np.float32)
            for ri_i, k_idx in enumerate(top3_r1[: len(r2_seed_smis)]):
                ids = tok.encode(cands_r1[k_idx], max_len=max_len)
                r2_tok[ri_i, : len(ids)] = ids
                r2_ms[ri_i] = float(Descriptors.ExactMolWt(Chem.MolFromSmiles(cands_r1[k_idx])))
                r2_sden[ri_i] = pspec_r1[k_idx]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                r2_s = editors[0].sample_edits(
                    torch.from_numpy(r2_tok).long().to(device),
                    torch.from_numpy(np.repeat(obs_dense_1d[None], len(r2_seed_smis), axis=0)).to(device),
                    torch.from_numpy(r2_sden).to(device),
                    torch.full((len(r2_seed_smis),), est_mw, dtype=torch.float32, device=device),
                    torch.from_numpy(r2_ms).to(device),
                    greedy=False, temperature=0.75, top_p=0.90, n_samples=10,
                )
            for row in r2_s.cpu().numpy():
                sm = tok.decode(row.tolist())
                m = Chem.MolFromSmiles(sm)
                if m is not None and m.GetNumAtoms() > 0:
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik not in uniq:
                        uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        cands_neural = list(uniq.values())
        dual_n, fwd_n, inv_n, _ = oracle.score_candidates_for_query(cands_neural, obs_dense_1d, q_sg_np, q_st_np)
        best_neural = cands_neural[int(np.argmax(dual_n))]

        # Maintain score table: ik -> (smi, dual, fwd, inv)
        scored: Dict[str, Tuple[str, float, float, float]] = {}
        for sm, ds, fs, isc in zip(cands_neural, dual_n, fwd_n, inv_n):
            ik = Chem.MolToInchiKey(Chem.MolFromSmiles(sm))[:14]
            scored[ik] = (sm, float(ds), float(fs), float(isc))

        # ---- Stage B: Universal Atomic Graph-Beam Search (0 Domain Rules!) ----
        best_gen1 = best_neural
        expanded_iks: Set[str] = set()
        for gen in range(1, args.ga_gens + 1):
            # Pick top-K unexpanded molecules by Dual-Oracle score
            ranked_all = sorted(scored.items(), key=lambda kv: -kv[1][1])
            parents = []
            for ik, (sm, ds, _fs, _is) in ranked_all:
                if ik not in expanded_iks:
                    parents.append((ik, sm))
                    expanded_iks.add(ik)
                if len(parents) >= args.beam_k:
                    break
            if not parents:
                break

            seen_iks = set(scored.keys())
            new_pool: Dict[str, Tuple[str, float]] = {}
            for _pik, psmi in parents:
                for csmi, cik, cmw in universal_atomic_neighbors(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    if cik not in new_pool:
                        new_pool[cik] = (csmi, abs(cmw - est_mw))

            if new_pool:
                # Prioritize candidates closest to estimated MW (100% general MS physics)
                sorted_new = sorted(new_pool.items(), key=lambda kv: kv[1][1])[: args.max_per_gen]
                new_iks = [k for k, _ in sorted_new]
                new_smis = [v[0] for _, v in sorted_new]
                d_new, f_new, i_new, _ = oracle.score_candidates_for_query(new_smis, obs_dense_1d, q_sg_np, q_st_np)
                for cik, csmi, ds, fs, isc in zip(new_iks, new_smis, d_new, f_new, i_new):
                    scored[cik] = (csmi, float(ds), float(fs), float(isc))

            cur_best = max(scored.values(), key=lambda x: x[1])[0]
            if gen == 1:
                best_gen1 = cur_best

        final_ranked = sorted(scored.values(), key=lambda x: -x[1])[:5]
        best_final = final_ranked[0][0]
        return best_neural, best_gen1, best_final, final_ranked, est_mw

    # ==================== [2/3] Benchmark A: Exact Same 400 Unseen Test Molecules ====================
    print(f"\n=== [2/3] Benchmark A: Universal Atomic Graph Search on {len(te_eval)} Unseen Test Mols ===")
    t_ev = time.time()
    n_exact = g1_exact = g2_exact = form_hits = valid_hits = 0
    n_tan, g2_tan = [], []
    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        b_neu, b_g1, b_g2, _rk, _emw = solve_query(obs, all_pmz[gi], all_pft[gi], all_pmk[gi])
        true_mol = Chem.MolFromSmiles(smiles_arr[gi])
        true_ik = Chem.MolToInchiKey(true_mol)[:14]
        true_form = rdMolDescriptors.CalcMolFormula(true_mol)
        true_mac = MACCSkeys.GenMACCSKeys(true_mol)

        if b_neu is not None:
            mn = Chem.MolFromSmiles(b_neu)
            if Chem.MolToInchiKey(mn)[:14] == true_ik:
                n_exact += 1
            n_tan.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(mn)))
        else:
            n_tan.append(0.0)

        if b_g1 is not None and Chem.MolToInchiKey(Chem.MolFromSmiles(b_g1))[:14] == true_ik:
            g1_exact += 1

        if b_g2 is not None:
            m2 = Chem.MolFromSmiles(b_g2)
            valid_hits += 1
            if Chem.MolToInchiKey(m2)[:14] == true_ik:
                g2_exact += 1
            if rdMolDescriptors.CalcMolFormula(m2) == true_form:
                form_hits += 1
            g2_tan.append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(m2)))
        else:
            g2_tan.append(0.0)

        if (qi + 1) % 50 == 0:
            c = qi + 1
            print(
                f"  Eval {c:3d}/{len(te_eval)} | Neural={n_exact/c*100:.2f}% (MACCS={np.mean(n_tan):.4f}) "
                f"-> Gen1={g1_exact/c*100:.2f}% -> Gen2={g2_exact/c*100:.2f}% "
                f"(Form={form_hits/c*100:.2f}%, MACCS={np.mean(g2_tan):.4f}) | {time.time()-t_ev:.0f}s"
            )

    n_ev = len(te_eval)
    res_400 = {
        "n": n_ev,
        "valid": valid_hits / n_ev,
        "neural_only_exact_top1": n_exact / n_ev,
        "neural_only_maccs_tan1": float(np.mean(n_tan)),
        "gen1_exact_top1": g1_exact / n_ev,
        "gen2_exact_top1": g2_exact / n_ev,
        "formula_top1": form_hits / n_ev,
        "maccs_tan1": float(np.mean(g2_tan)),
    }
    print(f"\n=== [Benchmark A Summary] n={n_ev} Unseen Test (100% PubChem-Free, 0 Domain Rules) ===")
    print(f"  Neural (SFT+GRPO) : Exact@1={res_400['neural_only_exact_top1']*100:.2f}% | MACCS={res_400['neural_only_maccs_tan1']:.4f}")
    print(f"  + Univ Graph Gen1 : Exact@1={res_400['gen1_exact_top1']*100:.2f}%")
    print(f"  + Univ Graph Gen2 : Exact@1={res_400['gen2_exact_top1']*100:.2f}% | Formula@1={res_400['formula_top1']*100:.2f}% | MACCS={res_400['maccs_tan1']:.4f}")

    # ==================== [3/3] Benchmark B: Real Unseen Cannabinoids (0% PubChem, 0 Domain Rules) ====================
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
        ("delta9-THCO (C23H32O3, MW 356)", SPEC1_PEAKS, "CCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)OC(=O)C"),
        ("HHCH (C22H34O2, MW 330)", SPEC2_PEAKS, "CCCCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)O"),
    ]
    real_results = []
    print("\n=== [3/3] Benchmark B: Universal Atomic Graph Search on Real Cannabinoids (0% PubChem, 0 Domain Rules) ===")
    for cname, plist, tsmi in real_cases:
        obs = np.zeros(1000, dtype=np.float32)
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000:
                obs[mi - 1] = max(obs[mi - 1], float(v))
        obs /= max(float(obs.max()), 1e-6)
        nz = np.where(obs > 0)[0]
        p_ind = np.array([0, len(nz)], dtype=np.int64)
        pmz_r, pft_r, pmk_r = extract_hybrid_peak_tensors(p_ind, (nz + 1).astype(np.int32), obs[nz], max_peaks=80, top_int=48)
        _bn, _bg1, _bg2, ranked, est_mw = solve_query(obs, pmz_r[0], pft_r[0], pmk_r[0])

        tmol = Chem.MolFromSmiles(tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)
        print(f"\n  Target: {cname} (Est MW={est_mw:.0f})")
        top_list = []
        for rk, (sm, dsc, fsc, isc) in enumerate(ranked, 1):
            m = Chem.MolFromSmiles(sm)
            ik = Chem.MolToInchiKey(m)[:14]
            mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(m))
            etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(m))
            form = rdMolDescriptors.CalcMolFormula(m)
            ex = (ik == tik)
            print(f"    #{rk}: Dual={dsc:.4f} (Fwd={fsc:.4f}, Inv={isc:.4f}) | {form:10s} | MACCS={mtan:.3f} | ECFP4={etan:.3f} | {'EXACT MATCH!' if ex else ''}")
            print(f"         SMILES: {sm}")
            top_list.append({"rank": rk, "smiles": sm, "formula": form, "dual": dsc, "fwd": fsc, "inv": isc, "maccs_tan": mtan, "ecfp4_tan": etan, "exact": ex})
        real_results.append({"target": cname, "top5": top_list})

    summary = {
        "ga_gens": args.ga_gens,
        "beam_k": args.beam_k,
        "max_per_gen": args.max_per_gen,
        "n_editors": len(editors),
        "benchmark_a_unseen400": res_400,
        "benchmark_b_real_cannabinoids_pubchem_free": real_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / args.out_name
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
