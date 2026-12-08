"""
Verification of BEST Adaptive Scoring:
  2-Parameter Calibrated Cosine Log-Posterior (Scale- & Noise-Floor-Invariant, 0 Overfitting, 0 Manual Ratio!)
      score(G | S_obs) = tau_fwd * Cos_SR-MGT(G, S_obs) + tau_inv * Sim_Peak2Graph(G, S_obs)
  where tau_fwd > 0 and tau_inv > 0 are fitted strictly by Listwise MLE on NIST17 Val split ONLY (0% test leak!).

Compares apples-to-apples on Benchmark A (400 unseen NIST17 test) AND Benchmark B (real d9-THCO & HHCH, 0% PubChem):
  - 0_fixed_v1        : Manual fixed 0.65 * SR-MGT_v1 + 0.35 * Peak2Graph_v3
  - 1_cal_cos_v1      : 2-param Val-calibrated tau_fwd * Cos(v1) + tau_inv * Sim(inv)
  - 2_cal_cos_v1v2    : 2-param Val-calibrated tau_fwd * Cos(v1+v2) + tau_inv * Sim(inv)  [BEST]
  - 3_cal_cos_v1v2_u  : 3-param Val-calibrated (+ non-negative v1/v2 disagreement penalty)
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from eval_adaptive_scoring_3methods import TripleOracleExtractor
from eval_universal_graph_search import universal_atomic_neighbors
from train_rag_mol_editor import (
    Peak2GraphLIv3,
    RAGMolEditorTransformer,
    SRMGTVerifier,
    SmilesTokenizer,
    csr_to_dense_batch,
    estimate_mw_from_dense,
    extract_hybrid_peak_tensors,
)
from train_srmgt_v2 import SRMGTForwardV2


class CalibratedCosine2P(nn.Module):
    """Strictly positive 2-parameter calibrated cosine log-posterior (0 overfitting, scale-invariant)."""

    def __init__(self):
        super().__init__()
        self.log_tf = nn.Parameter(torch.tensor(2.5))
        self.log_ti = nn.Parameter(torch.tensor(2.0))

    def forward(self, fwd: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_tf) * fwd + torch.exp(self.log_ti) * inv

    def params_dict(self) -> Dict[str, float]:
        tf = float(torch.exp(self.log_tf).item())
        ti = float(torch.exp(self.log_ti).item())
        return {
            "tau_fwd": round(tf, 4),
            "tau_inv": round(ti, 4),
            "effective_ratio_fwd": round(tf / (tf + ti), 4),
            "effective_ratio_inv": round(ti / (tf + ti), 4),
        }


class CalibratedCosine3PUnc(nn.Module):
    """3-parameter version adding a strictly non-negative v1/v2 epistemic disagreement penalty."""

    def __init__(self):
        super().__init__()
        self.log_tf = nn.Parameter(torch.tensor(2.5))
        self.log_ti = nn.Parameter(torch.tensor(2.0))
        self.raw_td = nn.Parameter(torch.tensor(-2.0))

    def forward(self, fwd: torch.Tensor, inv: torch.Tensor, dis: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_tf) * fwd + torch.exp(self.log_ti) * inv - F.softplus(self.raw_td) * dis

    def params_dict(self) -> Dict[str, float]:
        tf = float(torch.exp(self.log_tf).item())
        ti = float(torch.exp(self.log_ti).item())
        td = float(F.softplus(self.raw_td).item())
        return {
            "tau_fwd": round(tf, 4),
            "tau_inv": round(ti, 4),
            "tau_dis": round(td, 4),
            "effective_ratio_fwd": round(tf / (tf + ti), 4),
            "effective_ratio_inv": round(ti / (tf + ti), 4),
        }


def fit_listwise(model: nn.Module, tensors_list: List[Tuple], steps: int = 80, lr: float = 5e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    last_loss = 0.0
    for _ in range(steps):
        tot = 0.0
        for item in tensors_list:
            inputs, pos_idx = item[:-1], item[-1]
            logits = model(*inputs)
            loss = F.cross_entropy(logits.unsqueeze(0), pos_idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
        last_loss = tot / max(len(tensors_list), 1)
    model.eval()
    return last_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--srmgt-v1-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--srmgt-v2-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v2_forward\srmgt_v2_best.pt")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--sft-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_best.pt")
    parser.add_argument("--grpo-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor\rag_mol_editor_grpo_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rag_mol_editor")
    parser.add_argument("--val-n", type=int, default=200)
    parser.add_argument("--eval-n", type=int, default=400)
    parser.add_argument("--ga-gens", type=int, default=2)
    parser.add_argument("--beam-k", type=int, default=4)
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

    print(f"=== [1/4] Loading Dataset & Models ({device}, {amp_dtype}) ===")
    meta = pd.read_parquet(root / "cache_full" / "meta.parquet")
    spec = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = spec["indptr"], spec["mz"], spec["intensity"]
    smiles_arr = meta["smiles"].astype(str).values
    inv_splits = meta["split"].values
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)

    tr_idx = np.where(inv_splits == "train")[0]
    va_eval = np.where(inv_splits == "val")[0][: args.val_n]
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

    extractor = TripleOracleExtractor(srmgt_v1, srmgt_v2, inv_model, device, amp_dtype)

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

    all_pmz, all_pft, all_pmk = extract_hybrid_peak_tensors(indptr, mz, intensity, max_peaks=80, top_int=48)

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

    def generate_pool(obs_dense_1d, q_pmz_1, q_pft_1, q_pmk_1, beam_scorer_fn=None):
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

        seed_gi = tr_idx[top_tr_loc]
        s_ids = torch.from_numpy(tr_tok[top_tr_loc]).long().to(device)
        o_rep = torch.from_numpy(np.repeat(obs_dense_1d[None], 4, axis=0)).to(device)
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
                    sm = tok.decode(row.tolist())
                    m = Chem.MolFromSmiles(sm)
                    if m is not None and m.GetNumAtoms() > 0:
                        ik = Chem.MolToInchiKey(m)[:14]
                        if ik not in uniq:
                            uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

        if not uniq:
            return [], [], q_sg_np, q_st_np, est_mw

        expanded: Set[str] = set()
        for _gen in range(args.ga_gens):
            cands = list(uniq.values())
            iks = list(uniq.keys())
            st = extractor.extract_candidate_features(cands, obs_dense_1d, q_sg_np, q_st_np, est_mw)
            beam_sc = beam_scorer_fn(st) if beam_scorer_fn is not None else st["z_eq"]
            order = np.argsort(-beam_sc)
            parents = []
            for idx in order:
                if iks[idx] not in expanded:
                    parents.append((iks[idx], cands[idx]))
                    expanded.add(iks[idx])
                if len(parents) >= args.beam_k:
                    break
            if not parents:
                break
            seen_iks = set(uniq.keys())
            new_pool: Dict[str, Tuple[str, float]] = {}
            for _pik, psmi in parents:
                for csmi, cik, cmw in universal_atomic_neighbors(psmi, est_mw, seen_iks, max_mw_diff=18.0):
                    if cik not in new_pool:
                        new_pool[cik] = (csmi, abs(cmw - est_mw))
            for cik, (csmi, _dm) in sorted(new_pool.items(), key=lambda kv: kv[1][1])[: args.max_per_gen]:
                uniq[cik] = csmi

        return list(uniq.keys()), list(uniq.values()), q_sg_np, q_st_np, est_mw

    # ==================== [2/4] Fit 2-Param & 3-Param Calibrated Cosine on Val ONLY (0% Test Leak!) ====================
    print(f"\n=== [2/4] Calibrating 2-Param & 3-Param Cosine Log-Posterior on {len(va_eval)} Val Mols (0% Test Leak!) ===")
    t_val = time.time()
    val_v1, val_v1v2, val_v1v2_u = [], [], []
    for qi, gi in enumerate(va_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        iks, smis, q_sg, q_st, est_mw = generate_pool(obs, all_pmz[gi], all_pft[gi], all_pmk[gi])
        if not smis:
            continue
        true_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles_arr[gi]))[:14]
        if true_ik not in iks:
            continue
        pos = torch.tensor([iks.index(true_ik)], device=device)
        st = extractor.extract_candidate_features(smis, obs, q_sg, q_st, est_mw)
        f1 = torch.from_numpy(st["fwd_v1"]).to(device)
        fb = torch.from_numpy(st["fwd_blend"]).to(device)
        iv = torch.from_numpy(st["inv"]).to(device)
        ds = torch.from_numpy(st["feats"][:, 6]).to(device)
        val_v1.append((f1, iv, pos))
        val_v1v2.append((fb, iv, pos))
        val_v1v2_u.append((fb, iv, ds, pos))
        if (qi + 1) % 50 == 0:
            print(f"  Val {qi+1}/{len(va_eval)} | Hit-in-pool={len(val_v1)}/{qi+1} ({len(val_v1)/(qi+1)*100:.1f}%) | {time.time()-t_val:.0f}s")

    cal_v1 = CalibratedCosine2P().to(device)
    cal_v1v2 = CalibratedCosine2P().to(device)
    cal_v1v2_u = CalibratedCosine3PUnc().to(device)

    l1 = fit_listwise(cal_v1, val_v1)
    l2 = fit_listwise(cal_v1v2, val_v1v2)
    l3 = fit_listwise(cal_v1v2_u, val_v1v2_u)
    print(f"  1_cal_cos_v1     | Val CE={l1:.4f} | {cal_v1.params_dict()}")
    print(f"  2_cal_cos_v1v2   | Val CE={l2:.4f} | {cal_v1v2.params_dict()}")
    print(f"  3_cal_cos_v1v2_u | Val CE={l3:.4f} | {cal_v1v2_u.params_dict()}")
    del val_v1, val_v1v2, val_v1v2_u

    def score_all(st: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            f1 = torch.from_numpy(st["fwd_v1"]).to(device)
            fb = torch.from_numpy(st["fwd_blend"]).to(device)
            iv = torch.from_numpy(st["inv"]).to(device)
            ds = torch.from_numpy(st["feats"][:, 6]).to(device)
            return {
                "0_fixed_065_035": st["base_dual"],
                "1_cal_cos_v1": cal_v1(f1, iv).cpu().numpy(),
                "2_cal_cos_v1v2": cal_v1v2(fb, iv).cpu().numpy(),
                "3_cal_cos_v1v2_u": cal_v1v2_u(fb, iv, ds).cpu().numpy(),
            }

    # Use Val-calibrated 2_cal_cos_v1v2 as the beam guide at test time (ZERO manual ratios anywhere!)
    def best_beam_fn(st: Dict[str, np.ndarray]) -> np.ndarray:
        with torch.no_grad():
            fb = torch.from_numpy(st["fwd_blend"]).to(device)
            iv = torch.from_numpy(st["inv"]).to(device)
            return cal_v1v2(fb, iv).cpu().numpy()

    # ==================== [3/4] Benchmark A: Exact Same 400 Independent Unseen Test Mols ====================
    print(f"\n=== [3/4] Benchmark A: Calibrated Cosine Verification on {len(te_eval)} Unseen Test Mols ===")
    t_ev = time.time()
    m_names = ["0_fixed_065_035", "1_cal_cos_v1", "2_cal_cos_v1v2", "3_cal_cos_v1v2_u"]
    stats = {m: {"exact": 0, "form": 0, "maccs": [], "strong_m_exact": 0, "strong_m_n": 0, "weak_m_exact": 0, "weak_m_n": 0} for m in m_names}
    oracle_upper = 0

    for qi, gi in enumerate(te_eval):
        obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi]))[0]
        iks, smis, q_sg, q_st, est_mw = generate_pool(obs, all_pmz[gi], all_pft[gi], all_pmk[gi], beam_scorer_fn=best_beam_fn)
        true_mol = Chem.MolFromSmiles(smiles_arr[gi])
        true_ik = Chem.MolToInchiKey(true_mol)[:14]
        true_form = rdMolDescriptors.CalcMolFormula(true_mol)
        true_mac = MACCSkeys.GenMACCSKeys(true_mol)

        if not smis:
            for m in m_names:
                stats[m]["maccs"].append(0.0)
            continue
        if true_ik in iks:
            oracle_upper += 1
        st = extractor.extract_candidate_features(smis, obs, q_sg, q_st, est_mw)
        is_weak_m = float(st["m_plus_conf"]) < 0.05
        sc_dict = score_all(st)
        for m in m_names:
            bi = int(np.argmax(sc_dict[m]))
            bm = Chem.MolFromSmiles(smis[bi])
            ex = (iks[bi] == true_ik)
            stats[m]["exact"] += int(ex)
            stats[m]["form"] += int(rdMolDescriptors.CalcMolFormula(bm) == true_form)
            stats[m]["maccs"].append(DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(bm)))
            if is_weak_m:
                stats[m]["weak_m_n"] += 1; stats[m]["weak_m_exact"] += int(ex)
            else:
                stats[m]["strong_m_n"] += 1; stats[m]["strong_m_exact"] += int(ex)
        if (qi + 1) % 100 == 0:
            c = qi + 1
            print(
                f"  Eval {c:3d}/{len(te_eval)} (PoolRecall={oracle_upper/c*100:.1f}%) | "
                + " | ".join(f"{m}={stats[m]['exact']/c*100:.2f}%" for m in m_names)
                + f" | {time.time()-t_ev:.0f}s"
            )

    n_ev = len(te_eval)
    bench_a = {"n": n_ev, "pool_recall": oracle_upper / n_ev, "methods": {}}
    print(f"\n=== [Benchmark A Final Summary] n={n_ev} Unseen Test (PoolRecall={oracle_upper/n_ev*100:.2f}%) ===")
    for m in m_names:
        d = stats[m]
        rec = {
            "exact_top1": d["exact"] / n_ev,
            "formula_top1": d["form"] / n_ev,
            "maccs_tan1": float(np.mean(d["maccs"])),
            "strong_m_exact": d["strong_m_exact"] / max(d["strong_m_n"], 1),
            "weak_m_exact": d["weak_m_exact"] / max(d["weak_m_n"], 1),
        }
        bench_a["methods"][m] = rec
        print(
            f"  {m:18s} | Exact@1={rec['exact_top1']*100:.2f}% | Form={rec['formula_top1']*100:.2f}% "
            f"| MACCS={rec['maccs_tan1']:.4f} | StrongM+={rec['strong_m_exact']*100:.1f}% | WeakM+={rec['weak_m_exact']*100:.1f}%"
        )

    # ==================== [4/4] Benchmark B: Real Unseen Cannabinoids (0% PubChem, 0 Rules) ====================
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
    print("\n=== [4/4] Benchmark B: Real Unseen Cannabinoids (0% PubChem, 0 Rules) ===")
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
        iks, smis, q_sg, q_st, est_mw = generate_pool(obs, pmz_r[0], pft_r[0], pmk_r[0], beam_scorer_fn=best_beam_fn)
        st = extractor.extract_candidate_features(smis, obs, q_sg, q_st, est_mw)
        sc_dict = score_all(st)

        tmol = Chem.MolFromSmiles(tsmi)
        tik = Chem.MolToInchiKey(tmol)[:14]
        tmac = MACCSkeys.GenMACCSKeys(tmol)
        ecfp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        tfp = ecfp_gen.GetFingerprint(tmol)
        in_pool = (tik in iks)
        print(f"\n  Target: {cname} (Pool={len(smis)}, Exact-in-pool={in_pool})")
        case_out = {"target": cname, "pool_size": len(smis), "exact_in_pool": in_pool, "methods": {}}
        for m in m_names:
            order = np.argsort(-sc_dict[m])
            exact_rank = int(np.where(np.array([iks[k] == tik for k in order]))[0][0]) + 1 if in_pool else -1
            top3 = []
            for rk, k in enumerate(order[:3], 1):
                mol = Chem.MolFromSmiles(smis[k])
                mtan = DataStructs.TanimotoSimilarity(tmac, MACCSkeys.GenMACCSKeys(mol))
                etan = DataStructs.TanimotoSimilarity(tfp, ecfp_gen.GetFingerprint(mol))
                form = rdMolDescriptors.CalcMolFormula(mol)
                top3.append({"rank": rk, "smiles": smis[k], "formula": form, "score": float(sc_dict[m][k]), "maccs": mtan, "ecfp4": etan, "exact": (iks[k] == tik)})
            case_out["methods"][m] = {"exact_rank": exact_rank, "top3": top3}
            t1 = top3[0]
            print(f"    {m:18s} | ExactRank={exact_rank:3d} | #1: {t1['formula']:10s} MACCS={t1['maccs']:.3f} ECFP4={t1['ecfp4']:.3f} {'EXACT #1!' if t1['exact'] else ''}")
        bench_b.append(case_out)

    summary = {
        "val_n": args.val_n,
        "eval_n": args.eval_n,
        "calibrated_params": {
            "1_cal_cos_v1": cal_v1.params_dict(),
            "2_cal_cos_v1v2": cal_v1v2.params_dict(),
            "3_cal_cos_v1v2_u": cal_v1v2_u.params_dict(),
        },
        "benchmark_a_unseen400": bench_a,
        "benchmark_b_real_cannabinoids": bench_b,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json = out_dir / "best_calibrated_cosine_verification.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
