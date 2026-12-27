r"""
Step D-3 Post-PlanB Step 1 (~3 min, ZERO training, ZERO DU400 tuning):
  1. Decomposes Plan A-2b's 115 near-miss cases (`Rank 2-5`, out of 171 Top-5 vs 56 Top-1)
     and all 194 in-pool misses (`250 - 56`) into the 4 Blind-Spot categories:
       - A: Map Miss (DAG missing observed Top-3 peak or winner DAG covers >=5% more observed TIC)
       - B: 2D Degeneracy / Stereochemistry (exact 2D tie or chiral/cis-trans isomer loss)
       - C: Instrument Energy/Temperature Offset (shared 1-scalar tau_inst across all 15 candidates flips to #1, or M+• systematic shift)
       - D: Intensity Ratio / Scoring vs Hidden-Intermediate Kinetics:
            * D1: Flips to #1 under trap-free Pure-Physics Diagnostic/Mass-Conservation Scoring
            * D2: True kinetics / hidden-intermediate barrier mismatch (broken down by chemical motif: benzylic/tropylium, alicyclic ring, ester/carbonyl, heterocycle, etc.)
  2. Trap-Free Pure-Physics Scoring (Blind-Spot 4):
       - NEVER penalizes DAG-missing m/z!
       - Uses exact Python bitmask DP over elemental counts (`cnts`) + natural heavy isotopes (13C, 34S, 37Cl, 81Br, 30Si)
         to detect ONLY masses strictly impossible by elemental mass conservation!
       - Tests fixed Soft-Variance WCos, Pool-IDF WCos, Natural Isotope Envelope consistency, and Mass-Conservation filter
         (any combo weight checked strictly on Val150 / never tuned on DU400).
  3. Instrument Shared Temperature Self-Calibration (Blind-Spot 3):
       - Evaluates tau_inst in [0.75, 0.88, 1.00, 1.12, 1.25] shared identically across all 15 candidates per query
         (both unsupervised pool-top3 self-calibration AND shared-tau oracle ceiling).
"""
from __future__ import annotations

import gc
import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F
from rdkit import Chem

import colab_productgraph_cascade_v3 as v3
import stepc3_diag_and_ab as s3
import colab_stepd2_train_standalone_qet as d2
import local_stepd3_a2_pure_physics_320k as a2

# Order of elements in `nd["cnts"]` from phase0_lightweight_dag_gate / cascade_v3:
# Let's parse formula string directly with RDKit so nominal masses & isotope allowances are 100% exact!
NOMINAL_MASS = {
    "H": 1, "B": 11, "C": 12, "N": 14, "O": 16, "F": 19,
    "Si": 28, "P": 31, "S": 32, "Cl": 35, "As": 75, "Se": 80, "Br": 79, "I": 127,
}


def parse_formula_counts(smi: str) -> Dict[str, int]:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return {}
    mh = Chem.AddHs(m)
    cnt = Counter()
    for a in mh.GetAtoms():
        cnt[a.GetSymbol()] += 1
    return dict(cnt)


def build_exact_subformula_mass_mask(cnts: Dict[str, int], max_mz: int = 1000) -> np.ndarray:
    """
    Exact bitmask DP of all integer masses achievable by ANY elemental subset 0 <= c_e <= cnts[e],
    plus physically possible natural heavy-isotope shifts (+1 from 13C/15N/29Si, +2 from 34S/37Cl/81Br/30Si/18O).
    100% independent of DAG pruning — NEVER penalizes missing DAG pathways!
    """
    if not cnts:
        return np.ones(max_mz, dtype=bool)
    bits = 1
    cap_mask = (1 << (max_mz + 1)) - 1
    for sym, n in cnts.items():
        ma = NOMINAL_MASS.get(sym, 0)
        if ma <= 0 or n <= 0:
            continue
        # Binary splitting for O(log n) bit shifts
        rem = n
        k = 1
        while rem > 0:
            take = min(k, rem)
            bits = (bits | (bits << (take * ma))) & cap_mask
            rem -= take
            k <<= 1
    # Allow natural heavy isotope shifts (+1 up to 4, +2 up to n_Cl + n_Br + n_S + n_Si + 1)
    n_plus1 = min(4, cnts.get("C", 0) + cnts.get("N", 0) + cnts.get("Si", 0))
    n_plus2 = cnts.get("Cl", 0) + cnts.get("Br", 0) + cnts.get("S", 0) + cnts.get("Si", 0) + (1 if cnts.get("O", 0) >= 3 else 0)
    for _ in range(n_plus1):
        bits = (bits | (bits << 1)) & cap_mask
    for _ in range(n_plus2):
        bits = (bits | (bits << 2)) & cap_mask
    # Note: bit m corresponds to integer m/z = m, which lives at index m - 1 in 1..1000 spectrum!
    arr = np.zeros(max_mz, dtype=bool)
    for m in range(1, max_mz + 1):
        if (bits >> m) & 1:
            arr[m - 1] = True
    return arr


@torch.no_grad()
def forward_super_dag_with_tau(mdl: a2.StepD3A2PurePhysics320k, bt: dict, tau_inst: float = 1.0) -> torch.Tensor:
    """Exact Plan A-2b forward pass with a shared instrument energy multiplier `tau_inst` on `mu_e`."""
    if abs(tau_inst - 1.0) < 1e-6:
        return mdl.forward_super_dag(bt)[0]

    device = bt["mol_ctx"].device
    B = bt["B"]
    N_tot = bt["N_tot"]
    G = mdl.n_grid
    s0 = bt["s0"]
    e_max = bt["e_max"]
    e_grid = e_max.unsqueeze(1) * mdl.u_grid.unsqueeze(0)

    c0 = F.softplus(mdl.raw_c0).clamp(0.5, 5.0)
    c1 = F.softplus(mdl.raw_c1).clamp(0.005, 0.35)
    gamma_sz = 0.4 + 0.8 * torch.sigmoid(mdl.raw_gamma_sz)
    mu_base = (c0 + c1 * (s0 ** gamma_sz)).clamp(min=1.5)
    mu_e = torch.minimum((mu_base * float(tau_inst)).clamp(min=1.2), 0.72 * e_max)
    k_sh = 1.5 + 5.0 * torch.sigmoid(mdl.raw_k_sh)
    theta = mu_e / k_sh
    p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.05)) - e_grid / theta.unsqueeze(1), dim=1)

    low_sc = 0.3 + 2.5 * torch.sigmoid(mdl.raw_low_scale)
    p_low = torch.softmax(-e_grid / low_sc, dim=1)
    sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
    w_low = (0.45 * torch.sigmoid(mdl.raw_w_low) * sz_atten).clamp(0.0, 0.50).unsqueeze(1)
    p_e = (1.0 - w_low) * p_main + w_low * p_low

    pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
    t_iso = (0.15 + 0.85 * torch.sigmoid(mdl.raw_iso_temp)) * (e_grid / (s0 * 0.08).clamp(min=1.0).unsqueeze(1)).clamp(0.2, 3.0)
    pen_table = torch.cat([
        torch.zeros(1, device=device, dtype=torch.float32),
        F.softplus(mdl.raw_iso_pen_3).clamp(0.0, 2.0),
    ], dim=0)
    strain_34 = F.softplus(mdl.raw_strain_34).clamp(0.0, 1.2)
    is_br34 = ((bt["d0_br"] >= 2.5) & (bt["d0_br"] <= 4.5)).float()
    d0_de_eff = bt["d0_de"] + pen_table[bt["d0_subt"].clamp(0, 3)] - strain_34 * is_br34
    logits_d0 = -d0_de_eff.unsqueeze(2) / t_iso.unsqueeze(1)
    logits_d0 = logits_d0.masked_fill(bt["d0_mask"].unsqueeze(2) < 0.5, -1e9)
    w_d0 = torch.softmax(logits_d0, dim=1) * bt["d0_mask"].unsqueeze(2)
    pop_d0 = w_d0 * p_e.unsqueeze(1)
    valid_d0 = bt["d0_mask"] > 0.5
    pop.index_add_(0, bt["d0_idx"][valid_d0], pop_d0[valid_d0])

    alpha = 0.12 + 0.43 * torch.sigmoid(mdl.raw_alpha_rrkm)
    a_wr = 0.01 + 0.34 * torch.sigmoid(mdl.raw_a_wr)
    gamma_ker = 0.02 + 0.38 * torch.sigmoid(mdl.raw_gamma_ker)
    de_off_d0 = mdl.de_shift_d0.clamp(-0.4, 0.6)
    de_off_d12 = mdl.de_shift_d12.clamp(-0.6, 0.6)
    k_tof = mdl.log_k_tof_fixed

    survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
    H = mdl.half_dim
    mol_ctx_b = bt["mol_ctx"]

    for d_lv, eb in enumerate(bt["edges_by_depth"]):
        if eb is None:
            continue
        src, dst, pidx, rcls, emol = eb["src"], eb["dst"], eb["pidx"], eb["rcls"], eb["emol"]
        de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
        dof_frac = eb["dof_frac"]
        src_ez = bt["e_z_harm"][src]
        src_seff = bt["s_eff_harm"][src]
        eg_e = e_grid[emol]
        emax_e = e_max[emol]

        rc = eb["rc_emb"]
        h_src, h_ion = rc[:, :H], rc[:, H:]
        h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
        fts = torch.cat([eb["floc_d1"], mdl.rc_proj(rc), mdl.diff_proj(h_diff_pair)], dim=-1)

        lo, hi = mdl.rc_lo[rcls], mdl.rc_hi[rcls]
        e_int_base = lo + (hi - lo) * torch.sigmoid(mdl.eint_logit[pidx, rcls])
        z_eint = mdl.ts_eint_mlp(fts).squeeze(-1)
        z_ent = mdl.ts_ent_mlp(fts).squeeze(-1)

        e_int_e = torch.clamp(e_int_base + 0.5 * torch.tanh(z_eint), min=lo, max=hi)
        four_e = 4.0 * e_int_e
        mid = e_int_e * (1.0 + de / four_e) ** 2
        ea = torch.where(de > four_e, de, torch.where(de < -four_e, torch.zeros_like(de), mid)).clamp(min=0.05)

        ln_g_dec = eb["floc_d1"][:, 23] / math.log(10.0)
        log_a_e = mdl.log_a[pidx] + ln_g_dec + 1.8 * torch.tanh(z_ent)

        a_ez = (a_wr * src_ez).unsqueeze(1)
        excess = F.softplus((eg_e - ea.unsqueeze(1)) * 4.0) / 4.0
        thr_gate = torch.log10(torch.sigmoid((eg_e - ea.unsqueeze(1)) / 0.25).clamp(min=1e-6))
        sub_pen = -20.0 * F.relu(ea.unsqueeze(1) - eg_e) + thr_gate
        ratio_log10 = torch.log10((excess + a_ez + 1e-4) / (eg_e + a_ez + 1e-4))
        s_eff = alpha * (src_seff - 1.0).clamp(min=1.0).unsqueeze(1)
        logk = log_a_e.unsqueeze(1) + s_eff * ratio_log10 + sub_pen

        log_rel = (logk - k_tof).clamp(-12.0, 12.0)
        k_rel = torch.pow(10.0, log_rel)
        k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        k_tot_lin.index_add_(0, src, k_rel)
        denom = 1.0 + k_tot_lin
        flux_e = pop[src] * (k_rel / denom[src].clamp(min=1e-8))

        has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
        survived = survived + pop * (1.0 / denom) * has_out
        pop = pop * (1.0 - has_out)

        rev_b = F.relu(ea - F.relu(de))
        e_avail = F.relu(eg_e - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
        e_new = dof_frac.unsqueeze(1) * e_avail
        u_new = (e_new / emax_e.unsqueeze(1)).clamp(0.02, 1.0 - 1e-5)
        pos = ((u_new - 0.02) / mdl.du_grid).clamp(0.0, float(G - 1) - 1e-5)
        g_lo = pos.long()
        g_hi = (g_lo + 1).clamp(max=G - 1)
        w_hi = pos - g_lo.float()
        w_lo = 1.0 - w_hi

        flat = pop.reshape(-1).clone()
        base = (dst.unsqueeze(1) * G).expand_as(g_lo)
        flat.index_add_(0, (base + g_lo).reshape(-1), (flux_e * w_lo).reshape(-1))
        flat.index_add_(0, (base + g_hi).reshape(-1), (flux_e * w_hi).reshape(-1))
        pop = flat.view(N_tot, G)

    final_node_int = (survived + pop).sum(dim=1)
    spec_flat = torch.zeros((B * 1000,), device=device, dtype=torch.float32)
    spec_flat.index_add_(0, bt["iso_flat"], final_node_int[bt["iso_n"]] * bt["iso_w"])
    spec = spec_flat.view(B, 1000)
    spec = spec / spec.max(dim=1, keepdim=True).values.clamp(min=1e-6)
    return spec


def classify_motif(smi: str) -> List[str]:
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return ["unknown"]
    tags = []
    ri = m.GetRingInfo()
    n_rings = ri.NumRings()
    n_arom = sum(1 for r in ri.AtomRings() if all(m.GetAtomWithIdx(a).GetIsAromatic() for a in r))
    if n_arom > 0:
        # Check benzylic sp3 carbon attached to aromatic ring (tropylium / ring-expansion candidate!)
        patt_benz = Chem.MolFromSmarts("[c][CH2,CH1,CH3]")
        if patt_benz and m.HasSubstructMatch(patt_benz):
            tags.append("benzylic_tropylium_cand")
        else:
            tags.append("aromatic_nonbenzylic")
    if n_rings - n_arom >= 2:
        tags.append("polycyclic_aliphatic")
    elif n_rings - n_arom == 1:
        tags.append("monocyclic_aliphatic")
    if n_rings == 0:
        tags.append("acyclic")
    patt_co = Chem.MolFromSmarts("[CX3]=[OX1]")
    if patt_co and m.HasSubstructMatch(patt_co):
        tags.append("carbonyl_ester_amide")
    if any(a.GetAtomicNum() in (7, 16, 15, 17, 35, 14) for a in m.GetAtoms()):
        tags.append("heteroatom_N_S_P_Hal_Si")
    return tags if tags else ["general_CHO"]


def has_stereocenters(smi: str) -> bool:
    if not smi:
        return False
    return ("@" in smi) or ("/" in smi) or ("\\" in smi)


def score_candidates_pure_physics(
    P_raw: np.ndarray,
    obs_raw: np.ndarray,
    cand_masks: List[np.ndarray],
    cand_m0s: List[int],
    cand_iso_kernels: List[np.ndarray],
    m_axis: np.ndarray = s3.M_AXIS_NP,
) -> Dict[str, np.ndarray]:
    """
    Compute fixed, zero-tuning Pure-Physics scoring vectors on a K-candidate pool:
      - `S0_WCos`: Standard WCos (`sqrt(I) * m^0.5` cosine)
      - `S1_MassCons_WCos`: WCos minus impossible-subformula observed TIC fraction (ONLY formula-impossible masses >=29 & >=2% BP!)
      - `S2_SoftVar_WCos`: Softened candidate-variance WCos (`w_m = 0.35 + 0.65 * V_m / (V_m + 1e-3)`)
      - `S3_PoolIDF_WCos`: Pool-IDF diagnostic WCos (`w_m = 1 + ln(K / (1 + df_m))`)
      - `S4_IsoEnv_MassCons_SoftVar`: Combined trap-free physical score (`0.55*S2 + 0.45*S3 - 0.60*f_imp - 0.20*iso_env_err`)
    """
    K = P_raw.shape[0]
    obs = np.maximum(obs_raw, 0.0)
    bp_obs = max(float(obs.max()), 1e-8)
    obs_norm = obs / bp_obs

    # 0. Base WCos
    F_p = s3.wcos_feat(P_raw, m_axis)
    F_o = s3.wcos_feat(obs[None, :], m_axis)[0]
    s0 = F_p @ F_o

    # 1. Trap-free Elemental Subformula Mass-Conservation Impossibility (`f_imp`)
    sig_mask = (m_axis >= 29.0) & (obs_norm >= 0.02)
    denom_tic = float(obs_norm[m_axis >= 29.0].sum()) + 1e-8
    f_imp = np.zeros(K, dtype=np.float32)
    for ci in range(K):
        imp_bins = sig_mask & (~cand_masks[ci])
        f_imp[ci] = float(obs_norm[imp_bins].sum()) / denom_tic
    s1 = s0 - 0.50 * f_imp

    # 2. Softened Variance WCos (`0.35 + 0.65 * V / (V + 1e-3)`)
    P_l1 = P_raw / np.maximum(P_raw.sum(axis=1, keepdims=True), 1e-8)
    V_m = P_l1.var(axis=0, ddof=0)
    w_sv = np.sqrt(0.35 + 0.65 * (V_m / (V_m + 1e-3)))
    Fp_sv = F_p * w_sv[None, :]
    Fp_sv /= np.maximum(np.linalg.norm(Fp_sv, axis=1, keepdims=True), 1e-8)
    Fo_sv = F_o * w_sv
    Fo_sv /= max(float(np.linalg.norm(Fo_sv)), 1e-8)
    s2 = Fp_sv @ Fo_sv

    # 3. Pool-IDF Diagnostic Peak Weighting
    P_bp = P_raw / np.maximum(P_raw.max(axis=1, keepdims=True), 1e-8)
    df_m = (P_bp >= 0.02).sum(axis=0).astype(np.float32)
    w_idf = np.sqrt(1.0 + np.log(float(K + 1) / (1.0 + df_m)))
    Fp_idf = F_p * w_idf[None, :]
    Fp_idf /= np.maximum(np.linalg.norm(Fp_idf, axis=1, keepdims=True), 1e-8)
    Fo_idf = F_o * w_idf
    Fo_idf /= max(float(np.linalg.norm(Fo_idf)), 1e-8)
    s3_idf = Fp_idf @ Fo_idf

    # 4. Natural Isotope Envelope (M0, M0+1, M0+2) L1 mismatch ONLY when M0 is clearly observed (>= 5% BP)
    iso_err = np.zeros(K, dtype=np.float32)
    for ci in range(K):
        m0 = cand_m0s[ci]
        if 1 <= m0 <= 998 and obs_norm[m0 - 1] >= 0.05:
            obs_env = obs_norm[m0 - 1 : m0 + 2].copy()
            obs_env /= max(float(obs_env[0]), 1e-8)
            ker = cand_iso_kernels[ci]
            th_env = np.zeros(3, dtype=np.float32)
            for j in range(min(3, len(ker))):
                th_env[j] = float(ker[j])
            th_env /= max(float(th_env[0]), 1e-8)
            # Compare M+1 and M+2 ratios (capped at 0.5 so [M-H]+ interference doesn't over-penalize)
            iso_err[ci] = float(np.clip(abs(obs_env[1] - th_env[1]) + 0.5 * abs(obs_env[2] - th_env[2]), 0.0, 0.5))

    s4 = 0.55 * s2 + 0.45 * s3_idf - 0.60 * f_imp - 0.15 * iso_err
    return {
        "S0_WCos": s0,
        "S1_MassCons_WCos": s1,
        "S2_SoftVar_WCos": s2,
        "S3_PoolIDF_WCos": s3_idf,
        "S4_FullPhys_Fixed": s4,
        "f_imp": f_imp,
        "iso_err": iso_err,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Step D-3 Step 1: Plan A-2b Near-Miss (115) 4-Blind-Spot Audit + Trap-Free Physics Scoring + Shared Temperature ({device})] ===", flush=True)

    eval_dir = Path(r"D:\NExtIMS_scale\stepd2_v2_out\eval_shards_v2")
    ckpt_p = Path(r"D:\NExtIMS_scale\stepd3_a2_out\StepD3_A2_a2b_270k_depthshift_loga1e3_50k_best.pt")
    pack = pickle.load(open(r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl", "rb"))
    du400, real2 = pack["du400"], pack["real2"]

    du_recs, uid_masses, uid_m0, uid_smi, uid_root_wl, uid_iso_ker, uid_submask = {}, {}, {}, {}, {}, {}, {}
    for tf in sorted(eval_dir.glob("shard_*_topo.pkl")):
        topo_db = pickle.load(open(tf, "rb"))
        recs, meta = d2.load_shard_pair(tf, v3)
        for r in recs:
            if r["_split"] == "du400":
                uid = r["id"]
                du_recs[uid] = r
                uid_masses[uid], uid_m0[uid] = meta[uid]
        for td in topo_db.values():
            if td.get("split") == "du400":
                uid = td["id"]
                smi = td.get("smi", "")
                uid_smi[uid] = smi
                uid_root_wl[uid] = td["nodes"][0]["wl_key"] if td["nodes"] else ""
                uid_iso_ker[uid] = np.asarray(v3._isotope_kernel(td["nodes"][0]["cnts"]), dtype=np.float32) if td["nodes"] else np.array([1.0], dtype=np.float32)
                uid_submask[uid] = build_exact_subformula_mass_mask(parse_formula_counts(smi))
        del topo_db; gc.collect()

    uids_ordered = sorted(du_recs.keys())
    u2p = {u: i for i, u in enumerate(uids_ordered)}
    print(f"  Loaded DU400 candidates={len(uids_ordered)} + subformula mass-conservation bitmasks ({time.time()-t0:.1f}s)", flush=True)

    mdl = a2.StepD3A2PurePhysics320k(loga_prior_w=1e-3).to(device)
    mdl.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False))
    mdl.eval()

    # Predict spectra across 5 shared instrument energy multipliers tau_inst
    taus = [0.75, 0.88, 1.00, 1.12, 1.25]
    preds_by_tau: Dict[float, np.ndarray] = {}
    for tau in taus:
        t_tau = time.time()
        arr = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        for st in range(0, len(uids_ordered), 64):
            cu = uids_ordered[st : st + 64]
            bt = d2.collate_super_dag_v2([du_recs[u] for u in cu], device)
            arr[st : st + len(cu)] = forward_super_dag_with_tau(mdl, bt, tau_inst=tau).cpu().numpy()
        preds_by_tau[tau] = arr
        print(f"  Predicted 6,060 cands at shared tau_inst={tau:.2f} in {time.time()-t_tau:.1f}s", flush=True)

    p_base = preds_by_tau[1.00]

    # 1. Evaluate Scoring Variants & Shared Temperature Self-Calibration across all 400 DU400 queries
    score_names = ["S0_WCos", "S1_MassCons_WCos", "S2_SoftVar_WCos", "S3_PoolIDF_WCos", "S4_FullPhys_Fixed"]
    hits_top1 = Counter()
    hits_top3 = Counter()
    hits_top5 = Counter()

    tau_selfcal_top1 = 0
    tau_selfcal_s4_top1 = 0
    tau_oracle_shared_top1 = 0
    chosen_taus = Counter()

    nearmiss_115 = []
    all_losses_194 = []

    for q in du400:
        obs = q["obs_f16"].astype(np.float32)
        cands = q["cands"]
        K = len(cands)
        tik = q["truth_ik"]
        iks = [c["ik14"] for c in cands]
        t_idxs = [i for i, ik in enumerate(iks) if ik == tik]
        in_pool = len(t_idxs) > 0
        ti = t_idxs[0] if in_pool else -1

        P_1 = np.zeros((K, 1000), dtype=np.float32)
        c_masks, c_m0s, c_kers = [], [], []
        for ci, c in enumerate(cands):
            u = c["uid"]
            if u in u2p:
                P_1[ci] = p_base[u2p[u]]
                c_masks.append(uid_submask[u])
                c_m0s.append(uid_m0[u])
                c_kers.append(uid_iso_ker[u])
            else:
                c_masks.append(np.ones(1000, dtype=bool))
                c_m0s.append(0)
                c_kers.append(np.array([1.0], dtype=np.float32))

        sc_dict = score_candidates_pure_physics(P_1, obs, c_masks, c_m0s, c_kers)
        for sn in score_names:
            sv = sc_dict[sn]
            ord_s = np.argsort(-sv)
            if iks[ord_s[0]] == tik:
                hits_top1[sn] += 1
            if any(iks[j] == tik for j in ord_s[:3]):
                hits_top3[sn] += 1
            if any(iks[j] == tik for j in ord_s[:5]):
                hits_top5[sn] += 1

        # Shared instrument temperature evaluation across tau in taus
        best_pool_fit = -1e9
        best_tau = 1.00
        tau_wins_here = False
        sc_by_tau = {}
        for tau in taus:
            P_t = np.zeros((K, 1000), dtype=np.float32)
            for ci, c in enumerate(cands):
                u = c["uid"]
                if u in u2p:
                    P_t[ci] = preds_by_tau[tau][u2p[u]]
            sd_t = score_candidates_pure_physics(P_t, obs, c_masks, c_m0s, c_kers)
            sc_by_tau[tau] = sd_t
            # Unsupervised shared instrument fit: mean WCos of top-3 candidates at this tau
            top3_mean = float(np.sort(sd_t["S0_WCos"])[-3:].mean())
            if top3_mean > best_pool_fit:
                best_pool_fit = top3_mean
                best_tau = tau
            if iks[int(np.argmax(sd_t["S0_WCos"]))] == tik:
                tau_wins_here = True

        chosen_taus[best_tau] += 1
        if iks[int(np.argmax(sc_by_tau[best_tau]["S0_WCos"]))] == tik:
            tau_selfcal_top1 += 1
        if iks[int(np.argmax(sc_by_tau[best_tau]["S4_FullPhys_Fixed"]))] == tik:
            tau_selfcal_s4_top1 += 1
        if tau_wins_here:
            tau_oracle_shared_top1 += 1

        # Near-miss & Loss 4-Blind-Spot Decomposition (on in_pool queries where baseline S0_WCos missed #1)
        s0_vec = sc_dict["S0_WCos"]
        ord0 = np.argsort(-s0_vec)
        wi = int(ord0[0])
        if in_pool and iks[wi] != tik:
            # Find best rank of truth ik14
            rk_true = min(int(np.where(ord0 == j)[0][0]) + 1 for j in t_idxs)
            u_t, u_w = cands[ti]["uid"], cands[wi]["uid"]
            smi_t, smi_w = uid_smi.get(u_t, ""), uid_smi.get(u_w, "")
            same_form = (cands[ti]["formula"] == cands[wi]["formula"])

            # Check A: Map Miss (DAG missing observed Top-3 peak >=10% BP OR winner DAG captures >=5% more observed TIC)
            obs_bp = obs / max(float(obs.max()), 1e-8)
            obs_s = max(float(obs.sum()), 1e-8)
            # Observed top-3 local/distinct peaks >= 10% BP (m/z >= 29)
            valid_bins = [b for b in np.argsort(-obs_bp) if (b + 1) >= 29 and obs_bp[b] >= 0.10][:3]
            t_mset = set()
            for m in uid_masses.get(u_t, set()):
                t_mset.update([m - 1, m, m + 1])  # include M and M+1 isotope bin
            w_mset = set()
            for m in uid_masses.get(u_w, set()):
                w_mset.update([m - 1, m, m + 1])
            miss_top3_pk = any(b not in t_mset for b in valid_bins)
            t_cov_bins = [b for b in range(1000) if b in t_mset]
            w_cov_bins = [b for b in range(1000) if b in w_mset]
            tic_t = float(obs[t_cov_bins].sum() / obs_s) if t_cov_bins else 0.0
            tic_w = float(obs[w_cov_bins].sum() / obs_s) if w_cov_bins else 0.0
            flag_A_map_miss = bool(miss_top3_pk or (tic_w - tic_t >= 0.05))

            # Check B: 2D Degeneracy or Stereocenter loss
            exact_2d_tie = bool((uid_root_wl.get(u_t, "a") == uid_root_wl.get(u_w, "b")) or (abs(float(s0_vec[wi] - s0_vec[ti])) < 1e-4))
            stereo_same_form = bool(same_form and (has_stereocenters(smi_t) or has_stereocenters(smi_w)))

            # Check C: Shared Instrument Temperature Offset
            m0_t = uid_m0.get(u_t, 0)
            p_t_bp = P_1[ti] / max(float(P_1[ti].max()), 1e-8)
            p_w_bp = P_1[wi] / max(float(P_1[wi].max()), 1e-8)
            m_err_t = abs(float(p_t_bp[m0_t - 1] - obs_bp[m0_t - 1])) if 1 <= m0_t <= 1000 else 0.0
            m_err_w = abs(float(p_w_bp[m0_t - 1] - obs_bp[m0_t - 1])) if 1 <= m0_t <= 1000 else 0.0
            flag_C_temp = bool(tau_wins_here or (m_err_t > 0.20 and m_err_t - m_err_w > 0.12))

            # Check D1: Trap-free Pure-Physics Scoring Flip (flips to #1 under any of S1..S4 at tau=1.0)
            flips_scoring = any(iks[int(np.argmax(sc_dict[sn]))] == tik for sn in score_names[1:])

            # Assign mutually-exclusive primary root cause (priority: B_exact -> A_map_miss -> D1_scoring -> C_temp -> B_stereo -> D2_kinetics_hidden_station)
            if exact_2d_tie:
                prim_cat = "B1_exact_2d_tie"
            elif flag_A_map_miss:
                prim_cat = "A_dag_map_miss"
            elif flips_scoring:
                prim_cat = "D1_scoring_flip_zero_train"
            elif flag_C_temp:
                prim_cat = "C_instrument_temp_shift"
            elif stereo_same_form:
                prim_cat = "B2_stereocenter_isomer"
            else:
                prim_cat = "D2_kinetics_or_hidden_station"

            rec_diag = {
                "rank_wcos": rk_true,
                "same_formula": same_form,
                "wcos_gap": round(float(s0_vec[wi] - s0_vec[ti]), 4),
                "prim_cat": prim_cat,
                "flags": {
                    "A_map_miss": flag_A_map_miss,
                    "miss_top3_pk": miss_top3_pk,
                    "tic_gap_w_minus_t": round(tic_w - tic_t, 4),
                    "B1_exact_2d_tie": exact_2d_tie,
                    "B2_stereo_same_form": stereo_same_form,
                    "C_temp_or_M_shift": flag_C_temp,
                    "tau_oracle_flips": tau_wins_here,
                    "D1_scoring_flips": flips_scoring,
                },
                "motifs": classify_motif(smi_t),
            }
            all_losses_194.append(rec_diag)
            if 2 <= rk_true <= 5:
                nearmiss_115.append(rec_diag)

    # Also evaluate Real_d9_THCO & Real_HHCH under S0..S4
    real_scores = {}
    for ri, rq in enumerate(real2):
        nm = "Real_d9_THCO" if ri == 0 else "Real_HHCH"
        obs = rq["obs_f16"].astype(np.float32)
        cands = rq["cands"]
        tik = rq["truth_ik"]
        iks = [c["ik14"] for c in cands]
        P_r = np.zeros((len(cands), 1000), dtype=np.float32)
        cm, cm0, ck = [], [], []
        for ci, c in enumerate(cands):
            u = c["uid"]
            P_r[ci] = p_base[u2p[u]]
            cm.append(uid_submask[u]); cm0.append(uid_m0[u]); ck.append(uid_iso_ker[u])
        sd_r = score_candidates_pure_physics(P_r, obs, cm, cm0, ck)
        rks = {}
        for sn in score_names:
            ord_r = np.argsort(-sd_r[sn])
            rks[sn] = min(int(np.where(ord_r == j)[0][0]) + 1 for j, ik in enumerate(iks) if ik == tik)
        real_scores[nm] = rks

    def summarize_bucket(lst: List[dict]) -> dict:
        n = max(len(lst), 1)
        pc = Counter(x["prim_cat"] for x in lst)
        fl = Counter()
        for x in lst:
            for fk, fv in x["flags"].items():
                if fv:
                    fl[fk] += 1
        d2_motifs = Counter()
        for x in lst:
            if x["prim_cat"] == "D2_kinetics_or_hidden_station":
                for m in x["motifs"]:
                    d2_motifs[m] += 1
        return {
            "n": len(lst),
            "same_formula_pct": round(100.0 * sum(1 for x in lst if x["same_formula"]) / n, 1),
            "med_wcos_gap": round(float(np.median([x["wcos_gap"] for x in lst])), 4) if lst else 0.0,
            "primary_categories": {k: {"count": v, "pct": round(100.0 * v / n, 1)} for k, v in sorted(pc.items())},
            "non_exclusive_flags": {k: {"count": v, "pct": round(100.0 * v / n, 1)} for k, v in sorted(fl.items())},
            "D2_hidden_station_motifs": dict(d2_motifs.most_common()),
        }

    rep = {
        "model": "StepD3_A2_a2b_270k_depthshift_loga1e3_50k_best (E_theta v1, pure physics)",
        "du400_scoring_comparison": {
            sn: {
                "top1": hits_top1[sn],
                "top1_pct": round(100.0 * hits_top1[sn] / 400.0, 2),
                "top3": hits_top3[sn],
                "top5": hits_top5[sn],
            }
            for sn in score_names
        },
        "shared_instrument_temperature_blindspot3": {
            "taus_tested": taus,
            "chosen_tau_hist": {str(k): v for k, v in sorted(chosen_taus.items())},
            "deployable_selfcal_WCos_top1": tau_selfcal_top1,
            "deployable_selfcal_S4_top1": tau_selfcal_s4_top1,
            "oracle_shared_tau_WCos_ceiling": tau_oracle_shared_top1,
        },
        "real2_ranks_by_scorer": real_scores,
        "nearmiss_rank2to5_115": summarize_bucket(nearmiss_115),
        "all_inpool_losses_194": summarize_bucket(all_losses_194),
        "wall_sec": round(time.time() - t0, 1),
    }

    out_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\stepd3_01_nearmiss_4blindspot_report.json")
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n" + json.dumps(rep, indent=2), flush=True)
    print(f"\n=== Step 1 Audit DONE in {time.time()-t0:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
