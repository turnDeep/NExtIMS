"""
NExtIMS v3.3 Scorer: SR-MGT v3 (Cascade + Isomer-Diff + Peak-Ratio)
                   + Peak2Graph-LI v3 Bias-Corrected Inverse Matching (C_i)
                   + Pairwise Discriminative-Peak Comparison
                   + Auxiliary In-Pool Presence Gating

Strict 0%-Test-Leak protocol on cached Double-Unseen pools:
  - fit_records  (200 queries): fit pairwise Bradley-Terry scorer & presence model
  - gate_records (150 queries): tune conditional Top-1 replacement margin tau
  - test_records (400 queries): untouched Double-Unseen 400 evaluation
  - real_records (  2 queries): Real Shimadzu GC-MS (delta9-THCO & HHCH)
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

import rank_v31
from train_inverse_peak2graph_v3 import Peak2GraphLIv3
from train_rag_mol_editor import _featurize_mol_dual


def dense_spectra_to_hybrid_peaks(specs: np.ndarray, max_peaks: int = 80, top_int: int = 48):
    """Convert dense (N, 1000) spectra to Peak2Graph-LI v3 hybrid peak tensors."""
    n = specs.shape[0]
    peak_mz = np.zeros((n, max_peaks), dtype=np.int16)
    peak_feat = np.zeros((n, max_peaks, 10), dtype=np.float32)
    peak_mask = np.zeros((n, max_peaks), dtype=np.bool_)
    row_buf = np.zeros(1005, dtype=np.float32)

    for i in range(n):
        row = specs[i].astype(np.float32)
        nz = np.where(row > 1e-6)[0]
        if len(nz) == 0:
            continue
        m_arr = (nz + 1).astype(np.int32)
        in_arr = row[nz]
        max_i = float(in_arr.max())
        if max_i <= 0:
            continue
        in_norm = in_arr / max_i
        sum_i = float(in_norm.sum()) + 1e-6
        max_mz = int(m_arr.max())
        row_buf[m_arr] = in_norm

        if len(m_arr) <= max_peaks:
            sel = np.arange(len(m_arr))
        else:
            idx_int = np.argpartition(in_norm, -top_int)[-top_int:]
            chosen = np.zeros(len(m_arr), dtype=np.bool_)
            chosen[idx_int] = True
            rem_slots = max_peaks - int(chosen.sum())
            rem_idx = np.where((~chosen) & (in_norm >= 0.001))[0]
            if len(rem_idx) > rem_slots:
                chosen[rem_idx[np.argpartition(m_arr[rem_idx], -rem_slots)[-rem_slots:]]] = True
            else:
                chosen[rem_idx] = True
                still = max_peaks - int(chosen.sum())
                if still > 0:
                    rem2 = np.where(~chosen)[0]
                    if len(rem2) > still:
                        chosen[rem2[np.argpartition(in_norm[rem2], -still)[-still:]]] = True
                    else:
                        chosen[rem2] = True
            sel = np.where(chosen)[0]

        m_sel = m_arr[sel]
        i_sel = in_norm[sel]
        order = np.argsort(m_sel)
        m_sel, i_sel = m_sel[order], i_sel[order]
        k = len(m_sel)
        peak_mz[i, :k] = m_sel
        peak_mask[i, :k] = True

        # Exact 10 peak features matching train_inverse_peak2graph_v3.py
        ranks = np.argsort(np.argsort(-i_sel)).astype(np.float32) / max(k - 1, 1)
        iso_p1 = row_buf[np.minimum(m_sel + 1, 1004)] / np.maximum(i_sel, 1e-4)
        iso_p2 = row_buf[np.minimum(m_sel + 2, 1004)] / np.maximum(i_sel, 1e-4)
        iso_m1 = row_buf[np.maximum(m_sel - 1, 0)] / np.maximum(i_sel, 1e-4)
        pf = np.stack([
            i_sel,
            np.sqrt(i_sel),
            np.log1p(i_sel * 100.0) / math.log(101.0),
            i_sel / sum_i,
            m_sel.astype(np.float32) / 1000.0,
            (max_mz - m_sel).astype(np.float32) / 1000.0,
            ranks,
            np.clip(iso_p1, 0.0, 2.0),
            np.clip(iso_p2, 0.0, 2.0),
            np.clip(iso_m1, 0.0, 2.0),
        ], axis=-1)
        peak_feat[i, :k] = pf
        row_buf[m_arr] = 0.0

    return peak_mz, peak_feat, peak_mask


@torch.no_grad()
def encode_all_molecules_p2g(p2g: Peak2GraphLIv3, smiles_list: List[str], device: torch.device, amp_dtype) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Encode unique SMILES once with Peak2Graph-LI v3 molecule encoder."""
    p2g.eval()
    valid = []
    for s in smiles_list:
        f = _featurize_mol_dual(s)
        if f is not None:
            valid.append((s, f))

    out = {}
    for st in range(0, len(valid), 256):
        chunk = valid[st : st + 256]
        fp1 = np.vstack([f[0] for _, f in chunk])
        fp2 = np.vstack([f[1] for _, f in chunk])
        desc = np.vstack([f[2] for _, f in chunk])
        form = np.vstack([f[3] for _, f in chunk]).astype(np.float32) / 20.0  # (B, 12)
        m0 = np.array([[f[10] / 500.0] for _, f in chunk], dtype=np.float32)  # (B, 1)
        fp_x = torch.cat([
            torch.log1p(torch.from_numpy(fp1).to(device).float()),
            torch.log1p(torch.from_numpy(fp2).to(device).float()),
            torch.from_numpy(desc).to(device).float(),
            torch.from_numpy(form).to(device).float(),
            torch.from_numpy(m0).to(device).float(),
        ], dim=1)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            mg, mt = p2g.mol_enc(fp_x)
        mg_np = mg.float().cpu().numpy().astype(np.float16)
        mt_np = mt.float().cpu().numpy().astype(np.float16)
        for bi, (s, _) in enumerate(chunk):
            out[s] = (mg_np[bi], mt_np[bi])
    return out


@torch.no_grad()
def encode_spectra_p2g(p2g: Peak2GraphLIv3, specs: np.ndarray, device: torch.device, amp_dtype) -> Tuple[np.ndarray, np.ndarray]:
    """Encode a batch of dense (N, 1000) spectra with Peak2Graph-LI v3 spectrum encoder."""
    p2g.eval()
    n = specs.shape[0]
    pmz, pft, pmk = dense_spectra_to_hybrid_peaks(specs)
    out_g = np.zeros((n, 512), dtype=np.float32)
    out_t = np.zeros((n, 8, 96), dtype=np.float32)
    for st in range(0, n, 256):
        ed = min(n, st + 256)
        raw = specs[st:ed].astype(np.float32)
        mx = np.maximum(raw.max(axis=1, keepdims=True), 1e-8)
        raw_n = raw / mx
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            zg, zt, _ = p2g.spec_enc(
                torch.from_numpy(pmz[st:ed]).to(device),
                torch.from_numpy(pft[st:ed]).to(device),
                torch.from_numpy(pmk[st:ed]).to(device),
                torch.from_numpy(raw_n).to(device),
            )
        out_g[st:ed] = zg.float().cpu().numpy()
        out_t[st:ed] = zt.float().cpu().numpy()
    return out_g, out_t


def compute_p2g_sim_matrix(zs_g: np.ndarray, zs_t: np.ndarray, zm_g: np.ndarray, zm_t: np.ndarray, sg: float, sm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Peak2Graph-LI v3 similarity matrix between N_s spectra and N_m molecules.
    Returns (sim_g, sim_m, combined) each of shape (N_s, N_m).
    """
    sim_g = zs_g @ zm_g.T  # (N_s, N_m)
    # zs_t: (N_s, M, D), zm_t: (N_m, M, D) -> max over mol tokens, mean over spec tokens
    # Compute in float32 via einsum: (N_s, M_s, N_m, M_m)
    tok_dots = np.einsum("smd,nkd->smnk", zs_t, zm_t, optimize=True)
    sim_m = tok_dots.max(axis=-1).mean(axis=1)  # (N_s, N_m)
    comb = (sg * sim_g + sm * sim_m) / (sg + sm)
    return sim_g, sim_m, comb


def attach_p2g_bias_corrected_features(
    cache: dict,
    p2g: Peak2GraphLIv3,
    mol_embs: Dict[str, Tuple[np.ndarray, np.ndarray]],
    obs_g: np.ndarray,
    obs_t: np.ndarray,
    device: torch.device,
    amp_dtype,
    pred_mode: str = "triple",
) -> None:
    """
    For every record in fit/gate/test/real, compute:
      - raw_inv_comb: S_inv(S_obs, G_i)
      - debias_inv_comb: C_i = S_inv(S_obs, G_i) - mean_j S_inv(S_hat_j, G_i)
      - debias_inv_g: global component of C_i
      - debias_inv_m: motif component of C_i
      - self_inv_comb: S_inv(S_hat_i, G_i) (forward-inverse self-consistency)
    """
    sg = float(p2g.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm = float(p2g.log_scale_m.exp().clamp(8.0, 28.0).item())

    t1 = time.time()
    all_pred = []
    rec_refs = []
    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in cache[sk]:
            if pred_mode == "v3_single":
                p_use = r["p3"]
            elif pred_mode == "dual_v12":
                p_use = 0.5 * r["p1"] + 0.5 * r["p2"]
            else:  # triple
                p_use = (r["p1"] + r["p2"] + r["p3"]) / 3.0
            all_pred.append(p_use)
            rec_refs.append((sk, r, len(r["smiles"])))

    pred_mat = np.vstack(all_pred)
    pred_g, pred_t = encode_spectra_p2g(p2g, pred_mat, device, amp_dtype)
    print(f"  [Peak2Graph-LI v3] Encoded {len(pred_mat):,} pred ({pred_mode}) spectra in {time.time()-t1:.1f}s", flush=True)

    off = 0
    for idx_r, (_, r, nc) in enumerate(rec_refs):
        zm_g = np.zeros((nc, 512), dtype=np.float32)
        zm_t = np.zeros((nc, 8, 96), dtype=np.float32)
        for ci, smi in enumerate(r["smiles"]):
            if smi in mol_embs:
                zm_g[ci] = mol_embs[smi][0].astype(np.float32)
                zm_t[ci] = mol_embs[smi][1].astype(np.float32)

        # S_inv(S_obs, G_i): (1, nc)
        og_sim, om_sim, oc_sim = compute_p2g_sim_matrix(
            obs_g[idx_r : idx_r + 1], obs_t[idx_r : idx_r + 1], zm_g, zm_t, sg, sm
        )
        # S_inv(S_hat_j, G_i): (nc, nc)
        pg_sim, pm_sim, pc_sim = compute_p2g_sim_matrix(
            pred_g[off : off + nc], pred_t[off : off + nc], zm_g, zm_t, sg, sm
        )
        off += nc

        # Bias-corrected inverse match: C_i = S_inv(S_obs, G_i) - mean_j S_inv(S_hat_j, G_i)
        r[f"p2g_raw_{pred_mode}"] = oc_sim[0].astype(np.float32)
        r[f"p2g_debias_{pred_mode}"] = (oc_sim[0] - pc_sim.mean(axis=0)).astype(np.float32)
        r[f"p2g_debias_g_{pred_mode}"] = (og_sim[0] - pg_sim.mean(axis=0)).astype(np.float32)
        r[f"p2g_debias_m_{pred_mode}"] = (om_sim[0] - pm_sim.mean(axis=0)).astype(np.float32)
        # Self-consistency gap: how much worse is obs vs own predicted spectrum?
        r[f"p2g_self_gap_{pred_mode}"] = (oc_sim[0] - np.diag(pc_sim)).astype(np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mx = np.maximum(x.max(axis=-1, keepdims=True), 1e-8)
    return x / mx


def _log100(x: np.ndarray) -> np.ndarray:
    return np.log1p(x * 100.0)


def _bin_idx(p: np.ndarray) -> np.ndarray:
    return (np.arange(1000) // 100) * 5 + np.searchsorted([0.005, 0.02, 0.1, 0.5], p, side="right")


def build_v33_pairwise_features(
    r: dict,
    scale: np.ndarray,
    mode: str,
    k_top: int = 12,
) -> dict:
    """
    Build rich pairwise + unary candidate features for top-k eligible candidates.
    Pairwise feature vector x(A, B) is antisymmetric: x(A, B) = -x(B, A).
    """
    obs = _unit(r["obs"])
    ids = tuple(r["ids"])
    n = len(ids)
    neural = np.asarray(r["neural"], dtype=np.float64)

    if mode == "v3_single":
        p_main = _unit(r["p3"])
        s_base = rank_v31.views(obs, p_main) @ np.array([0.35, 0.35, 0.30])
        p_spread = np.zeros_like(p_main)
        s_spread = np.zeros(n, dtype=np.float64)
        s1_for_elig = s_base
    elif mode == "dual_v12":
        p1, p2 = _unit(r["p1"]), _unit(r["p2"])
        p_main = _unit(0.5 * p1 + 0.5 * p2)
        s1 = rank_v31.views(obs, p1) @ np.array([0.35, 0.35, 0.30])
        s2 = rank_v31.views(obs, p2) @ np.array([0.35, 0.35, 0.30])
        s_base = 0.5 * (s1 + s2)
        p_spread = np.abs(p1 - p2)
        s_spread = np.abs(s1 - s2)
        s1_for_elig = s1
    else:  # triple
        p1, p2, p3 = _unit(r["p1"]), _unit(r["p2"]), _unit(r["p3"])
        p_main = _unit((p1 + p2 + p3) / 3.0)
        s1 = rank_v31.views(obs, p1) @ np.array([0.35, 0.35, 0.30])
        s2 = rank_v31.views(obs, p2) @ np.array([0.35, 0.35, 0.30])
        s3 = rank_v31.views(obs, p3) @ np.array([0.35, 0.35, 0.30])
        s_base = (s1 + s2 + s3) / 3.0
        p_spread = np.std(np.stack([p1, p2, p3], axis=0), axis=0)
        s_spread = np.std(np.stack([s1, s2, s3], axis=0), axis=0)
        s1_for_elig = s3

    order = np.argsort(-s_base, kind="stable")
    lead = int(order[0])
    # Eligible set: top-k by base + top-k by primary + top-6 by bias-corrected Peak2Graph!
    p2g_debias = r[f"p2g_debias_{mode}"].astype(np.float64)
    p2g_raw = r[f"p2g_raw_{mode}"].astype(np.float64)
    p2g_dg = r[f"p2g_debias_g_{mode}"].astype(np.float64)
    p2g_dm = r[f"p2g_debias_m_{mode}"].astype(np.float64)
    p2g_sg = r[f"p2g_self_gap_{mode}"].astype(np.float64)

    elig_set = set(order[:k_top].tolist()) | set(np.argsort(-s1_for_elig, kind="stable")[:k_top].tolist()) | set(np.argsort(-p2g_debias, kind="stable")[:6].tolist())
    # Keep same formula as baseline leader OR allow all if formula differs? Follow v3.1/v3.2: same formula filter keeps high precision,
    # while still allowing leader itself.
    lead_form = r["formulas"][lead]
    active = [lead] + [int(i) for i in order[1:] if (int(i) in elig_set and r["formulas"][int(i)] == lead_form)]
    active = np.asarray(active, dtype=np.int64)
    m = len(active)

    # Precompute log-spectra and per-peak uncertainty for active candidates
    lo = _log100(obs)
    obs_mask = obs > 0
    lp = _log100(p_main[active])  # (m, 1000)
    err_obs = np.abs(lo[None, :] - lp)  # (m, 1000)
    # Peak uncertainty from calibrated scale + ensemble spread
    sig = np.vstack([scale[_bin_idx(p_main[idx])] for idx in active]) + 0.5 * _log100(p_spread[active])

    # Unary features (m, 7)
    u_feat = np.column_stack([
        s_base[active],
        p2g_debias[active],
        p2g_raw[active],
        p2g_dg[active],
        p2g_dm[active],
        p2g_sg[active],
        neural[active],
        -s_spread[active],
    ])  # (m, 8)

    # Direct pairwise discriminative-peak features P[a, b, :] (m, m, 3)
    # Feature 0: observed-peak discriminative residual diff (weighted by |lp_a - lp_b|^2 / (|lp_a - lp_b|^2 + sig^2))
    # Feature 1: censored/unobserved over-prediction penalty (obs == 0, pred > 0.02)
    # Feature 2: top-15 pairwise discriminative peak log-ratio agreement
    pair_feat = np.zeros((m, m, 3), dtype=np.float64)
    over_pred = np.maximum(0.0, lp - _log100(np.array([0.015]))[0]) * (~obs_mask)[None, :]  # (m, 1000)
    for a in range(m):
        for b in range(a + 1, m):
            diff_ab = np.abs(lp[a] - lp[b])
            u_ab = 0.5 * (sig[a] ** 2 + sig[b] ** 2) + 1e-4
            w_disc = (diff_ab ** 2) / (diff_ab ** 2 + u_ab)

            # 0: observed-peak discriminative residual advantage of A over B
            w_obs = w_disc * obs_mask
            denom_o = w_obs.sum() + 1e-6
            f0 = float((w_obs * (err_obs[b] - err_obs[a])).sum() / denom_o)

            # 1: unobserved-peak over-prediction advantage of A over B
            w_un = w_disc * (~obs_mask)
            denom_u = w_un.sum() + 1e-6
            f1 = float((w_un * (over_pred[b] - over_pred[a])).sum() / denom_u)

            # 2: pairwise log-ratio consistency on top-8 observed discriminative peaks
            obs_idx = np.where(obs_mask)[0]
            if len(obs_idx) >= 2:
                sc_pk = w_obs[obs_idx] * (lo[obs_idx] + 0.1)
                top_k = obs_idx[np.argsort(-sc_pk)[: min(8, len(obs_idx))]]
                # Pairwise ratio error among top_k
                o_mat = lo[top_k][:, None] - lo[top_k][None, :]
                ra_mat = lp[a, top_k][:, None] - lp[a, top_k][None, :]
                rb_mat = lp[b, top_k][:, None] - lp[b, top_k][None, :]
                f2 = float(np.abs(rb_mat - o_mat).mean() - np.abs(ra_mat - o_mat).mean())
            else:
                f2 = 0.0

            pair_feat[a, b] = [f0, f1, f2]
            pair_feat[b, a] = [-f0, -f1, -f2]

    # Query-level summary features for auxiliary in-pool presence predictor (4 dims)
    top_s = float(s_base[lead])
    gap_s = float(s_base[lead] - s_base[order[1]]) if n > 1 else 0.0
    top_p2g = float(p2g_raw[lead])
    max_debias = float(p2g_debias[active].max())
    q_feat = np.array([top_s, gap_s, top_p2g, max_debias], dtype=np.float64)

    return {
        "ids": ids,
        "order": order,
        "active": active,
        "u_feat": u_feat,
        "pair_feat": pair_feat,
        "q_feat": q_feat,
        "truth_ik": r["truth_ik"],
        "name": r.get("name", r["truth_ik"]),
    }


def fit_pairwise_bt(pools: List[dict], ridge: float = 0.25) -> dict:
    """Fit convex L2-regularized Bradley-Terry pairwise ranker on (unary_diff + pair_feat)."""
    X_list, w_list = [], []
    for p in pools:
        sub_ids = [p["ids"][i] for i in p["active"]]
        if p["truth_ik"] not in sub_ids or len(sub_ids) < 2:
            continue
        ti = sub_ids.index(p["truth_ik"])
        m = len(sub_ids)
        u = p["u_feat"]
        pf = p["pair_feat"]
        rows = []
        for j in range(m):
            if j == ti:
                continue
            x = np.concatenate([u[ti] - u[j], pf[ti, j]])
            rows.append(x)
        X_list.append(np.vstack(rows))
        w_list.extend([1.0 / len(rows)] * len(rows))

    X = np.vstack(X_list)
    w = np.asarray(w_list, dtype=np.float64)
    w /= w.sum()
    sd = np.maximum(np.sqrt(w @ (X ** 2)), 1e-6)
    Xn = X / sd

    beta = np.zeros(Xn.shape[1], dtype=np.float64)
    L_max = float(np.linalg.eigvalsh(Xn.T @ (Xn * w[:, None])).max())
    step = 1.0 / (0.25 * L_max + ridge)
    for _ in range(6000):
        q = np.exp(-np.logaddexp(0.0, Xn @ beta))
        new_b = beta - step * (-Xn.T @ (w * q) + ridge * beta)
        new_b[0] = max(0.0, new_b[0])  # keep forward base score nonnegative
        if np.max(np.abs(new_b - beta)) < 1e-10:
            beta = new_b
            break
        beta = new_b

    # Fit auxiliary logistic presence predictor P(truth in active pool | q_feat)
    Q = np.vstack([p["q_feat"] for p in pools])
    y_pres = np.array([1.0 if p["truth_ik"] in [p["ids"][i] for i in p["active"]] else 0.0 for p in pools])
    qm, qs = Q.mean(axis=0), np.maximum(Q.std(axis=0), 1e-6)
    Qn = np.column_stack([np.ones(len(Q)), (Q - qm) / qs])
    wb = np.zeros(Qn.shape[1], dtype=np.float64)
    for _ in range(1000):
        pr = 1.0 / (1.0 + np.exp(-np.clip(Qn @ wb, -20, 20)))
        grad = (Qn.T @ (pr - y_pres)) / len(Q) + 0.1 * np.r_[0.0, wb[1:]]
        wb -= 0.2 * grad

    return {
        "coef": (beta / sd),
        "n_fit_queries": len(X_list),
        "pres_w": wb,
        "pres_m": qm,
        "pres_s": qs,
    }


def score_pool_v33(pool: dict, model: dict) -> Tuple[str, float, float]:
    """
    Tournament Copeland/BT score for each candidate against all others in active pool,
    plus direct challenger-vs-leader margin scaled by P_inpool.
    """
    u = pool["u_feat"]
    pf = pool["pair_feat"]
    coef = model["coef"]
    m = len(pool["active"])
    if m == 1:
        return pool["ids"][pool["active"][0]], 0.0, 1.0

    # Pairwise log-odds matrix M[a, b] = coef . [u_a - u_b, pair_feat[a, b]]
    # Exact BT net advantage of candidate a over incumbent 0, plus mean pairwise advantage over field
    du = u[:, None, :] - u[None, :, :]  # (m, m, 8)
    X_all = np.concatenate([du, pf], axis=-1)  # (m, m, 11)
    M = X_all @ coef  # (m, m) antisymmetric!
    # Borda / average pairwise log-odds score
    scores = M.mean(axis=1)
    best_i = int(np.argmax(scores))
    margin_vs_lead = float(M[best_i, 0])  # direct pairwise advantage of best challenger over leader!

    # Auxiliary presence probability
    qn = np.r_[1.0, (pool["q_feat"] - model["pres_m"]) / model["pres_s"]]
    p_pres = float(1.0 / (1.0 + math.exp(-float(np.clip(qn @ model["pres_w"], -20, 20)))))
    eff_margin = margin_vs_lead * p_pres if best_i != 0 else 0.0
    return pool["ids"][pool["active"][best_i]], eff_margin, p_pres


def tune_and_eval_v33(name: str, fit_p: List[dict], gate_p: List[dict], test_p: List[dict], real_p: List[dict], ridge: float = 0.25) -> dict:
    model = fit_pairwise_bt(fit_p, ridge=ridge)

    # Tune threshold tau on gate_p (0% test leak)
    events = []
    for p in gate_p:
        cand, marg, _ = score_pool_v33(p, model)
        lead_id = p["ids"][p["order"][0]]
        if marg > 0 and cand != lead_id:
            val = int(cand == p["truth_ik"]) - int(lead_id == p["truth_ik"])
            events.append((marg, val))
    events.sort(reverse=True)
    net, best_net, tau = 0, -1, 0.0
    for j, (mg, v) in enumerate(events):
        net += v
        if (j + 1 == len(events) or events[j + 1][0] != mg) and net > best_net:
            best_net, tau = net, mg

    # Evaluate on Double-Unseen 400 test_p
    base_hits = new_hits = gains = losses = switches = in_pool = 0
    for p in test_p:
        lead_id = p["ids"][p["order"][0]]
        cand, marg, _ = score_pool_v33(p, model)
        sw = (marg > 0 and marg >= tau and cand != lead_id)
        win = cand if sw else lead_id
        in_pool += int(p["truth_ik"] in p["ids"])
        b_ok = (lead_id == p["truth_ik"])
        n_ok = (win == p["truth_ik"])
        base_hits += int(b_ok)
        new_hits += int(n_ok)
        switches += int(sw)
        gains += int((not b_ok) and n_ok)
        losses += int(b_ok and (not n_ok))

    real_out = []
    for p in real_p:
        lead_id = p["ids"][p["order"][0]]
        cand, marg, p_pres = score_pool_v33(p, model)
        sw = (marg > 0 and marg >= tau and cand != lead_id)
        win = cand if sw else lead_id
        real_out.append({
            "name": p["name"],
            "baseline_exact": (lead_id == p["truth_ik"]),
            "selected_exact": (win == p["truth_ik"]),
            "switched": bool(sw),
            "margin": round(float(marg), 4),
            "tau": round(float(tau), 4),
            "p_inpool": round(float(p_pres), 4),
        })

    n = len(test_p)
    return {
        "mode": name,
        "tau": round(float(tau), 4),
        "gate_net": int(best_net),
        "in_pool": in_pool,
        "baseline_hits": base_hits,
        "baseline_exact_top1": round(base_hits / max(n, 1), 6),
        "reranked_hits": new_hits,
        "reranked_exact_top1": round(new_hits / max(n, 1), 6),
        "in_pool_top1": round(new_hits / max(in_pool, 1), 6),
        "delta_hits": new_hits - base_hits,
        "delta_pt": round((new_hits - base_hits) / max(n, 1) * 100.0, 2),
        "gains": gains,
        "losses": losses,
        "switches": switches,
        "coef": [round(float(c), 4) for c in model["coef"]],
        "real_gcms": real_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-in", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_bias_corrected_eval.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"=== [NExtIMS v3.3 Scorer: SR-MGT v3 + Bias-Corrected Peak2Graph-LI v3] ({device}) ===", flush=True)

    with open(args.cache_in, "rb") as f:
        cache = pickle.load(f)

    p2g = Peak2GraphLIv3().to(device)
    p2g.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    p2g.eval()

    # Encode all unique candidate molecules & observed spectra ONCE!
    all_smiles = set()
    all_obs = []
    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in cache[sk]:
            all_smiles.update(r["smiles"])
            all_obs.append(r["obs"])
    t_enc = time.time()
    mol_embs = encode_all_molecules_p2g(p2g, sorted(all_smiles), device, amp_dtype)
    obs_g, obs_t = encode_spectra_p2g(p2g, np.vstack(all_obs), device, amp_dtype)
    print(f"  [Peak2Graph-LI v3] Encoded {len(mol_embs):,} unique molecules + {len(all_obs):,} obs spectra ONCE in {time.time()-t_enc:.1f}s", flush=True)

    modes = [
        ("dual_v12", "v3.3 Dual v1+v2 (v3.2 repro)", cache["scale_dual"]),
        ("v3_single", "v3.3 Single SR-MGT v3", cache["scale_v3"]),
        ("triple", "v3.3 Triple v1+v2+v3", cache["scale_v3"]),
    ]

    results = {}
    for mkey, mlabel, sc_vec in modes:
        print(f"\n--- Computing Bias-Corrected Peak2Graph Features for [{mlabel}] ---", flush=True)
        attach_p2g_bias_corrected_features(cache, p2g, mol_embs, obs_g, obs_t, device, amp_dtype, pred_mode=mkey)

        fit_p = [build_v33_pairwise_features(r, sc_vec, mkey) for r in cache["fit_records"]]
        gate_p = [build_v33_pairwise_features(r, sc_vec, mkey) for r in cache["gate_records"]]
        test_p = [build_v33_pairwise_features(r, sc_vec, mkey) for r in cache["test_records"]]
        real_p = [build_v33_pairwise_features(r, sc_vec, mkey) for r in cache["real_records"]]

        res = tune_and_eval_v33(mlabel, fit_p, gate_p, test_p, real_p, ridge=0.25)
        results[mkey] = res
        r_str = " | ".join(f"{x['name']}:{'#1' if x['selected_exact'] else 'MISS'}(m={x['margin']})" for x in res["real_gcms"])
        print(
            f"  [{mlabel:28s}] Base={res['baseline_hits']}/400 ({res['baseline_exact_top1']*100:.2f}%) -> "
            f"v3.3={res['reranked_hits']}/400 ({res['reranked_exact_top1']*100:.2f}%, {res['delta_pt']:+.2f}pt, +{res['gains']}/-{res['losses']}) "
            f"| InPool@1={res['in_pool_top1']*100:.2f}% | Real: {r_str}",
            flush=True,
        )

    out_report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "feature_names": [
            "fwd_base", "p2g_debias", "p2g_raw", "p2g_debias_g", "p2g_debias_m",
            "p2g_self_gap", "neural_origin", "neg_fwd_spread",
            "pair_obs_resid", "pair_unobs_overpred", "pair_ratio_agree",
        ],
        "results": results,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved v3.3 evaluation report to {args.out_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
