r"""
NExtIMS-EyringNet Step 1: RxnEnergyTeacher v2 + 256k Physics-Slot Cache Builder!
  1. Matches Depth-0 collision-free 3D GFN2-xTB edges from:
       - 1,995 zero-leak `train` DAGs (`phasec_2000mols_dags_v62_masked.pkl`)
       - 450 unseen `validation` DAGs (`qsf_unseen450_pack.pkl`)
     directly against `SRMGTv8DataStore`'s exact bit-packed `frag_mask` slots!
  2. Trains a fast 4-Layer SPD Graphormer (`RxnEnergyTeacherV2`, ~1.0M params) to predict 4
     first-principles reaction thermochemistry slots per cleavage candidate k in {1..48}:
       [0] dE_simple (eV): direct homolysis / 2-bond ring cleavage GFN2-xTB dE
       [1] dE_rearr  (eV): lowest H-shift / McLafferty / ring+H rearranged GFN2-xTB dE
       [2] dE_min    (eV): overall lowest adiabatic GFN2-xTB dE across all mechanisms
       [3] dIE_logit     : GFN2-xTB Stevenson charge-retention logit log(p_F / (1 - p_F))
  3. Runs fast GPU inference over ALL 256,036 molecules in `D:\NExtIMS_scale\cache_srmgt`, saving:
       - `frag_rxn_thermo_v2_f16.npy` (`(N_total_frags, 4)` float16, ~65 MB)
       - `frag_rxn_is_exact_u8.npy`   (`(N_total_frags,)` uint8 — 1 where exact 3D GFN2-xTB train ground-truth was injected!)
     Strictly zero leakage: exact xTB values are injected ONLY for `v022_splits == 'train'` molecules!
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

import cut_edges
from train_srmgt_v8 import SRMGTv8DataStore
from train_puregraph_spd_quantum import GraphormerSPDLayer, compute_spd_batch, make_puregraph_batch

SIMPLE_MECHS = {"simple_1b", "ring_2b"}
REARR_MECHS = {"hshift_intra", "hshift_cross", "mclafferty", "ring_2b_H"}


def mask_arr_to_u64(arr: np.ndarray) -> int:
    v = 0
    for idx in np.where(arr > 0.5)[0]:
        if idx < 64:
            v |= (1 << int(idx))
    return v


def extract_matched_targets(
    dag_db: dict,
    smi_to_gi: Dict[str, int],
    ik_to_gi: Dict[str, int],
    store: SRMGTv8DataStore,
) -> Dict[int, Dict[int, Tuple[float, float, float, float, float, float]]]:
    """
    Match DAG Depth-0 GFN2-xTB edges to exact `store.frag_mask[f0:f1]` slots for each molecule gi.
    Returns: gi -> { local_k: (dE_simple, has_simple, dE_rearr, has_rearr, dE_min, dIE_logit) }
    """
    matched: Dict[int, Dict[int, Tuple[float, float, float, float, float, float]]] = {}
    n_mols_hit, n_slots_hit = 0, 0

    for d in dag_db.values():
        e0 = d.get("edges", {}).get(0, [])
        m0 = d.get("edge_masks", {}).get(0, [])
        if not e0 or len(m0) != len(e0):
            continue
        smi = d["smi"]
        gi = smi_to_gi.get(smi)
        if gi is None:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                gi = ik_to_gi.get(Chem.MolToInchiKey(mol)[:14])
        if gi is None or store.mol_valid[gi] == 0:
            continue

        f0, f1 = int(store.frag_ptr[gi]), int(store.frag_ptr[gi + 1])
        lk = f1 - f0
        if lk <= 0:
            continue
        a0, a1 = int(store.node_ptr[gi]), int(store.node_ptr[gi + 1])
        V = a1 - a0
        full_mask = (1 << min(V, 64)) - 1

        # Map both frag_mask and complement_mask to local slot k
        fm_slice = store.frag_mask[f0:f1]
        u64_to_slot: Dict[int, Tuple[int, int]] = {}
        for k in range(lk):
            fm_k = int(fm_slice[k])
            cm_k = full_mask ^ fm_k
            if fm_k not in u64_to_slot:
                u64_to_slot[fm_k] = (k, +1)  # ion == F -> p_F = frac
            if cm_k not in u64_to_slot:
                u64_to_slot[cm_k] = (k, -1)  # ion == C -> p_F = 1 - frac

        # Aggregate per local slot k
        agg: Dict[int, dict] = {}
        for e, msk in zip(e0, m0):
            im, nm, _ = msk
            if len(im) != V:
                continue
            u_ion = mask_arr_to_u64(im)
            hit = u64_to_slot.get(u_ion)
            if hit is None:
                continue
            k_loc, sign = hit
            de_v = float(np.clip(e["de"], 0.10, 8.5))
            fr = float(np.clip(e["frac"], 0.02, 0.98))
            p_f = fr if sign > 0 else (1.0 - fr)
            logit_ie = float(np.clip(math.log(p_f / (1.0 - p_f)), -4.5, 4.5))
            mech = e.get("mech", e.get("ctype", ""))

            rec = agg.setdefault(k_loc, {"simp": 99.0, "rearr": 99.0, "best_de": 99.0, "best_ie": 0.0})
            if mech in SIMPLE_MECHS:
                rec["simp"] = min(rec["simp"], de_v)
            elif mech in REARR_MECHS:
                rec["rearr"] = min(rec["rearr"], de_v)
            if de_v < rec["best_de"]:
                rec["best_de"] = de_v
                rec["best_ie"] = logit_ie

        if agg:
            n_mols_hit += 1
            slot_out = {}
            for k_loc, rec in agg.items():
                hs = 1.0 if rec["simp"] < 50.0 else 0.0
                hr = 1.0 if rec["rearr"] < 50.0 else 0.0
                de_min = rec["best_de"]
                de_s = rec["simp"] if hs > 0.5 else min(8.5, de_min + 0.8)
                de_r = rec["rearr"] if hr > 0.5 else min(8.5, de_min + 0.5)
                slot_out[k_loc] = (de_s, hs, de_r, hr, de_min, rec["best_ie"])
                n_slots_hit += 1
            matched[gi] = slot_out

    print(f"  Matched {n_mols_hit} molecules -> {n_slots_hit:,} exact (mol, frag_k) 3D GFN2-xTB slots", flush=True)
    return matched


class RxnEnergyTeacherV2(nn.Module):
    """~1.05M 4-Layer SPD Graphormer predicting [dE_simple, dE_rearr, dE_min, dIE_logit] for all K fragments."""

    def __init__(self, d_model: int = 128, n_layers: int = 4, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.z_emb = nn.Embedding(16, 32)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.deg_emb = nn.Embedding(8, 8)
        self.h_emb = nn.Embedding(5, 8)
        self.cont_proj = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 48))
        self.atom_in = nn.Sequential(nn.Linear(32 + 16 + 16 + 8 + 8 + 48, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.layers = nn.ModuleList([GraphormerSPDLayer(d_model, n_heads, max_dist=15, dropout=dropout) for _ in range(n_layers)])

        self.cut_mlp = nn.Sequential(
            nn.Linear(2 * d_model + 9 + 3, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
        )
        # Per-fragment head: [h_F, h_C, h_F - h_C, g_mol, cut_pool(97), q_scalars(12)] -> [dE_s, dE_r, dE_min, dIE_logit]
        in_f = 4 * d_model + 97 + 12
        self.frag_head = nn.Sequential(
            nn.Linear(in_f, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )

    def forward(
        self,
        atom_feat, adj_code, atom_mask, frag_mask, frag_valid, frag_m1, frag_m2,
        mol_m0, mol_formula, atom_xh_bde, mol_ie, atom_rc, frag_exact_cuts, frag_exact_q,
    ) -> torch.Tensor:
        B, N, _ = atom_feat.shape
        K = frag_mask.shape[1]
        device = atom_feat.device

        spd = compute_spd_batch(adj_code, atom_mask, max_dist=15)
        z_idx = atom_feat[..., 0].long().clamp(0, 15)
        deg_idx = atom_feat[..., 1].long().clamp(0, 7)
        h_idx = atom_feat[..., 3].long().clamp(0, 4)
        hyb_idx = atom_feat[..., 4].long().clamp(0, 7)
        ring_idx = atom_feat[..., 7].long().clamp(0, 15)

        has_h = (atom_feat[..., 3] > 0) & atom_mask
        q0 = atom_rc[..., 0].float() * atom_mask.float()
        dq = atom_rc[..., 1].float() * atom_mask.float()
        xh_dw = atom_rc[..., 2].float().masked_fill(~atom_mask, 0.0)
        cat_raw = atom_rc[..., 3].float().masked_fill(~has_h, 40.0)
        cat_n = ((cat_raw - 27.5) / 2.0).clamp(-4.0, 6.0)
        axh = atom_xh_bde.float().masked_fill(~atom_mask, 125.0)
        axh_n = ((axh - 95.0) / 20.0).clamp(-3.0, 2.0)

        cont = torch.stack([
            atom_feat[..., 1].float() / 4.0, (atom_feat[..., 2].float() - 2.0), atom_feat[..., 3].float() / 4.0,
            atom_feat[..., 5].float(), atom_feat[..., 6].float(), atom_feat[..., 8].float() / 100.0,
            atom_feat[..., 9].float() / 40.0, atom_feat[..., 10].float() / 6.0, atom_feat[..., 11].float(),
            atom_feat[..., 12].float(), (atom_feat[..., 13].float() > 0).float(),
            q0 * 3.0, dq * 5.0, xh_dw * 20.0, cat_n, axh_n,
        ], dim=-1)

        ha = self.atom_in(torch.cat([
            self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx),
            self.deg_emb(deg_idx), self.h_emb(h_idx), self.cont_proj(cont),
        ], dim=-1)) * atom_mask.unsqueeze(-1).to(cont.dtype)

        for layer in self.layers:
            ha = layer(ha, spd, adj_code, atom_mask)

        with torch.amp.autocast("cuda", enabled=False):
            ha32 = ha.float()
            g_mol = ha32.sum(dim=1) / atom_mask.sum(dim=1, keepdim=True).clamp(min=1).float()

            m_f = frag_mask.float()
            m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
            sz_f = m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            sz_c = m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_f = torch.bmm(m_f, ha32) / sz_f
            h_c = torch.bmm(m_c, ha32) / sz_c

            cu = torch.stack([frag_exact_cuts[..., 0], frag_exact_cuts[..., 2]], dim=-1).long().clamp(0, N - 1)
            cv = torch.stack([frag_exact_cuts[..., 1], frag_exact_cuts[..., 3]], dim=-1).long().clamp(0, N - 1)
            nc = frag_exact_cuts[..., 4].long()
            cval = torch.stack([nc >= 1, nc >= 2], dim=-1) & frag_valid.unsqueeze(-1)

            bi = torch.arange(B, device=device).view(B, 1, 1)
            bc = adj_code[bi, cu, cv].long().clamp(0, 8)
            bo = F.one_hot(bc, num_classes=9).float()
            ha_u, ha_v = ha32[bi, cu], ha32[bi, cv]
            bde2 = (frag_exact_q[..., 0:2].float() - 90.0) / 25.0
            wbo2 = (frag_exact_q[..., 2:4].float() - 1.0) * 2.0
            dwbo2 = frag_exact_q[..., 4:6].float() * 15.0

            e_in = torch.cat([ha_u + ha_v, (ha_u - ha_v).abs(), bo, bde2.unsqueeze(-1), wbo2.unsqueeze(-1), dwbo2.unsqueeze(-1)], dim=-1)
            e_pool = cut_edges.pool_edges(self.cut_mlp(e_in), cval)

            f_dq_sum = torch.bmm(m_f, dq.unsqueeze(-1)).squeeze(-1)
            c_dq_sum = torch.bmm(m_c, dq.unsqueeze(-1)).squeeze(-1)
            f_cat_min = (cat_raw.unsqueeze(1).masked_fill(m_f < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0
            c_cat_min = (cat_raw.unsqueeze(1).masked_fill(m_c < 0.5, 40.0).amin(dim=-1) - 27.5) / 2.0
            f_xh_min = (axh.unsqueeze(1).masked_fill(m_f < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0
            c_xh_min = (axh.unsqueeze(1).masked_fill(m_c < 0.5, 125.0).amin(dim=-1) - 95.0) / 20.0
            cut_bde = cut_edges.masked_min(bde2, cval, -1)
            cut_dwbo = cut_edges.masked_min(dwbo2, cval, -1)
            m0_exp = mol_m0.float().unsqueeze(1).clamp(min=1.0)
            mol_ie_n = ((mol_ie.float() - 12.0) / 3.0).clamp(-4.0, 4.0).unsqueeze(1).expand(-1, K)

            q_sc = torch.stack([
                frag_m1.float() / m0_exp, frag_m2.float() / m0_exp,
                (nc >= 2).float(), cut_bde, cut_dwbo, mol_ie_n,
                f_dq_sum, c_dq_sum, f_cat_min, c_cat_min, f_xh_min, c_xh_min,
            ], dim=-1)

            g_exp = g_mol.unsqueeze(1).expand(-1, K, -1)
            out = self.frag_head(torch.cat([h_f, h_c, h_f - h_c, g_exp, e_pool, q_sc], dim=-1))
            # Enforce physical ranges: dE in (0.1, 9.5), dIE_logit in (-5, +5)
            de_s = F.softplus(out[..., 0] + 3.5) + 0.1
            de_r = F.softplus(out[..., 1] + 3.0) + 0.1
            de_m = torch.minimum(de_s, de_r) - 0.1 * F.softplus(-out[..., 2])
            de_m = de_m.clamp(min=0.1, max=9.5)
            die = 5.0 * torch.tanh(out[..., 3] / 3.0)
            return torch.stack([de_s.clamp(max=9.5), de_r.clamp(max=9.5), de_m, die], dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\NExtIMS_scale")
    ap.add_argument("--train-dags", default=r"D:\NExtIMS_scale\exp_qet_xtb\phasec_2000mols_dags_v62_masked.pkl")
    ap.add_argument("--val-dags", default=r"D:\NExtIMS_scale\exp_qsf\qsf_unseen450_pack.pkl")
    ap.add_argument("--out-dir", default=r"D:\NExtIMS_scale\exp_eyringnet")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(2027)
    np.random.seed(2027)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Step 1a: Loading SRMGTv8DataStore & Matching 3D GFN2-xTB Slots] ===", flush=True)
    meta_df = pq.read_table(root / "cache_full" / "meta.parquet", use_threads=False).to_pandas()
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)

    smi_to_gi = {s: i for i, s in enumerate(meta_df["smiles"].values)}
    ik_to_gi = {ik: i for i, ik in enumerate(meta_df["ik14"].values)}

    with open(args.train_dags, "rb") as f:
        tr_dags = pickle.load(f)
    with open(args.val_dags, "rb") as f:
        va_dags = pickle.load(f)

    print("  Matching 1,995 zero-leak train DAGs:", flush=True)
    tr_matched = extract_matched_targets(tr_dags, smi_to_gi, ik_to_gi, store)
    # Strictly filter to v022_splits == 'train'
    tr_matched = {gi: v for gi, v in tr_matched.items() if splits[gi] == "train"}

    print("  Matching 450 unseen validation DAGs:", flush=True)
    va_matched = extract_matched_targets(va_dags, smi_to_gi, ik_to_gi, store)
    va_matched = {gi: v for gi, v in va_matched.items() if splits[gi] == "validation"}

    tr_gis = np.array(sorted(tr_matched.keys()), dtype=np.int64)
    va_gis = np.array(sorted(va_matched.keys()), dtype=np.int64)
    print(f"  Strict Zero-Leak Split: Train={len(tr_gis)} mols | Unseen Val={len(va_gis)} mols", flush=True)

    model = RxnEnergyTeacherV2(d_model=128, n_layers=4, n_heads=4, dropout=0.10).to(device)
    print(f"  RxnEnergyTeacherV2 params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    steps_per_ep = max(1, (len(tr_gis) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-3, total_steps=args.epochs * steps_per_ep + 5, pct_start=0.1)

    def _run_batch(mids, mdict):
        b = make_puregraph_batch(store, mids, device)
        B = len(mids)
        K_max = b[3].shape[1]
        tgt = np.zeros((B, K_max, 4), dtype=np.float32)
        msk = np.zeros((B, K_max, 4), dtype=np.float32)
        for bi, gi in enumerate(mids):
            for k_loc, (ds, hs, dr, hr, dm, die) in mdict[int(gi)].items():
                if k_loc < K_max:
                    tgt[bi, k_loc] = (ds, dr, dm, die)
                    msk[bi, k_loc] = (hs, hr, 1.0, 1.0)
        tgt_t = torch.from_numpy(tgt).to(device)
        msk_t = torch.from_numpy(msk).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred = model(*b)
        pred_f = pred.float()
        diff = F.smooth_l1_loss(pred_f, tgt_t, reduction="none", beta=0.5)
        w_ch = torch.tensor([1.0, 1.0, 1.5, 0.4], device=device).view(1, 1, 4)
        loss = (diff * msk_t * w_ch).sum() / (msk_t * w_ch).sum().clamp(min=1.0)
        return loss, pred_f.detach(), tgt_t, msk_t

    @torch.no_grad()
    def _eval(gis, mdict):
        model.eval()
        ae = np.zeros(4, dtype=np.float64)
        se = np.zeros(4, dtype=np.float64)
        cnt = np.zeros(4, dtype=np.float64)
        y_all = [[] for _ in range(4)]
        p_all = [[] for _ in range(4)]
        for st in range(0, len(gis), 64):
            mids = gis[st : st + 64]
            _, pf, tt, mt = _run_batch(mids, mdict)
            pf_n, tt_n, mt_n = pf.cpu().numpy(), tt.cpu().numpy(), mt.cpu().numpy()
            for c in range(4):
                sel = mt_n[..., c] > 0.5
                if sel.any():
                    d = pf_n[..., c][sel] - tt_n[..., c][sel]
                    ae[c] += np.abs(d).sum()
                    se[c] += (d ** 2).sum()
                    cnt[c] += sel.sum()
                    y_all[c].append(tt_n[..., c][sel])
                    p_all[c].append(pf_n[..., c][sel])
        mae = ae / np.maximum(cnt, 1.0)
        r2 = []
        for c in range(4):
            if y_all[c]:
                yv = np.concatenate(y_all[c])
                pv = np.concatenate(p_all[c])
                ss_res = float(((yv - pv) ** 2).sum())
                ss_tot = float(((yv - yv.mean()) ** 2).sum()) + 1e-8
                r2.append(1.0 - ss_res / ss_tot)
            else:
                r2.append(0.0)
        return mae, r2

    rng = np.random.default_rng(2027)
    best_mae, best_sd = 99.0, None
    print(f"\n=== [Step 1b: Training RxnEnergyTeacherV2 ({args.epochs} epochs)] ===", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_gis))
        ep_l = 0.0
        for st in range(0, len(tr_gis), args.batch_size):
            mids = tr_gis[perm[st : st + args.batch_size]]
            opt.zero_grad(set_to_none=True)
            loss, _, _, _ = _run_batch(mids, tr_matched)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ep_l += float(loss.item()) * len(mids)
        if ep % 5 == 0 or ep == args.epochs:
            mae, r2 = _eval(va_gis, va_matched)
            score_mae = float(mae[2])  # dE_min MAE
            mark = ""
            if score_mae < best_mae:
                best_mae = score_mae
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = "*"
            print(
                f"  Ep {ep:2d}/{args.epochs} | TrnLoss={ep_l/len(tr_gis):.4f} | UnseenVal MAE: "
                f"dE_simp={mae[0]:.3f}(R2={r2[0]:.2f}) dE_rearr={mae[1]:.3f}(R2={r2[1]:.2f}) "
                f"dE_min={mae[2]:.3f}(R2={r2[2]:.2f}) dIE={mae[3]:.3f}(R2={r2[3]:.2f}) {mark}",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    ckpt_p = out_dir / "rxn_energy_teacher_v2.pt"
    torch.save(model.state_dict(), ckpt_p)
    fin_mae, fin_r2 = _eval(va_gis, va_matched)
    print(f"  Saved best RxnEnergyTeacherV2 -> {ckpt_p} (dE_min MAE={fin_mae[2]:.3f} eV, R2={fin_r2[2]:.3f})", flush=True)

    # Step 1c: Fast GPU inference over ALL 256,036 molecules -> cache_srmgt/frag_rxn_thermo_v2_f16.npy!
    print("\n=== [Step 1c: Caching 4-Dim Physics Slots for ALL 256,036 Molecules on GPU] ===", flush=True)
    t_inf = time.time()
    n_total_frags = int(store.frag_ptr[-1])
    out_thermo = np.zeros((n_total_frags, 4), dtype=np.float16)
    out_exact = np.zeros((n_total_frags,), dtype=np.uint8)
    valid_gis = np.where(store.mol_valid > 0)[0]

    model.eval()
    with torch.no_grad():
        for st in range(0, len(valid_gis), 256):
            mids = valid_gis[st : st + 256]
            b = make_puregraph_batch(store, mids, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                pred = model(*b)
            pf = pred.float().cpu().numpy()
            for bi, gi in enumerate(mids):
                f0, f1 = int(store.frag_ptr[gi]), int(store.frag_ptr[gi + 1])
                lk = f1 - f0
                if lk > 0:
                    out_thermo[f0:f1] = pf[bi, :lk].astype(np.float16)
            if (st // 256) % 200 == 0 and st > 0:
                print(f"  [{st:6d}/{len(valid_gis):6d}] elapsed={time.time()-t_inf:.1f}s", flush=True)

    # Inject EXACT 3D GFN2-xTB values ONLY for matched `v022_splits == 'train'` molecules (ZERO leakage!)
    n_inj = 0
    for gi, sdict in tr_matched.items():
        f0, f1 = int(store.frag_ptr[gi]), int(store.frag_ptr[gi + 1])
        for k_loc, (ds, hs, dr, hr, dm, die) in sdict.items():
            if f0 + k_loc < f1:
                cur = out_thermo[f0 + k_loc].astype(np.float32)
                out_thermo[f0 + k_loc, 0] = np.float16(ds if hs > 0.5 else cur[0])
                out_thermo[f0 + k_loc, 1] = np.float16(dr if hr > 0.5 else cur[1])
                out_thermo[f0 + k_loc, 2] = np.float16(dm)
                out_thermo[f0 + k_loc, 3] = np.float16(die)
                out_exact[f0 + k_loc] = 1
                n_inj += 1

    thermo_path = root / "cache_srmgt" / "frag_rxn_thermo_v2_f16.npy"
    exact_path = root / "cache_srmgt" / "frag_rxn_is_exact_u8.npy"
    np.save(thermo_path, out_thermo)
    np.save(exact_path, out_exact)
    print(f"  Cached {n_total_frags:,} fragment physics slots in {time.time()-t_inf:.1f}s ({n_inj:,} exact train xTB slots injected) -> {thermo_path}", flush=True)

    rep = {
        "train_mols": int(len(tr_gis)),
        "unseen_val_mols": int(len(va_gis)),
        "unseen_val_mae": {"dE_simple": round(float(fin_mae[0]), 4), "dE_rearr": round(float(fin_mae[1]), 4), "dE_min": round(float(fin_mae[2]), 4), "dIE_logit": round(float(fin_mae[3]), 4)},
        "unseen_val_r2": {"dE_simple": round(float(fin_r2[0]), 4), "dE_rearr": round(float(fin_r2[1]), 4), "dE_min": round(float(fin_r2[2]), 4), "dIE_logit": round(float(fin_r2[3]), 4)},
        "n_total_frags_cached": n_total_frags,
        "n_exact_train_slots_injected": n_inj,
        "wall_sec": round(time.time() - t0, 1),
    }
    (out_dir / "rxn_energy_teacher_v2_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== Step 1 Complete in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
