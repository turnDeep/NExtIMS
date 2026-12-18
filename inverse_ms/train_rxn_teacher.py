r"""
Route B (Step 2): Train Offline ReactionEnergyTeacherGNN (~0.8M params) on Real GFN2-xTB Reaction Energies!
  Predicts actual EI-MS fragmentation reaction energies DeltaE_rxn (in eV) for ANY cleavage (F, C, u, v):
    - ptype=0 (EE): M+. -> F+ (including universal SPD<=3 H-shift stabilization) + R.
    - ptype=1 (OE): M+. -> [F+H]+. + [R-H] (1-H transfer neutral loss: ketene, olefin, H2O, etc.)
  Zero xTB at inference! Strictly molecule-disjoint 90/10 Train/Val split.
  Also verifies zero-shot offline DeltaE_rxn on delta9-THCO vs delta8-THCO (297 EE vs 314 OE)!
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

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

from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_puregraph_spd_quantum import GraphormerSPDLayer, compute_spd_batch
from train_rag_mol_editor import _featurize_mol_dual
from precompute_exact_cut_quantum_cache import safe_boundaries


class ReactionEnergyTeacherGNN(nn.Module):
    """~0.85M offline GNN predicting GFN2-xTB EE & OE fragmentation reaction energies DeltaE_rxn (eV)."""

    def __init__(self, d_model: int = 128, n_layers: int = 4, n_heads: int = 4, dropout: float = 0.10):
        super().__init__()
        self.d_model = d_model
        self.z_emb = nn.Embedding(16, 32)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.cont_proj = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.atom_in = nn.Sequential(nn.Linear(32 + 16 + 16 + 64, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.layers = nn.ModuleList([GraphormerSPDLayer(d_model, n_heads, max_dist=15, dropout=dropout) for _ in range(n_layers)])
        self.ptype_emb = nn.Embedding(2, 32)
        # Reaction head: [h_F, h_C, h_fend, h_cend, ptype_emb(32), phys_scalars(10)] -> DeltaE_rxn (eV)
        self.rxn_head = nn.Sequential(
            nn.Linear(4 * d_model + 32 + 10, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def encode_mol(self, atom_feat, adj_code, atom_mask, atom_xh_bde, atom_rc):
        spd = compute_spd_batch(adj_code, atom_mask, max_dist=15)
        z_idx = atom_feat[..., 0].long().clamp(0, 15)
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

        cont = torch.stack(
            [
                atom_feat[..., 1].float() / 4.0, (atom_feat[..., 2].float() - 2.0),
                atom_feat[..., 3].float() / 4.0, atom_feat[..., 5].float(),
                atom_feat[..., 6].float(), atom_feat[..., 8].float() / 100.0,
                atom_feat[..., 9].float() / 40.0, atom_feat[..., 10].float() / 6.0,
                atom_feat[..., 11].float(), atom_feat[..., 12].float(),
                (atom_feat[..., 13].float() > 0).float(),
                q0 * 3.0, dq * 5.0, xh_dw * 20.0, cat_n, axh_n,
            ],
            dim=-1,
        )
        ha = self.atom_in(torch.cat([self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx), self.cont_proj(cont)], dim=-1))
        ha = ha * atom_mask.unsqueeze(-1).to(ha.dtype)
        for layer in self.layers:
            ha = layer(ha, spd, adj_code, atom_mask)
        return ha, spd, cat_raw, axh, dq

    def predict_rxn(self, ha, spd, cat_raw, axh, dq, atom_mask, frag_mask_bin, cut_u, cut_v, ptype_oe, mol_ie, cut_bde_ev):
        """
        Predict DeltaE_rxn (eV) for (B, R) reactions!
        frag_mask_bin: (B, R, N) float (1 = ion side F, 0 = neutral side C)
        cut_u, cut_v, ptype_oe: (B, R) long
        mol_ie: (B,) float eV, cut_bde_ev: (B, R) float eV
        """
        B, N, D = ha.shape
        R = frag_mask_bin.shape[1]
        device = ha.device
        m_f = frag_mask_bin.float()
        m_c = (atom_mask.unsqueeze(1).float() - m_f).clamp(min=0.0)
        h_f = torch.bmm(m_f, ha) / m_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h_c = torch.bmm(m_c, ha) / m_c.sum(dim=-1, keepdim=True).clamp(min=1.0)

        bi = torch.arange(B, device=device).view(B, 1)
        ri = torch.arange(R, device=device).view(1, R)
        u_in_f = m_f[bi, ri, cut_u] > 0.5
        f_end = torch.where(u_in_f, cut_u, cut_v)
        c_end = torch.where(u_in_f, cut_v, cut_u)

        h_fe = ha[bi, f_end]
        h_ce = ha[bi, c_end]

        # Local SPD <= 3 carbocation sink & labile X-H donor around cleaved endpoint f_end (critical for H-shift!)
        near3 = (spd <= 3) & atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)
        loc_cat3 = cat_raw.unsqueeze(1).masked_fill(~near3, 40.0).amin(dim=-1).clamp(24.0, 32.0)
        loc_xh3 = axh.unsqueeze(1).masked_fill(~near3, 125.0).amin(dim=-1).clamp(75.0, 115.0)

        f_cat_loc = (loc_cat3[bi, f_end] - 27.5) / 2.0
        c_cat_loc = (loc_cat3[bi, c_end] - 27.5) / 2.0
        f_xh_loc = (loc_xh3[bi, f_end] - 95.0) / 20.0
        c_xh_loc = (loc_xh3[bi, c_end] - 95.0) / 20.0
        f_dq_sum = torch.bmm(m_f, dq.unsqueeze(-1)).squeeze(-1)
        c_dq_sum = torch.bmm(m_c, dq.unsqueeze(-1)).squeeze(-1)
        ie_n = ((mol_ie - 12.0) / 3.0).unsqueeze(1).expand(B, R)
        sz_ratio = m_f.sum(dim=-1) / atom_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)

        phys = torch.stack(
            [cut_bde_ev, f_cat_loc, c_cat_loc, f_xh_loc, c_xh_loc, f_dq_sum, c_dq_sum, ie_n, sz_ratio, ptype_oe.float()],
            dim=-1,
        )
        x = torch.cat([h_f, h_c, h_fe, h_ce, self.ptype_emb(ptype_oe.long().clamp(0, 1)), phys], dim=-1)
        return self.rxn_head(x).squeeze(-1)  # (B, R) in eV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--rxn-npz", type=str, default=r"D:\NExtIMS_scale\exp_rxn_teacher\xtb_rxn_energy_dataset.npz")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_rxn_teacher")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [Route B Step 2: Train Offline ReactionEnergyTeacherGNN] ({device}) ===", flush=True)
    d = np.load(args.rxn_npz)
    mol_idx = d["mol_idx"]
    frag_mask = d["frag_mask"]
    cut_u = d["cut_u"]
    cut_v = d["cut_v"]
    ptype_oe = d["ptype_oe"]
    delta_e = d["delta_e"]
    print(f"  Loaded {len(delta_e):,} real GFN2-xTB reactions (EE={(ptype_oe==0).sum():,}, OE={(ptype_oe==1).sum():,})", flush=True)

    # Group reactions by molecule for strict 90/10 molecule-disjoint split
    mol_to_rows = {}
    for i, mi in enumerate(mol_idx):
        mol_to_rows.setdefault(int(mi), []).append(i)
    uniq_mols = sorted(mol_to_rows.keys())
    rng = np.random.default_rng(42)
    rng.shuffle(uniq_mols)
    n_val = max(20, int(0.10 * len(uniq_mols)))
    val_mols = uniq_mols[:n_val]
    tr_mols = uniq_mols[n_val:]

    # Load CSR cache arrays for fast batching
    sdir = root / "cache_srmgt"
    nodes = np.load(sdir / "nodes.npy", mmap_mode="r")
    node_ptr = np.load(sdir / "node_ptr.npy")
    edges_u = np.load(sdir / "edges_u.npy", mmap_mode="r")
    edges_v = np.load(sdir / "edges_v.npy", mmap_mode="r")
    edges_c = np.load(sdir / "edges_c.npy", mmap_mode="r")
    edge_ptr = np.load(sdir / "edge_ptr.npy")
    atom_xh_bde = np.load(sdir / "atom_xh_bde_f16.npy", mmap_mode="r")
    atom_rc = np.load(sdir / "xtb_atom_rc_f16.npy", mmap_mode="r")
    mol_ie = np.load(sdir / "xtb_mol_ie_f16.npy", mmap_mode="r")

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()

    def make_batch(m_list):
        B = len(m_list)
        N_max = max(int(node_ptr[m + 1] - node_ptr[m]) for m in m_list)
        R_max = max(len(mol_to_rows[m]) for m in m_list)
        af = np.zeros((B, N_max, 14), dtype=np.uint8)
        ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        axh = np.full((B, N_max), 100.0, dtype=np.float32)
        arc = np.zeros((B, N_max, 4), dtype=np.float32)
        arc[..., 3] = 40.0
        mie = np.zeros((B,), dtype=np.float32)

        fmb = np.zeros((B, R_max, N_max), dtype=np.float32)
        cu = np.zeros((B, R_max), dtype=np.int64)
        cv = np.zeros((B, R_max), dtype=np.int64)
        pt = np.zeros((B, R_max), dtype=np.int64)
        y = np.zeros((B, R_max), dtype=np.float32)
        rmask = np.zeros((B, R_max), dtype=np.bool_)
        bit_s = np.arange(N_max, dtype=np.uint64)

        for bi, m in enumerate(m_list):
            a0, a1 = int(node_ptr[m]), int(node_ptr[m + 1])
            ln = a1 - a0
            af[bi, :ln] = nodes[a0:a1]
            am[bi, :ln] = True
            axh[bi, :ln] = atom_xh_bde[a0:a1].astype(np.float32)
            arc[bi, :ln] = atom_rc[a0:a1].astype(np.float32)
            mie[bi] = float(mol_ie[m])
            e0, e1 = int(edge_ptr[m]), int(edge_ptr[m + 1])
            if e1 > e0:
                eu, ev, ec = edges_u[e0:e1], edges_v[e0:e1], edges_c[e0:e1]
                ac[bi, eu, ev] = ec
                ac[bi, ev, eu] = ec
            for ri, row_i in enumerate(mol_to_rows[m]):
                fmb[bi, ri, :ln] = ((np.uint64(frag_mask[row_i]) >> bit_s[:ln]) & np.uint64(1)).astype(np.float32)
                cu[bi, ri] = int(cut_u[row_i])
                cv[bi, ri] = int(cut_v[row_i])
                pt[bi, ri] = int(ptype_oe[row_i])
                y[bi, ri] = float(delta_e[row_i])
                rmask[bi, ri] = True

        af_t = torch.from_numpy(af).to(device)
        ac_t = torch.from_numpy(ac).long().to(device)
        am_t = torch.from_numpy(am).to(device)
        cu_t = torch.from_numpy(cu).to(device)
        cv_t = torch.from_numpy(cv).to(device)
        with torch.no_grad():
            hb, hgb = bde_t.encode_atoms(af_t, ac_t, am_t)
            cut_bde_ev = bde_t.predict_bonds(hb, hgb, ac_t, cu_t, cv_t).float() / 23.0605
        return (
            af_t, ac_t, am_t, torch.from_numpy(axh).to(device), torch.from_numpy(arc).to(device),
            torch.from_numpy(fmb).to(device), cu_t, cv_t, torch.from_numpy(pt).to(device),
            torch.from_numpy(mie).to(device), cut_bde_ev, torch.from_numpy(y).to(device), torch.from_numpy(rmask).to(device),
        )

    model = ReactionEnergyTeacherGNN(d_model=128, n_layers=4, n_heads=4, dropout=0.10).to(device)
    print(f"  ReactionEnergyTeacherGNN params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_mae = 999.0
    best_ckpt = out_dir / "rxn_teacher_best.pt"
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(tr_mols)
        for st in range(0, len(tr_mols), 32):
            af_t, ac_t, am_t, axh_t, arc_t, fmb_t, cu_t, cv_t, pt_t, mie_t, bde_ev, y_t, rmask_t = make_batch(tr_mols[st : st + 32])
            ha, spd, cat_r, axh_r, dq_r = model.encode_mol(af_t, ac_t, am_t, axh_t, arc_t)
            pred = model.predict_rxn(ha, spd, cat_r, axh_r, dq_r, am_t, fmb_t, cu_t, cv_t, pt_t, mie_t, bde_ev)
            loss = F.smooth_l1_loss(pred[rmask_t], y_t[rmask_t], beta=0.3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        errs_ee, errs_oe = [], []
        with torch.no_grad():
            for st in range(0, len(val_mols), 32):
                af_t, ac_t, am_t, axh_t, arc_t, fmb_t, cu_t, cv_t, pt_t, mie_t, bde_ev, y_t, rmask_t = make_batch(val_mols[st : st + 32])
                ha, spd, cat_r, axh_r, dq_r = model.encode_mol(af_t, ac_t, am_t, axh_t, arc_t)
                pred = model.predict_rxn(ha, spd, cat_r, axh_r, dq_r, am_t, fmb_t, cu_t, cv_t, pt_t, mie_t, bde_ev)
                err = (pred - y_t).abs()
                m_ee = rmask_t & (pt_t == 0)
                m_oe = rmask_t & (pt_t == 1)
                if m_ee.any():
                    errs_ee.append(err[m_ee].cpu().numpy())
                if m_oe.any():
                    errs_oe.append(err[m_oe].cpu().numpy())
        mae_ee = float(np.concatenate(errs_ee).mean()) if errs_ee else 0.0
        mae_oe = float(np.concatenate(errs_oe).mean()) if errs_oe else 0.0
        mae_all = float(np.concatenate(errs_ee + errs_oe).mean())
        mark = ""
        if mae_all < best_mae:
            best_mae = mae_all
            torch.save(model.state_dict(), best_ckpt)
            mark = "*"
        if ep in (1, 10, 20, 30, args.epochs) or mark:
            print(f"  RxnTeacher Ep {ep:2d}/{args.epochs} | Val MAE={mae_all:.3f} eV (EE={mae_ee:.3f} eV, OE={mae_oe:.3f} eV) {mark}", flush=True)

    # Zero-shot offline test on delta9-THCO vs delta8-THCO (ZERO xTB at inference!)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.eval()
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()

    smis = [("d9-THCO", "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"), ("d8-THCO", "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CC=C(C)CC21")]
    zs_diag = {}
    bit_s = np.arange(64, dtype=np.uint64)
    with torch.no_grad():
        for name, smi in smis:
            f = _featurize_mol_dual(smi)
            N, K = f[4].shape[0], len(f[6])
            af_t = torch.from_numpy(f[4])[None].to(device)
            ac_t = torch.from_numpy(f[5])[None].long().to(device)
            am_t = torch.ones((1, N), dtype=torch.bool, device=device)
            hb, hgb = bde_t.encode_atoms(af_t, ac_t, am_t)
            axh_t = bde_t.predict_xh(hb, hgb).float()
            hr, hrm, hrx = rc_t.encode_atoms(af_t, ac_t, am_t)
            ie_p, arc_p = rc_t.predict_mol_and_atoms(hr, hrm, hrx, am_t)
            ha, spd, cat_r, axh_r, dq_r = model.encode_mol(af_t, ac_t, am_t, axh_t, arc_p.float())

            fm = np.array(f[6], dtype=np.uint64)
            u_k, v_k, val_k, _ = safe_boundaries(f[5], fm)
            # Find cut yielding 297 (EE) and cut yielding 313 -> +1H = 314 (OE)
            res_m = {}
            for ki in range(K):
                if int(val_k[ki].sum()) != 1:
                    continue
                m1, m2 = f[7][ki], f[8][ki]
                if 297 in (m1, m2):
                    mask_f = ((fm[ki] >> bit_s[:N]) & 1).astype(np.float32) if m1 == 297 else (1.0 - ((fm[ki] >> bit_s[:N]) & 1).astype(np.float32))
                    cu_t = torch.tensor([[int(u_k[ki, 0])]], device=device)
                    cv_t = torch.tensor([[int(v_k[ki, 0])]], device=device)
                    bde_ev = bde_t.predict_bonds(hb, hgb, ac_t, cu_t, cv_t).float() / 23.0605
                    de = model.predict_rxn(ha, spd, cat_r, axh_r, dq_r, am_t, torch.from_numpy(mask_f)[None, None].to(device), cu_t, cv_t, torch.tensor([[0]], device=device), ie_p.float(), bde_ev).item()
                    res_m["dE_297_EE_eV"] = round(float(de), 4)
                if 313 in (m1, m2):
                    mask_f = ((fm[ki] >> bit_s[:N]) & 1).astype(np.float32) if m1 == 313 else (1.0 - ((fm[ki] >> bit_s[:N]) & 1).astype(np.float32))
                    cu_t = torch.tensor([[int(u_k[ki, 0])]], device=device)
                    cv_t = torch.tensor([[int(v_k[ki, 0])]], device=device)
                    bde_ev = bde_t.predict_bonds(hb, hgb, ac_t, cu_t, cv_t).float() / 23.0605
                    de = model.predict_rxn(ha, spd, cat_r, axh_r, dq_r, am_t, torch.from_numpy(mask_f)[None, None].to(device), cu_t, cv_t, torch.tensor([[1]], device=device), ie_p.float(), bde_ev).item()
                    res_m["dE_314_OE_eV"] = round(float(de), 4)
            zs_diag[name] = res_m
            print(f"  [Offline Zero-Shot {name}] {res_m}", flush=True)

    # Compute QET-Boltzmann 297/314 ratio with universal OE TS barrier (+0.80 eV) & beta=4.0 eV^-1!
    d9_297, d9_314 = zs_diag["d9-THCO"].get("dE_297_EE_eV", 2.0), zs_diag["d9-THCO"].get("dE_314_OE_eV", 2.0)
    d8_297, d8_314 = zs_diag["d8-THCO"].get("dE_297_EE_eV", 2.0), zs_diag["d8-THCO"].get("dE_314_OE_eV", 2.0)
    r9_off = math.exp(-4.0 * (d9_297 - (d9_314 + 0.80)))
    r8_off = math.exp(-4.0 * (d8_297 - (d8_314 + 0.80)))
    print(f"  [Offline RxnTeacher QET (beta=4.0, TS_OE=+0.80eV)] d9 297/314={r9_off:.3f} | d8 297/314={r8_off:.3f} | Contrast={r9_off/max(r8_off,1e-6):.2f}x", flush=True)

    rep = {
        "best_val_mae_ev": round(best_mae, 4),
        "n_reactions": int(len(delta_e)),
        "elapsed_sec": round(time.time() - t0, 1),
        "zero_shot_d9_vs_d8": zs_diag,
        "offline_qet_d9_297_314": round(r9_off, 3),
        "offline_qet_d8_297_314": round(r8_off, 3),
        "offline_qet_contrast": round(r9_off / max(r8_off, 1e-6), 2),
    }
    with open(out_dir / "rxn_teacher_verification.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"Saved ReactionEnergyTeacherGNN report to {out_dir / 'rxn_teacher_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
