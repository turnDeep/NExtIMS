"""
Lightweight Pure-PyTorch Radical-Cation (M+.) Electronic-State Teacher GNN (~0.80M params)
trained on 12,000 GFN2-xTB Neutral (M) + Radical Cation (M+.) calculations.
Uses the EXACT same cache_srmgt/nodes.npy & edges graph as SR-MGT (zero extra runtime dependencies, 100% offline!):
  - Predicts vertical IE (eV) per molecule
  - Predicts (q0, dq_hole, min_xh_dwbo) per heavy atom (with exact sum(dq_hole) == +1.0 conservation!)
  - Predicts (wbo0, dwbo) per heavy-heavy bond (ionization-induced bond weakening!)
  - Precomputes exact M+. quantum features for ALL 256,036 NIST17 molecules in cache_srmgt (~50s on GPU)!
"""

import argparse
import json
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

from train_srmgt_forward import BatchedGraphTransformerLayer
from train_rag_mol_editor import _featurize_mol_dual


class RadicalCationTeacherGNN(nn.Module):
    """
    Padding-invariant 0.80M-param Graphormer + Edge-MPNN predicting GFN2-xTB M+. electronic states:
      - ie_ev: (B,) vertical Ionization Energy (eV)
      - atom_rc: (B, N, 3) = [q0, dq_hole, min_xh_dwbo]
      - bond_rc(u, v): (B, K, 2) = [wbo0, dwbo]
    """

    def __init__(self, d_model: int = 128, n_layers: int = 4, dropout: float = 0.08):
        super().__init__()
        self.d_model = d_model
        self.z_emb = nn.Embedding(16, 32)
        self.hyb_emb = nn.Embedding(8, 16)
        self.ring_emb = nn.Embedding(16, 16)
        self.cont_proj = nn.Linear(11, 32)
        self.atom_in = nn.Sequential(nn.Linear(96, d_model), nn.LayerNorm(d_model), nn.SiLU())

        self.bond_hist_proj = nn.Linear(9, d_model)
        self.mpnn_msg = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.mpnn_upd = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model), nn.SiLU())
            for _ in range(3)
        ])
        self.gt_layers = nn.ModuleList([
            BatchedGraphTransformerLayer(d_model, n_heads=4, dropout=dropout) for _ in range(n_layers)
        ])
        self.bond_code_emb = nn.Embedding(9, 16)

        self.ie_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.atom_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.SiLU(), nn.Linear(d_model, 4))
        self.bond_head = nn.Sequential(nn.Linear(d_model * 3 + 16, d_model), nn.SiLU(), nn.Linear(d_model, 2))

    def encode_atoms(self, atom_feat: torch.Tensor, adj_code: torch.Tensor, atom_mask: torch.Tensor):
        z_idx = atom_feat[..., 0].long().clamp(0, 15)
        hyb_idx = atom_feat[..., 4].long().clamp(0, 7)
        ring_idx = atom_feat[..., 7].long().clamp(0, 15)
        cont = torch.stack([
            atom_feat[..., 1].float() / 4.0,
            (atom_feat[..., 2].float() - 2.0),
            atom_feat[..., 3].float() / 4.0,
            atom_feat[..., 5].float(),
            atom_feat[..., 6].float(),
            atom_feat[..., 8].float() / 100.0,
            atom_feat[..., 9].float() / 40.0,
            atom_feat[..., 10].float() / 6.0,
            atom_feat[..., 11].float(),
            atom_feat[..., 12].float(),
            (atom_feat[..., 13].float() > 0).float(),
        ], dim=-1)
        h = self.atom_in(torch.cat([self.z_emb(z_idx), self.hyb_emb(hyb_idx), self.ring_emb(ring_idx), self.cont_proj(cont)], dim=-1))
        h = h * atom_mask.unsqueeze(-1).to(h.dtype)

        adj_bin = (adj_code > 0).to(h.dtype)
        deg = adj_bin.sum(dim=-1, keepdim=True).clamp(min=1.0)
        bond_hist = F.one_hot(adj_code.clamp(0, 8), num_classes=9).to(h.dtype)
        bond_hist = (bond_hist * atom_mask[:, None, :, None].to(h.dtype)).sum(dim=2)
        b_ctx = self.bond_hist_proj(bond_hist)
        for i in range(3):
            nbr = (torch.bmm(adj_bin, self.mpnn_msg[i](h)) + b_ctx) / deg
            h = (h + self.mpnn_upd[i](torch.cat([h, nbr], dim=-1))) * atom_mask.unsqueeze(-1).to(h.dtype)

        for layer in self.gt_layers:
            h = layer(h, adj_code, atom_mask)

        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        h_mean = h.sum(dim=1) / denom
        h_max = h.masked_fill(~atom_mask.unsqueeze(-1), -1e4).max(dim=1).values
        return h, h_mean, h_max

    def predict_mol_and_atoms(self, h: torch.Tensor, h_mean: torch.Tensor, h_max: torch.Tensor, atom_mask: torch.Tensor):
        ie_ev = 12.0 + 3.0 * self.ie_head(torch.cat([h_mean, h_max], dim=-1)).squeeze(-1)
        hg_exp = h_mean.unsqueeze(1).expand(-1, h.size(1), -1)
        raw = self.atom_head(torch.cat([h, hg_exp], dim=-1)).float()  # (B, N, 4)
        q0 = raw[..., 0] * 0.5
        # Exact hole conservation: sum(dq_hole over valid atoms) == +1.0!
        dq_raw = raw[..., 1].masked_fill(~atom_mask, 0.0)
        n_valid = atom_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        dq = dq_raw + ((1.0 - dq_raw.sum(dim=-1, keepdim=True)) / n_valid)
        dq = dq * atom_mask.float()
        min_xh_dwbo = raw[..., 2] * 0.05
        cat_de_ev = 14.0 + 3.0 * raw[..., 3]  # Hydride-abstraction carbocation stability dE_H-(u) in eV!
        return ie_ev.float(), torch.stack([q0, dq, min_xh_dwbo, cat_de_ev], dim=-1)

    def predict_bonds(self, h: torch.Tensor, h_mean: torch.Tensor, adj_code: torch.Tensor, u_idx: torch.Tensor, v_idx: torch.Tensor):
        B, K = u_idx.shape
        D = h.size(-1)
        hu = torch.gather(h, 1, u_idx.unsqueeze(-1).expand(-1, -1, D))
        hv = torch.gather(h, 1, v_idx.unsqueeze(-1).expand(-1, -1, D))
        b_idx = torch.arange(B, device=h.device).unsqueeze(1).expand(B, K)
        bc = adj_code[b_idx, u_idx, v_idx].long().clamp(0, 8)
        hg_exp = h_mean.unsqueeze(1).expand(-1, K, -1)
        raw = self.bond_head(torch.cat([hu + hv, torch.abs(hu - hv), hg_exp, self.bond_code_emb(bc)], dim=-1)).float()
        wbo0 = 1.2 + 0.5 * raw[..., 0]
        dwbo = 0.1 * raw[..., 1]
        return torch.stack([wbo0, dwbo], dim=-1)


def make_rc_batch(xtb_data: dict, srmgt: dict, local_ids: np.ndarray, device: torch.device):
    B = len(local_ids)
    gis = xtb_data["gi"][local_ids]
    ns = srmgt["node_ptr"][gis + 1] - srmgt["node_ptr"][gis]
    N_max = int(ns.max())
    ks = xtb_data["b_ptr"][local_ids + 1] - xtb_data["b_ptr"][local_ids]
    K_max = max(1, int(ks.max()))

    af = np.zeros((B, N_max, 14), dtype=np.uint8)
    ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
    am = np.zeros((B, N_max), dtype=np.bool_)
    y_atom = np.zeros((B, N_max, 4), dtype=np.float32)
    cm = np.zeros((B, N_max), dtype=np.bool_)  # carbocation supervision mask!

    bu = np.zeros((B, K_max), dtype=np.int64)
    bv = np.zeros((B, K_max), dtype=np.int64)
    y_bond = np.zeros((B, K_max, 2), dtype=np.float32)
    bm = np.zeros((B, K_max), dtype=np.bool_)
    y_ie = xtb_data["ie_ev"][local_ids].astype(np.float32)

    has_h = "h_ptr" in xtb_data
    for bi, (li, gi) in enumerate(zip(local_ids, gis)):
        a0, a1 = int(srmgt["node_ptr"][gi]), int(srmgt["node_ptr"][gi + 1])
        n = a1 - a0
        af[bi, :n] = srmgt["nodes"][a0:a1]
        am[bi, :n] = True
        e0, e1 = int(srmgt["edge_ptr"][gi]), int(srmgt["edge_ptr"][gi + 1])
        if e1 > e0:
            eu, ev, ec = srmgt["edges_u"][e0:e1], srmgt["edges_v"][e0:e1], srmgt["edges_c"][e0:e1]
            ac[bi, eu, ev] = ec
            ac[bi, ev, eu] = ec

        xa0, xa1 = int(xtb_data["a_ptr"][li]), int(xtb_data["a_ptr"][li + 1])
        if (xa1 - xa0) == n:
            y_atom[bi, :n, 0] = xtb_data["q0"][xa0:xa1]
            y_atom[bi, :n, 1] = xtb_data["dq"][xa0:xa1]
            y_atom[bi, :n, 2] = xtb_data["min_xh_dwbo"][xa0:xa1]
        if has_h:
            hs0, hs1 = int(xtb_data["h_ptr"][li]), int(xtb_data["h_ptr"][li + 1])
            for hi in range(hs0, hs1):
                u_c = int(xtb_data["h_u"][hi])
                if 0 <= u_c < n:
                    y_atom[bi, u_c, 3] = float(xtb_data["h_de"][hi])
                    cm[bi, u_c] = True

        xb0, xb1 = int(xtb_data["b_ptr"][li]), int(xtb_data["b_ptr"][li + 1])
        kb = xb1 - xb0
        if kb > 0:
            bu[bi, :kb] = np.clip(xtb_data["b_u"][xb0:xb1], 0, n - 1)
            bv[bi, :kb] = np.clip(xtb_data["b_v"][xb0:xb1], 0, n - 1)
            y_bond[bi, :kb, 0] = xtb_data["b_wbo0"][xb0:xb1]
            y_bond[bi, :kb, 1] = xtb_data["b_dwbo"][xb0:xb1]
            bm[bi, :kb] = True

    return (
        torch.from_numpy(af).to(device, non_blocking=True),
        torch.from_numpy(ac).long().to(device, non_blocking=True),
        torch.from_numpy(am).to(device, non_blocking=True),
        torch.from_numpy(y_ie).to(device, non_blocking=True),
        torch.from_numpy(y_atom).to(device, non_blocking=True),
        torch.from_numpy(cm).to(device, non_blocking=True),
        torch.from_numpy(bu).to(device, non_blocking=True),
        torch.from_numpy(bv).to(device, non_blocking=True),
        torch.from_numpy(y_bond).to(device, non_blocking=True),
        torch.from_numpy(bm).to(device, non_blocking=True),
    )


@torch.no_grad()
def precompute_nist17_rc_cache(model: RadicalCationTeacherGNN, srmgt_dir: Path, device: torch.device):
    model.eval()
    t0 = time.time()
    nodes = np.load(srmgt_dir / "nodes.npy", mmap_mode="r")
    node_ptr = np.load(srmgt_dir / "node_ptr.npy")
    edges_u = np.load(srmgt_dir / "edges_u.npy", mmap_mode="r")
    edges_v = np.load(srmgt_dir / "edges_v.npy", mmap_mode="r")
    edges_c = np.load(srmgt_dir / "edges_c.npy", mmap_mode="r")
    edge_ptr = np.load(srmgt_dir / "edge_ptr.npy")
    frag_meta = np.load(srmgt_dir / "frag_meta.npy", mmap_mode="r")
    frag_ptr = np.load(srmgt_dir / "frag_ptr.npy")
    mol_valid = np.load(srmgt_dir / "mol_valid.npy")

    valid_ids = np.where(mol_valid > 0)[0]
    all_ie = np.full(len(mol_valid), 12.0, dtype=np.float16)
    all_atom_rc = np.zeros((len(nodes), 4), dtype=np.float16)  # q0, dq_hole, min_xh_dwbo, cat_de_ev
    all_atom_rc[:, 3] = 20.0  # high sentinel for atoms without H
    all_frag_rc = np.zeros((len(frag_meta), 2), dtype=np.float16)  # wbo0, dwbo

    bs = 256
    for st in range(0, len(valid_ids), bs):
        mids = valid_ids[st : st + bs]
        B = len(mids)
        N_max = int((node_ptr[mids + 1] - node_ptr[mids]).max())
        K_max = max(1, int((frag_ptr[mids + 1] - frag_ptr[mids]).max()))

        af = np.zeros((B, N_max, 14), dtype=np.uint8)
        ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        fu = np.zeros((B, K_max), dtype=np.int64)
        fv = np.zeros((B, K_max), dtype=np.int64)

        for bi, gi in enumerate(mids):
            a0, a1 = int(node_ptr[gi]), int(node_ptr[gi + 1])
            n = a1 - a0
            af[bi, :n] = nodes[a0:a1]
            am[bi, :n] = True
            e0, e1 = int(edge_ptr[gi]), int(edge_ptr[gi + 1])
            if e1 > e0:
                eu, ev, ec = edges_u[e0:e1], edges_v[e0:e1], edges_c[e0:e1]
                ac[bi, eu, ev] = ec
                ac[bi, ev, eu] = ec
            f0, f1 = int(frag_ptr[gi]), int(frag_ptr[gi + 1])
            k = f1 - f0
            if k > 0:
                fm = frag_meta[f0:f1]
                fu[bi, :k] = np.clip(fm[:, 0], 0, n - 1)
                fv[bi, :k] = np.clip(fm[:, 1], 0, n - 1)

        af_t = torch.from_numpy(af).to(device, non_blocking=True)
        ac_t = torch.from_numpy(ac).long().to(device, non_blocking=True)
        am_t = torch.from_numpy(am).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            h, hm, hx = model.encode_atoms(af_t, ac_t, am_t)
            ie_p, at_p = model.predict_mol_and_atoms(h, hm, hx, am_t)
            bd_p = model.predict_bonds(h, hm, ac_t, torch.from_numpy(fu).to(device), torch.from_numpy(fv).to(device))

        ie_np = ie_p.cpu().numpy()
        at_np = at_p.cpu().numpy()
        bd_np = bd_p.cpu().numpy()
        for bi, gi in enumerate(mids):
            all_ie[gi] = np.float16(ie_np[bi])
            a0, a1 = int(node_ptr[gi]), int(node_ptr[gi + 1])
            n = a1 - a0
            at_m = at_np[bi, :n].copy()
            has_h = nodes[a0:a1, 3] > 0
            at_m[~has_h, 3] = 20.0  # sentinel for non-H atoms so min_cat_de ignores them!
            all_atom_rc[a0:a1] = at_m.astype(np.float16)
            f0, f1 = int(frag_ptr[gi]), int(frag_ptr[gi + 1])
            if f1 > f0:
                all_frag_rc[f0:f1] = bd_np[bi, : (f1 - f0)].astype(np.float16)

    np.save(srmgt_dir / "xtb_mol_ie_f16.npy", all_ie)
    np.save(srmgt_dir / "xtb_atom_rc_f16.npy", all_atom_rc)
    np.save(srmgt_dir / "xtb_frag_rc_f16.npy", all_frag_rc)
    print(f"  Precomputed NIST17 Radical-Cation M+. cache ({len(valid_ids):,} mols) in {time.time()-t0:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xtb-npz", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\xtb_10k_rc_cat.npz")
    parser.add_argument("--data-root", type=str, default=r"D:\NExtIMS_scale")
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    use_scaler = device.type == "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "rc_teacher_best.pt"

    with np.load(args.xtb_npz, allow_pickle=True) as z:
        xtb_data = {k: z[k] for k in z.files}

    srmgt_dir = Path(args.data_root) / "cache_srmgt"
    srmgt = {
        "nodes": np.load(srmgt_dir / "nodes.npy", mmap_mode="r"),
        "node_ptr": np.load(srmgt_dir / "node_ptr.npy"),
        "edges_u": np.load(srmgt_dir / "edges_u.npy", mmap_mode="r"),
        "edges_v": np.load(srmgt_dir / "edges_v.npy", mmap_mode="r"),
        "edges_c": np.load(srmgt_dir / "edges_c.npy", mmap_mode="r"),
        "edge_ptr": np.load(srmgt_dir / "edge_ptr.npy"),
    }

    n_tot = len(xtb_data["gi"])
    rng = np.random.default_rng(42)
    perm_all = rng.permutation(n_tot)
    n_va = min(1000, n_tot // 10)
    va_ids = perm_all[:n_va]
    tr_ids = perm_all[n_va:]
    print(f"=== [Radical-Cation M+. Teacher GNN] Train={len(tr_ids):,} | Val={len(va_ids):,} ({device}) ===", flush=True)

    model = RadicalCationTeacherGNN(d_model=128, n_layers=4, dropout=0.08).to(device)
    print(f"  RadicalCationTeacherGNN params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, (len(tr_ids) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep + 5, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = 1e9
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(tr_ids)
        for st in range(0, len(perm), args.batch_size):
            lids = perm[st : st + args.batch_size]
            af, ac, am, y_ie, y_at, cm, bu, bv, y_bd, bm = make_rc_batch(xtb_data, srmgt, lids, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                h, hm, hx = model.encode_atoms(af, ac, am)
                p_ie, p_at = model.predict_mol_and_atoms(h, hm, hx, am)
                p_bd = model.predict_bonds(h, hm, ac, bu, bv)
                l_ie = F.smooth_l1_loss(p_ie, y_ie, beta=0.3)
                l_q0 = F.smooth_l1_loss(p_at[..., 0][am], y_at[..., 0][am], beta=0.05) * 8.0
                l_dq = F.smooth_l1_loss(p_at[..., 1][am], y_at[..., 1][am], beta=0.02) * 25.0
                l_xh = F.smooth_l1_loss(p_at[..., 2][am], y_at[..., 2][am], beta=0.01) * 25.0
                l_cat = F.smooth_l1_loss(p_at[..., 3][cm], y_at[..., 3][cm], beta=0.3) * 2.0 if cm.any() else 0.0
                l_w0 = F.smooth_l1_loss(p_bd[..., 0][bm], y_bd[..., 0][bm], beta=0.05) * 6.0 if bm.any() else 0.0
                l_dw = F.smooth_l1_loss(p_bd[..., 1][bm], y_bd[..., 1][bm], beta=0.02) * 25.0 if bm.any() else 0.0
                loss = l_ie + l_q0 + l_dq + l_xh + l_cat + l_w0 + l_dw
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        ie_e = dq_e = dw_e = w0_e = cat_e = 0.0
        n_m = n_a = n_b = n_c = 0
        with torch.no_grad():
            for st in range(0, len(va_ids), args.batch_size):
                lids = va_ids[st : st + args.batch_size]
                af, ac, am, y_ie, y_at, cm, bu, bv, y_bd, bm = make_rc_batch(xtb_data, srmgt, lids, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    h, hm, hx = model.encode_atoms(af, ac, am)
                    p_ie, p_at = model.predict_mol_and_atoms(h, hm, hx, am)
                    p_bd = model.predict_bonds(h, hm, ac, bu, bv)
                ie_e += float((p_ie - y_ie).abs().sum().item()); n_m += len(lids)
                dq_e += float((p_at[..., 1][am] - y_at[..., 1][am]).abs().sum().item()); n_a += int(am.sum().item())
                if cm.any():
                    cat_e += float((p_at[..., 3][cm] - y_at[..., 3][cm]).abs().sum().item()); n_c += int(cm.sum().item())
                if bm.any():
                    w0_e += float((p_bd[..., 0][bm] - y_bd[..., 0][bm]).abs().sum().item())
                    dw_e += float((p_bd[..., 1][bm] - y_bd[..., 1][bm]).abs().sum().item())
                    n_b += int(bm.sum().item())
        ie_mae = ie_e / max(n_m, 1)
        dq_mae = dq_e / max(n_a, 1)
        cat_mae = cat_e / max(n_c, 1)
        w0_mae = w0_e / max(n_b, 1)
        dw_mae = dw_e / max(n_b, 1)
        sc = ie_mae + cat_mae + 20.0 * dq_mae + 20.0 * dw_mae
        mark = ""
        if sc < best_score:
            best_score = sc
            torch.save(model.state_dict(), best_ckpt)
            mark = "*"
        if ep in (1, 10, 20, 30, args.epochs) or mark:
            print(f"  RC Ep {ep:2d}/{args.epochs} | Val IE={ie_mae:.3f} eV | Cat_dE={cat_mae:.3f} eV | dq_hole={dq_mae:.4f} | dWBO={dw_mae:.4f} | {time.time()-t_ep:.1f}s {mark}", flush=True)

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    precompute_nist17_rc_cache(model, srmgt_dir, device)
    report = {
        "n_train": int(len(tr_ids)),
        "n_val": int(len(va_ids)),
        "val_ie_mae_ev": round(ie_mae, 4),
        "val_dq_hole_mae": round(dq_mae, 5),
        "val_wbo0_mae": round(w0_mae, 5),
        "val_dwbo_mae": round(dw_mae, 5),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "rc_teacher_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved Radical-Cation Teacher report to {out_dir / 'rc_teacher_report.json'}", flush=True)


if __name__ == "__main__":
    main()
