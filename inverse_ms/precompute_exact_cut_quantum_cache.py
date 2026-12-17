r"""
Precompute Exact Cut-Edge Quantum Cache for all 256,036 NIST17 molecules in cache_srmgt:
  - Fixes the 70.93% ring-cut mismatch where frag_meta stored (e1[0], e2[0]) instead of the 2 cut bonds.
  - Uses cut_edges.boundaries() to recover the exact 1 (acyclic) or 2 (ring) cut bonds for every fragment.
  - Evaluates frozen BDE-Teacher (0.78M) and RadicalCation+Carbocation Teacher (0.81M) on EVERY cut bond.
  - Saves to D:\NExtIMS_scale\cache_srmgt\:
      1. frag_exact_cuts_u8.npy     : (N_frags, 5) uint8   = [u1, v1, u2, v2, n_cuts]
      2. frag_exact_quantum_f16.npy : (N_frags, 6) float16 = [bde1, bde2, wbo0_1, wbo0_2, dwbo_1, dwbo_2]
"""

import argparse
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
import cut_edges
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN


def safe_boundaries(adj: np.ndarray, masks: np.ndarray):
    """Exact cut_edges.boundaries with safe fallback if any bridged-ring fragment has >2 cut bonds."""
    try:
        u, v, _, valid = cut_edges.boundaries(adj, masks)
        return u, v, valid, 0
    except ValueError:
        K = len(masks)
        u = np.zeros((K, 2), dtype=np.int64)
        v = np.zeros((K, 2), dtype=np.int64)
        valid = np.zeros((K, 2), dtype=np.bool_)
        i, j = np.triu(adj, 1).nonzero()
        bits = np.asarray(masks, dtype=np.uint64)
        cut = (((bits[:, None] >> i.astype(np.uint64)) ^ (bits[:, None] >> j.astype(np.uint64))) & 1).astype(bool)
        fallback_cnt = 0
        for ki in range(K):
            eidx = np.nonzero(cut[ki])[0]
            if len(eidx) == 0:
                fallback_cnt += 1
                if len(i) > 0:
                    u[ki, :] = i[0]
                    v[ki, :] = j[0]
                    valid[ki, 0] = True
            elif len(eidx) == 1:
                u[ki, :] = i[eidx[0]]
                v[ki, :] = j[eidx[0]]
                valid[ki, 0] = True
            else:
                if len(eidx) > 2:
                    fallback_cnt += 1
                u[ki, 0], v[ki, 0] = i[eidx[0]], j[eidx[0]]
                u[ki, 1], v[ki, 1] = i[eidx[1]], j[eidx[1]]
                valid[ki, 0] = valid[ki, 1] = True
        return u, v, valid, fallback_cnt


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--srmgt-dir", type=str, default=r"D:\NExtIMS_scale\cache_srmgt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    t0 = time.time()
    sdir = Path(args.srmgt_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"=== [Precompute Exact Cut-Edge Quantum Cache for NIST17] ({device}) ===", flush=True)

    nodes = np.load(sdir / "nodes.npy", mmap_mode="r")
    node_ptr = np.load(sdir / "node_ptr.npy")
    edges_u = np.load(sdir / "edges_u.npy", mmap_mode="r")
    edges_v = np.load(sdir / "edges_v.npy", mmap_mode="r")
    edges_c = np.load(sdir / "edges_c.npy", mmap_mode="r")
    edge_ptr = np.load(sdir / "edge_ptr.npy")
    frag_mask = np.load(sdir / "frag_mask.npy", mmap_mode="r")
    frag_ptr = np.load(sdir / "frag_ptr.npy")
    mol_valid = np.load(sdir / "mol_valid.npy")

    n_mols = len(mol_valid)
    n_frags = len(frag_mask)
    print(f"  Molecules: {n_mols:,} | Total fragments: {n_frags:,}", flush=True)

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()

    out_cuts = np.zeros((n_frags, 5), dtype=np.uint8)
    out_q = np.zeros((n_frags, 6), dtype=np.float16)
    out_q[:, 0:2] = 90.0
    out_q[:, 2:4] = 1.0

    valid_ids = np.where(mol_valid > 0)[0]
    total_fallbacks = 0
    total_ring_cuts = 0
    total_single_cuts = 0

    for st in range(0, len(valid_ids), args.batch_size):
        chunk = valid_ids[st : st + args.batch_size]
        B = len(chunk)
        n_arr = np.array([int(node_ptr[gi + 1] - node_ptr[gi]) for gi in chunk], dtype=np.int64)
        k_arr = np.array([int(frag_ptr[gi + 1] - frag_ptr[gi]) for gi in chunk], dtype=np.int64)
        N_max = int(n_arr.max())
        K_max = max(1, int(k_arr.max()))

        af = np.zeros((B, N_max, 14), dtype=np.uint8)
        ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        cu = np.zeros((B, K_max, 2), dtype=np.int64)
        cv = np.zeros((B, K_max, 2), dtype=np.int64)
        cval = np.zeros((B, K_max, 2), dtype=np.bool_)

        for bi, gi in enumerate(chunk):
            a0, a1 = int(node_ptr[gi]), int(node_ptr[gi + 1])
            ln = a1 - a0
            af[bi, :ln] = nodes[a0:a1]
            am[bi, :ln] = True
            e0, e1 = int(edge_ptr[gi]), int(edge_ptr[gi + 1])
            if e1 > e0:
                eu = edges_u[e0:e1]
                ev = edges_v[e0:e1]
                ec = edges_c[e0:e1]
                ac[bi, eu, ev] = ec
                ac[bi, ev, eu] = ec
            f0, f1 = int(frag_ptr[gi]), int(frag_ptr[gi + 1])
            lk = f1 - f0
            if lk > 0:
                u_k, v_k, val_k, fb = safe_boundaries(ac[bi, :ln, :ln], frag_mask[f0:f1])
                total_fallbacks += fb
                cu[bi, :lk] = u_k
                cv[bi, :lk] = v_k
                cval[bi, :lk] = val_k
                nc = val_k.sum(axis=1).astype(np.uint8)
                total_single_cuts += int((nc == 1).sum())
                total_ring_cuts += int((nc == 2).sum())
                out_cuts[f0:f1, 0] = u_k[:, 0]
                out_cuts[f0:f1, 1] = v_k[:, 0]
                out_cuts[f0:f1, 2] = u_k[:, 1]
                out_cuts[f0:f1, 3] = v_k[:, 1]
                out_cuts[f0:f1, 4] = nc

        af_t = torch.from_numpy(af).to(device)
        ac_t = torch.from_numpy(ac).long().to(device)
        am_t = torch.from_numpy(am).to(device)
        u_flat = torch.from_numpy(cu.reshape(B, K_max * 2)).to(device)
        v_flat = torch.from_numpy(cv.reshape(B, K_max * 2)).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            hb, hgb = bde_t.encode_atoms(af_t, ac_t, am_t)
            bde_pred = bde_t.predict_bonds(hb, hgb, ac_t, u_flat, v_flat).float().view(B, K_max, 2)
            hr, hrm, _ = rc_t.encode_atoms(af_t, ac_t, am_t)
            rc_pred = rc_t.predict_bonds(hr, hrm, ac_t, u_flat, v_flat).float().view(B, K_max, 2, 2)

        bde_np = bde_pred.cpu().numpy()
        rc_np = rc_pred.cpu().numpy()
        for bi, gi in enumerate(chunk):
            f0, f1 = int(frag_ptr[gi]), int(frag_ptr[gi + 1])
            lk = f1 - f0
            if lk > 0:
                out_q[f0:f1, 0] = bde_np[bi, :lk, 0]
                out_q[f0:f1, 1] = bde_np[bi, :lk, 1]
                out_q[f0:f1, 2] = rc_np[bi, :lk, 0, 0]
                out_q[f0:f1, 3] = rc_np[bi, :lk, 1, 0]
                out_q[f0:f1, 4] = rc_np[bi, :lk, 0, 1]
                out_q[f0:f1, 5] = rc_np[bi, :lk, 1, 1]

        done = min(st + B, len(valid_ids))
        if done % 51200 == 0 or done == len(valid_ids):
            print(f"  Processed {done:,}/{len(valid_ids):,} mols ({time.time()-t0:.1f}s) | single={total_single_cuts:,} ring={total_ring_cuts:,} fb={total_fallbacks}", flush=True)

    np.save(sdir / "frag_exact_cuts_u8.npy", out_cuts)
    np.save(sdir / "frag_exact_quantum_f16.npy", out_q)
    print(f"Saved frag_exact_cuts_u8.npy & frag_exact_quantum_f16.npy in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
