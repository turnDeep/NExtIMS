"""
Evaluate NExtIMS v8 PairDeltaNet on Double-Unseen 400 + Real Shimadzu GC-MS (delta9-THCO & HHCH):
  - Precomputes exact cut_edges + BDE/RC quantum event grids z_ev (1000, 17) & fp_x for all Top-12 active candidates
  - Computes PairDeltaNet.evidence(S_obs, (A, B)) for all active candidate pairs (A, B)
  - Evaluates:
      1. Pure Triple v1+v2+v3 vs Triple + PairDeltaNet alone (no Peak2Graph!)
      2. v3.3 Triple (Aligned Bias-Corrected Peak2Graph-LI v3, 47.75%) + PairDeltaNet (strictly 0% test leak!)
      3. v3.3 Dual v1+v2 + PairDeltaNet
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import pair_delta as pd_mod
import eval_v33_bias_corrected_scorer as v33
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_pair_delta_net import PairDeltaNet, compute_molecule_event_grid, extract_exact_cut_batch
from train_pair_delta_hard import PairDeltaLight
from train_rag_mol_editor import _featurize_mol_dual


@torch.no_grad()
def precompute_candidate_event_grids(
    smiles_list: List[str],
    bde_t: BDETeacherGNN,
    rc_t: RadicalCationTeacherGNN,
    device: torch.device,
    amp_dtype,
) -> Dict[str, tuple]:
    """Compute (z_ev [1000, 17] fp16, fp_x [10430] fp16, ie_n [1] fp32) for each unique SMILES."""
    bit_shifts = np.arange(64, dtype=np.uint64)
    valid = [(s, f) for s in smiles_list if (f := _featurize_mol_dual(s)) is not None]
    out = {}
    for st in range(0, len(valid), 64):
        chunk = valid[st : st + 64]
        B = len(chunk)
        n_arr = np.array([f[4].shape[0] for _, f in chunk], dtype=np.int64)
        N_max = int(n_arr.max())
        K_max = max(1, max(len(f[6]) for _, f in chunk))

        fp1, fp2 = np.vstack([f[0] for _, f in chunk]), np.vstack([f[1] for _, f in chunk])
        desc = np.vstack([f[2] for _, f in chunk])
        af, ac = np.zeros((B, N_max, 14), dtype=np.uint8), np.zeros((B, N_max, N_max), dtype=np.uint8)
        am = np.zeros((B, N_max), dtype=np.bool_)
        fm_u64, fv = np.zeros((B, K_max), dtype=np.uint64), np.zeros((B, K_max), dtype=np.bool_)
        m1, m2 = np.zeros((B, K_max), dtype=np.int32), np.zeros((B, K_max), dtype=np.int32)

        for bi, (_, f) in enumerate(chunk):
            ln = f[4].shape[0]
            af[bi, :ln] = f[4]; ac[bi, :ln, :ln] = f[5]; am[bi, :ln] = True
            lf = len(f[6])
            if lf > 0:
                fm_u64[bi, :lf] = f[6]; fv[bi, :lf] = True
                m1[bi, :lf] = f[7]; m2[bi, :lf] = f[8]

        cu, cv, cval = extract_exact_cut_batch(ac, fm_u64, fv, n_arr)
        f_bin = ((fm_u64[..., None] >> bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)

        z_ev, ie_n = compute_molecule_event_grid(
            torch.from_numpy(af).to(device),
            torch.from_numpy(ac).long().to(device),
            torch.from_numpy(am).to(device),
            torch.from_numpy(f_bin).to(device),
            torch.from_numpy(fv).to(device),
            torch.from_numpy(m1).long().to(device),
            torch.from_numpy(m2).long().to(device),
            torch.from_numpy(cu).to(device),
            torch.from_numpy(cv).to(device),
            torch.from_numpy(cval).to(device),
            bde_t, rc_t, amp_dtype,
        )
        fp_fwd = np.hstack([np.log1p(fp1.astype(np.float32)), np.log1p(fp2.astype(np.float32)), desc.astype(np.float32)])
        z_np = z_ev.cpu().numpy().astype(np.float16)
        ie_np = ie_n.cpu().numpy().astype(np.float32)
        for bi, (s, _) in enumerate(chunk):
            out[s] = (z_np[bi], fp_fwd[bi].astype(np.float16), ie_np[bi])
    return out


@torch.no_grad()
def compute_pool_pairdelta_matrix(
    r: dict,
    active: np.ndarray,
    p_main: np.ndarray,
    ev_map: Dict[str, tuple],
    net,
    device: torch.device,
    amp_dtype,
    is_light: bool = False,
) -> np.ndarray:
    """Compute exact antisymmetric (m, m) PairDeltaNet evidence matrix for active candidates!"""
    m = len(active)
    mat = np.zeros((m, m), dtype=np.float64)
    if m < 2:
        return mat

    # Prepare pairs (a < b)
    pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
    obs_t = torch.from_numpy(v33._unit(r["obs"]).astype(np.float32)).to(device).unsqueeze(0)

    # Gather active candidate tensors once
    smis = [r["smiles"][int(i)] for i in active]
    z_list, fp_list, ie_list, ok_s = [], [], [], []
    for s in smis:
        if s in ev_map:
            z_list.append(ev_map[s][0]); fp_list.append(ev_map[s][1]); ie_list.append(ev_map[s][2]); ok_s.append(True)
        else:
            z_list.append(np.zeros((1000, 17), dtype=np.float16)); fp_list.append(np.zeros(10430, dtype=np.float16)); ie_list.append(np.zeros(1, dtype=np.float32)); ok_s.append(False)

    z_all = torch.from_numpy(np.stack(z_list)).to(device).float()
    fp_all = torch.from_numpy(np.stack(fp_list)).to(device).float()
    ie_all = torch.from_numpy(np.stack(ie_list)).to(device).float()
    f_all = torch.from_numpy(p_main[active].astype(np.float32)).to(device)

    for st in range(0, len(pairs), 64):
        ch = pairs[st : st + 64]
        ia = torch.tensor([a for a, _ in ch], dtype=torch.long, device=device)
        ib = torch.tensor([b for _, b in ch], dtype=torch.long, device=device)
        fa, fb = f_all[ia], f_all[ib]
        fa_u = fa / fa.amax(dim=-1, keepdim=True).clamp(min=1e-8)
        fb_u = fb / fb.amax(dim=-1, keepdim=True).clamp(min=1e-8)
        ok_c = (fa_u > 0.005) | (fb_u > 0.005)
        ok_c[:, 0] |= (~ok_c.any(dim=-1))

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            if is_light:
                state = net(z_all[ia], z_all[ib], fa, fb)
            else:
                state = net(z_all[ia], z_all[ib], fa, fb, fp_all[ia], fp_all[ib], ie_all[ia], ie_all[ib])
        ev = pd_mod.PairDelta.evidence(obs_t.expand(len(ch), -1), tuple(x.float() for x in state), ok_c).cpu().numpy()
        for (a, b), val in zip(ch, ev):
            v_c = float(np.clip(val, -5.0, 5.0))
            mat[a, b] = v_c
            mat[b, a] = -v_c
    return mat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--p2g-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_aligned_p2g_cache.pkl")
    parser.add_argument("--pd-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_pair_delta\pair_delta_best.pt")
    parser.add_argument("--bde-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_bde_teacher\bde_teacher_best.pt")
    parser.add_argument("--rc-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_xtb_teacher\rc_teacher_best.pt")
    parser.add_argument("--light", action="store_true", help="Use ultra-lightweight 45k PairDeltaLight (v8.1)")
    parser.add_argument("--out-json", type=str, default=r"D:\NExtIMS_scale\exp_pair_delta\pair_delta_double_unseen_eval.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    tag = "v8.1 PairDeltaLight" if args.light else "v8 PairDeltaNet"
    print(f"=== [Eval NExtIMS {tag} on Double-Unseen 400 + Real GC-MS] ({device}) ===", flush=True)

    with open(args.pools_cache, "rb") as f:
        cache = pickle.load(f)
    with open(args.p2g_cache, "rb") as f:
        p2g_only = pickle.load(f)
    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r, pr in zip(cache[sk], p2g_only[sk]):
            r.update(pr)

    # Only need to featurize SMILES that appear in Top-12 active pools (much faster than all 26k!)
    active_smiles = set()
    for mkey, sc in [("dual_v12", cache["scale_dual"]), ("triple", cache["scale_v3"])]:
        for all_f in (False, True):
            for sk in ("fit_records", "gate_records", "test_records", "real_records"):
                for r in cache[sk]:
                    p = v33.build_v33_pairwise_features(r, sc, mkey, allow_all_formulas=all_f)
                    for idx in p["active"]:
                        active_smiles.add(r["smiles"][int(idx)])
    active_smiles_list = sorted(active_smiles)
    print(f"  Precomputing exact cut-edge quantum grids for {len(active_smiles_list):,} unique Top-12 candidate SMILES...", flush=True)

    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(args.bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(args.rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()

    t_ev = time.time()
    ev_map = precompute_candidate_event_grids(active_smiles_list, bde_t, rc_t, device, amp_dtype)
    print(f"  Precomputed {len(ev_map):,} quantum event grids in {time.time()-t_ev:.1f}s", flush=True)

    del bde_t, rc_t
    torch.cuda.empty_cache()

    net = (PairDeltaLight() if args.light else PairDeltaNet()).to(device)
    net.load_state_dict(torch.load(args.pd_ckpt, map_location=device, weights_only=True))
    net.eval()

    results = {}
    for mkey, sc in [("dual_v12", cache["scale_dual"]), ("triple", cache["scale_v3"])]:
        for all_f in (False, True):
            label = f"{tag} + {mkey} ({'ALL-F' if all_f else 'same-F'})"
            split_pools = {}
            for sk in ("fit_records", "gate_records", "test_records", "real_records"):
                plist = []
                for r in cache[sk]:
                    p = v33.build_v33_pairwise_features(r, sc, mkey, allow_all_formulas=all_f)
                    if mkey == "dual_v12":
                        pm = v33._unit(0.5 * v33._unit(r["p1"]) + 0.5 * v33._unit(r["p2"]))
                    else:
                        pm = v33._unit((v33._unit(r["p1"]) + v33._unit(r["p2"]) + v33._unit(r["p3"])) / 3.0)
                    pd_mat = compute_pool_pairdelta_matrix(r, p["active"], pm, ev_map, net, device, amp_dtype, is_light=args.light)
                    # Append PairDeltaNet antisymmetric evidence as 4th pairwise feature!
                    p["pair_feat"] = np.concatenate([p["pair_feat"], pd_mat[..., None]], axis=-1)
                    plist.append(p)
                split_pools[sk] = plist

            res = v33.tune_and_eval_v33(label, split_pools["fit_records"], split_pools["gate_records"], split_pools["test_records"], split_pools["real_records"], ridge=0.25)
            results[label] = res
            r_str = " | ".join(f"{x['name']}:{'#1' if x['selected_exact'] else 'MISS'}(m={x['margin']})" for x in res["real_gcms"])
            print(
                f"  [{label:36s}] Base={res['baseline_hits']}/400 ({res['baseline_exact_top1']*100:5.2f}%) -> "
                f"{res['reranked_hits']:3d}/400 ({res['reranked_exact_top1']*100:5.2f}%, {res['delta_pt']:+5.2f}pt, +{res['gains']}/-{res['losses']}) "
                f"| InPool@1={res['in_pool_top1']*100:5.2f}% | Real: {r_str}",
                flush=True,
            )

    out_rep = {"elapsed_sec": round(time.time() - t0, 1), "results": results}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_rep, f, indent=2, ensure_ascii=False)
    print(f"\nSaved PairDeltaNet Double-Unseen evaluation to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
