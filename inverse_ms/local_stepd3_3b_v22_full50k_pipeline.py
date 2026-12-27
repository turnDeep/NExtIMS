r"""
Step D-3 Step 3B: Unattended Overnight End-to-End Pipeline (`v2.2` Physical DAG × `E_theta v2.1` × `Plan A-2b` 50k Pure Physics):
  Runs 100% locally on GTX 1650 Ti (4 GB VRAM, pure FP32, 0 Colab CU) with atomic `--resume` at EVERY shard and EVERY epoch!
  NEVER touches `D:\NExtIMS_scale\stepd2_v2_out` (all shards written to `D:\NExtIMS_scale\stepd3_v22_out`).

  4 Automatic Stages:
    - Stage 1 (~55 min) : Build `eval_shards_v2` (3 shards = 6,414 eval mols) with `v2.2` DAG + `E_theta v2.1` & save Gate-1 report.
    - Stage 2 (~7.2 hr) : Build `train_shards_v2` (20 shards = 50,000 zero-leak train mols) with per-shard clean worker pool (no RAM leak!).
    - Stage 3 (~3.2 hr) : Train `StepD3A2PurePhysics320k` (`269,688` params) with 100% identical `Plan A-2b` recipe
                          (`loga_prior_w=1e-3`, `lr=1e-2`, `epochs=24`, `seed=42`, `micro_batch=32 x accum=2`, per-epoch resume).
    - Stage 4 (~1.5 min): Run Shared Instrument Temperature (`tau_inst`) self-calibration + Head-to-Head McNemar audit vs `Plan A-2b (56/400)`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from scipy.stats import binomtest

import colab_zerobuild_layer1_species_thermonet as zb
import colab_productgraph_cascade_v3 as v3
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2
import stepc3_diag_and_ab as s3
import colab_stepd2_train_standalone_qet as d2
import local_stepd3_a2_pure_physics_320k as a2
import local_stepd3_01_nearmiss_4blindspot_audit as st1
import local_stepd3_3a_v22_gate1_bench as s3a


def build_decoupled_v22_batch(
    mol_items: List[dict],
    l1_model: torch.nn.Module,
    device: torch.device,
    pool_ex: Optional[ProcessPoolExecutor] = None,
    de_min: float = -1.80,
    de_cap_d1: float = 5.8,
    de_cap_d2: float = 5.2,
    k_d1_nodes: int = 56,
    k_d2_parents: int = 22,
    k_d2_per_parent: int = 10,
    k_d3_parents: int = 14,
    k_d3_per_parent: int = 8,
    max_nodes: int = 260,
) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """
    Full Decoupled Layer A (`_topo.pkl`) + Layer B (`_etheta.pkl`) Builder for `v2.2`:
      - 100% schema-compatible with `stepd2_v2_dag_builder` and `local_stepd3_a2_pure_physics_320k.py`!
      - Incorporates all `v2.2` improvements verified in Step 3A (`s3a._worker_d0_v22`, `s3a._worker_enum_v22`,
        `de_min=-1.80`, Stage-1 Tier-1 quota, `max(de, -0.35)` sort floor, `k_d2_parents=22`).
    """
    _map = (lambda fn, it: list(pool_ex.map(fn, it, chunksize=4))) if pool_ex is not None else (lambda fn, it: [fn(x) for x in it])

    # Stage 0: Depth-0 root + H-shift + X-C / C-C ring-openings + RO->H-shift cascade
    s0_res = _map(s3a._worker_d0_v22, [(m["key"], m["smi"], True) for m in mol_items])
    e_glb, h_glb = {}, {}
    todo_d0 = {}
    states = {}
    item_by_k = {m["key"]: m for m in mol_items}

    for key, root, isos, sc_d in s0_res:
        if root is None:
            continue
        states[key] = {
            "item": item_by_k[key], "root": root, "isos": isos,
            "known_keys": set(sc_d.keys()),
            "nodes": [], "sp_by_nid": {}, "key_to_nid": {}, "node_e": [],
            "edges": [], "edge_de": [], "edge_ie": [], "edge_rc": [],
            "seen_e": set(),
        }
        for wk, ld in sc_d.items():
            if wk not in todo_d0:
                todo_d0[wk] = ld

    e0, h0 = b2._gpu_score_dict_megabatch(l1_model, todo_d0, device, batch_size=512)
    e_glb.update(e0); h_glb.update(h0)

    def _reg(st: dict, sp: p0.LightSpecies, depth: int, d0_subt: int = 0, br_rsize: int = 0) -> int:
        if sp.wl_key in st["key_to_nid"]:
            return st["key_to_nid"][sp.wl_key]
        if len(st["nodes"]) >= max_nodes:
            return -1
        nid = len(st["nodes"])
        ez, seff = b2.compute_harmonic_zpe_and_dof(sp)
        st["nodes"].append({
            "wl_key": sp.wl_key, "mass": int(sp.mass), "cnts": sp.cnts,
            "n_atoms": int(sp.n_atoms_tot), "is_ee": int(sp.uhf == 0),
            "depth": int(depth), "d0_subtype": int(d0_subt), "broken_ring_size": int(br_rsize),
            "e_z_harm": ez, "s_eff_harm": seff,
        })
        st["node_e"].append(float(e_glb[sp.wl_key]))
        st["sp_by_nid"][nid] = sp
        st["key_to_nid"][sp.wl_key] = nid
        return nid

    def _ie_diff(ik, nk, oik, onk) -> float:
        if oik and onk and (oik in e_glb) and (onk in e_glb):
            return float((e_glb[oik] + e_glb[onk]) - (e_glb[ik] + e_glb[nk]))
        return 2.0

    def _rc_emb(sp_src, sp_ion, rc_src, rc_ion) -> np.ndarray:
        hs = p0._pool_rc_2hop(h_glb[sp_src.wl_key].astype(np.float32), sp_src.adj, rc_src)
        hi = p0._pool_rc_2hop(h_glb[sp_ion.wl_key].astype(np.float32), sp_ion.adj, rc_ion)
        return np.concatenate([hs, hi], axis=0).astype(np.float16)

    # Select symmetric Depth-0 isomers & prep Stage 1
    s1_in = []
    for key, st in states.items():
        root = st["root"]
        _reg(st, root, depth=0, d0_subt=0, br_rsize=0)
        e_root = e_glb[root.wl_key]
        scored = [(e_glb[iso.wl_key] - e_root, iso, subt, rsz) for iso, subt, rsz in st["isos"]]
        chosen = b2.select_symmetric_d0_isomers(scored, max_non_root=4)
        d0_nids = [0]
        for _, iso, subt, rsz in chosen:
            nid = _reg(st, iso, depth=0, d0_subt=subt, br_rsize=rsz)
            if nid >= 0:
                d0_nids.append(nid)
        d0_items = [(nid, st["sp_by_nid"][nid]) for nid in d0_nids]
        s1_in.append((key, d0_items, 360, st["known_keys"], True))

    # Stage 1: Depth 0 -> 1
    s1_res = _map(s3a._worker_enum_v22, s1_in)
    todo_d1, raw1_by_k = {}, {}
    for key, raw, new_d in s1_res:
        raw1_by_k[key] = raw
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d1:
                todo_d1[wk] = ld
    e1, h1 = b2._gpu_score_dict_megabatch(l1_model, todo_d1, device, batch_size=512)
    e_glb.update(e1); h_glb.update(h1)

    s2_in = []
    for key, st in states.items():
        sc1_all, sc1_tier1, sc1_ro_xc, sc1_ro_cc = [], [], [], []
        for src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in raw1_by_k[key]:
            de = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
            if de_min <= de <= de_cap_d1:
                tup = (max(float(de), -0.35), float(de), src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk)
                sc1_all.append(tup)
                if ptype in ("simple_1b", "ring_2b", "elim_4c"):
                    sc1_tier1.append(tup)
                subt = st["nodes"][src_nid]["d0_subtype"]
                if subt == 2:
                    sc1_ro_xc.append(tup)
                elif subt == 3:
                    sc1_ro_cc.append(tup)
        sc1_all.sort(key=lambda x: x[0])
        sc1_tier1.sort(key=lambda x: x[0])
        sc1_ro_xc.sort(key=lambda x: x[0])
        sc1_ro_cc.sort(key=lambda x: x[0])
        kept_d1, seen_m_src, seen_m_global = [], defaultdict(set), set()
        q_main = max(1, k_d1_nodes - 12)

        def _consume_sc1(cand_list, cap_nodes, new_mass_only: bool = False):
            for _, de, src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in cand_list:
                if len(kept_d1) >= cap_nodes:
                    break
                if s_ion.mass in seen_m_src[src_nid]:
                    continue
                if new_mass_only and (s_ion.mass in seen_m_global):
                    continue
                dst_nid = _reg(st, s_ion, depth=1)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); seen_m_src[src_nid].add(s_ion.mass); seen_m_global.add(s_ion.mass)
                ez_n, seff_n = b2.compute_harmonic_zpe_and_dof(s_neut)
                st["edges"].append({
                    "src": src_nid, "dst": dst_nid, "pidx": p0.PRIM_IDX[ptype],
                    "ts_ring_size": int(ts_ring), "depth": 0,
                    "neut_atoms": int(s_neut.n_atoms_tot), "neut_e_z_harm": ez_n, "neut_s_eff_harm": seff_n,
                    "neut_wl_key": s_neut.wl_key, "opp_ion_key": oik, "opp_neut_key": onk,
                    "rc_src": [int(a) for a in rc_src], "rc_ion": [int(a) for a in rc_ion],
                })
                st["edge_de"].append(de)
                st["edge_ie"].append(_ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk))
                st["edge_rc"].append(_rc_emb(st["sp_by_nid"][src_nid], s_ion, rc_src, rc_ion))
                if dst_nid not in kept_d1 and st["nodes"][dst_nid]["depth"] == 1:
                    kept_d1.append(dst_nid)

        _consume_sc1(sc1_tier1, min(16, k_d1_nodes), new_mass_only=True)
        _consume_sc1(sc1_all, q_main, new_mass_only=False)
        _consume_sc1(sc1_ro_xc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume_sc1(sc1_ro_cc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume_sc1(sc1_all, k_d1_nodes, new_mass_only=False)
        st["kept_d1"] = kept_d1
        d1_items = [(nid, st["sp_by_nid"][nid]) for nid in kept_d1[:k_d2_parents]]
        s2_in.append((key, d1_items, 240, st["known_keys"], True))

    # Stage 2: Depth 1 -> 2
    s2_res = _map(s3a._worker_enum_v22, s2_in)
    todo_d2, raw2_by_k = {}, {}
    for key, raw, new_d in s2_res:
        raw2_by_k[key] = raw
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d2:
                todo_d2[wk] = ld
    e2, h2 = b2._gpu_score_dict_megabatch(l1_model, todo_d2, device, batch_size=512)
    e_glb.update(e2); h_glb.update(h2)

    s3_in = []
    for key, st in states.items():
        by_src = defaultdict(list)
        for item in raw2_by_k[key]:
            by_src[item[0]].append(item)
        d2_nids = []
        for src_nid in st["kept_d1"][:k_d2_parents]:
            sc2 = []
            for _, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in by_src[src_nid]:
                de2 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if de_min <= de2 <= de_cap_d2:
                    sc2.append((max(float(de2), -0.35), float(de2), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            sc2.sort(key=lambda x: x[0])
            added, m_seen = 0, set()
            for _, de2, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc2:
                if s_ion.mass in m_seen:
                    continue
                dst_nid = _reg(st, s_ion, depth=2)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(s_ion.mass)
                ez_n, seff_n = b2.compute_harmonic_zpe_and_dof(s_neut)
                st["edges"].append({
                    "src": src_nid, "dst": dst_nid, "pidx": p0.PRIM_IDX[ptype],
                    "ts_ring_size": int(ts_ring), "depth": 1,
                    "neut_atoms": int(s_neut.n_atoms_tot), "neut_e_z_harm": ez_n, "neut_s_eff_harm": seff_n,
                    "neut_wl_key": s_neut.wl_key, "opp_ion_key": oik, "opp_neut_key": onk,
                    "rc_src": [int(a) for a in rc_src], "rc_ion": [int(a) for a in rc_ion],
                })
                st["edge_de"].append(de2)
                st["edge_ie"].append(_ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk))
                st["edge_rc"].append(_rc_emb(st["sp_by_nid"][src_nid], s_ion, rc_src, rc_ion))
                if dst_nid not in d2_nids and st["nodes"][dst_nid]["depth"] == 2:
                    d2_nids.append(dst_nid)
                added += 1
                if added >= k_d2_per_parent:
                    break
        st["d2_nids"] = d2_nids
        d2_items = [(nid, st["sp_by_nid"][nid]) for nid in d2_nids[:k_d3_parents]]
        s3_in.append((key, d2_items, 180, st["known_keys"], True))

    # Stage 3: Selective Depth 2 -> 3
    s3_res = _map(s3a._worker_enum_v22, s3_in)
    todo_d3, raw3_by_k = {}, {}
    for key, raw, new_d in s3_res:
        raw3_by_k[key] = raw
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d3:
                todo_d3[wk] = ld
    e3, h3 = b2._gpu_score_dict_megabatch(l1_model, todo_d3, device, batch_size=512)
    e_glb.update(e3); h_glb.update(h3)

    topo_out, etheta_out = {}, {}
    rc_cls_fn = lambda r, p: 0 if p == 1 else (1 if r in (5, 6) else (2 if r == 4 else (3 if r == 3 else 4)))

    for key, st in states.items():
        by_src = defaultdict(list)
        for item in raw3_by_k[key]:
            by_src[item[0]].append(item)
        for src_nid in st["d2_nids"][:k_d3_parents]:
            sc3 = []
            for _, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in by_src[src_nid]:
                de3 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if de_min <= de3 <= de_cap_d2:
                    sc3.append((max(float(de3), -0.35), float(de3), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            sc3.sort(key=lambda x: x[0])
            added, m_seen = 0, set()
            for _, de3, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc3:
                if s_ion.mass in m_seen:
                    continue
                dst_nid = _reg(st, s_ion, depth=3)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(s_ion.mass)
                ez_n, seff_n = b2.compute_harmonic_zpe_and_dof(s_neut)
                st["edges"].append({
                    "src": src_nid, "dst": dst_nid, "pidx": p0.PRIM_IDX[ptype],
                    "ts_ring_size": int(ts_ring), "depth": 2,
                    "neut_atoms": int(s_neut.n_atoms_tot), "neut_e_z_harm": ez_n, "neut_s_eff_harm": seff_n,
                    "neut_wl_key": s_neut.wl_key, "opp_ion_key": oik, "opp_neut_key": onk,
                    "rc_src": [int(a) for a in rc_src], "rc_ion": [int(a) for a in rc_ion],
                })
                st["edge_de"].append(de3)
                st["edge_ie"].append(_ie_diff(s_ion.wl_key, s_neut.wl_key, oik, onk))
                st["edge_rc"].append(_rc_emb(st["sp_by_nid"][src_nid], s_ion, rc_src, rc_ion))
                added += 1
                if added >= k_d3_per_parent:
                    break

        if not st["edges"]:
            continue
        it = st["item"]
        p_topo = b2.parent_topo_vec(it["smi"])
        n_rot_p = float(p_topo[0] * 10.0)
        cnts = Counter((e["src"], e["pidx"], rc_cls_fn(e["ts_ring_size"], e["pidx"])) for e in st["edges"])
        for e in st["edges"]:
            rc_c = rc_cls_fn(e["ts_ring_size"], e["pidx"])
            e["ln_g"] = float(round(math.log(max(1, cnts[(e["src"], e["pidx"], rc_c)])), 4))
            rot_f = 1.5 if rc_c == 0 else (-3.0 if rc_c == 1 else (-2.0 if rc_c == 2 else (-1.5 if rc_c == 3 else -4.0)))
            e["d_nrot"] = float(round((rot_f / 4.0) * (1.0 + 0.15 * min(n_rot_p, 10.0)), 4))

        h_root = h_glb[st["root"].wl_key].astype(np.float32)
        mol_ctx = h_root.mean(axis=0).astype(np.float16)

        topo_out[key] = {
            "id": it["id"], "smi": it["smi"], "split": it.get("split", ""),
            "pair_id": int(it.get("pair_id", -1)), "m0_mass": int(st["root"].mass),
            "obs_f16": it.get("obs_f16", np.zeros(1000, dtype=np.float16)),
            "p_topo": p_topo, "nodes": st["nodes"], "edges": st["edges"],
        }
        etheta_out[key] = {
            "node_e_theta": np.asarray(st["node_e"], dtype=np.float32),
            "edge_de": np.asarray(st["edge_de"], dtype=np.float32),
            "edge_ie_diff": np.asarray(st["edge_ie"], dtype=np.float32),
            "edge_rc_emb": np.stack(st["edge_rc"], axis=0).astype(np.float16),
            "mol_ctx": mol_ctx,
        }
    return topo_out, etheta_out


def build_shards_v22(
    mode: str,
    items: List[dict],
    shard_dir: Path,
    l1_model: torch.nn.Module,
    l1_ckpt_path: Path,
    pool_meta: dict,
    device: torch.device,
    shard_size: int = 2500,
    max_shards: int = 999,
    workers: int = 10,
):
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(items) + shard_size - 1) // shard_size
    n_target = min(n_shards, max_shards)
    t0 = time.time()
    print(f"\n=== [Step 3B v2.2 Builder | mode={mode} | total={len(items):,} | shards={n_target}/{n_shards} (size={shard_size}) | workers={workers}] ===", flush=True)

    mp_ctx = mp.get_context("spawn")
    for si in range(n_target):
        tp = shard_dir / f"shard_{si:03d}_topo.pkl"
        ep = shard_dir / f"shard_{si:03d}_etheta.pkl"
        if tp.exists() and ep.exists():
            print(f"  [Shard {si:03d}/{n_target-1:03d}] Already exists -> skip!", flush=True)
            continue
        sub = items[si * shard_size : (si + 1) * shard_size]
        ts = time.time()
        topo_s, eth_s = {}, {}
        # Fresh worker pool per shard prevents any multi-hour Windows heap fragmentation across 56,414 molecules!
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
            for bs in range(0, len(sub), 200):
                t_b, e_b = build_decoupled_v22_batch(sub[bs : bs + 200], l1_model, device, pool_ex=ex)
                topo_s.update(t_b); eth_s.update(e_b)
        b2.atomic_save_pair(shard_dir, si, topo_s, eth_s)
        sz_mb = (tp.stat().st_size + ep.stat().st_size) / 1e6
        done_sh = si + 1
        rem_sh = n_target - done_sh
        eta_m = ((time.time() - ts) * rem_sh) / 60.0
        print(f"  [Shard {si:03d}/{n_target-1:03d}] Saved {len(topo_s)}/{len(sub)} mols ({sz_mb:.1f} MB) in {time.time()-ts:.1f}s (ETA {mode}: {eta_m:.1f}m)", flush=True)
        del topo_s, eth_s; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest = {
        "schema_version": s3a.SCHEMA_VERSION_V22,
        "mode": mode,
        "pool_hash": pool_meta.get("pool_hash", ""),
        "zero_leak_ik14_excl_size": pool_meta.get("zero_leak_ik14_excl_size", 0),
        "e_theta_ckpt": str(l1_ckpt_path),
        "e_theta_ckpt_hash": b2.file_sha256_short(l1_ckpt_path),
        "shard_size": shard_size,
        "shards_completed": len(list(shard_dir.glob("shard_*_topo.pkl"))),
        "wall_sec": round(time.time() - t0, 1),
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@torch.no_grad()
def run_stage4_tau_and_mcnemar_audit(
    v22_eval_dir: Path,
    v22_ckpt_p: Path,
    a2b_v1_eval_dir: Path,
    a2b_v1_ckpt_p: Path,
    eval_pack_p: Path,
    out_report_p: Path,
    device: torch.device,
):
    print("\n=== [Stage 4: Shared Instrument Temperature Self-Calibration + McNemar Head-to-Head vs Plan A-2b (56/400)] ===", flush=True)
    pack = pickle.load(open(eval_pack_p, "rb"))
    du400 = pack["du400"]

    def _load_du_recs(edir: Path):
        recs_d = {}
        for tf in sorted(edir.glob("shard_*_topo.pkl")):
            rs, _ = d2.load_shard_pair(tf, v3)
            for r in rs:
                if r["_split"] == "du400":
                    recs_d[r["id"]] = r
            gc.collect()
        return recs_d

    recs_v22 = _load_du_recs(v22_eval_dir)
    uids_v22 = sorted(recs_v22.keys())
    u2p_v22 = {u: i for i, u in enumerate(uids_v22)}

    mdl_v22 = a2.StepD3A2PurePhysics320k(loga_prior_w=1e-3).to(device)
    mdl_v22.load_state_dict(torch.load(v22_ckpt_p, map_location=device, weights_only=False))
    mdl_v22.eval()

    taus = [0.75, 0.88, 1.00, 1.12, 1.25]
    preds_tau = {}
    for tau in taus:
        arr = np.zeros((len(uids_v22), 1000), dtype=np.float32)
        for st in range(0, len(uids_v22), 64):
            cu = uids_v22[st : st + 64]
            bt = d2.collate_super_dag_v2([recs_v22[u] for u in cu], device)
            arr[st : st + len(cu)] = st1.forward_super_dag_with_tau(mdl_v22, bt, tau_inst=tau).cpu().numpy()
        preds_tau[tau] = arr
    del recs_v22; gc.collect()

    # Load Plan A-2b baseline predictions for exact paired McNemar test
    recs_v1 = _load_du_recs(a2b_v1_eval_dir)
    uids_v1 = sorted(recs_v1.keys())
    u2p_v1 = {u: i for i, u in enumerate(uids_v1)}
    mdl_v1 = a2.StepD3A2PurePhysics320k(loga_prior_w=1e-3).to(device)
    mdl_v1.load_state_dict(torch.load(a2b_v1_ckpt_p, map_location=device, weights_only=False))
    mdl_v1.eval()
    p_v1 = np.zeros((len(uids_v1), 1000), dtype=np.float32)
    for st in range(0, len(uids_v1), 64):
        cu = uids_v1[st : st + 64]
        bt = d2.collate_super_dag_v2([recs_v1[u] for u in cu], device)
        p_v1[st : st + len(cu)] = mdl_v1.forward_super_dag(bt)[0].cpu().numpy()
    del recs_v1; gc.collect()

    w_a2b, w_v22_t1, w_v22_selfcal = [], [], []
    v22_oracle_tau_top1 = 0

    for q in du400:
        obs = q["obs_f16"].astype(np.float32)
        cands = q["cands"]
        tik = q["truth_ik"]
        iks = [c["ik14"] for c in cands]
        K = len(cands)

        # A-2b baseline
        P1 = np.zeros((K, 1000), dtype=np.float32)
        for ci, c in enumerate(cands):
            if c["uid"] in u2p_v1:
                P1[ci] = p_v1[u2p_v1[c["uid"]]]
        s_a2b = s3.wcos_feat(P1, s3.M_AXIS_NP) @ s3.wcos_feat(obs[None, :], s3.M_AXIS_NP)[0]
        win_a2b = (iks[int(np.argmax(s_a2b))] == tik)

        # v2.2 across taus
        best_fit, best_tau = -1e9, 1.00
        sc_t = {}
        any_tau_win = False
        Fo = s3.wcos_feat(obs[None, :], s3.M_AXIS_NP)[0]
        for tau in taus:
            Pt = np.zeros((K, 1000), dtype=np.float32)
            for ci, c in enumerate(cands):
                if c["uid"] in u2p_v22:
                    Pt[ci] = preds_tau[tau][u2p_v22[c["uid"]]]
            sv = s3.wcos_feat(Pt, s3.M_AXIS_NP) @ Fo
            sc_t[tau] = sv
            t3m = float(np.sort(sv)[-3:].mean())
            if t3m > best_fit:
                best_fit, best_tau = t3m, tau
            if iks[int(np.argmax(sv))] == tik:
                any_tau_win = True

        win_v22 = (iks[int(np.argmax(sc_t[1.00]))] == tik)
        win_sc = (iks[int(np.argmax(sc_t[best_tau]))] == tik)
        if any_tau_win:
            v22_oracle_tau_top1 += 1

        w_a2b.append(win_a2b)
        w_v22_t1.append(win_v22)
        w_v22_selfcal.append(win_sc)

    wa = np.asarray(w_a2b, dtype=bool)
    wb = np.asarray(w_v22_t1, dtype=bool)
    wc = np.asarray(w_v22_selfcal, dtype=bool)
    n01 = int((~wa & wb).sum())  # v2.2 newly won
    n10 = int((wa & ~wb).sum())  # A-2b only
    pv = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0

    rep = {
        "a2b_v1_top1": int(wa.sum()),
        "step3b_v22_tau1_top1": int(wb.sum()),
        "step3b_v22_selfcal_tau_top1": int(wc.sum()),
        "step3b_v22_oracle_shared_tau_ceiling": int(v22_oracle_tau_top1),
        "mcnemar_vs_a2b": {
            "both_win": int((wa & wb).sum()),
            "v22_newly_won": n01,
            "a2b_only_won": n10,
            "net_gain": int(wb.sum()) - int(wa.sum()),
            "p_value": round(pv, 4),
            "union_pure_physics_oracle": int((wa | wb).sum()),
        },
    }
    out_report_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2), flush=True)


def run_smoke_test(l1_ckpt: Path, pool_pkl: Path, device: torch.device):
    """15-second end-to-end verification of `build_decoupled_v22_batch -> load_shard_pair -> StepD3A2PurePhysics320k -> tau_inst`!"""
    print("=== [SMOKE TEST: Verifying 100% End-to-End Schema & Training Step] ===", flush=True)
    ck = torch.load(l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True)
    l1.eval()

    pool = pickle.load(open(pool_pkl, "rb"))
    sample = []
    for r in pool["bench50"][:6]:
        sample.append({"key": f"bench50:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "bench50", "obs_f16": r["obs_f16"]})

    topo_s, eth_s = build_decoupled_v22_batch(sample, l1, device, pool_ex=None)
    assert len(topo_s) == len(eth_s) and len(topo_s) >= 5, "Smoke batch empty!"

    tmp_dir = Path(r"D:\NExtIMS_scale\stepd3_v22_out\_smoke_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    b2.atomic_save_pair(tmp_dir, 999, topo_s, eth_s)
    recs, _ = d2.load_shard_pair(tmp_dir / "shard_999_topo.pkl", v3)
    assert len(recs) == len(topo_s), "load_shard_pair failed!"

    mdl = a2.StepD3A2PurePhysics320k(loga_prior_w=1e-3).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3)
    bt = d2.collate_super_dag_v2(recs, device)
    pr, zr, lp = mdl.forward_super_dag(bt)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)
    loss = (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 1e-3 * zr + lp
    assert torch.isfinite(loss), "Non-finite smoke loss!"
    loss.backward()
    opt.step()

    mdl.eval()
    pr_tau = st1.forward_super_dag_with_tau(mdl, bt, tau_inst=1.12)
    assert torch.isfinite(pr_tau).all(), "Non-finite tau forward!"

    for f in tmp_dir.glob("*"):
        f.unlink()
    tmp_dir.rmdir()
    print(f"  [SMOKE TEST PASSED 100%] Built {len(recs)} mols -> collated -> forward/backward loss={loss.item():.4f} -> tau=1.12 OK!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--l1-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--out-data-dir", type=str, default=r"D:\NExtIMS_scale\stepd3_v22_out")
    ap.add_argument("--train-out-dir", type=str, default=r"D:\NExtIMS_scale\stepd3_a2_out")
    ap.add_argument("--tag", type=str, default="step3b_v22_etheta21_50k")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        run_smoke_test(Path(args.l1_ckpt), Path(args.pool_pkl), device)
        return

    print(f"=== [STEP 3B OVERNIGHT PIPELINE START ({args.tag}) on {device}] ===", flush=True)
    out_root = Path(args.out_data_dir)
    eval_shard_dir = out_root / "eval_shards_v2"
    train_shard_dir = out_root / "train_shards_v2"

    ck = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True)
    l1.eval()

    pool = pickle.load(open(args.pool_pkl, "rb"))
    pool_meta = pool.get("summary", {})

    # ------------------------------------------------------------------
    # STAGE 1: Build Full `eval_shards_v2` (6,414 mols = 3 shards)
    # ------------------------------------------------------------------
    eval_items = []
    for r in pool["val300"]:
        eval_items.append({"key": f"val300:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "val300", "obs_f16": r["obs_f16"]})
    for r in pool["bench50"]:
        eval_items.append({"key": f"bench50:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "bench50", "obs_f16": r["obs_f16"]})
    d8 = pool["ref_d8"]
    eval_items.append({"key": "ref_d8:Ref_d8_THCO", "id": "Ref_d8_THCO", "smi": d8["smi"], "split": "ref_d8", "obs_f16": d8["obs_f16"]})
    epack = pickle.load(open(args.eval_pack, "rb"))
    seen_u = set()
    for r in epack["du400"] + epack["real2"]:
        for c in r["cands"]:
            if c["uid"] not in seen_u:
                seen_u.add(c["uid"])
                eval_items.append({"key": f"du400:{c['uid']}", "id": c["uid"], "smi": c["smi"], "split": "du400", "obs_f16": np.zeros(1000, dtype=np.float16)})
    del epack

    build_shards_v22("eval", eval_items, eval_shard_dir, l1, Path(args.l1_ckpt), pool_meta, device, shard_size=2500, max_shards=3, workers=args.workers)
    del eval_items; gc.collect()

    g1_rep = b2.run_gate1_eval_diagnostics(eval_shard_dir, Path(args.eval_pack), out_root)
    Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\stepd3_3b_v22_gate1_full_eval_report.json").write_text(json.dumps(g1_rep, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # STAGE 2: Build Full `train_shards_v2` (50,000 mols = 20 shards)
    # ------------------------------------------------------------------
    train_items = []
    for r in pool["train"]:
        train_items.append({
            "key": f"train:{r['id']}", "id": r["id"], "smi": r["smi"],
            "split": "train", "pair_id": int(r.get("pair_id", -1)), "obs_f16": r["obs_f16"],
        })
    del pool; gc.collect()

    build_shards_v22("train", train_items, train_shard_dir, l1, Path(args.l1_ckpt), pool_meta, device, shard_size=2500, max_shards=args.max_train_shards, workers=args.workers)
    del train_items, l1; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 3: Launch Clean Subprocess of `local_stepd3_a2_pure_physics_320k.py` (100% Plan A-2b Identical Recipe!)
    # ------------------------------------------------------------------
    print(f"\n=== [Stage 3: Launching 50k Pure-Physics Plan A-2b Training on {out_root}] ===", flush=True)
    cmd = [
        sys.executable, "-u", str(ROOT / "local_stepd3_a2_pure_physics_320k.py"),
        "--data-dir", str(out_root),
        "--eval-pack", str(args.eval_pack),
        "--out-dir", str(args.train_out_dir),
        "--max-train-shards", str(args.max_train_shards),
        "--epochs", "24",
        "--micro-batch", "32",
        "--accum-steps", "2",
        "--pairs-per-micro", "4",
        "--iso-weight", "0.35",
        "--lr", "1e-2",
        "--loga-prior-w", "1e-3",
        "--seed", "42",
        "--tag", args.tag,
        "--resume",
    ]
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError(f"Stage 3 training exited with non-zero code {rc}")

    # ------------------------------------------------------------------
    # STAGE 4: Shared Instrument Temperature (`tau_inst`) + McNemar vs Plan A-2b
    # ------------------------------------------------------------------
    v22_ckpt = Path(args.train_out_dir) / f"StepD3_A2_{args.tag}_best.pt"
    a2b_eval_dir = Path(r"D:\NExtIMS_scale\stepd2_v2_out\eval_shards_v2")
    a2b_ckpt = Path(args.train_out_dir) / "StepD3_A2_a2b_270k_depthshift_loga1e3_50k_best.pt"
    comp_rep_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"stepd3_3b_{args.tag}_mcnemar_tau_report.json"
    run_stage4_tau_and_mcnemar_audit(eval_shard_dir, v22_ckpt, a2b_eval_dir, a2b_ckpt, Path(args.eval_pack), comp_rep_p, device)

    print(f"\n=== [ALL 4 STAGES OF STEP 3B OVERNIGHT PIPELINE COMPLETED IN {(time.time()-t_all)/3600.0:.2f} HOURS!] ===", flush=True)


if __name__ == "__main__":
    main()
