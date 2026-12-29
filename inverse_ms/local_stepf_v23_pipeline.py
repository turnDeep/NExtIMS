r"""
Step F Phase 2A / 2B: Unattended End-to-End Pure-Physics Pipeline (`v2.3` DAG × `E_theta v2.1` × `CleanPurePhysicsQET ~120k`):
  Runs 100% locally on GTX 1650 Ti (4 GB VRAM, pure FP32, 0 Colab CU) with atomic `--resume` at EVERY shard and EVERY epoch!
  NEVER touches `D:\NExtIMS_scale\stepd3_v22_out` or `stepd2_v2_out` (all outputs go to `D:\NExtIMS_scale\stepf_v23_out`).

  Zero-Test-Chasing & Strict Pure-Physics Guarantee:
    - Uses `v2.3` universal physical primitives (`-H•` with exact SAE `E_bind=0.0, neut_s_eff_harm=0.0 -> dof_frac=1.0`,
      heteroaromatic 2-bond cleavage with valence-safe de-aromatization, phenoxy/aryl-carbonyl `-CO` (`adj=2`),
      and `loose/tight` 2-channel parallel retention)
    - Keeps exact `v2.2` parent counts (`k_d1=56, k_d2_parents=22, k_d2_per_parent=10, k_d3_parents=14, k_d3_per_parent=8`)
      with `_distinct_mass_first` symmetry and `max_nodes=280` (ZERO benchmark-chasing hyperparameter tweaks!)
    - Trains `CleanPurePhysicsQET` (~120k params: ZERO `de` in MLP, structural `log_a(simple_1b) > log_a(tight)`,
      bounded `ts_ent` `±1.2` dec with `z_reg=5e-3`, strictly local Depth-0 MLP `±0.8 eV`, exact conditional TOF `1-1/x+1/(e^x-1)`).

  Usage:
    - Smoke test (~15s): python -u inverse_ms/local_stepf_v23_pipeline.py --smoke-test
    - Phase 2A (50k = 20 shards, ~11-12h overnight):
        python -u inverse_ms/local_stepf_v23_pipeline.py --max-train-shards 20 --tag v23_clean_50k --resume
    - Phase 2B (100k = 40 shards, reuses shards 0..19 automatically!):
        python -u inverse_ms/local_stepf_v23_pipeline.py --max-train-shards 40 --tag v23_clean_100k --resume
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import pickle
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
import colab_zerobuild_layer1_species_thermonet as zb
import colab_productgraph_cascade_v3 as v3
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2
import local_stepd3_3a_v22_gate1_bench as s3a
import local_stepf_v23_gate1_bench as v23
import local_stepf_clean_pure_qet as cq

SCHEMA_V23_CLEAN = "v2.3_CleanPurePhysics_LooseTight2Ch_Hloss_HetArom_CO"


def _neut_zpe_dof(s_neut: p0.LightSpecies) -> Tuple[float, float]:
    """Exact harmonic ZPE & vibrational DOF: monatomic neutral (H•) has strictly 0 vibrational modes!"""
    if int(s_neut.n_atoms_tot) <= 1:
        return 0.0, 0.0
    return b2.compute_harmonic_zpe_and_dof(s_neut)


def build_decoupled_v23_batch(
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
    max_nodes: int = 280,
) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """Full Decoupled Layer A (`_topo.pkl`) + Layer B (`_etheta.pkl`) Builder for `v2.3`."""
    _map = (lambda fn, it: list(pool_ex.map(fn, it, chunksize=4))) if pool_ex is not None else (lambda fn, it: [fn(x) for x in it])

    # Stage 0: Depth-0 root + H-shift + X-C / C-C ring-openings + RO->H-shift cascade
    s0_res = _map(s3a._worker_d0_v22, [(m["key"], m["smi"], True) for m in mol_items])
    e_glb = {v23.H_RADICAL_KEY: v23.H_RADICAL_EBIND_EV}
    h_glb = {}
    todo_d0 = {}
    states = {}
    item_by_k = {m["key"]: m for m in mol_items}

    for key, root, isos, sc_d in s0_res:
        if root is None:
            continue
        states[key] = {
            "item": item_by_k[key], "root": root, "isos": isos,
            "known_keys": set(sc_d.keys()) | {v23.H_RADICAL_KEY},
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
        if nk == v23.H_RADICAL_KEY:
            # IE(H•) = 13.60 eV >> IE(organic radical ~6-9 eV) -> organic cation overwhelmingly favored!
            return 4.5
        if oik and onk and (oik in e_glb) and (onk in e_glb):
            return float((e_glb[oik] + e_glb[onk]) - (e_glb[ik] + e_glb[nk]))
        return 2.0

    def _rc_emb(sp_src, sp_ion, rc_src, rc_ion) -> np.ndarray:
        hs = p0._pool_rc_2hop(h_glb[sp_src.wl_key].astype(np.float32), sp_src.adj, rc_src)
        hi = p0._pool_rc_2hop(h_glb[sp_ion.wl_key].astype(np.float32), sp_ion.adj, rc_ion)
        return np.concatenate([hs, hi], axis=0).astype(np.float16)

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
        s1_in.append((key, d0_items, 380, st["known_keys"]))

    # Stage 1: Depth 0 -> 1 (`v2.3` enumerator)
    s1_res = _map(v23._worker_enum_v23, s1_in)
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
                mk = (s_ion.mass, 0 if ptype == "simple_1b" else 1)
                if mk in seen_m_src[src_nid]:
                    continue
                if new_mass_only and (s_ion.mass in seen_m_global):
                    continue
                dst_nid = _reg(st, s_ion, depth=1)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); seen_m_src[src_nid].add(mk); seen_m_global.add(s_ion.mass)
                ez_n, seff_n = _neut_zpe_dof(s_neut)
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

        _consume_sc1(sc1_tier1, min(18, k_d1_nodes), new_mass_only=True)
        _consume_sc1(sc1_all, q_main, new_mass_only=False)
        _consume_sc1(sc1_ro_xc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume_sc1(sc1_ro_cc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume_sc1(sc1_all, k_d1_nodes, new_mass_only=False)
        st["kept_d1"] = kept_d1
        d1_sel = v23._distinct_mass_first(kept_d1, st["nodes"], k_d2_parents)
        st["d1_sel"] = d1_sel
        d1_items = [(nid, st["sp_by_nid"][nid]) for nid in d1_sel]
        s2_in.append((key, d1_items, 250, st["known_keys"]))

    # Stage 2: Depth 1 -> 2
    s2_res = _map(v23._worker_enum_v23, s2_in)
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
        for src_nid in st["d1_sel"]:
            sc2 = []
            for _, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in by_src[src_nid]:
                de2 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if de_min <= de2 <= de_cap_d2:
                    sc2.append((max(float(de2), -0.35), float(de2), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            sc2.sort(key=lambda x: x[0])
            added_e, m_seen, u_masses = 0, set(), set()
            for _, de2, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc2:
                mk = (s_ion.mass, 0 if ptype == "simple_1b" else 1)
                if mk in m_seen:
                    continue
                if s_ion.mass not in u_masses and len(u_masses) >= k_d2_per_parent:
                    continue
                dst_nid = _reg(st, s_ion, depth=2)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(mk); u_masses.add(s_ion.mass)
                ez_n, seff_n = _neut_zpe_dof(s_neut)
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
                added_e += 1
                if added_e >= k_d2_per_parent + 3:
                    break
        st["d2_nids"] = d2_nids
        d2_sel = v23._distinct_mass_first(d2_nids, st["nodes"], k_d3_parents)
        st["d2_sel"] = d2_sel
        d2_items = [(nid, st["sp_by_nid"][nid]) for nid in d2_sel]
        s3_in.append((key, d2_items, 180, st["known_keys"]))

    # Stage 3: Selective Depth 2 -> 3
    s3_res = _map(v23._worker_enum_v23, s3_in)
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
        for src_nid in st["d2_sel"]:
            sc3 = []
            for _, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in by_src[src_nid]:
                de3 = e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]
                if de_min <= de3 <= de_cap_d2:
                    sc3.append((max(float(de3), -0.35), float(de3), ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk))
            sc3.sort(key=lambda x: x[0])
            added_e, m_seen, u_masses = 0, set(), set()
            for _, de3, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk in sc3:
                mk = (s_ion.mass, 0 if ptype == "simple_1b" else 1)
                if mk in m_seen:
                    continue
                if s_ion.mass not in u_masses and len(u_masses) >= k_d3_per_parent:
                    continue
                dst_nid = _reg(st, s_ion, depth=3)
                if dst_nid < 0 or dst_nid == src_nid:
                    continue
                ek = (src_nid, dst_nid, ptype)
                if ek in st["seen_e"]:
                    continue
                st["seen_e"].add(ek); m_seen.add(mk); u_masses.add(s_ion.mass)
                ez_n, seff_n = _neut_zpe_dof(s_neut)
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
                added_e += 1
                if added_e >= k_d3_per_parent + 2:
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


def build_shards_v23(
    mode: str,
    items: List[dict],
    shard_dir: Path,
    l1_model: torch.nn.Module,
    device: torch.device,
    shard_size: int = 2500,
    max_shards: int = 20,
    workers: int = 10,
    sub_batch: int = 160,
):
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_total = len(items)
    n_shards = min(max_shards, (n_total + shard_size - 1) // shard_size)
    t_all = time.time()
    print(f"\n=== [Step F v2.3 Decoupled Builder | mode={mode} | total={n_total:,} | shards={n_shards} (size={shard_size}) | workers={workers}] ===", flush=True)

    mp_ctx = mp.get_context("spawn")
    for si in range(n_shards):
        tf = shard_dir / f"shard_{si:03d}_topo.pkl"
        ef = shard_dir / f"shard_{si:03d}_etheta.pkl"
        if tf.exists() and ef.exists() and tf.stat().st_size > 1000 and ef.stat().st_size > 1000:
            print(f"  [{mode} Shard {si:03d}/{n_shards-1:03d}] Already exists -> skip!", flush=True)
            continue

        ts = time.time()
        chunk = items[si * shard_size : (si + 1) * shard_size]
        sh_topo, sh_et = {}, {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
            for st in range(0, len(chunk), sub_batch):
                tp, ep = build_decoupled_v23_batch(chunk[st : st + sub_batch], l1_model, device, pool_ex=ex)
                sh_topo.update(tp); sh_et.update(ep)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        tf_tmp = shard_dir / f"shard_{si:03d}_topo.pkl.tmp"
        ef_tmp = shard_dir / f"shard_{si:03d}_etheta.pkl.tmp"
        with open(tf_tmp, "wb") as f:
            pickle.dump(sh_topo, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(ef_tmp, "wb") as f:
            pickle.dump(sh_et, f, protocol=pickle.HIGHEST_PROTOCOL)
        tf_tmp.replace(tf)
        ef_tmp.replace(ef)
        sz_mb = (tf.stat().st_size + ef.stat().st_size) / 1e6
        print(f"  [{mode} Shard {si:03d}/{n_shards-1:03d}] Saved {len(sh_topo)}/{len(chunk)} mols ({sz_mb:.1f} MB) in {time.time()-ts:.1f}s (total {(time.time()-t_all)/60:.1f}m)", flush=True)
        del sh_topo, sh_et; gc.collect()

    manifest = {
        "schema_version": SCHEMA_V23_CLEAN,
        "mode": mode,
        "n_shards_built": n_shards,
        "l1_anchor": "universal_species_thermonet_v21_2d_dim224.pt",
        "k_d1_nodes": 56, "k_d2_parents": 22, "k_d2_per_parent": 10,
        "k_d3_parents": 14, "k_d3_per_parent": 8, "max_nodes": 280,
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_e2e_smoke_test(l1_ckpt: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== [STEP F PHASE 2 END-TO-END SMOKE TEST: v2.3 Decoupled Builder -> CleanPurePhysicsQET] ===", flush=True)
    ck = torch.load(l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True); l1.eval()

    obs_dummy = np.zeros(1000, dtype=np.float16); obs_dummy[100] = 1.0
    items = [
        {"key": "m0", "id": "Chalcone", "smi": "O=C(C=Cc1ccccc1)c1ccc(OC)cc1", "split": "smoke", "pair_id": -1, "obs_f16": obs_dummy},
        {"key": "m1", "id": "Flavone", "smi": "O=c1cc(-c2ccccc2)oc2ccccc12", "split": "smoke", "pair_id": -1, "obs_f16": obs_dummy},
        {"key": "m2", "id": "MethoxyCarb", "smi": "COc1ccc2c(c1)[nH]c1ccccc21", "split": "smoke", "pair_id": -1, "obs_f16": obs_dummy},
        {"key": "m3", "id": "Oxadiazole", "smi": "c1ccc(-c2nnc(-c3ccccc3)o2)cc1", "split": "smoke", "pair_id": -1, "obs_f16": obs_dummy},
        {"key": "m4", "id": "Pteridine", "smi": "c1cnc2nccnc2n1", "split": "smoke", "pair_id": -1, "obs_f16": obs_dummy},
        {"key": "m5", "id": "Thiadiazole", "smi": "Cc1nnc(C)s1", "split": "smoke", "pair_id": -1, "obs_f16": obs_dummy},
    ]
    tp, ep = build_decoupled_v23_batch(items, l1, device, pool_ex=None)
    recs = [cq.prepare_cpu_record_clean(tp[k], ep[k], v3) for k in tp]
    # Verify exact H• dof_frac == 1.0!
    h_dofs = []
    for k in tp:
        r = cq.prepare_cpu_record_clean(tp[k], ep[k], v3)
        for d_lv, eb in enumerate(r["edges_by_depth"]):
            if eb is None: continue
            raw_es = [e for e in tp[k]["edges"] if int(e["depth"]) == d_lv]
            for i, e in enumerate(raw_es):
                if int(e["neut_atoms"]) == 1:
                    h_dofs.append(float(eb["dof_frac"][i]))
    assert len(h_dofs) > 0 and all(abs(d - 1.0) < 1e-6 for d in h_dofs), f"H• dof_frac mismatch: {h_dofs[:5]}"

    mdl = cq.CleanPurePhysicsQET(n_grid=32, rc_dim=448, loga_prior_w=1e-3).to(device)
    bt = cq.collate_super_dag_clean(recs, device)
    pr, zr, lp, d1e, d1tau = mdl.forward_super_dag(bt, return_d1_diag=True)
    loss = pr.mean() + 5e-3 * zr + lp
    assert torch.isfinite(loss), "Non-finite E2E loss!"
    loss.backward()
    print(f"  [E2E SMOKE PASSED 100%] built={len(recs)}/6 | H• edges={len(h_dofs)} (all dof_frac=1.000000!) | params={sum(p.numel() for p in mdl.parameters()):,} | d1_tau={d1tau:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepf_pool_100351mols.pkl")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--l1-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v21_2d_dim224.pt")
    ap.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out")
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", type=str, default="v23_clean_50k")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_e2e_smoke_test(args.l1_ckpt)
        return

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== [STEP F PHASE 2 PIPELINE ({args.tag}, train_shards={args.max_train_shards}) on {device}] ===", flush=True)
    ck = torch.load(args.l1_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True)
    l1.eval()

    pool = pickle.load(open(args.pool_pkl, "rb"))
    epack = pickle.load(open(args.eval_pack, "rb"))

    # Stage 1: Build Eval Shards (`val300` + `bench50` + `ref_d8` + `du400` 6,060 cands = 6,414 mols)
    eval_items = []
    for r in pool["val300"]:
        eval_items.append({"key": f"va:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "val300", "pair_id": -1, "obs_f16": r["obs_f16"]})
    for r in pool["bench50"]:
        eval_items.append({"key": f"be:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "bench50", "pair_id": -1, "obs_f16": r["obs_f16"]})
    rd8 = pool["ref_d8"]
    eval_items.append({"key": f"d8:{rd8['id']}", "id": rd8["id"], "smi": rd8["smi"], "split": "ref_d8", "pair_id": -1, "obs_f16": rd8["obs_f16"]})
    seen_du = set()
    for q in epack["du400"] + epack["real2"]:
        for c in q["cands"]:
            if c["uid"] not in seen_du:
                seen_du.add(c["uid"])
                eval_items.append({"key": f"du:{c['uid']}", "id": c["uid"], "smi": c["smi"], "split": "du400", "pair_id": -1, "obs_f16": np.zeros(1000, dtype=np.float16)})

    build_shards_v23("eval", eval_items, out_dir / "eval_shards_v2", l1, device, shard_size=2500, max_shards=10, workers=args.workers)

    # Stage 2: Build Train Shards (`0..max_train_shards-1`)
    train_items = [
        {"key": f"tr:{r['id']}", "id": r["id"], "smi": r["smi"], "split": "train", "pair_id": int(r.get("pair_id", -1)), "obs_f16": r["obs_f16"]}
        for r in pool["train"]
    ]
    build_shards_v23("train", train_items, out_dir / "train_shards_v2", l1, device, shard_size=2500, max_shards=args.max_train_shards, workers=args.workers)

    del l1, pool, epack, eval_items, train_items; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 3: Train & Evaluate CleanPurePhysicsQET (~120k params)
    cq.train_and_eval_clean_qet(
        data_dir=out_dir,
        eval_pack_path=Path(args.eval_pack),
        out_dir=out_dir / "models",
        tag=args.tag,
        max_train_shards=args.max_train_shards,
        epochs=args.epochs,
        resume=args.resume,
    )
    print(f"\n=== [ALL STAGES COMPLETE ({args.tag}) in {(time.time()-t0)/3600:.2f} hr] ===", flush=True)


if __name__ == "__main__":
    main()
