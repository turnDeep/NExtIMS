r"""
Pure-Physics Truth Roadmap — Stage 4C (`local_truth_stage4_03_quantum_ts_qet_pipeline.py`):
  Integrates the Frozen Quantum Thermodynamic & Transition-State Anchor `UniversalThermoTSNet` (`E_theta^v3 + E_phi‡`)
  into:
    1. `--verify-v31-gate1` (~18 min): Same-Denominator 2,268-Molecule `DAG v3.1` Gate-1 Verification:
       - Resolves the Stage 3 Gate-1 anti-dilution discovery from first principles:
         * Primary beam pruning & ranking uses TRUE QUANTUM TS ACTIVATION BARRIER
           `E_a‡ = dE_cleave / 2 + sqrt((dE_cleave / 2)^2 + (E_phi‡)^2)` (never conflates post-cleavage relaxation
           with primary bond-scission TS!).
         * In-flight daughter cation valence relaxation (`s_ion_raw -> s_ion_relaxed`, e.g. `benzyl 91 -> tropylium 91 -> 65 -> 39`,
           `1° -> 2°/3°` Wagner-Meerwein, anchimeric 5/6-ring oxocarbenium) occurs ONLY on formed `d1_sel / d2_sel`
           daughter ions prior to secondary fragmentation (`40x` faster & zero primary decoy dilution!).
    2. `--swap-shards` (~16 min) + `--train-50k` (~60 min):
       - Non-destructively swaps Layer B (`_etheta.pkl`) of all 50k `v2.3` train + eval shards into
         `D:\NExtIMS_scale\truth_stage4_out\v23_thermots_shards` with `(E_theta^v3, E_phi‡, exact_small_neut)`.
       - Trains & evaluates `Truth12QuantumTSRRKMQET` (Darwin-Fowler Quantum RRKM + Local-IVR + Truhlar Rotors
         anchored directly to frozen quantum TS barriers `E_phi‡`), including:
           * Epoch-0 Zero-Shot Pure Quantum TS Barrier Audit (0 spectrum training on `E_a`!)
           * Full 24-Epoch 50k Training + Zero-Residual (`delta_eint = 0`) X-Ray Ablation
           * Head-to-Head McNemar vs `Step F R2 (66/400)`, `PhysV2.2 (57/400)`, and `Truth1.1 (57/400)`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest

import colab_zerobuild_layer1_species_thermonet as zb
import colab_productgraph_cascade_v3 as v3
import colab_stepd2_train_standalone_qet as d2
import stepc3_diag_and_ab as s3
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2
import local_planb_03_swap_layerb_gpu as pb3
import local_stepd3_3a_v22_gate1_bench as s3a
import local_stepf_v23_gate1_bench as v23
import local_stepf_clean_pure_qet as cq
import local_stepf_phys_v2_qet as pv2
import local_truth_stage1_quantum_rrkm as t1
import local_truth_stage3_v30_gate1_bench as s30
import local_truth_stage4_01_ts_scan_aimnet2 as s41
import local_truth_stage4_02_train_thermotsnet as s42

SCHEMA_VERSION_V31 = "v3.1_QuantumTSPruned_InFlightDaughterRelax_3D_INC"


def load_thermotsnet(ckpt_path: str, device: torch.device) -> Tuple[zb.UniversalSpeciesThermoNet, s42.QuantumTSBarrierNet, Dict[str, float]]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=224, n_layers=6, dropout=0.12).to(device)
    l1.load_state_dict(ck["thermo_state_dict"], strict=True)
    l1.eval()
    for p in l1.parameters():
        p.requires_grad_(False)

    ts_net = s42.QuantumTSBarrierNet(rc_dim=448, phys_dim=24, dropout=0.18).to(device)
    ts_net.load_state_dict(ck["ts_state_dict"], strict=True)
    ts_net.eval()
    for p in ts_net.parameters():
        p.requires_grad_(False)

    exact_small = {str(k): float(v) for k, v in ck.get("exact_small_neut", {}).items()}
    exact_small[v23.H_RADICAL_KEY] = float(v23.H_RADICAL_EBIND_EV)
    return l1, ts_net, exact_small


# ======================================================================================
# PART 1: `DAG v3.1` QUANTUM-TS-PRUNED + IN-FLIGHT DAUGHTER RELAXATION GATE-1 VERIFIER
# ======================================================================================

def _close_concerted_carbene_cation(s_ion: p0.LightSpecies) -> p0.LightSpecies:
    """
    When concerted 2-bond ring extrusion (`7->5 + C2H2`, `5->3 + C2H2`) slices an even-electron cation (`uhf == 0`)
    leaving a divalent carbene-cation endpoint (`deficit >= 1.99`) and a trivalent endpoint (`deficit >= 0.99`)
    at distance `2 <= dm <= 5`, close the contracted `(r-2)` ring bond concertedly (zero open-carbene +6 eV artifact!).
    """
    V = len(s_ion.z)
    if V < 3 or s_ion.chrg != 1 or s_ion.uhf != 0:
        return s_ion
    bo = p0._bo_sum(s_ion.adj)
    opens = []
    has_divalent = False
    for i in range(V):
        if s_ion.arom[i]:
            continue
        sv = float(p0.Z_STD_VAL.get(int(s_ion.z[i]), 4))
        df = sv - (float(bo[i]) + float(s_ion.h[i]))
        if df >= 0.99:
            opens.append((i, df))
            if df >= 1.99:
                has_divalent = True
    if not has_divalent or len(opens) < 2:
        return s_ion
    dm = p0._all_pairs_dist(s_ion.adj, max_d=6)
    for ia in range(len(opens)):
        u, du = opens[ia]
        for ib in range(ia + 1, len(opens)):
            v, dv = opens[ib]
            if max(du, dv) >= 1.99 and 2 <= int(dm[u, v]) <= 5 and s_ion.adj[u, v] == 0:
                am = s_ion.adj.copy()
                am[u, v] = am[v, u] = 1
                cand = p0.LightSpecies(s_ion.z, am, s_ion.h, s_ion.arom, chrg=1)
                if p0._is_valid_species(cand, is_ion=True):
                    return cand
    return s_ion


def _worker_enum_v31_fast(args):
    """Fast primitive worker WITHOUT pre-pruning relaxation bloat (`relax` runs ONLY on kept `d1_sel/d2_sel` parents!)."""
    key, nid_sp_geom_list, max_edges, known_keys, enable_inc = args
    raw = []
    new_dicts = {}
    agg_st = {"rigid_3d_blocked": 0, "long_3d_unlocked": 0, "inc_cands": 0}

    def _ensure(sx: p0.LightSpecies):
        if sx.wl_key == v23.H_RADICAL_KEY:
            return
        if sx.wl_key not in known_keys and sx.wl_key not in new_dicts:
            new_dicts[sx.wl_key] = sx.to_l1_dict()

    for nid, sp, geom3d in nid_sp_geom_list:
        prims, st = s30.enumerate_primitives_v30(sp, geom3d=geom3d, max_edges=max_edges)
        for ks, vs in st.items():
            agg_st[ks] += vs
        for ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, oik, onk, cut_id, is_inc in prims:
            if is_inc and not enable_inc:
                continue
            if ptype in ("ring_2b", "ring_2b_H"):
                s_ion = _close_concerted_carbene_cation(s_ion)
            _ensure(s_ion)
            _ensure(s_neut)
            pidx = p0.PRIM_IDX[ptype]
            don_i = rc_src[2] if (len(rc_src) >= 3 and pidx in (2, 3, 5, 6)) else -1
            acc_i = rc_src[3] if (len(rc_src) >= 4 and pidx == 3) else (rc_src[0] if pidx == 6 else (rc_src[1] if len(rc_src) >= 2 and pidx == 2 else -1))
            ftsqm = s41.compute_ts_edge_phys_features(sp, s_ion, pidx, ts_ring, int(is_inc), 0, 0, don_i, acc_i, rc_src, geom3d)
            raw.append((nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, cut_id, is_inc, ftsqm))
    return key, raw, new_dicts, agg_st


def _worker_relax_selected_parents(args):
    """In-flight valence relaxation (`91->tropylium->65->39`, `1°->2°/3°`, `anchimeric_56`) ONLY on kept `d1_sel/d2_sel` ions!"""
    key, nid_sp_list, known_keys = args
    cands_by_nid = {}
    new_dicts = {}
    for nid, sp in nid_sp_list:
        rcands = s30.relax_fragment_cation_candidates_v30(sp, [0], max_cands=5)
        cands_by_nid[nid] = rcands
        for _, csp, _ in rcands:
            if csp.wl_key not in known_keys and csp.wl_key not in new_dicts:
                new_dicts[csp.wl_key] = csp.to_l1_dict()
    return key, cands_by_nid, new_dicts


@torch.no_grad()
def build_v31_masses_batch(
    mol_items: List[dict],
    l1_model: zb.UniversalSpeciesThermoNet,
    ts_net: s42.QuantumTSBarrierNet,
    exact_small_neut: Dict[str, float],
    device: torch.device,
    pool_ex: Optional[ProcessPoolExecutor] = None,
    de_min: float = -1.80,
    ea_cap_d1: float = 5.8,
    ea_cap_d2: float = 5.2,
    k_d1_nodes: int = 56,
    k_d2_parents: int = 22,
    k_d2_per_parent: int = 10,
    k_d3_parents: int = 14,
    k_d3_per_parent: int = 8,
    max_nodes: int = 280,
) -> Tuple[Dict[str, dict], dict]:
    """
    Build `DAG v3.1`:
      - Primary & secondary cleavage beam pruning ranks edges by TRUE QUANTUM TS BARRIER
        `E_a‡ = dE_cleave / 2 + sqrt((dE_cleave / 2)^2 + (E_phi‡)^2)`!
      - Selected `d1_sel (22)` and `d2_sel (14)` daughter ions relax in flight (`s_ion_raw -> s_ion_relaxed` if `dE <= -0.10 eV`)
        BEFORE their outgoing secondary/tertiary cleavages are enumerated!
    """
    _map = (lambda fn, it: list(pool_ex.map(fn, it, chunksize=4))) if pool_ex is not None else (lambda fn, it: [fn(x) for x in it])
    telem = Counter()

    s0_res = _map(s30._worker_d0_v30, [(m["key"], m["smi"], True) for m in mol_items])
    e_glb: Dict[str, float] = dict(exact_small_neut)
    h_glb: Dict[str, np.ndarray] = {}
    todo_d0 = {}
    states = {}
    item_by_k = {m["key"]: m for m in mol_items}

    for key, root, isos, sc_d, geom3d, st0 in s0_res:
        if root is None:
            continue
        telem["d0_rigid_blocked"] += st0["d0_rigid_blocked"]
        telem["d0_3d_unlocked"] += st0["d0_3d_unlocked"]
        states[key] = {
            "item": item_by_k[key], "root": root, "isos": isos, "geom3d": geom3d,
            "known_keys": set(sc_d.keys()) | set(exact_small_neut.keys()),
            "nodes": [], "sp_by_nid": {}, "key_to_nid": {}, "node_e": [],
            "edges": [], "seen_e": set(),
        }
        for wk, ld in sc_d.items():
            if wk not in e_glb and wk not in todo_d0:
                todo_d0[wk] = ld

    e0, h0 = b2._gpu_score_dict_megabatch(l1_model, todo_d0, device, batch_size=512)
    e_glb.update(e0); e_glb.update(exact_small_neut); h_glb.update(h0)

    def _reg(st: dict, sp: p0.LightSpecies, depth: int, d0_subt: int = 0) -> int:
        if sp.wl_key in st["key_to_nid"]:
            return st["key_to_nid"][sp.wl_key]
        if len(st["nodes"]) >= max_nodes:
            return -1
        nid = len(st["nodes"])
        st["nodes"].append({"wl_key": sp.wl_key, "mass": int(sp.mass), "depth": int(depth), "d0_subtype": int(d0_subt)})
        st["node_e"].append(float(e_glb[sp.wl_key]))
        st["sp_by_nid"][nid] = sp
        st["key_to_nid"][sp.wl_key] = nid
        return nid

    def _predict_ea_batch(raw_by_k: Dict[str, list]) -> Dict[str, np.ndarray]:
        """Batch-evaluate `QuantumTSBarrierNet` `E_phi‡` across all candidate edges in the 200-mol chunk on GPU!"""
        f_all, rc_all, de_all, slices_k = [], [], [], {}
        cur = 0
        for k, rlist in raw_by_k.items():
            st = states[k]
            if not rlist:
                slices_k[k] = (0, 0)
                continue
            for src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, cut_id, is_inc, ftsqm in rlist:
                sp_s = st["sp_by_nid"][src_nid]
                hs = p0._pool_rc_2hop(h_glb[sp_s.wl_key].astype(np.float32), sp_s.adj, rc_src)
                hi = p0._pool_rc_2hop(h_glb[s_ion.wl_key].astype(np.float32), s_ion.adj, rc_ion)
                rc_all.append(np.concatenate([hs, hi], axis=0).astype(np.float16))
                f_all.append(ftsqm)
                de_all.append(float(e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid]))
            slices_k[k] = (cur, cur + len(rlist))
            cur += len(rlist)

        if not f_all:
            return {k: np.zeros((0,), dtype=np.float32) for k in raw_by_k}
        f_np = np.stack(f_all, axis=0)
        rc_np = np.stack(rc_all, axis=0)
        de_np = np.asarray(de_all, dtype=np.float32)
        eint_parts = []
        for idx0 in range(0, len(f_np), 2048):
            ft = torch.from_numpy(f_np[idx0 : idx0 + 2048]).to(device)
            rt = torch.from_numpy(rc_np[idx0 : idx0 + 2048]).to(device)
            eint_parts.append(ts_net(ft, rt).cpu().numpy())
        eint_np = np.concatenate(eint_parts)
        ea_np = 0.5 * de_np + np.sqrt((0.5 * de_np) ** 2 + eint_np ** 2)
        return {k: ea_np[a:b] for k, (a, b) in slices_k.items()}

    # Stage 0 -> 1
    s1_in = []
    for key, st in states.items():
        root = st["root"]
        _reg(st, root, depth=0, d0_subt=0)
        e_root = e_glb[root.wl_key]
        scored = [(e_glb[iso.wl_key] - e_root, iso, subt, rsz) for iso, subt, rsz in st["isos"]]
        chosen = b2.select_symmetric_d0_isomers(scored, max_non_root=4)
        d0_nids = [0]
        for _, iso, subt, _ in chosen:
            nid = _reg(st, iso, depth=0, d0_subt=subt)
            if nid >= 0:
                d0_nids.append(nid)
        d0_items = [(nid, st["sp_by_nid"][nid], st["geom3d"] if nid == 0 else None) for nid in d0_nids]
        s1_in.append((key, d0_items, 390, st["known_keys"], True))

    s1_res = _map(_worker_enum_v31_fast, s1_in)
    todo_d1, raw1_by_k = {}, {}
    for key, raw, new_d, st1 in s1_res:
        raw1_by_k[key] = raw
        for ks, vs in st1.items():
            telem[ks] += vs
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d1:
                todo_d1[wk] = ld
    e1, h1 = b2._gpu_score_dict_megabatch(l1_model, todo_d1, device, batch_size=512)
    e_glb.update(e1); e_glb.update(exact_small_neut); h_glb.update(h1)

    ea1_by_k = _predict_ea_batch(raw1_by_k)

    rel1_in = []
    for key, st in states.items():
        rlist = raw1_by_k[key]
        ea_vec = ea1_by_k[key]
        # McAdoo weak-bond asymptote (`de_1b <= 2.60 eV`)
        asym1 = {}
        for idx_e, (src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, cut_id, is_inc, _) in enumerate(rlist):
            if ptype == "simple_1b" and cut_id is not None:
                de1b = float(e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid])
                ak = (src_nid, cut_id)
                if ak not in asym1 or de1b < asym1[ak]:
                    asym1[ak] = de1b

        sc1_all, sc1_tier1, sc1_ro_xc, sc1_ro_cc = [], [], [], []
        for idx_e, (src_nid, ptype, s_ion, s_neut, rc_src, rc_ion, ts_ring, cut_id, is_inc, _) in enumerate(rlist):
            de = float(e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid])
            ea_qm = float(ea_vec[idx_e])
            if is_inc:
                ak = (src_nid, cut_id)
                if ak not in asym1 or asym1[ak] > 2.60 or de > asym1[ak] - 0.30:
                    telem["inc_rejected_mcadoo"] += 1
                    continue
                telem["inc_admitted_mcadoo"] += 1
            if de_min <= de <= ea_cap_d1 and ea_qm <= ea_cap_d1 + 0.35:
                # Rank by TRUE QUANTUM TS BARRIER `ea_qm`!
                tup = (ea_qm, de, src_nid, ptype, s_ion)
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

        def _consume1(cand_list, cap_nodes, new_mass_only: bool = False):
            for ea_qm, de, src_nid, ptype, s_ion in cand_list:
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
                st["edges"].append((src_nid, dst_nid, ptype, round(ea_qm, 3)))
                if dst_nid not in kept_d1 and st["nodes"][dst_nid]["depth"] == 1:
                    kept_d1.append(dst_nid)

        # Keep exact v2.3 anti-dilution quota structure (`new_mass_only` ONLY on Tier-1 & RO slots!)
        _consume1(sc1_tier1, min(18, k_d1_nodes), new_mass_only=True)
        _consume1(sc1_all, q_main, new_mass_only=False)
        _consume1(sc1_ro_xc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume1(sc1_ro_cc, min(k_d1_nodes, len(kept_d1) + 6), new_mass_only=True)
        _consume1(sc1_all, k_d1_nodes, new_mass_only=False)

        d1_sel = v23._distinct_mass_first(kept_d1, st["nodes"], k_d2_parents)
        st["d1_sel"] = d1_sel
        rel1_in.append((key, [(nid, st["sp_by_nid"][nid]) for nid in d1_sel], st["known_keys"]))

    # In-flight daughter cation valence relaxation ONLY on `d1_sel (22)` parents!
    rel1_res = _map(_worker_relax_selected_parents, rel1_in)
    todo_rel1, rcands1_by_k = {}, {}
    for key, cb_nid, new_d in rel1_res:
        rcands1_by_k[key] = cb_nid
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_rel1:
                todo_rel1[wk] = ld
    er1, hr1 = b2._gpu_score_dict_megabatch(l1_model, todo_rel1, device, batch_size=512)
    e_glb.update(er1); e_glb.update(exact_small_neut); h_glb.update(hr1)

    s2_in = []
    for key, st in states.items():
        d1_items = []
        for nid in st["d1_sel"]:
            sp_cur = st["sp_by_nid"][nid]
            e_cur = st["node_e"][nid]
            best_sp, best_e = sp_cur, e_cur
            for tag, csp, _ in rcands1_by_k[key].get(nid, []):
                ec = float(e_glb[csp.wl_key])
                if ec < best_e - 0.08:
                    best_e, best_sp = ec, csp
            if best_sp is not sp_cur:
                # Update node in-place to its relaxed in-flight valence isomer (same mass!) for Depth 1->2!
                st["sp_by_nid"][nid] = best_sp
                st["node_e"][nid] = best_e
                telem["d1_daughters_relaxed_inflight"] += 1
            d1_items.append((nid, st["sp_by_nid"][nid], None))
        s2_in.append((key, d1_items, 250, st["known_keys"], False))

    # Stage 1 -> 2
    s2_res = _map(_worker_enum_v31_fast, s2_in)
    todo_d2, raw2_by_k = {}, {}
    for key, raw, new_d, _ in s2_res:
        raw2_by_k[key] = raw
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d2:
                todo_d2[wk] = ld
    e2, h2 = b2._gpu_score_dict_megabatch(l1_model, todo_d2, device, batch_size=512)
    e_glb.update(e2); e_glb.update(exact_small_neut); h_glb.update(h2)
    ea2_by_k = _predict_ea_batch(raw2_by_k)

    rel2_in = []
    for key, st in states.items():
        by_src = defaultdict(list)
        ea_vec2 = ea2_by_k[key]
        for idx_e, item in enumerate(raw2_by_k[key]):
            by_src[item[0]].append((float(ea_vec2[idx_e]), item))
        d2_nids = []
        for src_nid in st["d1_sel"]:
            sc2 = []
            for ea_qm, (_, ptype, s_ion, s_neut, *_) in by_src[src_nid]:
                de2 = float(e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid])
                if de_min <= de2 <= ea_cap_d2 and ea_qm <= ea_cap_d2 + 0.35:
                    sc2.append((ea_qm, de2, ptype, s_ion))
            sc2.sort(key=lambda x: x[0])
            added_e, m_seen, u_masses = 0, set(), set()
            for ea_qm, de2, ptype, s_ion in sc2:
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
                st["edges"].append((src_nid, dst_nid, ptype, round(ea_qm, 3)))
                if dst_nid not in d2_nids and st["nodes"][dst_nid]["depth"] == 2:
                    d2_nids.append(dst_nid)
                added_e += 1
                if added_e >= k_d2_per_parent + 3:
                    break
        d2_sel = v23._distinct_mass_first(d2_nids, st["nodes"], k_d3_parents)
        st["d2_sel"] = d2_sel
        rel2_in.append((key, [(nid, st["sp_by_nid"][nid]) for nid in d2_sel], st["known_keys"]))

    # In-flight daughter cation valence relaxation on `d2_sel (14)` parents (unlocks `65 [C5H5]+ -> 39 [C3H3]+`!)
    rel2_res = _map(_worker_relax_selected_parents, rel2_in)
    todo_rel2, rcands2_by_k = {}, {}
    for key, cb_nid, new_d in rel2_res:
        rcands2_by_k[key] = cb_nid
        states[key]["known_keys"].update(new_d.keys())
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_rel2:
                todo_rel2[wk] = ld
    er2, hr2 = b2._gpu_score_dict_megabatch(l1_model, todo_rel2, device, batch_size=512)
    e_glb.update(er2); e_glb.update(exact_small_neut); h_glb.update(hr2)

    s3_in = []
    for key, st in states.items():
        d2_items = []
        for nid in st["d2_sel"]:
            sp_cur = st["sp_by_nid"][nid]
            best_sp, best_e = sp_cur, st["node_e"][nid]
            for tag, csp, _ in rcands2_by_k[key].get(nid, []):
                ec = float(e_glb[csp.wl_key])
                if ec < best_e - 0.08:
                    best_e, best_sp = ec, csp
            if best_sp is not sp_cur:
                st["sp_by_nid"][nid] = best_sp
                st["node_e"][nid] = best_e
                telem["d2_daughters_relaxed_inflight"] += 1
            d2_items.append((nid, st["sp_by_nid"][nid], None))
        s3_in.append((key, d2_items, 180, st["known_keys"], False))

    # Stage 2 -> 3
    s3_res = _map(_worker_enum_v31_fast, s3_in)
    todo_d3, raw3_by_k = {}, {}
    for key, raw, new_d, _ in s3_res:
        raw3_by_k[key] = raw
        for wk, ld in new_d.items():
            if wk not in e_glb and wk not in todo_d3:
                todo_d3[wk] = ld
    e3, h3 = b2._gpu_score_dict_megabatch(l1_model, todo_d3, device, batch_size=512)
    e_glb.update(e3); e_glb.update(exact_small_neut); h_glb.update(h3)
    ea3_by_k = _predict_ea_batch(raw3_by_k)

    out = {}
    for key, st in states.items():
        by_src = defaultdict(list)
        ea_vec3 = ea3_by_k[key]
        for idx_e, item in enumerate(raw3_by_k[key]):
            by_src[item[0]].append((float(ea_vec3[idx_e]), item))
        for src_nid in st["d2_sel"]:
            sc3 = []
            for ea_qm, (_, ptype, s_ion, s_neut, *_) in by_src[src_nid]:
                de3 = float(e_glb[s_ion.wl_key] + e_glb[s_neut.wl_key] - st["node_e"][src_nid])
                if de_min <= de3 <= ea_cap_d2 and ea_qm <= ea_cap_d2 + 0.35:
                    sc3.append((ea_qm, de3, ptype, s_ion))
            sc3.sort(key=lambda x: x[0])
            added_e, m_seen, u_masses = 0, set(), set()
            for ea_qm, de3, ptype, s_ion in sc3:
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
                st["edges"].append((src_nid, dst_nid, ptype, round(ea_qm, 3)))
                added_e += 1
                if added_e >= k_d3_per_parent + 2:
                    break
        it = st["item"]
        out[it["id"]] = {
            "masses": set(int(nd["mass"]) for nd in st["nodes"]),
            "N": len(st["nodes"]),
            "E": len(st["edges"]),
            "has_ClBrS": any(int(z) in (16, 17, 35) for z in st["root"].z),
        }
    return out, dict(telem)


# ======================================================================================
# PART 2: NON-DESTRUCTIVE GPU LAYER-B SWAPPER (`v2.3` -> `UniversalThermoTSNet`)
# ======================================================================================

def _reconstruct_mol_species_v23_ts(task: Tuple[str, str, List[dict], List[dict]]):
    """Reconstruct `v2.3` species + 24-dim physical/3D `f_ts_qm` descriptors for every edge & Depth-0 isomer!"""
    mkey, smi, nodes, edges = task
    root = p0.smiles_to_light_species(smi, chrg=1)
    if root is None:
        return mkey, {}, {}, np.zeros((len(edges), 24), dtype=np.float32), np.zeros((0, 24), dtype=np.float32), []

    geom3d = s30.compute_parent_3d_hshift_geom(smi, root)
    sp_by_nid: Dict[int, p0.LightSpecies] = {0: root}
    l1_dicts: Dict[str, dict] = {root.wl_key: root.to_l1_dict()}

    d0_needed = {nd["wl_key"]: nid for nid, nd in enumerate(nodes) if nid > 0 and nd["depth"] == 0}
    if d0_needed:
        isos = s3a.enumerate_depth0_isomers_v22(root, max_hshift=12, max_ro=14, max_ro_hshift=10)
        for iso, _, _ in isos:
            if iso.wl_key in d0_needed:
                nid = d0_needed[iso.wl_key]
                sp_by_nid[nid] = iso
                if iso.wl_key not in l1_dicts:
                    l1_dicts[iso.wl_key] = iso.to_l1_dict()

    edges_by_ds = defaultdict(list)
    for ei, e in enumerate(edges):
        edges_by_ds[(int(e["depth"]), int(e["src"]))].append((ei, e))

    for depth in (0, 1, 2):
        max_e = 380 if depth == 0 else (250 if depth == 1 else 180)
        src_nids = sorted({src for (d, src) in edges_by_ds.keys() if d == depth})
        for src_nid in src_nids:
            sp_src = sp_by_nid.get(src_nid)
            if sp_src is None:
                continue
            want_pairs = defaultdict(list)
            for ei, e in edges_by_ds[(depth, src_nid)]:
                want_pairs[(nodes[e["dst"]]["wl_key"], e["neut_wl_key"])].append((ei, e))
            for tup in v23.enumerate_primitives_v23(sp_src, max_edges=max_e):
                s_ion, s_neut = tup[1], tup[2]
                pk = (s_ion.wl_key, s_neut.wl_key)
                if pk in want_pairs:
                    for _, e in want_pairs[pk]:
                        dst_nid = int(e["dst"])
                        if dst_nid not in sp_by_nid:
                            sp_by_nid[dst_nid] = s_ion
                        for sx in (s_ion, s_neut):
                            if sx.wl_key != v23.H_RADICAL_KEY and sx.wl_key not in l1_dicts:
                                l1_dicts[sx.wl_key] = sx.to_l1_dict()
                        oik, onk = e.get("opp_ion_key", ""), e.get("opp_neut_key", "")
                        if oik and oik != v23.H_RADICAL_KEY and oik not in l1_dicts:
                            opp_i = p0.LightSpecies(s_neut.z, s_neut.adj, s_neut.h, s_neut.arom, chrg=1)
                            l1_dicts[opp_i.wl_key] = opp_i.to_l1_dict()
                        if onk and onk != v23.H_RADICAL_KEY and onk not in l1_dicts:
                            opp_n = p0.LightSpecies(s_ion.z, s_ion.adj, s_ion.h, s_ion.arom, chrg=0)
                            l1_dicts[opp_n.wl_key] = opp_n.to_l1_dict()

    # Build 24-dim `f_ts_qm` for every edge & every active Depth-0 isomer
    edge_ftsqm = np.zeros((len(edges), 24), dtype=np.float32)
    for ei, e in enumerate(edges):
        src_nid, dst_nid = int(e["src"]), int(e["dst"])
        pidx = int(e["pidx"])
        tsr = int(e["ts_ring_size"])
        rcs = e.get("rc_src", [])
        sp_s = sp_by_nid.get(src_nid)
        sp_d = sp_by_nid.get(dst_nid)
        if sp_s is not None and sp_d is not None:
            don_i = rcs[2] if (len(rcs) >= 3 and pidx in (2, 3, 5, 6)) else -1
            acc_i = rcs[3] if (len(rcs) >= 4 and pidx == 3) else (rcs[0] if pidx == 6 else (rcs[1] if len(rcs) >= 2 and pidx == 2 else -1))
            edge_ftsqm[ei] = s41.compute_ts_edge_phys_features(sp_s, sp_d, pidx, tsr, 0, 0, 0, don_i, acc_i, rcs, geom3d if src_nid == 0 else None)
        else:
            edge_ftsqm[ei, min(max(pidx, 0), 6)] = 1.0
            edge_ftsqm[ei, 8] = 1.0
            edge_ftsqm[ei, 12 + d2.ts_ring_to_class(tsr, pidx)] = 1.0
            edge_ftsqm[ei, 17] = float(nodes[src_nid].get("is_ee", 0))
            edge_ftsqm[ei, 18] = float(nodes[dst_nid].get("is_ee", 0))

    active_d0 = set(int(e["src"]) for e in edges if int(e["depth"]) == 0)
    d0_nids = [nid for nid, nd in enumerate(nodes) if int(nd["depth"]) == 0 and nid in active_d0] or [0]
    d0_ftsqm = np.zeros((len(d0_nids), 24), dtype=np.float32)
    for j, nid in enumerate(d0_nids):
        subt = int(nodes[nid].get("d0_subtype", 0))
        br = int(nodes[nid].get("broken_ring_size", 0))
        sp_d = sp_by_nid.get(nid, root)
        tsr = br if subt in (2, 3) and br >= 3 else 5
        d0_ftsqm[j] = s41.compute_ts_edge_phys_features(root, sp_d, 0, tsr, 0, max(subt, 1), br, -1, -1, [], geom3d)

    adj_by_nid = {nid: sp.adj for nid, sp in sp_by_nid.items()}
    return mkey, l1_dicts, adj_by_nid, edge_ftsqm, d0_ftsqm, d0_nids


@torch.no_grad()
def swap_shards_to_thermotsnet(
    src_base_dir: Path,
    dst_base_dir: Path,
    l1_model: zb.UniversalSpeciesThermoNet,
    ts_net: s42.QuantumTSBarrierNet,
    exact_small_neut: Dict[str, float],
    device: torch.device,
    workers: int = 10,
    max_train_shards: int = 20,
    resume: bool = True,
):
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool_ex:
        for sub in ("eval_shards_v2", "train_shards_v2"):
            sdir = src_base_dir / sub
            ddir = dst_base_dir / sub
            ddir.mkdir(parents=True, exist_ok=True)
            tfiles = sorted(sdir.glob("shard_*_topo.pkl"))
            if sub == "train_shards_v2":
                tfiles = tfiles[:max_train_shards]
            for tf in tfiles:
                ef = sdir / tf.name.replace("_topo.pkl", "_etheta.pkl")
                dst_tf = ddir / tf.name
                dst_ef = ddir / ef.name
                pb3.link_or_copy_topo(tf, dst_tf)
                if resume and dst_ef.exists() and dst_ef.stat().st_size > 1000:
                    print(f"  [Swap {sub}/{ef.name}] Already exists -> skip!", flush=True)
                    continue

                ts0 = time.time()
                topo_db = pickle.load(open(tf, "rb"))
                old_et_db = pickle.load(open(ef, "rb"))
                tasks = [(k, td["smi"], td["nodes"], td["edges"]) for k, td in topo_db.items()]

                all_l1 = {}
                adj_maps, eft_maps, d0ft_maps, d0nid_maps = {}, {}, {}, {}
                for mkey, l1_d, adj_m, eft, d0ft, d0nids in pool_ex.map(_reconstruct_mol_species_v23_ts, tasks, chunksize=8):
                    adj_maps[mkey] = adj_m
                    eft_maps[mkey] = eft
                    d0ft_maps[mkey] = d0ft
                    d0nid_maps[mkey] = d0nids
                    for wk, ld in l1_d.items():
                        if wk not in all_l1:
                            all_l1[wk] = ld

                e_map, h_map = b2._gpu_score_dict_megabatch(l1_model, all_l1, device, batch_size=512)
                e_map.update(exact_small_neut)

                new_et_db = {}
                all_e_f, all_e_rc, e_slices = [], [], {}
                all_d0_f, all_d0_rc, d0_slices = [], [], {}
                ce, cd = 0, 0

                for k, td in topo_db.items():
                    old_e = old_et_db[k]
                    nodes, edges = td["nodes"], td["edges"]
                    adj_m = adj_maps.get(k, {})

                    node_e = old_e["node_e_theta"].astype(np.float32).copy()
                    for nid, nd in enumerate(nodes):
                        wk = nd["wl_key"]
                        if wk in e_map:
                            node_e[nid] = float(e_map[wk])

                    edge_de = old_e["edge_de"].astype(np.float32).copy()
                    edge_ie = old_e["edge_ie_diff"].astype(np.float32).copy()
                    edge_rc = old_e["edge_rc_emb"].copy()

                    for ei, e in enumerate(edges):
                        sn, dn = int(e["src"]), int(e["dst"])
                        sk, ik, nk = nodes[sn]["wl_key"], nodes[dn]["wl_key"], e["neut_wl_key"]
                        if sk in e_map and ik in e_map and nk in e_map:
                            edge_de[ei] = float(e_map[ik] + e_map[nk] - e_map[sk])
                        oik, onk = e.get("opp_ion_key", ""), e.get("opp_neut_key", "")
                        if nk == v23.H_RADICAL_KEY:
                            edge_ie[ei] = 4.5
                        elif oik and onk and (oik in e_map) and (onk in e_map) and (ik in e_map) and (nk in e_map):
                            edge_ie[ei] = float((e_map[oik] + e_map[onk]) - (e_map[ik] + e_map[nk]))
                        if sk in h_map and ik in h_map and (sn in adj_m) and (dn in adj_m):
                            hs = p0._pool_rc_2hop(h_map[sk].astype(np.float32), adj_m[sn], e["rc_src"])
                            hi = p0._pool_rc_2hop(h_map[ik].astype(np.float32), adj_m[dn], e["rc_ion"])
                            edge_rc[ei] = np.concatenate([hs, hi], axis=0).astype(np.float16)

                    rk = nodes[0]["wl_key"]
                    mol_ctx = h_map[rk].astype(np.float32).mean(axis=0).astype(np.float16) if rk in h_map else old_e["mol_ctx"]

                    eft = eft_maps[k]
                    all_e_f.append(eft)
                    all_e_rc.append(edge_rc)
                    e_slices[k] = (ce, ce + len(edges))
                    ce += len(edges)

                    # Depth-0 `rc_emb`: `[h_root_mean_rc (224), h_d0_mean_rc (224)]`
                    H = edge_rc.shape[1] // 2
                    by_src0 = defaultdict(list)
                    for ei, e in enumerate(edges):
                        if int(e["depth"]) == 0:
                            by_src0[int(e["src"])].append(ei)
                    r_eis = by_src0.get(0, [])
                    h_r_rc = edge_rc[r_eis, :H].astype(np.float32).mean(axis=0) if r_eis else mol_ctx.astype(np.float32)
                    d0nids = d0nid_maps[k]
                    d0_rc_k = np.zeros((len(d0nids), 2 * H), dtype=np.float16)
                    for j, nid in enumerate(d0nids):
                        eis_j = by_src0.get(int(nid), [])
                        h_j = edge_rc[eis_j, :H].astype(np.float32).mean(axis=0) if eis_j else h_r_rc
                        d0_rc_k[j] = np.concatenate([h_r_rc, h_j], axis=0).astype(np.float16)
                    all_d0_f.append(d0ft_maps[k])
                    all_d0_rc.append(d0_rc_k)
                    d0_slices[k] = (cd, cd + len(d0nids))
                    cd += len(d0nids)

                    new_et_db[k] = {
                        "node_e_theta": node_e,
                        "edge_de": edge_de,
                        "edge_ie_diff": edge_ie,
                        "edge_rc_emb": edge_rc,
                        "mol_ctx": mol_ctx,
                    }

                # Batched GPU `QuantumTSBarrierNet` `E_phi‡` inference!
                ef_cat = np.concatenate(all_e_f, axis=0)
                erc_cat = np.concatenate(all_e_rc, axis=0)
                eeint = []
                for idx0 in range(0, len(ef_cat), 2048):
                    eeint.append(ts_net(torch.from_numpy(ef_cat[idx0 : idx0 + 2048]).to(device), torch.from_numpy(erc_cat[idx0 : idx0 + 2048]).to(device)).cpu().numpy())
                eeint_vec = np.concatenate(eeint).astype(np.float32)

                df_cat = np.concatenate(all_d0_f, axis=0)
                drc_cat = np.concatenate(all_d0_rc, axis=0)
                deint = []
                for idx0 in range(0, len(df_cat), 2048):
                    deint.append(ts_net(torch.from_numpy(df_cat[idx0 : idx0 + 2048]).to(device), torch.from_numpy(drc_cat[idx0 : idx0 + 2048]).to(device)).cpu().numpy())
                deint_vec = np.concatenate(deint).astype(np.float32)

                for k in new_et_db:
                    ea, eb = e_slices[k]
                    da, db = d0_slices[k]
                    new_et_db[k]["edge_eint_qm"] = eeint_vec[ea:eb]
                    new_et_db[k]["d0_eint_qm"] = deint_vec[da:db]

                tmp_p = ddir / f"{ef.name}.tmp"
                pickle.dump(new_et_db, open(tmp_p, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
                tmp_p.replace(dst_ef)
                print(f"  [Swapped {sub}/{ef.name}] mols={len(new_et_db):,} edges={ce:,} ({time.time()-ts0:.1f}s)", flush=True)
                del topo_db, old_et_db, new_et_db
                gc.collect()
                torch.cuda.empty_cache()


# ======================================================================================
# PART 3: `Truth12QuantumTSRRKMQET` — QUANTUM-TS-ANCHORED FIRST-PRINCIPLES QET-ME
# ======================================================================================

def prepare_cpu_record_truth12(td: dict, ed: dict, v3_mod) -> dict:
    r = t1.prepare_cpu_record_truth1(td, ed, v3_mod)
    r["d0_eint_qm"] = ed["d0_eint_qm"].astype(np.float32)
    edges = td["edges"]
    eint_all = ed["edge_eint_qm"].astype(np.float32)
    for d_lv in (0, 1, 2):
        eb = r["edges_by_depth"][d_lv]
        if eb is None:
            continue
        e_idxs = [i for i, e in enumerate(edges) if int(e["depth"]) == d_lv]
        eb["eint_qm"] = eint_all[e_idxs]
    return r


def load_shard_pair_truth12(topo_path: Path, v3_mod) -> Tuple[List[dict], dict]:
    ep = topo_path.parent / topo_path.name.replace("_topo.pkl", "_etheta.pkl")
    topo_db = pickle.load(open(topo_path, "rb"))
    et_db = pickle.load(open(ep, "rb"))
    recs, meta = [], {}
    for k, td in topo_db.items():
        if k not in et_db or not td.get("edges"):
            continue
        r = prepare_cpu_record_truth12(td, et_db[k], v3_mod)
        r["_key"] = k
        r["_split"] = td.get("split", "")
        r["_smi"] = td.get("smi", "")
        sc, sl = d2.get_scaf_and_slices(r["_smi"])
        r["_scaf"] = sc
        r["_slices"] = sl
        recs.append(r)
        meta[td["id"]] = (set(int(nd["mass"]) for nd in td["nodes"]), int(td["m0_mass"]))
    del topo_db, et_db
    return recs, meta


def collate_super_dag_truth12(recs: List[dict], device: torch.device) -> dict:
    bt = t1.collate_super_dag_truth1(recs, device)
    K0 = bt["d0_idx"].shape[1]
    d0_eqm = np.full((len(recs), K0), 0.85, dtype=np.float32)
    for i, r in enumerate(recs):
        v = r["d0_eint_qm"]
        m = min(len(v), K0)
        d0_eqm[i, :m] = v[:m]
    bt["d0_eint_qm"] = torch.from_numpy(d0_eqm).to(device)
    for d_lv in range(3):
        eb_out = bt["edges_by_depth"][d_lv]
        if eb_out is None:
            continue
        eq_l = [r["edges_by_depth"][d_lv]["eint_qm"] for r in recs if r["edges_by_depth"][d_lv] is not None]
        eb_out["eint_qm"] = torch.from_numpy(np.concatenate(eq_l, axis=0)).to(device)
    return bt


class Truth12QuantumTSRRKMQET(t1.Truth11QuantumRRKMQET):
    """
    Stage 4 First-Principles Quantum-TS-Anchored QET Master Equation (`Truth1.2`):
      - Replaces unanchored table `e_int_base` with frozen `AIMNet2-NSE` quantum TS anchor `E_phi‡` (`eb["eint_qm"]` & `bt["d0_eint_qm"]`)!
      - Supports `delta_eint_cap = 0.0` (100% pure quantum `AIMNet2-NSE` barriers, ZERO spectrum-learned `E_a`!)
        and `delta_eint_cap = 0.25` (bounded within-DFT-uncertainty fine calibration).
    """

    def __init__(self, n_grid: int = 32, rc_dim: int = 448, delta_eint_cap: float = 0.25):
        super().__init__(n_grid=n_grid, rc_dim=rc_dim)
        self.delta_eint_cap = float(delta_eint_cap)

    def forward_super_dag(self, bt: dict, return_d1_diag: bool = False, tau_inst: float = 1.0, force_zero_eint_delta: bool = False):
        B, N_tot, G = bt["B"], bt["N_tot"], self.n_grid
        device = self.u_grid.device
        s0 = bt["s0"]
        e_max = torch.maximum(bt["e_max"], torch.full_like(bt["e_max"], 16.0))
        e_grid = e_max.unsqueeze(1) * self.u_grid.unsqueeze(0)
        log_du = self.log_du_measure.unsqueeze(0)

        root_nids = bt["root_nids"]
        node_g5_full = bt["node_g5"]
        node_g5_act = self._active_ivr_g5(node_g5_full)

        t_src_K = 380.0 + 240.0 * torch.sigmoid(self.raw_t_src)
        beta_src = 1.0 / (t1.KB_EV_PER_K * t_src_K)
        g5_root_act = node_g5_act[root_nids]
        bose_occ = 1.0 / torch.expm1((self.eps5.unsqueeze(0) * beta_src).clamp(min=1e-4, max=50.0))
        _, d_eb_th, _ = t1._truhlar_hr_eval(beta_src.expand(B, 1), g5_root_act[:, 0])
        e_therm = ((g5_root_act * self.eps5.unsqueeze(0) * bose_occ).sum(dim=-1) + d_eb_th.squeeze(-1)).clamp(min=0.05)

        pt = bt["p_topo_mol"]
        n_rot_f, n_ar_f, f_sp3, n_het_f = pt[:, 0], pt[:, 2], pt[:, 4], pt[:, 5]
        stiff_f = (bt["root_seff"] / s0.clamp(min=3.0)) - 0.80

        c0 = F.softplus(self.raw_c0).clamp(0.6, 5.5)
        c1 = F.softplus(self.raw_c1).clamp(0.003, 0.30)
        gamma_sz = 0.35 + 0.75 * torch.sigmoid(self.raw_gamma_sz)
        elec_mult = torch.exp((
            self.pe_mu_elec[0] * n_rot_f
            + self.pe_mu_elec[1] * n_ar_f
            + self.pe_mu_elec[2] * (f_sp3 - 0.5)
            + self.pe_mu_elec[3] * stiff_f
        ).clamp(-0.25, 0.25))
        mu_ei = ((c0 + c1 * (s0 ** gamma_sz)) * elec_mult * float(tau_inst)).clamp(min=1.2)
        mu_tot = torch.minimum(e_therm + mu_ei, (0.62 if abs(tau_inst - 1.0) < 1e-6 else 0.74) * e_max)

        k_sh = 1.6 + 5.4 * torch.sigmoid(self.raw_k_sh)
        theta = mu_tot / k_sh
        p_main = torch.softmax((k_sh - 1.0) * torch.log(e_grid.clamp(min=0.03)) - e_grid / theta.unsqueeze(1) + log_du, dim=1)

        low_sc = 0.30 + 2.20 * torch.sigmoid(self.raw_low_scale)
        p_low = torch.softmax(-e_grid / low_sc + log_du, dim=1)
        sz_atten = (30.0 / s0.clamp(min=15.0)).sqrt().clamp(0.25, 1.5)
        wlow_logit = (
            self.pe_wlow_elec[0] + self.pe_wlow_elec[1] * n_ar_f + self.pe_wlow_elec[2] * n_het_f
            + self.pe_wlow_elec[3] * f_sp3 + self.pe_wlow_elec[4] * n_rot_f
        )
        w_low = (0.16 * torch.sigmoid(wlow_logit) * sz_atten).clamp(0.0, 0.20).unsqueeze(1)
        p_e = (1.0 - w_low) * p_main + w_low * p_low

        gamma_ker = 0.02 + 0.38 * torch.sigmoid(self.raw_gamma_ker)
        de_off_d0 = self.de_shift_d0.clamp(-0.4, 0.6)
        de_off_d12 = self.de_shift_d12.clamp(-0.6, 0.6)
        k_tof_base = self.log_k_tof_fixed
        eff_cap = 0.0 if force_zero_eint_delta else self.delta_eint_cap

        node_d0_de = torch.zeros((N_tot,), device=device, dtype=torch.float32)
        valid_d0 = bt["d0_mask"] > 0.5
        node_d0_de[bt["d0_idx"][valid_d0]] = bt["d0_de"][valid_d0]

        d0_subt = bt["d0_subt"].clamp(0, 3)
        subt_oh = F.one_hot(d0_subt, num_classes=4).float()
        br = bt["d0_br"]
        br_34 = ((br >= 2.5) & (br <= 4.5)).float()
        br_feat = torch.stack([
            br_34, ((br >= 4.5) & (br <= 5.5)).float(),
            ((br >= 5.5) & (br <= 6.5)).float(), (br >= 6.5).float(),
        ], dim=-1)
        f_d0 = torch.cat([
            subt_oh, bt["d0_de"].clamp(-3.0, 4.0).unsqueeze(-1), br_feat,
            bt["d0_dez"].clamp(-2.0, 2.0).unsqueeze(-1), bt["d0_dseff"].clamp(-3.0, 3.0).unsqueeze(-1),
            self.d0_rc_proj(bt["d0_lrc"]),
        ], dim=-1)

        is_nonroot = (d0_subt > 0).float() * bt["d0_mask"]
        z_d0_pen = self.d0_barrier_mlp(f_d0).squeeze(-1)
        delta_eint_d0 = eff_cap * torch.tanh(z_d0_pen) * is_nonroot
        d0_pen_reg = (delta_eint_d0.pow(2) * is_nonroot).sum() / is_nonroot.sum().clamp(min=1.0)

        # DIRECT QUANTUM TS ANCHOR AT DEPTH-0 (`bt["d0_eint_qm"]` from `AIMNet2-NSE`!)
        eint_iso = (bt["d0_eint_qm"] + delta_eint_d0).clamp(0.05, 4.60)
        de_iso = bt["d0_de"]
        ea_0_to_m = (0.5 * de_iso + torch.sqrt((0.5 * de_iso).pow(2) + eint_iso.pow(2))).clamp(min=0.05)

        pop = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        tau_num = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        survived = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
        z_reg = torch.tensor(0.0, device=device)
        H = self.half_dim
        mol_ctx_b = bt["mol_ctx"]
        d1_mean_e_ev, d1_mean_tau_rem = 0.0, 1.0
        u_min_val = float(self.u_grid[0].item())
        u_max_val = float(self.u_grid[-1].item()) - 1e-6

        for d_lv, eb in enumerate(bt["edges_by_depth"]):
            if eb is None:
                if d_lv == 0:
                    survived.index_add_(0, root_nids, p_e)
                continue

            src, dst, pidx, emol = eb["src"], eb["dst"], eb["pidx"], eb["emol"]
            de = eb["de"] + (de_off_d0 if d_lv == 0 else de_off_d12)
            emax_e = e_max[emol]

            if d_lv == 0:
                eg_e = F.relu(e_grid[emol] - node_d0_de[src].unsqueeze(1))
                tau_src = torch.ones_like(eg_e)
                K0 = bt["d0_idx"].shape[1]
                d0_nids_flat = bt["d0_idx"].reshape(-1)
                log10_rho_root = t1.saddle_point_log10_rho_hr(e_grid, node_g5_act[root_nids], self.eps5, tors_idx=0)
                eg_d0_flat = F.relu(e_grid.unsqueeze(1) - de_iso.unsqueeze(2)).reshape(B * K0, G)
                log10_rho_d0_flat = t1.saddle_point_log10_rho_hr(eg_d0_flat, node_g5_act[d0_nids_flat], self.eps5, tors_idx=0)
                rho_lookup = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
                rho_lookup[root_nids] = log10_rho_root
                rho_lookup[bt["d0_idx"][valid_d0]] = log10_rho_d0_flat.view(B, K0, G)[valid_d0]
                log10_rho_src = rho_lookup[src]
            else:
                eg_e = e_grid[emol]
                tau_node = (tau_num / pop.clamp(min=1e-12)).clamp(0.05, 1.0)
                tau_src = tau_node[src]
                uniq_src = eb["uniq_src"]
                log10_rho_uniq = t1.saddle_point_log10_rho_hr(e_grid[eb["uniq_src_mol"]], node_g5_act[uniq_src], self.eps5, tors_idx=0)
                log10_rho_src = log10_rho_uniq[eb["inv_src"]]

            if return_d1_diag and d_lv == 1:
                with torch.no_grad():
                    w_pop = pop[src]
                    tot_w = w_pop.sum().clamp(min=1e-8)
                    d1_mean_e_ev = float((w_pop * eg_e).sum().item() / tot_w.item())
                    d1_mean_tau_rem = float((w_pop * tau_src).sum().item() / tot_w.item())

            rc = eb["rc_emb"]
            h_src, h_ion = rc[:, :H], rc[:, H:]
            h_diff_pair = torch.cat([h_ion - h_src, h_ion - mol_ctx_b[emol]], dim=-1)
            fts = torch.cat([eb["floc"], self.rc_proj(rc), self.diff_proj(h_diff_pair)], dim=-1)

            z_eint = self.ts_eint_mlp(fts).squeeze(-1)
            z_ent = self.ts_ent_mlp(fts).squeeze(-1)
            z_reg = z_reg + (z_eint.pow(2).mean() + z_ent.pow(2).mean())

            # DIRECT QUANTUM TS ANCHOR (`eb["eint_qm"]` from `AIMNet2-NSE` `E_phi‡`!)
            e_int_e = torch.clamp(eb["eint_qm"] + eff_cap * torch.tanh(z_eint), min=0.03, max=4.60)
            ea = (0.5 * de + torch.sqrt((0.5 * de).pow(2) + e_int_e.pow(2))).clamp(min=0.04)

            g6_ts = self._build_ts_6band(node_g5_act[src], pidx, torch.tanh(z_ent))
            logk = self._quantum_rrkm_log10_k_from_rho(eg_e, ea, eb["ln_g"], log10_rho_src, g6_ts)
            k_tof_eff = k_tof_base - torch.log10(tau_src)
            k_rel = torch.pow(10.0, (logk - k_tof_eff).clamp(-12.0, 12.0))

            k_tot_lin = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
            k_tot_lin.index_add_(0, src, k_rel)

            if d_lv == 0:
                is_root = (d0_subt == 0).float() * bt["d0_mask"]
                is_ro = ((d0_subt >= 2).float() * is_nonroot).reshape(-1)
                k_out_d0 = k_tot_lin[d0_nids_flat].view(B, K0, G) * bt["d0_mask"].unsqueeze(2)

                g5_0_exp = node_g5_act[root_nids].unsqueeze(1).expand(B, K0, 5).reshape(B * K0, 5)
                pidx_iso = torch.zeros((B * K0,), device=device, dtype=torch.long)
                g6_ts_iso = self._build_ts_6band(g5_0_exp, pidx_iso, torch.zeros((B * K0,), device=device))

                eg_0_flat = e_grid.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)
                ea_0m_flat = ea_0_to_m.reshape(-1)
                log10_rho_0 = log10_rho_root.unsqueeze(1).expand(B, K0, G).reshape(B * K0, G)

                e_exc_iso = F.softplus((eg_0_flat - ea_0m_flat.unsqueeze(1)) * 10.0) / 10.0
                _, eps_orb0, e_vtst, _ = self._ts_params()
                eps0_iso = eps_orb0 * torch.pow(1.0 + e_exc_iso / e_vtst, 0.25)
                eps6_iso = torch.cat([eps0_iso.unsqueeze(-1), self.eps5.view(1, 1, 5).expand(B * K0, G, 5)], dim=-1)
                log10_N_iso = t1.saddle_point_log10_Nsum_hr(e_exc_iso, g6_ts_iso, eps6_iso, tors_idx=1)
                thr_iso = torch.log10(torch.sigmoid((eg_0_flat - ea_0m_flat.unsqueeze(1)) / 0.12).clamp(min=1e-7))
                sub_iso = -22.0 * F.relu(ea_0m_flat.unsqueeze(1) - eg_0_flat) + thr_iso

                ro_rot_dec = (2.0 * torch.sigmoid(self.raw_ro_free_rot)) * is_ro.unsqueeze(1)
                logk_f = t1.LOG10_INV_H + log10_N_iso - log10_rho_0 + 0.5 * ro_rot_dec + sub_iso
                logk_r = t1.LOG10_INV_H + log10_N_iso - log10_rho_d0_flat - 0.5 * ro_rot_dec + sub_iso

                kf_rel = torch.pow(10.0, (logk_f - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)
                kr_rel = torch.pow(10.0, (logk_r - k_tof_base).clamp(-12.0, 12.0)).view(B, K0, G) * is_nonroot.unsqueeze(2)

                cap_denom = (1.0 + kr_rel + k_out_d0).clamp(min=1e-8)
                gamma_m = (kf_rel / cap_denom) * is_nonroot.unsqueeze(2)
                k_out_0 = (k_out_d0 * is_root.unsqueeze(2)).sum(dim=1)
                z_surv_0 = 1.0 + gamma_m.sum(dim=1)
                x_frag_0 = k_out_0 + (gamma_m * k_out_d0).sum(dim=1)
                n0_pop = p_e / (z_surv_0 + x_frag_0).clamp(min=1e-8)
                survived.index_add_(0, root_nids, n0_pop * z_surv_0)

                w_eff_d0 = n0_pop.unsqueeze(1) * (is_root.unsqueeze(2) + gamma_m)
                w_eff_all = torch.zeros((N_tot, G), device=device, dtype=torch.float32)
                w_eff_all[bt["d0_idx"][valid_d0]] = w_eff_d0[valid_d0]
                flux_e = w_eff_all[src] * k_rel
                x_src_for_tau = (x_frag_0 / z_surv_0.clamp(min=1e-8))[emol]
            else:
                denom_n = 1.0 + k_tot_lin
                has_out = (k_tot_lin.sum(dim=1) > 0).float().unsqueeze(1)
                survived = survived + pop * (1.0 / denom_n) * has_out
                flux_e = pop[src] * (k_rel / denom_n[src].clamp(min=1e-8))
                pop = pop * (1.0 - has_out)
                tau_num = tau_num * (1.0 - has_out)
                x_src_for_tau = k_tot_lin[src]

            x_mid = x_src_for_tau.clamp(min=1e-3, max=40.0)
            f_mid = 1.0 - 1.0 / x_mid + 1.0 / torch.expm1(x_mid)
            frac_rem = torch.where(x_src_for_tau < 1e-2, 0.5 + x_src_for_tau / 12.0, torch.where(x_src_for_tau > 40.0, 1.0 - 1.0 / x_src_for_tau.clamp(min=40.0), f_mid))
            tau_next_e = (tau_src * frac_rem).clamp(min=0.05, max=1.0)
            tau_flux_e = flux_e * tau_next_e

            rev_b = F.relu(ea - F.relu(de))
            e_avail = F.relu(eg_e - de.unsqueeze(1) - gamma_ker * rev_b.unsqueeze(1))
            e_new = t1.quantum_equal_temp_ion_energy(e_avail, node_g5_full[dst], eb["neut_g5"], self.eps5)

            u_new = (e_new / emax_e.unsqueeze(1)).clamp(min=u_min_val, max=u_max_val)
            g_hi = torch.searchsorted(self.u_grid, u_new.contiguous()).clamp(1, G - 1)
            g_lo = g_hi - 1
            u_lo, u_hi = self.u_grid[g_lo], self.u_grid[g_hi]
            w_hi = ((u_new - u_lo) / (u_hi - u_lo).clamp(min=1e-7)).clamp(0.0, 1.0)
            w_lo = 1.0 - w_hi

            flat = pop.reshape(-1).clone()
            tflat = tau_num.reshape(-1).clone()
            base = (dst.unsqueeze(1) * G).expand_as(g_lo)
            flat.index_add_(0, (base + g_lo).reshape(-1), (flux_e * w_lo).reshape(-1))
            flat.index_add_(0, (base + g_hi).reshape(-1), (flux_e * w_hi).reshape(-1))
            tflat.index_add_(0, (base + g_lo).reshape(-1), (tau_flux_e * w_lo).reshape(-1))
            tflat.index_add_(0, (base + g_hi).reshape(-1), (tau_flux_e * w_hi).reshape(-1))
            pop = flat.view(N_tot, G)
            tau_num = tflat.view(N_tot, G)

        final_node_int = (survived + pop).sum(dim=1)
        spec_flat = torch.zeros((B * 1000,), device=device, dtype=torch.float32)
        spec_flat.index_add_(0, bt["iso_flat"], final_node_int[bt["iso_n"]] * bt["iso_w"])
        spec = spec_flat.view(B, 1000)
        spec = spec / spec.max(dim=1, keepdim=True).values.clamp(min=1e-6)

        elec_reg = 2e-3 * (self.pe_wlow_elec[1:].pow(2).mean() + self.pe_mu_elec.pow(2).mean())
        prior_loss = 5e-3 * (self.de_shift_d0.pow(2) + self.de_shift_d12.pow(2)) + 1e-2 * d0_pen_reg + elec_reg
        if return_d1_diag:
            return spec, z_reg, prior_loss, d1_mean_e_ev, d1_mean_tau_rem
        return spec, z_reg, prior_loss


def train_and_eval_truth12(
    data_dir: Path,
    eval_pack_path: Path,
    out_dir: Path,
    tag: str,
    delta_eint_cap: float = 0.25,
    max_train_shards: int = 20,
    epochs: int = 24,
    micro_batch: int = 64,
    pairs_per_micro: int = 8,
    iso_weight: float = 0.35,
    z_reg_w: float = 4.0e-3,
    lr: float = 1.0e-2,
    init_t11_ckpt: Optional[Path] = None,
    resume: bool = True,
    seed: int = 42,
):
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_shard_dir = data_dir / "train_shards_v2"
    eval_shard_dir = data_dir / "eval_shards_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    mz_t = torch.arange(1, 1001, dtype=torch.float32, device=device)

    print(f"=== [TRUTH ROADMAP STAGE 4C: Truth1.2 Quantum-TS QET-ME ({tag}, cap=±{delta_eint_cap}eV) on {device}] ===", flush=True)

    va_recs, be_recs, d8_rec = [], [], None
    du_uid_recs, uid_masses, uid_m0 = {}, {}, {}
    for tf in sorted(eval_shard_dir.glob("shard_*_topo.pkl")):
        recs, meta = load_shard_pair_truth12(tf, v3)
        for r in recs:
            sp = r["_split"]
            if sp == "val300": va_recs.append(r)
            elif sp == "bench50": be_recs.append(r)
            elif sp == "ref_d8": d8_rec = r
            elif sp == "du400":
                du_uid_recs[r["id"]] = r
                uid_masses[r["id"]], uid_m0[r["id"]] = meta[r["id"]]
        gc.collect()
    uids_ordered = sorted(du_uid_recs.keys())
    uid_to_pos = {u: i for i, u in enumerate(uids_ordered)}
    pack = pickle.load(open(eval_pack_path, "rb"))
    du400, real2 = pack["du400"], pack["real2"]
    print(f"  Loaded Eval: Val300={len(va_recs)} Blind50={len(be_recs)} DU400_cands={len(uids_ordered)}", flush=True)

    train_shard_files = sorted(train_shard_dir.glob("shard_*_topo.pkl"))[:max_train_shards]
    fast_cache_dir = data_dir / "fast_truth12_cache"
    fast_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_cache_p = fast_cache_dir / f"startup_meta_truth12_n{len(train_shard_files)}.pkl"
    max_src_mtime = max(
        max(tf.stat().st_mtime, (tf.parent / tf.name.replace("_topo.pkl", "_etheta.pkl")).stat().st_mtime)
        for tf in train_shard_files
    )
    fast_shard_paths = [fast_cache_dir / f"{tf.stem}_singles.pkl" for tf in train_shard_files]
    all_fc_ready = all(fc.exists() and fc.stat().st_mtime >= max_src_mtime for fc in fast_shard_paths)

    if all_fc_ready and meta_cache_p.exists() and meta_cache_p.stat().st_mtime >= max_src_mtime:
        mc = pickle.load(open(meta_cache_p, "rb"))
        train_scaf_cnt = mc["train_scaf_cnt"]
        val_pids = mc["val_pids"]
        val_pair_flat = mc["val_pair_flat"]
        global_pairs = mc["global_pairs"]
        train500_recs = mc["train500_recs"]
        print(f"  [INSTANT TRUTH-1.2 CACHE HIT] Shards={len(train_shard_files)} | Global Pairs={len(global_pairs):,}", flush=True)
    else:
        print(f"  Building 1-time Truth-1.2 Quantum-TS cache in {fast_cache_dir} (~3 min)...", flush=True)
        train_scaf_cnt = Counter()
        s0_recs, _ = load_shard_pair_truth12(train_shard_files[0], v3)
        p_bkt0 = defaultdict(list)
        for r in s0_recs:
            if r["pair_id"] >= 0:
                p_bkt0[r["pair_id"]].append(r)
        comp0 = sorted(pid for pid, lst in p_bkt0.items() if len(lst) == 2)
        val_pids = set(int(p) for p in np.random.default_rng(2087).permutation(comp0)[:150])
        val_pair_flat = [r for pid in sorted(val_pids) for r in p_bkt0[pid]]
        del s0_recs, p_bkt0; gc.collect()

        global_pair_map = defaultdict(list)
        train500_recs = []
        for si_i, (tf, fc) in enumerate(zip(train_shard_files, fast_shard_paths)):
            recs, _ = load_shard_pair_truth12(tf, v3)
            s_singles_sh = []
            for r in recs:
                train_scaf_cnt[r["_scaf"]] += 1
                pid = r["pair_id"]
                if pid in val_pids:
                    continue
                if pid >= 0:
                    global_pair_map[pid].append(r)
                else:
                    if len(train500_recs) < 500:
                        train500_recs.append(r)
                    s_singles_sh.append({k: v for k, v in r.items() if not k.startswith("_")})
            fc_tmp = fc.with_suffix(".pkl.tmp")
            pickle.dump(s_singles_sh, open(fc_tmp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
            fc_tmp.replace(fc)
            del recs, s_singles_sh
            if (si_i + 1) % 5 == 0 or (si_i + 1) == len(train_shard_files):
                print(f"    Cached {si_i+1}/{len(train_shard_files)} shards ({time.time()-t0:.0f}s)", flush=True)
        global_pairs = [(lst[0], lst[1]) for pid, lst in sorted(global_pair_map.items()) if len(lst) == 2]
        del global_pair_map; gc.collect()
        mc_tmp = meta_cache_p.with_suffix(".pkl.tmp")
        pickle.dump({
            "train_scaf_cnt": train_scaf_cnt, "val_pids": val_pids,
            "val_pair_flat": val_pair_flat, "global_pairs": global_pairs,
            "train500_recs": train500_recs,
        }, open(mc_tmp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        mc_tmp.replace(meta_cache_p)

    torch.manual_seed(seed); np.random.seed(seed)
    mdl = Truth12QuantumTSRRKMQET(n_grid=32, rc_dim=448, delta_eint_cap=delta_eint_cap).to(device)
    # Optional zero-shot physical clock audit using Truth1.1's gas-phase T_src / IVR / P(E|M) scalars with ZERO barrier MLP!
    if init_t11_ckpt is not None and init_t11_ckpt.exists():
        t11_sd = torch.load(init_t11_ckpt, map_location=device, weights_only=False)
        # Copy ONLY global physical clock/temperature/IVR scalars, keep `ts_eint_mlp` & `d0_barrier_mlp` zero-initialized!
        scalar_keys = [k for k in t11_sd if not k.startswith(("ts_eint_mlp", "d0_barrier_mlp", "eint_logit", "raw_iso_eint_3"))]
        cur_sd = mdl.state_dict()
        for k in scalar_keys:
            if k in cur_sd and cur_sd[k].shape == t11_sd[k].shape:
                cur_sd[k] = t11_sd[k].clone()
        mdl.load_state_dict(cur_sd)

    @torch.no_grad()
    def eval_val_bench(zero_delta: bool = False):
        mdl.eval()
        def _pred_chunked(recs_l):
            ps, d1es, d1ts = [], [], []
            for st in range(0, len(recs_l), 64):
                bt = collate_super_dag_truth12(recs_l[st : st + 64], device)
                p_c, _, _, d1e, d1t = mdl.forward_super_dag(bt, return_d1_diag=True, force_zero_eint_delta=zero_delta)
                ps.append(p_c.cpu())
                if d1e > 0:
                    d1es.append(d1e); d1ts.append(d1t)
            return torch.cat(ps, dim=0), (float(np.mean(d1es)) if d1es else 0.0), (float(np.mean(d1ts)) if d1ts else 1.0)

        p_va, d1_e, d1_tau = _pred_chunked(va_recs)
        p_be, _, _ = _pred_chunked(be_recs)
        o_va = torch.from_numpy(np.stack([r["obs"] for r in va_recs], axis=0))
        o_be = torch.from_numpy(np.stack([r["obs"] for r in be_recs], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)

        va_rc = s3.batch_rawcos(p_va, o_va).numpy()
        va_wc = s3.batch_wcos(p_va, o_va, mz_cpu).numpy()
        be_rc = s3.batch_rawcos(p_be, o_be).numpy()
        be_wc = s3.batch_wcos(p_be, o_be, mz_cpu).numpy()
        va_bp = int((p_va.argmax(dim=1) == o_va.argmax(dim=1)).sum().item())
        be_bp = int((p_be.argmax(dim=1) == o_be.argmax(dim=1)).sum().item())

        p_vp, _, _ = _pred_chunked(val_pair_flat)
        o_vp = torch.from_numpy(np.stack([r["obs"] for r in val_pair_flat], axis=0))
        pa, pb = p_vp[0::2], p_vp[1::2]
        oa, ob = o_vp[0::2], o_vp[1::2]
        v_pair_acc = float(((s3.batch_wcos(pa, oa, mz_cpu) + s3.batch_wcos(pb, ob, mz_cpu)) > (s3.batch_wcos(pa, ob, mz_cpu) + s3.batch_wcos(pb, oa, mz_cpu))).float().mean().item())

        i_d9 = next((i for i, r in enumerate(be_recs) if r["id"] == "Real_d9_THCO"), -1)
        i_hh = next((i for i, r in enumerate(be_recs) if r["id"] == "Real_HHCH"), -1)
        d9_raw = float(be_rc[i_d9]) if i_d9 >= 0 else 0.0
        d9_sp = (p_be[i_d9].numpy() * 100.0) if i_d9 >= 0 else np.zeros(1000)
        hh_raw = float(be_rc[i_hh]) if i_hh >= 0 else 0.0
        hh_wc = float(be_wc[i_hh]) if i_hh >= 0 else 0.0
        hh_sp = (p_be[i_hh].numpy() * 100.0) if i_hh >= 0 else np.zeros(1000)
        d9_d8_c = 1.0
        if d8_rec is not None and i_d9 >= 0:
            p_d8 = mdl.forward_super_dag(collate_super_dag_truth12([d8_rec], device), force_zero_eint_delta=zero_delta)[0].cpu().numpy()[0] * 100.0
            d9_d8_c = float((d9_sp[296] / max(d9_sp[313], 0.05)) / max(p_d8[296] / max(p_d8[313], 0.05), 1e-4))
        return {
            "unseen300_raw": round(float(va_rc.mean()), 4), "unseen300_wcos": round(float(va_wc.mean()), 4), "unseen300_bp": va_bp,
            "blind50_raw": round(float(be_rc.mean()), 4), "blind50_med_raw": round(float(np.median(be_rc)), 4),
            "blind50_wcos": round(float(be_wc.mean()), 4), "blind50_bp": be_bp,
            "val150_pair_acc_pct": round(100.0 * v_pair_acc, 2),
            "d1_mean_residual_E_eV": round(d1_e, 3), "d1_mean_tau_rem": round(d1_tau, 3),
            "real_d9_raw": round(d9_raw, 4), "real_d9_p356": round(float(d9_sp[355]), 1), "real_d9_p297": round(float(d9_sp[296]), 1), "real_d9_p314": round(float(d9_sp[313]), 1),
            "d9_d8_contrast": round(d9_d8_c, 2),
            "real_hhch_raw": round(hh_raw, 4), "real_hhch_wcos": round(hh_wc, 4),
            "real_hhch_p330": round(float(hh_sp[329]), 1), "real_hhch_p315": round(float(hh_sp[314]), 1),
            "real_hhch_p287": round(float(hh_sp[286]), 1), "real_hhch_p260": round(float(hh_sp[259]), 1), "real_hhch_p193": round(float(hh_sp[192]), 1),
        }

    # --- MANDATORY ZERO-SHOT PURE QUANTUM TS AUDIT (`Epoch 0, delta_eint == 0.0`!) ---
    zeroshot_bench = eval_val_bench(zero_delta=True)
    print(
        f"  [EPOCH-0 ZERO-SHOT PURE QUANTUM TS AUDIT (0 spectrum training on Ea!)] "
        f"Val300={zeroshot_bench['unseen300_raw']:.4f} (WCos {zeroshot_bench['unseen300_wcos']:.4f}, BP {zeroshot_bench['unseen300_bp']}) | "
        f"Blind50={zeroshot_bench['blind50_raw']:.4f} (WCos {zeroshot_bench['blind50_wcos']:.4f}, BP {zeroshot_bench['blind50_bp']}/50) | "
        f"Val150={zeroshot_bench['val150_pair_acc_pct']}%",
        flush=True,
    )

    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    start_ep = 1
    best_val = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    resume_p = out_dir / f"last_resume_{tag}.pt"
    if resume and resume_p.exists():
        ck = torch.load(resume_p, map_location=device, weights_only=False)
        mdl.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = int(ck["epoch"]) + 1
        best_val = float(ck["best_val"])
        best_sd = ck["best_sd"]
        print(f"  [RESUMED] Continuing from Ep {start_ep}/{epochs} (best_val={best_val:.4f})", flush=True)

    rng = np.random.default_rng(seed)
    np_m = pairs_per_micro
    n_s_m = max(1, micro_batch - 2 * np_m)

    def _load_fast_singles(sh_idx: int) -> List[dict]:
        with open(fast_shard_paths[sh_idx], "rb") as f:
            return pickle.load(f)

    prefetch_ex = ThreadPoolExecutor(max_workers=1)
    try:
      for ep in range(start_ep, epochs + 1):
        t_ep = time.time()
        mdl.train()
        opt.zero_grad()
        sh_order = [int(x) for x in rng.permutation(len(train_shard_files))]
        rng.shuffle(global_pairs)
        p_ptr, acc_m, n_micro = 0, 0.0, 0

        next_fut = prefetch_ex.submit(_load_fast_singles, sh_order[0]) if sh_order else None
        for idx_sh, si in enumerate(sh_order):
            s_singles = next_fut.result()
            next_fut = prefetch_ex.submit(_load_fast_singles, sh_order[idx_sh + 1]) if (idx_sh + 1 < len(sh_order)) else None
            if not s_singles:
                continue
            rng.shuffle(s_singles)
            s_ptr = 0
            n_b = max(1, len(s_singles) // max(1, n_s_m))
            for _ in range(n_b):
                batch_recs = []
                for _ in range(np_m):
                    pa, pb = global_pairs[p_ptr % len(global_pairs)]
                    batch_recs.extend([pa, pb]); p_ptr += 1
                for _ in range(n_s_m):
                    batch_recs.append(s_singles[s_ptr % len(s_singles)]); s_ptr += 1

                bt = collate_super_dag_truth12(batch_recs, device)
                pr, zr, l_prior = mdl.forward_super_dag(bt)
                l_main = 0.50 * (1.0 - s3.batch_wcos(pr, bt["obs"], mz_t)).mean() + 0.50 * (1.0 - s3.batch_rawcos(pr, bt["obs"])).mean()

                P_a, P_b = pr[0 : 2 * np_m : 2], pr[1 : 2 * np_m : 2]
                O_a, O_b = bt["obs"][0 : 2 * np_m : 2], bt["obs"][1 : 2 * np_m : 2]
                p_an = (P_a.clamp_min(0.0) / (P_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                p_bn = (P_b.clamp_min(0.0) / (P_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                o_an = (O_a.clamp_min(0.0) / (O_a.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                o_bn = (O_b.clamp_min(0.0) / (O_b.max(dim=-1, keepdim=True).values + 1e-8) + 1e-8).sqrt()
                dp, do = p_an - p_bn, o_an - o_bn
                w_d = (do.abs() + 1e-8).pow(0.5) * (mz_t[None, :] >= 29.0).float()
                w_d = w_d / (w_d.sum(dim=-1, keepdim=True) + 1e-8)
                l_dl1 = (w_d * F.smooth_l1_loss(dp, do, beta=0.05, reduction="none")).sum(dim=-1).mean()
                l_mar = 0.5 * (
                    F.relu(0.10 - (s3.batch_wcos(P_a, O_a, mz_t) - s3.batch_wcos(P_a, O_b, mz_t))).mean() +
                    F.relu(0.10 - (s3.batch_wcos(P_b, O_b, mz_t) - s3.batch_wcos(P_b, O_a, mz_t))).mean()
                )
                loss = l_main + iso_weight * (0.45 * l_dl1 + 0.55 * l_mar) + z_reg_w * zr + l_prior
                if not torch.isfinite(loss):
                    opt.zero_grad(); continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                acc_m += float(l_main.item()); n_micro += 1
            del s_singles
        sched.step()
        ep_sec = time.time() - t_ep
        ps_ep = mdl.get_summary()
        imp_la = ps_ep["IMPLIED_logA_1b(thr_8eV)_vs_tight(iso_hi_he_r2b_e4c)"]

        if ep == 1 or ep % 2 == 0 or ep == epochs:
            b10 = eval_val_bench(zero_delta=False)
            vsc = 0.5 * (b10["unseen300_raw"] + b10["unseen300_wcos"]) + 0.05 * (b10["val150_pair_acc_pct"] / 100.0)
            if vsc > best_val:
                best_val = vsc
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                torch.save(best_sd, out_dir / f"Truth12_QTS_{tag}_best.pt")
            print(
                f"  [Truth1.2-QTS] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s) | main={acc_m/max(1,n_micro):.4f} | "
                f"Val300={b10['unseen300_raw']:.4f} (WCos {b10['unseen300_wcos']:.4f}, BP {b10['unseen300_bp']}) "
                f"Blind50={b10['blind50_raw']:.4f} (Med {b10['blind50_med_raw']:.4f}, WCos {b10['blind50_wcos']:.4f}, BP {b10['blind50_bp']}/50) | "
                f"Tsrc={ps_ep['T_src_K']}K imp_logA={imp_la}",
                flush=True,
            )
        else:
            print(f"  [Truth1.2-QTS] Ep {ep:02d}/{epochs} ({ep_sec:.0f}s) | main={acc_m/max(1,n_micro):.4f} | Tsrc={ps_ep['T_src_K']}K", flush=True)

        tmp_r = out_dir / f"last_resume_{tag}.pt.tmp"
        torch.save({"epoch": ep, "model": mdl.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best_val": best_val, "best_sd": best_sd}, tmp_r)
        tmp_r.replace(resume_p)
    finally:
        prefetch_ex.shutdown(wait=False)

    mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mdl.eval()
    b_fin = eval_val_bench(zero_delta=False)
    b_zero_res = eval_val_bench(zero_delta=True)

    def _pred_du(zero_d: bool) -> np.ndarray:
        arr = np.zeros((len(uids_ordered), 1000), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(uids_ordered), 64):
                cu = uids_ordered[st : st + 64]
                bt = collate_super_dag_truth12([du_uid_recs[u] for u in cu], device)
                arr[st : st + len(cu)] = mdl.forward_super_dag(bt, force_zero_eint_delta=zero_d)[0].cpu().numpy()
        return arr

    p_du = _pred_du(False)
    p_du_zero = _pred_du(True)
    z0 = np.zeros(1, dtype=np.float32)
    du_all = s3.eval_du400_all_metrics(p_du, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=True)
    du_zero_all = s3.eval_du400_all_metrics(p_du_zero, z0, z0, du400, real2, uid_to_pos, uid_masses, uid_m0, fixed_var_eps=1e-3, run_diff_diag=False)

    du_standalone = {
        "wcos_top1": du_all["m1_du400_wcos_top1"], "wcos_top1_pct": du_all["m1_du400_wcos_top1_pct"],
        "wcos_top3": du_all["m1_du400_wcos_top3"], "wcos_top5": du_all["m1_du400_wcos_top5"],
        "var_wcos_top1": du_all["m2_var_wcos_top1"], "var_wcos_top1_pct": du_all["m2_var_wcos_top1_pct"],
        "zero_eint_residual_du400_top1": du_zero_all["m1_du400_wcos_top1"],
        "zero_eint_residual_du400_top3": du_zero_all["m1_du400_wcos_top3"],
        "zero_eint_residual_var_wcos_top1": du_zero_all["m2_var_wcos_top1"],
        "loss_counts": du_all["loss_counts"],
        "qet_wins_where_dual_missed": du_all["m6_orthogonality"]["qet_wins_dual_miss"],
        "real2_standalone": [{"name": x["name"], "rank_wcos": x["rank_wcos"], "rank_var_wcos": x["rank_var_wcos"]} for x in du_all["real2"]],
        "diff_formula_diag": du_all.get("diff_formula_diag", {}),
    }

    @torch.no_grad()
    def _eval_slices(recs_l):
        ps_l = [mdl.forward_super_dag(collate_super_dag_truth12(recs_l[st : st + 64], device))[0].cpu() for st in range(0, len(recs_l), 64)]
        pr = torch.cat(ps_l, dim=0)
        obs = torch.from_numpy(np.stack([r["obs"] for r in recs_l], axis=0))
        mz_cpu = torch.arange(1, 1001, dtype=torch.float32)
        rc_np = s3.batch_rawcos(pr, obs).numpy()
        wc_np = s3.batch_wcos(pr, obs, mz_cpu).numpy()
        bp_np = (pr.argmax(dim=1) == obs.argmax(dim=1)).numpy().astype(np.float32)
        buckets = defaultdict(list)
        for i, r in enumerate(recs_l):
            c = train_scaf_cnt.get(r["_scaf"], 0)
            fb = "freq_0x_unseen" if c == 0 else ("freq_1_5x" if c <= 5 else ("freq_6_20x" if c <= 20 else "freq_21p_x"))
            buckets[fb].append(i)
            for sl in r["_slices"]:
                buckets[f"slice_{sl}"].append(i)
        return {bk: {"n": len(idxs), "raw": round(float(rc_np[idxs].mean()), 4), "wcos": round(float(wc_np[idxs].mean()), 4), "bp_pct": round(100.0 * float(bp_np[idxs].mean()), 1)} for bk, idxs in sorted(buckets.items())}

    rare_slices = {"unseen300": _eval_slices(va_recs), "blind50": _eval_slices(be_recs)}
    ps_fin = mdl.get_summary()

    # Paired McNemar head-to-head against Step F R2 (66/400), PhysV2.2 (57/400), and Truth1.1 (57/400) on original v2.3 eval shards
    def _run_mcnemar_ext(ref_preds: np.ndarray, ref_uid_to_pos: dict, ref_label: str) -> dict:
        wn, wr = [], []
        for q in du400:
            obs = q["obs_f16"].astype(np.float32)
            Fo = s3.wcos_feat(obs[None, :], s3.M_AXIS_NP)[0]
            cands = q["cands"]; tik = q["truth_ik"]; iks = [c["ik14"] for c in cands]
            Pn = np.stack([p_du[uid_to_pos[c["uid"]]] if c["uid"] in uid_to_pos else np.zeros(1000, np.float32) for c in cands])
            Pr = np.stack([ref_preds[ref_uid_to_pos[c["uid"]]] if c["uid"] in ref_uid_to_pos else np.zeros(1000, np.float32) for c in cands])
            wn.append(iks[int(np.argmax(s3.wcos_feat(Pn, s3.M_AXIS_NP) @ Fo))] == tik)
            wr.append(iks[int(np.argmax(s3.wcos_feat(Pr, s3.M_AXIS_NP) @ Fo))] == tik)
        an, ar = np.asarray(wn, bool), np.asarray(wr, bool)
        n01 = int((~ar & an).sum()); n10 = int((ar & ~an).sum())
        pv = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if (n01 + n10) > 0 else 1.0
        return {
            f"{ref_label}_top1": int(ar.sum()), "truth12_top1": int(an.sum()),
            "both_win": int((ar & an).sum()), "newly_won": n01, f"lost_vs_{ref_label}": n10,
            "net_gain": int(an.sum() - ar.sum()), "p_value": round(pv, 4), "union": int((ar | an).sum()),
        }

    mcnemar_comparisons = {}
    orig_v23_eval = Path(r"D:\NExtIMS_scale\stepf_v23_out\eval_shards_v2")
    orig_models = Path(r"D:\NExtIMS_scale\stepf_v23_out\models")
    if orig_v23_eval.exists() and orig_models.exists():
        orig_du = {}
        for tf_o in sorted(orig_v23_eval.glob("shard_*_topo.pkl")):
            r_o, _ = t1.load_shard_pair_truth1(tf_o, v3)
            for rx in r_o:
                if rx["_split"] == "du400":
                    orig_du[rx["id"]] = rx
        ouids = sorted(orig_du.keys())
        ou2p = {u: i for i, u in enumerate(ouids)}

        t11_ck = orig_models / "Truth1_QRRKM_v23_truth11_qrrkm_50k_best.pt"
        if t11_ck.exists():
            mt11 = t1.Truth11QuantumRRKMQET(32, 448).to(device)
            mt11.load_state_dict(torch.load(t11_ck, map_location=device, weights_only=False))
            mt11.eval()
            pt11 = np.zeros((len(ouids), 1000), dtype=np.float32)
            with torch.no_grad():
                for st in range(0, len(ouids), 64):
                    cu = ouids[st : st + 64]
                    pt11[st : st + len(cu)] = mt11.forward_super_dag(t1.collate_super_dag_truth1([orig_du[u] for u in cu], device))[0].cpu().numpy()
            mcnemar_comparisons["vs_truth11_57"] = _run_mcnemar_ext(pt11, ou2p, "truth11_57")
            del mt11

        r2_ck = orig_models / "StepF_CleanQET_v23_clean_exactH_r2_50k_best.pt"
        if r2_ck.exists():
            mr2 = cq.CleanPurePhysicsQET(32, 448, loga_prior_w=1e-3).to(device)
            mr2.load_state_dict(torch.load(r2_ck, map_location=device, weights_only=False))
            mr2.eval()
            pr2 = np.zeros((len(ouids), 1000), dtype=np.float32)
            with torch.no_grad():
                for st in range(0, len(ouids), 64):
                    cu = ouids[st : st + 64]
                    pr2[st : st + len(cu)] = mr2.forward_super_dag(cq.collate_super_dag_clean([orig_du[u] for u in cu], device))[0].cpu().numpy()
            mcnemar_comparisons["vs_stepf_r2_66"] = _run_mcnemar_ext(pr2, ou2p, "r2_66")
            del mr2
        del orig_du; gc.collect()

    rep = {
        "tag": tag, "stage": "Stage4_Truth12_QuantumTS_RRKM",
        "delta_eint_cap_eV": delta_eint_cap,
        "epoch0_zeroshot_quantum_ts_bench": zeroshot_bench,
        "final_bench": b_fin,
        "zero_eint_residual_ablation_bench": b_zero_res,
        "du400_standalone": du_standalone,
        "mcnemar_comparisons": mcnemar_comparisons,
        "rare_slices": rare_slices,
        "final_physics": ps_fin,
        "wall_sec": round(time.time() - t0, 1),
    }
    rep_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms") / f"truth_stage4_{tag}_report.json"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== [STAGE 4C TRUTH 1.2 QUANTUM-TS QET-ME FINAL REPORT] ===", flush=True)
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thermots-ckpt", type=str, default=r"D:\NExtIMS_scale\truth_stage4_out\universal_thermotsnet_v30_dim224.pt")
    ap.add_argument("--src-v23-dir", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out")
    ap.add_argument("--dst-ts-dir", type=str, default=r"D:\NExtIMS_scale\truth_stage4_out\v23_thermots_shards")
    ap.add_argument("--pool-pkl", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\stepd2_pool_50351mols.pkl")
    ap.add_argument("--eval-pack", type=str, default=r"D:\NExtIMS_scale\exp_orthoqet\du400_top15_eval_pack.pkl")
    ap.add_argument("--out-models-dir", type=str, default=r"D:\NExtIMS_scale\truth_stage4_out\models")
    ap.add_argument("--init-t11-ckpt", type=str, default=r"D:\NExtIMS_scale\stepf_v23_out\models\Truth1_QRRKM_v23_truth11_qrrkm_50k_best.pt")
    ap.add_argument("--verify-v31-gate1", action="store_true")
    ap.add_argument("--swap-shards", action="store_true")
    ap.add_argument("--train-50k", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--delta-eint-cap", type=float, default=0.25)
    ap.add_argument("--max-train-shards", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tag", type=str, default="v23_truth12_qts_50k")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    l1, ts_net, exact_small = load_thermotsnet(args.thermots_ckpt, device)

    if args.smoke_test:
        sm = [
            {"key": "sm:pb", "id": "propylbenzene", "smi": "CCCc1ccccc1"},
            {"key": "sm:d9", "id": "Real_d9_THCO", "smi": "CCCCCc1cc(OC(C)=O)c2[C@@H]3C=C(C)CC[C@H]3C(C)(C)Oc2c1"},
            {"key": "sm:hh", "id": "Real_HHCH", "smi": "CCCCCCc1cc(O)c2[C@@H]3C[C@H](C)CC[C@H]3C(C)(C)Oc2c1"},
        ]
        t_sm = time.time()
        out_sm, tl_sm = build_v31_masses_batch(sm, l1, ts_net, exact_small, device, pool_ex=None)
        pb_m = out_sm["propylbenzene"]["masses"]
        print(f"  [SMOKE v3.1] 3 mols in {time.time()-t_sm:.2f}s | pb(91,65,39)={(91 in pb_m, 65 in pb_m, 39 in pb_m)} | telem={tl_sm}", flush=True)
        # Also smoke-test `_reconstruct_mol_species_v23_ts` + `Truth12QuantumTSRRKMQET` fwd+bwd on 4 molecules from eval shard 0!
        ef0_t = Path(args.src_v23_dir) / "eval_shards_v2" / "shard_000_topo.pkl"
        ef0_e = Path(args.src_v23_dir) / "eval_shards_v2" / "shard_000_etheta.pkl"
        tdb = pickle.load(open(ef0_t, "rb"))
        edb = pickle.load(open(ef0_e, "rb"))
        sample_keys = list(tdb.keys())[:4]
        recs4 = []
        for sk in sample_keys:
            td, ed = tdb[sk], edb[sk]
            _, _, _, eft, d0ft, _ = _reconstruct_mol_species_v23_ts((sk, td["smi"], td["nodes"], td["edges"]))
            ed_c = dict(ed)
            ed_c["edge_eint_qm"] = ts_net(torch.from_numpy(eft).to(device), torch.from_numpy(ed["edge_rc_emb"]).to(device)).cpu().numpy()
            ed_c["d0_eint_qm"] = np.full((len(d0ft),), 1.4, dtype=np.float32)
            recs4.append(prepare_cpu_record_truth12(td, ed_c, v3))
        bt4 = collate_super_dag_truth12(recs4, device)
        m12 = Truth12QuantumTSRRKMQET(32, 448, delta_eint_cap=0.25).to(device)
        pr4, zr4, lp4 = m12.forward_super_dag(bt4)
        (pr4.sum() + zr4 + lp4).backward()
        print(f"  [SMOKE Truth1.2] B=4 fwd+bwd OK! edge_eint_qm mean={float(bt4['edges_by_depth'][0]['eint_qm'].mean()):.3f} eV", flush=True)
        return

    if args.verify_v31_gate1:
        t0 = time.time()
        pool = pickle.load(open(args.pool_pkl, "rb"))
        epack = pickle.load(open(args.eval_pack, "rb"))
        be50, du400, real2 = pool["bench50"], epack["du400"], epack["real2"]
        mol_items, seen_ids = [], set()
        for r in be50:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"]); mol_items.append({"key": f"be:{r['id']}", "id": r["id"], "smi": r["smi"]})
        for rq in real2:
            for c in rq["cands"]:
                if c["uid"] not in seen_ids:
                    seen_ids.add(c["uid"]); mol_items.append({"key": f"re:{c['uid']}", "id": c["uid"], "smi": c["smi"]})
        for r in du400:
            cands = r["cands"]
            ti = next((ci for ci, c in enumerate(cands) if c["ik14"] == r["truth_ik"]), -1)
            if ti < 0: continue
            tf = cands[ti]["formula"]
            for ci, c in enumerate(cands):
                if ci == ti or c["formula"] == tf:
                    if c["uid"] not in seen_ids:
                        seen_ids.add(c["uid"]); mol_items.append({"key": f"du:{c['uid']}", "id": c["uid"], "smi": c["smi"]})

        print(f"=== [DAG v3.1 Quantum-TS-Pruned + In-Flight Daughter Relax Gate-1 Audit ({len(mol_items):,} mols)] ===", flush=True)
        v31_info = {}
        agg_tl = Counter()
        mp_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
            for st in range(0, len(mol_items), 200):
                tb = time.time()
                part, tl = build_v31_masses_batch(mol_items[st : st + 200], l1, ts_net, exact_small, device, pool_ex=ex)
                v31_info.update(part)
                for kt, vt in tl.items():
                    agg_tl[kt] += int(vt)
                print(f"  [v3.1 Build] {min(st+200, len(mol_items)):,}/{len(mol_items):,} ({time.time()-tb:.1f}s) | telem={dict(agg_tl)}", flush=True)
        m_v31 = s3a.eval_exact_cohort_metrics(v31_info, be50, du400, real2)
        m_v31["schema_version"] = SCHEMA_VERSION_V31
        prev_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\truth_stage3_v30_gate1_report.json")
        prev_r = json.loads(prev_p.read_text(encoding="utf-8")) if prev_p.exists() else {}
        rep_g1 = {
            "baseline_v23": prev_r.get("baseline_v23_on_etheta_v21", {}),
            "unpruned_ts_v30": prev_r.get("upgraded_v30_on_etheta_v21", {}),
            "quantum_ts_v31": m_v31,
            "v31_telemetry": dict(agg_tl),
            "wall_sec": round(time.time() - t0, 1),
        }
        out_g1 = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\truth_stage4_v31_gate1_report.json")
        out_g1.write_text(json.dumps(rep_g1, indent=2), encoding="utf-8")
        print(json.dumps(rep_g1, indent=2), flush=True)

    if args.swap_shards:
        swap_shards_to_thermotsnet(
            Path(args.src_v23_dir), Path(args.dst_ts_dir), l1, ts_net, exact_small, device,
            workers=args.workers, max_train_shards=args.max_train_shards, resume=args.resume,
        )

    if args.train_50k:
        del l1, ts_net
        torch.cuda.empty_cache()
        train_and_eval_truth12(
            data_dir=Path(args.dst_ts_dir), eval_pack_path=Path(args.eval_pack),
            out_dir=Path(args.out_models_dir), tag=args.tag, delta_eint_cap=args.delta_eint_cap,
            max_train_shards=args.max_train_shards, epochs=args.epochs,
            init_t11_ckpt=Path(args.init_t11_ckpt), resume=args.resume,
        )


if __name__ == "__main__":
    main()
