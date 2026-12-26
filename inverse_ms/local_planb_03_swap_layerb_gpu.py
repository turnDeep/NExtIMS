r"""
Step D-3 Plan B-3: Non-Destructive GPU Layer B (`_etheta.pkl`) Swapper for `E_theta v2`:
  - NEVER modifies or overwrites `D:\NExtIMS_scale\stepd2_v2_out`!
  - Outputs new `shard_XXX_etheta.pkl` files into `D:\NExtIMS_scale\stepd2_v2_etheta2_out\`
    (`train_shards_v2/` and `eval_shards_v2/`), and shares `shard_XXX_topo.pkl` via zero-byte NTFS hardlinks (`os.link`)!
  - Reconstructs exact `LightSpecies` ONLY for kept `src` nodes in each frozen `shard_XXX_topo.pkl`
    using multi-core CPU (`ProcessPoolExecutor`), then runs GPU megabatch `UniversalSpeciesThermoNet v2`
    to recompute `node_e_theta`, `edge_de`, `edge_ie_diff`, `edge_rc_emb (fp16)`, and `mol_ctx (fp16)`.
  - Atomic per-shard save + `--resume` auto-skip.
"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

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
import phase0_lightweight_dag_gate as p0
import stepd2_v2_dag_builder as b2


def _reconstruct_mol_species(task: Tuple[str, str, List[dict], List[dict]]) -> Tuple[str, Dict[str, dict], Dict[int, np.ndarray]]:
    """
    Worker: Given `(mol_key, smi, nodes, edges)` from a frozen Layer A `_topo.pkl`,
    deterministically reconstruct `l1_dict` for every kept species (`nodes`, `neut_wl_key`, `opp_ion_key`, `opp_neut_key`)
    and `adj` for every kept `nid` (needed for 2-hop reaction-center pooling).
    """
    mkey, smi, nodes, edges = task
    root = p0.smiles_to_light_species(smi, chrg=1)
    if root is None:
        return mkey, {}, {}

    needed_node_keys = {nd["wl_key"]: nid for nid, nd in enumerate(nodes)}
    sp_by_nid: Dict[int, p0.LightSpecies] = {0: root}
    l1_dicts: Dict[str, dict] = {root.wl_key: root.to_l1_dict()}

    # Depth-0 isomers (if any non-root Depth-0 nodes exist)
    d0_needed = {nd["wl_key"]: nid for nid, nd in enumerate(nodes) if nid > 0 and nd["depth"] == 0}
    if d0_needed:
        isos = b2.enumerate_depth0_isomers_v2(root, max_hshift=12, max_ro=14)
        for iso, _, _ in isos:
            if iso.wl_key in d0_needed:
                nid = d0_needed[iso.wl_key]
                sp_by_nid[nid] = iso
                if iso.wl_key not in l1_dicts:
                    l1_dicts[iso.wl_key] = iso.to_l1_dict()

    # Group outgoing edges by src_nid and depth
    edges_by_depth_src = defaultdict(list)
    for e in edges:
        edges_by_depth_src[(int(e["depth"]), int(e["src"]))].append(e)

    # Depth 0->1, 1->2, 2->3 deterministic replay ONLY on kept src nodes
    for depth in (0, 1, 2):
        max_e = 280 if depth == 0 else (200 if depth == 1 else 180)
        src_nids = sorted({src for (d, src) in edges_by_depth_src.keys() if d == depth})
        for src_nid in src_nids:
            sp_src = sp_by_nid.get(src_nid)
            if sp_src is None:
                continue
            es_here = edges_by_depth_src[(depth, src_nid)]
            want_pairs = {(nodes[e["dst"]]["wl_key"], e["neut_wl_key"]): e for e in es_here}
            cands = p0.enumerate_primitives(sp_src, max_edges=max_e)
            for tup in cands:
                s_ion, s_neut = tup[1], tup[2]
                pk = (s_ion.wl_key, s_neut.wl_key)
                if pk in want_pairs:
                    e = want_pairs[pk]
                    dst_nid = int(e["dst"])
                    if dst_nid not in sp_by_nid:
                        sp_by_nid[dst_nid] = s_ion
                    for sx in (s_ion, s_neut):
                        if sx.wl_key not in l1_dicts:
                            l1_dicts[sx.wl_key] = sx.to_l1_dict()
                    oik, onk = e.get("opp_ion_key", ""), e.get("opp_neut_key", "")
                    if oik and oik not in l1_dicts:
                        opp_i = p0.LightSpecies(s_neut.z, s_neut.adj, s_neut.h, s_neut.arom, chrg=1)
                        l1_dicts[opp_i.wl_key] = opp_i.to_l1_dict()
                    if onk and onk not in l1_dicts:
                        opp_n = p0.LightSpecies(s_ion.z, s_ion.adj, s_ion.h, s_ion.arom, chrg=0)
                        l1_dicts[opp_n.wl_key] = opp_n.to_l1_dict()

    adj_by_nid = {nid: sp.adj for nid, sp in sp_by_nid.items()}
    return mkey, l1_dicts, adj_by_nid


def link_or_copy_topo(src_topo: Path, dst_topo: Path):
    if dst_topo.exists():
        return
    try:
        os.link(src_topo, dst_topo)
    except OSError:
        shutil.copy2(src_topo, dst_topo)


@torch.no_grad()
def swap_one_shard(
    src_topo: Path,
    src_etheta: Path,
    dst_dir: Path,
    l1_model: torch.nn.Module,
    device: torch.device,
    pool_ex: ProcessPoolExecutor,
    batch_size: int = 512,
    resume: bool = True,
) -> dict:
    dst_topo = dst_dir / src_topo.name
    dst_etheta = dst_dir / src_etheta.name
    link_or_copy_topo(src_topo, dst_topo)

    if resume and dst_etheta.exists():
        return {"shard": src_etheta.name, "status": "skipped"}

    t0 = time.time()
    topo_db = pickle.load(open(src_topo, "rb"))
    old_et_db = pickle.load(open(src_etheta, "rb"))

    tasks = [(k, td["smi"], td["nodes"], td["edges"]) for k, td in topo_db.items()]
    all_l1: Dict[str, dict] = {}
    adj_maps: Dict[str, Dict[int, np.ndarray]] = {}

    for mkey, l1_d, adj_m in pool_ex.map(_reconstruct_mol_species, tasks, chunksize=8):
        adj_maps[mkey] = adj_m
        for wk, ld in l1_d.items():
            if wk not in all_l1:
                all_l1[wk] = ld

    t_cpu = time.time() - t0
    t1 = time.time()
    e_map, h_map = b2._gpu_score_dict_megabatch(l1_model, all_l1, device, batch_size=batch_size)
    t_gpu = time.time() - t1

    new_et_db = {}
    n_edges_tot, n_edges_hit = 0, 0
    for k, td in topo_db.items():
        old_e = old_et_db[k]
        nodes, edges = td["nodes"], td["edges"]
        adj_m = adj_maps.get(k, {})

        # Node energies
        node_e = old_e["node_e_theta"].astype(np.float32).copy()
        for nid, nd in enumerate(nodes):
            wk = nd["wl_key"]
            if wk in e_map:
                node_e[nid] = float(e_map[wk])

        # Edge dE, ie_diff, rc_emb
        edge_de = old_e["edge_de"].astype(np.float32).copy()
        edge_ie = old_e["edge_ie_diff"].astype(np.float32).copy()
        edge_rc = old_e["edge_rc_emb"].copy()

        for ei, e in enumerate(edges):
            n_edges_tot += 1
            src_nid, dst_nid = int(e["src"]), int(e["dst"])
            sk, ik, nk = nodes[src_nid]["wl_key"], nodes[dst_nid]["wl_key"], e["neut_wl_key"]
            if (sk in e_map) and (ik in e_map) and (nk in e_map):
                edge_de[ei] = float(e_map[ik] + e_map[nk] - e_map[sk])
                n_edges_hit += 1
                oik, onk = e.get("opp_ion_key", ""), e.get("opp_neut_key", "")
                if oik and onk and (oik in e_map) and (onk in e_map):
                    edge_ie[ei] = float((e_map[oik] + e_map[onk]) - (e_map[ik] + e_map[nk]))
                if (sk in h_map) and (ik in h_map) and (src_nid in adj_m) and (dst_nid in adj_m):
                    hs = p0._pool_rc_2hop(h_map[sk].astype(np.float32), adj_m[src_nid], e["rc_src"])
                    hi = p0._pool_rc_2hop(h_map[ik].astype(np.float32), adj_m[dst_nid], e["rc_ion"])
                    edge_rc[ei] = np.concatenate([hs, hi], axis=0).astype(np.float16)

        root_wk = nodes[0]["wl_key"]
        if root_wk in h_map:
            mol_ctx = h_map[root_wk].astype(np.float32).mean(axis=0).astype(np.float16)
        else:
            mol_ctx = old_e["mol_ctx"]

        new_et_db[k] = {
            "node_e_theta": node_e,
            "edge_de": edge_de,
            "edge_ie_diff": edge_ie,
            "edge_rc_emb": edge_rc,
            "mol_ctx": mol_ctx,
        }

    tmp_p = dst_dir / f"{src_etheta.name}.tmp"
    with open(tmp_p, "wb") as f:
        pickle.dump(new_et_db, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_p, dst_etheta)

    hit_pct = 100.0 * n_edges_hit / max(n_edges_tot, 1)
    del topo_db, old_et_db, new_et_db, all_l1, e_map, h_map, adj_maps
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "shard": src_etheta.name,
        "status": "swapped",
        "mols": len(tasks),
        "edge_hit_pct": round(hit_pct, 2),
        "cpu_s": round(t_cpu, 1),
        "gpu_s": round(t_gpu, 1),
        "tot_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", type=str, default=r"D:\NExtIMS_scale\stepd2_v2_out")
    ap.add_argument("--dst-root", type=str, default=r"D:\NExtIMS_scale\stepd2_v2_etheta2_out")
    ap.add_argument("--l1-v2-ckpt", type=str, default=r"D:\NExtIMS_scale\stepd3_planb_out\universal_species_thermonet_v2_dim224.pt")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Plan B-3: Non-Destructive GPU Layer B Swap (E_theta v2) on {device} | workers={args.workers}] ===", flush=True)

    ck = torch.load(args.l1_v2_ckpt, map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=224, n_layers=6, dropout=0.12).to(device)
    l1.load_state_dict(ck["state_dict"], strict=True)
    l1.eval()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sub in ("eval_shards_v2", "train_shards_v2"):
            s_dir = src_root / sub
            d_dir = dst_root / sub
            d_dir.mkdir(parents=True, exist_ok=True)
            topo_files = sorted(s_dir.glob("shard_*_topo.pkl"))
            print(f"\n--- [{sub}: {len(topo_files)} shards] ---", flush=True)
            for tf in topo_files:
                ef = s_dir / tf.name.replace("_topo.pkl", "_etheta.pkl")
                if not ef.exists():
                    continue
                st = swap_one_shard(tf, ef, d_dir, l1, device, ex, batch_size=args.batch_size, resume=args.resume)
                print(f"  {st}", flush=True)

    print(f"\n=== Plan B-3 DONE in {(time.time()-t0)/60:.1f} min -> {dst_root} ===", flush=True)


if __name__ == "__main__":
    main()
