r"""
Idempotent 1-Time Quantum Reference Patch for Already-Built `v2.3` Shards (`D:\NExtIMS_scale\stepf_v23_out`):
  - Exact AIMNet2-NSE (wB97M-D3) 4-model ensemble isolated `H•` energy = `-13.665358 eV`
  - `UniversalSpeciesThermoNet v2.1` molecule-bonded H reference `atomic_ref[0]` = `-15.818483 eV`
  - Exact quantum binding energy `E_bind(H•) = E_tot(H•) - atomic_ref[0] = +2.153125 eV` (NOT `0.0 eV`!)
  - Atomically adds `+2.153125 eV` to `edge_de[i]` for every edge with `neut_wl_key == "__H_RADICAL_NEUTRAL__"`
    in `eval_shards_v2` (3 shards) and `train_shards_v2` (20 shards), recording `"h_radical_ebind_patched_eV": 2.153125`
    in `manifest.json` so it can NEVER be double-applied!
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

H_KEY = "__H_RADICAL_NEUTRAL__"
H_EBIND_EV = 2.153125


def patch_dir(shard_dir: Path):
    man_p = shard_dir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
    if abs(float(man.get("h_radical_ebind_patched_eV", 0.0)) - H_EBIND_EV) < 1e-6:
        print(f"  [SKIP] {shard_dir} already patched to +{H_EBIND_EV} eV!", flush=True)
        return

    t0 = time.time()
    n_sh, n_h_edges, n_tot_edges = 0, 0, 0
    for tf in sorted(shard_dir.glob("shard_*_topo.pkl")):
        ef = tf.parent / tf.name.replace("_topo.pkl", "_etheta.pkl")
        if not ef.exists():
            continue
        tp = pickle.load(open(tf, "rb"))
        ep = pickle.load(open(ef, "rb"))
        for k, td in tp.items():
            if k not in ep:
                continue
            des = np.asarray(ep[k]["edge_de"], dtype=np.float32).copy()
            edges = td["edges"]
            n_tot_edges += len(edges)
            changed = False
            for i, e in enumerate(edges):
                if e.get("neut_wl_key") == H_KEY:
                    des[i] += H_EBIND_EV
                    n_h_edges += 1
                    changed = True
            if changed:
                ep[k]["edge_de"] = des
        ef_tmp = ef.with_suffix(".pkl.tmp")
        with open(ef_tmp, "wb") as f:
            pickle.dump(ep, f, protocol=pickle.HIGHEST_PROTOCOL)
        ef_tmp.replace(ef)
        n_sh += 1
        print(f"  Patched {ef.name} ({n_sh} done, {time.time()-t0:.1f}s)", flush=True)

    man["h_radical_ebind_patched_eV"] = H_EBIND_EV
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"=== Completed {shard_dir}: {n_sh} shards | {n_h_edges:,}/{n_tot_edges:,} H• edges shifted +{H_EBIND_EV} eV in {time.time()-t0:.1f}s ===", flush=True)


def main():
    root = Path(r"D:\NExtIMS_scale\stepf_v23_out")
    for sub in ("eval_shards_v2", "train_shards_v2"):
        d = root / sub
        if d.exists():
            patch_dir(d)


if __name__ == "__main__":
    main()
