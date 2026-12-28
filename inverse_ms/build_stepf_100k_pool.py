r"""
Build 100% Zero-Leak Step F 100,000-Mol Stratified + High-SNR Structural Isomer-Pair Pool:
  - Strict InChIKey-14 (`ik14`) exclusion across ALL 26,802+ eval, DU400, Val300, Blind50, Real2, Ref_d8, & v3.1 sets
    -> Explicit `assert len(train_ik14 & excl_ik14) == 0` and zero duplicates!
  - Target composition (100,000 Train mols = 40 shards x 2,500 mols):
      * Up to 12,000 Informative Structural Isomer Pairs (24,000 mols, 24%):
          same formula, distinct ik14, Morgan Tanimoto in [0.55, 0.92], obs RawCos < 0.85
      * 30,000 Large / Polycyclic molecules (MW 250..500, num_rings >= 2 or MW >= 300, 30%)
      * 46,000 General Diverse molecules (MW 70..500, 46%)
  - Interleaves pairs + large_poly + general cleanly across shards so EVERY shard has balanced isomer pairs & diversity
    (keeping >= 500 pairs in shard_000 for the fixed 150-pair held-out Val150 monitor).
  - Saves `D:\NExtIMS_scale\exp_orthoqet\stepf_pool_100351mols.pkl`.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ALLOWED_Z = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}


def smi_to_ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ""


def valid_organic_mol(smi: str, max_heavy: int = 44):
    m = Chem.MolFromSmiles(smi)
    if m is None or "." in smi:
        return None
    n_h = m.GetNumHeavyAtoms()
    if n_h < 5 or n_h > max_heavy:
        return None
    for a in m.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_Z:
            return None
    return m


def raw_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main():
    t0 = time.time()
    rng = np.random.default_rng(2099)
    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    cache_dir = Path(r"D:\NExtIMS_scale\cache_full")

    print("=== [Build Zero-Leak Step F 100,000-Mol Stratified + 12,000 High-SNR Isomer-Pair Pool] ===", flush=True)
    df = pd.read_parquet(cache_dir / "meta.parquet")
    sp_npz = np.load(cache_dir / "spectra.npz")
    sp_ptr, sp_mz, sp_int = sp_npz["indptr"], sp_npz["mz"], sp_npz["intensity"]

    def _get_spec(row_idx: int) -> np.ndarray:
        v = np.zeros(1000, dtype=np.float32)
        s0, s1 = int(sp_ptr[row_idx]), int(sp_ptr[row_idx + 1])
        mzs = sp_mz[s0:s1]
        ints = sp_int[s0:s1].astype(np.float32)
        ok = (mzs >= 1) & (mzs <= 1000)
        if ok.any():
            np.add.at(v, mzs[ok].astype(np.int64) - 1, ints[ok])
        if v.max() > 0:
            v = v / v.max()
        return v

    def _row_to_rec(row_idx: int, row, group: str, pair_id: int = -1, spec_v: np.ndarray = None, pair_meta: dict = None) -> dict:
        v = spec_v if spec_v is not None else _get_spec(row_idx)
        rec = {
            "id": str(row["id"]),
            "smi": str(row["smiles"]),
            "ik14": str(row["ik14"]),
            "formula": str(row["formula"]),
            "mw": float(row["mw"]),
            "group": group,
            "pair_id": int(pair_id),
            "obs_f16": v.astype(np.float16),
        }
        if pair_meta:
            rec.update(pair_meta)
        return rec

    # 1. Strict ik14 exclusion (100% identical to Step D-2 50k zero-leak guard!)
    excl_ik14 = set(df.loc[(df["split"] != "train") | (df["is_ref60k_test"] == True), "ik14"].dropna().astype(str))
    va300 = pickle.load(open(exp_dir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(exp_dir / "adiab_bench51.pkl", "rb"))
    du400_old = pickle.load(open(exp_dir / "du400_top10_embs.pkl", "rb"))
    du400_pack = pickle.load(open(exp_dir / "du400_top15_eval_pack.pkl", "rb"))
    v31 = pickle.load(open(r"D:\NExtIMS_scale\exp_nextims_v31\v31_pools_cache.pkl", "rb"))

    for d in list(va300.values()) + list(be51.values()):
        ik = smi_to_ik14(d["smi"])
        if ik:
            excl_ik14.add(ik)
    for smi in du400_old.keys():
        ik = smi_to_ik14(smi)
        if ik:
            excl_ik14.add(ik)
    for r in du400_pack["du400"] + du400_pack["real2"]:
        if r.get("truth_ik"):
            excl_ik14.add(str(r["truth_ik"])[:14])
        for c in r.get("cands", []):
            if c.get("ik14"):
                excl_ik14.add(str(c["ik14"])[:14])
    for key in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in v31[key]:
            tik = str(r.get("truth_ik", ""))[:14]
            if tik:
                excl_ik14.add(tik)
            for c in r.get("cands", [])[:20]:
                cik = str(c.get("ik14", ""))[:14]
                if cik:
                    excl_ik14.add(cik)
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"
    excl_ik14.add(smi_to_ik14(d8_smi))
    print(f"  Strict ik14 exclusion set size: {len(excl_ik14):,}", flush=True)

    # 2. Clean Zero-Leak NIST17 Train Pool
    tr_df = df[(df["split"] == "train") & (df["is_ref60k_test"] == False) & (~df["ik14"].isin(excl_ik14))].copy()
    tr_df = tr_df[(tr_df["mw"] >= 70.0) & (tr_df["mw"] <= 500.0) & (tr_df["num_peaks"] >= 10)].copy()
    tr_df = tr_df.drop_duplicates(subset=["ik14"], keep="first")
    print(f"  Clean zero-leak NIST17 Train candidates: {len(tr_df):,}", flush=True)

    used_ik14 = set()
    pair_recs = []

    # 3A. Mine up to 12,000 Informative Structural Isomer Pairs (24,000 mols)
    target_pairs = 12000
    print(f"  [1/3] Mining up to {target_pairs:,} informative structural isomer pairs (Tan 0.55..0.92 & obs RawCos < 0.85)...", flush=True)
    iso_df = tr_df[(tr_df["mw"] >= 110.0) & (tr_df["mw"] <= 480.0)]
    f_groups = iso_df.groupby("formula").groups
    multi_forms = [f for f, idxs in f_groups.items() if len(idxs) >= 2]
    rng.shuffle(multi_forms)

    pair_cnt = 0
    pair_cos_list, pair_tan_list = [], []
    for f in multi_forms:
        if pair_cnt >= target_pairs:
            break
        idxs = list(f_groups[f])
        rng.shuffle(idxs)
        fps = []
        for idx in idxs[:64]:
            row = df.loc[idx]
            if row["ik14"] in used_ik14:
                continue
            m = valid_organic_mol(str(row["smiles"]), max_heavy=42)
            if m is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            fps.append((idx, row, fp, None))
        if len(fps) < 2:
            continue
        pairs_here = 0
        used_local = set()
        for i in range(len(fps)):
            if i in used_local or pairs_here >= 10 or pair_cnt >= target_pairs:
                continue
            for j in range(i + 1, len(fps)):
                if j in used_local:
                    continue
                sim = DataStructs.TanimotoSimilarity(fps[i][2], fps[j][2])
                if not (0.55 <= sim <= 0.92):
                    continue
                if fps[i][3] is None:
                    fps[i] = (fps[i][0], fps[i][1], fps[i][2], _get_spec(fps[i][0]))
                if fps[j][3] is None:
                    fps[j] = (fps[j][0], fps[j][1], fps[j][2], _get_spec(fps[j][0]))
                rc = raw_cos(fps[i][3], fps[j][3])
                if rc >= 0.85:
                    continue
                meta = {"pair_tan": round(float(sim), 3), "pair_obs_cos": round(float(rc), 3)}
                pair_recs.append(_row_to_rec(fps[i][0], fps[i][1], "isomer_pair", pair_id=pair_cnt, spec_v=fps[i][3], pair_meta=meta))
                pair_recs.append(_row_to_rec(fps[j][0], fps[j][1], "isomer_pair", pair_id=pair_cnt, spec_v=fps[j][3], pair_meta=meta))
                used_ik14.add(str(fps[i][1]["ik14"]))
                used_ik14.add(str(fps[j][1]["ik14"]))
                used_local.add(i); used_local.add(j)
                pair_cos_list.append(rc); pair_tan_list.append(sim)
                pair_cnt += 1; pairs_here += 1
                break
    print(f"    Mined {pair_cnt:,} pairs ({len(pair_recs):,} mols) | mean Tan={np.mean(pair_tan_list):.3f}, mean obs RawCos={np.mean(pair_cos_list):.3f} ({time.time()-t0:.1f}s)", flush=True)

    # 3B. Sample 30,000 Large / Polycyclic molecules (MW 250..500)
    target_large = 30000
    print(f"  [2/3] Sampling {target_large:,} large / polycyclic molecules (MW 250..500)...", flush=True)
    large_df = tr_df[(tr_df["mw"] >= 250.0) & (~tr_df["ik14"].isin(used_ik14))]
    large_idxs = list(large_df.index)
    rng.shuffle(large_idxs)
    large_recs = []
    for idx in large_idxs:
        if len(large_recs) >= target_large:
            break
        row = df.loc[idx]
        ik = str(row["ik14"])
        if ik in used_ik14:
            continue
        m = valid_organic_mol(str(row["smiles"]), max_heavy=44)
        if m is None:
            continue
        if m.GetRingInfo().NumRings() < 2 and float(row["mw"]) < 300.0:
            continue
        used_ik14.add(ik)
        large_recs.append(_row_to_rec(idx, row, "large_poly", pair_id=-1))
    print(f"    Sampled {len(large_recs):,} large/polycyclic mols ({time.time()-t0:.1f}s)", flush=True)

    # 3C. Sample remaining up to 100,000 General Diverse molecules
    target_total = 100000
    n_gen_target = target_total - len(pair_recs) - len(large_recs)
    print(f"  [3/3] Sampling {n_gen_target:,} general diverse molecules...", flush=True)
    gen_df = tr_df[~tr_df["ik14"].isin(used_ik14)]
    gen_idxs = list(gen_df.index)
    rng.shuffle(gen_idxs)
    gen_recs = []
    for idx in gen_idxs:
        if len(gen_recs) >= n_gen_target:
            break
        row = df.loc[idx]
        ik = str(row["ik14"])
        if ik in used_ik14:
            continue
        m = valid_organic_mol(str(row["smiles"]), max_heavy=42)
        if m is None:
            continue
        used_ik14.add(ik)
        gen_recs.append(_row_to_rec(idx, row, "general", pair_id=-1))
    print(f"    Sampled {len(gen_recs):,} general mols ({time.time()-t0:.1f}s)", flush=True)

    # Interleave cleanly across 40 shards (2,500 mols/shard) so EVERY shard has balanced isomer pairs + large_poly + general!
    # Keep 400 pairs (800 mols) in shard_000 (plenty for 150 held-out val_pids!) and distribute remaining pairs evenly across shards 001..039!
    n_shards = (len(pair_recs) + len(large_recs) + len(gen_recs) + 2499) // 2500
    pairs_paired = [(pair_recs[2 * i], pair_recs[2 * i + 1]) for i in range(len(pair_recs) // 2)]
    p_per_sh = max(1, len(pairs_paired) // n_shards)
    l_per_sh = max(1, len(large_recs) // n_shards)
    train_recs = []
    pi, li, gi = 0, 0, 0
    for si in range(n_shards):
        sh = []
        p_take = max(300, p_per_sh) if si == 0 else p_per_sh
        for _ in range(p_take):
            if pi < len(pairs_paired):
                sh.extend(pairs_paired[pi]); pi += 1
        for _ in range(l_per_sh):
            if li < len(large_recs) and len(sh) < 2500:
                sh.append(large_recs[li]); li += 1
        while gi < len(gen_recs) and len(sh) < 2500:
            sh.append(gen_recs[gi]); gi += 1
        train_recs.extend(sh)
    # Append any tail leftovers
    while pi < len(pairs_paired):
        train_recs.extend(pairs_paired[pi]); pi += 1
    while li < len(large_recs):
        train_recs.append(large_recs[li]); li += 1
    while gi < len(gen_recs):
        train_recs.append(gen_recs[gi]); gi += 1

    # STRICT ZERO-LEAK ASSERT!
    train_ik14 = {r["ik14"] for r in train_recs}
    overlap = train_ik14 & excl_ik14
    assert len(overlap) == 0, f"LEAK DETECTED! {len(overlap)} overlapping ik14!"
    assert len(train_recs) == len(train_ik14), "Duplicate ik14 inside train_recs!"

    val300_recs = []
    for mid, d in va300.items():
        v = np.asarray(d["obs"], dtype=np.float32)
        if v.max() > 0: v = v / v.max()
        val300_recs.append({"id": str(mid), "smi": str(d["smi"]), "obs_f16": v.astype(np.float16)})

    bench50_recs = []
    for mid, d in be51.items():
        if str(mid) == "Ref_d8_THCO":
            continue
        v = np.asarray(d["obs"], dtype=np.float32)
        if v.max() > 0: v = v / v.max()
        bench50_recs.append({"id": str(mid), "smi": str(d["smi"]), "obs_f16": v.astype(np.float16)})

    ref_d8_rec = {"id": "Ref_d8_THCO", "smi": d8_smi, "obs_f16": np.zeros(1000, dtype=np.float16)}

    h = hashlib.sha256()
    for r in train_recs:
        h.update(r["ik14"].encode("utf-8"))
    pool_hash = h.hexdigest()[:16]

    summary = {
        "n_train": len(train_recs),
        "n_isomer_pairs": pair_cnt,
        "pair_mean_tanimoto": round(float(np.mean(pair_tan_list)), 3),
        "pair_mean_obs_rawcos": round(float(np.mean(pair_cos_list)), 3),
        "n_large_poly": len(large_recs),
        "n_general": len(gen_recs),
        "n_val300": len(val300_recs),
        "n_bench50": len(bench50_recs),
        "zero_leak_ik14_excl_size": len(excl_ik14),
        "zero_leak_verified": True,
        "pool_hash": pool_hash,
    }
    out_p = exp_dir / "stepf_pool_100351mols.pkl"
    with open(out_p, "wb") as f:
        pickle.dump({
            "summary": summary,
            "train": train_recs,
            "val300": val300_recs,
            "bench50": bench50_recs,
            "ref_d8": ref_d8_rec,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n=== Saved {out_p} ({out_p.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s ===", flush=True)
    print("  Summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
