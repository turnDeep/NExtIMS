r"""
Build 100% Zero-Leak Stratified + Same-Formula High-Tanimoto Isomer-Pair Pool for Colab L4 Phase 0 DAG + Phase 2.5/3:
  - Strictly excludes ALL InChIKey-14 (ik14) from:
      1) NIST17 val/test splits + is_ref60k_test
      2) Unseen 300 (adiab_val300.pkl)
      3) Blind 50 + Real_d9_THCO + Real_HHCH (adiab_bench51.pkl)
      4) Double-Unseen 400 (all 4,064 candidate SMILES in du400_top10_embs.pkl)
      5) Ref_d8_THCO
  - Builds 2,800 Train mols:
      * ~600 mols (300 pairs, ~21%): Same-Formula High-Tanimoto (0.55..0.96, distinct ik14) Isomer Pairs for Phase 3!
      * ~780 mols (~28%): Large / Polycyclic MW 300..500 (num_rings >= 2) to stabilize size-scaled P(E|M) & WR-ZPE RRKM!
      * ~1,420 mols (~51%): General Diverse MW 70..300 NIST17 Train mols!
  - Bundles exact Fixed Eval Sets (Unseen 300 + Blind 50 + Ref_d8_THCO = 351 mols) -> 3,151 mols total!
  - Saves compact `D:\NExtIMS_scale\exp_orthoqet\phase25_pool_3151mols.pkl` (~10 MB) for Colab L4 upload.
"""
from __future__ import annotations

import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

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


def main():
    t0 = time.time()
    rng = np.random.default_rng(2085)
    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    cache_dir = Path(r"D:\NExtIMS_scale\cache_full")

    print("=== [Build Zero-Leak 2,800-Mol Stratified + Isomer-Pair Pool] ===", flush=True)
    df = pd.read_parquet(cache_dir / "meta.parquet")
    sp_npz = np.load(cache_dir / "spectra.npz")
    sp_ptr = sp_npz["indptr"]
    sp_mz = sp_npz["mz"]
    sp_int = sp_npz["intensity"]

    # 1. Build strict exclusion ik14 set
    excl_ik14 = set(df.loc[(df["split"] != "train") | (df["is_ref60k_test"] == True), "ik14"].dropna().astype(str))
    va300 = pickle.load(open(exp_dir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(exp_dir / "adiab_bench51.pkl", "rb"))
    du400 = pickle.load(open(exp_dir / "du400_top10_embs.pkl", "rb"))

    for d in list(va300.values()) + list(be51.values()):
        ik = smi_to_ik14(d["smi"])
        if ik:
            excl_ik14.add(ik)
    for smi in du400.keys():
        ik = smi_to_ik14(smi)
        if ik:
            excl_ik14.add(ik)
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"
    excl_ik14.add(smi_to_ik14(d8_smi))
    print(f"  Strict exclusion ik14 set size: {len(excl_ik14):,}", flush=True)

    # 2. Filter candidate NIST17 Train rows
    tr_df = df[(df["split"] == "train") & (df["is_ref60k_test"] == False) & (~df["ik14"].isin(excl_ik14))].copy()
    tr_df = tr_df[(tr_df["mw"] >= 70.0) & (tr_df["mw"] <= 500.0) & (tr_df["num_peaks"] >= 10)].copy()
    # Deduplicate by ik14 (one entry per connectivity skeleton)
    tr_df = tr_df.drop_duplicates(subset=["ik14"], keep="first")
    print(f"  Clean zero-leak NIST17 Train candidates: {len(tr_df):,}", flush=True)

    def _row_to_rec(row_idx: int, row, group: str, pair_id: int = -1) -> dict:
        v = np.zeros(1000, dtype=np.float32)
        s0, s1 = int(sp_ptr[row_idx]), int(sp_ptr[row_idx + 1])
        mzs = sp_mz[s0:s1]
        ints = sp_int[s0:s1].astype(np.float32)
        ok = (mzs >= 1) & (mzs <= 1000)
        if ok.any():
            np.add.at(v, mzs[ok].astype(np.int64) - 1, ints[ok])
        if v.max() > 0:
            v = v / v.max()
        return {
            "id": str(row["id"]),
            "smi": str(row["smiles"]),
            "ik14": str(row["ik14"]),
            "formula": str(row["formula"]),
            "mw": float(row["mw"]),
            "group": group,
            "pair_id": int(pair_id),
            "obs_f16": v.astype(np.float16),
        }

    used_ik14 = set()
    train_recs = []

    # 3A. Sample ~300 Same-Formula High-Tanimoto Isomer Pairs (600 mols, ~21%) for Phase 3!
    print("  [1/3] Mining 300 same-formula high-Tanimoto (0.55..0.96) isomer pairs...", flush=True)
    iso_df = tr_df[(tr_df["mw"] >= 120.0) & (tr_df["mw"] <= 460.0)]
    f_groups = iso_df.groupby("formula").groups
    multi_forms = [f for f, idxs in f_groups.items() if len(idxs) >= 3]
    rng.shuffle(multi_forms)

    pair_cnt = 0
    for f in multi_forms:
        if pair_cnt >= 300:
            break
        idxs = list(f_groups[f])
        rng.shuffle(idxs)
        fps = []
        for idx in idxs[:24]:
            row = df.loc[idx]
            if row["ik14"] in used_ik14:
                continue
            m = valid_organic_mol(str(row["smiles"]), max_heavy=40)
            if m is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            fps.append((idx, row, fp))
        if len(fps) < 2:
            continue
        # Find best high-Tanimoto pair in [0.55, 0.96]
        best_pair = None
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                sim = DataStructs.TanimotoSimilarity(fps[i][2], fps[j][2])
                if 0.55 <= sim <= 0.96:
                    best_pair = (fps[i], fps[j], sim)
                    break
            if best_pair is not None:
                break
        if best_pair is not None:
            (i1, r1, _), (i2, r2, _), sim = best_pair
            train_recs.append(_row_to_rec(i1, r1, "isomer_pair", pair_id=pair_cnt))
            train_recs.append(_row_to_rec(i2, r2, "isomer_pair", pair_id=pair_cnt))
            used_ik14.add(str(r1["ik14"]))
            used_ik14.add(str(r2["ik14"]))
            pair_cnt += 1
    print(f"    -> Collected {pair_cnt} isomer pairs ({pair_cnt * 2} mols) in {time.time()-t0:.1f}s", flush=True)

    # 3B. Sample ~780 Large / Polycyclic MW 300..500 mols (~28%)
    print("  [2/3] Sampling 780 large/polycyclic MW 300..500 mols (num_rings >= 2)...", flush=True)
    lg_df = tr_df[(tr_df["mw"] >= 300.0) & (tr_df["mw"] <= 500.0) & (~tr_df["ik14"].isin(used_ik14))]
    lg_idxs = lg_df.index.to_numpy().copy()
    rng.shuffle(lg_idxs)
    n_lg = 0
    for idx in lg_idxs:
        if n_lg >= 780:
            break
        row = df.loc[idx]
        m = valid_organic_mol(str(row["smiles"]), max_heavy=44)
        if m is None or m.GetRingInfo().NumRings() < 2:
            continue
        train_recs.append(_row_to_rec(idx, row, "large_poly", pair_id=-1))
        used_ik14.add(str(row["ik14"]))
        n_lg += 1
    print(f"    -> Collected {n_lg} large/polycyclic mols", flush=True)

    # 3C. Sample ~1,420 General Diverse MW 70..300 mols (~51%)
    print("  [3/3] Sampling 1,420 general diverse MW 70..300 mols...", flush=True)
    gn_df = tr_df[(tr_df["mw"] >= 70.0) & (tr_df["mw"] < 300.0) & (~tr_df["ik14"].isin(used_ik14))]
    gn_idxs = gn_df.index.to_numpy().copy()
    rng.shuffle(gn_idxs)
    n_gn = 0
    for idx in gn_idxs:
        if n_gn >= 1420:
            break
        row = df.loc[idx]
        m = valid_organic_mol(str(row["smiles"]), max_heavy=40)
        if m is None:
            continue
        train_recs.append(_row_to_rec(idx, row, "general", pair_id=-1))
        used_ik14.add(str(row["ik14"]))
        n_gn += 1
    print(f"    -> Collected {n_gn} general mols | Total Train = {len(train_recs)}", flush=True)

    # Verify ZERO overlap with excl_ik14
    assert len(used_ik14 & excl_ik14) == 0, "LEAK DETECTED!"

    # 4. Pack exact Fixed Eval sets (Unseen 300 + Blind 50 + Ref_d8_THCO)
    val300_recs = []
    for mid, d in va300.items():
        obs = d["obs"].astype(np.float32)
        if obs.max() > 0:
            obs = obs / obs.max()
        val300_recs.append({"id": str(mid), "smi": d["smi"], "obs_f16": obs[:1000].astype(np.float16)})

    bench50_recs = []
    for mid, d in be51.items():
        if mid == "Ref_d8_THCO":
            continue
        obs = d["obs"].astype(np.float32)
        if obs.max() > 0:
            obs = obs / obs.max()
        bench50_recs.append({"id": str(mid), "smi": d["smi"], "obs_f16": obs[:1000].astype(np.float16)})

    ref_d8 = {"id": "Ref_d8_THCO", "smi": d8_smi, "obs_f16": np.zeros(1000, dtype=np.float16)}

    pack = {
        "train": train_recs,
        "val300": val300_recs,
        "bench50": bench50_recs,
        "ref_d8_thco": ref_d8,
        "stats": {
            "n_train": len(train_recs),
            "n_isomer_pairs": pair_cnt,
            "n_large_poly": n_lg,
            "n_general": n_gn,
            "n_val300": len(val300_recs),
            "n_bench50": len(bench50_recs),
            "zero_leak_verified": True,
        },
    }
    out_p = exp_dir / "phase25_pool_3151mols.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(pack, f, protocol=4)
    print(f"=== Saved {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s | {pack['stats']} ===", flush=True)


if __name__ == "__main__":
    main()
