r"""
Build 100% Zero-Leak Step B 10,000-Mol Stratified + Informative Structural Isomer-Pair Pool:
  - Strict InChIKey-14 (ik14) exclusion across ALL eval & calibration sets:
      1) NIST17 val/test splits + is_ref60k_test
      2) Unseen 300 (adiab_val300.pkl)
      3) Blind 50 + Real_d9_THCO + Real_HHCH (adiab_bench51.pkl)
      4) Double-Unseen 400 (all 4,064 SMILES in du400_top10_embs.pkl)
      5) NExtIMS v3.1 calibration / BT fit (200) / gate (150) / test (400) / real (2) pools (v31_pools_cache.pkl)
      6) Ref_d8_THCO
  - Builds 10,000 Train mols (reusing clean non-leaking train IDs from phase25_pool_3151mols.pkl for instant Colab resume!):
      * 1,000 Informative Structural Isomer Pairs (2,000 mols, 20%):
          same formula, distinct ik14, Morgan Tanimoto in [0.60, 0.92], AND observed spectrum RawCos < 0.85!
      * 2,800 Large / Polycyclic MW 300..500 mols (28%, num_rings >= 2)
      * 5,200 General Diverse MW 70..300 mols (52%)
  - Bundles exact Fixed Eval Sets (Unseen 300 + Blind 50 + Ref_d8_THCO = 351 mols) -> 10,351 mols total!
  - Saves `D:\NExtIMS_scale\exp_orthoqet\stepb_pool_10351mols.pkl`.
"""
from __future__ import annotations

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
    rng = np.random.default_rng(2086)
    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    cache_dir = Path(r"D:\NExtIMS_scale\cache_full")

    print("=== [Build Zero-Leak Step B 10,000-Mol Stratified + Informative Isomer-Pair Pool] ===", flush=True)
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

    # 1. Strict ik14 exclusion across ALL eval + v3.1 calibration/BT/gate/test sets
    excl_ik14 = set(df.loc[(df["split"] != "train") | (df["is_ref60k_test"] == True), "ik14"].dropna().astype(str))
    va300 = pickle.load(open(exp_dir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(exp_dir / "adiab_bench51.pkl", "rb"))
    du400 = pickle.load(open(exp_dir / "du400_top10_embs.pkl", "rb"))
    v31 = pickle.load(open(r"D:\NExtIMS_scale\exp_nextims_v31\v31_pools_cache.pkl", "rb"))

    for d in list(va300.values()) + list(be51.values()):
        ik = smi_to_ik14(d["smi"])
        if ik:
            excl_ik14.add(ik)
    for smi in du400.keys():
        ik = smi_to_ik14(smi)
        if ik:
            excl_ik14.add(ik)
    # Exclude ALL v3.1 fit (200), gate (150), test (400), real (2) truth_ik!
    for key in ("fit_records", "gate_records", "test_records", "real_records"):
        for r in v31[key]:
            tik = str(r.get("truth_ik", ""))[:14]
            if tik:
                excl_ik14.add(tik)
    d8_smi = "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)[C@@H]1CC=C(C)C[C@@H]21"
    excl_ik14.add(smi_to_ik14(d8_smi))
    print(f"  Strict ik14 exclusion set size (incl. v3.1 fit/gate/test + DU400 + Val300 + Blind50): {len(excl_ik14):,}", flush=True)

    # 2. Candidate NIST17 Train rows (deduplicated by ik14)
    tr_df = df[(df["split"] == "train") & (df["is_ref60k_test"] == False) & (~df["ik14"].isin(excl_ik14))].copy()
    tr_df = tr_df[(tr_df["mw"] >= 70.0) & (tr_df["mw"] <= 500.0) & (tr_df["num_peaks"] >= 10)].copy()
    tr_df = tr_df.drop_duplicates(subset=["ik14"], keep="first")
    print(f"  Clean zero-leak NIST17 Train candidates: {len(tr_df):,}", flush=True)

    used_ik14 = set()
    train_recs = []

    # 3A. Mine 1,000 Informative Same-Formula Structural Isomer Pairs (2,000 mols, 20%):
    #     distinct ik14, Morgan Tanimoto in [0.60, 0.92], AND observed RawCos < 0.85!
    print("  [1/3] Mining 1,000 informative structural isomer pairs (Tan 0.60..0.92 & obs RawCos < 0.85)...", flush=True)
    iso_df = tr_df[(tr_df["mw"] >= 120.0) & (tr_df["mw"] <= 460.0)]
    f_groups = iso_df.groupby("formula").groups
    multi_forms = [f for f, idxs in f_groups.items() if len(idxs) >= 3]
    rng.shuffle(multi_forms)

    pair_cnt = 0
    pair_cos_list, pair_tan_list = [], []
    for f in multi_forms:
        if pair_cnt >= 1000:
            break
        idxs = list(f_groups[f])
        rng.shuffle(idxs)
        fps = []
        for idx in idxs[:36]:
            row = df.loc[idx]
            if row["ik14"] in used_ik14:
                continue
            m = valid_organic_mol(str(row["smiles"]), max_heavy=40)
            if m is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            fps.append((idx, row, fp, None))
        if len(fps) < 2:
            continue
        # Allow up to 2 disjoint pairs per rich formula to reach 1,000 pairs quickly
        pairs_here = 0
        used_local = set()
        for i in range(len(fps)):
            if i in used_local or pairs_here >= 2 or pair_cnt >= 1000:
                continue
            for j in range(i + 1, len(fps)):
                if j in used_local:
                    continue
                sim = DataStructs.TanimotoSimilarity(fps[i][2], fps[j][2])
                if 0.60 <= sim <= 0.92:
                    if fps[i][3] is None:
                        fps[i] = (fps[i][0], fps[i][1], fps[i][2], _get_spec(fps[i][0]))
                    if fps[j][3] is None:
                        fps[j] = (fps[j][0], fps[j][1], fps[j][2], _get_spec(fps[j][0]))
                    rc = raw_cos(fps[i][3], fps[j][3])
                    if rc < 0.85:
                        pmeta = {"pair_tanimoto": round(float(sim), 3), "pair_raw_cos": round(float(rc), 3)}
                        train_recs.append(_row_to_rec(fps[i][0], fps[i][1], "isomer_pair", pair_id=pair_cnt, spec_v=fps[i][3], pair_meta=pmeta))
                        train_recs.append(_row_to_rec(fps[j][0], fps[j][1], "isomer_pair", pair_id=pair_cnt, spec_v=fps[j][3], pair_meta=pmeta))
                        used_ik14.add(str(fps[i][1]["ik14"]))
                        used_ik14.add(str(fps[j][1]["ik14"]))
                        used_local.add(i); used_local.add(j)
                        pair_cos_list.append(rc); pair_tan_list.append(sim)
                        pair_cnt += 1; pairs_here += 1
                        break
    print(f"    -> Collected {pair_cnt} informative pairs ({pair_cnt*2} mols) in {time.time()-t0:.1f}s | mean Tan={np.mean(pair_tan_list):.3f}, mean obs RawCos={np.mean(pair_cos_list):.3f}", flush=True)

    # 3B. Reuse existing clean non-leaking train mols from phase25_pool_3151mols.pkl (for instant Colab DAG resume!)
    old_pool_p = exp_dir / "phase25_pool_3151mols.pkl"
    n_lg, n_gn = 0, 0
    if old_pool_p.exists():
        old_p = pickle.load(open(old_pool_p, "rb"))
        reused = 0
        for r in old_p["train"]:
            ik = str(r.get("ik14", ""))
            if not ik or ik in excl_ik14 or ik in used_ik14:
                continue
            r_new = dict(r)
            r_new["pair_id"] = -1  # keep pair_ids strictly clean for the 1,000 informative pairs!
            if r_new.get("mw", 0) >= 300.0 and n_lg < 2800:
                r_new["group"] = "large_poly"
                train_recs.append(r_new); used_ik14.add(ik); n_lg += 1; reused += 1
            elif n_gn < 5200:
                r_new["group"] = "general"
                train_recs.append(r_new); used_ik14.add(ik); n_gn += 1; reused += 1
        print(f"    -> Reused {reused} clean cached train mols (large={n_lg}, general={n_gn}) for instant Colab resume!", flush=True)

    # 3C. Top up Large / Polycyclic MW 300..500 mols to 2,800 (~28%)
    print(f"  [2/3] Sampling large/polycyclic MW 300..500 mols up to 2,800 (currently {n_lg})...", flush=True)
    lg_df = tr_df[(tr_df["mw"] >= 300.0) & (tr_df["mw"] <= 500.0) & (~tr_df["ik14"].isin(used_ik14))]
    lg_idxs = lg_df.index.to_numpy().copy()
    rng.shuffle(lg_idxs)
    for idx in lg_idxs:
        if n_lg >= 2800:
            break
        row = df.loc[idx]
        m = valid_organic_mol(str(row["smiles"]), max_heavy=44)
        if m is None or m.GetRingInfo().NumRings() < 2:
            continue
        train_recs.append(_row_to_rec(idx, row, "large_poly", pair_id=-1))
        used_ik14.add(str(row["ik14"]))
        n_lg += 1
    print(f"    -> Large/polycyclic total = {n_lg}", flush=True)

    # 3D. Top up General Diverse MW 70..300 mols to 5,200 (~52%) -> Total = 10,000!
    target_gn = 10000 - len(train_recs) + n_gn
    print(f"  [3/3] Sampling general diverse MW 70..300 mols up to {target_gn} (currently {n_gn})...", flush=True)
    gn_df = tr_df[(tr_df["mw"] >= 70.0) & (tr_df["mw"] < 300.0) & (~tr_df["ik14"].isin(used_ik14))]
    gn_idxs = gn_df.index.to_numpy().copy()
    rng.shuffle(gn_idxs)
    for idx in gn_idxs:
        if n_gn >= target_gn:
            break
        row = df.loc[idx]
        m = valid_organic_mol(str(row["smiles"]), max_heavy=40)
        if m is None:
            continue
        train_recs.append(_row_to_rec(idx, row, "general", pair_id=-1))
        used_ik14.add(str(row["ik14"]))
        n_gn += 1

    # Strict final leak check
    assert len(used_ik14 & excl_ik14) == 0, "LEAK DETECTED!"

    val300_recs = []
    for mid, d in va300.items():
        obs = d["obs"].astype(np.float32)
        if obs.max() > 0: obs = obs / obs.max()
        val300_recs.append({"id": str(mid), "smi": d["smi"], "obs_f16": obs[:1000].astype(np.float16)})

    bench50_recs = []
    for mid, d in be51.items():
        if mid == "Ref_d8_THCO": continue
        obs = d["obs"].astype(np.float32)
        if obs.max() > 0: obs = obs / obs.max()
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
            "pair_mean_tanimoto": round(float(np.mean(pair_tan_list)), 3),
            "pair_mean_obs_rawcos": round(float(np.mean(pair_cos_list)), 3),
            "n_large_poly": n_lg,
            "n_general": n_gn,
            "n_val300": len(val300_recs),
            "n_bench50": len(bench50_recs),
            "zero_leak_ik14_excl_size": len(excl_ik14),
            "zero_leak_verified": True,
        },
    }
    out_p = exp_dir / "stepb_pool_10351mols.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(pack, f, protocol=4)
    print(f"=== Saved {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s | {pack['stats']} ===", flush=True)


if __name__ == "__main__":
    main()
