r"""
Direct Scientific Verification of Branched Pentyl-Chain Isomers (NIST17 Real EI-MS + 3D vs 2D dE_perp):
  1. Extracts all 6 canonical pentylbenzene isomers from NIST17 (`C11H16`, MW=148):
       n-pentyl, 2-MeBu, isopentyl (3-MeBu), 1-MeBu, neopentyl (2,2-diMePr), t-pentyl (1,1-diMePr)
     and compares their REAL NIST17 EI-MS spectra (key diagnostic peaks + pairwise cosine matrix).
  2. Computes clean adiabatic 3D `GFN2-xTB --opt` (`E_3D`) vs 2D expectation (`E_2D_base` & `DonorAwareV3`)
     and extracts the orthogonal 3D stereoelectronic residual `dE_perp = E_3D - E_2D` for:
       (a) All 6 NIST17 pentylbenzene isomers
       (b) The 4 competing pentyl-sidechain isomers of Real Shimadzu delta9-THCO (GT n-pentyl vs 2-MeBu, isopentyl, 1-MeBu)
"""

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from adiabatic_xtb_engine import ACTIVE_MECHS, compute_clean_adiabatic_molecule
from qcxms2_gpu_v2 import load_aimnet2_ensemble
from train_srmgt_v3 import csr_to_dense_batch
from train_eval_graph_diffrrkm_v5_transfer import extract_puregraph_atom_embeddings
from train_eval_orthoqet_v2_adiabatic import (
    DonorAwareAdiabaticTeacherV3,
    build_channel_features,
    extract_local_quantum_atom_props,
)


def main():
    t0 = time.time()
    root = Path(r"D:\NExtIMS_scale")
    out_dir = root / "exp_orthoqet"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. NIST17 Pentylbenzene 6-isomer real spectra
    sp = np.load(root / "cache_full" / "spectra.npz")
    indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]

    pb_isomers = [
        ("n-pentyl",  14186, "CCCCCc1ccccc1"),
        ("2-MeBu",    14193, "CCC(C)Cc1ccccc1"),
        ("isopentyl", 14194, "CC(C)CCc1ccccc1"),
        ("1-MeBu",    14195, "CCCC(C)c1ccccc1"),
        ("neopentyl", 14199, "CC(C)(C)Cc1ccccc1"),
        ("t-pentyl",  14201, "CCC(C)(C)c1ccccc1"),
    ]
    thco_isomers = [
        ("THCO_n-pentyl(GT)", "CCCCCc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"),
        ("THCO_2-MeBu",       "CCC(C)Cc1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"),
        ("THCO_isopentyl",    "CC(=O)Oc1cc(CCC(C)C)cc2c1C1C=C(C)CCC1C(C)(C)O2"),
        ("THCO_1-MeBu",       "CCCC(C)c1cc(OC(C)=O)c2c(c1)OC(C)(C)C1CCC(C)=CC21"),
    ]

    print("=== [1. NIST17 REAL EI-MS of 6 Pentylbenzene Branching Isomers (C11H16, MW=148)] ===", flush=True)
    pb_specs = {}
    key_pb = [148, 133, 119, 105, 92, 91, 77, 65, 57, 43, 41]
    print("  Isomer     | " + " ".join(f"{m:4d}" for m in key_pb) + " | BP")
    for name, gi, smi in pb_isomers:
        s = csr_to_dense_batch(indptr, mz, intensity, np.array([gi], dtype=np.int64))[0]
        s = s / (s.max() + 1e-12) * 100.0
        pb_specs[name] = s
        vals = " ".join(f"{s[m-1]:4.0f}" for m in key_pb)
        print(f"  {name:10s} | {vals} | {int(np.argmax(s)+1)}")

    print("\n  Pairwise Raw Cosine between Real NIST17 Spectra:")
    names_pb = [x[0] for x in pb_isomers]
    print("             " + " ".join(f"{n:>9s}" for n in names_pb))
    for n1 in names_pb:
        a = pb_specs[n1]
        row_s = []
        for n2 in names_pb:
            b = pb_specs[n2]
            c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            row_s.append(f"{c:9.3f}")
        print(f"  {n1:10s} " + " ".join(row_s))

    # 2. Compute clean adiabatic 3D GFN2-xTB vs 2D expectation for all 10 molecules
    all_smis = [x[2] for x in pb_isomers] + [x[1] for x in thco_isomers]
    pg_ckpt = str(root / "exp_puregraph_rse" / "puregraph_rse_single_best.pt")
    bde_ckpt = str(root / "exp_bde_teacher" / "bde_teacher_best.pt")
    rc_ckpt = str(root / "exp_xtb_teacher" / "rc_teacher_best.pt")

    emb_db = extract_puregraph_atom_embeddings(all_smis, pg_ckpt, bde_ckpt, rc_ckpt, out_dir / "pentyl_study_embs.pkl", device)
    qprops = extract_local_quantum_atom_props(all_smis, root, device)

    base_t = DonorAwareAdiabaticTeacherV3(5, len(ACTIVE_MECHS) + 19, 192, 0.15).to(device)
    base_t.load_state_dict(torch.load(out_dir / "adiab_maskonly_teacher.pt", map_location=device, weights_only=True))
    base_t.eval()
    don_t = DonorAwareAdiabaticTeacherV3(7, len(ACTIVE_MECHS) + 30, 192, 0.15).to(device)
    don_t.load_state_dict(torch.load(out_dir / "adiab_donor_teacher_v3.pt", map_location=device, weights_only=True))
    don_t.eval()

    memo_p = out_dir / "adiab_frag_memo.pkl"
    with open(memo_p, "rb") as f:
        memo = pickle.load(f)

    m0 = load_aimnet2_ensemble(root / "hf_cache" / "aimnet", device)[0]
    adiab_res = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name, smi in [(x[0], x[2]) for x in pb_isomers] + thco_isomers:
            res = compute_clean_adiabatic_molecule(m0, smi, device, pool, memo, max_channels=28, xtb_cycles=16)
            res["pre_ha"], res["pre_hg"] = emb_db[smi]
            adiab_res[name] = res

    def _summarize_3d_vs_2d(name: str, smi: str, target_mzs: list, obs_spec=None):
        res = adiab_res[name]
        kept_b, xb, yb = build_channel_features(res, qprops[smi], include_donor_sites=False)
        kept_d, xd, yd = build_channel_features(res, qprops[smi], include_donor_sites=True)
        with torch.no_grad():
            e2d_b = base_t(torch.from_numpy(xb).to(device)).cpu().numpy()
            e2d_d = don_t(torch.from_numpy(xd).to(device)).cpu().numpy()
        # Best (lowest E_3D) per target mass
        by_m = {}
        for i, c in enumerate(kept_d):
            m = c["mz"]
            if m not in by_m or c["de"] < by_m[m]["e3d"]:
                by_m[m] = {"e3d": c["de"], "e2d_base": float(e2d_b[i]), "e2d_don": float(e2d_d[i]), "mech": c["mech"]}
        print(f"\n  [{name}] (elapsed={res['elapsed']}s)")
        for m in target_mzs:
            if m in by_m:
                r = by_m[m]
                dp_b = r["e3d"] - r["e2d_base"]
                dp_d = r["e3d"] - r["e2d_don"]
                obs_s = f"obs={obs_spec[m-1]:5.1f} | " if obs_spec is not None else ""
                print(f"    m/z {m:3d} ({r['mech']:12s}) | {obs_s}E_3D={r['e3d']:+5.2f} | E_2D(base)={r['e2d_base']:4.2f} (dE_perp={dp_b:+5.2f}) | E_2D(don)={r['e2d_don']:4.2f} (dE_perp_3D={dp_d:+5.2f})")

    print("\n=== [2. Pentylbenzene 6 Isomers: Clean Adiabatic 3D E_3D vs 2D E_2D & dE_perp] ===", flush=True)
    for name, _, smi in pb_isomers:
        _summarize_3d_vs_2d(name, smi, [133, 119, 105, 92, 91, 57, 43], obs_spec=pb_specs[name])

    print("\n=== [3. Real delta9-THCO Pentyl-Sidechain 4 Isomers: 3D E_3D vs 2D E_2D & dE_perp] ===", flush=True)
    for name, smi in thco_isomers:
        _summarize_3d_vs_2d(name, smi, [341, 314, 313, 300, 299, 297, 285, 43], obs_spec=None)

    print(f"\nDone in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
