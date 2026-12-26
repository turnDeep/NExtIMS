r"""
Local 3-Minute Plan B Pre-Audit on GTX 1650 Ti (ZERO Colab CU!):
  Separates TRUE `E_theta` thermodynamic error (`dE_Etheta - dE_AIMNet2`) from kinetics bias (`de_shift` / energy redistribution):
  - Part 1: Stratifies all 7,119 reactions in `zerobuild_l1_aimnet2_dataset.pkl` (`UnseenVal 6,056` + `Blind50 1,063`)
            by BOTH `Depth (Primary D0->1 vs Secondary D1->2)` AND `mechanism`.
  - Part 2: Directly computes live `AIMNet2-NSE (wB97M-D3)` single-point energies on freshly enumerated
            `v2_D0RO_SelD3` edges across ALL 7 A-1 error-map classes (including `elim_4c` and `d0_ring_open_XC/CC`,
            which were NOT in old Layer 1!) + explicit check of `Real_HHCH` `RO_13_14` and `RO_13_14 -> m/z 207`!
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

# Pure-PyTorch fallback stubs for optional Warp/Triton ops on Windows CUDA 12.6
_mk = types.ModuleType("aimnet.kernels")
_mk.conv_sv_2d_sp = None
_mk.WARP_CUDA_AVAILABLE = False
sys.modules["aimnet.kernels"] = _mk
_mo = types.ModuleType("aimnet.modules.ops")
_mo.dftd3_energy = None
sys.modules["aimnet.modules.ops"] = _mo

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from aimnet.config import build_module

import phase0_lightweight_dag_gate as p0
import colab_zerobuild_layer1_species_thermonet as zb
import stepd2_v2_dag_builder as b2

RDLogger.DisableLog("rdApp.*")

AIMNET_ALLOWED_Z = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}


def load_aimnet2_nse(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = yaml.safe_load(ck["model_yaml"])
    m = build_module(cfg).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m


def light_species_to_3d(sp: p0.LightSpecies) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Convert LightSpecies to (numbers, coords_3d) via RDKit RWMol + AddHs + ETKDG + MMFF/UFF."""
    V = len(sp.z)
    if V < 1:
        return None
    for zi in sp.z:
        if int(zi) not in AIMNET_ALLOWED_Z:
            return None
    rw = Chem.RWMol()
    for i in range(V):
        a = Chem.Atom(int(sp.z[i]))
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(int(sp.h[i]))
        rw.AddAtom(a)
    bt_map = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
    for u in range(V):
        for v in range(u + 1, V):
            bo = int(sp.adj[u, v])
            if bo > 0:
                rw.AddBond(u, v, bt_map.get(bo, Chem.BondType.SINGLE))
    m = rw.GetMol()
    try:
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        m3 = Chem.AddHs(m)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(m3, params) != 0:
            if AllChem.EmbedMolecule(m3, randomSeed=42, useRandomCoords=True) != 0:
                return None
        try:
            AllChem.MMFFOptimizeMolecule(m3, maxIters=80)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(m3, maxIters=80)
            except Exception:
                pass
        conf = m3.GetConformer()
        nums = np.array([a.GetAtomicNum() for a in m3.GetAtoms()], dtype=np.int64)
        coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m3.GetNumAtoms())], dtype=np.float32)
        if not np.isfinite(coords).all():
            return None
        return nums, coords
    except Exception:
        return None


@torch.no_grad()
def aimnet2_sp_energy_ev(aimnet, nums: np.ndarray, coords: np.ndarray, chrg: int, uhf: int, device: torch.device) -> Optional[float]:
    try:
        inp = {
            "coord": torch.from_numpy(coords).unsqueeze(0).to(device),
            "numbers": torch.from_numpy(nums).unsqueeze(0).to(device),
            "charge": torch.tensor([float(chrg)], dtype=torch.float32, device=device),
            "mult": torch.tensor([float(uhf + 1)], dtype=torch.float32, device=device),
        }
        out = aimnet(inp)
        e = float(out["energy"].item())
        return e if np.isfinite(e) else None
    except Exception:
        return None


def stat_vec(errs: list) -> dict:
    if not errs:
        return {"n": 0}
    a = np.asarray(errs, dtype=np.float32)
    return {
        "n": int(len(a)),
        "mean_signed_eV": round(float(a.mean()), 4),
        "med_signed_eV": round(float(np.median(a)), 4),
        "mae_eV": round(float(np.abs(a).mean()), 4),
        "rmse_eV": round(float(np.sqrt(np.mean(a ** 2))), 4),
        "gt_050_pct": round(100.0 * float((np.abs(a) > 0.50).mean()), 1),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Local Plan B Pre-Audit: True E_theta Error vs Kinetics Bias on {device}] ===", flush=True)

    ckpt = torch.load(r"D:\NExtIMS_scale\exp_orthoqet\universal_species_thermonet_seed2_dim224.pt", map_location=device, weights_only=False)
    l1 = zb.UniversalSpeciesThermoNet(dim=224).to(device)
    l1.load_state_dict(ckpt["state_dict"])
    l1.eval()

    # =========================================================================
    # PART 1: Existing 7,119 DFT Reactions stratified by Depth (Primary vs Secondary) x Mechanism
    # =========================================================================
    ds = pickle.load(open(r"D:\NExtIMS_scale\exp_orthoqet\zerobuild_l1_aimnet2_dataset.pkl", "rb"))
    part1 = {}
    with torch.no_grad():
        for split_nm, sp_k, rxn_k in [("UnseenVal", "va_sp", "va_rxn"), ("Blind50", "be_sp", "be_rxn")]:
            sps = ds[sp_k]
            preds = np.zeros(len(sps), dtype=np.float32)
            for st in range(0, len(sps), 512):
                es, _ = p0._forward_species_with_atoms(l1, sps[st : st + 512], device)
                preds[st : st + len(es)] = es
            by_depth = defaultdict(list)
            by_dm = defaultdict(list)
            for r in ds[rxn_k]:
                de_pred = float(preds[r["ion"]] + preds[r["neut"]] - preds[r["parent"]])
                err = de_pred - float(r["de"])
                dk = "Secondary_D1to2" if int(r.get("is_sec", 0)) == 1 else "Primary_D0to1"
                by_depth[dk].append(err)
                by_dm[f"{dk}|{r['mech']}"].append(err)
            part1[split_nm] = {
                "by_depth": {k: stat_vec(v) for k, v in sorted(by_depth.items())},
                "by_depth_x_mech": {k: stat_vec(v) for k, v in sorted(by_dm.items())},
            }
    print("\n--- [Part 1: 7,119 Existing DFT Reactions (Primary D0->1 vs Secondary D1->2)] ---", flush=True)
    print(json.dumps(part1, indent=2), flush=True)

    # =========================================================================
    # PART 2: Live AIMNet2-NSE (wB97M-D3) Audit on Fresh v2_D0RO_SelD3 Edges (incl. elim_4c & d0_ring_open!)
    # =========================================================================
    print("\n--- [Part 2: Live AIMNet2-NSE (wB97M-D3) Spot Audit on v2_D0RO_SelD3 Edges] ---", flush=True)
    aimnet = load_aimnet2_nse(r"D:\NExtIMS_scale\hf_cache\aimnet\aimnet2nse_wb97m_0.pt", device)
    pool = pickle.load(open(r"D:\NExtIMS_scale\exp_orthoqet\stepb_pool_10351mols.pkl", "rb"))
    be50 = pool["bench50"]

    e_aim_cache = {}
    e_l1_cache = {}

    def _eval_sp_both(sp: p0.LightSpecies) -> Optional[Tuple[float, float]]:
        k = sp.wl_key
        if k in e_aim_cache and k in e_l1_cache:
            return e_l1_cache[k], e_aim_cache[k]
        g3 = light_species_to_3d(sp)
        if g3 is None:
            return None
        ea = aimnet2_sp_energy_ev(aimnet, g3[0], g3[1], sp.chrg, sp.uhf, device)
        if ea is None:
            return None
        with torch.no_grad():
            el, _ = p0._forward_species_with_atoms(l1, [sp.to_l1_dict()], device)
        e_aim_cache[k] = ea
        e_l1_cache[k] = float(el[0])
        return float(el[0]), ea

    target_per_cls = 28
    cls_errs = defaultdict(list)
    cls_de_pairs = defaultdict(list)

    for item in be50:
        smi = item["smi"]
        sp0 = p0.smiles_to_light_species(smi, chrg=1)
        if sp0 is None or len(sp0.z) > 28:
            continue
        r0 = _eval_sp_both(sp0)
        if r0 is None:
            continue

        # 2A. Depth-0 Ring-Opening Isomerizations (ring_open_XC & ring_open_CC — NOT in old Layer 1!)
        if len(cls_errs["d0_ring_open_XC"]) < target_per_cls or len(cls_errs["d0_ring_open_CC"]) < target_per_cls:
            isos = b2.enumerate_depth0_isomers_v2(sp0, max_hshift=4, max_ro=8)
            for iso, subt, rsz in isos:
                if subt == 2 and len(cls_errs["d0_ring_open_XC"]) < target_per_cls:
                    ri = _eval_sp_both(iso)
                    if ri is not None:
                        de_l1, de_am = ri[0] - r0[0], ri[1] - r0[1]
                        if -2.0 <= de_am <= 6.0:
                            cls_errs["d0_ring_open_XC"].append(de_l1 - de_am)
                            cls_de_pairs["d0_ring_open_XC"].append((de_l1, de_am))
                            break
                elif subt == 3 and len(cls_errs["d0_ring_open_CC"]) < target_per_cls:
                    ri = _eval_sp_both(iso)
                    if ri is not None:
                        de_l1, de_am = ri[0] - r0[0], ri[1] - r0[1]
                        if -2.0 <= de_am <= 6.0:
                            cls_errs["d0_ring_open_CC"].append(de_l1 - de_am)
                            cls_de_pairs["d0_ring_open_CC"].append((de_l1, de_am))
                            break

        # 2B. Depth 0->1 Primitives (elim_4c, ring_2b, ring_2b_H, simple_1b, hshift_inter)
        c1 = p0.enumerate_primitives(sp0, max_edges=250)
        by_pt = defaultdict(list)
        for tup in c1:
            by_pt[tup[0]].append(tup)
        d1_ions_for_sec = []
        for pt in ("elim_4c", "ring_2b", "ring_2b_H", "simple_1b", "hshift_inter"):
            ckey = f"D0to1_{pt}"
            if len(cls_errs[ckey]) >= target_per_cls or not by_pt[pt]:
                continue
            for tup in by_pt[pt][:2]:
                _, s_ion, s_neut = tup[0], tup[1], tup[2]
                ri = _eval_sp_both(s_ion); rn = _eval_sp_both(s_neut)
                if ri is None or rn is None:
                    continue
                de_l1 = ri[0] + rn[0] - r0[0]
                de_am = ri[1] + rn[1] - r0[1]
                if -1.0 <= de_am <= 7.0:
                    cls_errs[ckey].append(de_l1 - de_am)
                    cls_de_pairs[ckey].append((de_l1, de_am))
                    if len(d1_ions_for_sec) < 2 and len(s_ion.z) >= 5:
                        d1_ions_for_sec.append((s_ion, ri))
                    break

        # 2C. Depth 1->2 Secondary Cleavages (EE+ and OE+• daughters!)
        if len(cls_errs["D1to2_all"]) < target_per_cls + 12:
            for s_d1, r_d1 in d1_ions_for_sec[:1]:
                c2 = p0.enumerate_primitives(s_d1, max_edges=120)
                for tup2 in c2[:3]:
                    pt2, s_i2, s_n2 = tup2[0], tup2[1], tup2[2]
                    ri2 = _eval_sp_both(s_i2); rn2 = _eval_sp_both(s_n2)
                    if ri2 is None or rn2 is None:
                        continue
                    de_l1 = ri2[0] + rn2[0] - r_d1[0]
                    de_am = ri2[1] + rn2[1] - r_d1[1]
                    if -1.0 <= de_am <= 7.0:
                        cls_errs["D1to2_all"].append(de_l1 - de_am)
                        sub_k = "D1to2_EE_src" if s_d1.uhf == 0 else "D1to2_OE_src"
                        cls_errs[sub_k].append(de_l1 - de_am)
                        break

    # 2D. Explicit Real_HHCH Check: pyran O-C ring opening + RO_13_14 -> m/z 207 / 193 / 136 / 123!
    hhch_diag = {}
    hhch_smi = "CCCCCCc1cc(O)c2c(c1)OC(C)(C)C1CCC(C)CC21"
    sp_h = p0.smiles_to_light_species(hhch_smi, chrg=1)
    rh0 = _eval_sp_both(sp_h)
    if rh0 is not None:
        isos_h = b2.enumerate_depth0_isomers_v2(sp_h, max_hshift=4, max_ro=12)
        ro_xc_list = [x for x in isos_h if x[1] == 2]
        if ro_xc_list:
            ro_sp = ro_xc_list[0][0]
            rh_ro = _eval_sp_both(ro_sp)
            if rh_ro is not None:
                hhch_diag["RO_13_14_O_C_opening"] = {
                    "dE_Etheta_eV": round(rh_ro[0] - rh0[0], 3),
                    "dE_AIMNet2_DFT_eV": round(rh_ro[1] - rh0[1], 3),
                    "err_Etheta_minus_DFT_eV": round((rh_ro[0] - rh0[0]) - (rh_ro[1] - rh0[1]), 3),
                }
                c_ro = p0.enumerate_primitives(ro_sp, max_edges=400)
                for tm in (207, 193, 136, 123):
                    hits = [x for x in c_ro if x[1].mass == tm]
                    if hits:
                        pt, si, sn = hits[0][0], hits[0][1], hits[0][2]
                        ri = _eval_sp_both(si); rn = _eval_sp_both(sn)
                        if ri and rn:
                            d_l1 = ri[0] + rn[0] - rh_ro[0]
                            d_am = ri[1] + rn[1] - rh_ro[1]
                            hhch_diag[f"RO_to_mz{tm} ({pt})"] = {
                                "dE_Etheta_eV": round(d_l1, 3),
                                "dE_AIMNet2_DFT_eV": round(d_am, 3),
                                "err_Etheta_minus_DFT_eV": round(d_l1 - d_am, 3),
                                "total_from_M_Etheta_eV": round(ri[0] + rn[0] - rh0[0], 3),
                                "total_from_M_AIMNet2_eV": round(ri[1] + rn[1] - rh0[1], 3),
                            }

    part2 = {k: stat_vec(v) for k, v in sorted(cls_errs.items())}
    print(json.dumps(part2, indent=2), flush=True)
    print("\n--- [Part 2D: Real_HHCH Live AIMNet2-NSE (wB97M-D3) Check] ---", flush=True)
    print(json.dumps(hhch_diag, indent=2), flush=True)

    rep = {
        "part1_existing_7119_dft": part1,
        "part2_live_aimnet2_v2_edges": part2,
        "part2d_real_hhch_live_aimnet2": hhch_diag,
        "wall_sec": round(time.time() - t0, 1),
    }
    out_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\local_planb_preaudit_report.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\n=== Saved {out_p} in {rep['wall_sec']:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
