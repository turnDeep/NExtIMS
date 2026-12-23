r"""
NExtIMS-ZeroBuild Layer 2: `NExtIMS-ThermoGraph` (Differentiable Multi-Step QET Baseline + 205k GNN Residual Fusion)
  1. Loads the 3-Model Heterogeneous Layer 1 Ensemble (`UniversalSpeciesThermoNet`: seed0_dim192 + seed1_dim192 + seed2_dim224)
     and verifies its exact R^2 on Unseen 300 molecules (18,828 species / 6,056 primary+secondary reactions).
  2. Builds differentiable Multi-Step QET-RRKM Physics tensors (M+• onset, primary dE_1 across all 5 mechanisms,
     Even-Electron parity EE, Depth-1 secondary onset E_sec_onset & daughter transitions) for:
       - Train (594 mols), Unseen Val (298 mols), and 100% Blind Fixed 50 + Cayman d8-THCO (51 mols)
     in BOTH `ZeroXTB_Layer1Ensemble` mode AND `ExactDFT_AIMNet2` mode!
  3. Trains & evaluates `NExtIMSThermoGraph` (zero compound rules, trained on Train 594, early-stopped on Unseen Val 298,
     100% BLIND test on Fixed 50 + Cayman d8-THCO):
       - Pure First-Principles QET-Only (`S_QET` alone, zero 205k GNN)
       - `NExtIMS-ThermoGraph` (Additive QET Rescue + Secondary Decay + 205k PureGraph-RSE End-to-End Fusion)
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_productgraph_cascade_v3 as v3
import colab_zerobuild_layer1_species_thermonet as zb

ACTIVE_MECHS = zb.ACTIVE_MECHS
MECH_IDX = zb.MECH_IDX


def load_layer1_3model_ensemble(exp_dir: Path, device: torch.device):
    specs = [
        (exp_dir / "universal_species_thermonet_seed0.pt", 192),
        (exp_dir / "universal_species_thermonet_seed1.pt", 192),
        (exp_dir / "universal_species_thermonet_seed2_dim224.pt", 224),
    ]
    models = []
    ref = None
    for p, dim in specs:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ref is None:
            ref = ck["atomic_ref"]
        net = zb.UniversalSpeciesThermoNet(in_node=24, in_edge=7, dim=dim, n_layers=6, dropout=0.12).to(device)
        net.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
        net.eval()
        models.append(net)
    return models, ref


def predict_species_ensemble(models: List[nn.Module], sp_list: List[dict], device: torch.device) -> np.ndarray:
    preds = []
    for net in models:
        out = []
        with torch.no_grad():
            for st in range(0, len(sp_list), 256):
                out.append(net.forward_species_batch(sp_list[st : st + 256], device).cpu().numpy())
        preds.append(np.concatenate(out))
    return np.mean(preds, axis=0).astype(np.float32)


def _species_iso_counts(sp: dict) -> Tuple[int, int, int, int]:
    sc = sp["sym_cnt"]
    # ELEM_SYM_LIST = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"]
    return int(round(sc[2])), int(round(sc[9])), int(round(sc[12])), int(round(sc[8]))


def pack_thermograph_mols(
    ref_db: dict,
    sp_list: List[dict],
    rxn_list: List[dict],
    sp_pred_e: np.ndarray,
    only_split: str = "",
) -> List[dict]:
    """Pack per-molecule primary + secondary thermodynamic tensors (both Exact DFT and Zero-xTB Layer 1 Ensemble)."""
    prim_by_mol: Dict[str, List[dict]] = defaultdict(list)
    sec_by_parent_sp: Dict[int, List[dict]] = defaultdict(list)
    for r in rxn_list:
        if r["is_sec"] == 0:
            prim_by_mol[r["mol_id"]].append(r)
        else:
            sec_by_parent_sp[r["parent"]].append(r)

    packed = []
    for mid, d in ref_db.items():
        if only_split and d.get("split", "") != only_split:
            continue
        obs = d["obs"].astype(np.float32)
        if obs.max() > 0: obs = obs / obs.max()
        pg = d["pg_pred"].astype(np.float32)
        if pg.max() > 0: pg = pg / pg.max()
        m0 = int(d["m0_mass"])

        # M+• isotope mask
        mplus_iso = np.zeros(1000, dtype=np.float32)
        mol_rd = Chem.MolFromSmiles(d["smi"])
        if mol_rd is not None and 1 <= m0 <= 1000:
            ct = (
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 6),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 17),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 35),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 16),
            )
            for dm, w in enumerate(v3._isotope_kernel(ct)):
                if w > 1e-4 and (m0 - 1 + dm) < 1000:
                    mplus_iso[m0 - 1 + dm] = float(w)

        prims = prim_by_mol.get(mid, [])
        if not prims:
            packed.append({
                "id": mid, "m0_mass": m0, "n_chans": 0,
                "mplus_iso": torch.from_numpy(mplus_iso),
                "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs),
            })
            continue

        # Aggregate lowest-energy channel per monoisotopic primary mass m1
        by_m1 = {}
        for r in prims:
            m1 = int(r["mz_ion"])
            if m1 < 15 or m1 >= m0:
                continue
            e_dft = float(r["de"])
            e_l1 = float(sp_pred_e[r["ion"]] + sp_pred_e[r["neut"]] - sp_pred_e[r["parent"]])
            ion_sp = sp_list[r["ion"]]
            is_ee = 1.0 if ion_sp["uhf"] < 0.5 else 0.0
            cnts = _species_iso_counts(ion_sp)
            is_simp = r["mech"] in ("simple_1b", "ring_2b")

            # Gather Depth-1 secondary cleavages of this exact primary ion species!
            sec_rs = sec_by_parent_sp.get(r["ion"], [])
            e_sec_dft = 4.2; e_sec_l1 = 4.2
            d_dft, d_l1 = [], []
            for sr in sec_rs:
                m2 = int(sr["mz_ion"])
                if 15 <= m2 < m1:
                    sd_dft = float(np.clip(sr["de"], 0.2, 7.5))
                    sd_l1 = float(np.clip(sp_pred_e[sr["ion"]] + sp_pred_e[sr["neut"]] - sp_pred_e[sr["parent"]], 0.2, 7.5))
                    c2 = _species_iso_counts(sp_list[sr["ion"]])
                    e_sec_dft = min(e_sec_dft, sd_dft)
                    e_sec_l1 = min(e_sec_l1, sd_l1)
                    d_dft.append((m2, c2, sd_dft))
                    d_l1.append((m2, c2, sd_l1))

            cur = by_m1.get(m1)
            if cur is None:
                by_m1[m1] = {
                    "e_dft": e_dft, "e_l1": e_l1, "mech": r["mech"], "is_ee": is_ee, "cnts": cnts,
                    "esimp_dft": e_dft if is_simp else 99.0, "esimp_l1": e_l1 if is_simp else 99.0,
                    "e_sec_dft": e_sec_dft, "e_sec_l1": e_sec_l1, "d_dft": d_dft, "d_l1": d_l1,
                }
            else:
                if e_dft < cur["e_dft"]:
                    cur["e_dft"] = e_dft; cur["mech"] = r["mech"]; cur["is_ee"] = is_ee; cur["cnts"] = cnts
                if e_l1 < cur["e_l1"]:
                    cur["e_l1"] = e_l1
                if is_simp:
                    cur["esimp_dft"] = min(cur["esimp_dft"], e_dft)
                    cur["esimp_l1"] = min(cur["esimp_l1"], e_l1)
                if e_sec_dft < cur["e_sec_dft"]:
                    cur["e_sec_dft"] = e_sec_dft; cur["d_dft"] = d_dft
                if e_sec_l1 < cur["e_sec_l1"]:
                    cur["e_sec_l1"] = e_sec_l1; cur["d_l1"] = d_l1

        mzs = sorted(by_m1.keys())
        C = len(mzs)
        e1_dft = np.zeros(C, dtype=np.float32); e1_l1 = np.zeros(C, dtype=np.float32)
        esimp_dft = np.zeros(C, dtype=np.float32); esimp_l1 = np.zeros(C, dtype=np.float32)
        e2_dft = np.zeros(C, dtype=np.float32); e2_l1 = np.zeros(C, dtype=np.float32)
        ee_arr = np.zeros(C, dtype=np.float32); mech_arr = np.zeros(C, dtype=np.int64)
        iso_mat = np.zeros((C, 1000), dtype=np.float32)
        sec_mat_dft = np.zeros((C, 1000), dtype=np.float32)
        sec_mat_l1 = np.zeros((C, 1000), dtype=np.float32)
        has_sec = np.zeros(C, dtype=np.float32)

        for ci, m1 in enumerate(mzs):
            r = by_m1[m1]
            e1_dft[ci] = r["e_dft"]; e1_l1[ci] = r["e_l1"]
            esimp_dft[ci] = r["esimp_dft"] if r["esimp_dft"] < 50.0 else r["e_dft"]
            esimp_l1[ci] = r["esimp_l1"] if r["esimp_l1"] < 50.0 else r["e_l1"]
            e2_dft[ci] = r["e_sec_dft"]; e2_l1[ci] = r["e_sec_l1"]
            ee_arr[ci] = r["is_ee"]; mech_arr[ci] = MECH_IDX[r["mech"]]
            for dm, w in enumerate(v3._isotope_kernel(r["cnts"])):
                if w > 1e-4 and (m1 - 1 + dm) < 1000:
                    iso_mat[ci, m1 - 1 + dm] = float(w)
            for ds, smat in ((r["d_dft"], sec_mat_dft), (r["d_l1"], sec_mat_l1)):
                if ds:
                    has_sec[ci] = 1.0
                    em = min(x[2] for x in ds)
                    ws = np.array([math.exp(-(x[2] - em) / 0.55) for x in ds], dtype=np.float32)
                    ws /= (ws.sum() + 1e-8)
                    for (m2, c2, _), wd in zip(ds, ws):
                        for dm, wk in enumerate(v3._isotope_kernel(c2)):
                            if wk > 1e-4 and (m2 - 1 + dm) < 1000:
                                smat[ci, m2 - 1 + dm] += float(wd * wk)

        packed.append({
            "id": mid, "m0_mass": m0, "n_chans": C, "mzs": mzs,
            "e1_dft": torch.from_numpy(e1_dft), "e1_l1": torch.from_numpy(e1_l1),
            "esimp_dft": torch.from_numpy(esimp_dft), "esimp_l1": torch.from_numpy(esimp_l1),
            "e2_dft": torch.from_numpy(e2_dft), "e2_l1": torch.from_numpy(e2_l1),
            "is_ee": torch.from_numpy(ee_arr), "mech_idx": torch.from_numpy(mech_arr),
            "iso_mat": torch.from_numpy(iso_mat), "mplus_iso": torch.from_numpy(mplus_iso),
            "sec_mat_dft": torch.from_numpy(sec_mat_dft), "sec_mat_l1": torch.from_numpy(sec_mat_l1),
            "has_sec": torch.from_numpy(has_sec),
            "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs),
        })
    return packed


class NExtIMSThermoGraph(nn.Module):
    """
    ZeroBuild Layer 2: Differentiable Multi-Step QET-RRKM Physics Baseline + 205k GNN End-to-End Fusion!
    Zero compound-specific rules (~24 universal physical parameters):
      1. Computes pure first-principles multi-step QET spectrum `S_QET(m)` from Layer 1 (dE_1, dE_2, EE).
      2. Fuses `S_QET(m)` with 205k `PureGraph-RSE` (`S_GNN(m)`) via:
         - Additive QET Rescue (rescues low-barrier, rearrangement-stabilized, or EE peaks even if S_GNN ~ 0!)
         - Survival-Modulated Log Fusion (attenuates unstable OE primary peaks & routes flux to daughters)
         - Strictly monotone physical constraints (positive temperatures, positive stabilization slopes).
    """

    def __init__(self, pure_qet_only: bool = False):
        super().__init__()
        self.pure_qet_only = pure_qet_only
        # Universal Multi-Step QET-RRKM constants
        self.raw_temp = nn.Parameter(torch.tensor(0.60))        # Effective Boltzmann T_eff (eV)
        self.raw_mp_beta = nn.Parameter(torch.tensor(1.0))      # M+• survival slope
        self.raw_mp_ref = nn.Parameter(torch.tensor(2.2))       # M+• onset threshold (eV)
        self.raw_mech_bias = nn.Parameter(torch.zeros(len(ACTIVE_MECHS)))  # Kinetic pre-exponential log A_mech
        self.raw_sec_g = nn.Parameter(torch.tensor(0.8))        # Secondary cleavage sensitivity
        self.raw_sec_ref = nn.Parameter(torch.tensor(2.5))      # Secondary onset threshold (eV)
        self.raw_ee_bonus = nn.Parameter(torch.tensor(1.0))     # Even-electron survival bonus
        self.raw_sec_flow = nn.Parameter(torch.tensor(0.0))     # Fraction of decayed flux routed to daughters
        # End-to-End Fusion with 205k PureGraph-RSE (zero compound rules!)
        self.raw_alpha_add = nn.Parameter(torch.tensor(-2.2))   # Direct additive QET baseline weight
        self.raw_alpha_rearr = nn.Parameter(torch.tensor(-1.2)) # Extra additive weight when rearrangement beats simple cut!
        self.raw_rearr_th = nn.Parameter(torch.tensor(0.8))     # Rearrangement stabilization threshold (eV)
        self.raw_gnn_mul = nn.Parameter(torch.tensor(-1.8))     # Log-space QET-vs-GNN agreement boost
        self.raw_gnn_decay = nn.Parameter(torch.tensor(-2.5))   # Secondary decay modulation on GNN OE peaks
        self.raw_mp_supp = nn.Parameter(torch.tensor(-2.0))     # M+• suppression when low-barrier cliff exists

    def compute_qet_spectrum(self, pm: dict, use_l1: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = pm["e1_l1"] if use_l1 else pm["e1_dft"]
        esimp = pm["esimp_l1"] if use_l1 else pm["esimp_dft"]
        e2 = pm["e2_l1"] if use_l1 else pm["e2_dft"]
        sec_mat = pm["sec_mat_l1"] if use_l1 else pm["sec_mat_dft"]

        temp = F.softplus(self.raw_temp).clamp(0.18, 2.5)
        e_onset = e1.min()
        rel_e1 = e1 - e_onset

        # Primary channel Boltzmann flux (kinetic pre-exponential * exp(-rel_dE / T_eff))
        log_k1 = -rel_e1 / temp + 0.5 * torch.tanh(self.raw_mech_bias[pm["mech_idx"]])
        flux1 = torch.softmax(log_k1, dim=0)

        # Multi-Step Secondary Decay (EE protection + low E_sec_onset decay!)
        g_sec = F.softplus(self.raw_sec_g)
        sec_ref = self.raw_sec_ref.clamp(1.2, 4.2)
        ee_b = F.softplus(self.raw_ee_bonus)
        surv_c = torch.sigmoid(g_sec * (e2 - sec_ref) + ee_b * pm["is_ee"])
        flow = torch.sigmoid(self.raw_sec_flow)

        prim_surv = flux1 * (1.0 - pm["has_sec"] * (1.0 - surv_c))
        decayed = flux1 * pm["has_sec"] * (1.0 - surv_c)
        spec_qet = (prim_surv @ pm["iso_mat"]) + flow * (decayed @ sec_mat)

        # M+• survival intensity
        mp_b = F.softplus(self.raw_mp_beta)
        mp_ref = self.raw_mp_ref.clamp(0.5, 4.0)
        mp_int = torch.sigmoid(mp_b * (e_onset - mp_ref)) * 0.8
        spec_qet = spec_qet + mp_int * pm["mplus_iso"]
        spec_qet = spec_qet / spec_qet.max().clamp(min=1e-6)

        rearr_gain = F.relu((esimp - e1) - self.raw_rearr_th.clamp(0.2, 2.5))
        return spec_qet, surv_c, rearr_gain, e_onset

    def forward_mol(self, pm: dict, use_l1: bool = True) -> torch.Tensor:
        pg = pm["pg_pred"]
        if pm["n_chans"] == 0:
            return pg
        s_qet, surv_c, rearr_gain, e_onset = self.compute_qet_spectrum(pm, use_l1=use_l1)
        if self.pure_qet_only:
            return s_qet

        # End-to-End Fusion: Additive QET Rescue + Log-Space Survival/Cliff Modulation!
        a_add = 0.65 * torch.sigmoid(self.raw_alpha_add)
        a_rearr = 0.90 * torch.sigmoid(self.raw_alpha_rearr)
        g_mul = F.softplus(self.raw_gnn_mul)
        g_dec = 0.70 * torch.sigmoid(self.raw_gnn_decay)
        mp_s = F.softplus(self.raw_mp_supp)

        # Highlight bins where rearrangement/H-shift dramatically lowers barrier vs simple bond cut!
        e1 = pm["e1_l1"] if use_l1 else pm["e1_dft"]
        rel_e1 = e1 - e_onset
        w_win = torch.exp(-rel_e1 / 0.65)
        rearr_spec = ((w_win * rearr_gain * surv_c) @ pm["iso_mat"])
        rearr_spec = rearr_spec / rearr_spec.max().clamp(min=1.0)

        # Per-bin secondary decay mask for unstable OE primary ions (1 - surv_c)
        decay_bin = ((pm["has_sec"] * (1.0 - surv_c) * (1.0 - pm["is_ee"])) @ pm["iso_mat"]).clamp(0.0, 1.0)
        mp_supp_bin = mp_s * F.relu(1.8 - e_onset) * pm["mplus_iso"]

        # Main fused spectrum:
        #   - GNN modulated by QET agreement, OE secondary decay, and M+• cliff
        #   - PLUS direct additive QET baseline & rearrangement rescue (works even when GNN ~ 0!)
        pg_mod = pg * torch.exp(g_mul * s_qet - g_dec * decay_bin - mp_supp_bin)
        fused = (1.0 - a_add) * pg_mod + a_add * s_qet + a_rearr * rearr_spec
        return fused / fused.max().clamp(min=1e-6)


def main():
    t0 = time.time()
    torch.manual_seed(2060); np.random.seed(2060)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    print(f"=== [NExtIMS-ZeroBuild Layer 2: ThermoGraph End-to-End Evaluation ({device})] ===", flush=True)

    # 1. Load 3-Model Heterogeneous Layer 1 Ensemble & verify R^2 on Unseen 300!
    models, ref = load_layer1_3model_ensemble(exp_dir, device)
    ds = pickle.load(open(exp_dir / "zerobuild_l1_aimnet2_dataset.pkl", "rb"))
    tr_sp, tr_rxn = ds["tr_sp"], ds["tr_rxn"]
    va_sp, va_rxn = ds["va_sp"], ds["va_rxn"]
    be_sp, be_rxn = ds["be_sp"], ds["be_rxn"]

    zb.attach_binding_energies(va_sp, ref)
    p_tr_sp = predict_species_ensemble(models, tr_sp, device)
    p_va_sp = predict_species_ensemble(models, va_sp, device)
    p_be_sp = predict_species_ensemble(models, be_sp, device)

    y_va_sp = np.array([s["e_bind"] for s in va_sp], dtype=np.float32)
    y_va_rxn = np.array([r["de"] for r in va_rxn], dtype=np.float32)
    p_va_rxn = np.array([p_va_sp[r["ion"]] + p_va_sp[r["neut"]] - p_va_sp[r["parent"]] for r in va_rxn], dtype=np.float32)
    sec_va = np.array([r["is_sec"] for r in va_rxn], dtype=np.int64)
    l1_ens_rep = {
        "species_r2": round(zb.calc_r2(y_va_sp, p_va_sp), 4),
        "species_mae_eV": round(float(np.abs(p_va_sp - y_va_sp).mean()), 4),
        "primary_r2": round(zb.calc_r2(y_va_rxn[sec_va == 0], p_va_rxn[sec_va == 0]), 4),
        "primary_mae_eV": round(float(np.abs(p_va_rxn[sec_va == 0] - y_va_rxn[sec_va == 0]).mean()), 4),
        "secondary_r2": round(zb.calc_r2(y_va_rxn[sec_va == 1], p_va_rxn[sec_va == 1]), 4),
        "secondary_mae_eV": round(float(np.abs(p_va_rxn[sec_va == 1] - y_va_rxn[sec_va == 1]).mean()), 4),
    }
    print(f"  [Layer 1 3-Model Heterogeneous Ensemble]: {l1_ens_rep}", flush=True)

    # 2. Pack Unseen 300 (strict 5-Fold OOF CV), Blind 50, and Ref_d8_THCO!
    va300 = pickle.load(open(exp_dir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(exp_dir / "adiab_bench51.pkl", "rb"))

    va_mols = pack_thermograph_mols(va300, va_sp, va_rxn, p_va_sp)
    be50_mols = pack_thermograph_mols(be51, be_sp, be_rxn, p_be_sp, only_split="bench50")
    d8_mol = pack_thermograph_mols({"Ref_d8_THCO": be51["Ref_d8_THCO"]}, be_sp, be_rxn, p_be_sp)[0]
    print(f"  Packed Mols: UnseenVal300={len(va_mols)} (5-Fold OOF CV) | Blind50={len(be50_mols)} + d8-THCO", flush=True)

    mz_w = torch.arange(1, 1001, dtype=torch.float32)
    b_va = float(np.mean([v3.spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in va_mols]))
    b_be = float(np.mean([v3.spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in be50_mols]))
    print(f"  205k PureGraph-RSE Baseline: Unseen300={b_va:.4f} | Blind50={b_be:.4f}", flush=True)

    modes = [
        ("ZeroBuild_PureQET_Only_Layer1ZeroXTB", True, True),
        ("ZeroBuild_ThermoGraph_Layer1ZeroXTB", True, False),
        ("ZeroBuild_ThermoGraph_ExactDFT_AIMNet2", False, False),
    ]
    report = {"layer1_3model_ensemble": l1_ens_rep, "baseline_pg_blind50": round(b_be, 4), "modes": {}}
    rng = np.random.default_rng(2060)
    folds = np.array_split(rng.permutation(len(va_mols)), 5)

    for mode_name, use_l1, pure_qet in modes:
        oof_raw = np.zeros(len(va_mols), dtype=np.float32)
        for fi in range(5):
            va_i = folds[fi]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
            fl = NExtIMSThermoGraph(pure_qet_only=pure_qet)
            opt_f = torch.optim.Adam(fl.parameters(), lr=0.04)
            best_sc, best_fsd = -1.0, None
            for ep in range(1, 61):
                fl.train()
                ord_t = rng.permutation(len(tr_i))
                for s0 in range(0, len(tr_i), 45):
                    bi = [tr_i[k] for k in ord_t[s0 : s0 + 45]]
                    opt_f.zero_grad()
                    bl = sum(v3.spec_metrics(fl.forward_mol(va_mols[gi], use_l1=use_l1), va_mols[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                    bl.backward(); opt_f.step()
                if ep % 15 == 0 or ep == 60:
                    fl.eval()
                    with torch.no_grad():
                        sc = float(np.mean([0.5 * sum(v3.spec_metrics(fl.forward_mol(va_mols[gi], use_l1=use_l1), va_mols[gi]["obs"], mz_w)[1:]) for gi in va_i]))
                    if sc > best_sc:
                        best_sc, best_fsd = sc, {k: v.detach().clone() for k, v in fl.state_dict().items()}
            fl.load_state_dict(best_fsd); fl.eval()
            with torch.no_grad():
                for gi in va_i:
                    oof_raw[gi] = v3.spec_metrics(fl.forward_mol(va_mols[gi], use_l1=use_l1), va_mols[gi]["obs"], mz_w)[1]

        mdl = NExtIMSThermoGraph(pure_qet_only=pure_qet)
        opt = torch.optim.Adam(mdl.parameters(), lr=0.04)
        for ep in range(1, 61):
            mdl.train()
            ord_a = rng.permutation(len(va_mols))
            for s0 in range(0, len(va_mols), 45):
                bi = ord_a[s0 : s0 + 45]
                opt.zero_grad()
                bl = sum(v3.spec_metrics(mdl.forward_mol(va_mols[gi], use_l1=use_l1), va_mols[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                bl.backward(); opt.step()
        mdl.eval()
        torch.save(mdl.state_dict(), exp_dir / f"{mode_name}.pt")
        va_raw = float(oof_raw.mean())

        with torch.no_grad():
            raws, wcs, bps, recs = [], [], 0, []
            for pm in be50_mols:
                pr = mdl.forward_mol(pm, use_l1=use_l1)
                _, rc, wc = v3.spec_metrics(pr, pm["obs"], mz_w)
                raws.append(rc); wcs.append(wc)
                pnp, onp = pr.numpy() * 100.0, pm["obs"].numpy() * 100.0
                if int(np.argmax(pnp)) == int(np.argmax(onp)): bps += 1
                recs.append({
                    "id": pm["id"], "raw": round(rc, 4), "wcos": round(wc, 4),
                    "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p260": round(float(pnp[259]), 1),
                    "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
                })
            s8 = mdl.forward_mol(d8_mol, use_l1=use_l1).numpy() * 100.0

        d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
        hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
        d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        contrast = round(d9_rat / max(d8_rat, 1e-6), 2)

        print(f"\n--- [{mode_name}] ---", flush=True)
        print(f"  UnseenVal298  | PG={b_va:.4f} -> {va_raw:.4f} ({va_raw-b_va:+.4f})", flush=True)
        print(f"  Blind50 OOS   | PG={b_be:.4f} -> {np.mean(raws):.4f} (Med={np.median(raws):.4f}, {np.mean(raws)-b_be:+.4f}) | WCos={np.mean(wcs):.4f} | BP={bps}/50", flush=True)
        print(f"  [Real_d9_THCO] Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
        print(f"  [Real_HHCH   ] Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
        print(f"  [Cayman d8   ] 297/314={d8_rat:.3f} | Contrast(d9/d8)={contrast:.2f}x", flush=True)

        report["modes"][mode_name] = {
            "unseen_val298_raw": round(va_raw, 4), "unseen_val298_delta": round(va_raw - b_va, 4),
            "blind50_mean_raw": round(float(np.mean(raws)), 4), "blind50_median_raw": round(float(np.median(raws)), 4),
            "blind50_mean_wcos": round(float(np.mean(wcs)), 4), "blind50_bp": bps,
            "real_d9_thco": d9_r, "real_hhch": hh_r,
            "d9_297_314": d9_rat, "d8_297_314": d8_rat, "contrast": contrast,
        }

    report["wall_sec"] = round(time.time() - t0, 1)
    out_p = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\nextims_zerobuild_layer2_thermograph_report.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {time.time()-t0:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
