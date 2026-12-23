"""
Local evaluator for Colab-trained ProductGraphThermoNet + NExtIMS-OrthoQET v3 Multi-Step Cascade.
Loads D:/NExtIMS_scale/exp_orthoqet/product_graph_thermo_net.pt and runs:
  1. Full mechanism-wise R^2 / MAE audit on Unseen 300 Val Mols (6,397 channels).
  2. Depth-1 Secondary Cascade Decay computation on GPU via ProductGraphThermoNet.
  3. 5-Fold OOF CV on Unseen 300 + 100% Blind 50 + Cayman d8-THCO evaluation.
  4. Saves results/inverse_ms/nextims_colab_productgraph_cascade_v3_report.json.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_productgraph_cascade_v3 as v3


def main():
    t0 = time.time()
    torch.manual_seed(2035)
    np.random.seed(2035)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [Local Eval: Colab ProductGraphThermoNet + OrthoQET v3 Cascade ({device})] ===", flush=True)

    exp_dir = Path(r"D:\NExtIMS_scale\exp_orthoqet")
    tr600 = pickle.load(open(exp_dir / "adiab_train600.pkl", "rb"))
    ex362 = pickle.load(open(exp_dir / "colab_extra_train_adiab.pkl", "rb"))
    va300 = pickle.load(open(exp_dir / "adiab_val300.pkl", "rb"))
    be51 = pickle.load(open(exp_dir / "adiab_bench51.pkl", "rb"))

    tr_all = dict(tr600)
    tr_all.update(ex362)
    print(f"  Train Pool: {len(tr_all)} mols (600 base + {len(ex362)} Colab ring-enriched) | UnseenVal={len(va300)} | Blind={len(be51)}", flush=True)

    va_s, va_m2i = v3.dataset_to_pg_samples(va300)
    be_s, be_m2i = v3.dataset_to_pg_samples(be51)
    print(f"  Samples: UnseenVal300={len(va_s):,} | Blind51={len(be_s):,}", flush=True)

    pg_net = v3.ProductGraphThermoNet(dim=160, n_layers=5, meta_dim=13, dropout=0.12).to(device)
    sd = torch.load(exp_dir / "product_graph_thermo_net.pt", map_location=device, weights_only=True)
    pg_net.load_state_dict(sd)
    pg_net.eval()

    def _eval_pg(s_list):
        ps = []
        with torch.no_grad():
            for st in range(0, len(s_list), 128):
                ps.append(pg_net.forward_batch(s_list[st : st + 128], device).cpu().numpy())
        return np.concatenate(ps)

    pv_va = _eval_pg(va_s)
    pv_be = _eval_pg(be_s)
    y_va = np.array([s["y"] for s in va_s], dtype=np.float32)
    m_va = np.array([s["mech_idx"] for s in va_s], dtype=np.int64)

    overall_mae = float(np.abs(pv_va - y_va).mean())
    overall_r2 = float(1.0 - ((pv_va - y_va) ** 2).sum() / (((y_va - y_va.mean()) ** 2).sum() + 1e-8))
    print(f"\n>>> [ProductGraphThermoNet Unseen 300 Val Mols] Overall MAE = {overall_mae:.4f} eV | R^2 = {overall_r2:.4f} <<<", flush=True)

    mech_report = {}
    for mi, mn in enumerate(v3.ACTIVE_MECHS):
        sel = (m_va == mi)
        if sel.sum() > 10:
            ym, pm_v = y_va[sel], pv_va[sel]
            mae_m = float(np.abs(pm_v - ym).mean())
            r2_m = float(1.0 - ((pm_v - ym) ** 2).sum() / (((ym - ym.mean()) ** 2).sum() + 1e-8))
            mech_report[mn] = {"n": int(sel.sum()), "mae_eV": round(mae_m, 4), "r2": round(r2_m, 4)}
            print(f"    - {mn:12s} (n={int(sel.sum()):4d}): MAE = {mae_m:.3f} eV | R^2 = {r2_m:.4f}", flush=True)

    # Part 3: Secondary Cascade Decay
    print("\n=== [Part 3: Computing Multi-Step Depth-1 Secondary Decay via ProductGraphThermoNet (GPU)] ===", flush=True)
    t_sec = time.time()

    def _pack_v3_mol(mid: str, d: dict, m2i: dict, pred_arr: np.ndarray) -> dict:
        obs = d["obs"].astype(np.float32)
        if obs.max() > 0: obs = obs / obs.max()
        pg = d["pg_pred"].astype(np.float32)
        if pg.max() > 0: pg = pg / pg.max()
        m0 = int(d["m0_mass"])

        mplus_mask = np.zeros(1000, dtype=np.float32)
        mol_rd = Chem.MolFromSmiles(d["smi"])
        if mol_rd is not None and 1 <= m0 <= 1000:
            ct = (
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 6),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 17),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 35),
                sum(1 for a in mol_rd.GetAtoms() if a.GetAtomicNum() == 16),
            )
            for dm, w in enumerate(v3._isotope_kernel(ct)):
                if w > 0.02 and (m0 - 1 + dm) < 1000: mplus_mask[m0 - 1 + dm] = 1.0

        recs = m2i.get(mid, [])
        if not recs:
            return {"id": mid, "cls": d.get("cls", ""), "m0_mass": m0, "n_chans": 0, "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs)}

        prim_list = [r for _, r in recs]
        sec_map = v3.compute_secondary_decay_for_mol(d, prim_list, pg_net, device)

        by_mz = {}
        for idx_s, r in recs:
            mz = r["mz"]; fr = r["frac"]
            pen = -0.20 * math.log(max(fr, 0.05))
            e_ex = float(r["de"]) + pen
            e_su = float(pred_arr[idx_s]) + pen
            is_s = r["mech"] in ("simple_1b", "ring_2b")
            cur = by_mz.get(mz)
            if cur is None:
                by_mz[mz] = {"cnts": r["cnts"], "e_ex": e_ex, "e_su": e_su, "mech": r["mech"], "fr": fr,
                             "simp_ex": e_ex if is_s else 99.0, "simp_su": e_su if is_s else 99.0}
            else:
                if e_ex < cur["e_ex"]: cur["e_ex"], cur["mech"], cur["fr"] = e_ex, r["mech"], fr
                if e_su < cur["e_su"]: cur["e_su"] = e_su
                if is_s:
                    cur["simp_ex"] = min(cur["simp_ex"], e_ex)
                    cur["simp_su"] = min(cur["simp_su"], e_su)

        mzs = sorted(by_mz.keys())
        C = len(mzs)
        e3d_ex = np.zeros(C, dtype=np.float32); e3d_su = np.zeros(C, dtype=np.float32)
        esimp_ex = np.zeros(C, dtype=np.float32); esimp_su = np.zeros(C, dtype=np.float32)
        mechs = np.zeros(C, dtype=np.int64); fracs = np.zeros(C, dtype=np.float32)
        iso_add = np.zeros((C, 1000), dtype=np.float32); iso_raw = np.zeros((C, 1000), dtype=np.float32)
        e_sec_arr = np.full(C, 4.2, dtype=np.float32); is_ee_arr = np.ones(C, dtype=np.float32)
        has_sec = np.zeros(C, dtype=np.float32); sec_trans = np.zeros((C, 1000), dtype=np.float32)
        mz_idx = np.array([m - 1 for m in mzs], dtype=np.int64)

        for ci, mz in enumerate(mzs):
            r = by_mz[mz]
            e3d_ex[ci] = r["e_ex"]; e3d_su[ci] = r["e_su"]
            esimp_ex[ci] = r["simp_ex"] if r["simp_ex"] < 50.0 else r["e_ex"]
            esimp_su[ci] = r["simp_su"] if r["simp_su"] < 50.0 else r["e_su"]
            mechs[ci] = v3.MECH_IDX[r["mech"]]; fracs[ci] = r["fr"]
            for dm, w in enumerate(v3._isotope_kernel(r["cnts"])):
                if w > 1e-4 and (mz - 1 + dm) < 1000:
                    iso_add[ci, mz - 1 + dm] = float(w)
                    if w > 0.02: iso_raw[ci, mz - 1 + dm] = float(w) * (float(pg[mz - 1]) + 0.05)
            si = sec_map.get(mz)
            if si is not None:
                is_ee_arr[ci] = si["is_ee"]
                e_sec_arr[ci] = si["e_sec_onset"]
                if si["daughters"]:
                    has_sec[ci] = 1.0
                    ds = si["daughters"]
                    emin_d = min(x[2] for x in ds)
                    ws = np.array([math.exp(-(x[2] - emin_d) / 0.60) for x in ds], dtype=np.float32)
                    ws /= (ws.sum() + 1e-8)
                    for (m2, cnt2, _), wd in zip(ds, ws):
                        for dm, wk in enumerate(v3._isotope_kernel(cnt2)):
                            if wk > 1e-4 and (m2 - 1 + dm) < 1000:
                                sec_trans[ci, m2 - 1 + dm] += float(wd * wk)

        w_sum = iso_raw.sum(axis=0, keepdims=True)
        iso_mul = np.where(w_sum > 1e-6, iso_raw / np.maximum(w_sum, 1e-6), 0.0).astype(np.float32)
        e2d_ref = np.maximum(esimp_su, e3d_su + 0.2).astype(np.float32)

        return {
            "id": mid, "cls": d.get("cls", ""), "m0_mass": m0, "n_chans": C, "mzs": mzs,
            "mz_idx": torch.from_numpy(mz_idx),
            "e3d_exact": torch.from_numpy(e3d_ex), "e3d_surr": torch.from_numpy(e3d_su),
            "e2d_base": torch.from_numpy(e2d_ref),
            "e_simp_exact": torch.from_numpy(esimp_ex), "e_simp_surr": torch.from_numpy(esimp_su),
            "mech_idx": torch.from_numpy(mechs), "frac": torch.from_numpy(fracs),
            "iso_mul": torch.from_numpy(iso_mul), "iso_add": torch.from_numpy(iso_add),
            "mplus_iso_mask": torch.from_numpy(mplus_mask),
            "e_sec_onset": torch.from_numpy(e_sec_arr), "is_ee": torch.from_numpy(is_ee_arr),
            "has_sec": torch.from_numpy(has_sec), "sec_trans_mat": torch.from_numpy(sec_trans),
            "pg_pred": torch.from_numpy(pg), "obs": torch.from_numpy(obs),
        }

    val_mols = [_pack_v3_mol(mid, d, va_m2i, pv_va) for mid, d in va300.items()]
    bench50 = [_pack_v3_mol(mid, d, be_m2i, pv_be) for mid, d in be51.items() if d["split"] == "bench50"]
    d8_pm = _pack_v3_mol("Ref_d8_THCO", be51["Ref_d8_THCO"], be_m2i, pv_be)
    print(f"  Computed Depth-1 secondary cascade for {len(val_mols)+len(bench50)+1} mols in {time.time()-t_sec:.1f}s", flush=True)

    bmap = {pm["id"]: pm for pm in bench50}; bmap["Ref_d8_THCO"] = d8_pm
    for mid in ("Real_d9_THCO", "Ref_d8_THCO"):
        pm = bmap[mid]
        print(f"  [{mid}] Secondary Decay Physics:", flush=True)
        for ci, mz in enumerate(pm["mzs"]):
            if mz in (297, 313, 314, 300):
                print(f"    m/z {mz:3d} | E_adiab={float(pm['e3d_exact'][ci]):4.2f} PG_Net={float(pm['e3d_surr'][ci]):4.2f} | EE={int(pm['is_ee'][ci])} | E_sec_onset={float(pm['e_sec_onset'][ci]):4.2f} eV", flush=True)

    rng = np.random.default_rng(2035)
    mz_w = torch.arange(1, 1001, dtype=torch.float32)
    b_vr = [v3.spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in val_mols]
    b_br = [v3.spec_metrics(pm["pg_pred"], pm["obs"], mz_w)[1] for pm in bench50]
    folds = np.array_split(rng.permutation(len(val_mols)), 5)

    final_rep = {
        "n_train_mols": len(tr_all), "n_extra_colab_mols": len(ex362), "n_val_channels": len(va_s),
        "product_graph_thermo_net": {"mae_eV": round(overall_mae, 4), "r2": round(overall_r2, 4), "by_mech": mech_report},
        "modes": {},
    }

    for mode_name, use_surr in (("OrthoQET_v3_Cascade_ExactAdiabatic", False), ("OrthoQET_v3_Cascade_ProductGraphZeroXTB", True)):
        oof_raw = np.zeros(len(val_mols), dtype=np.float32)
        for fi in range(5):
            va_i = folds[fi]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
            lyr = v3.OrthoQETv3CascadeLayer()
            opt_l = torch.optim.Adam(lyr.parameters(), lr=0.04)
            best_sc, best_lsd = -1.0, None
            for ep in range(1, 61):
                lyr.train()
                ord_t = rng.permutation(len(tr_i))
                for s0 in range(0, len(tr_i), 40):
                    bi = [tr_i[k] for k in ord_t[s0 : s0 + 40]]
                    opt_l.zero_grad()
                    bl = sum(v3.spec_metrics(lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                    bl.backward(); opt_l.step()
                if ep % 15 == 0 or ep == 60:
                    lyr.eval()
                    with torch.no_grad():
                        sc = float(np.mean([0.5 * sum(v3.spec_metrics(lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[1:]) for gi in va_i]))
                    if sc > best_sc: best_sc, best_lsd = sc, {k: v.detach().clone() for k, v in lyr.state_dict().items()}
            lyr.load_state_dict(best_lsd); lyr.eval()
            with torch.no_grad():
                for gi in va_i:
                    oof_raw[gi] = v3.spec_metrics(lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[1]

        s_lyr = v3.OrthoQETv3CascadeLayer()
        opt_s = torch.optim.Adam(s_lyr.parameters(), lr=0.04)
        for ep in range(1, 61):
            s_lyr.train()
            ord_a = rng.permutation(len(val_mols))
            for s0 in range(0, len(val_mols), 45):
                bi = ord_a[s0 : s0 + 45]
                opt_s.zero_grad()
                bl = sum(v3.spec_metrics(s_lyr.forward_mol(val_mols[gi], use_surr=use_surr), val_mols[gi]["obs"], mz_w)[0] for gi in bi) / len(bi)
                bl.backward(); opt_s.step()
        s_lyr.eval()
        torch.save({"state_dict": s_lyr.state_dict(), "params": s_lyr.get_params_dict()}, exp_dir / f"{mode_name}.pt")

        recs, raws, wcs, bps = [], [], [], 0
        with torch.no_grad():
            for pm in bench50:
                pr = s_lyr.forward_mol(pm, use_surr=use_surr)
                _, rc, wc = v3.spec_metrics(pr, pm["obs"], mz_w)
                raws.append(rc); wcs.append(wc)
                pnp, onp = pr.numpy() * 100.0, pm["obs"].numpy() * 100.0
                if int(np.argmax(pnp)) == int(np.argmax(onp)): bps += 1
                recs.append({
                    "id": pm["id"], "raw": round(rc, 4), "wcos": round(wc, 4),
                    "p297": round(float(pnp[296]), 1), "p314": round(float(pnp[313]), 1), "p260": round(float(pnp[259]), 1),
                    "top5": [(int(i + 1), round(float(pnp[i]), 1)) for i in np.argsort(-pnp)[:5] if pnp[i] >= 2.0],
                })
            s8 = s_lyr.forward_mol(d8_pm, use_surr=use_surr).numpy() * 100.0

        d8_rat = round(float(s8[296] / max(s8[313], 1e-6)), 3)
        d9_r = [r for r in recs if r["id"] == "Real_d9_THCO"][0]
        hh_r = [r for r in recs if r["id"] == "Real_HHCH"][0]
        d9_rat = round(d9_r["p297"] / max(d9_r["p314"], 1e-6), 3)
        contrast = round(d9_rat / max(d8_rat, 1e-6), 2)

        print(f"\n--- [{mode_name}] ---", flush=True)
        print(f"  Unseen300 OOF | PG={np.mean(b_vr):.4f} -> {oof_raw.mean():.4f} ({oof_raw.mean()-np.mean(b_vr):+.4f})", flush=True)
        print(f"  Blind50 OOS   | PG={np.mean(b_br):.4f} -> {np.mean(raws):.4f} (Med={np.median(raws):.4f}, {np.mean(raws)-np.mean(b_br):+.4f}) | WCos={np.mean(wcs):.4f} | BP={bps}/50", flush=True)
        print(f"  [Real_d9_THCO] Raw={d9_r['raw']:.4f} WCos={d9_r['wcos']:.4f} | 297/314={d9_rat:.3f} ({d9_r['p297']}/{d9_r['p314']}) | Top5={d9_r['top5']}", flush=True)
        print(f"  [Real_HHCH   ] Raw={hh_r['raw']:.4f} WCos={hh_r['wcos']:.4f} | p260={hh_r['p260']} | Top5={hh_r['top5']}", flush=True)
        print(f"  [Cayman d8   ] 297/314={d8_rat:.3f} | Contrast(d9/d8)={contrast:.2f}x", flush=True)
        print(f"  Params: {s_lyr.get_params_dict()}", flush=True)

        final_rep["modes"][mode_name] = {
            "unseen300_oof_raw": round(float(oof_raw.mean()), 4), "unseen300_delta": round(float(oof_raw.mean() - np.mean(b_vr)), 4),
            "blind50_mean_raw": round(float(np.mean(raws)), 4), "blind50_median_raw": round(float(np.median(raws)), 4),
            "blind50_mean_wcos": round(float(np.mean(wcs)), 4), "blind50_bp": bps,
            "real_d9_thco": d9_r, "real_hhch": hh_r, "d9_297_314": d9_rat, "d8_297_314": d8_rat, "contrast": contrast,
            "params": s_lyr.get_params_dict(),
        }

    final_rep["wall_sec"] = round(time.time() - t0, 1)
    out_json = Path(r"c:\Users\plane\NExtIMS\results\inverse_ms\nextims_colab_productgraph_cascade_v3_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(final_rep, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {time.time()-t0:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
