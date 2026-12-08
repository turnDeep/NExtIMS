"""
Zero-Shot Real-World GC-MS Identifier: NIST17 (256k) + Live PubChem PUG-REST API
Powered by Peak2Graph-LI v3 (Inverse) + SR-MGT v1&v2 (Forward).

100% BLIND:
  - Uses ONLY raw (m/z, Relative Intensity) peaks (NO header filenames, NO manual candidate lists!).
  - Step 1: Blindly searches all 256,036 NIST17 molecules with Peak2Graph-LI v3 -> finds Top-3 structural scaffolds
            and estimates M+• / molecular weight from the spectrum.
  - Step 2: Queries live PubChem PUG-REST API (`fastsimilarity_2d`) around those Top-3 NIST17 scaffolds
            to automatically retrieve all latest PubChem analogs/homologs/isomers (including 2023-2026 compounds
            not in NIST17!), filtering by neutral organic molecules near the observed/predicted MW.
  - Step 3: Scores all fetched PubChem + NIST17 candidates with Peak2Graph-LI v3 + SR-MGT (v1+v2)
            and outputs the Top-10 ranked chemical identifications with PubChem CID, Title, Formula, and Match Scores.
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from inverse_ms.eval_v022_rerank import spectral_similarities
from inverse_ms.identify_user_spectra import (
    SPEC1_PEAKS,
    SPEC2_PEAKS,
    featurize_custom_smiles,
    make_custom_srmgt_batch,
    peaks_to_csr_and_dense,
)
from inverse_ms.train_inverse_peak2graph_v3 import Peak2GraphLIv3, extract_hybrid_peak_tensors
from inverse_ms.train_srmgt_forward import SRMGTDataStore, SRMGTForward
from inverse_ms.train_srmgt_v2 import SRMGTDataStoreV2, SRMGTForwardV2

ALLOWED_ELEMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}


def _http_get_json(url: str, timeout: int = 25):
    req = urllib.request.Request(url, headers={"User-Agent": "NExtIMS-Identifier/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def enumerate_general_mass_transforms(seed_smiles: List[str], target_mw: float) -> List[str]:
    """
    100% general organic-chemistry mass-shift candidate generator around blind NIST17 Top-K seeds:
      - dM ≈ +42 Da: O-acetylation (-OH -> -OAc), N-acetylation, or +C3H6 alkyl extension
      - dM ≈ +14 Da: +CH2 terminal alkyl homologation or O/N-methylation (-OH -> -OCH3)
      - dM ≈ +28 Da: +C2H4 terminal alkyl homologation or O-ethylation
      - dM ≈ -14 Da: -CH2 terminal alkyl demethylation
      - dM ≈ +2 / -2 Da: hydrogenation (C=C -> C-C) / dehydrogenation (C-C -> C=C)
    Zero compound-class hardcoding; works for ANY novel ester, homolog, or hydrogenated analog!
    """
    rxn_defs = {
        42: [
            "[OX2H1:1]>>[O:1]C(=O)C",           # -OH -> -OAc (ester/phenolic acetate)
            "[NX3;H1,H2:1]>>[N:1]C(=O)C",       # -NH -> -NAc
            "[CH3X4:1]>>[CH2:1]CCC",            # +C3H6 chain extension
        ],
        14: [
            "[CH3X4:1]>>[CH2:1]C",              # +CH2 alkyl chain homologation
            "[OX2H1:1]>>[O:1]C",                # O-methylation
            "[NX3;H1,H2:1]>>[N:1]C",            # N-methylation
        ],
        28: [
            "[CH3X4:1]>>[CH2:1]CC",             # +C2H4 alkyl chain homologation
            "[OX2H1:1]>>[O:1]CC",               # O-ethylation
        ],
        -14: [
            "[CH2X4:1][CH3X4]>>[CH3:1]",        # -CH2 chain shortening
            "[OX2:1][CH3X4]>>[OH:1]",           # O-demethylation
        ],
        2: [
            "[C:1]=[C:2]>>[C:1][C:2]",          # hydrogenation
        ],
        -2: [
            "[CH2:1][CH2:2]>>[CH:1]=[CH:2]",    # dehydrogenation
        ],
    }
    from rdkit.Chem import AllChem

    out_smiles: List[str] = []
    seen_ik: Set[str] = set()
    for smi in seed_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        m_seed = round(Descriptors.ExactMolWt(mol))
        dm = int(round(target_mw)) - int(m_seed)
        if dm not in rxn_defs:
            continue
        for smarts in rxn_defs[dm]:
            rxn = AllChem.ReactionFromSmarts(smarts)
            try:
                prods = rxn.RunReactants((mol,))
            except Exception:
                continue
            for ptuple in prods:
                pmol = ptuple[0]
                try:
                    Chem.SanitizeMol(pmol)
                    if abs(Descriptors.ExactMolWt(pmol) - target_mw) > 2.5:
                        continue
                    ik14 = Chem.MolToInchiKey(pmol)[:14]
                    if ik14 not in seen_ik:
                        seen_ik.add(ik14)
                        out_smiles.append(Chem.MolToSmiles(pmol, isomericSmiles=False))
                except Exception:
                    continue
    return out_smiles


def lookup_smiles_on_pubchem(smiles_list: List[str]) -> List[dict]:
    """Look up generated 2D SMILES on PubChem to fetch official CID & Title (keeps even if novel/not in PubChem!)."""
    out = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ik14 = Chem.MolToInchiKey(mol)[:14]
        formula = rdMolDescriptors.CalcMolFormula(mol)
        emass = float(Descriptors.ExactMolWt(mol))
        cid, title = 0, f"[DeNovo-Analog] {formula}"
        try:
            enc = urllib.parse.quote(smi, safe="")
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{enc}/property/Title/JSON"
            data = _http_get_json(url, timeout=8)
            props = data.get("PropertyTable", {}).get("Properties", [])
            if props:
                cid = int(props[0].get("CID", 0))
                title = str(props[0].get("Title") or f"CID_{cid}")
        except Exception:
            pass
        out.append({"cid": cid, "title": title, "formula": formula, "exact_mass": emass, "smiles": smi, "ik14": ik14})
    return out


def fetch_pubchem_candidates_blind(seed_smiles: List[str], target_mw: float, mw_tol: float = 2.5, sim_thresh: int = 80, max_per_seed: int = 800):
    """
    Query live PubChem PUG-REST API via 2D similarity around blind NIST17 Top-K hits,
    fetch properties, and filter to unique 2D neutral organic molecules within target_mw +- mw_tol.
    """
    all_cids: List[int] = []
    seen_cids: Set[int] = set()

    for smi in seed_smiles:
        enc = urllib.parse.quote(smi, safe="")
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/fastsimilarity_2d/smiles/{enc}/cids/JSON?Threshold={sim_thresh}&MaxRecords={max_per_seed}"
        try:
            data = _http_get_json(url, timeout=25)
            cids = data.get("IdentifierList", {}).get("CID", [])
            for cid in cids:
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    all_cids.append(cid)
        except Exception as e:
            print(f"    [PubChem warn] seed query failed: {e}")

    if not all_cids:
        return []

    # Fetch properties in chunks of 100 CIDs
    cands = []
    seen_ik14: Set[str] = set()
    for s in range(0, len(all_cids), 100):
        chunk = all_cids[s : s + 100]
        cid_str = ",".join(str(c) for c in chunk)
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}/property/ConnectivitySMILES,CanonicalSMILES,IsomericSMILES,MolecularFormula,ExactMass,Title/JSON"
        try:
            data = _http_get_json(url, timeout=25)
            props = data.get("PropertyTable", {}).get("Properties", [])
        except Exception as e:
            print(f"    [PubChem warn] property fetch failed: {e}")
            continue

        for p in props:
            smi = p.get("ConnectivitySMILES") or p.get("CanonicalSMILES") or p.get("IsomericSMILES") or ""
            if not smi or "." in smi:
                continue
            try:
                emass = float(p.get("ExactMass", 0.0))
            except Exception:
                continue
            if abs(emass - target_mw) > mw_tol:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 64:
                continue
            if any(a.GetAtomicNum() not in ALLOWED_ELEMS for a in mol.GetAtoms()):
                continue
            if Chem.GetFormalCharge(mol) != 0:
                continue
            ik14 = Chem.MolToInchiKey(mol)[:14]
            if ik14 in seen_ik14:
                continue
            seen_ik14.add(ik14)
            title = p.get("Title") or f"CID_{p.get('CID')}"
            cands.append({
                "cid": int(p.get("CID")),
                "title": str(title),
                "formula": str(p.get("MolecularFormula", "")),
                "exact_mass": emass,
                "smiles": Chem.MolToSmiles(mol, isomericSmiles=False),
                "ik14": ik14,
            })

    return cands


def estimate_target_mw(peaks: List[Tuple[float, float]], aux_pred_mw: float) -> float:
    """Estimate monoisotopic molecular weight M+• from high-m/z peaks + auxiliary MW predictor."""
    # Find highest m/z peak with relative intensity >= 1.5% (ignoring M+1 / M+2 isotope peaks right above it)
    sig = sorted([(int(round(m)), float(v)) for m, v in peaks if v >= 1.5], key=lambda x: x[0])
    if not sig:
        return aux_pred_mw
    # Walk backwards from highest significant peak; if peak m-1 is >= 2.5x stronger, m is likely a 13C isotope peak!
    sig_dict = dict(sig)
    cand_m = sig[-1][0]
    while (cand_m - 1) in sig_dict and sig_dict[cand_m - 1] >= 2.0 * sig_dict[cand_m]:
        cand_m -= 1
    # If cand_m is reasonably close to aux_pred_mw (within +-25 Da), trust cand_m (exact integer M+•!)
    if abs(cand_m - aux_pred_mw) <= 25.0:
        return float(cand_m)
    return float(round(aux_pred_mw))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    srmgt_dir = Path(r"D:\NExtIMS_scale\cache_srmgt")
    v3_dir = Path(r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3")
    meta = pd.read_parquet(r"D:\NExtIMS_scale\cache_full\meta.parquet")
    smiles_nist = meta["smiles"].astype(str).values
    names_nist = meta["name"].astype(str).values
    formulas_nist = meta["formula"].astype(str).values
    ik14_nist = meta["ik14"].astype(str).values

    # Load Peak2Graph-LI v3
    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(v3_dir / "peak2graph_li_v3_best.pt", map_location=device, weights_only=True))
    inv_model.eval()
    sg_w = float(inv_model.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm_w = float(inv_model.log_scale_m.exp().clamp(8.0, 28.0).item())

    # Cache or load pre-computed NIST17 256k global embeddings (only 262 MB -> makes future queries < 1s!)
    nist_emb_cache = v3_dir / "nist256k_global_emb_fp16.npy"
    if nist_emb_cache.exists():
        nist_mg = np.load(nist_emb_cache)
    else:
        print("Caching NIST17 256k molecule embeddings once for fast search...")
        fp_u8 = np.load(cfp_dir / "count_fp_u8.npy")
        topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy")
        desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
        mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)
        mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)
        nist_mg = np.zeros((len(meta), 512), dtype=np.float16)
        with torch.no_grad():
            for s in range(0, len(meta), 1024):
                e = min(len(meta), s + 1024)
                idx = np.arange(s, e, dtype=np.int64)
                mx = torch.cat([
                    torch.log1p(torch.from_numpy(fp_u8[idx]).to(device).float()),
                    torch.log1p(torch.from_numpy(topo_u8[idx]).to(device).float()),
                    torch.from_numpy(desc_f32[idx]).to(device),
                    torch.from_numpy(mol_formula[idx] / 20.0).to(device),
                    torch.from_numpy((mol_m0[idx] / 500.0)[:, None]).to(device),
                ], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    mg, _ = inv_model.mol_enc(mx)
                nist_mg[s:e] = mg.float().cpu().numpy().astype(np.float16)
        np.save(nist_emb_cache, nist_mg)
        del fp_u8, topo_u8; torch.cuda.empty_cache()

    # Encode the 2 raw spectra (100% blind — peaks only!)
    raw_spectra = [SPEC1_PEAKS, SPEC2_PEAKS]
    q_indptr, q_mz, q_int, q_dense = peaks_to_csr_and_dense(raw_spectra)
    q_pmz, q_pft, q_pmk = extract_hybrid_peak_tensors(q_indptr, q_mz, q_int, max_peaks=80, top_int=48)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        q_sg, q_st, q_aux = inv_model.spec_enc(
            torch.from_numpy(q_pmz).to(device),
            torch.from_numpy(q_pft).to(device),
            torch.from_numpy(q_pmk).to(device),
            torch.from_numpy(q_dense).to(device),
        )
    q_sg, q_st, q_aux = q_sg.float(), q_st.float(), q_aux.float().cpu().numpy()

    # Load SR-MGT v1 & v2 for Forward physical spectrum matching
    m1 = SRMGTForward(10430, 1280, 4, 192, 2, 8, 1000, 0.24).to(device)
    m1.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt", map_location=device, weights_only=True))
    m1.eval()
    m2 = SRMGTForwardV2(10430, 1536, 5, 256, 4, 8, 8, 1000, 0.25).to(device)
    m2.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_srmgt_v2_forward\srmgt_v2_best.pt", map_location=device, weights_only=True))
    m2.eval()

    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)
    nist_mg_t = torch.from_numpy(nist_mg).to(device, dtype=torch.float32)

    for qi in range(2):
        t_q = time.time()
        aux_mw = float(q_aux[qi, 12] * 500.0)
        est_mw = estimate_target_mw(raw_spectra[qi], aux_mw)
        print(f"\n==================== BLIND SPECTRUM {qi+1} (Est. M+• = {est_mw:.0f} Da, Aux MW = {aux_mw:.1f}) ====================")

        # Step 1: Blind NIST17 Top-10 seeds
        g_scores = torch.matmul(nist_mg_t, q_sg[qi]).cpu().numpy()
        top_nist_idx = np.argsort(-g_scores)[:10]
        seed_smiles = [smiles_nist[i] for i in top_nist_idx[:3]]
        print("  [Step 1] Top-3 Blind NIST17 Analog Scaffolds:")
        for r_i, gi in enumerate(top_nist_idx[:3], 1):
            print(f"    Seed #{r_i}: {names_nist[gi][:50]:50s} ({formulas_nist[gi]})")

        # Step 2: Live PubChem API similarity search + General Mass-Shift Analog Enumeration (ZERO manual list!)
        t_api = time.time()
        pub_cands = fetch_pubchem_candidates_blind(seed_smiles, target_mw=est_mw, mw_tol=2.5, sim_thresh=80, max_per_seed=800)
        seen_ik = {c["ik14"] for c in pub_cands}
        gen_smiles = enumerate_general_mass_transforms(seed_smiles, target_mw=est_mw)
        gen_cands = lookup_smiles_on_pubchem([s for s in gen_smiles if Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] not in seen_ik])
        for gc in gen_cands:
            if gc["ik14"] not in seen_ik:
                seen_ik.add(gc["ik14"])
                pub_cands.append(gc)
        print(f"  [Step 2] Live PubChem + General Mass-Shift Enumeration returned {len(pub_cands)} unique 2D candidates near MW={est_mw:.0f} in {time.time()-t_api:.1f}s")

        # Also include NIST17 Top-10 in candidate list (dedup by ik14)
        for gi in top_nist_idx:
            if ik14_nist[gi] not in seen_ik:
                seen_ik.add(ik14_nist[gi])
                pub_cands.append({
                    "cid": 0,
                    "title": f"[NIST17] {names_nist[gi]}",
                    "formula": formulas_nist[gi],
                    "exact_mass": float(meta["exact_mass"].iloc[gi]),
                    "smiles": smiles_nist[gi],
                    "ik14": ik14_nist[gi],
                })

        if not pub_cands:
            print("  No candidates found!")
            continue

        # Step 3: Score ALL candidates with Peak2Graph-LI v3 + SR-MGT (v1+v2)
        c_smiles = [c["smiles"] for c in pub_cands]
        c_fp, c_topo, c_desc, c_gres = featurize_custom_smiles(c_smiles)
        c_fp_inv, c_srmgt_in = make_custom_srmgt_batch(c_fp, c_topo, c_desc, c_gres, device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            c_mg, c_mt = inv_model.mol_enc(c_fp_inv)
            inv_sc = (sg_w * torch.matmul(c_mg.float(), q_sg[qi]) + sm_w * torch.einsum("md,knd->kmn", q_st[qi], c_mt.float()).max(dim=-1).values.mean(dim=-1)).cpu().numpy()

            # Forward SR-MGT v1+v2 on all candidates (chunked by 128)
            p_blend = np.zeros((len(c_smiles), 1000), dtype=np.float32)
            for s in range(0, len(c_smiles), 128):
                e = min(len(c_smiles), s + 128)
                sub_in = tuple(t[s:e] for t in c_srmgt_in)
                p1 = m1(*sub_in).float().cpu().numpy()
                p2 = m2(*sub_in).float().cpu().numpy()
                p1 /= (np.linalg.norm(p1, axis=1, keepdims=True) + 1e-8)
                p2 /= (np.linalg.norm(p2, axis=1, keepdims=True) + 1e-8)
                p_blend[s:e] = 0.55 * p1 + 0.45 * p2

        obs = q_dense[qi]
        raw_arr, ss_arr, log_arr = [], [], []
        for k in range(len(pub_cands)):
            cr, cs, cl = spectral_similarities(p_blend[k], obs, mz_sqrt)
            raw_arr.append(cr); ss_arr.append(cs); log_arr.append(cl)
        raw_arr, ss_arr, log_arr = np.array(raw_arr), np.array(ss_arr), np.array(log_arr)

        # Dual fusion score (same weighting as our validated 3-model Dual)
        dual = (
            1.0 * (inv_sc - inv_sc.mean()) / (inv_sc.std() + 1e-6)
            + 0.5 * (raw_arr - raw_arr.mean()) / (raw_arr.std() + 1e-6)
            + 0.8 * (ss_arr - ss_arr.mean()) / (ss_arr.std() + 1e-6)
            + 0.6 * (log_arr - log_arr.mean()) / (log_arr.std() + 1e-6)
        )
        order = np.argsort(-dual)

        print(f"  [Step 3] Top-8 Blind Identifications (NIST17 + Live PubChem, total {time.time()-t_q:.1f}s):")
        for rk, idx in enumerate(order[:8], 1):
            c = pub_cands[idx]
            cid_s = f"CID:{c['cid']:<9d}" if c["cid"] > 0 else "NIST17       "
            print(
                f"    #{rk}: {cid_s} | {c['title'][:42]:42s} | {c['formula']:10s} | "
                f"Inv={inv_sc[idx]:5.2f} | Raw={raw_arr[idx]:.4f} | SS={ss_arr[idx]:.4f} | Log={log_arr[idx]:.4f}"
            )

    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
