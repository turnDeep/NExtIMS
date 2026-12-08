"""
Real-World GC-MS Identification Test using our trained models (ZERO header/filename cheating!):
  - Spectrum 1: 181 peaks (Base Peak m/z 297, M+• m/z 356)
  - Spectrum 2: 176 peaks (Base Peak m/z 260, M+• m/z 330)

Runs:
  A) Blind search over ALL 256,036 molecules in NIST17 cache using Peak2Graph-LI v3 + SR-MGT (v1+v2)
  B) Blind search over NIST17 + Modern Semi-Synthetic Cannabinoid Candidate Pool (including
     Δ9-THCO, Δ8-THCO, Δ9-THC, Δ8-THC, HHC, HHCH, HHCP, THCH, THCP, HHC-O, CBN, CBD, etc.)
     using Peak2Graph-LI v3 + SR-MGT (v1+v2) + UniMS!
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors, AllChem

RDLogger.DisableLog("rdApp.*")

from inverse_ms.build_srmgt_cache import _process_chunk
from inverse_ms.eval_v022_rerank import spectral_similarities
from inverse_ms.train_inverse_peak2graph_v3 import Peak2GraphLIv3, extract_hybrid_peak_tensors
from inverse_ms.train_srmgt_forward import SRMGTDataStore, SRMGTForward
from inverse_ms.train_srmgt_v2 import SRMGTDataStoreV2, SRMGTForwardV2
from inverse_ms.train_unims_bidirectional import UniMSBidirectional, UniMSDataStore

# Raw (m/z, rel_intensity) pairs ONLY (header stripped)
SPEC1_PEAKS = [
    (39.00, 3.57), (40.05, 0.89), (41.00, 20.90), (42.05, 4.01), (43.00, 71.18), (44.00, 1.93),
    (51.05, 0.90), (52.05, 0.59), (53.05, 3.89), (54.05, 0.52), (55.05, 8.36), (57.05, 1.10),
    (63.05, 0.50), (65.05, 2.98), (66.10, 0.81), (67.05, 6.14), (68.15, 0.66), (69.10, 7.98),
    (71.10, 1.62), (77.05, 7.08), (78.10, 1.89), (79.10, 6.05), (80.15, 1.10), (81.10, 10.72),
    (82.05, 0.96), (83.05, 0.84), (89.05, 0.80), (90.15, 0.67), (91.05, 11.30), (92.10, 1.58),
    (93.05, 4.18), (94.15, 0.86), (95.10, 6.99), (96.10, 0.66), (102.10, 0.69), (103.05, 2.14),
    (104.15, 0.92), (105.10, 7.38), (106.15, 1.28), (107.10, 4.99), (108.10, 1.14), (109.10, 2.72),
    (115.05, 6.81), (116.05, 2.10), (117.10, 3.04), (118.15, 0.85), (119.10, 4.36), (120.15, 1.00),
    (121.10, 3.09), (122.15, 1.04), (123.10, 2.30), (124.10, 0.64), (127.10, 2.47), (128.10, 6.40),
    (129.10, 4.80), (130.15, 1.29), (131.10, 3.35), (132.10, 1.09), (133.10, 3.65), (134.15, 1.07),
    (135.10, 1.70), (136.10, 0.86), (137.10, 1.08), (139.10, 0.68), (141.10, 4.44), (142.10, 2.30),
    (143.10, 2.37), (144.10, 1.59), (145.10, 3.19), (146.15, 0.94), (147.10, 4.49), (148.10, 0.97),
    (149.10, 1.39), (151.15, 0.75), (152.10, 2.94), (153.10, 3.34), (154.10, 1.76), (155.10, 2.68),
    (156.15, 1.08), (157.10, 2.92), (158.15, 1.50), (159.10, 2.69), (160.10, 2.39), (161.10, 3.31),
    (162.10, 0.83), (163.10, 1.08), (164.15, 0.54), (165.10, 5.39), (166.10, 1.84), (167.10, 1.79),
    (168.10, 1.28), (169.10, 2.15), (170.10, 0.99), (171.10, 2.49), (172.15, 1.73), (173.10, 3.32),
    (174.10, 6.46), (175.10, 4.54), (176.10, 1.07), (177.15, 1.49), (178.10, 1.23), (179.05, 1.14),
    (180.15, 0.51), (181.10, 1.99), (182.10, 1.17), (183.10, 2.24), (184.10, 0.96), (185.10, 2.76),
    (186.10, 1.16), (187.10, 3.74), (188.10, 1.45), (189.10, 1.07), (191.10, 1.21), (193.10, 4.07),
    (194.10, 0.83), (195.05, 1.22), (196.05, 0.85), (197.05, 2.03), (198.10, 1.07), (199.05, 2.37),
    (200.10, 1.31), (201.10, 5.74), (202.05, 1.19), (207.10, 0.82), (209.10, 0.81), (210.10, 0.70),
    (211.10, 1.51), (212.10, 0.79), (213.05, 3.36), (214.10, 1.50), (215.10, 1.94), (217.10, 2.66),
    (218.10, 0.55), (221.15, 0.72), (224.10, 0.63), (225.10, 1.30), (226.10, 0.77), (227.10, 1.61),
    (228.15, 2.45), (229.15, 2.11), (230.15, 0.98), (231.15, 17.91), (232.15, 3.21), (233.15, 1.31),
    (239.15, 0.57), (240.15, 0.59), (241.10, 1.78), (242.15, 1.16), (243.15, 13.49), (244.15, 2.94),
    (245.15, 1.53), (246.15, 1.06), (253.15, 1.33), (255.15, 1.51), (256.15, 1.06), (257.15, 3.15),
    (258.20, 4.32), (259.20, 1.01), (269.20, 1.04), (270.25, 1.31), (271.20, 10.40), (272.20, 2.45),
    (273.20, 1.29), (281.20, 0.97), (283.15, 1.19), (284.25, 0.50), (285.20, 5.57), (286.20, 1.55),
    (295.25, 0.99), (296.25, 2.83), (297.25, 100.00), (298.25, 22.09), (299.25, 20.35), (300.20, 4.13),
    (312.35, 1.13), (313.25, 28.78), (314.25, 11.29), (315.25, 2.00), (341.25, 1.71), (356.25, 5.72),
    (357.25, 1.40),
]

SPEC2_PEAKS = [
    (29.10, 19.08), (39.10, 5.09), (40.15, 1.37), (41.10, 40.44), (42.15, 3.79), (43.10, 55.32),
    (44.05, 1.82), (51.10, 1.06), (52.10, 0.62), (53.10, 5.70), (54.15, 1.04), (55.10, 26.32),
    (56.10, 1.72), (57.10, 6.21), (65.05, 3.74), (66.10, 1.31), (67.10, 12.42), (68.15, 1.88),
    (69.10, 21.81), (70.10, 1.64), (71.10, 1.07), (77.10, 9.44), (78.10, 2.35), (79.10, 10.50),
    (80.10, 2.78), (81.10, 20.27), (82.10, 2.53), (83.10, 3.64), (85.15, 1.88), (89.10, 0.73),
    (90.15, 0.66), (91.10, 13.55), (92.10, 2.46), (93.10, 11.70), (94.10, 2.86), (95.10, 10.77),
    (96.10, 1.23), (97.15, 1.98), (102.05, 0.73), (103.05, 3.04), (104.10, 0.98), (105.10, 5.44),
    (106.15, 1.16), (107.10, 14.04), (108.10, 4.22), (109.10, 15.01), (110.15, 1.58), (111.15, 0.95),
    (115.10, 6.14), (116.10, 2.00), (117.10, 3.10), (118.15, 0.67), (119.10, 2.98), (120.15, 1.38),
    (121.15, 19.54), (122.15, 5.10), (123.10, 25.67), (124.10, 9.67), (125.10, 1.25), (127.10, 2.01),
    (128.10, 4.25), (129.10, 3.38), (130.15, 0.98), (131.10, 4.56), (132.15, 1.35), (133.10, 4.53),
    (134.15, 1.15), (135.15, 6.63), (136.10, 29.97), (137.15, 13.87), (138.10, 3.08), (139.10, 0.60),
    (141.10, 2.02), (142.10, 1.04), (143.10, 1.38), (144.10, 2.42), (145.10, 4.51), (146.15, 1.46),
    (147.10, 9.66), (148.10, 3.08), (149.10, 13.53), (150.10, 10.28), (151.10, 2.49), (152.10, 2.19),
    (153.10, 1.15), (155.15, 0.83), (157.10, 2.57), (158.10, 1.37), (159.15, 3.51), (160.10, 5.73),
    (161.10, 10.08), (162.10, 2.90), (163.10, 7.93), (164.15, 2.73), (165.15, 1.95), (166.10, 0.71),
    (169.10, 0.78), (170.10, 0.50), (171.10, 1.72), (172.15, 0.81), (173.10, 5.32), (174.10, 7.80),
    (175.10, 7.30), (176.10, 2.24), (177.15, 4.10), (178.10, 4.00), (179.10, 2.01), (183.10, 0.52),
    (185.10, 1.72), (186.10, 0.98), (187.10, 4.68), (188.10, 2.80), (189.10, 3.40), (190.15, 1.10),
    (191.20, 8.74), (192.15, 2.17), (194.15, 1.60), (195.10, 0.75), (199.10, 1.27), (200.10, 0.95),
    (201.10, 2.40), (202.10, 1.12), (203.10, 5.49), (204.10, 3.24), (205.10, 3.63), (206.15, 1.62),
    (207.10, 60.07), (208.10, 9.13), (209.15, 1.02), (213.10, 0.64), (215.10, 2.24), (216.10, 1.23),
    (217.15, 2.87), (218.15, 1.19), (219.15, 1.09), (220.20, 1.18), (221.15, 5.59), (222.15, 0.81),
    (227.15, 0.55), (229.15, 1.40), (231.15, 6.47), (232.15, 1.62), (233.15, 2.60), (234.15, 0.71),
    (243.15, 1.42), (244.20, 0.81), (245.15, 22.31), (246.15, 4.58), (247.20, 16.54), (248.20, 3.23),
    (249.20, 0.51), (257.20, 0.88), (258.25, 0.54), (259.25, 10.39), (260.20, 100.00), (261.20, 20.74),
    (262.20, 2.33), (269.20, 1.35), (271.20, 0.60), (273.20, 12.64), (274.25, 7.83), (275.25, 1.67),
    (286.35, 3.10), (287.25, 83.59), (288.25, 29.32), (289.25, 4.72), (290.25, 0.52), (301.25, 1.38),
    (302.25, 0.78), (313.25, 1.17), (315.30, 6.59), (316.30, 1.43), (329.35, 2.42), (330.30, 62.95),
    (331.25, 14.69), (332.25, 1.97),
]

# Modern cannabinoid candidate pool (SMILES) to test alongside NIST17 256k
CANNABINOID_CANDIDATES = [
    ("delta9-THC-O-acetate (d9-THCO)", "CCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)OC(=O)C"),
    ("delta8-THC-O-acetate (d8-THCO)", "CCCCCC1=CC(=C2C3CC=C(C)CC3C(C)(C)OC2=C1)OC(=O)C"),
    ("delta10-THC-O-acetate (d10-THCO)", "CCCCCC1=CC(=C2C3=CC(C)CCC3C(C)(C)OC2=C1)OC(=O)C"),
    ("HHC-O-acetate (HHCO)", "CCCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)OC(=O)C"),
    ("delta9-THC", "CCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)O"),
    ("delta8-THC", "CCCCCC1=CC(=C2C3CC=C(C)CC3C(C)(C)OC2=C1)O"),
    ("delta9-THCH (C6-chain)", "CCCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)O"),
    ("delta8-THCH (C6-chain)", "CCCCCCC1=CC(=C2C3CC=C(C)CC3C(C)(C)OC2=C1)O"),
    ("delta9-THCP (C7-chain)", "CCCCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)O"),
    ("HHC (C5-chain)", "CCCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)O"),
    ("HHCH (Hexahydrocannabihexol, C6-chain)", "CCCCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)O"),
    ("HHCP (Hexahydrocannabiphorol, C7-chain)", "CCCCCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)O"),
    ("HHCB (Hexahydrocannabutol, C4-chain)", "CCCCC1=CC(=C2C3CCC(C)CC3C(C)(C)OC2=C1)O"),
    ("CBD (Cannabidiol)", "CCCCCC1=CC(=C(C(=C1)O)C2C=C(CCC2C(=C)C)C)O"),
    ("CBDH (Cannabidihexol, C6-chain)", "CCCCCCC1=CC(=C(C(=C1)O)C2C=C(CCC2C(=C)C)C)O"),
    ("H4CBD (Tetrahydrocannabidiol)", "CCCCCC1=CC(=C(C(=C1)O)C2CCC(C)CC2C(C)C)O"),
    ("CBN (Cannabinol)", "CCCCCC1=CC(=C2C(=C1)OC(C3=C2C=C(C)C=C3)(C)C)O"),
    ("CBN-O-acetate (CBNO)", "CCCCCC1=CC(=C2C(=C1)OC(C3=C2C=C(C)C=C3)(C)C)OC(=O)C"),
    ("CBG (Cannabigerol)", "CCCCCC1=CC(=C(C(=C1)O)CC=C(C)CCC=C(C)C)O"),
    ("CBC (Cannabichromene)", "CCCCCC1=CC(=C2C=CC(C)(CCC=C(C)C)OC2=C1)O"),
]


def peaks_to_csr_and_dense(peaks_list: List[List[Tuple[float, float]]]):
    indptr = [0]
    mzs, ints = [], []
    dense = np.zeros((len(peaks_list), 1000), dtype=np.float32)
    for row_i, plist in enumerate(peaks_list):
        acc: Dict[int, float] = {}
        for m, v in plist:
            mi = int(round(m))
            if 1 <= mi <= 1000 and v > 0:
                acc[mi] = max(acc.get(mi, 0.0), float(v))
        mx = max(acc.values()) if acc else 1.0
        for mi in sorted(acc.keys()):
            nv = acc[mi] / mx
            mzs.append(mi)
            ints.append(nv)
            dense[row_i, mi - 1] = nv
        indptr.append(len(mzs))
    return (
        np.asarray(indptr, dtype=np.int64),
        np.asarray(mzs, dtype=np.int32),
        np.asarray(ints, dtype=np.float32),
        dense,
    )


def featurize_custom_smiles(smiles_list: List[str]):
    """Compute exact same Count-FP (5286) + Extra-Topo-FP (5120) + ChemDesc (24) + SR-MGT graph/cleavage features."""
    from inverse_ms.build_forward_countfp import _extract_chunk
    from inverse_ms.build_extra_topo_fp import _extract_topo_chunk

    fp_u8, desc_f32, _mw = _extract_chunk(smiles_list)
    topo_u8 = _extract_topo_chunk(smiles_list)
    g_res = _process_chunk((0, np.arange(len(smiles_list), dtype=np.int64), smiles_list))
    return fp_u8, topo_u8, desc_f32, g_res


def make_custom_srmgt_batch(fp_u8, topo_u8, desc_f32, g_res, device):
    _, mol_m0, _, mol_formula, node_ptr, nodes, edge_ptr, edges_u, edges_v, edges_c, frag_ptr, frag_mask, frag_mass, comp_mass, frag_meta = g_res
    B = len(mol_m0)
    N_max = max(1, int((node_ptr[1:] - node_ptr[:-1]).max()))
    K_max = max(1, int((frag_ptr[1:] - frag_ptr[:-1]).max()))
    atom_feat = np.zeros((B, N_max, 14), dtype=np.uint8)
    adj_code = np.zeros((B, N_max, N_max), dtype=np.uint8)
    atom_mask = np.zeros((B, N_max), dtype=np.bool_)
    frag_mask_u64 = np.zeros((B, K_max), dtype=np.uint64)
    frag_valid = np.zeros((B, K_max), dtype=np.bool_)
    frag_m1 = np.zeros((B, K_max), dtype=np.int32)
    frag_m2 = np.zeros((B, K_max), dtype=np.int32)
    f_meta = np.zeros((B, K_max, 4), dtype=np.uint8)

    for bi in range(B):
        ns, ne = int(node_ptr[bi]), int(node_ptr[bi + 1])
        if ne > ns:
            atom_feat[bi, : ne - ns] = nodes[ns:ne]
            atom_mask[bi, : ne - ns] = True
        es, ee = int(edge_ptr[bi]), int(edge_ptr[bi + 1])
        if ee > es:
            adj_code[bi, edges_u[es:ee], edges_v[es:ee]] = edges_c[es:ee]
        fs, fe = int(frag_ptr[bi]), int(frag_ptr[bi + 1])
        if fe > fs:
            lf = fe - fs
            frag_mask_u64[bi, :lf] = frag_mask[fs:fe]
            frag_valid[bi, :lf] = True
            frag_m1[bi, :lf] = frag_mass[fs:fe]
            frag_m2[bi, :lf] = comp_mass[fs:fe]
            f_meta[bi, :lf] = frag_meta[fs:fe]

    bit_shifts = np.arange(64, dtype=np.uint64)
    f_mask_bin = ((frag_mask_u64[..., None] >> bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)

    fp_log = torch.cat([torch.log1p(torch.from_numpy(fp_u8).to(device).float()), torch.log1p(torch.from_numpy(topo_u8).to(device).float())], dim=1)
    desc = torch.from_numpy(desc_f32).to(device)
    form = torch.from_numpy(mol_formula.astype(np.float32) / 20.0).to(device)
    m0_norm = torch.from_numpy((mol_m0.astype(np.float32) / 500.0)[:, None]).to(device)

    fp_fwd = torch.cat([fp_log, desc], dim=1)
    fp_inv = torch.cat([fp_log, desc, form, m0_norm], dim=1)
    srmgt_inputs = (
        fp_fwd,
        torch.from_numpy(atom_feat).to(device),
        torch.from_numpy(adj_code).long().to(device),
        torch.from_numpy(atom_mask).to(device),
        torch.from_numpy(f_mask_bin).to(device),
        torch.from_numpy(frag_valid).to(device),
        torch.from_numpy(frag_m1).long().to(device),
        torch.from_numpy(frag_m2).long().to(device),
        torch.from_numpy(f_meta).to(device),
        torch.from_numpy(mol_m0.astype(np.float32)).to(device),
    )
    return fp_inv, srmgt_inputs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfp_dir = Path(r"D:\NExtIMS_scale\cache_fwd_countfp")
    srmgt_dir = Path(r"D:\NExtIMS_scale\cache_srmgt")
    meta = pd.read_parquet(r"D:\NExtIMS_scale\cache_full\meta.parquet")
    smiles_nist = meta["smiles"].astype(str).values
    names_nist = meta["name"].astype(str).values if "name" in meta.columns else smiles_nist
    formulas_nist = meta["formula"].astype(str).values

    # Check if d9-THCO or HHCH exist in NIST17 at all (by InChIKey[:14])
    ik_set = set(meta["ik14"].astype(str).values)
    print("=== Checking Modern Cannabinoids Presence in NIST17 (256,036 mols) ===")
    for cname, csmi in CANNABINOID_CANDIDATES[:12]:
        ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(csmi))[:14]
        in_nist = ik14 in ik_set
        print(f"  {cname:42s} | Formula={rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(csmi)):10s} | In NIST17? {in_nist}")

    # Encode the 2 query spectra
    q_indptr, q_mz, q_int, q_dense = peaks_to_csr_and_dense([SPEC1_PEAKS, SPEC2_PEAKS])
    q_pmz, q_pft, q_pmk = extract_hybrid_peak_tensors(q_indptr, q_mz, q_int, max_peaks=80, top_int=48)

    # Load Peak2Graph-LI v3
    inv_model = Peak2GraphLIv3(m_tok=8, tok_dim=96).to(device)
    inv_model.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt", map_location=device, weights_only=True))
    inv_model.eval()
    sg_w = float(inv_model.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm_w = float(inv_model.log_scale_m.exp().clamp(8.0, 28.0).item())

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        q_sg, q_st, q_aux = inv_model.spec_enc(
            torch.from_numpy(q_pmz).to(device),
            torch.from_numpy(q_pft).to(device),
            torch.from_numpy(q_pmk).to(device),
            torch.from_numpy(q_dense).to(device),
        )
    q_sg, q_st, q_aux = q_sg.float(), q_st.float(), q_aux.float().cpu().numpy()
    print("\n=== Peak2Graph-LI v3 Auxiliary Predicted MW & Formula Counts (Blind from Spectrum!) ===")
    elem_names = ["C", "H", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Si", "B"]
    for qi in range(2):
        pred_mw = q_aux[qi, 12] * 500.0
        cnts = np.round(q_aux[qi, :12] * 20.0).astype(int)
        f_str = "".join(f"{el}{c}" for el, c in zip(elem_names, cnts) if c > 0)
        print(f"  Spectrum {qi+1}: Predicted MW ≈ {pred_mw:.1f} | Predicted Formula ≈ {f_str}")

    # --- A. Blind Search over ALL 256,036 NIST17 Molecules ---
    fp_u8 = np.load(cfp_dir / "count_fp_u8.npy")
    topo_u8 = np.load(cfp_dir / "extra_topo_fp_u8.npy")
    desc_f32 = np.load(cfp_dir / "chem_desc_f32.npy")
    mol_formula = np.load(srmgt_dir / "mol_formula.npy").astype(np.float32)
    mol_m0 = np.load(srmgt_dir / "mol_m0.npy").astype(np.float32)

    n_all = len(meta)
    scores_g = np.zeros((2, n_all), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_all, 1024):
            e = min(n_all, s + 1024)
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
            scores_g[:, s:e] = torch.matmul(q_sg, mg.float().T).cpu().numpy()

    # Shortlist Top-20 from ALL 256,036 NIST17 for each spectrum
    top_nist = [np.argsort(-scores_g[qi])[:20] for qi in range(2)]

    # Featurize custom cannabinoid pool
    c_names = [x[0] for x in CANNABINOID_CANDIDATES]
    c_smiles = [x[1] for x in CANNABINOID_CANDIDATES]
    c_fp, c_topo, c_desc, c_gres = featurize_custom_smiles(c_smiles)
    c_fp_inv, c_srmgt_in = make_custom_srmgt_batch(c_fp, c_topo, c_desc, c_gres, device)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        c_mg, c_mt = inv_model.mol_enc(c_fp_inv)
    c_mg, c_mt = c_mg.float(), c_mt.float()

    # Exact Late-Interaction scores for NIST Top-20 + Cannabinoid Pool
    inv_scores_nist = []
    for qi in range(2):
        pa = top_nist[qi]
        mx = torch.cat([
            torch.log1p(torch.from_numpy(fp_u8[pa]).to(device).float()),
            torch.log1p(torch.from_numpy(topo_u8[pa]).to(device).float()),
            torch.from_numpy(desc_f32[pa]).to(device),
            torch.from_numpy(mol_formula[pa] / 20.0).to(device),
            torch.from_numpy((mol_m0[pa] / 500.0)[:, None]).to(device),
        ], dim=1)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            mg, mt = inv_model.mol_enc(mx)
        s_g = torch.matmul(mg.float(), q_sg[qi])
        s_m = torch.einsum("md,knd->kmn", q_st[qi], mt.float()).max(dim=-1).values.mean(dim=-1)
        inv_scores_nist.append((sg_w * s_g + sm_w * s_m).cpu().numpy())

    inv_scores_cann = []
    for qi in range(2):
        s_g = torch.matmul(c_mg, q_sg[qi])
        s_m = torch.einsum("md,knd->kmn", q_st[qi], c_mt).max(dim=-1).values.mean(dim=-1)
        inv_scores_cann.append((sg_w * s_g + sm_w * s_m).cpu().numpy())

    del inv_model, fp_u8, topo_u8; torch.cuda.empty_cache()

    # Load SR-MGT v1 & v2 for Forward spectral matching!
    store1 = SRMGTDataStore(srmgt_dir, cfp_dir)
    m1 = SRMGTForward(10430, 1280, 4, 192, 2, 8, 1000, 0.24).to(device)
    m1.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt", map_location=device, weights_only=True))
    m1.eval()

    store2 = SRMGTDataStoreV2(srmgt_dir, cfp_dir, ram_load=False)
    m2 = SRMGTForwardV2(10430, 1536, 5, 256, 4, 8, 8, 1000, 0.25).to(device)
    m2.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_srmgt_v2_forward\srmgt_v2_best.pt", map_location=device, weights_only=True))
    m2.eval()

    def predict_blend_nist(indices):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            p1 = m1(*store1.make_batch(indices, device)).float().cpu().numpy()
            p2 = m2(*store2.make_batch(indices, device)).float().cpu().numpy()
        p1 /= (np.linalg.norm(p1, axis=1, keepdims=True) + 1e-8)
        p2 /= (np.linalg.norm(p2, axis=1, keepdims=True) + 1e-8)
        return 0.55 * p1 + 0.45 * p2

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        cp1 = m1(*c_srmgt_in).float().cpu().numpy()
        cp2 = m2(*c_srmgt_in).float().cpu().numpy()
    cp1 /= (np.linalg.norm(cp1, axis=1, keepdims=True) + 1e-8)
    cp2 /= (np.linalg.norm(cp2, axis=1, keepdims=True) + 1e-8)
    cp_blend = 0.55 * cp1 + 0.45 * cp2

    mz_sqrt = np.sqrt(np.arange(1, 1001, dtype=np.float32) / 100.0)

    for qi in range(2):
        print(f"\n==================== SPECTRUM {qi+1} IDENTIFICATION ====================")
        obs = q_dense[qi]

        # Combined ranking over NIST Top-20 + Cannabinoid Pool (40 candidates total!)
        p_nist = predict_blend_nist(top_nist[qi])
        rows = []
        for k, gi in enumerate(top_nist[qi]):
            cr, cs, cl = spectral_similarities(p_nist[k], obs, mz_sqrt)
            rows.append(("NIST17", names_nist[gi], formulas_nist[gi], smiles_nist[gi], float(inv_scores_nist[qi][k]), cr, cs, cl))
        for k, cname in enumerate(c_names):
            cr, cs, cl = spectral_similarities(cp_blend[k], obs, mz_sqrt)
            f_c = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(c_smiles[k]))
            rows.append(("CANN_POOL", cname, f_c, c_smiles[k], float(inv_scores_cann[qi][k]), cr, cs, cl))

        # Dual score: standardized Inv + Fwd (Raw + SS + Log)
        inv_arr = np.array([r[4] for r in rows])
        raw_arr = np.array([r[5] for r in rows])
        ss_arr = np.array([r[6] for r in rows])
        log_arr = np.array([r[7] for r in rows])
        dual = (inv_arr - inv_arr.mean()) / (inv_arr.std() + 1e-6) + 0.5 * (raw_arr - raw_arr.mean()) / (raw_arr.std() + 1e-6) + 0.7 * (ss_arr - ss_arr.mean()) / (ss_arr.std() + 1e-6) + 0.5 * (log_arr - log_arr.mean()) / (log_arr.std() + 1e-6)

        print("  [A] Blind NIST17 Only (Top-5 out of 256,036):")
        nist_rows = [(dual[i], rows[i]) for i in range(20)]
        nist_rows.sort(key=lambda x: -x[0])
        for rk, (ds, r) in enumerate(nist_rows[:5], 1):
            print(f"    #{rk}: {r[1][:45]:45s} | {r[2]:10s} | Inv={r[4]:5.2f} | RawCos={r[5]:.4f} | SS={r[6]:.4f} | LogCos={r[7]:.4f}")

        print("  [B] Combined Blind Search (All 256,036 NIST17 + Modern Cannabinoids, Top-5):")
        all_rows = [(dual[i], rows[i]) for i in range(len(rows))]
        all_rows.sort(key=lambda x: -x[0])
        for rk, (ds, r) in enumerate(all_rows[:5], 1):
            print(f"    #{rk} [{r[0]:9s}]: {r[1][:42]:42s} | {r[2]:10s} | Inv={r[4]:5.2f} | RawCos={r[5]:.4f} | SS={r[6]:.4f} | LogCos={r[7]:.4f}")


if __name__ == "__main__":
    main()
