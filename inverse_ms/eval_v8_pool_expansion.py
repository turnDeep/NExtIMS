"""
Experiment 2: Formula-Preserving Pool Expansion + Aligned Peak2Graph-LI v3 Pre-Screening + v3.3 Triple Reranking
  1. For every query in fit (200), gate (150), test (400), and real (2):
     - Select Top-3 parents by pure Triple (v1+v2+v3) forward score (0% label access)
     - Generate formula-preserving 1-step bond/atom rearrangements (exchange, atom_swap, relocate)
  2. Fast aligned Peak2Graph-LI v3 pre-screening (FP-only featurization -> Peak2Graph mol_enc):
     - Ranks all ~550 expanded neighbors per query against S_obs
     - Measures exact Pool Recall before expansion, raw expanded, and after Peak2Graph Top-8/12/16/24
  3. Runs SR-MGT v1, v2, v3 + aligned bias-corrected Peak2Graph-LI v3 on surviving Top-24 expanded candidates
  4. Evaluates strictly 0%-test-leak v3.3 Triple (fit -> gate -> test) for K_exp in (0, 8, 12, 16, 24)
"""

import argparse
import itertools
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors as rdmd
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

import torch
import rank_v31
import eval_v33_bias_corrected_scorer as v33
from train_inverse_peak2graph_v3 import Peak2GraphLIv3
from train_rag_mol_editor import _featurize_mol_dual
from train_srmgt_forward import SRMGTForward
from train_srmgt_v2 import SRMGTForwardV2
from train_srmgt_v3 import SRMGTForwardV3

_SINGLE = Chem.BondType.SINGLE
_ELEMENTS_13 = [6, 1, 7, 8, 9, 15, 16, 17, 35, 53, 14, 5, 0]
_MONO_MASS = {1: 1, 5: 11, 6: 12, 7: 14, 8: 16, 9: 19, 14: 28, 15: 31, 16: 32, 17: 35, 35: 79, 53: 127}

# Worker-local globals
_W_TAUT = None
_W_GENS = None


def _init_worker():
    global _W_TAUT, _W_GENS
    RDLogger.DisableLog("rdApp.*")
    t = rdMolStandardize.TautomerEnumerator()
    t.SetMaxTautomers(32)
    t.SetMaxTransforms(32)
    _W_TAUT = t
    _W_GENS = (
        rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024),
        rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
        rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024),
        rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=1024, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        ),
        rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048),
        rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=2048),
        rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=1024),
    )


def _norm_smi(s: str):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        c = _W_TAUT.Canonicalize(m)
        if c is None:
            c = m
        return (Chem.MolToSmiles(c, isomericSmiles=False), Chem.MolToInchiKey(c)[:14], rdmd.CalcMolFormula(c))
    except Exception:
        return None


def _edits(m):
    bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in m.GetBonds()
        if b.GetBondType() == _SINGLE
    ]
    for (a, b), (c, d) in itertools.combinations(bonds, 2):
        if len({a, b, c, d}) != 4:
            continue
        for u, v in ((c, d), (d, c)):
            if m.GetBondBetweenAtoms(a, u) or m.GetBondBetweenAtoms(b, v):
                continue
            rw = Chem.RWMol(m)
            rw.RemoveBond(a, b)
            rw.RemoveBond(c, d)
            rw.AddBond(a, u, _SINGLE)
            rw.AddBond(b, v, _SINGLE)
            yield "exchange", rw
    atoms = list(m.GetAtoms())
    for i, j in itertools.combinations(range(len(atoms)), 2):
        a, b = atoms[i], atoms[j]
        if a.GetAtomicNum() == b.GetAtomicNum() or a.GetFormalCharge() or b.GetFormalCharge():
            continue
        if a.GetAtomicNum() not in (6, 7, 8, 16) or b.GetAtomicNum() not in (6, 7, 8, 16):
            continue
        if a.GetIsAromatic() != b.GetIsAromatic():
            continue
        rw = Chem.RWMol(m)
        rw.GetAtomWithIdx(i).SetAtomicNum(b.GetAtomicNum())
        rw.GetAtomWithIdx(j).SetAtomicNum(a.GetAtomicNum())
        yield "atom_swap", rw
    for a, b in bonds:
        for u, v in ((a, b), (b, a)):
            if m.GetBondBetweenAtoms(a, b).IsInRing() and not atoms[v].GetIsAromatic():
                if atoms[v].GetDegree() < 2:
                    continue
            for w, t in enumerate(atoms):
                if w in (u, v) or t.GetTotalNumHs() < 1 or m.GetBondBetweenAtoms(u, w):
                    continue
                if t.GetAtomicNum() not in (6, 7, 8, 16):
                    continue
                rw = Chem.RWMol(m)
                rw.RemoveBond(u, v)
                rw.AddBond(u, w, _SINGLE)
                yield "relocate", rw


def _search_query(job):
    parents, ids, smiles = job
    known = set(ids)
    seen = set(smiles)
    out = []
    for k, p in enumerate(parents):
        m = Chem.MolFromSmiles(p)
        if m is None or m.GetNumAtoms() > 64:
            continue
        f0 = rdmd.CalcMolFormula(m)
        ar0 = rdmd.CalcNumAromaticRings(m)
        for op, rw in _edits(m):
            try:
                if len(Chem.GetMolFrags(rw)) != 1:
                    continue
                if Chem.SanitizeMol(rw, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                    continue
                if rdmd.CalcNumAromaticRings(rw) < ar0 or rdmd.CalcMolFormula(rw) != f0:
                    continue
                if any(a.GetNumRadicalElectrons() for a in rw.GetAtoms()):
                    continue
                s = Chem.MolToSmiles(rw, isomericSmiles=False)
            except Exception:
                continue
            if s in seen:
                continue
            seen.add(s)
            norm = _norm_smi(s)
            if norm is None:
                continue
            s2, ik, form = norm
            if not ik or ik in known:
                continue
            known.add(ik)
            out.append((s2, ik, form, k + 1, op))
    return out


def _featurize_p2g_chunk(smiles_chunk: List[str]):
    """Fast FP-only featurization byte-for-byte identical to _featurize_mol_dual's Peak2Graph inputs."""
    g_e2, g_e4, g_e6, g_f4, g_ap, g_rdk, g_tt = _W_GENS
    out_smis = []
    out_vecs = []
    for smi in smiles_chunk:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 64:
            continue
        c1 = np.minimum(g_e2.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
        c2 = np.minimum(g_e4.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
        c3 = np.minimum(g_e6.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
        c4 = np.minimum(g_f4.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8)
        mac = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)[1:167]
        fp1 = np.concatenate([c1, c2, c3, c4, mac])
        fp2 = np.concatenate([
            np.minimum(g_ap.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8),
            np.minimum(g_rdk.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8),
            np.minimum(g_tt.GetCountFingerprintAsNumPy(mol), 255).astype(np.uint8),
        ])
        ecnt = {z: 0 for z in _ELEMENTS_13}
        n_h = 0
        m0 = 0
        for a in mol.GetAtoms():
            z = a.GetAtomicNum()
            th = min(a.GetTotalNumHs(), 4)
            ecnt[z if z in ecnt else 0] += 1
            n_h += a.GetTotalNumHs()
            m0 += _MONO_MASS.get(z, int(round(a.GetMass()))) + th
        ecnt[1] = n_h
        emw = Descriptors.ExactMolWt(mol)
        desc = np.array([
            emw / 500.0, mol.GetNumHeavyAtoms() / 40.0, rdmd.CalcNumRings(mol) / 6.0,
            rdmd.CalcNumAromaticRings(mol) / 4.0, rdmd.CalcNumRotatableBonds(mol) / 15.0,
            rdmd.CalcFractionCSP3(mol), rdmd.CalcTPSA(mol) / 150.0,
            Descriptors.MolLogP(mol) / 6.0, rdmd.CalcNumHBD(mol) / 5.0,
            rdmd.CalcNumHBA(mol) / 10.0,
            (2 * ecnt[6] + 2 + ecnt[7] - ecnt[1] - ecnt[9] - ecnt[17] - ecnt[35] - ecnt[53]) / 20.0,
        ] + [ecnt[z] / 20.0 for z in _ELEMENTS_13], dtype=np.float32)
        form12 = np.array(
            [ecnt[6], ecnt[1], ecnt[7], ecnt[8], ecnt[9], ecnt[15], ecnt[16], ecnt[17], ecnt[35], ecnt[53], ecnt[14], ecnt[5]],
            dtype=np.float32,
        ) / 20.0
        vec = np.concatenate([
            np.log1p(fp1.astype(np.float32)),
            np.log1p(fp2.astype(np.float32)),
            desc,
            form12,
            np.array([m0 / 500.0], dtype=np.float32),
        ]).astype(np.float16)
        out_smis.append(smi)
        out_vecs.append(vec)
    return out_smis, (np.stack(out_vecs) if out_vecs else np.zeros((0, 10443), dtype=np.float16))


@torch.no_grad()
def predict_srmgt_all3(
    smiles_list: List[str],
    v1_ckpt: str,
    v2_ckpt: str,
    v3_ckpt: str,
    device: torch.device,
    amp_dtype,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Run SR-MGT v1, v2, v3 on a list of unique SMILES (normalized to max=1)."""
    feats = []
    valid_smis = []
    for s in smiles_list:
        f = _featurize_mol_dual(s)
        if f is not None:
            valid_smis.append(s)
            feats.append(f)

    n = len(valid_smis)
    if n == 0:
        return {}

    preds = [np.zeros((n, 1000), dtype=np.float32) for _ in range(3)]
    bit_shifts = np.arange(64, dtype=np.uint64)

    models_spec = [
        (0, SRMGTForward(10430, 1280, 4, 192, 2, 8, 1000, 0.24), v1_ckpt, 96),
        (1, SRMGTForwardV2(10430, 1536, 5, 256, 4, 8, 8, 1000, 0.25), v2_ckpt, 64),
        (2, SRMGTForwardV3(), v3_ckpt, 96),
    ]

    for mi, model, ckpt_path, bs in models_spec:
        model = model.to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()
        for st in range(0, n, bs):
            chunk = feats[st : st + bs]
            B = len(chunk)
            N_max = max(f[4].shape[0] for f in chunk)
            K_max = max(1, max(len(f[6]) for f in chunk))

            fp1 = np.vstack([f[0] for f in chunk])
            fp2 = np.vstack([f[1] for f in chunk])
            desc = np.vstack([f[2] for f in chunk])
            fp_x = np.hstack([np.log1p(fp1.astype(np.float32)), np.log1p(fp2.astype(np.float32)), desc.astype(np.float32)])

            af = np.zeros((B, N_max, 14), dtype=np.uint8)
            ac = np.zeros((B, N_max, N_max), dtype=np.uint8)
            am = np.zeros((B, N_max), dtype=np.bool_)
            fm_u64 = np.zeros((B, K_max), dtype=np.uint64)
            fv = np.zeros((B, K_max), dtype=np.bool_)
            m1 = np.zeros((B, K_max), dtype=np.int32)
            m2 = np.zeros((B, K_max), dtype=np.int32)
            fmeta = np.zeros((B, K_max, 4), dtype=np.int32)
            m0 = np.array([f[10] for f in chunk], dtype=np.int32)

            for bi, f in enumerate(chunk):
                ln = f[4].shape[0]
                af[bi, :ln] = f[4]
                ac[bi, :ln, :ln] = f[5]
                am[bi, :ln] = True
                lf = len(f[6])
                if lf > 0:
                    fm_u64[bi, :lf] = f[6]
                    fv[bi, :lf] = True
                    m1[bi, :lf] = f[7]
                    m2[bi, :lf] = f[8]
                    fmeta[bi, :lf] = f[9]

            f_bin = ((fm_u64[..., None] >> bit_shifts[:N_max]) & np.uint64(1)).astype(np.float32)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    torch.from_numpy(fp_x).to(device),
                    torch.from_numpy(af).to(device),
                    torch.from_numpy(ac).long().to(device),
                    torch.from_numpy(am).to(device),
                    torch.from_numpy(f_bin).to(device),
                    torch.from_numpy(fv).to(device),
                    torch.from_numpy(m1).long().to(device),
                    torch.from_numpy(m2).long().to(device),
                    torch.from_numpy(fmeta).long().to(device),
                    torch.from_numpy(m0).long().to(device),
                )
            p = out.float().cpu().numpy()
            mx = np.maximum(p.max(axis=1, keepdims=True), 1e-8)
            preds[mi][st : st + B] = p / mx
        del model
        torch.cuda.empty_cache()

    return {s: (preds[0][i], preds[1][i], preds[2][i]) for i, s in enumerate(valid_smis)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pools-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_pools_cache_with_srmgt_v3.pkl")
    parser.add_argument("--p2g-cache", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\v33_aligned_p2g_cache.pkl")
    parser.add_argument("--p2g-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_peak2graph_inverse_v3\peak2graph_li_v3_best.pt")
    parser.add_argument("--v1-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt")
    parser.add_argument("--v2-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v2\srmgt_v2_best.pt")
    parser.add_argument("--v3-ckpt", type=str, default=r"D:\NExtIMS_scale\exp_srmgt_v3\srmgt_v3_best.pt")
    parser.add_argument("--parents", type=int, default=3)
    parser.add_argument("--max-k-exp", type=int, default=24)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default=r"D:\NExtIMS_scale\exp_pool_expansion")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"=== [Exp 2: Pool Expansion + Aligned Peak2Graph-LI v3 + v3.3 Triple] ({device}) ===", flush=True)

    with open(args.pools_cache, "rb") as f:
        cache = pickle.load(f)
    with open(args.p2g_cache, "rb") as f:
        p2g_only = pickle.load(f)
    for sk in ("fit_records", "gate_records", "test_records", "real_records"):
        for r, pr in zip(cache[sk], p2g_only[sk]):
            r.update(pr)

    # 1. Generate formula-preserving 1-step neighbors from Triple Top-3 parents (0% label access)
    t1 = time.time()
    splits = ("fit_records", "gate_records", "test_records", "real_records")
    all_jobs = []
    job_map = []
    for sk in splits:
        for qi, r in enumerate(cache[sk]):
            w_v = np.array([0.35, 0.35, 0.30])
            sc = (
                rank_v31.views(r["obs"], r["p1"]) @ w_v
                + rank_v31.views(r["obs"], r["p2"]) @ w_v
                + rank_v31.views(r["obs"], r["p3"]) @ w_v
            ) / 3.0
            top = np.argsort(-sc, kind="stable")[: args.parents]
            all_jobs.append(([r["smiles"][int(i)] for i in top], r["ids"], r["smiles"]))
            job_map.append((sk, qi))

    raw_cache_path = out_dir / "raw_expanded_752.pkl"
    if raw_cache_path.exists():
        with open(raw_cache_path, "rb") as f:
            raw_expanded = pickle.load(f)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            raw_expanded = list(ex.map(_search_query, all_jobs, chunksize=4))
        with open(raw_cache_path, "wb") as f:
            pickle.dump(raw_expanded, f)

    exp_by_split: Dict[str, List[list]] = {sk: [] for sk in splits}
    for (sk, qi), out in zip(job_map, raw_expanded):
        exp_by_split[sk].append(out)

    # Raw recall metrics on test_records
    te_before = sum(1 for r in cache["test_records"] if r["truth_ik"] and r["truth_ik"] in r["ids"])
    te_raw_gain = 0
    te_total_new = 0
    for r, ex_list in zip(cache["test_records"], exp_by_split["test_records"]):
        te_total_new += len(ex_list)
        if r["truth_ik"] and r["truth_ik"] not in r["ids"]:
            if any(item[1] == r["truth_ik"] for item in ex_list):
                te_raw_gain += 1
    print(
        f"  Generated {sum(len(x) for x in raw_expanded):,} expanded candidates across 752 queries in {time.time()-t1:.1f}s "
        f"| Test400 Raw Recall: {te_before}/400 ({te_before/4:.2f}%) -> {te_before+te_raw_gain}/400 ({(te_before+te_raw_gain)/4:.2f}%, +{te_raw_gain})",
        flush=True,
    )

    # 2. Fast Peak2Graph-LI v3 pre-screening of ALL expanded candidates
    t2 = time.time()
    p2g = Peak2GraphLIv3().to(device)
    p2g.load_state_dict(torch.load(args.p2g_ckpt, map_location=device, weights_only=True))
    p2g.eval()
    sg = float(p2g.log_scale_g.exp().clamp(8.0, 28.0).item())
    sm = float(p2g.log_scale_m.exp().clamp(8.0, 28.0).item())

    # Encode all 752 observed spectra once
    obs_specs = np.stack([r["obs"] for sk in splits for r in cache[sk]])
    zs_g_all, zs_t_all = v33.encode_spectra_p2g(p2g, obs_specs, device, amp_dtype)
    obs_emb = {}
    ptr = 0
    for sk in splits:
        for qi in range(len(cache[sk])):
            obs_emb[(sk, qi)] = (zs_g_all[ptr : ptr + 1], zs_t_all[ptr : ptr + 1])
            ptr += 1

    # Unique expanded SMILES across all 752 queries
    uniq_exp = sorted({item[0] for ex_list in raw_expanded for item in ex_list})
    print(f"  Featurizing {len(uniq_exp):,} unique expanded SMILES for aligned Peak2Graph-LI v3 pre-screening...", flush=True)
    chunks = [uniq_exp[i : i + 512] for i in range(0, len(uniq_exp), 512)]
    p2g_mol_emb: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for smi_list, vecs in ex.map(_featurize_p2g_chunk, chunks):
            if len(smi_list) == 0:
                continue
            for st in range(0, len(smi_list), 256):
                ed = min(len(smi_list), st + 256)
                x = torch.from_numpy(vecs[st:ed]).to(device).float()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    mg, mt = p2g.mol_enc(x)
                mg_np = mg.float().cpu().numpy().astype(np.float16)
                mt_np = mt.float().cpu().numpy().astype(np.float16)
                for bi, s in enumerate(smi_list[st:ed]):
                    p2g_mol_emb[s] = (mg_np[bi], mt_np[bi])
    print(f"  Encoded {len(p2g_mol_emb):,} expanded molecules with Peak2Graph-LI v3 in {time.time()-t2:.1f}s", flush=True)

    # Rank expanded candidates per query by Peak2Graph-LI v3 similarity to S_obs, keep Top max_k_exp
    top_exp_by_split: Dict[str, List[list]] = {sk: [] for sk in splits}
    recall_at_k = {k: 0 for k in (8, 12, 16, 24)}
    for sk in splits:
        for qi, (r, ex_list) in enumerate(zip(cache[sk], exp_by_split[sk])):
            valid_ex = [it for it in ex_list if it[0] in p2g_mol_emb]
            if not valid_ex:
                top_exp_by_split[sk].append([])
                continue
            mg = np.stack([p2g_mol_emb[it[0]][0] for it in valid_ex]).astype(np.float32)
            mt = np.stack([p2g_mol_emb[it[0]][1] for it in valid_ex]).astype(np.float32)
            zg, zt = obs_emb[(sk, qi)]
            _, _, comb = v33.compute_p2g_sim_matrix(zg, zt, mg, mt, sg, sm)
            order = np.argsort(-comb[0], kind="stable")
            ranked = [valid_ex[int(i)] for i in order[: args.max_k_exp]]
            top_exp_by_split[sk].append(ranked)
            if sk == "test_records" and r["truth_ik"] and r["truth_ik"] not in r["ids"]:
                for k in recall_at_k:
                    if any(it[1] == r["truth_ik"] for it in ranked[:k]):
                        recall_at_k[k] += 1

    print(
        "  Test400 Pool Recall after aligned Peak2Graph-LI v3 pre-screening: "
        + " | ".join(f"Top-{k}: {te_before+v}/400 ({(te_before+v)/4:.2f}%, +{v})" for k, v in recall_at_k.items()),
        flush=True,
    )

    # 3. Run SR-MGT v1, v2, v3 on ONLY the surviving Top-24 expanded SMILES!
    t3 = time.time()
    surv_smis = sorted({it[0] for sk in splits for lst in top_exp_by_split[sk] for it in lst})
    print(f"  Running SR-MGT v1, v2, v3 on {len(surv_smis):,} surviving expanded SMILES...", flush=True)
    srmgt_map = predict_srmgt_all3(surv_smis, args.v1_ckpt, args.v2_ckpt, args.v3_ckpt, device, amp_dtype)
    print(f"  Predicted SR-MGT v1+v2+v3 for {len(srmgt_map):,} expanded SMILES in {time.time()-t3:.1f}s", flush=True)

    # Also encode original pool SMILES with p2g so we can recompute exact bias-corrected C_i on expanded pools!
    orig_smis = sorted({s for sk in splits for r in cache[sk] for s in r["smiles"] if s not in p2g_mol_emb})
    orig_chunks = [orig_smis[i : i + 512] for i in range(0, len(orig_smis), 512)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for smi_list, vecs in ex.map(_featurize_p2g_chunk, orig_chunks):
            if len(smi_list) == 0:
                continue
            for st in range(0, len(smi_list), 256):
                ed = min(len(smi_list), st + 256)
                x = torch.from_numpy(vecs[st:ed]).to(device).float()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    mg, mt = p2g.mol_enc(x)
                mg_np = mg.float().cpu().numpy().astype(np.float16)
                mt_np = mt.float().cpu().numpy().astype(np.float16)
                for bi, s in enumerate(smi_list[st:ed]):
                    p2g_mol_emb[s] = (mg_np[bi], mt_np[bi])

    # 4. Evaluate K_exp in (0, 8, 12, 16, 24) with exact aligned bias-corrected Peak2Graph-LI v3 + v3.3 Triple!
    eval_results = {}
    for k_exp in (0, 8, 12, 16, 24):
        exp_cache_splits = {}
        for sk in splits:
            new_recs = []
            for qi, (r, ranked_ex) in enumerate(zip(cache[sk], top_exp_by_split[sk])):
                add = [it for it in ranked_ex[:k_exp] if it[0] in srmgt_map and it[0] in p2g_mol_emb]
                if not add:
                    new_recs.append(r)
                    continue
                nr = dict(r)
                nr["ids"] = list(r["ids"]) + [it[1] for it in add]
                nr["smiles"] = list(r["smiles"]) + [it[0] for it in add]
                nr["formulas"] = list(r["formulas"]) + [it[2] for it in add]
                nr["neural"] = np.concatenate([r["neural"], np.zeros(len(add), dtype=r["neural"].dtype)])
                nr["p1"] = np.vstack([r["p1"], np.stack([srmgt_map[it[0]][0] for it in add])])
                nr["p2"] = np.vstack([r["p2"], np.stack([srmgt_map[it[0]][1] for it in add])])
                nr["p3"] = np.vstack([r["p3"], np.stack([srmgt_map[it[0]][2] for it in add])])
                new_recs.append(nr)
            exp_cache_splits[sk] = new_recs

        if k_exp > 0:
            v33.attach_p2g_bias_corrected_features(
                exp_cache_splits, p2g, p2g_mol_emb, zs_g_all, zs_t_all, device, amp_dtype, pred_mode="triple"
            )

        # Evaluate both same-F and ALL-F with v3.3 Triple!
        for all_f in (False, True):
            label = f"ExpPool(K={k_exp:2d}) + v3.3 Triple ({'ALL-F' if all_f else 'same-F'})"
            pools = {
                sk: [v33.build_v33_pairwise_features(r, cache["scale_v3"], "triple", allow_all_formulas=all_f) for r in exp_cache_splits[sk]]
                for sk in splits
            }
            res = v33.tune_and_eval_v33(
                label, pools["fit_records"], pools["gate_records"], pools["test_records"], pools["real_records"], ridge=0.25
            )
            eval_results[label] = res
            r_str = " | ".join(f"{x['name']}:{'#1' if x['selected_exact'] else 'MISS'}(m={x['margin']})" for x in res["real_gcms"])
            print(
                f"  [{label:40s}] InPool={res['in_pool']}/400 | Base={res['baseline_hits']}/400 ({res['baseline_exact_top1']*100:5.2f}%) -> "
                f"{res['reranked_hits']:3d}/400 ({res['reranked_exact_top1']*100:5.2f}%, {res['delta_pt']:+5.2f}pt, +{res['gains']}/-{res['losses']}) "
                f"| InPool@1={res['in_pool_top1']*100:5.2f}% | Real: {r_str}",
                flush=True,
            )

        if k_exp == 16:
            with open(out_dir / "v33_expanded16_pools_cache.pkl", "wb") as f:
                pickle.dump({"scale_v3": cache["scale_v3"], "scale_dual": cache["scale_dual"], **exp_cache_splits}, f)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "test400_recall_before": te_before,
        "test400_recall_raw_expanded": te_before + te_raw_gain,
        "test400_recall_after_p2g_prescreen": {f"top_{k}": te_before + v for k, v in recall_at_k.items()},
        "results": eval_results,
    }
    out_json = out_dir / "pool_expansion_v33_eval.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved Exp 2 Pool Expansion report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
