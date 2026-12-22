r"""
NExtIMS-QSF Step 1 & 2: Zero-Leak Out-Of-Sample Quantum-Statistical Dataset Builder!
  1. Profiles 205k-pretrained `PureGraph-RSE-Single` across ALL ~25,578 `v022_splits == 'validation'`
     molecules (ZERO gradient updates during PureGraph training; 0.00% IK14 overlap with train & test!).
  2. Stratified-samples 450 unseen organic validation molecules:
       - 150 Hard / Fragmentation-Cliff molecules (PG Raw < 0.78)
       - 150 Medium molecules                     (0.78 <= PG Raw < 0.90)
       - 150 Easy / High-support molecules        (PG Raw >= 0.90)
  3. Builds collision-free 3D GFN2-xTB + GPU-NEB 2-step quantum reaction DAGs (`max_depth=2, max_expansions=4`,
     with universal sp3/heteroatom hshift_intra priority & collision-free H-placement!) + exact heavy-atom masks.
  4. Attaches `PureGraph-RSE-Single` predictions (`pg_pred`), frozen 205k atom/mol embeddings (`pre_ha, pre_hg`),
     and exact 205k training-set OOD statistics (`top1_tan, top5_tan, n_ge05`) to BOTH:
       - `D:\NExtIMS_scale\exp_qsf\qsf_unseen450_pack.pkl` (450 unseen QSF train/CV molecules)
       - `D:\NExtIMS_scale\exp_qsf\qsf_bench51_pack.pkl`   (50 blind benchmark mols + Cayman d8-THCO)
"""

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq

PYLIBS = r"D:\NExtIMS_scale\pylibs"
if Path(PYLIBS).exists() and PYLIBS not in sys.path:
    sys.path.insert(0, PYLIBS)

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

from qcxms2_gpu_v2 import load_aimnet2_ensemble
from eval_phaseb_enriched_50mols import build_phaseb_dag
from recover_atom_masks import recover_masks_for_dag
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_puregraph_rse_single import PureGraphRSESingle
from train_puregraph_spd_quantum import make_puregraph_batch, predict_smiles_puregraph
from train_srmgt_v8 import SRMGTv8DataStore
from train_srmgt_v3 import csr_to_dense_batch
from train_eval_graph_diffrrkm_v5_transfer import extract_puregraph_atom_embeddings

ALLOWED_ATOMS = {1, 6, 7, 8, 9, 15, 16, 17, 35}


def compute_ood_tanimoto_gpu(
    smiles_list: List[str],
    tr_packed: np.ndarray,
    tr_pop: np.ndarray,
    device: torch.device,
) -> Dict[str, Tuple[float, float, int]]:
    """Compute exact (top1_tanimoto, top5_mean_tanimoto, n_ge_05) against all 204,959 NIST17 train molecules."""
    mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    uniq = list(dict.fromkeys(smiles_list))
    q_bits = np.zeros((len(uniq), 2048), dtype=np.uint8)
    for i, s in enumerate(uniq):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            q_bits[i] = mfg.GetFingerprintAsNumPy(m).astype(np.uint8)
    q_pop = q_bits.sum(axis=1).astype(np.float32)

    q_t = torch.from_numpy(q_bits.astype(np.float16)).to(device)
    top1 = np.zeros(len(uniq), dtype=np.float32)
    top5_acc = np.zeros((len(uniq), 5), dtype=np.float32)
    n_ge05 = np.zeros(len(uniq), dtype=np.int32)

    for s0 in range(0, len(tr_packed), 16384):
        s1 = min(len(tr_packed), s0 + 16384)
        tb = np.unpackbits(tr_packed[s0:s1], axis=1).astype(np.float16)
        tb_t = torch.from_numpy(tb).to(device)
        inter = (q_t @ tb_t.T).float().cpu().numpy()
        union = q_pop[:, None] + tr_pop[None, s0:s1] - inter
        tan = inter / np.maximum(union, 1.0)
        top1 = np.maximum(top1, tan.max(axis=1))
        n_ge05 += (tan >= 0.5).sum(axis=1)
        comb = np.concatenate([top5_acc, np.partition(tan, -5, axis=1)[:, -5:]], axis=1)
        top5_acc = np.partition(comb, -5, axis=1)[:, -5:]
    top5 = top5_acc.mean(axis=1)
    return {s: (round(float(top1[i]), 4), round(float(top5[i]), 4), int(n_ge05[i])) for i, s in enumerate(uniq)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=r"D:\NExtIMS_scale")
    ap.add_argument("--out-dir", default=r"D:\NExtIMS_scale\exp_qsf")
    ap.add_argument("--bench-in", default=r"D:\NExtIMS_scale\exp_qet_xtb\phaseb_51mols_dags_v62_masked.pkl")
    ap.add_argument("--n-per-tier", type=int, default=150)
    args = ap.parse_args()

    t_all = time.time()
    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

    pg_ckpt = str(root / "exp_puregraph_rse" / "puregraph_rse_single_best.pt")
    bde_ckpt = str(root / "exp_bde_teacher" / "bde_teacher_best.pt")
    rc_ckpt = str(root / "exp_xtb_teacher" / "rc_teacher_best.pt")

    with open(args.bench_in, "rb") as f:
        bench_db = pickle.load(f)

    # Collect forbidden IK14s (bench50 + d8-THCO)
    forbid_ik14 = set()
    for d in bench_db.values():
        m = Chem.MolFromSmiles(d["smi"])
        if m is not None:
            forbid_ik14.add(Chem.MolToInchiKey(m)[:14])

    sel_cache = out_dir / "selected_unseen450_meta.pkl"
    if sel_cache.exists():
        with open(sel_cache, "rb") as f:
            selected = pickle.load(f)
        print(f"[Cache HIT] Loaded {len(selected)} selected unseen validation mols from {sel_cache}", flush=True)
    else:
        print("=== [Step 1: Profiling PureGraph-RSE-Single across ALL 25k Unseen Validation Molecules] ===", flush=True)
        t1 = time.time()
        meta_df = pq.read_table(root / "cache_full" / "meta.parquet", use_threads=False).to_pandas()
        splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
        store = SRMGTv8DataStore(root / "cache_srmgt", root / "cache_fwd_countfp", mmap=True)
        sp = np.load(root / "cache_full" / "spectra.npz")
        indptr, mz, intensity = sp["indptr"], sp["mz"], sp["intensity"]

        tr_ik14 = set(meta_df.loc[splits == "train", "ik14"].values)
        forbid_ik14 |= tr_ik14

        va_idx = np.where((splits == "validation") & (store.mol_valid > 0))[0]
        print(f"  Valid v022 validation molecules: {len(va_idx):,}", flush=True)

        pg_model = PureGraphRSESingle(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
        pg_model.load_state_dict(torch.load(pg_ckpt, map_location=device, weights_only=True))
        pg_model.eval()

        va_raw = np.zeros(len(va_idx), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, len(va_idx), 128):
                ed = min(len(va_idx), st + 128)
                b = make_puregraph_batch(store, va_idx[st:ed], device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    p = pg_model(*b).float().cpu().numpy()
                tr = csr_to_dense_batch(indptr, mz, intensity, va_idx[st:ed])
                dot = (p * tr).sum(axis=1)
                nrm = np.linalg.norm(p, axis=1) * np.linalg.norm(tr, axis=1) + 1e-12
                va_raw[st:ed] = dot / nrm

        print(
            f"  Profiled {len(va_idx):,} unseen val mols in {time.time()-t1:.1f}s | "
            f"MeanRaw={va_raw.mean():.4f} MedRaw={np.median(va_raw):.4f} | "
            f"<0.78: {(va_raw < 0.78).sum():,} ({100*(va_raw < 0.78).mean():.1f}%) | "
            f"0.78..0.90: {((va_raw >= 0.78) & (va_raw < 0.90)).sum():,} | >=0.90: {(va_raw >= 0.90).sum():,}",
            flush=True,
        )

        # Filter to clean organic molecules suitable for fast 3D GFN2-xTB (100<=MW<=450, 8<=heavy<=32)
        tiers = {"hard": [], "mid": [], "easy": []}
        rng = np.random.default_rng(2027)
        order = rng.permutation(len(va_idx))
        for pos in order:
            if all(len(v) >= args.n_per_tier for v in tiers.values()):
                break
            gi = int(va_idx[pos])
            raw_c = float(va_raw[pos])
            tier = "hard" if raw_c < 0.78 else ("mid" if raw_c < 0.90 else "easy")
            if len(tiers[tier]) >= args.n_per_tier:
                continue
            mw = float(meta_df["mw"].iat[gi])
            if not (100.0 <= mw <= 450.0):
                continue
            if int(meta_df["num_peaks"].iat[gi]) < 5:
                continue
            smi = str(meta_df["smiles"].iat[gi])
            if "." in smi:
                continue
            ik14 = str(meta_df["ik14"].iat[gi])
            if ik14 in forbid_ik14:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            nh = mol.GetNumHeavyAtoms()
            if not (8 <= nh <= 32):
                continue
            if any(a.GetAtomicNum() not in ALLOWED_ATOMS for a in mol.GetAtoms()):
                continue
            obs = csr_to_dense_batch(indptr, mz, intensity, np.array([gi], dtype=np.int64))[0]
            if obs.max() <= 0:
                continue
            obs = (obs / obs.max() * 100.0).astype(np.float32)
            tiers[tier].append({
                "id": f"Val_{gi}_{tier}",
                "gi": gi,
                "ik14": ik14,
                "tier": tier,
                "pg_raw": round(raw_c, 4),
                "mw": round(mw, 1),
                "smi": smi,
                "obs": obs,
            })

        selected = tiers["hard"] + tiers["mid"] + tiers["easy"]
        with open(sel_cache, "wb") as f:
            pickle.dump(selected, f)
        print(
            f"  Selected {len(selected)} zero-leak unseen val mols "
            f"(hard={len(tiers['hard'])}, mid={len(tiers['mid'])}, easy={len(tiers['easy'])}) -> {sel_cache}",
            flush=True,
        )
        del pg_model
        torch.cuda.empty_cache()

    # Step 2: Build 3D GFN2-xTB + GPU-NEB 2-step DAGs for the 450 unseen val molecules
    dag_cache = out_dir / "unseen450_dags_masked.pkl"
    if dag_cache.exists():
        with open(dag_cache, "rb") as f:
            val_dags = pickle.load(f)
        print(f"[Cache HIT] Loaded {len(val_dags)}/{len(selected)} unseen DAGs from {dag_cache}", flush=True)
    else:
        val_dags = {}

    todo = [it for it in selected if it["id"] not in val_dags]
    if todo:
        print(f"\n=== [Step 2: Building Collision-Free 3D GFN2-xTB 2-Step DAGs for {len(todo)} Unseen Val Mols] ===", flush=True)
        m0 = load_aimnet2_ensemble(root / "hf_cache" / "aimnet", device)[0]
        t2 = time.time()
        with ProcessPoolExecutor(max_workers=6) as pool:
            for idx, it in enumerate(todo, 1):
                dag = build_phaseb_dag(m0, it["smi"], device, pool, max_depth=2, max_expansions=4, use_md=False)
                dag["id"] = it["id"]
                dag["split"] = "qsf_val"
                dag["cls"] = it["tier"]
                dag["obs"] = it["obs"]
                dag["pg_raw_ref"] = it["pg_raw"]
                masks, _, _ = recover_masks_for_dag(dag)
                dag["edge_masks"] = masks
                val_dags[it["id"]] = dag
                if idx % 50 == 0 or idx == len(todo):
                    with open(dag_cache, "wb") as f:
                        pickle.dump(val_dags, f)
                    el = time.time() - t2
                    rate = el / idx
                    eta = rate * (len(todo) - idx) / 60.0
                    print(
                        f"  [{len(val_dags):3d}/{len(selected)}] {rate:.2f} s/mol | elapsed={el/60:.1f}m | ETA={eta:.1f}m",
                        flush=True,
                    )
        del m0
        torch.cuda.empty_cache()

    # Step 3: Attach PureGraph-RSE predictions, 205k atom embeddings, and exact 205k OOD stats to ALL 501 mols!
    print("\n=== [Step 3: Attaching PureGraph-RSE Predictions, 205k Embeddings & Exact OOD Stats] ===", flush=True)
    all_smis = list({d["smi"] for d in val_dags.values()} | {d["smi"] for d in bench_db.values()})

    emb_db = extract_puregraph_atom_embeddings(
        all_smis, pg_ckpt, bde_ckpt, rc_ckpt, out_dir / "qsf_pg_embs_501mols.pkl", device
    )

    pg_model = PureGraphRSESingle(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    pg_model.load_state_dict(torch.load(pg_ckpt, map_location=device, weights_only=True))
    pg_model.eval()
    bde_t = BDETeacherGNN().to(device)
    bde_t.load_state_dict(torch.load(bde_ckpt, map_location=device, weights_only=True))
    bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device)
    rc_t.load_state_dict(torch.load(rc_ckpt, map_location=device, weights_only=True))
    rc_t.eval()
    pg_preds = predict_smiles_puregraph(pg_model, bde_t, rc_t, all_smis, device, amp_dtype)
    del pg_model, bde_t, rc_t
    torch.cuda.empty_cache()

    fp_npz = np.load(root / "cache_full" / "fingerprints.npz")
    splits = np.load(root / "cache_fwd_countfp" / "v022_splits.npy", allow_pickle=True)
    tr_packed = fp_npz["ecfp4"][splits == "train"]
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
    tr_pop = pop_lut[tr_packed].sum(axis=1).astype(np.float32)
    ood_map = compute_ood_tanimoto_gpu(all_smis, tr_packed, tr_pop, device)

    for db, out_path in (
        (val_dags, out_dir / "qsf_unseen450_pack.pkl"),
        (bench_db, out_dir / "qsf_bench51_pack.pkl"),
    ):
        packed = {}
        for mid, d in db.items():
            s = d["smi"]
            p = pg_preds[s].astype(np.float32)
            if p.max() > 0:
                p = p / p.max() * 100.0
            eb = emb_db.get(s)
            d_copy = dict(d)
            d_copy["pg_pred"] = p
            d_copy["pre_ha"] = eb[0] if eb is not None else None
            d_copy["pre_hg"] = eb[1] if eb is not None else None
            d_copy["ood"] = ood_map[s]
            packed[mid] = d_copy
        with open(out_path, "wb") as f:
            pickle.dump(packed, f)
        print(f"  Saved {len(packed)} fully-packed QSF molecules -> {out_path}", flush=True)

    print(f"=== QSF Dataset Build Complete in {(time.time()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
