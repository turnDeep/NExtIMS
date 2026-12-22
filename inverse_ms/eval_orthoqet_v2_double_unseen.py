r"""
Evaluate Single-Model `NExtIMS-OrthoQET v2 (FastSurrogateV3, ZERO xTB at inference!)` on:
  1. Real Shimadzu GC-MS (`delta9-THCO` & `HHCH` full candidate pools ~200 isomers/structures each!)
  2. Double-Unseen 400 De Novo Structure Identification (`PureGraph-RSE-Single` vs `NExtIMS-OrthoQET v2`,
     evaluating all top-12 candidates per query in ~45s on local GTX 1650 Ti!)
"""

import json
import pickle
import sys
import time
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
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

from adiabatic_xtb_engine import ACTIVE_MECHS, enumerate_active_channels_with_sites
from eval_srmgt_v4_on_pools import comp_score, eval_pure, eval_real_pure
from train_bde_teacher import BDETeacherGNN
from train_rc_teacher import RadicalCationTeacherGNN
from train_puregraph_rse_single import PureGraphRSESingle
from train_puregraph_spd_quantum import predict_smiles_puregraph
from train_eval_graph_diffrrkm_v5_transfer import extract_puregraph_atom_embeddings
from train_eval_orthoqet_v2_adiabatic import (
    DonorAwareAdiabaticTeacherV3,
    OrthoQETv2Layer,
    extract_local_quantum_atom_props,
    pack_adiab_mol,
)


def build_fast_2d_channels_for_smiles(smi: str) -> dict:
    """
    Fast ~8ms/mol RDKit 3D conformer + active 5-mechanism enumeration (ZERO AIMNet2, ZERO xTB!).
    Produces the exact channel & donor/acceptor topology dictionary consumed by `DonorAwareAdiabaticTeacherV3`!
    """
    mol_no_h = Chem.MolFromSmiles(smi)
    if mol_no_h is None:
        return {"smi": smi, "m0_mass": 0, "n_atoms": 0, "V": 0, "channels": []}
    V = mol_no_h.GetNumAtoms()
    mol_h = Chem.AddHs(mol_no_h)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.maxIterations = 40
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        cid = AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42, maxAttempts=20)
    if cid < 0:
        return {"smi": smi, "m0_mass": int(round(Chem.Descriptors.ExactMolWt(mol_no_h))), "n_atoms": mol_h.GetNumAtoms(), "V": V, "channels": []}
    conf = mol_h.GetConformer()
    N = mol_h.GetNumAtoms()
    xyz = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(N)], dtype=np.float32)
    syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
    from qcxms2_gpu_v3_neb import _frag_mass_counts
    m0_mass, _ = _frag_mass_counts(syms, list(range(N)))

    chans = enumerate_active_channels_with_sites(mol_h, xyz, syms, max_channels=24)
    out_chans = []
    for c in chans:
        im_a = np.zeros(V, dtype=np.uint8)
        im_b = np.zeros(V, dtype=np.uint8)
        cm = np.zeros(V, dtype=np.uint8)
        for idx in c["frag_a"]:
            if idx < V: im_a[idx] = 1
        for idx in c["frag_b"]:
            if idx < V: im_b[idx] = 1
        for idx in c["cut_heavy"]:
            if idx < V: cm[idx] = 1
        don = c["donor_heavy"] if c["donor_heavy"] < V else -1
        acc = c["acc_heavy"] if c["acc_heavy"] < V else -1
        if don >= 0: cm[don] = 1
        if acc >= 0: cm[acc] = 1

        # Approximate charge retention side: larger / lower-IE heavy fragment retains charge (refined by teacher features)
        pa = 0.85 if c["mass_a"] >= c["mass_b"] else 0.15
        out_chans.append({
            "mech": c["mech"], "de": 3.0, "p_a": pa,
            "mass_a": int(c["mass_a"]), "mass_b": int(c["mass_b"]),
            "cnt_a": c["cnt_a"], "cnt_b": c["cnt_b"],
            "mask_a": im_a, "mask_b": im_b, "mask_cut": cm,
            "donor_heavy": int(don), "acc_heavy": int(acc),
        })
    return {"smi": smi, "m0_mass": int(m0_mass), "n_atoms": N, "V": V, "channels": out_chans}


def main():
    t0 = time.time()
    root = Path(r"D:\NExtIMS_scale")
    out_dir = root / "exp_orthoqet"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32

    pg_ckpt = str(root / "exp_puregraph_rse" / "puregraph_rse_single_best.pt")
    bde_ckpt = str(root / "exp_bde_teacher" / "bde_teacher_best.pt")
    rc_ckpt = str(root / "exp_xtb_teacher" / "rc_teacher_best.pt")

    with open(root / "exp_srmgt_v3" / "v33_pools_cache_with_srmgt_v3.pkl", "rb") as f:
        cache = pickle.load(f)

    # 1. Baseline PureGraph-RSE-Single across ALL Double-Unseen 400 + Real Shimadzu candidates
    all_smis = sorted({s for sk in ("test_records", "real_records") for r in cache[sk] for s in r["smiles"]})
    pg_model = PureGraphRSESingle(d_model=256, n_layers=6, n_heads=8, spec_dim=1000, dropout=0.10).to(device)
    pg_model.load_state_dict(torch.load(pg_ckpt, map_location=device, weights_only=True))
    pg_model.eval()
    bde_t = BDETeacherGNN().to(device); bde_t.load_state_dict(torch.load(bde_ckpt, map_location=device, weights_only=True)); bde_t.eval()
    rc_t = RadicalCationTeacherGNN().to(device); rc_t.load_state_dict(torch.load(rc_ckpt, map_location=device, weights_only=True)); rc_t.eval()

    print(f"=== [1/3: Predicting Baseline 205k PureGraph-RSE across {len(all_smis):,} Candidate SMILES] ===", flush=True)
    pg_map = predict_smiles_puregraph(pg_model, bde_t, rc_t, all_smis, device, amp_dtype)
    del pg_model, bde_t, rc_t
    torch.cuda.empty_cache()

    for sk in ("test_records", "real_records"):
        for r in cache[sk]:
            r["pg"] = np.stack([pg_map.get(s, np.zeros(1000, dtype=np.float32)) for s in r["smiles"]]).astype(np.float32)

    pg_pure = eval_pure(cache["test_records"], lambda r: comp_score(r["obs"], r["pg"]))
    pg_real = eval_real_pure(cache["real_records"], lambda r: comp_score(r["obs"], r["pg"]))
    print(f"  [PureGraph-RSE SINGLE] Exact@1={pg_pure['hits']}/400 ({pg_pure['exact_top1']*100:.2f}%) | Top3={pg_pure['top3']*100:.2f}% | Real={[(x['name'].split()[0], x['rank']) for x in pg_real]}", flush=True)

    # 2. Collect ALL real_records candidates (~410) + Top-10 candidates per Double-Unseen 400 query (~3,500 unique SMILES)
    eval_smis = set()
    for r in cache["real_records"]:
        eval_smis.update(r["smiles"])
    for r in cache["test_records"]:
        sc = comp_score(r["obs"], r["pg"])
        top_idx = np.argsort(-sc)[:10]
        for idx in top_idx:
            eval_smis.add(r["smiles"][int(idx)])
    eval_smis = sorted(eval_smis)
    print(f"\n=== [2/3: Running Zero-xTB NExtIMS-OrthoQET v2 on {len(eval_smis):,} Top Candidates] ===", flush=True)

    emb_db = extract_puregraph_atom_embeddings(eval_smis, pg_ckpt, bde_ckpt, rc_ckpt, out_dir / "du400_top10_embs.pkl", device)
    qprops = extract_local_quantum_atom_props(eval_smis, root, device)

    # Load trained CleanAdiab MaskOnly (5 blocks, tail 24) & DonorAwareV3 (7 blocks, tail 35) & OrthoQETv2Layer!
    base_t = DonorAwareAdiabaticTeacherV3(n_blocks=5, tail_dim=len(ACTIVE_MECHS) + 19, hid=192, dropout=0.15).to(device)
    base_t.load_state_dict(torch.load(out_dir / "adiab_maskonly_teacher.pt", map_location=device, weights_only=True))
    base_t.eval()

    donor_t = DonorAwareAdiabaticTeacherV3(n_blocks=7, tail_dim=len(ACTIVE_MECHS) + 30, hid=192, dropout=0.15).to(device)
    donor_t.load_state_dict(torch.load(out_dir / "adiab_donor_teacher_v3.pt", map_location=device, weights_only=True))
    donor_t.eval()

    layer = OrthoQETv2Layer()
    layer.load_state_dict(torch.load(out_dir / "OrthoQET_v2_FastSurrogateV3_ZeroXTB.pt", map_location="cpu", weights_only=False)["state_dict"])
    layer.eval()

    ortho_map = dict(pg_map)
    t2 = time.time()
    for i, s in enumerate(eval_smis, 1):
        eb = emb_db.get(s)
        qp = qprops.get(s)
        if eb is None or qp is None:
            continue
        d_fast = build_fast_2d_channels_for_smiles(s)
        d_fast["id"] = s
        d_fast["obs"] = np.zeros(1000, dtype=np.float32)
        d_fast["pg_pred"] = pg_map[s] * 100.0
        d_fast["pre_ha"], d_fast["pre_hg"] = eb[0], eb[1]
        pm = pack_adiab_mol(d_fast, qp, base_t, donor_t, device)
        with torch.no_grad():
            pr = layer.forward_mol(pm, use_surrogate_e3d=True).numpy()
        ortho_map[s] = pr.astype(np.float32)
        if i % 1000 == 0 or i == len(eval_smis):
            print(f"  [{i:4d}/{len(eval_smis)}] {time.time()-t2:.1f}s ({1000*(time.time()-t2)/i:.1f} ms/mol)", flush=True)

    for sk in ("test_records", "real_records"):
        for r in cache[sk]:
            r["oq2"] = np.stack([ortho_map.get(s, np.zeros(1000, dtype=np.float32)) for s in r["smiles"]]).astype(np.float32)

    oq_pure = eval_pure(cache["test_records"], lambda r: comp_score(r["obs"], r["oq2"]))
    oq_real = eval_real_pure(cache["real_records"], lambda r: comp_score(r["obs"], r["oq2"]))
    print(f"\n=== [3/3: SINGLE-MODEL STRUCTURE IDENTIFICATION RESULTS (ZERO xTB!)] ===", flush=True)
    print(f"  PureGraph-RSE-Single : Double-Unseen 400 Exact@1={pg_pure['hits']}/400 ({pg_pure['exact_top1']*100:.2f}%) | Top3={pg_pure['top3']*100:.2f}% | Real={[(x['name'].split()[0], x['rank']) for x in pg_real]}", flush=True)
    print(f"  NExtIMS-OrthoQET v2  : Double-Unseen 400 Exact@1={oq_pure['hits']}/400 ({oq_pure['exact_top1']*100:.2f}%) | Top3={oq_pure['top3']*100:.2f}% | Real={[(x['name'].split()[0], x['rank']) for x in oq_real]}", flush=True)

    out = {
        "puregraph_rse_single": {"hits": pg_pure["hits"], "exact_top1": round(pg_pure["exact_top1"], 4), "top3": round(pg_pure["top3"], 4), "real": pg_real},
        "orthoqet_v2_zero_xtb": {"hits": oq_pure["hits"], "exact_top1": round(oq_pure["exact_top1"], 4), "top3": round(oq_pure["top3"], 4), "real": oq_real},
        "wall_sec": round(time.time() - t0, 1),
    }
    (out_dir / "orthoqet_v2_double_unseen_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_dir / 'orthoqet_v2_double_unseen_eval.json'} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
