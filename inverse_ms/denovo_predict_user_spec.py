"""Run 100% Library-Free Spec2Mol-GRPO De Novo Generation + SR-MGT Verification on Spectrum 1 (and Spectrum 2)."""
import json
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, r"D:\NExtIMS_scale\pylibs")

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from inverse_ms.identify_user_spectra import SPEC1_PEAKS, peaks_to_csr_and_dense
from inverse_ms.train_denovo_grpo import (
    CachedSRMGTScorer,
    SRMGTVerifier,
    SmilesTokenizer,
    Spec2MolTransformer,
    extract_hybrid_peak_tensors,
)


def pubchem_name(smi: str) -> str:
    try:
        enc = urllib.parse.quote(smi, safe="")
        req = urllib.request.Request(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{enc}/property/Title/JSON",
            headers={"User-Agent": "NExtIMS/1.0"},
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            p = json.loads(r.read().decode())["PropertyTable"]["Properties"][0]
            return f"CID:{p.get('CID')} {p.get('Title', '')}"
    except Exception:
        return "(PubChem未登録の新規生成構造)"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(r"D:\NExtIMS_scale\exp_denovo_grpo\spec2mol_grpo_final.pt", map_location=device, weights_only=False)
    tok = SmilesTokenizer(ckpt["vocab"])
    model = Spec2MolTransformer(len(tok), d_model=384, n_heads=8, enc_layers=4, dec_layers=6, max_len=88, dropout=0.12).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    verifier = SRMGTVerifier().to(device)
    verifier.load_state_dict(torch.load(r"D:\NExtIMS_scale\exp_srmgt_forward\srmgt_forward_best.pt", map_location=device, weights_only=True))
    verifier.eval()
    scorer = CachedSRMGTScorer(verifier, device, torch.float16)

    indptr, mz, inten, dense = peaks_to_csr_and_dense([SPEC1_PEAKS])
    pmz, pft, pmk = extract_hybrid_peak_tensors(indptr, mz, inten, max_peaks=80, top_int=48)

    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        pmz_t = torch.from_numpy(pmz).to(device)
        pft_t = torch.from_numpy(pft).to(device)
        pmk_t = torch.from_numpy(pmk).to(device)
        d_t = torch.from_numpy(dense).to(device)
        g_ids = model.sample(pmz_t, pft_t, pmk_t, d_t, greedy=True, n_samples=1)
        s_ids = model.sample(pmz_t, pft_t, pmk_t, d_t, greedy=False, temperature=0.85, top_p=0.92, n_samples=128)

    raw_smis = [tok.decode(g_ids[0].cpu().tolist())] + [tok.decode(s_ids[i].cpu().tolist()) for i in range(128)]
    uniq = {}
    for smi in raw_smis:
        m = Chem.MolFromSmiles(smi)
        if m is None or m.GetNumAtoms() == 0:
            continue
        ik = Chem.MolToInchiKey(m)[:14]
        if ik not in uniq:
            uniq[ik] = Chem.MolToSmiles(m, isomericSmiles=False)

    cand_list = list(uniq.values())
    obs_rep = np.repeat(dense, len(cand_list), axis=0)
    rewards = scorer.score_batch(cand_list, obs_rep)
    order = np.argsort(-rewards)

    true_mol = Chem.MolFromSmiles("CCCCCC1=CC(=C2C3C=C(C)CCC3C(C)(C)OC2=C1)OC(=O)C")
    true_ik14 = Chem.MolToInchiKey(true_mol)[:14]
    true_mac = MACCSkeys.GenMACCSKeys(true_mol)
    gen_ecfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    true_fp = gen_ecfp.GetFingerprint(true_mol)

    print(f"Generated {len(cand_list)} unique valid molecules from scratch in {time.time()-t0:.1f}s (ZERO library!)")
    print("=== Top-8 Library-Free De Novo Generated Structures (Ranked by SR-MGT Verifier) ===")
    for rk, idx in enumerate(order[:8], 1):
        smi = cand_list[idx]
        m = Chem.MolFromSmiles(smi)
        ik = Chem.MolToInchiKey(m)[:14]
        form = rdMolDescriptors.CalcMolFormula(m)
        mw = Descriptors.ExactMolWt(m)
        mtan = DataStructs.TanimotoSimilarity(true_mac, MACCSkeys.GenMACCSKeys(m))
        etan = DataStructs.TanimotoSimilarity(true_fp, gen_ecfp.GetFingerprint(m))
        exact = "EXACT MATCH!" if ik == true_ik14 else ""
        pname = pubchem_name(smi)
        print(f"#{rk}: SR-MGT={rewards[idx]:.4f} | {form:10s} (MW {mw:5.1f}) | MACCS={mtan:.3f} | ECFP4={etan:.3f} | {exact}")
        print(f"     SMILES: {smi}")
        print(f"     Name  : {pname}")


if __name__ == "__main__":
    main()
