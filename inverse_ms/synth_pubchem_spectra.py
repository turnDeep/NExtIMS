"""
Approach 3 (Stage 1): Synthesize 120,000 virtual EI-MS spectra for leak-free PubChem molecules
using the trained forward model EXP-V022/r04 (51.96M GATv2Conv + Neutral-Loss Fusion 0.30 + ACT).

Domain-alignment processing:
  - Converts continuous EXP-V022/r04 predictions into realistic sparse EI-MS peak lists
    (relative intensity >= 0.5%, top-80 peaks, m/z <= MW + 4, scaled to 0..9999 uint16)
    so downstream extract_v2_domain() statistics match real NIST17 spectra!
  - Saves compact CSR spectra + bitpacked 2,214-bit FPs to D:/NExtIMS_scale/pubchem_synth_120k.
"""

import argparse
import os
import sys
import time
from pathlib import Path

PYLIBS = r"D:\NExtIMS_scale\pylibs"
V022_SCRIPTS = r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\NExtIMS-pr214-fix\work\verification\v022_r03_batch48_20261011\runtime\scripts"
V022_RUN_DIR = Path(
    r"C:\Users\plane\Documents\Codex\2026-06-10\turndeep-nextims-214-https-github-com\work\verification\v022_r04_full_continuation_20261014\run"
)
for p in (PYLIBS, V022_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from rdkit import RDLogger
from torch_geometric.loader import DataLoader

import run_full_feedback_off_experiment as FULL
from spectral_feedback_support.data import make_graph

from inverse_ms.denovo_smiles import SmilesTokenizer

RDLogger.DisableLog("rdApp.*")


@torch.no_grad()
def synthesize_pubchem_spectra(
    n_molecules: int = 120000,
    pubchem_npz: str = r"D:\NExtIMS_scale\pubchem_400k\pubchem_pretrain.npz",
    tokenizer_path: str = r"D:\NExtIMS_scale\exp_denovo_v2\tokenizer.json",
    out_dir: str = r"D:\NExtIMS_scale\pubchem_synth_120k",
    chunk_size: int = 8000,
    batch_size: int = 64,
    seed: int = 42,
):
    t0 = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== Synthesizing {n_molecules:,} Virtual EI-MS Spectra with EXP-V022/r04 on {device} ===")
    pc = np.load(pubchem_npz)
    fp_packed = pc["fp_packed"]
    seqs = pc["seqs"]
    proxies = pc["proxies"]  # proxies[:, 0] == mw / 500.0
    tok = SmilesTokenizer.load(tokenizer_path)

    rng = np.random.default_rng(seed)
    sel_idx = np.sort(rng.choice(len(seqs), size=min(n_molecules, len(seqs)), replace=False))
    print(f"Selected {len(sel_idx):,} unique leak-free PubChem molecules.")

    # Load EXP-V022/r04 once
    state = torch.load(V022_RUN_DIR / "best_model.pth", map_location="cpu", weights_only=False)
    model = FULL.COMPONENT.ComponentModel(**state["model_config"]).to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    print(f"Loaded EXP-V022/r04 (epoch {state['epoch']}) strictly.")

    kept_fp_packed = []
    all_mzs = []
    all_ints = []
    lengths = []
    total_done = 0
    total_skipped = 0

    for c_start in range(0, len(sel_idx), chunk_size):
        t_ch = time.time()
        c_ids = sel_idx[c_start : c_start + chunk_size]
        graphs = []
        valid_local = []
        valid_mws = []
        for idx in c_ids:
            smi = tok.decode(seqs[idx].tolist())
            try:
                g = make_graph(smi, sample_id=int(idx))
                graphs.append(g)
                valid_local.append(int(idx))
                valid_mws.append(float(proxies[idx, 0]) * 500.0)
            except Exception:
                total_skipped += 1

        if not graphs:
            continue

        loader = DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
        ptr = 0
        with FULL.COMPONENT.installed(FULL.RECIPE):
            for batch in loader:
                batch = batch.to(device)
                pred, _, _ = FULL.BASE.forward(model, batch)
                pred_np = pred.detach().cpu().numpy().astype(np.float32)

                for row in pred_np:
                    gi = valid_local[ptr]
                    mw_cap = min(650, int(round(valid_mws[ptr])) + 4)
                    ptr += 1

                    # Domain-aligned sparse peak extraction (rel >= 0.5%, top-80 peaks, m/z <= mw+4)
                    sub = row[:mw_cap]
                    mx = float(sub.max()) if len(sub) > 0 else 0.0
                    if mx <= 1e-8:
                        total_skipped += 1
                        continue
                    rel = sub / mx
                    cand_bins = np.where(rel >= 0.005)[0]
                    if len(cand_bins) < 5:
                        # Fallback to top-10 peaks
                        cand_bins = np.argsort(-rel)[: min(10, len(rel))]
                    elif len(cand_bins) > 80:
                        top80 = np.argsort(-rel[cand_bins])[:80]
                        cand_bins = cand_bins[top80]
                    cand_bins = np.sort(cand_bins)

                    mzs = (cand_bins + 1).astype(np.uint16)
                    ints = np.clip(np.round(rel[cand_bins] * 9999.0), 1, 9999).astype(np.uint16)

                    kept_fp_packed.append(fp_packed[gi])
                    all_mzs.append(mzs)
                    all_ints.append(ints)
                    lengths.append(len(mzs))
                    total_done += 1

        print(
            f"  Chunk {c_start + len(c_ids):6,}/{len(sel_idx):,} | synthesized={total_done:,} "
            f"(skipped={total_skipped}) | chunk_time={time.time()-t_ch:.1f}s | elapsed={time.time()-t0:.1f}s"
        )

    indptr = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(np.asarray(lengths, dtype=np.int64), out=indptr[1:])
    np.savez_compressed(
        out_path / "pubchem_synth_spectra.npz",
        indptr=indptr,
        mz=np.concatenate(all_mzs),
        intensity=np.concatenate(all_ints),
        fp_packed=np.vstack(kept_fp_packed),
    )
    size_mb = (out_path / "pubchem_synth_spectra.npz").stat().st_size / (1024 * 1024)
    print(
        f"Done in {time.time() - t0:.1f}s! Saved {total_done:,} synthetic spectra + FPs "
        f"to {out_path / 'pubchem_synth_spectra.npz'} ({size_mb:.1f} MB, avg_peaks={np.mean(lengths):.1f})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-molecules", type=int, default=120000)
    args = parser.parse_args()
    synthesize_pubchem_spectra(n_molecules=args.n_molecules)
