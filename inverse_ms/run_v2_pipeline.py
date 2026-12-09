"""
One-Command End-to-End Launcher for NExtIMS v2.0 Final Architecture
(PubChem-Free, Zero-Rule, Zero-Fixed-Ratio De Novo EI-MS Structure Elucidation).

Designed to drop cleanly into an existing pre-update NExtIMS repository (`data/` + `paper_runs/`):
  - Supports BOTH flat (`data/NIST17.MSP` + `data/NIST17.MOL/` or `data/mol_files/`)
    AND sharded (`data/*/NIST17.MSP` + `data/*/NIST17.MOL/`) NIST17 layouts.
  - Auto-detects GPU VRAM (>=22 GB -> --bf16, <22 GB -> --mmap).
  - Auto-skips any stage whose output cache/checkpoint already exists (resumable!).

Usage (from NExtIMS repo root):
  # 1. Install the 1 missing dependency not in v1.1 requirements.txt:
  python -m pip install pyarrow

  # 2. Run full cache build + 3-stage training:
  python inverse_ms/run_v2_pipeline.py --nist-dir data --work-dir paper_runs/v2_final

  # 3. Predict 2D chemical structures from an unknown GC-MS peak list:
  python inverse_ms/run_v2_pipeline.py --work-dir paper_runs/v2_final --predict path/to/unknown.txt
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from meta_io import meta_exists


def _run(cmd):
    print("\n>>> Running:", " ".join(str(c) for c in cmd), flush=True)
    ret = subprocess.call([str(c) for c in cmd])
    if ret != 0:
        raise SystemExit(f"Command failed with exit code {ret}: {' '.join(str(c) for c in cmd)}")


def _check_pyarrow():
    try:
        import pyarrow  # noqa: F401
        print("[Env] pyarrow detected (parquet + pkl.gz supported).")
    except ImportError:
        print("[Env] pyarrow not installed — running in 100% offline zero-dependency mode (meta.pkl.gz).")


def _detect_gpu_flags():
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            name = torch.cuda.get_device_name(0)
            print(f"[GPU] Detected {name} ({vram_gb:.1f} GB VRAM)")
            return vram_gb >= 22.0
    except Exception:
        pass
    print("[GPU] No high-VRAM CUDA GPU detected; using --mmap safe mode.")
    return False


def main():
    parser = argparse.ArgumentParser(description="NExtIMS v2.0 End-to-End Pipeline Launcher")
    parser.add_argument("--nist-dir", type=str, default="data", help="Raw NIST17 data directory (flat or sharded)")
    parser.add_argument("--work-dir", type=str, default="paper_runs/v2_final", help="Working directory for caches & checkpoints")
    parser.add_argument("--workers", type=int, default=max(4, min(10, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--predict", type=str, default="", help="If set, run 2D De Novo prediction on this spectrum file")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    _check_pyarrow()
    py = sys.executable
    root = Path(args.work_dir)
    root.mkdir(parents=True, exist_ok=True)
    is_high_vram = _detect_gpu_flags()

    p2g_ckpt = root / "exp_peak2graph_inverse_v3" / "peak2graph_li_v3_best.pt"
    srmgt_ckpt = root / "exp_srmgt_forward" / "srmgt_forward_best.pt"
    sft_ckpt = root / "exp_rag_mol_editor" / "rag_mol_editor_best.pt"
    grpo_ckpt = root / "exp_rag_mol_editor" / "rag_mol_editor_grpo_best.pt"

    if args.predict:
        cmd = [
            py, "inverse_ms/elucidate_denovo_final.py",
            "--spectrum", args.predict,
            "--data-root", str(root),
            "--p2g-ckpt", str(p2g_ckpt),
            "--srmgt-ckpt", str(srmgt_ckpt),
            "--sft-ckpt", str(sft_ckpt),
            "--grpo-ckpt", str(grpo_ckpt),
            "--top-k", str(args.top_k),
        ]
        if not is_high_vram:
            cmd.append("--mmap")
        if args.out_json:
            cmd += ["--out-json", args.out_json]
        _run(cmd)
        return

    # ==================== Step 0: Cache Build ====================
    if not meta_exists(root / "cache_full"):
        _run([py, "inverse_ms/build_full_dataset.py", "--data-root", args.nist_dir, "--out-dir", str(root / "cache_full"), "--workers", str(args.workers)])
    else:
        print("[Skip] cache_full metadata already exists.")

    if not (root / "cache_fwd_countfp" / "count_fp_u8.npy").exists():
        _run([py, "inverse_ms/build_forward_countfp.py", "--cache-root", str(root), "--workers", str(args.workers)])
    else:
        print("[Skip] cache_fwd_countfp/count_fp_u8.npy already exists.")

    if not (root / "cache_fwd_countfp" / "extra_topo_fp_u8.npy").exists():
        _run([py, "inverse_ms/build_extra_topo_fp.py", "--nist-dir", args.nist_dir, "--cache-root", str(root), "--workers", str(args.workers)])
    else:
        print("[Skip] cache_fwd_countfp/extra_topo_fp_u8.npy already exists.")

    if not (root / "cache_srmgt" / "mol_m0.npy").exists():
        _run([py, "inverse_ms/build_srmgt_cache.py", "--cache-root", str(root), "--workers", str(args.workers)])
    else:
        print("[Skip] cache_srmgt/mol_m0.npy already exists.")

    # ==================== Stage 1: Peak2Graph-LI v3 (Inverse Retrieval) ====================
    if not p2g_ckpt.exists():
        cmd = [py, "inverse_ms/train_inverse_peak2graph_v3.py", "--data-root", str(root), "--out-dir", str(p2g_ckpt.parent), "--epochs", "40"]
        cmd += ["--batch-size", "384", "--bf16"] if is_high_vram else ["--batch-size", "256", "--mmap"]
        _run(cmd)
    else:
        print(f"[Skip] Stage 1 checkpoint exists: {p2g_ckpt}")

    # ==================== Stage 3: SR-MGT v1 (Final Pure-Forward Ranker) ====================
    if not srmgt_ckpt.exists():
        _run([py, "inverse_ms/train_srmgt_forward.py", "--data-root", str(root), "--out-dir", str(srmgt_ckpt.parent), "--epochs", "32"])
    else:
        print(f"[Skip] Stage 3 checkpoint exists: {srmgt_ckpt}")

    # ==================== Stage 2a: RAG-Mol-Editor SFT (20 ep) ====================
    if not sft_ckpt.exists():
        cmd = [
            py, "inverse_ms/train_rag_mol_editor.py",
            "--data-root", str(root),
            "--srmgt-ckpt", str(srmgt_ckpt),
            "--p2g-ckpt", str(p2g_ckpt),
            "--out-dir", str(sft_ckpt.parent),
            "--epochs", "20",
        ]
        cmd += ["--batch-size", "384", "--bf16"] if is_high_vram else ["--batch-size", "256", "--mmap"]
        _run(cmd)
    else:
        print(f"[Skip] Stage 2a SFT checkpoint exists: {sft_ckpt}")

    # ==================== Stage 2b: RAG-Mol-Editor GRPO (400 step) ====================
    if not grpo_ckpt.exists():
        cmd = [
            py, "inverse_ms/train_rag_mol_editor_grpo.py",
            "--data-root", str(root),
            "--srmgt-ckpt", str(srmgt_ckpt),
            "--p2g-ckpt", str(p2g_ckpt),
            "--sft-ckpt", str(sft_ckpt),
            "--out-dir", str(grpo_ckpt.parent),
            "--grpo-steps", "400",
        ]
        cmd += ["--bf16"] if is_high_vram else ["--mmap"]
        _run(cmd)
    else:
        print(f"[Skip] Stage 2b GRPO checkpoint exists: {grpo_ckpt}")

    print("\n=== All 3 Stages Complete! Ready for 2D Structure Prediction ===")
    print(f"Run: python inverse_ms/run_v2_pipeline.py --work-dir {root} --predict path/to/unknown.txt")


if __name__ == "__main__":
    main()
