"""
One-Command End-to-End Launcher for NExtIMS v2.2 Final Architecture (ChemDiff-Editor + Plausibility-Guided GraphGA)
(PubChem-Free, Zero-Rule, Zero-Fixed-Ratio De Novo EI-MS Structure Elucidation — 61.50% Exact@1!).

3 Clean Stages (NO GRPO needed, 0 feature redundancy, 0 fixed fusion ratios):
  - Step 0 : Build NIST17 caches (supports flat data/NIST17.MSP & sharded data/*/NIST17.MSP)
  - Stage 1: Peak2Graph-LI v3 (40 ep, Inverse Seed Retrieval)
  - Stage 3: SR-MGT v1 (32 ep, Pure-Forward Final Physics Ranker)
  - Stage 2: ChemDiff-Editor (24 ep, 21.7M, Sparse Ion-Set + Pairwise Mass-Diff Attention Bias)

Usage (from NExtIMS repo root):
  # 1. Run full cache build + 3-stage training (auto-skips completed stages!):
  python inverse_ms/run_v2_pipeline.py --nist-dir data --work-dir paper_runs/v2_final

  # 2. Predict 2D chemical structures from an unknown GC-MS peak list (+ auto-render PNG/SVG/SDF!):
  python inverse_ms/run_v2_pipeline.py --work-dir paper_runs/v2_final --predict 302.txt --out-json paper_runs/v2_final/302_prediction.json
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _run(cmd):
    print("\n>>> Running:", " ".join(str(c) for c in cmd), flush=True)
    ret = subprocess.call([str(c) for c in cmd])
    if ret != 0:
        raise SystemExit(f"Command failed with exit code {ret}: {' '.join(str(c) for c in cmd)}")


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
    parser = argparse.ArgumentParser(description="NExtIMS v2.2 End-to-End Pipeline Launcher (ChemDiff-Editor + Plausibility Critic)")
    parser.add_argument("--nist-dir", type=str, default="data", help="Raw NIST17 data directory (flat or sharded)")
    parser.add_argument("--work-dir", type=str, default="paper_runs/v2_final", help="Working directory for caches & checkpoints")
    parser.add_argument("--workers", type=int, default=max(4, min(10, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--predict", type=str, default="", help="If set, run 2D De Novo prediction (+ auto PNG/SVG/SDF render)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--no-render", action="store_true", help="Skip automatic 2D PNG/SVG/SDF rendering after --predict")
    args = parser.parse_args()

    py = sys.executable
    root = Path(args.work_dir)
    root.mkdir(parents=True, exist_ok=True)
    is_high_vram = _detect_gpu_flags()

    p2g_ckpt = root / "exp_peak2graph_inverse_v3" / "peak2graph_li_v3_best.pt"
    srmgt_ckpt = root / "exp_srmgt_forward" / "srmgt_forward_best.pt"
    editor_ckpt = root / "exp_chemdiff_editor" / "chemdiff_editor_best.pt"

    if args.predict:
        out_json = args.out_json or str(root / f"{Path(args.predict).stem}_prediction_result.json")
        cmd = [
            py, "inverse_ms/elucidate_denovo_final.py",
            "--spectrum", args.predict,
            "--data-root", str(root),
            "--p2g-ckpt", str(p2g_ckpt),
            "--srmgt-ckpt", str(srmgt_ckpt),
            "--editor-ckpt", str(editor_ckpt),
            "--top-k", str(args.top_k),
            "--out-json", out_json,
        ]
        if not is_high_vram:
            cmd.append("--mmap")
        _run(cmd)
        if not args.no_render and Path("inverse_ms/render_predicted_2d.py").exists():
            _run([py, "inverse_ms/render_predicted_2d.py", "--json", out_json, "--top-k", str(args.top_k)])
        return

    # ==================== Step 0: Cache Build ====================
    if not (root / "cache_full" / "meta.parquet").exists():
        _run([py, "inverse_ms/build_full_dataset.py", "--data-root", args.nist_dir, "--out-dir", str(root / "cache_full"), "--workers", str(args.workers)])
    else:
        print("[Skip] cache_full/meta.parquet already exists.")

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

    # ==================== Stage 2: ChemDiff-Editor (24 ep, 21.7M, Zero Redundancy!) ====================
    if not editor_ckpt.exists():
        cmd = [
            py, "inverse_ms/train_chemdiff_editor.py",
            "--data-root", str(root),
            "--srmgt-ckpt", str(srmgt_ckpt),
            "--p2g-ckpt", str(p2g_ckpt),
            "--out-dir", str(editor_ckpt.parent),
            "--epochs", "24",
            "--lr", "6e-4",
        ]
        cmd += ["--batch-size", "384", "--bf16"] if is_high_vram else ["--batch-size", "256", "--mmap"]
        _run(cmd)
    else:
        print(f"[Skip] Stage 2 ChemDiff-Editor checkpoint exists: {editor_ckpt}")

    print("\n=== All 3 Stages Complete! Ready for 2D Structure Prediction ===")
    print(f"Run: python inverse_ms/run_v2_pipeline.py --work-dir {root} --predict path/to/unknown.txt")


if __name__ == "__main__":
    main()
