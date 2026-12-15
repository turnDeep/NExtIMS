"""
One-Command End-to-End Launcher for NExtIMS v3.1 Final Architecture
(Spec2FormulaNet + ChimeraMolSynthesizer + RegioPlausibleExplorer + v3.1 noFloor Pairwise Reranker).

Verified Performance (0% PubChem, 0 Domain Rules, 0 Fixed Multi-Model Ratios, Audit-Patched):
  - Standard Unseen 400 : Exact@1 = 64.25% (Pure v1: 64.00%) | Formula@1 = 86.00% | PoolRecall = 73.50%
  - Double-Unseen 400   : NeuPool = 58.75% | FinPool = 64.75% | Formula@1 = 74.25% | MACCS = 0.8380
  - Real Shimadzu GC-MS : HHCH #1 EXACT MATCH | delta9-THCO #4 EXACT MATCH (Top-5 all C23H32O3)

Usage (from NExtIMS repo root):
  # 1. Run full cache build + NExtIMS v3.0 training (auto-skips completed stages!):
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


def _detect_gpu_tier():
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            name = torch.cuda.get_device_name(0)
            print(f"[GPU] Detected {name} ({vram_gb:.1f} GB VRAM)")
            if vram_gb >= 22.0:
                return "high"
            if vram_gb >= 10.0:
                return "mid"
            return "low"
    except Exception:
        pass
    print("[GPU] No CUDA GPU detected; using low-VRAM safe mode.")
    return "low"


def main():
    parser = argparse.ArgumentParser(description="NExtIMS v3.1 End-to-End Pipeline Launcher")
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
    tier = _detect_gpu_tier()

    p2g_ckpt = root / "exp_peak2graph_inverse_v3" / "peak2graph_li_v3_best.pt"
    srmgt_ckpt = root / "exp_srmgt_forward" / "srmgt_forward_best.pt"
    srmgt_v2_ckpt = root / "exp_srmgt_v2" / "srmgt_v2_best.pt"
    v3_dir = root / "exp_nextims_v3"
    s2f_ckpt = v3_dir / "v3_spec2formula_best.pt"
    chimera_ckpt = v3_dir / "v3_chimera_synthesizer_best.pt"

    if args.predict:
        out_json = args.out_json or str(root / f"{Path(args.predict).stem}_prediction_result.json")
        cmd = [
            py, "inverse_ms/elucidate_denovo_final.py",
            "--spectrum", args.predict,
            "--data-root", str(root),
            "--p2g-ckpt", str(p2g_ckpt),
            "--srmgt-ckpt", str(srmgt_ckpt),
            "--s2f-ckpt", str(s2f_ckpt),
            "--chimera-ckpt", str(chimera_ckpt),
            "--top-k", str(args.top_k),
            "--out-json", out_json,
        ]
        if srmgt_v2_ckpt.exists():
            cmd += ["--srmgt-v2-ckpt", str(srmgt_v2_ckpt)]
        if tier != "high":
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

    # ==================== Stage 1: Peak2Graph-LI v3 (Inverse Seed Retrieval) ====================
    if not p2g_ckpt.exists():
        cmd = [py, "inverse_ms/train_inverse_peak2graph_v3.py", "--data-root", str(root), "--out-dir", str(p2g_ckpt.parent), "--epochs", "40"]
        cmd += ["--batch-size", "384", "--bf16"] if tier == "high" else ["--batch-size", "256", "--mmap"]
        _run(cmd)
    else:
        print(f"[Skip] Stage 1 checkpoint exists: {p2g_ckpt}")

    # ==================== Stage 3: SR-MGT v1 (Pure-Forward Physics Ranker) ====================
    if not srmgt_ckpt.exists():
        _run([py, "inverse_ms/train_srmgt_forward.py", "--data-root", str(root), "--out-dir", str(srmgt_ckpt.parent), "--epochs", "32"])
    else:
        print(f"[Skip] Stage 3 checkpoint exists: {srmgt_ckpt}")

    # ==================== Stage 2 (v3.0): Spec2FormulaNet (18 ep) + ChimeraMolSynthesizer (18 ep) ====================
    if not s2f_ckpt.exists() or not chimera_ckpt.exists():
        cmd = [
            py, "inverse_ms/train_nextims_v3_from_scratch.py",
            "--data-root", str(root),
            "--p2g-ckpt", str(p2g_ckpt),
            "--srmgt-v1-ckpt", str(srmgt_ckpt),
            "--out-dir", str(v3_dir),
            "--s2f-epochs", "18",
            "--chimera-epochs", "18",
            "--train-only",
        ]
        if tier == "high":
            cmd += ["--s2f-bs", "512", "--chimera-bs", "320", "--bf16"]
        elif tier == "mid":
            cmd += ["--s2f-bs", "256", "--chimera-bs", "192", "--mmap"]
        else:
            cmd += ["--s2f-bs", "128", "--chimera-bs", "48", "--grad-accum", "4", "--mmap"]
        _run(cmd)
    else:
        print(f"[Skip] NExtIMS v3.0 checkpoints exist: {s2f_ckpt} & {chimera_ckpt}")

    print("\n=== All NExtIMS v3.0 Stages Complete! Ready for 2D Structure Prediction ===")
    print(f"Run: python inverse_ms/run_v2_pipeline.py --work-dir {root} --predict path/to/unknown.txt")


if __name__ == "__main__":
    main()
