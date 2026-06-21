"""subregion-separation end-to-end pipeline.

Runs frequency collection (optional), model evaluation, and figure generation
in a single command. Requires a GPU for model evaluation; plotting works on CPU.

Typical use — reproduce all figures from pre-computed result files:
    python scripts/full_eval.py --plots-only

Run everything from scratch (GPU required, models downloaded from HuggingFace):
    python scripts/full_eval.py

Include Wikipedia frequency collection (adds ~5 min of API calls):
    python scripts/full_eval.py --collect-frequency

Use custom models:
    python scripts/full_eval.py \\
        --models google/gemma-2-2b-it meta-llama/Llama-3.1-8B-Instruct \\
        --output-names gemma-2b llama-3.1-8b
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parent


def _run(cmd: list[str]) -> int:
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"  FAILED (exit {rc})")
    return rc


def main():
    parser = argparse.ArgumentParser(
        description="subregion-separation end-to-end pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--models", nargs="+",
                        default=["google/gemma-2-2b-it",
                                 "meta-llama/Llama-3.1-8B-Instruct",
                                 "Qwen/Qwen2.5-7B-Instruct"],
                        help="HuggingFace model IDs to evaluate (default: the three paper models)")
    parser.add_argument("--output-names", nargs="+",
                        default=["gemma-2b", "llama-3.1-8b", "qwen-2.5-7b"],
                        help="Output file stems, one per model (no .pt extension)")
    parser.add_argument("--results-dir", default="results/",
                        help="Directory for .pt files and frequency JSON (default: results/)")
    parser.add_argument("--figures-dir", default="figures/",
                        help="Directory for figures and report.html (default: figures/)")
    parser.add_argument("--collect-frequency", action="store_true",
                        help="Fetch Wikipedia frequency data before plotting (~5 min, cached)")
    parser.add_argument("--plots-only", action="store_true",
                        help="Skip evaluation; regenerate figures + HTML from existing .pt files")
    parser.add_argument("--force", action="store_true",
                        help="Re-run evaluation even if the .pt file already exists")
    parser.add_argument("--pooling", default="last", choices=["last", "mean"],
                        help="Activation pooling strategy (default: last)")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="Load models in 4-bit quantization (lower VRAM requirement)")
    args = parser.parse_args()

    py = sys.executable
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Frequency data ─────────────────────────────────────────────────────
    if args.collect_frequency and not args.plots_only:
        rc = _run([py, str(SCRIPTS / "compute_frequency.py"),
                   "--output-dir", str(results_dir)])
        if rc != 0:
            print("  Warning: frequency collection failed — scatter plots may be empty.")

    # ── 2. Model evaluation ───────────────────────────────────────────────────
    if not args.plots_only:
        if len(args.models) != len(args.output_names):
            print(f"Error: --models ({len(args.models)}) and --output-names "
                  f"({len(args.output_names)}) must have the same number of entries.")
            sys.exit(1)

        for model_id, name in zip(args.models, args.output_names):
            out_path = results_dir / f"{name}.pt"
            if out_path.exists() and not args.force:
                print(f"\nSkipping {model_id} — {out_path} exists  (--force to re-run)")
                continue
            cmd = [py, str(SCRIPTS / "run_eval.py"),
                   "--model", model_id,
                   "--output", str(out_path),
                   "--pooling", args.pooling]
            if args.load_in_4bit:
                cmd.append("--load-in-4bit")
            _run(cmd)

    # ── 3. Figures + HTML ─────────────────────────────────────────────────────
    rc = _run([py, str(SCRIPTS / "plot.py"),
               "--results-dir", str(results_dir),
               "--output-dir", str(args.figures_dir)])

    if rc == 0:
        report = Path(args.figures_dir) / "report.html"
        if report.exists():
            print(f"\n{'='*60}")
            print(f"  Report ready → {report.resolve()}")
            print(f"{'='*60}")


if __name__ == "__main__":
    main()
