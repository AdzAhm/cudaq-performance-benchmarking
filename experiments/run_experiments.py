"""
Run the research experiments and rebuild docs/REPORT.md.

    python experiments/run_experiments.py                      # everything, GPU profile (~1 hour on a T4)
    python experiments/run_experiments.py --quick              # tiny sizes, a few minutes
    python experiments/run_experiments.py --only precision roofline
    python experiments/run_experiments.py --profile cpu        # CPU-only machines (no GPU targets)

Experiments:
  precision  float32 vs float64: error growth and speedup         (experiments/precision_accuracy.py)
  roofline   bandwidth vs hardware peak, fusion sweep, runtime model (experiments/roofline.py)
  crossover  state vector vs tensor networks, with entanglement      (experiments/method_crossover.py)
  sampling   where sample() time goes: shots vs evolution            (experiments/sampling_scaling.py)

The GPU profile also runs the roofline on qpp-cpu, so CPU and GPU efficiency
can be compared on the same machine. A failing experiment is reported and the
rest still run.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):  # works whether run as a script or imported
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import missing_gpu_message, query_gpus  # noqa: E402

from experiments import make_report, method_crossover, precision_accuracy, roofline, sampling_scaling  # noqa: E402
from experiments._common import DATA_DIR, FIG_DIR, REPORT_PATH  # noqa: E402

EXPERIMENTS = ("precision", "roofline", "crossover", "sampling")


def plan(only: list[str], profile: str) -> list[tuple[str, object, str]]:
    """``(label, main function, profile)`` steps to run, in order."""
    steps = []
    for name in only:
        if name == "precision":
            steps.append(("precision", precision_accuracy.main, profile))
        elif name == "roofline":
            steps.append((f"roofline ({profile})", roofline.main, profile))
            if profile == "gpu":
                steps.append(("roofline (cpu)", roofline.main, "cpu"))
        elif name == "crossover":
            steps.append(("crossover", method_crossover.main, profile))
        elif name == "sampling":
            steps.append(("sampling", sampling_scaling.main, profile))
    return steps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the research experiments and write docs/REPORT.md")
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--profile", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--quick", action="store_true", help="Tiny sizes to check the setup")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    parser.add_argument("--report", default=str(REPORT_PATH))
    parser.add_argument("--allow-missing-gpu", action="store_true",
                        help="Run the GPU profile even if no GPU is detected (GPU parts will fail)")
    return parser


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    if args.profile == "gpu" and not args.allow_missing_gpu:
        problem = missing_gpu_message(["nvidia", "tensornet", "tensornet-mps"], query_gpus())
        if problem:
            problem = problem.replace("pass --targets qpp-cpu (and --noise-targets density-matrix-cpu)",
                                      "use --profile cpu")
            print(f"\n[ERROR] {problem}", flush=True)
            return {"done": [], "failed": [("GPU check", problem)], "report": None}

    common = ["--data-dir", args.data_dir, "--fig-dir", args.fig_dir] + (["--quick"] if args.quick else [])
    done, failed = [], []
    for label, entry, profile in plan(args.only, args.profile):
        print(f"\n=== {label} ===", flush=True)
        start = time.perf_counter()
        try:
            entry([*common, "--profile", profile])
            done.append(label)
            print(f"=== {label}: done in {time.perf_counter() - start:.0f}s ===", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep going with the other experiments
            traceback.print_exc()
            failed.append((label, str(exc)))

    report = make_report.build(Path(args.data_dir), Path(args.fig_dir), Path(args.report))
    print(f"\nReport: {report}")
    for label in done:
        print(f"  ok     {label}")
    for label, error in failed:
        print(f"  FAILED {label}: {error}")
    return {"done": done, "failed": failed, "report": report}


if __name__ == "__main__":
    sys.exit(1 if main()["failed"] else 0)
