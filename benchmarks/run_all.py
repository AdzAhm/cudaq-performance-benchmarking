"""
Run the full benchmark matrix and regenerate every chart in one go.

    python benchmarks/run_all.py            # everything below, using config.yaml
    python benchmarks/run_all.py --quick    # tiny sweep to check the setup works (about a minute)

Runs, in order:
  1. float64 sampling      -> data/benchmark_results_float64.json
  2. float32 sampling      -> data/benchmark_results_float32.json
  3. float64 evolution     -> data/benchmark_results_float64_evolution.json
  4. float64 noisy         -> data/benchmark_results_float64_noise<p>.json  (noise-capable targets only)
then plots all of them (plus the sampling-overhead chart from runs 1 and 3).

A run that fails is reported and skipped; the others still run.
"""

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hybrid_scaling_test  # noqa: E402 - imports cudaq
import plot_results  # noqa: E402
from bench_core import BenchmarkSettings, missing_gpu_message, query_gpus  # noqa: E402

QUICK_ARGS = ["--min-qubits", "2", "--max-qubits", "8", "--num-trials", "2", "--shots", "100"]


def build_runs(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    common = ["--config", args.config, "--output", os.path.join(args.results_dir, "benchmark_results.json")]
    if args.quick:
        common += QUICK_ARGS
    # Sweep overrides apply to every run (later flags win over --quick).
    for flag in ("time_budget", "num_trials", "shots"):
        value = getattr(args, flag)
        if value is not None:
            common += [f"--{flag.replace('_', '-')}", str(value)]
    targets = ["--targets", *args.targets] if args.targets else []
    # --max-qubits only applies to the noiseless runs: the noisy run has its own cap.
    noiseless = common + targets + (["--max-qubits", str(args.max_qubits)] if args.max_qubits else [])

    runs = [("float64 sampling", noiseless + ["--precision", "fp64"])]
    if not args.skip_fp32:
        runs.append(("float32 sampling", noiseless + ["--precision", "fp32"]))
    runs.append(("float64 evolution only", noiseless + ["--precision", "fp64", "--evolution-only"]))
    if not args.skip_noise:
        noisy = common + ["--precision", "fp64", "--noise", str(args.noise), "--targets", *args.noise_targets]
        if not args.quick:
            noisy += ["--max-qubits", str(args.noise_max_qubits)]
        runs.append((f"float64 noisy (p={args.noise})", noisy))
    return runs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full benchmark matrix and plot the results")
    parser.add_argument("--config", default="config.yaml", help="Benchmark config (default: config.yaml)")
    parser.add_argument("--quick", action="store_true", help="Tiny sweep (2-8 qubits, 2 trials) to test the setup")
    parser.add_argument("--targets", nargs="+", help="Override the config's targets for the noiseless runs")
    parser.add_argument("--max-qubits", type=int, help="Largest qubit count for the noiseless runs")
    parser.add_argument("--time-budget", type=float, help="Stop a target once its median exceeds this (seconds)")
    parser.add_argument("--num-trials", type=int, help="Timed trials per point")
    parser.add_argument("--shots", type=int, help="Measurement shots per trial")
    parser.add_argument(
        "--noise-targets", nargs="+", default=["density-matrix-cpu", "nvidia"],
        help="Targets for the noisy run (default: density-matrix-cpu nvidia)",
    )
    parser.add_argument("--noise", type=float, default=0.005, help="Depolarizing probability for the noisy run")
    parser.add_argument(
        "--noise-max-qubits", type=int, default=12,
        help="Largest qubit count for the noisy run; density matrices grow as 4^n (default: 12)",
    )
    parser.add_argument("--skip-fp32", action="store_true", help="Skip the float32 run")
    parser.add_argument("--skip-noise", action="store_true", help="Skip the noisy run")
    parser.add_argument("--no-plots", action="store_true", help="Only collect data")
    parser.add_argument("--results-dir", default="data", help="Where result JSON files go (default: data)")
    parser.add_argument("--reports-dir", default="reports", help="Where charts go (default: reports)")
    parser.add_argument(
        "--allow-missing-gpu", action="store_true",
        help="Run even if GPU targets are requested but no GPU is detected (they will be skipped)",
    )
    return parser


def gpu_check(args: argparse.Namespace) -> str | None:
    """Refuse to start an hour of runs whose GPU targets can only be skipped."""
    if args.allow_missing_gpu:
        return None
    targets = list(args.targets or hybrid_scaling_test.load_config(args.config).get("targets")
                   or BenchmarkSettings().targets)
    if not args.skip_noise:
        targets += list(args.noise_targets)
    return missing_gpu_message(targets, query_gpus())


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    problem = gpu_check(args)
    if problem:
        print(f"\n[ERROR] {problem}", flush=True)
        return {"outputs": [], "charts": [], "failures": [("GPU check", problem)]}
    outputs, failures = [], []

    for label, run_args in build_runs(args):
        print(f"\n=== {label} ===", flush=True)
        start = time.perf_counter()
        try:
            outputs.append(os.path.abspath(hybrid_scaling_test.main(run_args)))
            print(f"=== {label}: done in {time.perf_counter() - start:.0f}s ===", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep going with the remaining runs
            traceback.print_exc()
            failures.append((label, str(exc)))

    charts = []
    if outputs and not args.no_plots:
        print("\n=== charts ===", flush=True)
        charts = plot_results.main(["--input", *outputs, "--output-dir", os.path.abspath(args.reports_dir)])

    print("\nSummary")
    for path in outputs:
        print(f"  data   {path}")
    print(f"  charts {len(charts)} written to {args.reports_dir}" if charts else "  charts none")
    for label, error in failures:
        print(f"  FAILED {label}: {error}")
    return {"outputs": outputs, "charts": charts, "failures": failures}


if __name__ == "__main__":
    result = main()
    sys.exit(1 if result["failures"] else 0)
