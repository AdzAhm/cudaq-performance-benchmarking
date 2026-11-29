# ruff: noqa: F821 - h, cx, rx, ry, rz, r1 are CUDA-Q kernel builtins resolved by the kernel compiler
"""
CPU vs GPU scaling benchmark for CUDA-Q simulators.

Usage:
    python benchmarks/hybrid_scaling_test.py --config config.yaml
    python benchmarks/hybrid_scaling_test.py --targets qpp-cpu nvidia --max-qubits 24 --precision fp32

Results are written to ``data/benchmark_results_<precision>[_<mode>].json``.
All logic other than the kernels lives in ``bench_core`` so it can be tested
without CUDA-Q.

Note: no ``from __future__ import annotations`` here. CUDA-Q inspects kernel
signatures, and postponed (string) annotations can confuse that.
"""

import argparse
import json
import os
import sys
from typing import Any

import cudaq
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bench_core import (  # noqa: E402 - path set up above
    KNOWN_CIRCUITS,
    build_output_path,
    build_payload,
    collect_system_info,
    query_gpus,
    resolve_settings,
    run_suite,
)


# 1. GHZ state: H on qubit 0, then a CNOT chain. Shallow, maximally entangled baseline.
@cudaq.kernel
def ghz_circuit(qubit_count: int):
    q = cudaq.qvector(qubit_count)
    h(q[0])
    for i in range(1, qubit_count):
        cx(q[i - 1], q[i])


# 2. Hardware-efficient ansatz: `layers` repetitions of RX/RZ on every qubit followed by a
#    CNOT ladder. This is the building block of VQE/QAOA-style variational circuits.
@cudaq.kernel
def hea_circuit(qubit_count: int, layers: int):
    q = cudaq.qvector(qubit_count)
    for _layer in range(layers):
        for i in range(qubit_count):
            rx(1.57, q[i])
            rz(0.78, q[i])
        for i in range(qubit_count - 1):
            cx(q[i], q[i + 1])


# 3. Quantum Fourier transform: H plus controlled phase rotations between every qubit pair,
#    so the gate count grows as n^2/2. angles[k] = pi / 2^k is computed on the host.
#    The input is first rotated by RY(prep[i]): on |0...0> every control is |0>, the
#    phases do nothing and the circuit would produce no entanglement at all.
#    The final bit-reversal swaps are left out: they only relabel qubits.
@cudaq.kernel
def qft_circuit(qubit_count: int, angles: list[float], prep: list[float]):
    q = cudaq.qvector(qubit_count)
    for i in range(qubit_count):
        ry(prep[i], q[i])
    for i in range(qubit_count):
        h(q[i])
        for j in range(i + 1, qubit_count):
            r1.ctrl(angles[j - i], q[j], q[i])


KERNELS = {"ghz": ghz_circuit, "hea": hea_circuit, "qft": qft_circuit}


def load_config(config_path: str) -> dict[str, Any]:
    """Return the ``benchmarks`` section of a YAML config, or ``{}`` if the file is missing."""
    if not os.path.exists(config_path):
        return {}
    with open(config_path, encoding="utf-8") as fh:
        return (yaml.safe_load(fh) or {}).get("benchmarks", {}) or {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CUDA-Q CPU vs GPU scaling benchmark")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML config (default: config.yaml)")
    parser.add_argument("--min-qubits", type=int, help="Smallest qubit count")
    parser.add_argument("--max-qubits", type=int, help="Largest qubit count")
    parser.add_argument("--step", type=int, help="Qubit count step")
    parser.add_argument("--shots", type=int, help="Measurement shots per trial")
    parser.add_argument("--num-trials", type=int, help="Timed trials per qubit count")
    parser.add_argument("--warmup-runs", type=int, help="Untimed warm-up runs per qubit count")
    parser.add_argument(
        "--time-budget", type=float, help="Stop scaling a target once its median trial exceeds this many seconds"
    )
    parser.add_argument("--precision", help="float32/fp32 or float64/fp64")
    parser.add_argument("--targets", nargs="+", help="CUDA-Q targets, e.g. qpp-cpu nvidia nvidia-mqpu")
    parser.add_argument("--circuits", nargs="+", choices=KNOWN_CIRCUITS, help="Circuits to benchmark")
    parser.add_argument("--hea-layers", type=int, help="Number of layers in the HEA circuit")
    parser.add_argument("--qubits", type=int, nargs="+", help="Explicit qubit counts (overrides min/max/step)")
    parser.add_argument("--noise", type=float, help="Depolarizing probability per gate (0 disables noise)")
    parser.add_argument(
        "--evolution-only",
        action="store_true",
        help="Time state-vector evolution only (cudaq.get_state), excluding measurement sampling",
    )
    parser.add_argument("--output", help="Base output path; precision/mode suffixes are added automatically")
    return parser


def main(argv: list[str] | None = None) -> str:
    args = build_parser().parse_args(argv)
    settings = resolve_settings(vars(args), load_config(args.config))
    output_path = build_output_path(
        settings.output_file, settings.precision, settings.evolution_only, settings.noise_probability
    )

    rank = cudaq.mpi.rank() if cudaq.mpi.is_initialized() else 0
    is_root = rank == 0

    def log(msg: str) -> None:
        if is_root:
            print(msg, flush=True)

    if settings.noisy:
        mode = f"sampling with depolarizing noise p={settings.noise_probability}"
    elif settings.evolution_only:
        mode = "state evolution only (cudaq.get_state)"
    else:
        mode = f"full sampling ({settings.shots} shots)"

    gpus = query_gpus()
    log("CUDA-Q scaling benchmark")
    log(f"  cudaq {getattr(cudaq, '__version__', 'unknown')}, GPUs: {[g['name'] for g in gpus] or 'none'}")
    log(f"  precision {settings.precision}, mode: {mode}")
    log(
        f"  qubits {settings.min_qubits}..{settings.max_qubits} step {settings.step}, "
        f"{settings.num_trials} trials, {settings.warmup_runs} warm-up, time budget {settings.time_budget_s:g}s"
    )

    results, target_info, skipped = run_suite(cudaq, KERNELS, settings, gpus, log)

    if is_root:
        system = collect_system_info(getattr(cudaq, "__version__", "unknown"), gpus)
        payload = build_payload(settings, results, target_info, skipped, system)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        log(f"\n[SUCCESS] Results exported to {output_path}")
        if not results:
            log("[WARNING] No target produced results; see 'skipped' in the output file.")
    return output_path


if __name__ == "__main__":
    main()
