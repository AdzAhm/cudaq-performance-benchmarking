"""
Experiment 1: how much accuracy does float32 cost, and what does it buy?

The same circuit is evolved in float32 and in float64 on the same target. Both
final states are copied to the host and compared:

    L2 error     ||psi32 - psi64||
    infidelity   1 - |<psi64|psi32>|^2
    max error    max_i |psi32_i - psi64_i|

and the evolution time (``cudaq.get_state``) is recorded for both. HEA depth is
swept to see how the error grows with gate count; the QFT is swept in size.
Rounding errors that add up like a random walk give L2 error ~ G^0.5, systematic
drift gives ~ G^1: the fitted exponent says which one CUDA-Q shows.

    python experiments/precision_accuracy.py            # GPU (nvidia target)
    python experiments/precision_accuracy.py --quick
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):  # works whether run as a script or imported
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import gate_counts, kernel_args, read_target_precision, resolve_target, set_target  # noqa: E402

from experiments._common import (  # noqa: E402
    DATA_DIR,
    FIG_DIR,
    Log,
    fit_power_law,
    load_runtime,
    log_print,
    median_time,
    pyplot,
    save_figure,
    save_json,
    state_errors,
    state_to_numpy,
    system_info,
)

NAME = "precision_accuracy"
PRESETS = {
    "gpu": {"target": "nvidia", "low": "float32", "high": "float64", "circuits": ["hea", "qft"],
            "qubits": [12, 16, 20, 24], "layers": [1, 2, 5, 10, 20, 50, 100, 200], "trials": 3},
    "cpu": {"target": "qpp-cpu", "low": "float64", "high": "float64", "circuits": ["hea", "qft"],
            "qubits": [6, 8, 10], "layers": [1, 2, 4], "trials": 2},
}
QUICK = {"qubits": [4, 6], "layers": [1, 2, 4], "trials": 1}
ERROR_THRESHOLDS = (1e-6, 1e-5, 1e-4)


def run(
    cq: Any,
    kernels: dict[str, Any],
    target: str = "nvidia",
    low: str = "float32",
    high: str = "float64",
    circuits: list[str] | None = None,
    qubits: list[int] | None = None,
    layers: list[int] | None = None,
    trials: int = 3,
    max_copy_qubits: int = 24,
    log: Log = log_print,
) -> dict[str, Any]:
    circuits = circuits or ["hea", "qft"]
    qubits = qubits or [12, 16, 20, 24]
    layers = layers or [1, 2, 5, 10, 20, 50, 100, 200]
    specs = {"low": resolve_target(target, low), "high": resolve_target(target, high)}
    actual: dict[str, str | None] = {}
    records = []

    configs = [(c, n, layer) for c in circuits for n in qubits for layer in (layers if c == "hea" else [None])]
    for circuit, n, layer in configs:
        depth = layer or 1
        args = kernel_args(circuit, n, depth)
        rec: dict[str, Any] = {"circuit": circuit, "qubits": n, "layers": layer,
                               "gates": gate_counts(circuit, n, depth)["total"]}
        states = {}
        for label, spec in specs.items():
            set_target(cq, spec)
            actual[label] = read_target_precision(cq) or spec.fixed_precision
            holder: dict[str, Any] = {}

            def evolve(holder=holder, kernel=kernels[circuit], n=n, args=args) -> None:
                holder["state"] = cq.get_state(kernel, n, *args)

            rec[f"time_{label}"], _ = median_time(evolve, trials)
            if n <= max_copy_qubits:
                states[label] = state_to_numpy(holder["state"], n)
            holder.clear()  # release the (possibly GPU-resident) state
        rec["speedup"] = rec["time_high"] / rec["time_low"] if rec["time_low"] > 0 else None
        if len(states) == 2:
            rec.update(state_errors(states["high"], states["low"]))
        records.append(rec)
        err = rec.get("l2_error")
        log(f"  {circuit} n={n} L={layer}: {rec['gates']} gates, speedup {rec['speedup']:.2f}x"
            + (f", L2 error {err:.2e}" if err is not None else ""))

    return {"experiment": NAME, "target": target,
            "precisions": {"low": low, "high": high, "low_actual": actual.get("low"),
                           "high_actual": actual.get("high")},
            "records": records}


def analyze(result: dict[str, Any]) -> dict[str, Any]:
    records = result.get("records", [])
    precisions = result.get("precisions", {})
    same_precision = precisions.get("low_actual") == precisions.get("high_actual")
    summary: dict[str, Any] = {"same_precision": same_precision, "configs": len(records)}

    with_error = [r for r in records if r.get("l2_error") is not None]
    if with_error:
        summary["max_l2_error"] = max(r["l2_error"] for r in with_error)
        summary["max_infidelity"] = max(r["infidelity"] for r in with_error)

    hea = [r for r in with_error if r["circuit"] == "hea"]
    fit = fit_power_law([r["gates"] for r in hea], [r["l2_error"] for r in hea]) if hea else None
    if fit and not same_precision:
        exponent, prefactor, r2 = fit
        summary["error_fit"] = {"exponent": exponent, "prefactor": prefactor, "r2": r2}
        summary["gates_until"] = {
            f"{eps:.0e}": (eps / prefactor) ** (1 / exponent) if exponent > 0 else math.inf
            for eps in ERROR_THRESHOLDS
        }

    speed: dict[str, Any] = {}
    for circuit in sorted({r["circuit"] for r in records}):
        rows = [r for r in records if r["circuit"] == circuit and r.get("speedup")]
        if not rows:
            continue
        largest = max(r["qubits"] for r in rows)
        top = [r["speedup"] for r in rows if r["qubits"] == largest]
        speed[circuit] = {"qubits": largest, "median_speedup": statistics.median(top),
                          "max_speedup": max(r["speedup"] for r in rows)}
    summary["speedup"] = speed
    return summary


def plot(result: dict[str, Any], fig_dir: Path = FIG_DIR) -> list[Path]:
    plt = pyplot()
    records = result.get("records", [])
    summary = analyze(result)
    written = []

    with_error = [r for r in records if r.get("l2_error")]
    if with_error:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        sizes = sorted({r["qubits"] for r in with_error})
        cmap = plt.get_cmap("viridis")
        for i, n in enumerate(sizes):
            color = cmap(i / max(1, len(sizes) - 1))
            for circuit, marker in (("hea", "o"), ("qft", "^")):
                rows = sorted((r for r in with_error if r["qubits"] == n and r["circuit"] == circuit),
                              key=lambda r: r["gates"])
                if rows:
                    ax.plot([r["gates"] for r in rows], [r["l2_error"] for r in rows], marker=marker,
                            color=color, ls="-" if circuit == "hea" else "none",
                            label=f"{circuit.upper()} {n} qubits")
        fit = summary.get("error_fit")
        if fit:
            xs = sorted({r["gates"] for r in with_error})
            ax.plot(xs, [fit["prefactor"] * x ** fit["exponent"] for x in xs], "k--", lw=1,
                    label=f"fit: error ∝ gates^{fit['exponent']:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Gates in the circuit")
        ax.set_ylabel("‖ψ₃₂ − ψ₆₄‖ (L2 error of the float32 state)")
        ax.set_title("How float32 rounding error grows with circuit size")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(fontsize=7, ncol=2)
        written.append(save_figure(fig, fig_dir / "precision_error_vs_gates.png"))

    timed = [r for r in records if r.get("speedup")]
    if timed:
        fig, ax = plt.subplots(figsize=(9, 5))
        for circuit, marker in (("hea", "o"), ("qft", "^")):
            rows = [r for r in timed if r["circuit"] == circuit]
            if not rows:
                continue
            if circuit == "hea":  # deepest HEA at each size
                deepest = max(r["layers"] for r in rows)
                rows = [r for r in rows if r["layers"] == deepest]
                label = f"HEA ({deepest} layers)"
            else:
                label = "QFT"
            rows.sort(key=lambda r: r["qubits"])
            ax.plot([r["qubits"] for r in rows], [r["speedup"] for r in rows], marker=marker, label=label)
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        ax.set_xlabel("Qubits")
        ax.set_ylabel("float64 time / float32 time (×)")
        ax.set_title("What float32 buys: evolution speedup over float64")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend()
        written.append(save_figure(fig, fig_dir / "precision_speedup.png"))
    return written


def main(argv: list[str] | None = None, profile: str = "gpu") -> Path:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", choices=PRESETS, default=profile)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    args = parser.parse_args(argv)
    params = {**PRESETS[args.profile], **(QUICK if args.quick else {})}

    cq, kernels = load_runtime()
    log_print(f"[{NAME}] {params}")
    result = run(cq, kernels, **params)
    result["system"] = system_info(getattr(cq, "__version__", "unknown"))
    result["profile"] = args.profile
    path = save_json(Path(args.data_dir) / f"{NAME}.json", result)
    plot(result, Path(args.fig_dir))
    log_print(f"[{NAME}] saved {path}")
    return path


if __name__ == "__main__":
    main()
