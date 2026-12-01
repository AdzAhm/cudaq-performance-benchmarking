"""
Experiment 2: how close does simulation get to the hardware limit, and can we
predict its runtime?

State-vector simulation is memory-bound: applying one gate streams the whole
state through memory once (read + write), so a gate should cost about

    2 * state_bytes / memory_bandwidth.

The time per gate is measured as the *slope* of evolution time against gate
count (HEA at several depths, same size). The slope cancels fixed costs such as
qubit allocation and JIT compilation. ``2 * state_bytes / slope`` is then the
achieved ("effective") bandwidth, compared with the hardware's peak.

With gate fusion several gates share one pass, so the effective bandwidth can
exceed the peak. Sweeping ``CUDAQ_FUSION_MAX_QUBITS`` (each level runs in its own
process, because CUDA-Q reads it at start-up) shows what fusion buys.

Finally, a two-parameter model fitted on HEA only,

    t = fixed_cost(n) + gates * 2 * state_bytes / bandwidth,

predicts GHZ and QFT runtimes it never saw; the prediction error says whether
gate count and state size alone explain the runtime.

    python experiments/roofline.py                  # GPU: nvidia target + fusion sweep
    python experiments/roofline.py --profile cpu    # qpp-cpu, no fusion
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):  # works whether run as a script or imported
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import (  # noqa: E402
    gate_counts,
    kernel_args,
    normalize_precision,
    query_gpus,
    read_target_precision,
    resolve_target,
    set_target,
    state_memory_bytes,
)

from experiments._common import (  # noqa: E402
    DATA_DIR,
    FIG_DIR,
    Log,
    fit_line,
    load_runtime,
    log_print,
    lookup_peak_bandwidth,
    measure_gpu_bandwidth,
    measure_host_bandwidth,
    median_time,
    pyplot,
    save_figure,
    save_json,
    system_info,
)

NAME = "roofline"
MARKER = "ROOFLINE_JSON:"
FUSION_ENV = "CUDAQ_FUSION_MAX_QUBITS"
PRESETS = {
    # CUDAQ_FUSION_MAX_QUBITS must be a positive integer (CUDA-Q 0.15 rejects 0), so the
    # least fusion possible is 1: consecutive single-qubit gates on the same qubit merge.
    "gpu": {"target": "nvidia", "precision": "float64", "qubits": [16, 18, 20, 22, 24, 26],
            "layers": [1, 2, 4, 8], "validate": ["ghz", "qft"],
            "fusion_levels": ["auto", "1", "2", "3", "4", "5", "6"], "trials": 3, "time_budget_s": 60.0},
    "cpu": {"target": "qpp-cpu", "precision": "float64", "qubits": [8, 10, 12, 14, 16],
            "layers": [1, 2, 3], "validate": ["ghz", "qft"], "fusion_levels": ["auto"],
            "trials": 3, "time_budget_s": 20.0},
}
QUICK = {"qubits": [4, 6], "layers": [1, 2], "trials": 1}
# States at least this big are past caches and launch overheads: the model's regime.
MEMORY_BOUND_BYTES = 64 * 1024**2


# ─── Measurement (runs inside a worker process) ─────────────────────


def measure(
    cq: Any,
    kernels: dict[str, Any],
    target: str,
    precision: str,
    qubits: list[int],
    layers: list[int],
    validate: list[str],
    trials: int,
    time_budget_s: float,
    log: Log = log_print,
) -> dict[str, Any]:
    """Evolution times for HEA at every (size, depth) and for the validation circuits."""
    spec = resolve_target(target, precision)
    set_target(cq, spec)
    actual = read_target_precision(cq) or spec.fixed_precision or normalize_precision(precision)
    gpus = query_gpus()
    limit = int(gpus[0]["memory_bytes"] * 0.8) if spec.is_gpu and gpus and gpus[0].get("memory_bytes") else None

    def timed(circuit: str, n: int, depth: int = 1) -> float:
        args = kernel_args(circuit, n, depth)
        seconds, _ = median_time(lambda: cq.get_state(kernels[circuit], n, *args), trials)
        return seconds

    hea: dict[str, dict[str, float]] = {}
    validation: dict[str, dict[str, float]] = {c: {} for c in validate}
    stopped = None
    for n in qubits:
        if limit is not None and state_memory_bytes(n, actual) > limit:
            stopped = f"{n} qubits does not fit in GPU memory"
            break
        hea[str(n)] = {str(layer): timed("hea", n, layer) for layer in layers}
        for circuit in validate:
            validation[circuit][str(n)] = timed(circuit, n)
        slowest = max([*hea[str(n)].values(), *(validation[c][str(n)] for c in validate)])
        log(f"  n={n}: slowest run {slowest * 1e3:.1f} ms")
        if slowest > time_budget_s:
            stopped = f"time budget: {slowest:.1f}s at {n} qubits"
            break
    return {"precision": actual, "hea": hea, "validation": validation, "stopped_early": stopped,
            "cudaq_version": getattr(cq, "__version__", "unknown")}


def _worker_command(params: dict[str, Any]) -> list[str]:
    return [
        sys.executable, str(Path(__file__).resolve()), "--worker",
        "--target", params["target"], "--precision", params["precision"],
        "--qubits", *map(str, params["qubits"]), "--layers", *map(str, params["layers"]),
        "--validate", *params["validate"], "--trials", str(params["trials"]),
        "--time-budget", str(params["time_budget_s"]),
    ]


def _run_worker(level: str, params: dict[str, Any], log: Log) -> dict[str, Any]:
    env = os.environ.copy()
    if level == "auto":
        env.pop(FUSION_ENV, None)
    else:
        env[FUSION_ENV] = level
    log(f"[{NAME}] fusion level {level}: starting worker")
    proc = subprocess.run(_worker_command(params), env=env, capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER):])
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
    log(f"[{NAME}] fusion level {level} failed: {' | '.join(tail)}")
    return {"error": " | ".join(tail) or f"exit code {proc.returncode}"}


def peak_bandwidth(target: str) -> dict[str, Any] | None:
    """Reference bandwidth: measured copy speed when possible, vendor spec otherwise."""
    if not target.startswith(("nvidia", "tensornet")):
        return {"gbs": measure_host_bandwidth(), "source": "measured host memory copy (NumPy)"}
    gpus = query_gpus()
    spec = lookup_peak_bandwidth(gpus[0]["name"]) if gpus else None
    measured = measure_gpu_bandwidth()
    if measured:
        return {"gbs": measured, "source": "measured device memory copy (CuPy)", "spec_gbs": spec}
    if spec:
        return {"gbs": spec, "source": "vendor spec sheet", "spec_gbs": spec}
    return None


def run(
    target: str,
    precision: str,
    qubits: list[int],
    layers: list[int],
    validate: list[str],
    fusion_levels: list[str],
    trials: int,
    time_budget_s: float,
    in_process: bool = False,
    runtime: tuple[Any, dict[str, Any]] | None = None,
    log: Log = log_print,
) -> dict[str, Any]:
    params = {"target": target, "precision": precision, "qubits": qubits, "layers": layers,
              "validate": validate, "trials": trials, "time_budget_s": time_budget_s}
    levels: dict[str, Any] = {}
    for level in fusion_levels:
        if in_process:
            if level != "auto":
                log(f"[{NAME}] in-process mode cannot change fusion; skipping level {level}")
                continue
            cq, kernels = runtime or load_runtime()
            levels["auto"] = measure(cq, kernels, log=log, **params)
        else:
            levels[str(level)] = _run_worker(str(level), params, log)
    return {"experiment": NAME, **params, "fusion_levels": fusion_levels,
            "peak_bandwidth": peak_bandwidth(target), "levels": levels}


# ─── Analysis ───────────────────────────────────────────────────────


def gate_fits(level: dict[str, Any]) -> dict[int, dict[str, float]]:
    """Per size: seconds per gate (slope), fixed seconds (intercept) and achieved bandwidth."""
    fits = {}
    precision = level.get("precision", "float64")
    for n_str, row in level.get("hea", {}).items():
        n = int(n_str)
        depths = sorted(int(k) for k in row)
        if len(depths) < 2:
            continue
        gates = [gate_counts("hea", n, d)["total"] for d in depths]
        slope, intercept, r2 = fit_line(gates, [row[str(d)] for d in depths])
        if slope <= 0:
            continue
        state = state_memory_bytes(n, precision)
        fits[n] = {"seconds_per_gate": slope, "fixed_seconds": max(intercept, 0.0), "r2": r2,
                   "state_bytes": state, "bandwidth_gbs": 2 * state / slope / 1e9}
    return fits


def predict(level: dict[str, Any], fits: dict[int, dict[str, float]]) -> list[dict[str, Any]]:
    """Predict validation-circuit times from the HEA-fitted model; return per-point errors."""
    if not fits:
        return []
    largest = max(fits)
    bandwidth = fits[largest]["bandwidth_gbs"] * 1e9  # memory-bound regime
    precision = level.get("precision", "float64")
    rows = []
    for circuit, times in level.get("validation", {}).items():
        for n_str, measured in times.items():
            n = int(n_str)
            if n not in fits:
                continue
            gates = gate_counts(circuit, n)["total"]
            predicted = fits[n]["fixed_seconds"] + gates * 2 * state_memory_bytes(n, precision) / bandwidth
            rows.append({"circuit": circuit, "qubits": n, "gates": gates, "measured": measured,
                         "predicted": predicted, "error": abs(predicted - measured) / measured})
    return rows


def analyze(result: dict[str, Any]) -> dict[str, Any]:
    peak = (result.get("peak_bandwidth") or {}).get("gbs")
    summary: dict[str, Any] = {"target": result.get("target"), "peak_gbs": peak, "levels": {}}
    for name, level in result.get("levels", {}).items():
        if "error" in level:
            summary["levels"][name] = {"error": level["error"]}
            continue
        precision = level.get("precision", "float64")
        fits = gate_fits(level)
        predictions = predict(level, fits)
        info: dict[str, Any] = {"fits": {str(k): v for k, v in sorted(fits.items())},
                                "stopped_early": level.get("stopped_early")}
        if fits:
            largest = max(fits)
            info["largest_qubits"] = largest
            info["bandwidth_gbs"] = fits[largest]["bandwidth_gbs"]
            info["ns_per_amplitude"] = fits[largest]["seconds_per_gate"] / 2**largest * 1e9
            if peak:
                info["fraction_of_peak"] = fits[largest]["bandwidth_gbs"] / peak
            if name == "1":
                # With single-qubit fusion only, an HEA layer's 3n-1 gates need n full passes (RX.RZ fused
                # per qubit) plus n-1 half passes (a CNOT moves only the amplitudes whose control is 1).
                n = largest
                info["traffic_gbs"] = fits[n]["bandwidth_gbs"] * (1.5 * n - 0.5) / (3 * n - 1)
                if peak:
                    info["traffic_fraction"] = info["traffic_gbs"] / peak
        if predictions:
            info["predictions"] = predictions
            info["mape"] = statistics.mean(p["error"] for p in predictions)
            info["mape_by_circuit"] = _mean_by_circuit(predictions, "error")
            # Small states are dominated by launch/JIT overheads; judge the model where it applies.
            large = [p for p in predictions if state_memory_bytes(p["qubits"], precision) >= MEMORY_BOUND_BYTES]
            if large:
                info["large_from_qubits"] = min(p["qubits"] for p in large)
                info["mape_large"] = statistics.mean(p["error"] for p in large)
                info["mape_large_by_circuit"] = _mean_by_circuit(large, "error")
                for p in large:  # how expensive this circuit's gates are, relative to HEA gates
                    fit = fits[p["qubits"]]
                    p["relative_gate_cost"] = (p["measured"] - fit["fixed_seconds"]) / (
                        p["gates"] * fit["seconds_per_gate"])
                info["relative_gate_cost"] = {
                    c: statistics.median(p["relative_gate_cost"] for p in large if p["circuit"] == c)
                    for c in sorted({p["circuit"] for p in large})
                }
        summary["levels"][name] = info
    summary["fusion"] = fusion_summary(result)
    return summary


def _mean_by_circuit(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    return {c: statistics.mean(p[key] for p in rows if p["circuit"] == c) for c in sorted({p["circuit"] for p in rows})}


def fusion_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Time per fusion level at the largest size every level reached, per circuit."""
    levels = {k: v for k, v in result.get("levels", {}).items() if "error" not in v and v.get("hea")}
    if len(levels) < 2:
        return {}
    common = set.intersection(*({int(n) for n in v["hea"]} for v in levels.values()))
    if not common:
        return {}
    n = max(common)
    deepest = max(int(d) for d in next(iter(levels.values()))["hea"][str(n)])
    out: dict[str, Any] = {"qubits": n}
    circuits = {f"hea ({deepest} layers)": lambda v: v["hea"][str(n)][str(deepest)]}
    for c in next(iter(levels.values())).get("validation", {}):
        circuits[c] = lambda v, c=c: v["validation"][c].get(str(n))
    for label, getter in circuits.items():
        times = {lvl: getter(v) for lvl, v in levels.items() if getter(v)}
        if not times:
            continue
        best = min(times, key=times.get)
        entry = {"times": times, "best_level": best}
        if "auto" in times:
            entry["gain_vs_auto"] = times["auto"] / times[best]
        if "0" in times:
            entry["gain_vs_no_fusion"] = times["0"] / times[best]
        out[label] = entry
    # Which explicit width the default behaves like: the one whose times track "auto" most closely.
    entries = [e for k, e in out.items() if k != "qubits" and "auto" in e["times"]]
    explicit = sorted({lvl for e in entries for lvl in e["times"]} - {"auto"})
    deviations = {
        lvl: max(abs(e["times"][lvl] / e["times"]["auto"] - 1) for e in entries)
        for lvl in explicit if all(lvl in e["times"] for e in entries)
    }
    if deviations:
        closest = min(deviations, key=deviations.get)
        if deviations[closest] <= 0.05:
            out["default_like"] = closest
    return out


# ─── Plots ──────────────────────────────────────────────────────────


def plot(result: dict[str, Any], fig_dir: Path = FIG_DIR, suffix: str = "") -> list[Path]:
    plt = pyplot()
    summary = analyze(result)
    target = result.get("target", "")
    tag = f"_{suffix}" if suffix else ""
    written = []

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plotted = False
    for name, info in summary["levels"].items():
        fits = info.get("fits") or {}
        if fits:
            ns = sorted(int(k) for k in fits)
            label = {"auto": "fusion: CUDA-Q default", "1": "fusion: 1 qubit (rotations only)"}.get(
                name, f"fusion ≤ {name} qubits")
            ax.plot(ns, [fits[str(n)]["bandwidth_gbs"] for n in ns], marker="o", label=label)
            plotted = True
    if plotted:
        if summary.get("peak_gbs"):
            ax.axhline(summary["peak_gbs"], color="k", ls="--", lw=1,
                       label=f"peak: {summary['peak_gbs']:.0f} GB/s ({result['peak_bandwidth']['source']})")
        ax.set_xlabel("Qubits")
        ax.set_ylabel("Effective bandwidth: 2 × state bytes / time per gate (GB/s)")
        ax.set_title(f"Roofline: {target} vs its memory bandwidth\n(above the peak line = fusion merges gates)")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(fontsize=8)
        written.append(save_figure(fig, fig_dir / f"roofline_bandwidth{tag}.png"))
    else:
        plt.close(fig)

    fusion = summary.get("fusion") or {}
    circuits = [k for k in fusion if k not in ("qubits", "default_like")]
    if circuits:
        fig, ax = plt.subplots(figsize=(9, 5))
        levels = list(fusion[circuits[0]]["times"])
        width = 0.8 / len(circuits)
        for i, c in enumerate(circuits):
            times = fusion[c]["times"]
            base = times.get("auto") or min(times.values())
            xs = [j + (i - (len(circuits) - 1) / 2) * width for j in range(len(levels))]
            ax.bar(xs, [base / times[lvl] if times.get(lvl) else 0 for lvl in levels], width=width, label=c)
        ax.axhline(1.0, color="gray", ls="--", lw=1)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(["auto" if lvl == "auto" else ("off" if lvl == "0" else lvl) for lvl in levels])
        ax.set_xlabel(f"{FUSION_ENV}")
        ax.set_ylabel("Speed relative to the default (×)")
        ax.set_title(f"Gate fusion sweep at {fusion['qubits']} qubits ({target})")
        ax.grid(True, axis="y", ls="--", alpha=0.4)
        ax.legend()
        written.append(save_figure(fig, fig_dir / f"roofline_fusion{tag}.png"))

    auto = summary["levels"].get("auto") or {}
    preds = auto.get("predictions") or []
    if preds:
        fig, ax = plt.subplots(figsize=(6.5, 6))
        for circuit, marker in (("ghz", "s"), ("qft", "^")):
            rows = [p for p in preds if p["circuit"] == circuit]
            if rows:
                ax.scatter([p["measured"] for p in rows], [p["predicted"] for p in rows], marker=marker,
                           label=f"{circuit.upper()} (error {auto['mape_by_circuit'][circuit]:.0%})")
        lo = min(min(p["measured"], p["predicted"]) for p in preds)
        hi = max(max(p["measured"], p["predicted"]) for p in preds)
        ax.plot([lo, hi], [lo, hi], "k-", lw=1, label="perfect prediction")
        ax.fill_between([lo, hi], [lo * 0.75, hi * 0.75], [lo * 1.25, hi * 1.25], color="gray", alpha=0.15,
                        label="±25 %")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Measured time (s)")
        ax.set_ylabel("Predicted time (s)")
        ax.set_title(f"Model fitted on HEA only, predicting unseen circuits\nmean error {auto['mape']:.0%} ({target})")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(fontsize=8)
        written.append(save_figure(fig, fig_dir / f"roofline_model{tag}.png"))
    return written


# ─── CLI ────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None, profile: str = "gpu") -> Path | None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", choices=PRESETS, default=profile)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--in-process", action="store_true", help="No worker processes (no fusion sweep)")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--fig-dir", default=str(FIG_DIR))
    # Worker mode (used internally, one process per fusion level).
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--target")
    parser.add_argument("--precision")
    parser.add_argument("--qubits", type=int, nargs="+")
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--validate", nargs="*")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--time-budget", type=float)
    args = parser.parse_args(argv)

    if args.worker:
        cq, kernels = load_runtime()
        data = measure(cq, kernels, args.target, args.precision, args.qubits, args.layers, args.validate or [],
                       args.trials, args.time_budget, log=lambda m: print(m, file=sys.stderr, flush=True))
        print(MARKER + json.dumps(data), flush=True)
        return None

    params = {**PRESETS[args.profile], **(QUICK if args.quick else {})}
    log_print(f"[{NAME}] {params}")
    result = run(**params, in_process=args.in_process)
    result["system"] = system_info()
    result["profile"] = args.profile
    path = save_json(Path(args.data_dir) / f"{NAME}_{args.profile}.json", result)
    plot(result, Path(args.fig_dir), suffix=args.profile)
    log_print(f"[{NAME}] saved {path}")
    return path


if __name__ == "__main__":
    main()
