"""
Static charts from benchmark result files.

    python benchmarks/plot_results.py                      # every data/benchmark_results_*.json
    python benchmarks/plot_results.py --input data/benchmark_results_float64.json

For each input file and circuit this writes
``reports/benchmark_chart_<circuit>_<suffix>.png`` (latency scaling) and
``reports/speedup_chart_<circuit>_<suffix>.png`` (CPU / GPU latency ratio),
where ``<suffix>`` is the file name after ``benchmark_results_``.

When a sampling file has an evolution-only sibling (``..._float64.json`` and
``..._float64_evolution.json``) it also writes
``reports/sampling_overhead_<circuit>_<suffix>.png``: how many times longer a
full ``sample`` call takes than applying the gates alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed in Docker/CI
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for path in (PROJECT_ROOT, PROJECT_ROOT / "benchmarks"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from bench_core import format_bytes, state_memory_bytes  # noqa: E402

from utils import (  # noqa: E402
    MARKER_STYLES,
    circuit_title,
    color_for,
    is_legacy,
    mode_label,
    parse_key,
    pick_baseline,
    speedup_series,
    target_label,
    target_series,
)

RESULTS_PREFIX = "benchmark_results_"


def file_suffix(path: Path) -> str:
    stem = path.stem
    return stem[len(RESULTS_PREFIX):] if stem.startswith(RESULTS_PREFIX) else stem


def group_by_circuit(results: dict) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for key in results:
        groups[parse_key(key)[1]].append(key)
    return dict(groups)


def _subtitle(metadata: dict) -> str:
    parts = [mode_label(metadata)]
    if metadata.get("num_trials"):
        parts.append(f"median of {metadata['num_trials']} trials")
    if is_legacy(metadata) and metadata.get("precision"):
        parts.append(f"labelled {metadata['precision']} (GPU precision not recorded)")
    return ", ".join(parts)


def plot_scaling(results: dict, metadata: dict, circuit: str, keys: list[str], out_file: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    all_qubits: set[int] = set()

    for idx, key in enumerate(sorted(keys)):
        qubits, centers, lows, highs = target_series(results[key])
        if not qubits:
            continue
        all_qubits.update(qubits)
        color = color_for(parse_key(key)[0], idx)
        ax.plot(
            qubits, centers, color=color, marker=MARKER_STYLES[idx % len(MARKER_STYLES)],
            linewidth=2, markersize=7, label=target_label(metadata, key),
        )
        if any(h > lo for lo, h in zip(lows, highs, strict=True)):
            ax.fill_between(qubits, lows, highs, color=color, alpha=0.15, linewidth=0)

    ax.set_yscale("log")
    ax.set_xlabel("Qubits")
    ax.set_ylabel("Latency per circuit (s, log scale)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.set_title(f"{circuit_title(circuit, metadata)} circuit scaling\n{_subtitle(metadata)}", fontsize=11)
    ax.legend(loc="upper left")

    # Top axis: how big the float64 state vector is at each tick.
    if all_qubits:
        top = ax.secondary_xaxis("top")
        ticks = [t for t in ax.get_xticks() if min(all_qubits) <= t <= max(all_qubits)]
        top.set_xticks(ticks)
        top.set_xticklabels([format_bytes(state_memory_bytes(int(t), "float64")) for t in ticks], fontsize=8)
        top.set_xlabel("State vector size (complex128)", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"[SUCCESS] Chart saved to {out_file}")


def plot_speedup(results: dict, metadata: dict, circuit: str, keys: list[str], out_file: Path) -> bool:
    by_target = {parse_key(k)[0]: k for k in keys}
    baseline = pick_baseline(list(by_target))
    others = [t for t in sorted(by_target) if t != baseline and "cpu" not in t.lower()]
    if baseline is None or not others:
        return False

    series = []
    for target in others:
        qubits, ratios = speedup_series(results[by_target[baseline]], results[by_target[target]])
        if qubits:
            series.append((target, qubits, ratios))
    if not series:
        return False

    all_qubits = sorted({q for _, qs, _ in series for q in qs})
    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, (target, qubits, ratios) in enumerate(series):
        positions = [all_qubits.index(q) + (idx - (len(series) - 1) / 2) * width for q in qubits]
        bars = ax.bar(positions, ratios, width=width, color=color_for(target, idx + 1),
                      label=target_label(metadata, by_target[target]))
        ax.bar_label(bars, labels=[f"{r:,.0f}×" if r >= 10 else f"{r:.1f}×" for r in ratios], fontsize=7)

    ax.axhline(1.0, color="gray", ls="--", lw=1, label="break-even")
    ax.set_yscale("log")
    ax.set_xticks(range(len(all_qubits)))
    ax.set_xticklabels([str(q) for q in all_qubits])
    ax.set_xlabel("Qubits")
    ax.set_ylabel(f"Speedup vs {target_label(metadata, by_target[baseline])} (×, log scale)")
    ax.set_title(f"{circuit_title(circuit, metadata)}: GPU speedup over CPU\n{_subtitle(metadata)}", fontsize=11)
    ax.grid(True, axis="y", which="both", ls="--", alpha=0.4)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"[SUCCESS] Chart saved to {out_file}")
    return True


def plot_overhead(sample: dict, evolution: dict, circuit: str, out_file: Path) -> bool:
    """Ratio of full-sampling latency to evolution-only latency, per target."""
    s_results, e_results = sample.get("results", {}), evolution.get("results", {})
    metadata = sample.get("metadata", {})
    keys = sorted(k for k in s_results if parse_key(k)[1] == circuit and k in e_results)
    series = [(k, *speedup_series(s_results[k], e_results[k])) for k in keys]
    series = [s for s in series if s[1]]
    if not series:
        return False

    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, (key, qubits, ratios) in enumerate(series):
        ax.plot(qubits, ratios, color=color_for(parse_key(key)[0], idx), marker=MARKER_STYLES[idx % len(MARKER_STYLES)],
                linewidth=2, markersize=7, label=target_label(metadata, key))
    ax.axhline(1.0, color="gray", ls="--", lw=1, label="no overhead")
    ax.set_yscale("log")
    ax.set_xlabel("Qubits")
    ax.set_ylabel("sample() time / get_state() time (×, log scale)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both", ls="--", alpha=0.4)
    shots = metadata.get("shots")
    ax.set_title(
        f"{circuit_title(circuit, metadata)}: cost of measurement sampling"
        + (f" ({shots} shots)" if shots else "")
        + "\nabove 1× = time spent sampling on top of applying the gates",
        fontsize=11,
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    print(f"[SUCCESS] Chart saved to {out_file}")
    return True


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def plot_overheads(inputs: list[Path], output_dir: Path) -> list[Path]:
    """Sampling-overhead charts for every sampling file that has an ``_evolution`` sibling."""
    written = []
    for path in inputs:
        suffix = file_suffix(path)
        if not path.stem.startswith(RESULTS_PREFIX) or "_" in suffix:
            continue  # only plain sampling files like benchmark_results_float64.json
        sibling = path.with_name(f"{RESULTS_PREFIX}{suffix}_evolution.json")
        if not sibling.exists():
            continue
        sample, evolution = _load(path), _load(sibling)
        output_dir.mkdir(parents=True, exist_ok=True)
        for circuit in sorted(group_by_circuit(sample.get("results", {}))):
            out_file = output_dir / f"sampling_overhead_{circuit}_{suffix}.png"
            if plot_overhead(sample, evolution, circuit, out_file):
                written.append(out_file)
    return written


def plot_file(input_path: Path, output_dir: Path) -> list[Path]:
    data = _load(input_path)
    results = data.get("results", {})
    metadata = data.get("metadata", {})
    if not results:
        raise ValueError(f"No results found in {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = file_suffix(input_path)
    written = []
    for circuit, keys in sorted(group_by_circuit(results).items()):
        scaling = output_dir / f"benchmark_chart_{circuit}_{suffix}.png"
        plot_scaling(results, metadata, circuit, keys, scaling)
        written.append(scaling)
        speedup = output_dir / f"speedup_chart_{circuit}_{suffix}.png"
        if plot_speedup(results, metadata, circuit, keys, speedup):
            written.append(speedup)
    return written


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description="Plot benchmark results")
    parser.add_argument(
        "--input", nargs="*",
        help="Result JSON file(s). Default: every data/benchmark_results_*.json",
    )
    parser.add_argument("--output-dir", default="reports", help="Directory for PNG files (default: reports)")
    args = parser.parse_args(argv)

    if args.input:
        inputs = [_resolve(p) for p in args.input]
        missing = [str(p) for p in inputs if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Input file(s) not found: {', '.join(missing)}")
    else:
        inputs = sorted((PROJECT_ROOT / "data").glob(f"{RESULTS_PREFIX}*.json"))
        if not inputs:
            raise FileNotFoundError("No data/benchmark_results_*.json found. Run the benchmark first.")

    output_dir = _resolve(args.output_dir)
    written: list[Path] = []
    for input_path in inputs:
        print(f"[INFO] Plotting {input_path}")
        written.extend(plot_file(input_path, output_dir))
    written.extend(plot_overheads(inputs, output_dir))
    return written


if __name__ == "__main__":
    main()
