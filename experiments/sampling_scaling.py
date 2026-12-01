"""
Bonus experiment: where does a ``cudaq.sample`` call spend its time?

A sample call = state evolution + drawing shots. For each target and size this
times ``cudaq.get_state`` (evolution only) and ``cudaq.sample`` across shot counts
from 1 to 100,000, then fits

    t(shots) = t0 + per_shot * shots.

Reading the qpp-cpu source (CUDA-Q 0.15 bundles Quantum++ at commit 3048006)
predicts the shape: ``qpp::sample`` computes the 2^n probabilities once and then
draws each shot from a ``std::discrete_distribution`` (binary search), so the
per-shot cost should be tiny and grow only like log(2^n) = n. If instead it
doubled with every qubit, sampling would be re-scanning the state per shot.

Together with the CPU roofline (gate application vs memory bandwidth) this tells
whether qpp-cpu's slowness lies in sampling or in gate application, which is
the evidence an upstream bug report needs.

    python experiments/sampling_scaling.py               # qpp-cpu and nvidia
    python experiments/sampling_scaling.py --profile cpu
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):  # works whether run as a script or imported
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import kernel_args, resolve_target, set_target  # noqa: E402

from experiments._common import (  # noqa: E402
    DATA_DIR,
    FIG_DIR,
    Log,
    fit_line,
    load_runtime,
    log_print,
    median_time,
    pyplot,
    save_figure,
    save_json,
    system_info,
)
from utils import color_for  # noqa: E402

NAME = "sampling_scaling"
PRESETS = {
    "gpu": {"targets": ["qpp-cpu", "nvidia"], "circuit": "hea", "qubits": [12, 16, 20],
            "shots": [1, 10, 100, 1000, 10000, 100000], "trials": 3, "hea_layers": 4},
    "cpu": {"targets": ["qpp-cpu"], "circuit": "hea", "qubits": [8, 12, 16],
            "shots": [1, 10, 100, 1000, 10000, 100000], "trials": 3, "hea_layers": 1},
}
QUICK = {"qubits": [4, 6], "shots": [1, 100, 1000], "trials": 1}
# Fits with R^2 below this are noise: the evolution varies more than sampling costs.
RELIABLE_R2 = 0.8


def run(cq: Any, kernels: dict[str, Any], targets: list[str], circuit: str, qubits: list[int], shots: list[int],
        trials: int, hea_layers: int, log: Log = log_print) -> dict[str, Any]:
    records = []
    kernel = kernels[circuit]
    for target in targets:
        try:
            set_target(cq, resolve_target(target, "float64"))
        except Exception as exc:  # noqa: BLE001 - e.g. no GPU: measure the rest
            log(f"[{NAME}] skipping {target}: {exc}")
            continue
        for n in qubits:
            args = kernel_args(circuit, n, hea_layers)
            evolution, _ = median_time(lambda n=n, args=args: cq.get_state(kernel, n, *args), trials)
            row = {"target": target, "qubits": n, "evolution": evolution, "sample": {}}
            for count in shots:
                seconds, _ = median_time(
                    lambda n=n, args=args, count=count: cq.sample(kernel, n, *args, shots_count=count), trials
                )
                row["sample"][str(count)] = seconds
            records.append(row)
            log(f"  {target} n={n}: evolution {evolution * 1e3:.2f} ms, "
                f"{shots[-1]} shots {row['sample'][str(shots[-1])] * 1e3:.2f} ms")
    return {"experiment": NAME, "circuit": circuit, "hea_layers": hea_layers, "records": records}


def analyze(result: dict[str, Any]) -> dict[str, Any]:
    """Per (target, size): t(shots) = fixed + per_shot * shots, with a reliability flag.

    When the evolution's run-to-run noise exceeds the whole sampling cost (slow CPU
    runs), the fit is meaningless; such points are flagged and left out of the
    growth estimate.
    """
    fits: dict[str, dict[str, Any]] = {}
    for row in result.get("records", []):
        counts = sorted(int(c) for c in row["sample"])
        if len(counts) < 2:
            continue
        slope, intercept, r2 = fit_line(counts, [row["sample"][str(c)] for c in counts])
        reliable = slope > 0 and r2 >= RELIABLE_R2
        per_shot, fixed = max(slope, 0.0), max(intercept, 0.0)
        largest = counts[-1]
        fits.setdefault(row["target"], {})[str(row["qubits"])] = {
            "per_shot_us": per_shot * 1e6,
            "fixed_ms": fixed * 1e3,
            "evolution_ms": row["evolution"] * 1e3,
            "r2": r2,
            "reliable": reliable,
            "max_shots": largest,
            "sampling_ms_at_max": per_shot * largest * 1e3,
            # Shots at which drawing them costs as much as running the circuit once.
            "break_even_shots": fixed / per_shot if reliable and per_shot > 0 else None,
            "sampling_share_at_1000": per_shot * 1000 / (fixed + per_shot * 1000) if reliable else None,
        }
    summary: dict[str, Any] = {"fits": fits, "per_shot_growth": {}, "speedup": None}
    for target, per_n in fits.items():
        pts = sorted((int(n), v["per_shot_us"]) for n, v in per_n.items() if v["reliable"])
        if len(pts) >= 2:
            # Slope of log2(per-shot cost) vs n: ~1 means cost doubles per qubit (O(2^n) work per shot),
            # ~0 means it barely depends on size (O(log 2^n) per shot).
            slope, _, _ = fit_line([n for n, _ in pts], [math.log2(c) for _, c in pts])
            summary["per_shot_growth"][target] = {"log2_slope_per_qubit": slope, "from_qubits": pts[0][0],
                                                  "to_qubits": pts[-1][0], "factor": pts[-1][1] / pts[0][1]}
    # Same circuit, same size on CPU and GPU: the evolution-time ratio at the largest common size.
    cpu = {r["qubits"]: r["evolution"] for r in result.get("records", []) if r["target"] == "qpp-cpu"}
    gpu = {r["qubits"]: r["evolution"] for r in result.get("records", []) if r["target"] == "nvidia"}
    common = sorted(set(cpu) & set(gpu))
    if common:
        n = common[-1]
        summary["speedup"] = {"qubits": n, "cpu_seconds": cpu[n], "gpu_seconds": gpu[n], "ratio": cpu[n] / gpu[n]}
    return summary


def growth_verdict(slope: float) -> str:
    """Plain-language reading of the per-shot growth slope (log2 cost per added qubit)."""
    if slope < 0.15:
        return "barely grows with size, as one probability pass plus a binary search per shot predicts"
    if slope < 0.8:
        return (f"grows sub-linearly, roughly as N^{slope:.2f} for N = 2ⁿ amplitudes: far slower than the "
                "state, so shots are not re-scanning it, but faster than a pure binary search")
    return "grows about as fast as the state itself: O(N) work per shot"


def plot(result: dict[str, Any], fig_dir: Path = FIG_DIR) -> list[Path]:
    plt = pyplot()
    records = result.get("records", [])
    if not records:
        return []
    written = []
    fig, ax = plt.subplots(figsize=(9, 5.5))
    targets = sorted({r["target"] for r in records})
    styles = ["-", "--", ":", "-."]
    for row in records:
        counts = sorted(int(c) for c in row["sample"])
        style = styles[sorted({r["qubits"] for r in records}).index(row["qubits"]) % len(styles)]
        ax.plot(counts, [row["sample"][str(c)] for c in counts], marker="o", ls=style,
                color=color_for(row["target"], targets.index(row["target"])),
                label=f"{row['target']}, {row['qubits']} qubits")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Shots")
    ax.set_ylabel("cudaq.sample time (s)")
    ax.set_title("Cost of drawing shots (flat = evolution dominates)")
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(fontsize=8)
    written.append(save_figure(fig, fig_dir / "sampling_vs_shots.png"))

    fits = analyze(result)["fits"]
    if any(sum(f["reliable"] for f in v.values()) >= 2 for v in fits.values()):
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, (target, per_n) in enumerate(sorted(fits.items())):
            ns = sorted(int(n) for n in per_n if per_n[n]["reliable"])
            if not ns:
                continue
            ax.plot(ns, [per_n[str(n)]["per_shot_us"] for n in ns], marker="o", color=color_for(target, i),
                    label=target)
        ax.set_yscale("log")
        ax.set_xlabel("Qubits")
        ax.set_ylabel("Cost per extra shot (µs)")
        ax.set_title("Per-shot sampling cost vs state size\n(doubling per qubit would mean O(2ⁿ) work per shot)")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend()
        written.append(save_figure(fig, fig_dir / "sampling_per_shot.png"))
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
