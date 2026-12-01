"""
Experiment 3: which simulation *method* wins, and why?

State-vector simulation stores all 2^n amplitudes, so it hits a memory wall near
30 qubits whatever the circuit. Tensor-network methods (``tensornet``, and the
matrix-product-state ``tensornet-mps``) store the state as a network of small
tensors whose size depends on *entanglement*, not on qubit count. Weakly
entangled circuits (GHZ) stay cheap far beyond 30 qubits; highly entangled ones
(a QFT on a generic input) blow up.

This experiment sweeps all three methods on the three circuits up to 128 qubits
(each method stops when it exceeds the time budget or runs out of memory). It
also measures half-chain entanglement entropy of each circuit's output state, so
the crossover can be explained, not just shown.

Caveat: ``tensornet-mps`` truncates bonds (CUDA-Q's default maximum bond
dimension), so on highly entangled circuits it returns an approximation quickly
rather than the exact answer slowly.

    python experiments/method_crossover.py          # GPU targets
    python experiments/method_crossover.py --quick
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):  # works whether run as a script or imported
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import (  # noqa: E402
    BenchmarkSettings,
    kernel_args,
    query_gpus,
    resolve_target,
    run_suite,
    set_target,
)

from experiments._common import (  # noqa: E402
    DATA_DIR,
    FIG_DIR,
    Log,
    half_chain_entropy,
    load_runtime,
    log_print,
    pyplot,
    save_figure,
    save_json,
    state_to_numpy,
    system_info,
)
from utils import color_for, extract_value  # noqa: E402

NAME = "method_crossover"
PRESETS = {
    "gpu": {"targets": ["nvidia", "tensornet-mps", "tensornet"], "circuits": ["ghz", "hea", "qft"],
            "qubits": [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128], "shots": 100, "trials": 3,
            "time_budget_s": 20.0, "hea_layers": 4, "entropy_qubits": [6, 8, 10, 12, 14, 16],
            "entropy_target": "nvidia"},
    "cpu": {"targets": ["qpp-cpu"], "circuits": ["ghz", "hea", "qft"], "qubits": [4, 6, 8, 10],
            "shots": 100, "trials": 2, "time_budget_s": 10.0, "hea_layers": 4,
            "entropy_qubits": [4, 6, 8, 10], "entropy_target": "qpp-cpu"},
}
QUICK = {"qubits": [4, 6, 8], "trials": 1, "entropy_qubits": [4, 6]}
METHOD_LABELS = {"nvidia": "state vector (GPU)", "tensornet": "tensor network (exact)",
                 "tensornet-mps": "matrix product state", "qpp-cpu": "state vector (CPU)"}


def entanglement(cq: Any, kernels: dict[str, Any], target: str, circuits: list[str], qubits: list[int],
                 hea_layers: int, log: Log = log_print) -> dict[str, dict[str, float]]:
    """Half-chain entanglement entropy (bits) of each circuit's output state."""
    set_target(cq, resolve_target(target, "float64"))
    out: dict[str, dict[str, float]] = {}
    for circuit in circuits:
        out[circuit] = {}
        for n in qubits:
            state = state_to_numpy(cq.get_state(kernels[circuit], n, *kernel_args(circuit, n, hea_layers)), n)
            out[circuit][str(n)] = half_chain_entropy(state, n)
        log(f"  entropy {circuit}: " + ", ".join(f"{n}q={s:.2f}" for n, s in out[circuit].items()))
    return out


def run(cq: Any, kernels: dict[str, Any], targets: list[str], circuits: list[str], qubits: list[int],
        shots: int, trials: int, time_budget_s: float, hea_layers: int, entropy_qubits: list[int],
        entropy_target: str, log: Log = log_print) -> dict[str, Any]:
    settings = BenchmarkSettings(qubits=qubits, shots=shots, num_trials=trials, warmup_runs=1,
                                 time_budget_s=time_budget_s, targets=targets, circuits=circuits,
                                 hea_layers=hea_layers, precision="float64")
    settings.validate()
    results, target_info, skipped = run_suite(cq, kernels, settings, query_gpus(), log)
    entropy = entanglement(cq, kernels, entropy_target, circuits, entropy_qubits, hea_layers, log)
    return {"experiment": NAME, "targets": targets, "circuits": circuits, "qubits": qubits, "shots": shots,
            "hea_layers": hea_layers, "results": results, "target_info": target_info, "skipped": skipped,
            "entanglement": entropy}


def analyze(result: dict[str, Any]) -> dict[str, Any]:
    results = result.get("results", {})
    target_info = result.get("target_info", {})
    summary: dict[str, Any] = {"circuits": {}}
    sv = next((t for t in ("nvidia", "qpp-cpu") if t in result.get("targets", [])), None)
    summary["state_vector"] = sv
    for circuit in result.get("circuits", []):
        per: dict[str, Any] = {}
        for target in result.get("targets", []):
            key = f"{target}_{circuit}"
            data = results.get(key, {})
            if not data:
                continue
            largest = max(int(q) for q in data)
            info = target_info.get(key) or {}
            per[target] = {"max_qubits": largest, "seconds_at_max": extract_value(data[str(largest)]),
                           "stop_reason": _stop_reason(info.get("stopped_early")),
                           "stopped_early": info.get("stopped_early"),
                           "growth_per_qubit": _growth_per_qubit(data), "largest_jump": _largest_jump(data)}
        crossovers = {}
        if sv and f"{sv}_{circuit}" in results:
            sv_data = results[f"{sv}_{circuit}"]
            for target in result.get("targets", []):
                other = results.get(f"{target}_{circuit}")
                if target == sv or not other:
                    continue
                common = sorted({int(q) for q in sv_data} & {int(q) for q in other})
                faster = [q for q in common if extract_value(other[str(q)]) < extract_value(sv_data[str(q)])]
                first = faster[0] if faster else None
                crossovers[target] = {
                    "faster_from_qubits": first,
                    "speedup_there": (extract_value(sv_data[str(first)]) / extract_value(other[str(first)])
                                      if first is not None else None),
                    "beyond_state_vector": max(int(q) for q in other) > max(int(q) for q in sv_data),
                }
        entropy = result.get("entanglement", {}).get(circuit, {})
        if entropy:
            n = max(int(k) for k in entropy)
            per_entropy = {"qubits": n, "bits": entropy[str(n)], "fraction_of_max": entropy[str(n)] / (n // 2)}
        else:
            per_entropy = None
        summary["circuits"][circuit] = {"methods": per, "crossovers": crossovers, "entropy": per_entropy}
    return summary


def _stop_reason(text: str | None) -> str:
    if not text:
        return "end of sweep"
    if "needs" in text:
        return "memory"
    if "time budget" in text:
        return "time budget"
    return "error"


def _growth_per_qubit(data: dict[str, Any]) -> float | None:
    """Average factor by which run time grows per added qubit, first to last point."""
    qs = sorted(int(q) for q in data)
    if len(qs) < 2:
        return None
    first, last = extract_value(data[str(qs[0])]), extract_value(data[str(qs[-1])])
    return (last / first) ** (1 / (qs[-1] - qs[0])) if first > 0 else None


def _largest_jump(data: dict[str, Any]) -> dict[str, Any] | None:
    """The biggest time ratio between consecutive sweep points."""
    qs = sorted(int(q) for q in data)
    best = None
    for a, b in zip(qs, qs[1:], strict=False):
        ta, tb = extract_value(data[str(a)]), extract_value(data[str(b)])
        if ta > 0 and (best is None or tb / ta > best["ratio"]):
            best = {"from_qubits": a, "to_qubits": b, "from_seconds": ta, "to_seconds": tb, "ratio": tb / ta}
    return best


def plot(result: dict[str, Any], fig_dir: Path = FIG_DIR) -> list[Path]:
    plt = pyplot()
    results = result.get("results", {})
    circuits = result.get("circuits", [])
    written = []
    if results and circuits:
        fig, axes = plt.subplots(1, len(circuits), figsize=(5 * len(circuits), 4.8), sharey=True, squeeze=False)
        for ax, circuit in zip(axes[0], circuits, strict=True):
            for i, target in enumerate(result.get("targets", [])):
                data = results.get(f"{target}_{circuit}")
                if not data:
                    continue
                qs = sorted(int(q) for q in data)
                ax.plot(qs, [extract_value(data[str(q)]) for q in qs], marker="osd^v"[i % 5],
                        color=color_for(target, i),
                        label=METHOD_LABELS.get(target, target))
            ax.set_yscale("log")
            ax.set_xlabel("Qubits")
            title = circuit.upper() if circuit != "hea" else f"HEA ({result.get('hea_layers', 1)} layers)"
            ax.set_title(title)
            ax.grid(True, which="both", ls="--", alpha=0.4)
        axes[0][0].set_ylabel(f"Time per run, {result.get('shots')} shots (s)")
        axes[0][0].legend(fontsize=8)
        fig.suptitle("Simulation method vs circuit: where tensor networks beat the 2ⁿ memory wall")
        written.append(save_figure(fig, fig_dir / "method_crossover.png"))

    entropy = result.get("entanglement", {})
    if entropy:
        fig, ax = plt.subplots(figsize=(8, 5))
        all_n = sorted({int(n) for per in entropy.values() for n in per})
        for circuit, per in entropy.items():
            ns = sorted(int(n) for n in per)
            ax.plot(ns, [per[str(n)] for n in ns], marker="o", label=circuit.upper())
        ax.plot(all_n, [n // 2 for n in all_n], "k--", lw=1, label="maximum possible (n/2 bits)")
        ax.set_xlabel("Qubits")
        ax.set_ylabel("Half-chain entanglement entropy (bits)")
        ax.set_title("Why the methods diverge: entanglement of each circuit's output")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend()
        written.append(save_figure(fig, fig_dir / "method_entanglement.png"))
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
