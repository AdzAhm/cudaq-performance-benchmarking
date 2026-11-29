"""
Shared helpers for the static plots (benchmarks/plot_results.py) and the
Streamlit dashboard (dashboard/app.py), so both read results the same way.

Result files come in two shapes:

* multi-trial (current): ``{"4": {"median": .., "mean": .., "p25": .., ...}}``
* legacy: ``{"4": 0.0123}`` (one float per qubit count)
"""

from __future__ import annotations

import statistics
from typing import Any

# ─── Visual constants ───────────────────────────────────────────────
COLORS = ["#E63946", "#2A9D8F", "#264653", "#E9C46A", "#F4A261", "#6A0572", "#1B998B"]
MARKER_STYLES = ["o", "s", "^", "d", "v", "p", "*"]
# Fixed colors so a target looks the same in every chart and in the dashboard.
TARGET_COLORS = {
    "qpp-cpu": "#264653",
    "nvidia": "#2A9D8F",
    "nvidia-mqpu": "#E9C46A",
    "density-matrix-cpu": "#6A0572",
    "tensornet": "#E76F51",
    "tensornet-mps": "#7B2CBF",
}
# Unknown targets cycle through colors that no named target uses.
_SPARE_COLORS = [c for c in COLORS if c not in TARGET_COLORS.values()]

STATISTICS = ("median", "mean", "min")


def color_for(target: str, index: int = 0) -> str:
    """Stable color for a target; unknown targets cycle through colors no named target uses."""
    return TARGET_COLORS.get(target, _SPARE_COLORS[index % len(_SPARE_COLORS)])


# ─── Single values ──────────────────────────────────────────────────


_FROM_RAW = {"median": statistics.median, "min": min, "max": max, "mean": statistics.mean}


def extract_value(val: Any, stat: str = "median") -> float:
    """Primary latency for one point.

    Uses the requested statistic (median by default: robust to the occasional
    slow trial). Older files that lack it but kept the raw trials get it
    computed from ``raw``; otherwise falls back to the mean, then to a legacy float.
    """
    if isinstance(val, dict):
        if stat in val:
            return val[stat]
        raw = val.get("raw")
        if raw and stat in _FROM_RAW:
            return _FROM_RAW[stat](raw)
        return val["mean"]
    return val


def extract_std(val: Any) -> float:
    """Standard deviation from multi-trial data, or 0.0 for legacy data."""
    if isinstance(val, dict):
        return val.get("std", 0.0)
    return 0.0


def extract_band(val: Any, stat: str = "median") -> tuple[float, float]:
    """Lower/upper edge of the spread to shade around a point.

    Interquartile range (recorded, or computed from >= 2 raw trials), otherwise
    ±1 std (never below zero).
    """
    center = extract_value(val, stat)
    if isinstance(val, dict):
        if "p25" in val and "p75" in val:
            return val["p25"], val["p75"]
        raw = val.get("raw") or []
        if len(raw) >= 2:
            p25, _, p75 = statistics.quantiles(raw, n=4, method="inclusive")
            return p25, p75
    std = extract_std(val)
    return max(center - std, 0.0), center + std


# ─── Series ─────────────────────────────────────────────────────────


def extract_values(data_dict: dict, qubits: list[int], stat: str = "median") -> tuple[list[float], list[float]]:
    """Center values and std for a list of qubit counts (works for both formats)."""
    means = [extract_value(data_dict[str(q)], stat) for q in qubits]
    stds = [extract_std(data_dict[str(q)]) for q in qubits]
    return means, stds


def target_series(
    data_dict: dict, stat: str = "median"
) -> tuple[list[int], list[float], list[float], list[float]]:
    """All points one target measured: ``(qubits, centers, lows, highs)``, sorted by qubits.

    Each target keeps its own range: a CPU run cut short by the time budget must
    not truncate the GPU curve.
    """
    qubits = sorted(int(k) for k in data_dict)
    centers, lows, highs = [], [], []
    for q in qubits:
        val = data_dict[str(q)]
        centers.append(extract_value(val, stat))
        low, high = extract_band(val, stat)
        lows.append(low)
        highs.append(high)
    return qubits, centers, lows, highs


def speedup_series(
    baseline: dict, other: dict, stat: str = "median"
) -> tuple[list[int], list[float]]:
    """``baseline / other`` latency ratio at every qubit count both measured."""
    common = sorted({int(k) for k in baseline} & {int(k) for k in other})
    qubits, ratios = [], []
    for q in common:
        b = extract_value(baseline[str(q)], stat)
        o = extract_value(other[str(q)], stat)
        if o > 0:
            qubits.append(q)
            ratios.append(b / o)
    return qubits, ratios


# ─── Keys and metadata ──────────────────────────────────────────────


def parse_key(key: str) -> tuple[str, str]:
    """``"qpp-cpu_ghz"`` -> ``("qpp-cpu", "ghz")``; keys without ``_`` map to circuit ``default``."""
    if "_" in key:
        target, circuit = key.rsplit("_", 1)
        return target, circuit
    return key, "default"


def parse_result_keys(results: dict) -> tuple[set[str], set[str]]:
    """All ``(circuits, targets)`` appearing in ``target_circuit`` result keys."""
    circuits: set[str] = set()
    targets: set[str] = set()
    for key in results:
        if "_" in key:
            t, c = parse_key(key)
            circuits.add(c)
            targets.add(t)
    return circuits, targets


def pick_baseline(targets: list[str]) -> str | None:
    """CPU target to compare GPUs against: ``qpp-cpu`` if present, else the first CPU target."""
    cpu = [t for t in targets if "cpu" in t.lower()]
    if "qpp-cpu" in cpu:
        return "qpp-cpu"
    return cpu[0] if cpu else None


def target_precision(metadata: dict, key: str) -> str | None:
    """Precision a result key actually ran at, if the file recorded it (schema v2+)."""
    info = (metadata.get("targets") or {}).get(key) or {}
    return info.get("precision")


def target_label(metadata: dict, key: str) -> str:
    """Legend label such as ``nvidia (float64)``; just the target for legacy files."""
    target, _ = parse_key(key)
    info = (metadata.get("targets") or {}).get(key) or {}
    extras = []
    if info.get("precision"):
        extras.append(info["precision"])
    if info.get("mode") == "batch":
        extras.append(f"{info.get('num_qpus', '?')} QPU batch")
    return f"{target} ({', '.join(extras)})" if extras else target


def circuit_title(circuit: str, metadata: dict) -> str:
    """Display name such as ``HEA (4 layers)``; legacy files ran one HEA layer."""
    if circuit == "default":
        return "Benchmark"
    if circuit == "hea":
        layers = metadata.get("hea_layers", 1)
        return f"HEA ({layers} layer{'s' if layers != 1 else ''})"
    return circuit.upper()


def gates_per_second(val: Any, stat: str = "median") -> float | None:
    """Gate throughput for one point (schema v2+ files record gate counts)."""
    if not isinstance(val, dict) or "gates" not in val:
        return None
    seconds = extract_value(val, stat)
    return val["gates"]["total"] / seconds if seconds > 0 else None


def mode_label(metadata: dict) -> str:
    if metadata.get("noise_probability", 0.0) > 0.0:
        return f"sampling + depolarizing noise p={metadata['noise_probability']}"
    if metadata.get("evolution_only"):
        return "state evolution only"
    shots = metadata.get("shots")
    return f"sampling, {shots} shots" if shots else "sampling"


def is_legacy(metadata: dict) -> bool:
    """Files written before schema v2 did not record what precision the GPU really used."""
    return int(metadata.get("schema_version", 1)) < 2
