"""
Shared helpers for the research experiments.

Everything here imports without CUDA-Q. Experiments call :func:`load_runtime`
only when they actually run, so their analysis, plotting and report code can be
tested anywhere.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "benchmarks"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from bench_core import collect_system_info, query_gpus  # noqa: E402

DATA_DIR = ROOT / "data" / "experiments"
FIG_DIR = ROOT / "reports" / "experiments"
REPORT_PATH = ROOT / "docs" / "REPORT.md"

Log = Callable[[str], None]


def log_print(msg: str) -> None:
    print(msg, flush=True)


def load_runtime() -> tuple[Any, dict[str, Any]]:
    """Import CUDA-Q and the benchmark kernels (only when an experiment runs)."""
    import cudaq
    import hybrid_scaling_test

    return cudaq, hybrid_scaling_test.KERNELS


# ─── Timing ─────────────────────────────────────────────────────────


def median_time(fn: Callable[[], Any], trials: int, warmup: int = 1) -> tuple[float, list[float]]:
    """Median wall time of ``fn`` over ``trials`` runs, after ``warmup`` untimed runs."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(max(1, trials)):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), times


# ─── States ─────────────────────────────────────────────────────────


def state_to_numpy(state: Any, num_qubits: int) -> np.ndarray:
    """Copy a CUDA-Q state to a host ``complex128`` vector of length 2^n."""
    size = 2**num_qubits
    attempts = (lambda: state.to_numpy(), lambda: np.array(state))
    for attempt in attempts:
        try:
            arr = np.asarray(attempt()).reshape(-1)
        except Exception:  # noqa: BLE001 - try the next conversion route
            continue
        if arr.size == size:
            return arr.astype(np.complex128)
    if num_qubits <= 16:  # last resort: amplitude by amplitude
        return np.array([complex(state[i]) for i in range(size)], dtype=np.complex128)
    raise RuntimeError(f"could not copy a {num_qubits}-qubit CUDA-Q state to host memory")


def state_errors(reference: np.ndarray, approx: np.ndarray) -> dict[str, float]:
    """How far ``approx`` (e.g. float32) is from ``reference`` (e.g. float64)."""
    ref = np.asarray(reference, dtype=np.complex128)
    app = np.asarray(approx, dtype=np.complex128)
    diff = app - ref
    norm_ref = float(np.linalg.norm(ref))
    norm_app = float(np.linalg.norm(app))
    overlap = abs(np.vdot(ref, app)) ** 2 / (norm_ref**2 * norm_app**2) if norm_ref and norm_app else 0.0
    return {
        "l2_error": float(np.linalg.norm(diff)),
        "max_abs_error": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "infidelity": float(max(0.0, 1.0 - overlap)),
        "norm_deviation": float(abs(norm_app - 1.0)),
    }


def half_chain_entropy(state: np.ndarray, num_qubits: int) -> float:
    """Von Neumann entanglement entropy (in bits) between the first and second half of the qubits."""
    left = num_qubits // 2
    matrix = np.asarray(state, dtype=np.complex128).reshape(2**left, 2 ** (num_qubits - left))
    singular = np.linalg.svd(matrix, compute_uv=False)
    probs = singular**2
    probs = probs[probs > 1e-15]
    probs = probs / probs.sum()
    return float(-(probs * np.log2(probs)).sum())


# ─── Fits ───────────────────────────────────────────────────────────


def fit_line(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, float]:
    """Least-squares ``y = slope * x + intercept``; returns ``(slope, intercept, r2)``."""
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xs.size < 2 or np.ptp(xs) == 0:
        raise ValueError("need at least two distinct x values")
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    r2 = 1.0 - float(((ys - pred) ** 2).sum()) / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(intercept), r2


def fit_power_law(x: Sequence[float], y: Sequence[float]) -> tuple[float, float, float] | None:
    """Fit ``y = prefactor * x**exponent`` on the positive points; ``None`` if impossible."""
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a > 0 and b > 0]
    if len({a for a, _ in pairs}) < 2:
        return None
    slope, intercept, r2 = fit_line([math.log10(a) for a, _ in pairs], [math.log10(b) for _, b in pairs])
    return slope, 10**intercept, r2


# ─── Bandwidth ──────────────────────────────────────────────────────

# Theoretical peak memory bandwidth (GB/s) from vendor spec sheets. Matched as a
# substring of the nvidia-smi name, most specific first.
GPU_PEAK_BANDWIDTH_GBS = [
    ("A100-SXM4-80GB", 2039.0),
    ("A100 80GB PCIe", 1935.0),
    ("A100", 1555.0),
    ("H100 PCIe", 2000.0),
    ("H100", 3350.0),
    ("L40S", 864.0),
    ("A10G", 600.0),
    ("V100", 900.0),
    ("P100", 732.0),
    ("T4", 320.0),
    ("L4", 300.0),
    ("RTX 4090", 1008.0),
    ("RTX 4060 Laptop", 256.0),
    ("P4", 192.0),
]


def lookup_peak_bandwidth(gpu_name: str | None) -> float | None:
    if not gpu_name:
        return None
    for key, gbs in GPU_PEAK_BANDWIDTH_GBS:
        if key.lower() in gpu_name.lower():
            return gbs
    return None


def measure_host_bandwidth(size_mib: int = 256, repeats: int = 5) -> float:
    """Achievable host memory bandwidth (GB/s): best of ``repeats`` large array copies (read + write)."""
    src = np.ones(size_mib * 1024**2 // 8, dtype=np.float64)
    dst = np.empty_like(src)
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        np.copyto(dst, src)
        best = min(best, time.perf_counter() - start)
    return 2 * src.nbytes / best / 1e9


_GPU_COPY_SNIPPET = """
import cupy as cp
n = {size} * 1024**2
a = cp.ones(n, dtype=cp.uint8); b = cp.empty_like(a)
start, stop = cp.cuda.Event(), cp.cuda.Event()
best = float('inf')
for _ in range(5):
    start.record(); cp.copyto(b, a); stop.record(); stop.synchronize()
    best = min(best, cp.cuda.get_elapsed_time(start, stop) / 1000)
print(2 * n / best / 1e9)
"""


def measure_gpu_bandwidth(size_mib: int = 1024) -> float | None:
    """Achievable device memory bandwidth (GB/s) via a CuPy copy, in a child process
    so this process never holds GPU memory. ``None`` if CuPy or a GPU is missing."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _GPU_COPY_SNIPPET.format(size=size_mib)],
            capture_output=True, text=True, timeout=120, check=False,
        )
        return float(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


# ─── I/O ────────────────────────────────────────────────────────────


def system_info(cudaq_version: str = "unknown") -> dict[str, Any]:
    return collect_system_info(cudaq_version, query_gpus())


def save_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "timestamp": time.time()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def pyplot():
    """matplotlib.pyplot with a headless backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    pyplot().close(fig)
    return path
