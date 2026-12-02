"""
Core logic for the CUDA-Q benchmark suite.

Nothing in this module imports CUDA-Q. Functions that need the runtime take the
``cudaq`` module (or a stand-in exposing the same calls) as an explicit argument,
so the whole pipeline can be unit-tested on machines without a GPU or CUDA-Q.

CUDA-Q facts this module relies on (verified against the CUDA-Q 0.12-0.15 docs
and source):

* The ``nvidia`` target defaults to **single** precision. Double precision must
  be requested with ``cudaq.set_target("nvidia", option="fp64")``. There is no
  environment variable that changes this.
* ``qpp-cpu`` and ``density-matrix-cpu`` always simulate in double precision.
* ``nvidia-mqpu`` is deprecated in favour of ``set_target("nvidia", option="mqpu,...")``.
  A plain ``cudaq.sample`` only ever runs on QPU 0, so multi-GPU speedups only
  appear when work is spread over QPUs with ``cudaq.sample_async(..., qpu_id=i)``.
* ``qpp-cpu`` ignores noise models (it only logs a warning), so "noisy" runs on
  it would silently be noiseless. Noise needs ``density-matrix-cpu`` or the
  trajectory simulator on ``nvidia``.
* CNOT noise is registered on gate ``"x"`` with ``num_controls=1`` and needs a
  two-qubit channel (``Depolarization2``). A channel registered as
  ``add_channel("cx", ...)`` raises an error.
"""

from __future__ import annotations

import math
import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 2

KNOWN_CIRCUITS = ("ghz", "hea", "qft")

# Depolarization probabilities above this are unphysical for the 1-qubit channel.
MAX_DEPOLARIZATION = 0.75

_PRECISION_ALIASES = {
    "float32": "float32",
    "fp32": "float32",
    "single": "float32",
    "float64": "float64",
    "fp64": "float64",
    "double": "float64",
}
_CUDAQ_PRECISION_OPTION = {"float32": "fp32", "float64": "fp64"}
_BYTES_PER_AMPLITUDE = {"float32": 8, "float64": 16}  # complex64 / complex128

Log = Callable[[str], None]


def _print(msg: str) -> None:
    print(msg, flush=True)


# ─── Precision ───────────────────────────────────────────────────────


def normalize_precision(value: str) -> str:
    """Map user input (``fp64``, ``float64``, ``double``...) to ``float32``/``float64``."""
    key = str(value).strip().lower()
    if key not in _PRECISION_ALIASES:
        raise ValueError(f"Unknown precision '{value}'. Use one of: float32, float64 (or fp32, fp64).")
    return _PRECISION_ALIASES[key]


def read_target_precision(cq: Any) -> str | None:
    """Ask CUDA-Q which precision the active target really uses.

    Returns ``float32``/``float64``, or ``None`` if the runtime cannot tell us.
    """
    try:
        raw = cq.get_target().get_precision()
    except Exception:  # noqa: BLE001 - optional API, any failure means "unknown"
        return None
    name = getattr(raw, "name", None) or str(raw).rsplit(".", 1)[-1]
    return {"fp32": "float32", "fp64": "float64"}.get(str(name).lower())


# ─── Targets ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TargetSpec:
    """How a target name from the config maps onto ``cudaq.set_target``."""

    name: str
    cudaq_target: str
    options: tuple[str, ...] = ()
    is_gpu: bool = False
    mqpu: bool = False
    supports_noise: bool = True
    density_matrix: bool = False
    fixed_precision: str | None = None
    # False for tensor-network methods, whose memory is not 2^n amplitudes:
    # they are bounded by the time budget instead of the state-size guard.
    memory_guard: bool = True

    @property
    def option_string(self) -> str | None:
        return ",".join(self.options) if self.options else None


def resolve_target(name: str, precision: str) -> TargetSpec:
    """Build the :class:`TargetSpec` for a config target name at a given precision."""
    precision = normalize_precision(precision)
    fp = _CUDAQ_PRECISION_OPTION[precision]
    key = name.strip()

    if key == "qpp-cpu":
        return TargetSpec(key, "qpp-cpu", supports_noise=False, fixed_precision="float64")
    if key == "density-matrix-cpu":
        return TargetSpec(key, "density-matrix-cpu", density_matrix=True, fixed_precision="float64")
    if key == "nvidia":
        return TargetSpec(key, "nvidia", options=(fp,), is_gpu=True)
    if key in ("nvidia-mqpu", "nvidia:mqpu"):
        # Batch mode uses sample_async, which this suite does not combine with noise.
        return TargetSpec("nvidia-mqpu", "nvidia", options=("mqpu", fp), is_gpu=True, mqpu=True, supports_noise=False)
    if key in ("tensornet", "tensornet-mps"):
        return TargetSpec(key, key, is_gpu=True, memory_guard=False)
    # Any other CUDA-Q target is passed through untouched.
    return TargetSpec(key, key, is_gpu=key.startswith("nvidia"))


def set_target(cq: Any, spec: TargetSpec) -> None:
    if spec.option_string:
        cq.set_target(spec.cudaq_target, option=spec.option_string)
    else:
        cq.set_target(spec.cudaq_target)


# ─── Memory ──────────────────────────────────────────────────────────


def state_memory_bytes(num_qubits: int, precision: str, density_matrix: bool = False) -> int:
    """Theoretical memory of the simulated state: 2^n amplitudes (4^n for a density matrix)."""
    amplitudes = 4**num_qubits if density_matrix else 2**num_qubits
    return amplitudes * _BYTES_PER_AMPLITUDE[normalize_precision(precision)]


def format_bytes(num_bytes: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if num_bytes < 1024 or unit == "TiB":
            return f"{num_bytes:.0f} {unit}" if unit == "B" else f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TiB"  # unreachable, keeps type checkers happy


# ─── Circuits ────────────────────────────────────────────────────────


def qft_angles(num_qubits: int) -> list[float]:
    """Controlled-phase angles for the QFT: ``angles[k] = pi / 2**k``.

    Computed on the host and passed to the kernel, so the kernel needs no
    math library calls.
    """
    return [math.pi / 2**k for k in range(num_qubits)]


def qft_prep_angles(num_qubits: int) -> list[float]:
    """RY angles that put the QFT input in a generic product state.

    On |0...0> every controlled phase of the QFT has its control in |0>, so the
    whole circuit collapses to Hadamards and produces no entanglement. That does
    not change state-vector cost, but it makes tensor-network methods look far
    better than they are. Golden-ratio spacing gives distinct angles spread evenly
    over [0.2, pi - 0.2], keeping every qubit well away from |0> and |1>.
    """
    golden = (math.sqrt(5) - 1) / 2
    return [0.2 + ((0.37 + golden * k) % 1.0) * (math.pi - 0.4) for k in range(num_qubits)]


def kernel_args(circuit: str, num_qubits: int, hea_layers: int = 1) -> tuple:
    """Kernel arguments after ``qubit_count`` for each circuit."""
    if circuit == "hea":
        return (hea_layers,)
    if circuit == "qft":
        return (qft_angles(num_qubits), qft_prep_angles(num_qubits))
    return ()


def circuit_args(circuit: str, num_qubits: int, settings: BenchmarkSettings) -> tuple:
    """Kernel arguments for a benchmark run, using the run's HEA depth."""
    return kernel_args(circuit, num_qubits, settings.hea_layers)


def gate_counts(circuit: str, num_qubits: int, hea_layers: int = 1) -> dict[str, int]:
    """Number of single- and two-qubit gates each benchmark circuit applies."""
    n = num_qubits
    if circuit == "ghz":
        single, double = 1, n - 1
    elif circuit == "hea":
        single, double = 2 * n * hea_layers, (n - 1) * hea_layers
    elif circuit == "qft":
        single, double = 2 * n, n * (n - 1) // 2  # RY + H per qubit, controlled phase per pair
    else:
        raise ValueError(f"unknown circuit '{circuit}'")
    return {"single_qubit": single, "two_qubit": double, "total": single + double}


# ─── Statistics ──────────────────────────────────────────────────────


def summarize(times: list[float]) -> dict[str, Any]:
    """Robust summary of repeated timings (seconds)."""
    if not times:
        raise ValueError("summarize() needs at least one timing")
    if len(times) >= 2:
        p25, _, p75 = statistics.quantiles(times, n=4, method="inclusive")
        std = statistics.stdev(times)
    else:
        p25 = p75 = times[0]
        std = 0.0
    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "std": std,
        "min": min(times),
        "max": max(times),
        "p25": p25,
        "p75": p75,
        "raw": list(times),
    }


# ─── Settings ────────────────────────────────────────────────────────


@dataclass
class BenchmarkSettings:
    min_qubits: int = 4
    max_qubits: int = 26
    step: int = 2
    shots: int = 1000
    num_trials: int = 5
    warmup_runs: int = 1
    time_budget_s: float = 30.0
    mqpu_batch_size: int = 8
    max_state_memory_gb: float | None = None
    hea_layers: int = 4
    targets: list[str] = field(default_factory=lambda: ["qpp-cpu", "nvidia"])
    circuits: list[str] = field(default_factory=lambda: ["ghz", "hea", "qft"])
    noise_probability: float = 0.0
    precision: str = "float64"
    evolution_only: bool = False
    output_file: str = "data/benchmark_results.json"
    # Explicit qubit counts; overrides min/max/step when set (e.g. 4 8 16 32 64 128).
    qubits: list[int] | None = None

    @property
    def qubit_range(self) -> list[int]:
        if self.qubits:
            return sorted(set(self.qubits))
        return list(range(self.min_qubits, self.max_qubits + 1, self.step))

    @property
    def noisy(self) -> bool:
        return self.noise_probability > 0.0

    def validate(self) -> None:
        errors = []
        if self.min_qubits < 1:
            errors.append("min_qubits must be >= 1")
        if self.max_qubits < self.min_qubits:
            errors.append("max_qubits must be >= min_qubits")
        if self.step < 1:
            errors.append("step must be >= 1")
        if self.qubits is not None and any(int(q) < 1 for q in self.qubits):
            errors.append("qubits must all be >= 1")
        if self.shots < 1:
            errors.append("shots must be >= 1")
        if self.num_trials < 1:
            errors.append("num_trials must be >= 1")
        if self.warmup_runs < 0:
            errors.append("warmup_runs must be >= 0")
        if self.time_budget_s <= 0:
            errors.append("time_budget_s must be > 0")
        if self.mqpu_batch_size < 1:
            errors.append("mqpu_batch_size must be >= 1")
        if self.hea_layers < 1:
            errors.append("hea_layers must be >= 1")
        if not 0.0 <= self.noise_probability <= MAX_DEPOLARIZATION:
            errors.append(f"noise_probability must be within [0, {MAX_DEPOLARIZATION}]")
        if not self.targets:
            errors.append("at least one target is required")
        unknown = sorted(set(self.circuits) - set(KNOWN_CIRCUITS))
        if unknown:
            errors.append(f"unknown circuits {unknown}; known: {list(KNOWN_CIRCUITS)}")
        if not self.circuits:
            errors.append("at least one circuit is required")
        try:
            self.precision = normalize_precision(self.precision)
        except ValueError as exc:
            errors.append(str(exc))
        if errors:
            raise ValueError("Invalid benchmark settings:\n  - " + "\n  - ".join(errors))


_CLI_TO_FIELD = {
    "min_qubits": "min_qubits",
    "max_qubits": "max_qubits",
    "step": "step",
    "shots": "shots",
    "num_trials": "num_trials",
    "warmup_runs": "warmup_runs",
    "time_budget": "time_budget_s",
    "precision": "precision",
    "targets": "targets",
    "circuits": "circuits",
    "hea_layers": "hea_layers",
    "noise": "noise_probability",
    "output": "output_file",
    "qubits": "qubits",
}


def resolve_settings(cli: dict[str, Any], config: dict[str, Any]) -> BenchmarkSettings:
    """Merge defaults < config file < command-line flags, then validate."""
    settings = BenchmarkSettings()
    known = set(asdict(settings))
    for key, value in config.items():
        if key in known and value is not None:
            setattr(settings, key, value)
    for cli_key, field_name in _CLI_TO_FIELD.items():
        value = cli.get(cli_key)
        if value is not None:
            setattr(settings, field_name, value)
    if cli.get("evolution_only"):
        settings.evolution_only = True
    settings.validate()
    return settings


def build_output_path(base: str, precision: str, evolution_only: bool = False, noise_probability: float = 0.0) -> str:
    """Suffix the output file with the run mode so different runs never overwrite each other.

    ``data/benchmark_results.json`` -> ``data/benchmark_results_float64.json``
    (plus ``_evolution`` and/or ``_noise0.01`` when those modes are active).
    """
    stem, ext = os.path.splitext(base)
    parts = [normalize_precision(precision)]
    if noise_probability > 0.0:
        parts.append(f"noise{noise_probability:g}")
    elif evolution_only:
        parts.append("evolution")
    return f"{stem}_{'_'.join(parts)}{ext or '.json'}"


# ─── Noise ───────────────────────────────────────────────────────────


def build_noise_model(cq: Any, probability: float) -> Any:
    """Depolarizing noise on every gate the benchmark circuits use, on every qubit.

    Single-qubit gates (h, rx, ry, rz) get a 1-qubit depolarizing channel. The
    two-qubit gates are controlled ops with one control: CNOT is gate ``x`` and
    the QFT's controlled phase is gate ``r1``. Both get a 2-qubit channel.
    """
    model = cq.NoiseModel()
    one_qubit = cq.DepolarizationChannel(probability)
    for gate in ("h", "rx", "ry", "rz"):
        model.add_all_qubit_channel(gate, one_qubit)
    two_qubit = cq.Depolarization2(probability)
    for gate in ("x", "r1"):
        model.add_all_qubit_channel(gate, two_qubit, num_controls=1)
    return model


# ─── System metadata ─────────────────────────────────────────────────


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def query_gpus() -> list[dict[str, Any]]:
    """GPU name / memory / driver via nvidia-smi; empty list when unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []
    gpus = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        name, mem_mib, driver = parts
        try:
            mem_bytes = int(float(mem_mib)) * 1024**2
        except ValueError:
            mem_bytes = None
        gpus.append({"name": name, "memory_bytes": mem_bytes, "driver": driver})
    return gpus


def missing_gpu_message(targets: list[str], gpus: list[dict[str, Any]]) -> str | None:
    """Why the requested GPU targets cannot run here, or ``None`` if they can (or none need a GPU).

    Long runs check this up front: otherwise every GPU target is skipped one by one and
    an hour of CPU-only results comes back looking like a finished benchmark.
    """
    needs_gpu = sorted({spec.name for spec in (resolve_target(t, "float64") for t in targets) if spec.is_gpu})
    if not needs_gpu or gpus:
        return None
    return ("No NVIDIA GPU detected (nvidia-smi is missing or reports none), but these targets need one: "
            f"{', '.join(needs_gpu)}. On Google Colab choose Runtime -> Change runtime type -> T4 GPU -> Save and "
            "run again. To benchmark the CPU only, pass --targets qpp-cpu (and --noise-targets density-matrix-cpu), "
            "or --allow-missing-gpu to skip the GPU targets on purpose.")


def collect_system_info(cudaq_version: str, gpus: list[dict[str, Any]]) -> dict[str, Any]:
    """Hardware/software context needed to reproduce a run. No hostname: results get committed publicly."""
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "python_version": platform.python_version(),
        "cudaq_version": cudaq_version,
        "gpus": gpus,
    }


# ─── Execution ───────────────────────────────────────────────────────


def _measure_mode(spec: TargetSpec, settings: BenchmarkSettings) -> str:
    if settings.noisy:
        return "sample+noise"
    if spec.mqpu:
        return "batch"
    if settings.evolution_only:
        return "evolution"
    return "sample"


def skip_reason(spec: TargetSpec, settings: BenchmarkSettings) -> str | None:
    """Why a target cannot honestly be benchmarked in this mode, or ``None``."""
    if settings.noisy and not spec.supports_noise:
        if spec.mqpu:
            return "noise is not supported in multi-QPU batch mode"
        return f"{spec.name} ignores noise models (CUDA-Q only logs a warning); use density-matrix-cpu or nvidia"
    if spec.mqpu and settings.evolution_only:
        return "evolution-only mode is not supported in multi-QPU batch mode"
    return None


def make_executor(
    cq: Any,
    kernel: Any,
    spec: TargetSpec,
    settings: BenchmarkSettings,
    noise_model: Any = None,
    num_qpus: int = 1,
    circuit: str = "ghz",
) -> Callable[[int, int], float]:
    """Return ``run(num_qubits, shots) -> seconds per circuit``.

    In multi-QPU batch mode the returned time is the batch wall time divided by
    the batch size (amortized time per circuit), so it is directly comparable to
    the single-circuit latency of the other targets.
    """
    mode = _measure_mode(spec, settings)

    def run(num_qubits: int, shots: int) -> float:
        args = circuit_args(circuit, num_qubits, settings)  # built before the clock starts
        start = time.perf_counter()
        if mode == "sample+noise":
            cq.sample(kernel, num_qubits, *args, shots_count=shots, noise_model=noise_model)
        elif mode == "batch":
            futures = [
                cq.sample_async(kernel, num_qubits, *args, shots_count=shots, qpu_id=i % num_qpus)
                for i in range(settings.mqpu_batch_size)
            ]
            for future in futures:
                future.get()
            return (time.perf_counter() - start) / settings.mqpu_batch_size
        elif mode == "evolution":
            cq.get_state(kernel, num_qubits, *args)
        else:
            cq.sample(kernel, num_qubits, *args, shots_count=shots)
        return time.perf_counter() - start

    return run


def system_memory_bytes() -> int | None:
    """Physical RAM on POSIX systems, else ``None``."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


def memory_limit_bytes(
    spec: TargetSpec,
    settings: BenchmarkSettings,
    gpus: list[dict[str, Any]],
    host_memory: int | None = None,
) -> int | None:
    """Largest state we allow for this target (None = no limit)."""
    if not spec.memory_guard:
        return None
    if settings.max_state_memory_gb is not None:
        return int(settings.max_state_memory_gb * 1024**3)
    if spec.is_gpu:
        if gpus and gpus[0].get("memory_bytes"):
            # Leave headroom for the CUDA context, cuStateVec workspace and sampling buffers.
            return int(gpus[0]["memory_bytes"] * 0.8)
        return None
    return int(host_memory * 0.5) if host_memory else None


def run_target(
    cq: Any,
    spec: TargetSpec,
    kernel: Any,
    settings: BenchmarkSettings,
    noise_model: Any = None,
    gpus: list[dict[str, Any]] | None = None,
    log: Log = _print,
    clock: Callable[[Callable[[int, int], float], int, int], float] | None = None,
    circuit: str = "ghz",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Benchmark one (target, circuit) pair over the configured qubit range.

    Returns ``(results, info)`` where ``results`` maps qubit count (as str) to a
    :func:`summarize` dict and ``info`` records what actually ran.
    """
    gpus = gpus or []
    set_target(cq, spec)

    actual_precision = read_target_precision(cq) or spec.fixed_precision
    if spec.fixed_precision and settings.precision != spec.fixed_precision:
        log(f"  note: {spec.name} always simulates in {spec.fixed_precision}; requested {settings.precision} ignored")
    elif actual_precision and actual_precision != settings.precision:
        log(f"  WARNING: {spec.name} reports {actual_precision} but {settings.precision} was requested")

    num_qpus = 1
    if spec.mqpu:
        try:
            num_qpus = max(1, int(cq.get_target().num_qpus()))
        except Exception:  # noqa: BLE001 - fall back to a single QPU
            num_qpus = 1

    info: dict[str, Any] = {
        "cudaq_target": spec.cudaq_target,
        "options": spec.option_string,
        "precision": actual_precision or settings.precision,
        "precision_verified": actual_precision is not None,
        "mode": _measure_mode(spec, settings),
        "num_qpus": num_qpus,
        "stopped_early": None,
    }
    if spec.mqpu:
        info["batch_size"] = settings.mqpu_batch_size

    execute = make_executor(cq, kernel, spec, settings, noise_model, num_qpus, circuit)
    timer = clock or (lambda fn, n, shots: fn(n, shots))
    limit = memory_limit_bytes(spec, settings, gpus, system_memory_bytes())
    precision_for_memory = info["precision"]
    results: dict[str, dict[str, Any]] = {}

    qubit_list = settings.qubit_range
    for index, n in enumerate(qubit_list):
        needed = state_memory_bytes(n, precision_for_memory, spec.density_matrix)
        if limit is not None and needed > limit:
            info["stopped_early"] = f"{n} qubits needs {format_bytes(needed)} > limit {format_bytes(limit)}"
            log(f"  stop: {info['stopped_early']}")
            break

        size_note = f" ({format_bytes(needed)} state)" if spec.memory_guard else ""
        log(f"  {n:>2} qubits{size_note}: {settings.num_trials} trials...")
        try:
            # Warm-up at this exact size so JIT compilation and allocation are not timed.
            for _ in range(settings.warmup_runs):
                timer(execute, n, min(10, settings.shots))
            times = [timer(execute, n, settings.shots) for _ in range(settings.num_trials)]
        except Exception as exc:  # noqa: BLE001 - e.g. out-of-memory; keep what we have
            info["stopped_early"] = f"error at {n} qubits: {exc}"
            log(f"  stop: {info['stopped_early']}")
            break

        stats = summarize(times)
        if spec.memory_guard:
            stats["state_bytes"] = needed
        stats["gates"] = gate_counts(circuit, n, settings.hea_layers)
        results[str(n)] = stats
        log(f"      median {stats['median'] * 1e3:.3f} ms (min {stats['min'] * 1e3:.3f}, max {stats['max'] * 1e3:.3f})")

        if stats["median"] > settings.time_budget_s and index + 1 < len(qubit_list):
            info["stopped_early"] = (
                f"time budget: median {stats['median']:.1f}s at {n} qubits > {settings.time_budget_s:g}s"
            )
            log(f"  stop: {info['stopped_early']}")
            break

    return results, info


def run_suite(
    cq: Any,
    kernels: dict[str, Any],
    settings: BenchmarkSettings,
    gpus: list[dict[str, Any]] | None = None,
    log: Log = _print,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str]]]:
    """Run every (target, circuit) pair. Returns ``(results, target_info, skipped)``."""
    noise_model = build_noise_model(cq, settings.noise_probability) if settings.noisy else None
    results: dict[str, Any] = {}
    target_info: dict[str, Any] = {}
    skipped: list[dict[str, str]] = []

    for target_name in settings.targets:
        spec = resolve_target(target_name, settings.precision)
        reason = skip_reason(spec, settings)
        if reason:
            log(f"Skipping target {spec.name}: {reason}")
            skipped.append({"target": spec.name, "reason": reason})
            continue
        for circuit in settings.circuits:
            key = f"{spec.name}_{circuit}"
            log(f"Running [{spec.name}] on [{circuit}]")
            try:
                data, info = run_target(
                    cq, spec, kernels[circuit], settings, noise_model, gpus, log, circuit=circuit
                )
            except Exception as exc:  # noqa: BLE001 - e.g. target unavailable on this machine
                log(f"Skipping {key}: {exc}")
                skipped.append({"target": spec.name, "circuit": circuit, "reason": str(exc)})
                continue
            if data:
                results[key] = data
            target_info[key] = info

    return results, target_info, skipped


def build_payload(
    settings: BenchmarkSettings,
    results: dict[str, Any],
    target_info: dict[str, Any],
    skipped: list[dict[str, str]],
    system: dict[str, Any],
) -> dict[str, Any]:
    return {
        "metadata": {
            "schema_version": SCHEMA_VERSION,
            "timestamp": time.time(),
            "shots": settings.shots,
            "num_trials": settings.num_trials,
            "warmup_runs": settings.warmup_runs,
            "evolution_only": settings.evolution_only,
            "noise_probability": settings.noise_probability,
            "precision": settings.precision,
            "time_budget_s": settings.time_budget_s,
            "qubit_range": settings.qubit_range,
            "circuits": list(settings.circuits),
            "hea_layers": settings.hea_layers,
            "targets": target_info,
            "skipped": skipped,
            "system": system,
        },
        "results": results,
    }
