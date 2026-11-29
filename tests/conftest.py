"""
Shared fixtures: sample result files and a fake ``cudaq`` module.

The fake mirrors the parts of the CUDA-Q API the suite calls, including the
behaviour that caused real bugs (the ``nvidia`` target defaulting to fp32 unless
``option="fp64"`` is passed), so tests exercise the real benchmark code.
"""

import importlib
import sys
import types
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

# ─── Fake CUDA-Q ────────────────────────────────────────────────────


class _Precision:
    def __init__(self, name):
        self.name = name


class _Target:
    def __init__(self, fake):
        self._fake = fake

    def get_precision(self):
        return _Precision(self._fake.precision_name)

    def num_qpus(self):
        return self._fake.num_qpus


class _Future:
    def get(self):
        return {}


class FakeState:
    def __init__(self, vec):
        self._vec = vec

    def to_numpy(self):
        return self._vec


class FakeNoiseModel:
    def __init__(self):
        self.channels = []

    def add_all_qubit_channel(self, op, channel, num_controls=0):
        self.channels.append((op, channel, num_controls))


class FakeCudaq(types.ModuleType):
    """Stand-in for the ``cudaq`` module. Records every runtime call."""

    def __init__(self, num_qpus=1, fail_at=None, unavailable=(), ignore_precision_option=False):
        super().__init__("cudaq")
        self.__version__ = "0.0-fake"
        self.calls = []
        self.target = None
        self.option = None
        self.num_qpus = num_qpus
        self.fail_at = fail_at
        self.unavailable = set(unavailable)
        self.ignore_precision_option = ignore_precision_option
        self.mpi = SimpleNamespace(is_initialized=lambda: False, rank=lambda: 0)
        self.NoiseModel = FakeNoiseModel
        self.DepolarizationChannel = lambda p: ("depol1", p)
        self.Depolarization2 = lambda p: ("depol2", p)
        self.kernel = lambda fn: fn
        self.qvector = lambda n: list(range(n))

    @property
    def precision_name(self):
        if self.target in ("qpp-cpu", "density-matrix-cpu"):
            return "fp64"
        if self.option and "fp64" in self.option and not self.ignore_precision_option:
            return "fp64"
        return "fp32"  # CUDA-Q's nvidia target defaults to single precision

    def set_target(self, name, option=None):
        if name in self.unavailable:
            raise RuntimeError(f"target {name} is not available")
        self.target, self.option = name, option
        self.calls.append(("set_target", name, option))

    def get_target(self):
        return _Target(self)

    def _maybe_fail(self, n):
        if self.fail_at is not None and n >= self.fail_at:
            raise RuntimeError("out of memory")

    # Recorded call shapes (extra kernel arguments always come last):
    #   ("sample", n, shots, noise_model, args) / ("sample_async", n, shots, qpu_id, args) / ("get_state", n, args)
    def sample(self, kernel, n, *args, shots_count=1000, noise_model=None):
        self._maybe_fail(n)
        self.calls.append(("sample", n, shots_count, noise_model, args))
        return {}

    def sample_async(self, kernel, n, *args, shots_count=1000, qpu_id=0):
        self._maybe_fail(n)
        self.calls.append(("sample_async", n, shots_count, qpu_id, args))
        return _Future()

    def get_state(self, kernel, n, *args):
        """A deterministic random state per (size, arguments): the same circuit gives the same state
        in both precisions, and float32 states carry genuine float32 rounding."""
        self._maybe_fail(n)
        self.calls.append(("get_state", n, args))
        rng = np.random.default_rng(zlib.crc32(repr((n, args)).encode()))
        vec = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        vec /= np.linalg.norm(vec)
        if self.precision_name == "fp32":
            vec = vec.astype(np.complex64)
        return FakeState(vec)


@pytest.fixture
def fake_cudaq():
    return FakeCudaq()


@pytest.fixture
def load_cli(monkeypatch):
    """Import ``hybrid_scaling_test`` with a given fake installed as ``cudaq``."""

    def _load(fake, module="hybrid_scaling_test"):
        monkeypatch.setitem(sys.modules, "cudaq", fake)
        for name in ("hybrid_scaling_test", "run_all"):
            sys.modules.pop(name, None)
        return importlib.import_module(module)

    yield _load
    for name in ("hybrid_scaling_test", "run_all"):
        sys.modules.pop(name, None)


# ─── Sample result files ────────────────────────────────────────────


@pytest.fixture
def sample_new_format_data():
    """Multi-trial format written before schema v2 (no per-target precision)."""
    return {
        "metadata": {
            "shots": 500,
            "num_trials": 3,
            "evolution_only": False,
            "noise_probability": 0.0,
            "precision": "float64",
            "timestamp": 1720807200.0,
        },
        "results": {
            "qpp-cpu_ghz": {
                "4": {"mean": 0.017, "std": 0.001, "min": 0.016, "median": 0.017, "raw": [0.017, 0.016, 0.018]},
                "6": {"mean": 0.018, "std": 0.002, "min": 0.016, "median": 0.018, "raw": [0.018, 0.016, 0.020]},
                "8": {"mean": 0.025, "std": 0.003, "min": 0.022, "median": 0.025, "raw": [0.025, 0.022, 0.028]},
            },
            "nvidia_ghz": {
                "4": {"mean": 0.020, "std": 0.001, "min": 0.019, "median": 0.020, "raw": [0.020, 0.019, 0.021]},
                "6": {"mean": 0.020, "std": 0.001, "min": 0.019, "median": 0.020, "raw": [0.020, 0.019, 0.021]},
                "8": {"mean": 0.021, "std": 0.001, "min": 0.020, "median": 0.021, "raw": [0.021, 0.020, 0.022]},
            },
            "qpp-cpu_hea": {
                "4": {"mean": 0.020, "std": 0.002, "min": 0.018, "median": 0.020, "raw": [0.020, 0.018, 0.022]},
                "6": {"mean": 0.030, "std": 0.003, "min": 0.027, "median": 0.030, "raw": [0.030, 0.027, 0.033]},
            },
            "nvidia_hea": {
                "4": {"mean": 0.021, "std": 0.001, "min": 0.020, "median": 0.021, "raw": [0.021, 0.020, 0.022]},
                "6": {"mean": 0.021, "std": 0.001, "min": 0.020, "median": 0.021, "raw": [0.021, 0.020, 0.022]},
            },
        },
    }


@pytest.fixture
def sample_legacy_format_data():
    """Oldest format: one float per qubit count."""
    return {
        "metadata": {
            "shots": 500,
            "evolution_only": False,
            "noise_probability": 0.0,
            "precision": "float64",
            "timestamp": 1720807200.0,
        },
        "results": {
            "qpp-cpu_ghz": {"4": 0.017595, "6": 0.017853},
            "nvidia_ghz": {"4": 0.020000, "6": 0.020100},
        },
    }


def _point(median, spread=0.1):
    return {
        "mean": median,
        "median": median,
        "std": median * spread,
        "min": median * (1 - spread),
        "max": median * (1 + spread),
        "p25": median * (1 - spread / 2),
        "p75": median * (1 + spread / 2),
        "raw": [median] * 5,
        "state_bytes": 1024,
        "gates": {"single_qubit": 1, "two_qubit": 3, "total": 4},
    }


@pytest.fixture
def sample_v2_data():
    """Schema v2: per-target precision, and the CPU stopped early (shorter range than the GPU)."""
    return {
        "metadata": {
            "schema_version": 2,
            "shots": 1000,
            "num_trials": 5,
            "evolution_only": False,
            "noise_probability": 0.0,
            "precision": "float64",
            "hea_layers": 4,
            "timestamp": 1780000000.0,
            "targets": {
                "qpp-cpu_ghz": {"precision": "float64", "mode": "sample", "num_qpus": 1,
                                "stopped_early": "time budget"},
                "nvidia_ghz": {"precision": "float64", "mode": "sample", "num_qpus": 1, "stopped_early": None},
            },
            "skipped": [{"target": "nvidia-mqpu", "reason": "example"}],
            "system": {"os": "Linux", "gpus": [{"name": "Fake GPU", "memory_bytes": 8 * 1024**3}]},
        },
        "results": {
            "qpp-cpu_ghz": {"4": _point(0.001), "6": _point(0.004), "8": _point(0.02)},
            "nvidia_ghz": {"4": _point(0.001), "6": _point(0.0011), "8": _point(0.0012), "10": _point(0.0013)},
        },
    }
