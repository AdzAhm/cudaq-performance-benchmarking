"""
Tests for the research experiments (experiments/).

Runners are exercised against the fake cudaq from conftest.py; the analysis is
checked on synthetic data with known answers (e.g. timings generated from an
exact bandwidth, so the fitted bandwidth must come back out).
"""

import json
import math
import sys

import numpy as np
import pytest
from bench_core import gate_counts, state_memory_bytes

from experiments import _common, make_report, method_crossover, precision_accuracy, roofline, sampling_scaling
from tests.conftest import FakeCudaq, FakeState

KERNELS = {"ghz": "ghz-kernel", "hea": "hea-kernel", "qft": "qft-kernel"}


def _quiet(_msg):
    pass


# ─── Shared helpers ──────────────────────────────────────────────────


class TestCommon:
    def test_state_errors(self):
        ref = np.array([1, 1j, 0, 0]) / math.sqrt(2)
        assert _common.state_errors(ref, ref) == {"l2_error": 0.0, "max_abs_error": 0.0, "infidelity": 0.0,
                                                  "norm_deviation": pytest.approx(0.0, abs=1e-15)}
        errs = _common.state_errors(ref, ref.astype(np.complex64))
        assert 0 < errs["l2_error"] < 1e-7

    def test_half_chain_entropy(self):
        product = np.kron([1, 0], [1, 0]).astype(complex)
        bell = np.array([1, 0, 0, 1]) / math.sqrt(2)
        ghz4 = np.zeros(16)
        ghz4[[0, 15]] = 1 / math.sqrt(2)
        assert _common.half_chain_entropy(product, 2) == pytest.approx(0.0, abs=1e-12)
        assert _common.half_chain_entropy(bell, 2) == pytest.approx(1.0)
        assert _common.half_chain_entropy(ghz4, 4) == pytest.approx(1.0)

    def test_fits(self):
        slope, intercept, r2 = _common.fit_line([1, 2, 3], [3, 5, 7])
        assert (slope, intercept, r2) == (pytest.approx(2), pytest.approx(1), pytest.approx(1))
        exponent, prefactor, _ = _common.fit_power_law([10, 100, 1000], [3e-8 * x**0.5 for x in (10, 100, 1000)])
        assert exponent == pytest.approx(0.5)
        assert prefactor == pytest.approx(3e-8)
        assert _common.fit_power_law([1, 2], [0, 0]) is None

    def test_peak_bandwidth_lookup(self):
        assert _common.lookup_peak_bandwidth("Tesla T4") == 320.0
        assert _common.lookup_peak_bandwidth("NVIDIA A100-SXM4-80GB") == 2039.0
        assert _common.lookup_peak_bandwidth("NVIDIA L4") == 300.0
        assert _common.lookup_peak_bandwidth("Mystery GPU") is None

    def test_host_bandwidth_is_positive(self):
        assert _common.measure_host_bandwidth(size_mib=8, repeats=2) > 0

    def test_state_to_numpy(self):
        vec = np.arange(8, dtype=np.complex64)
        assert _common.state_to_numpy(FakeState(vec), 3).dtype == np.complex128

        class Indexable:  # no to_numpy, no buffer: amplitude-by-amplitude fallback
            def __getitem__(self, i):
                return complex(i)

            def __array__(self, *a, **k):
                raise TypeError

        assert list(_common.state_to_numpy(Indexable(), 2)) == [0, 1, 2, 3]


# ─── Experiment 1: precision ─────────────────────────────────────────


class TestPrecision:
    def test_run_and_analyze_on_fake_gpu(self, tmp_path):
        result = precision_accuracy.run(FakeCudaq(), KERNELS, target="nvidia", qubits=[4, 6], layers=[1, 4, 16],
                                        trials=1, log=_quiet)
        assert result["precisions"]["low_actual"] == "float32"
        assert result["precisions"]["high_actual"] == "float64"
        hea = [r for r in result["records"] if r["circuit"] == "hea"]
        assert len(hea) == 6 and all(r["l2_error"] > 0 for r in hea)
        summary = precision_accuracy.analyze(result)
        assert not summary["same_precision"]
        assert "error_fit" in summary and "1e-05" in summary["gates_until"]
        files = precision_accuracy.plot(result, tmp_path)
        assert {f.name for f in files} == {"precision_error_vs_gates.png", "precision_speedup.png"}

    def test_cpu_profile_is_flagged_as_pipeline_check(self):
        result = precision_accuracy.run(FakeCudaq(), KERNELS, target="qpp-cpu", low="float64", high="float64",
                                        qubits=[4], layers=[1, 2], trials=1, log=_quiet)
        summary = precision_accuracy.analyze(result)
        assert summary["same_precision"]
        assert "error_fit" not in summary
        assert summary["max_l2_error"] == 0.0

    def test_error_fit_on_synthetic_random_walk(self):
        records = [{"circuit": "hea", "qubits": 10, "layers": g, "gates": g, "l2_error": 1e-8 * g**0.5,
                    "infidelity": 0.0, "speedup": 2.0} for g in (10, 100, 1000)]
        summary = precision_accuracy.analyze({"records": records, "precisions": {"low_actual": "float32",
                                                                                 "high_actual": "float64"}})
        assert summary["error_fit"]["exponent"] == pytest.approx(0.5)
        assert summary["gates_until"]["1e-05"] == pytest.approx(1e6, rel=1e-6)  # (1e-5 / 1e-8) ** 2


# ─── Experiment 2: roofline ──────────────────────────────────────────


def _synthetic_level(bandwidth_gbs=300.0, fixed=0.002, qubits=(16, 18, 20), layers=(1, 2, 4)):
    """Timings generated exactly from t = fixed + gates * 2 * state / bandwidth."""
    def t(circuit, n, depth=1):
        return fixed + gate_counts(circuit, n, depth)["total"] * 2 * state_memory_bytes(n, "float64") / (
            bandwidth_gbs * 1e9)

    return {"precision": "float64",
            "hea": {str(n): {str(d): t("hea", n, d) for d in layers} for n in qubits},
            "validation": {c: {str(n): t(c, n) for n in qubits} for c in ("ghz", "qft")}}


class TestRoofline:
    def test_fit_recovers_bandwidth_and_model_predicts_unseen_circuits(self):
        level = _synthetic_level(bandwidth_gbs=300.0)
        fits = roofline.gate_fits(level)
        assert fits[20]["bandwidth_gbs"] == pytest.approx(300.0, rel=1e-6)
        assert fits[20]["fixed_seconds"] == pytest.approx(0.002, rel=1e-6)
        preds = roofline.predict(level, fits)
        assert max(p["error"] for p in preds) < 1e-6

    def test_analyze_and_fusion_summary(self):
        result = {"target": "nvidia", "peak_bandwidth": {"gbs": 320.0, "source": "test"},
                  "levels": {"auto": _synthetic_level(300.0), "0": _synthetic_level(150.0),
                             "5": _synthetic_level(600.0)}}
        summary = roofline.analyze(result)
        assert summary["levels"]["auto"]["fraction_of_peak"] == pytest.approx(300 / 320)
        fusion = summary["fusion"]
        assert fusion["qubits"] == 20
        hea = fusion["hea (4 layers)"]
        assert hea["best_level"] == "5"
        assert hea["gain_vs_no_fusion"] > hea["gain_vs_auto"] > 1

    def test_failed_level_is_reported_not_fatal(self):
        summary = roofline.analyze({"levels": {"auto": _synthetic_level(), "3": {"error": "boom"}}})
        assert summary["levels"]["3"] == {"error": "boom"}

    def test_plot(self, tmp_path):
        result = {"target": "nvidia", "peak_bandwidth": {"gbs": 320.0, "source": "test"},
                  "levels": {"auto": _synthetic_level(300.0), "4": _synthetic_level(500.0)}}
        names = {p.name for p in roofline.plot(result, tmp_path, suffix="gpu")}
        assert names == {"roofline_bandwidth_gpu.png", "roofline_fusion_gpu.png", "roofline_model_gpu.png"}

    def test_measure_in_process_with_fake(self, monkeypatch):
        monkeypatch.setattr(roofline, "query_gpus", lambda: [])
        data = roofline.measure(FakeCudaq(), KERNELS, "nvidia", "float64", [4, 6], [1, 2], ["qft"], 1, 60.0,
                                log=_quiet)
        assert data["precision"] == "float64"
        assert set(data["hea"]) == {"4", "6"} and set(data["validation"]["qft"]) == {"4", "6"}

    def test_worker_command_and_parsing(self, monkeypatch):
        params = {"target": "qpp-cpu", "precision": "float64", "qubits": [4, 6], "layers": [1, 2],
                  "validate": ["ghz"], "trials": 1, "time_budget_s": 5.0}
        cmd = roofline._worker_command(params)
        assert "--worker" in cmd and cmd[cmd.index("--qubits") + 1:cmd.index("--layers")] == ["4", "6"]

        seen = {}

        def fake_run(command, env, **kwargs):
            seen["fusion"] = env.get(roofline.FUSION_ENV)
            return type("P", (), {"stdout": "noise\n" + roofline.MARKER + json.dumps({"hea": {}}), "stderr": "",
                                  "returncode": 0})()

        monkeypatch.setattr(roofline.subprocess, "run", fake_run)
        assert roofline._run_worker("4", params, _quiet) == {"hea": {}}
        assert seen["fusion"] == "4"
        roofline._run_worker("auto", params, _quiet)
        assert seen["fusion"] is None

    def test_cpu_peak_is_measured(self, monkeypatch):
        monkeypatch.setattr(roofline, "measure_host_bandwidth", lambda: 12.5)
        assert roofline.peak_bandwidth("qpp-cpu") == {"gbs": 12.5, "source": "measured host memory copy (NumPy)"}


# ─── Experiment 3: method crossover ──────────────────────────────────


def _point(seconds):
    return {"median": seconds, "mean": seconds, "raw": [seconds]}


class TestCrossover:
    def test_run_with_fake(self, monkeypatch):
        monkeypatch.setattr(method_crossover, "query_gpus", lambda: [])
        result = method_crossover.run(FakeCudaq(), KERNELS, targets=["nvidia", "tensornet-mps"], circuits=["ghz"],
                                      qubits=[4, 8, 64], shots=10, trials=1, time_budget_s=10.0, hea_layers=2,
                                      entropy_qubits=[4, 6], entropy_target="nvidia", log=_quiet)
        assert set(result["results"]) == {"nvidia_ghz", "tensornet-mps_ghz"}
        assert "64" in result["results"]["tensornet-mps_ghz"]
        assert set(result["entanglement"]["ghz"]) == {"4", "6"}

    def test_analyze_finds_crossover_and_wall(self):
        sv = {str(n): _point(1e-3 * 2 ** (n / 4)) for n in (4, 8, 12, 16, 20, 24, 28)}
        mps = {str(n): _point(5e-3 + 1e-4 * n) for n in (4, 8, 12, 16, 20, 24, 28, 32, 64, 128)}
        result = {"targets": ["nvidia", "tensornet-mps"], "circuits": ["ghz"],
                  "results": {"nvidia_ghz": sv, "tensornet-mps_ghz": mps},
                  "entanglement": {"ghz": {"8": 1.0, "16": 1.0}}}
        info = method_crossover.analyze(result)["circuits"]["ghz"]
        assert info["methods"]["tensornet-mps"]["max_qubits"] == 128
        assert info["crossovers"]["tensornet-mps"]["beyond_state_vector"]
        assert info["crossovers"]["tensornet-mps"]["faster_from_qubits"] == 12
        assert info["entropy"] == {"qubits": 16, "bits": 1.0, "fraction_of_max": 0.125}

    def test_plot(self, tmp_path):
        result = {"targets": ["nvidia"], "circuits": ["ghz", "qft"], "shots": 10, "hea_layers": 1,
                  "results": {"nvidia_ghz": {"4": _point(1e-3), "8": _point(2e-3)}},
                  "entanglement": {"ghz": {"4": 1.0}, "qft": {"4": 1.5}}}
        names = {p.name for p in method_crossover.plot(result, tmp_path)}
        assert names == {"method_crossover.png", "method_entanglement.png"}


# ─── Bonus: sampling ─────────────────────────────────────────────────


class TestSampling:
    def test_run_with_fake(self):
        result = sampling_scaling.run(FakeCudaq(), KERNELS, targets=["qpp-cpu"], circuit="hea", qubits=[4, 6],
                                      shots=[1, 100], trials=1, hea_layers=1, log=_quiet)
        assert [r["qubits"] for r in result["records"]] == [4, 6]
        assert set(result["records"][0]["sample"]) == {"1", "100"}

    def test_unavailable_target_is_skipped(self):
        result = sampling_scaling.run(FakeCudaq(unavailable={"nvidia"}), KERNELS, targets=["nvidia", "qpp-cpu"],
                                      circuit="ghz", qubits=[4], shots=[1, 10], trials=1, hea_layers=1, log=_quiet)
        assert {r["target"] for r in result["records"]} == {"qpp-cpu"}

    @pytest.mark.parametrize(("growth", "expected"), [(1.0, 0.0), (2.0, 1.0)])
    def test_per_shot_growth(self, growth, expected):
        records = []
        for n in (10, 12, 14):
            per_shot = 1e-6 * growth ** n
            records.append({"target": "qpp-cpu", "qubits": n, "evolution": 0.01,
                            "sample": {str(s): 0.01 + per_shot * s for s in (1, 1000, 100000)}})
        summary = sampling_scaling.analyze({"records": records})
        assert summary["per_shot_growth"]["qpp-cpu"]["log2_slope_per_qubit"] == pytest.approx(expected, abs=1e-6)
        assert summary["fits"]["qpp-cpu"]["10"]["sampling_share_at_1000"] > 0


# ─── Report and runner ───────────────────────────────────────────────


def _write(path, payload):
    path.write_text(json.dumps(payload))


class TestReport:
    def test_missing_data_says_how_to_run(self, tmp_path):
        report = make_report.build(tmp_path / "data", tmp_path / "figs", tmp_path / "REPORT.md").read_text("utf-8")
        for only in ("precision", "roofline", "crossover", "sampling"):
            assert f"--only {only}" in report
        assert "No experiment results yet" in report

    def test_findings_from_synthetic_results(self, tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        records = [{"circuit": "hea", "qubits": 20, "layers": g, "gates": g, "l2_error": 1e-8 * g**0.5,
                    "infidelity": 1e-14, "speedup": 1.9, "time_low": 1.0, "time_high": 1.9} for g in (10, 100, 1000)]
        _write(data / "precision_accuracy.json", {"records": records, "precisions": {
            "low_actual": "float32", "high_actual": "float64"}, "system": {"gpus": [{"name": "Tesla T4",
                                                                                    "memory_bytes": 16e9}]}})
        _write(data / "roofline_gpu.json", {"target": "nvidia", "peak_bandwidth": {"gbs": 320.0, "source": "spec"},
                                            "levels": {"auto": _synthetic_level(300.0), "5": _synthetic_level(450.0)}})
        _write(data / "roofline_cpu.json", {"target": "qpp-cpu", "peak_bandwidth": {"gbs": 10.0, "source": "copy"},
                                            "levels": {"auto": _synthetic_level(0.2)}})
        report = make_report.build(data, tmp_path / "figs", tmp_path / "docs" / "REPORT.md").read_text("utf-8")
        assert "float32 is 1.9× faster" in report
        assert "gates^0.50" in report
        assert "94% of the reference" in report  # 300 / 320
        assert "CUDAQ_FUSION_MAX_QUBITS=5" in report
        assert "qpp-cpu applies gates at only 0.20 GB/s, 2.0%" in report
        assert "Tesla T4" in report


class TestRunner:
    def test_gpu_plan_includes_cpu_roofline(self):
        from experiments import run_experiments

        labels = [label for label, _, _ in run_experiments.plan(["roofline", "sampling"], "gpu")]
        assert labels == ["roofline (gpu)", "roofline (cpu)", "sampling"]

    def test_cpu_quick_run_end_to_end(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "cudaq", FakeCudaq())
        sys.modules.pop("hybrid_scaling_test", None)
        from experiments import run_experiments

        out = run_experiments.main(["--profile", "cpu", "--quick", "--only", "precision", "crossover", "sampling",
                                    "--data-dir", str(tmp_path / "d"), "--fig-dir", str(tmp_path / "f"),
                                    "--report", str(tmp_path / "REPORT.md")])
        sys.modules.pop("hybrid_scaling_test", None)
        assert out["failed"] == []
        assert {p.name for p in (tmp_path / "d").iterdir()} == {
            "precision_accuracy.json", "method_crossover.json", "sampling_scaling.json"}
        assert (tmp_path / "REPORT.md").exists()
