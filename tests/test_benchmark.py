"""
Tests for the benchmark engine (benchmarks/bench_core.py) and its CLI.

They run the real code against the fake ``cudaq`` from conftest.py, so no GPU or
CUDA-Q install is needed.
"""

import json
import math
from pathlib import Path

import pytest
from bench_core import (
    SCHEMA_VERSION,
    BenchmarkSettings,
    build_noise_model,
    build_output_path,
    circuit_args,
    format_bytes,
    gate_counts,
    memory_limit_bytes,
    normalize_precision,
    qft_angles,
    read_target_precision,
    resolve_settings,
    resolve_target,
    run_suite,
    run_target,
    skip_reason,
    state_memory_bytes,
    summarize,
)

from tests.conftest import FakeCudaq


def _settings(**overrides):
    base = {"min_qubits": 4, "max_qubits": 8, "step": 2, "shots": 100, "num_trials": 3, "warmup_runs": 1}
    base.update(overrides)
    settings = BenchmarkSettings(**base)
    settings.validate()
    return settings


def _quiet(_msg):
    pass


# ─── Precision ───────────────────────────────────────────────────────


class TestPrecision:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [("float64", "float64"), ("fp64", "float64"), ("DOUBLE", "float64"),
         ("fp32", "float32"), ("float32", "float32")],
    )
    def test_aliases(self, value, expected):
        assert normalize_precision(value) == expected

    def test_unknown_precision_rejected(self):
        with pytest.raises(ValueError, match="Unknown precision"):
            normalize_precision("float16")

    def test_reads_precision_from_runtime(self, fake_cudaq):
        fake_cudaq.set_target("nvidia", option="fp64")
        assert read_target_precision(fake_cudaq) == "float64"
        fake_cudaq.set_target("nvidia")
        assert read_target_precision(fake_cudaq) == "float32"

    def test_unknown_when_runtime_cannot_tell(self):
        class Broken:
            def get_target(self):
                raise AttributeError("old cudaq")

        assert read_target_precision(Broken()) is None


# ─── Targets ─────────────────────────────────────────────────────────


class TestResolveTarget:
    def test_nvidia_gets_explicit_fp64_option(self):
        """Regression: precision used to be set via a non-existent env var, so GPUs silently ran fp32."""
        spec = resolve_target("nvidia", "float64")
        assert spec.cudaq_target == "nvidia"
        assert spec.option_string == "fp64"
        assert spec.is_gpu

    def test_nvidia_fp32(self):
        assert resolve_target("nvidia", "fp32").option_string == "fp32"

    def test_cpu_targets_are_fixed_double(self):
        for name in ("qpp-cpu", "density-matrix-cpu"):
            spec = resolve_target(name, "float32")
            assert spec.option_string is None
            assert spec.fixed_precision == "float64"
            assert not spec.is_gpu

    def test_qpp_cpu_does_not_support_noise(self):
        assert not resolve_target("qpp-cpu", "float64").supports_noise
        assert resolve_target("density-matrix-cpu", "float64").supports_noise

    def test_deprecated_mqpu_name_maps_to_option(self):
        spec = resolve_target("nvidia-mqpu", "float64")
        assert spec.cudaq_target == "nvidia"
        assert spec.option_string == "mqpu,fp64"
        assert spec.mqpu

    def test_unknown_target_passes_through(self):
        spec = resolve_target("tensornet", "float64")
        assert spec.cudaq_target == "tensornet"
        assert spec.option_string is None


# ─── Settings ────────────────────────────────────────────────────────


class TestSettings:
    def test_defaults(self):
        settings = resolve_settings({}, {})
        assert settings.precision == "float64"
        assert settings.targets == ["qpp-cpu", "nvidia"]
        assert list(settings.qubit_range) == list(range(4, 27, 2))

    def test_cli_overrides_config(self):
        config = {"max_qubits": 20, "shots": 500, "precision": "fp32"}
        cli = {"max_qubits": 12, "shots": None, "targets": ["nvidia"]}
        settings = resolve_settings(cli, config)
        assert settings.max_qubits == 12
        assert settings.shots == 500
        assert settings.precision == "float32"
        assert settings.targets == ["nvidia"]

    def test_unknown_config_keys_are_ignored(self):
        assert resolve_settings({}, {"not_a_setting": 1}).shots == 1000

    def test_evolution_flag(self):
        assert resolve_settings({"evolution_only": True}, {}).evolution_only

    @pytest.mark.parametrize(
        ("config", "message"),
        [
            ({"min_qubits": 10, "max_qubits": 4}, "max_qubits"),
            ({"noise_probability": 0.9}, "noise_probability"),
            ({"circuits": ["grover"]}, "unknown circuits"),
            ({"precision": "half"}, "Unknown precision"),
            ({"num_trials": 0}, "num_trials"),
            ({"targets": []}, "target"),
        ],
    )
    def test_invalid_settings_rejected(self, config, message):
        with pytest.raises(ValueError, match=message):
            resolve_settings({}, config)


class TestOutputPath:
    def test_precision_suffix(self):
        assert build_output_path("data/benchmark_results.json", "fp64") == "data/benchmark_results_float64.json"
        assert build_output_path("data/benchmark_results.json", "float32") == "data/benchmark_results_float32.json"

    def test_mode_suffixes_prevent_overwrites(self):
        assert build_output_path("r.json", "float64", evolution_only=True) == "r_float64_evolution.json"
        assert build_output_path("r.json", "float64", noise_probability=0.01) == "r_float64_noise0.01.json"

    def test_custom_path_preserved(self):
        assert build_output_path("/custom/path/results.json", "float32") == "/custom/path/results_float32.json"


# ─── Stats and memory ────────────────────────────────────────────────


class TestSummarize:
    def test_statistics(self):
        stats = summarize([1.0, 2.0, 3.0, 4.0, 100.0])
        assert stats["median"] == 3.0
        assert stats["min"] == 1.0
        assert stats["max"] == 100.0
        assert stats["p25"] == 2.0
        assert stats["p75"] == 4.0
        assert stats["raw"] == [1.0, 2.0, 3.0, 4.0, 100.0]
        assert stats["mean"] == pytest.approx(22.0)

    def test_single_trial(self):
        stats = summarize([0.5])
        assert stats["std"] == 0.0
        assert stats["p25"] == stats["p75"] == 0.5

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            summarize([])


class TestMemory:
    def test_state_vector_size(self):
        assert state_memory_bytes(10, "float64") == 1024 * 16
        assert state_memory_bytes(10, "float32") == 1024 * 8
        assert state_memory_bytes(30, "float64") == 16 * 1024**3

    def test_density_matrix_size(self):
        assert state_memory_bytes(10, "float64", density_matrix=True) == 1024**2 * 16

    def test_format_bytes(self):
        assert format_bytes(256) == "256 B"
        assert format_bytes(16 * 1024**3) == "16.0 GiB"

    def test_gpu_limit_from_detected_memory(self):
        gpus = [{"memory_bytes": 10 * 1024**3}]
        assert memory_limit_bytes(resolve_target("nvidia", "fp64"), _settings(), gpus) == 8 * 1024**3

    def test_explicit_limit_wins(self):
        settings = _settings(max_state_memory_gb=1)
        assert memory_limit_bytes(resolve_target("qpp-cpu", "fp64"), settings, [], 64 * 1024**3) == 1024**3

    def test_cpu_limit_from_host_memory(self):
        assert memory_limit_bytes(resolve_target("qpp-cpu", "fp64"), _settings(), [], 16 * 1024**3) == 8 * 1024**3


# ─── Noise ───────────────────────────────────────────────────────────


class TestNoiseModel:
    def test_single_qubit_gates_get_one_qubit_channel(self, fake_cudaq):
        model = build_noise_model(fake_cudaq, 0.01)
        one_qubit = {op: ch for op, ch, controls in model.channels if controls == 0}
        assert set(one_qubit) == {"h", "rx", "ry", "rz"}
        assert all(ch == ("depol1", 0.01) for ch in one_qubit.values())

    def test_cnot_gets_two_qubit_channel_on_controlled_x(self, fake_cudaq):
        """Regression: noise used to be registered on gate 'cx', which CUDA-Q rejects."""
        model = build_noise_model(fake_cudaq, 0.02)
        assert ("x", ("depol2", 0.02), 1) in model.channels
        assert not any(op == "cx" for op, _, _ in model.channels)

    def test_qpp_cpu_skipped_when_noisy(self):
        reason = skip_reason(resolve_target("qpp-cpu", "fp64"), _settings(noise_probability=0.01))
        assert reason and "ignores noise" in reason
        assert skip_reason(resolve_target("density-matrix-cpu", "fp64"), _settings(noise_probability=0.01)) is None


# ─── Running ─────────────────────────────────────────────────────────


class TestRunTarget:
    def test_sets_precision_option_and_records_it(self, fake_cudaq):
        results, info = run_target(fake_cudaq, resolve_target("nvidia", "fp64"), None, _settings(), log=_quiet)
        assert ("set_target", "nvidia", "fp64") in fake_cudaq.calls
        assert info["precision"] == "float64"
        assert info["precision_verified"] is True
        assert sorted(results, key=int) == ["4", "6", "8"]

    def test_warns_when_runtime_ignores_precision(self):
        fake = FakeCudaq(ignore_precision_option=True)
        messages = []
        _, info = run_target(fake, resolve_target("nvidia", "fp64"), None, _settings(), log=messages.append)
        assert info["precision"] == "float32"
        assert any("WARNING" in m and "float32" in m for m in messages)

    def test_warmup_runs_before_timed_trials(self, fake_cudaq):
        settings = _settings(min_qubits=4, max_qubits=4, warmup_runs=2, num_trials=3, shots=100)
        run_target(fake_cudaq, resolve_target("nvidia", "fp64"), None, settings, log=_quiet)
        samples = [c for c in fake_cudaq.calls if c[0] == "sample"]
        assert [c[2] for c in samples] == [10, 10, 100, 100, 100]

    def test_time_budget_stops_slow_targets(self, fake_cudaq):
        settings = _settings(min_qubits=4, max_qubits=12, time_budget_s=1.0)

        def clock(fn, n, shots):
            fn(n, shots)
            return 5.0 if n >= 8 else 0.01

        results, info = run_target(fake_cudaq, resolve_target("qpp-cpu", "fp64"), None, settings, log=_quiet,
                                   clock=clock)
        assert sorted(results, key=int) == ["4", "6", "8"]
        assert "time budget" in info["stopped_early"]

    def test_no_stop_flag_when_budget_hit_on_last_point(self, fake_cudaq):
        settings = _settings(min_qubits=4, max_qubits=6, time_budget_s=1.0)
        results, info = run_target(fake_cudaq, resolve_target("qpp-cpu", "fp64"), None, settings, log=_quiet,
                                   clock=lambda fn, n, shots: 5.0 if n == 6 else 0.01)
        assert sorted(results, key=int) == ["4", "6"]
        assert info["stopped_early"] is None

    def test_memory_limit_stops_before_running(self, fake_cudaq):
        settings = _settings(min_qubits=4, max_qubits=30, step=2, max_state_memory_gb=1 / 1024)  # 1 MiB
        results, info = run_target(fake_cudaq, resolve_target("nvidia", "fp64"), None, settings, log=_quiet)
        assert max(int(q) for q in results) == 16  # 2^16 * 16 B = 1 MiB
        assert "needs" in info["stopped_early"]

    def test_runtime_error_keeps_partial_results(self):
        fake = FakeCudaq(fail_at=8)
        results, info = run_target(fake, resolve_target("nvidia", "fp64"), None, _settings(), log=_quiet)
        assert sorted(results, key=int) == ["4", "6"]
        assert "out of memory" in info["stopped_early"]

    def test_evolution_mode_uses_get_state(self, fake_cudaq):
        run_target(fake_cudaq, resolve_target("nvidia", "fp64"), None, _settings(evolution_only=True), log=_quiet)
        kinds = {c[0] for c in fake_cudaq.calls}
        assert "get_state" in kinds
        assert "sample" not in kinds

    def test_noise_model_is_passed_to_sample(self, fake_cudaq):
        model = object()
        settings = _settings(noise_probability=0.01, evolution_only=True)  # noise overrides evolution-only
        _, info = run_target(fake_cudaq, resolve_target("nvidia", "fp64"), None, settings, model, log=_quiet)
        samples = [c for c in fake_cudaq.calls if c[0] == "sample"]
        assert samples and all(c[3] is model for c in samples)
        assert info["mode"] == "sample+noise"

    def test_mqpu_spreads_batch_over_qpus(self):
        fake = FakeCudaq(num_qpus=4)
        settings = _settings(min_qubits=4, max_qubits=4, warmup_runs=0, num_trials=1, mqpu_batch_size=8)
        results, info = run_target(fake, resolve_target("nvidia-mqpu", "fp64"), None, settings, log=_quiet)
        qpu_ids = [c[3] for c in fake.calls if c[0] == "sample_async"]
        assert qpu_ids == [0, 1, 2, 3, 0, 1, 2, 3]
        assert info["mode"] == "batch"
        assert info["num_qpus"] == 4
        assert info["batch_size"] == 8
        assert "4" in results

    def test_records_state_size(self, fake_cudaq):
        results, _ = run_target(fake_cudaq, resolve_target("nvidia", "fp32"), None,
                                _settings(precision="float32"), log=_quiet)
        assert results["4"]["state_bytes"] == 16 * 8


class TestRunSuite:
    def test_runs_every_target_circuit_pair(self, fake_cudaq):
        settings = _settings(targets=["qpp-cpu", "nvidia"], circuits=["ghz", "hea"])
        results, info, skipped = run_suite(fake_cudaq, {"ghz": None, "hea": None}, settings, log=_quiet)
        assert set(results) == {"qpp-cpu_ghz", "qpp-cpu_hea", "nvidia_ghz", "nvidia_hea"}
        assert info["qpp-cpu_ghz"]["precision"] == "float64"
        assert skipped == []

    def test_noise_skips_qpp_cpu(self, fake_cudaq):
        settings = _settings(targets=["qpp-cpu", "density-matrix-cpu"], circuits=["ghz"], noise_probability=0.01)
        results, _, skipped = run_suite(fake_cudaq, {"ghz": None}, settings, log=_quiet)
        assert set(results) == {"density-matrix-cpu_ghz"}
        assert skipped[0]["target"] == "qpp-cpu"

    def test_unavailable_target_is_recorded_not_fatal(self):
        fake = FakeCudaq(unavailable={"nvidia"})
        settings = _settings(targets=["qpp-cpu", "nvidia"], circuits=["ghz"])
        results, _, skipped = run_suite(fake, {"ghz": None}, settings, log=_quiet)
        assert set(results) == {"qpp-cpu_ghz"}
        assert skipped[0]["target"] == "nvidia"
        assert "not available" in skipped[0]["reason"]


# ─── CLI end to end ──────────────────────────────────────────────────


class TestCli:
    def test_end_to_end_writes_schema_v2(self, tmp_path, load_cli):
        cli = load_cli(FakeCudaq())
        config = tmp_path / "config.yaml"
        config.write_text("benchmarks:\n  min_qubits: 2\n  max_qubits: 4\n  num_trials: 2\n  precision: fp64\n")
        out = cli.main(["--config", str(config), "--output", str(tmp_path / "res.json"), "--circuits", "ghz"])

        assert out.endswith("res_float64.json")
        payload = json.loads((tmp_path / "res_float64.json").read_text())
        meta = payload["metadata"]
        assert meta["schema_version"] == SCHEMA_VERSION
        assert meta["targets"]["nvidia_ghz"]["precision"] == "float64"
        assert meta["targets"]["qpp-cpu_ghz"]["precision"] == "float64"
        assert "hostname" not in meta["system"]
        assert set(payload["results"]) == {"qpp-cpu_ghz", "nvidia_ghz"}
        assert set(payload["results"]["nvidia_ghz"]) == {"2", "4"}

    def test_load_config_missing_file(self, load_cli):
        assert load_cli(FakeCudaq()).load_config("/nonexistent/config.yaml") == {}

    def test_load_config_reads_benchmarks_section(self, tmp_path, load_cli):
        config = tmp_path / "config.yaml"
        config.write_text("benchmarks:\n  min_qubits: 6\n  shots: 1000\n")
        assert load_cli(FakeCudaq()).load_config(str(config)) == {"min_qubits": 6, "shots": 1000}

    def test_repo_config_is_valid(self, load_cli):
        """The committed config.yaml must pass validation."""
        from pathlib import Path

        cli = load_cli(FakeCudaq())
        config = cli.load_config(str(Path(__file__).resolve().parent.parent / "config.yaml"))
        resolve_settings({}, config)


# ─── Circuits ────────────────────────────────────────────────────────


class TestCircuits:
    def test_gate_counts(self):
        assert gate_counts("ghz", 10) == {"single_qubit": 1, "two_qubit": 9, "total": 10}
        assert gate_counts("hea", 10, hea_layers=4) == {"single_qubit": 80, "two_qubit": 36, "total": 116}
        assert gate_counts("qft", 10) == {"single_qubit": 20, "two_qubit": 45, "total": 65}

    def test_unknown_circuit_rejected(self):
        with pytest.raises(ValueError):
            gate_counts("bell", 4)

    def test_qft_angles(self):
        angles = qft_angles(4)
        assert len(angles) == 4
        assert angles[1] == pytest.approx(math.pi / 2)
        assert angles[3] == pytest.approx(math.pi / 8)

    def test_circuit_args(self):
        settings = _settings(hea_layers=3)
        assert circuit_args("ghz", 6, settings) == ()
        assert circuit_args("hea", 6, settings) == (3,)
        angles, prep = circuit_args("qft", 6, settings)
        assert len(angles) == len(prep) == 6

    def test_hea_layers_validated(self):
        with pytest.raises(ValueError, match="hea_layers"):
            resolve_settings({}, {"hea_layers": 0})
        assert resolve_settings({"hea_layers": 2}, {"hea_layers": 8}).hea_layers == 2

    def test_default_circuits_include_qft(self):
        assert resolve_settings({}, {}).circuits == ["ghz", "hea", "qft"]

    def test_kernel_args_reach_every_call_type(self):
        sample_fake, evo_fake, batch_fake = FakeCudaq(), FakeCudaq(), FakeCudaq(num_qpus=2)
        settings = _settings(min_qubits=4, max_qubits=4, warmup_runs=0, num_trials=1, hea_layers=3)
        run_target(sample_fake, resolve_target("nvidia", "fp64"), None, settings, log=_quiet, circuit="hea")
        run_target(evo_fake, resolve_target("nvidia", "fp64"), None, _settings(
            min_qubits=4, max_qubits=4, warmup_runs=0, num_trials=1, evolution_only=True), log=_quiet, circuit="qft")
        run_target(batch_fake, resolve_target("nvidia-mqpu", "fp64"), None, settings, log=_quiet, circuit="hea")

        assert [c[4] for c in sample_fake.calls if c[0] == "sample"] == [(3,)]
        (evo_call,) = [c for c in evo_fake.calls if c[0] == "get_state"]
        assert len(evo_call[2][0]) == 4  # qft angles for 4 qubits
        assert all(c[4] == (3,) for c in batch_fake.calls if c[0] == "sample_async")

    def test_gate_counts_recorded_per_point(self, fake_cudaq):
        results, _ = run_target(fake_cudaq, resolve_target("nvidia", "fp64"), None, _settings(), log=_quiet,
                                circuit="qft")
        assert results["8"]["gates"] == {"single_qubit": 16, "two_qubit": 28, "total": 44}

    def test_noise_covers_qft_controlled_phase(self, fake_cudaq):
        model = build_noise_model(fake_cudaq, 0.01)
        assert ("r1", ("depol2", 0.01), 1) in model.channels


class TestCliCircuits:
    def test_all_three_circuits_end_to_end(self, tmp_path, load_cli):
        cli = load_cli(FakeCudaq())
        out = cli.main([
            "--config", str(tmp_path / "missing.yaml"), "--targets", "nvidia", "--min-qubits", "2",
            "--max-qubits", "4", "--num-trials", "1", "--hea-layers", "2", "--output", str(tmp_path / "r.json"),
        ])
        payload = json.loads(Path(out).read_text(encoding="utf-8"))
        assert set(payload["results"]) == {"nvidia_ghz", "nvidia_hea", "nvidia_qft"}
        assert payload["metadata"]["hea_layers"] == 2
        assert payload["metadata"]["circuits"] == ["ghz", "hea", "qft"]
        assert payload["results"]["nvidia_hea"]["4"]["gates"]["total"] == 2 * (8 + 3)


class TestQftInputAndTargets:
    def test_qft_input_is_not_a_basis_state(self):
        """On |0...0> the QFT's controlled phases are no-ops; the prep angles must avoid 0 and pi."""
        from bench_core import qft_prep_angles

        prep = qft_prep_angles(40)
        assert all(0.05 < a < math.pi - 0.05 for a in prep)
        assert len({round(a, 6) for a in prep}) == 40  # all different

    def test_tensor_network_targets_skip_the_memory_guard(self, fake_cudaq):
        spec = resolve_target("tensornet-mps", "fp64")
        assert spec.is_gpu and not spec.memory_guard
        assert memory_limit_bytes(spec, _settings(max_state_memory_gb=1), [{"memory_bytes": 1}]) is None
        settings = _settings(qubits=[4, 64, 128], warmup_runs=0, num_trials=1)
        results, info = run_target(fake_cudaq, spec, None, settings, log=_quiet)
        assert sorted(results, key=int) == ["4", "64", "128"]
        assert "state_bytes" not in results["128"]
        assert info["stopped_early"] is None

    def test_explicit_qubit_list(self):
        settings = resolve_settings({"qubits": [16, 4, 8, 8]}, {})
        assert settings.qubit_range == [4, 8, 16]
        with pytest.raises(ValueError, match="qubits"):
            resolve_settings({"qubits": [0, 4]}, {})

    def test_time_budget_works_with_explicit_qubit_lists(self, fake_cudaq):
        """Regression: the budget check used max_qubits, so lists beyond it never stopped."""
        settings = _settings(qubits=[16, 32, 64, 128], time_budget_s=1.0, warmup_runs=0, num_trials=1)
        results, info = run_target(fake_cudaq, resolve_target("tensornet-mps", "fp64"), None, settings,
                                   log=_quiet, clock=lambda fn, n, shots: 5.0 if n >= 32 else 0.01)
        assert sorted(results, key=int) == ["16", "32"]
        assert "time budget" in info["stopped_early"]
