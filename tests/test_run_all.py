"""Tests for the one-command matrix runner (benchmarks/run_all.py), using the fake cudaq."""

from pathlib import Path

from tests.conftest import FakeCudaq

CONFIG = str(Path(__file__).resolve().parent.parent / "config.yaml")


FAKE_GPU = [{"name": "Fake GPU", "memory_bytes": 16 * 1024**3, "driver": "0"}]


def _run(load_cli, tmp_path, *extra):
    run_all = load_cli(FakeCudaq(), module="run_all")
    run_all.query_gpus = lambda: FAKE_GPU  # GPU targets are requested; pretend a GPU is present
    return run_all.main([
        "--config", CONFIG, "--quick", "--targets", "qpp-cpu", "nvidia",
        "--results-dir", str(tmp_path / "data"), "--reports-dir", str(tmp_path / "reports"), *extra,
    ])


def test_full_matrix_writes_every_mode(load_cli, tmp_path):
    result = _run(load_cli, tmp_path, "--no-plots")
    names = sorted(Path(p).name for p in result["outputs"])
    assert names == [
        "benchmark_results_float32.json",
        "benchmark_results_float64.json",
        "benchmark_results_float64_evolution.json",
        "benchmark_results_float64_noise0.005.json",
    ]
    assert result["failures"] == []
    assert result["charts"] == []


def test_charts_include_sampling_overhead(load_cli, tmp_path):
    result = _run(load_cli, tmp_path, "--skip-fp32", "--skip-noise")
    names = {p.name for p in result["charts"]}
    assert "sampling_overhead_qft_float64.png" in names
    assert "speedup_chart_hea_float64.png" in names
    assert all((tmp_path / "reports" / n).exists() for n in names)


def test_failed_run_does_not_stop_the_others(load_cli, tmp_path):
    result = _run(load_cli, tmp_path, "--no-plots", "--skip-fp32", "--noise", "0.9")  # 0.9 is out of range
    assert len(result["outputs"]) == 2
    assert len(result["failures"]) == 1
    assert "noisy" in result["failures"][0][0]


def test_sweep_overrides_reach_noiseless_runs_only(load_cli):
    run_all = load_cli(FakeCudaq(), module="run_all")
    args = run_all.build_parser().parse_args(
        ["--quick", "--max-qubits", "28", "--time-budget", "15", "--num-trials", "3"]
    )
    runs = dict(run_all.build_runs(args))
    parse = run_all.hybrid_scaling_test.build_parser().parse_args  # last flag wins, as in a real run

    fp64 = parse(runs["float64 sampling"])
    assert (fp64.max_qubits, fp64.time_budget, fp64.num_trials) == (28, 15.0, 3)  # beats --quick's values

    noisy = parse(next(v for k, v in runs.items() if k.startswith("float64 noisy")))
    assert noisy.max_qubits == 8  # --max-qubits never reaches the density-matrix run
    assert noisy.num_trials == 3


class TestGpuCheck:
    def _main(self, load_cli, tmp_path, gpus, *extra):
        run_all = load_cli(FakeCudaq(), module="run_all")
        run_all.query_gpus = lambda: gpus
        return run_all.main(["--config", CONFIG, "--quick", "--no-plots", "--skip-fp32",
                             "--results-dir", str(tmp_path / "data"), *extra])

    def test_refuses_gpu_targets_without_a_gpu(self, load_cli, tmp_path):
        result = self._main(load_cli, tmp_path, [], "--targets", "qpp-cpu", "nvidia")
        assert result["outputs"] == []
        assert result["failures"][0][0] == "GPU check"
        assert "nvidia" in result["failures"][0][1]

    def test_noise_targets_count_too(self, load_cli, tmp_path):
        result = self._main(load_cli, tmp_path, [], "--targets", "qpp-cpu")  # noise targets include nvidia
        assert result["failures"][0][0] == "GPU check"

    def test_cpu_only_runs_need_no_gpu(self, load_cli, tmp_path):
        result = self._main(load_cli, tmp_path, [], "--targets", "qpp-cpu",
                            "--noise-targets", "density-matrix-cpu")
        assert result["failures"] == []
        assert len(result["outputs"]) == 3

    def test_allow_missing_gpu_overrides(self, load_cli, tmp_path):
        result = self._main(load_cli, tmp_path, [], "--targets", "qpp-cpu", "nvidia", "--allow-missing-gpu")
        assert result["failures"] == []
