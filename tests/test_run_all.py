"""Tests for the one-command matrix runner (benchmarks/run_all.py), using the fake cudaq."""

from pathlib import Path

from tests.conftest import FakeCudaq

CONFIG = str(Path(__file__).resolve().parent.parent / "config.yaml")


def _run(load_cli, tmp_path, *extra):
    run_all = load_cli(FakeCudaq(), module="run_all")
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
