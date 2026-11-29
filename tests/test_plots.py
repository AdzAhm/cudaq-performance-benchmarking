"""Tests for the static chart generator (benchmarks/plot_results.py)."""

import json

import pytest
from plot_results import file_suffix, main


def _write(path, data):
    path.write_text(json.dumps(data))
    return path


def _run(tmp_path, data, name="benchmark_results_float64.json"):
    input_file = _write(tmp_path / name, data)
    output_dir = tmp_path / "reports"
    written = main(["--input", str(input_file), "--output-dir", str(output_dir)])
    return output_dir, written


class TestPlotGeneration:
    def test_legacy_format(self, tmp_path, sample_legacy_format_data):
        output_dir, _ = _run(tmp_path, sample_legacy_format_data)
        chart = output_dir / "benchmark_chart_ghz_float64.png"
        assert chart.exists() and chart.stat().st_size > 0

    def test_multi_trial_format_writes_scaling_and_speedup(self, tmp_path, sample_new_format_data):
        output_dir, written = _run(tmp_path, sample_new_format_data)
        names = {p.name for p in written}
        assert names == {
            "benchmark_chart_ghz_float64.png",
            "benchmark_chart_hea_float64.png",
            "speedup_chart_ghz_float64.png",
            "speedup_chart_hea_float64.png",
        }
        assert all((output_dir / n).exists() for n in names)

    def test_targets_with_different_ranges(self, tmp_path, sample_v2_data):
        """A CPU run stopped early must not break (or truncate) the GPU curve."""
        _, written = _run(tmp_path, sample_v2_data)
        assert {p.name for p in written} == {"benchmark_chart_ghz_float64.png", "speedup_chart_ghz_float64.png"}

    def test_no_speedup_chart_without_cpu_baseline(self, tmp_path):
        data = {"metadata": {}, "results": {"nvidia_ghz": {"4": 0.01, "6": 0.02}}}
        _, written = _run(tmp_path, data)
        assert [p.name for p in written] == ["benchmark_chart_ghz_float64.png"]

    def test_suffix_from_file_name(self, tmp_path):
        from pathlib import Path

        assert file_suffix(Path("data/benchmark_results_float32_evolution.json")) == "float32_evolution"
        assert file_suffix(Path("other.json")) == "other"

    def test_missing_input_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            main(["--input", str(tmp_path / "missing.json"), "--output-dir", str(tmp_path)])

    def test_empty_results_raise(self, tmp_path):
        with pytest.raises(ValueError, match="No results"):
            _run(tmp_path, {"metadata": {}, "results": {}})


class TestSamplingOverhead:
    def _payload(self, scale):
        return {
            "metadata": {"schema_version": 2, "shots": 1000},
            "results": {
                "qpp-cpu_ghz": {"4": {"median": 1.0 * scale}, "6": {"median": 4.0 * scale}},
                "nvidia_ghz": {"4": {"median": 0.5 * scale}, "6": {"median": 0.6 * scale}},
            },
        }

    def test_overhead_chart_when_evolution_sibling_exists(self, tmp_path):
        sample = _write(tmp_path / "benchmark_results_float64.json", self._payload(10))
        evolution = _write(tmp_path / "benchmark_results_float64_evolution.json", self._payload(1))
        written = main(["--input", str(sample), str(evolution), "--output-dir", str(tmp_path / "reports")])
        assert "sampling_overhead_ghz_float64.png" in {p.name for p in written}

    def test_no_overhead_chart_without_sibling(self, tmp_path):
        sample = _write(tmp_path / "benchmark_results_float64.json", self._payload(10))
        written = main(["--input", str(sample), "--output-dir", str(tmp_path / "reports")])
        assert not any(p.name.startswith("sampling_overhead") for p in written)
