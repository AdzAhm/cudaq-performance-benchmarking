"""Tests for the shared result-reading helpers (utils.py)."""

from utils import (
    color_for,
    extract_band,
    extract_std,
    extract_value,
    extract_values,
    is_legacy,
    mode_label,
    parse_key,
    parse_result_keys,
    pick_baseline,
    speedup_series,
    target_label,
    target_series,
)


class TestExtract:
    def test_prefers_median(self):
        assert extract_value({"mean": 0.5, "median": 0.4}) == 0.4

    def test_falls_back_to_mean(self):
        assert extract_value({"mean": 0.5, "std": 0.1}) == 0.5

    def test_requested_statistic(self):
        assert extract_value({"mean": 0.5, "median": 0.4, "min": 0.3}, "min") == 0.3

    def test_legacy_float(self):
        assert extract_value(0.5) == 0.5
        assert extract_std(0.5) == 0.0

    def test_std(self):
        assert extract_std({"mean": 0.5, "std": 0.1}) == 0.1

    def test_band_uses_iqr_when_present(self):
        assert extract_band({"median": 1.0, "p25": 0.9, "p75": 1.2, "std": 0.5}) == (0.9, 1.2)

    def test_median_and_band_computed_from_raw_when_missing(self):
        """Older multi-trial files stored mean/std/min/raw but no median or IQR."""
        val = {"mean": 4.0, "std": 5.0, "min": 1.0, "raw": [1.0, 2.0, 3.0, 4.0, 10.0]}
        assert extract_value(val) == 3.0
        assert extract_value(val, "max") == 10.0
        assert extract_band(val) == (2.0, 4.0)

    def test_band_falls_back_to_std_and_clips_at_zero(self):
        assert extract_band({"mean": 1.0, "std": 0.25}) == (0.75, 1.25)
        assert extract_band({"mean": 0.1, "std": 0.5}) == (0.0, 0.6)

    def test_extract_values_mixed_formats(self):
        data = {"4": {"mean": 0.01, "std": 0.001}, "6": 0.02}
        assert extract_values(data, [4, 6]) == ([0.01, 0.02], [0.001, 0.0])


class TestSeries:
    def test_target_series_sorted_numerically(self):
        data = {"10": 3.0, "4": 1.0, "8": 2.0}
        qubits, centers, _, _ = target_series(data)
        assert qubits == [4, 8, 10]
        assert centers == [1.0, 2.0, 3.0]

    def test_speedup_on_common_points_only(self):
        cpu = {"4": 1.0, "6": 4.0, "8": 16.0}
        gpu = {"4": 1.0, "6": 2.0, "10": 1.0}
        assert speedup_series(cpu, gpu) == ([4, 6], [1.0, 2.0])

    def test_speedup_ignores_zero_latency(self):
        assert speedup_series({"4": 1.0}, {"4": 0.0}) == ([], [])


class TestKeysAndMetadata:
    def test_parse_key(self):
        assert parse_key("qpp-cpu_ghz") == ("qpp-cpu", "ghz")
        assert parse_key("nvidia-mqpu_hea") == ("nvidia-mqpu", "hea")
        assert parse_key("plain") == ("plain", "default")

    def test_parse_result_keys(self):
        circuits, targets = parse_result_keys({"qpp-cpu_ghz": {}, "nvidia_ghz": {}, "nvidia_hea": {}})
        assert circuits == {"ghz", "hea"}
        assert targets == {"qpp-cpu", "nvidia"}

    def test_parse_result_keys_empty(self):
        assert parse_result_keys({}) == (set(), set())

    def test_pick_baseline(self):
        assert pick_baseline(["nvidia", "density-matrix-cpu", "qpp-cpu"]) == "qpp-cpu"
        assert pick_baseline(["nvidia", "density-matrix-cpu"]) == "density-matrix-cpu"
        assert pick_baseline(["nvidia"]) is None

    def test_target_label(self):
        meta = {"targets": {"nvidia_ghz": {"precision": "float64", "mode": "sample"},
                            "nvidia-mqpu_ghz": {"precision": "float32", "mode": "batch", "num_qpus": 4}}}
        assert target_label(meta, "nvidia_ghz") == "nvidia (float64)"
        assert target_label(meta, "nvidia-mqpu_ghz") == "nvidia-mqpu (float32, 4 QPU batch)"
        assert target_label({}, "nvidia_ghz") == "nvidia"

    def test_mode_label(self):
        assert mode_label({"shots": 500}) == "sampling, 500 shots"
        assert mode_label({"evolution_only": True}) == "state evolution only"
        assert "noise" in mode_label({"noise_probability": 0.01})

    def test_is_legacy(self):
        assert is_legacy({})
        assert not is_legacy({"schema_version": 2})

    def test_stable_colors(self):
        assert color_for("nvidia", 0) == color_for("nvidia", 5)
        assert color_for("custom-target", 0) != color_for("custom-target", 1)


class TestCircuitDisplay:
    def test_circuit_title(self):
        from utils import circuit_title

        assert circuit_title("hea", {"hea_layers": 4}) == "HEA (4 layers)"
        assert circuit_title("hea", {}) == "HEA (1 layer)"  # legacy files ran one layer
        assert circuit_title("qft", {}) == "QFT"
        assert circuit_title("default", {}) == "Benchmark"

    def test_gates_per_second(self):
        from utils import gates_per_second

        assert gates_per_second({"median": 0.5, "gates": {"total": 100}}) == 200.0
        assert gates_per_second({"median": 0.5}) is None
        assert gates_per_second(0.5) is None
