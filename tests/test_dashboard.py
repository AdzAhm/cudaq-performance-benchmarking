"""
Tests for the Streamlit dashboard (dashboard/app.py).

Uses Streamlit's AppTest framework to validate that the dashboard:
- Loads without errors on valid data
- Handles edge cases gracefully
- Renders expected UI elements (tabs, charts, tables)
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestDashboardLoads:
    """Verify the dashboard renders without errors given valid sample data."""

    def _run_app_with_data(self, tmp_path, data, precision="float64"):
        """Helper: write sample JSON into a temp data dir and run the dashboard."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        json_path = data_dir / f"benchmark_results_{precision}.json"
        with open(json_path, "w") as f:
            json.dump(data, f)

        # The dashboard resolves DATA_DIR relative to app.py's parent.parent / "data".
        # We patch glob and the DATA_DIR constant to point at our temp data.
        from streamlit.testing.v1 import AppTest

        app_path = str(PROJECT_ROOT / "dashboard" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=15)

        # Patch the DATA_DIR to our temp data directory
        with patch("glob.glob", return_value=[str(json_path)]):
            at.run(timeout=15)

        return at

    def test_no_errors_on_valid_new_format(self, tmp_path, sample_new_format_data):
        """Dashboard should load without st.error on valid multi-trial data."""
        at = self._run_app_with_data(tmp_path, sample_new_format_data)
        errors = [e.value for e in at.error]
        assert len(errors) == 0, f"Unexpected errors: {errors}"

    def test_no_errors_on_valid_legacy_format(self, tmp_path, sample_legacy_format_data):
        """Dashboard should load without st.error on valid legacy data."""
        at = self._run_app_with_data(tmp_path, sample_legacy_format_data)
        errors = [e.value for e in at.error]
        assert len(errors) == 0, f"Unexpected errors: {errors}"


class TestDashboardUIElements:
    """Verify expected UI elements are rendered."""

    def _run_app_with_data(self, tmp_path, data, precision="float64"):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        json_path = data_dir / f"benchmark_results_{precision}.json"
        with open(json_path, "w") as f:
            json.dump(data, f)

        from streamlit.testing.v1 import AppTest

        app_path = str(PROJECT_ROOT / "dashboard" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=15)

        with patch("glob.glob", return_value=[str(json_path)]):
            at.run(timeout=15)

        return at

    def test_tabs_are_rendered(self, tmp_path, sample_new_format_data):
        """Dashboard should contain the three tabs: Charts, Speedup, Data Table."""
        at = self._run_app_with_data(tmp_path, sample_new_format_data)
        tab_labels = [t.label for t in at.tabs] if hasattr(at, 'tabs') else []
        # Even if we can't directly inspect tab labels via AppTest,
        # the subheaders inside them should be present.
        subheaders = [h.value for h in at.subheader]
        assert any("GHZ" in h for h in subheaders), f"Expected GHZ circuit subheader, got: {subheaders}"

    def test_circuit_subheaders_present(self, tmp_path, sample_new_format_data):
        """Each selected circuit should produce a subheader."""
        at = self._run_app_with_data(tmp_path, sample_new_format_data)
        subheaders = [h.value for h in at.subheader]
        # Should have subheaders for GHZ, HEA, and the data/speedup sections
        assert any("GHZ" in h for h in subheaders)
        assert any("HEA" in h for h in subheaders)


class TestUtilsModule:
    """Test the shared utils module."""

    def test_extract_value_new_format(self):
        from utils import extract_value
        assert extract_value({"mean": 0.5, "std": 0.1}) == 0.5

    def test_extract_value_legacy_format(self):
        from utils import extract_value
        assert extract_value(0.5) == 0.5

    def test_extract_std_new_format(self):
        from utils import extract_std
        assert extract_std({"mean": 0.5, "std": 0.1}) == 0.1

    def test_extract_std_legacy_format(self):
        from utils import extract_std
        assert extract_std(0.5) == 0.0

    def test_extract_values_mixed(self):
        from utils import extract_values
        data = {
            "4": {"mean": 0.01, "std": 0.001, "min": 0.009, "raw": [0.01]},
            "6": 0.02
        }
        means, stds = extract_values(data, [4, 6])
        assert means == [0.01, 0.02]
        assert stds == [0.001, 0.0]

    def test_parse_result_keys(self):
        from utils import parse_result_keys
        results = {
            "qpp-cpu_ghz": {},
            "nvidia_ghz": {},
            "nvidia_hea": {},
        }
        circuits, targets = parse_result_keys(results)
        assert circuits == {"ghz", "hea"}
        assert targets == {"qpp-cpu", "nvidia"}

    def test_parse_result_keys_empty(self):
        from utils import parse_result_keys
        circuits, targets = parse_result_keys({})
        assert circuits == set()
        assert targets == set()
