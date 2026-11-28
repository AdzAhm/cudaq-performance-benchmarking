"""
Tests for the Streamlit dashboard (dashboard/app.py) using Streamlit's AppTest.

Skipped automatically when streamlit or plotly are not installed.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit", reason="streamlit not installed")
pytest.importorskip("plotly", reason="plotly not installed")

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def _run_app_with_data(tmp_path, data, name="benchmark_results_float64.json"):
    """Write one result file and run the dashboard against it."""
    from streamlit.testing.v1 import AppTest

    json_path = tmp_path / name
    json_path.write_text(json.dumps(data))
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    with patch("glob.glob", return_value=[str(json_path)]):
        at.run(timeout=30)
    return at


def _subheaders(at):
    return [h.value for h in at.subheader]


class TestDashboardLoads:
    def test_no_errors_on_multi_trial_format(self, tmp_path, sample_new_format_data):
        at = _run_app_with_data(tmp_path, sample_new_format_data)
        assert not at.exception, at.exception
        assert [e.value for e in at.error] == []

    def test_no_errors_on_legacy_format(self, tmp_path, sample_legacy_format_data):
        at = _run_app_with_data(tmp_path, sample_legacy_format_data)
        assert not at.exception, at.exception
        assert [e.value for e in at.error] == []

    def test_no_errors_on_schema_v2(self, tmp_path, sample_v2_data):
        at = _run_app_with_data(tmp_path, sample_v2_data)
        assert not at.exception, at.exception
        assert [e.value for e in at.error] == []

    def test_error_when_no_data(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP_PATH, default_timeout=30)
        with patch("glob.glob", return_value=[]):
            at.run(timeout=30)
        assert any("No JSON benchmark data" in e.value for e in at.error)


class TestDashboardContent:
    def test_circuit_subheaders(self, tmp_path, sample_new_format_data):
        subheaders = _subheaders(_run_app_with_data(tmp_path, sample_new_format_data))
        assert any("GHZ" in h for h in subheaders)
        assert any("HEA" in h for h in subheaders)

    def test_legacy_files_warn_about_precision(self, tmp_path, sample_new_format_data):
        at = _run_app_with_data(tmp_path, sample_new_format_data)
        assert any("float32" in w.value for w in at.warning)

    def test_v2_files_do_not_show_precision_warning(self, tmp_path, sample_v2_data):
        at = _run_app_with_data(tmp_path, sample_v2_data)
        assert not any("precision tracking" in w.value for w in at.warning)
        assert any("Skipped nvidia-mqpu" in w.value for w in at.warning)

    def test_run_details_tab(self, tmp_path, sample_v2_data):
        assert "Run Details" in _subheaders(_run_app_with_data(tmp_path, sample_v2_data))
