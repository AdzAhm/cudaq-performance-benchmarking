"""
Shared test fixtures for the cudaq-performance-benchmarking test suite.

Provides common sample data in both the new multi-trial and legacy formats
to avoid duplicating them across test classes.
"""

import pytest


@pytest.fixture
def sample_new_format_data():
    """Sample benchmark data in the new multi-trial format."""
    return {
        "metadata": {
            "shots": 500,
            "num_trials": 3,
            "evolution_only": False,
            "noise_probability": 0.0,
            "precision": "float64",
            "timestamp": 1720807200.0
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
            }
        }
    }


@pytest.fixture
def sample_legacy_format_data():
    """Sample benchmark data in the legacy flat format."""
    return {
        "metadata": {
            "shots": 500,
            "evolution_only": False,
            "noise_probability": 0.0,
            "precision": "float64",
            "timestamp": 1720807200.0
        },
        "results": {
            "qpp-cpu_ghz": {
                "4": 0.017595,
                "6": 0.017853
            },
            "nvidia_ghz": {
                "4": 0.020000,
                "6": 0.020100
            }
        }
    }
