"""Keep the Colab notebook in step with the code it drives."""

import ast
import json
import re
import shlex
from pathlib import Path

from tests.conftest import FakeCudaq

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "run_on_colab.ipynb"


def _load():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_lines(nb):
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            yield from "".join(cell["source"]).splitlines()


def _settings(nb):
    """The notebook's settings cell, evaluated: {"MAX_QUBITS": 28, ...}."""
    values = {}
    for line in _code_lines(nb):
        match = re.match(r"^([A-Z_]+) = (.+?)(\s+#.*)?$", line)
        if match:
            values[match.group(1)] = ast.literal_eval(match.group(2))
    return values


def test_notebook_requests_a_gpu():
    nb = _load()
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"


def test_run_all_commands_use_real_flags(load_cli):
    """Every `run_all.py` call in the notebook must parse with the real argument parser."""
    nb = _load()
    settings = _settings(nb)
    parser = load_cli(FakeCudaq(), module="run_all").build_parser()

    commands = [line for line in _code_lines(nb) if "benchmarks/run_all.py" in line]
    assert len(commands) == 2  # quick check + full run
    for line in commands:
        args = line.split("benchmarks/run_all.py", 1)[1]
        args = re.sub(r"\{(\w+)\}", lambda m: str(settings[m.group(1)]), args)
        parser.parse_args(shlex.split(args))  # exits (fails the test) on an unknown flag


def test_settings_are_sensible():
    settings = _settings(_load())
    assert settings["BRANCH"] in ("main", "fix/benchmark-correctness-overhaul")
    assert 20 <= settings["MAX_QUBITS"] <= 32
    assert settings["TIME_BUDGET_S"] > 0
