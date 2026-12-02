"""Keep the Colab notebooks in step with the code they drive."""

import ast
import json
import re
import shlex
import sys
from pathlib import Path

import pytest

from tests.conftest import FakeCudaq

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
CASES = [
    # (notebook, script it calls, how many calls)
    ("run_on_colab.ipynb", "benchmarks/run_all.py", 2),
    ("run_experiments_on_colab.ipynb", "experiments/run_experiments.py", 1),
]


def _load(name):
    return json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))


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


def _parser_for(script, load_cli, monkeypatch):
    if script == "benchmarks/run_all.py":
        return load_cli(FakeCudaq(), module="run_all").build_parser()
    monkeypatch.setitem(sys.modules, "cudaq", FakeCudaq())
    from experiments import run_experiments

    return run_experiments.build_parser()


@pytest.mark.parametrize(("name", "_script", "_calls"), CASES)
def test_notebook_requests_a_gpu(name, _script, _calls):
    nb = _load(name)
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert _settings(nb)["BRANCH"] == "main"


@pytest.mark.parametrize(("name", "script", "calls"), CASES)
def test_script_calls_use_real_flags(name, script, calls, load_cli, monkeypatch):
    """Every call in the notebook must parse with the script's real argument parser."""
    nb = _load(name)
    values = {k: str(v) for k, v in _settings(nb).items()}
    values["quick_flag"] = "--quick"
    parser = _parser_for(script, load_cli, monkeypatch)

    commands = [line for line in _code_lines(nb) if script in line]
    assert len(commands) == calls
    for line in commands:
        args = line.split(script, 1)[1]
        args = re.sub(r"\{(\w+)\}", lambda m: values[m.group(1)], args)
        parser.parse_args(shlex.split(args))  # exits (fails the test) on an unknown flag or value


def test_benchmark_notebook_settings_are_sensible():
    settings = _settings(_load("run_on_colab.ipynb"))
    assert 20 <= settings["MAX_QUBITS"] <= 32
    assert settings["TIME_BUDGET_S"] > 0


def test_experiments_notebook_runs_known_experiments():
    from experiments.run_experiments import EXPERIMENTS

    only = _settings(_load("run_experiments_on_colab.ipynb"))["ONLY"].split()
    assert set(only) <= set(EXPERIMENTS)


def _cell_containing(nb, needle):
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and needle in source:
            return source
    raise AssertionError(f"no code cell contains {needle!r}")


class _Done:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


@pytest.mark.parametrize(("name", "_script", "_calls"), CASES)
def test_gpu_cell_stops_run_all_without_a_gpu(name, _script, _calls, monkeypatch):
    """Regression: a failing '!nvidia-smi' did not stop Run all, so a CPU-only runtime ran for an hour."""
    cell = _cell_containing(_load(name), 'shutil.which("nvidia-smi")')
    import shutil
    import subprocess

    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="No GPU is attached"):
        exec(compile(cell, name, "exec"), {})

    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done(stdout="name, memory.total\nTesla T4, 15360 MiB\n"))
    exec(compile(cell, name, "exec"), {})  # a GPU is present: no error


@pytest.mark.parametrize(("name", "_script", "_calls"), CASES)
def test_cudaq_check_cell_stops_when_nvidia_target_fails(name, _script, _calls, monkeypatch):
    cell = _cell_containing(_load(name), "cudaq.set_target('nvidia', option='fp64')")
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done(1, stderr="libnvidia-ml.so.1: cannot open"))
    with pytest.raises(RuntimeError, match="CUDA-Q cannot use the GPU"):
        exec(compile(cell, name, "exec"), {})

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done(0, stdout="ok"))
    exec(compile(cell, name, "exec"), {})
