# FORK-FILE execute-code-child-pythonpath
"""Backport upstream PR 131717: execute_code cell subprocesses do not inherit the runtime site-packages."""
import json
import os
import sys
from pathlib import Path

import pytest

from pm.environments import install_state_dir, runtime_facts_path, site_packages
from tools import code_execution_env, code_execution_tool
from tools.code_kernel import shutdown_all_kernels


@pytest.fixture
def runtime_dependency(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "h"))
    root = Path(code_execution_env.__file__).resolve().parents[1]
    generation = install_state_dir(root) / "environments" / "fixture" / "venv"
    generation.mkdir(parents=True)
    (generation / "pyvenv.cfg").write_text(
        f"version = {sys.version_info.major}.{sys.version_info.minor}.0\n", encoding="utf-8")
    packages = site_packages(generation)
    packages.mkdir(parents=True)
    (packages / "pm_fixture_dependency.py").write_text("VALUE = 'runtime'\n", encoding="utf-8")
    runtime_facts_path(root).write_text(
        json.dumps({"packages": {"venv": {"environment": str(generation)}}}), encoding="utf-8")
    booted_generation = install_state_dir(root) / "environments" / "booted" / "venv"
    booted_generation.mkdir(parents=True)
    (booted_generation / "pyvenv.cfg").write_text(
        f"version = {sys.version_info.major}.{sys.version_info.minor}.0\n", encoding="utf-8")
    booted_packages = site_packages(booted_generation)
    booted_packages.mkdir(parents=True)
    user_lib = tmp_path / "user-lib"
    user_lib.mkdir()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (root, booted_packages, packages, user_lib))))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    shutdown_all_kernels()
    yield packages, booted_packages, user_lib
    shutdown_all_kernels()


def test_cell_subprocess_drops_runtime_site_packages(runtime_dependency, monkeypatch):
    packages, booted_packages, user_lib = runtime_dependency
    monkeypatch.setattr(code_execution_tool, "_load_config", lambda: {"mode": "strict", "timeout": 15})
    child_code = "import os; print(os.environ.get('PYTHONPATH', ''))"
    cell = ("import subprocess, sys\nimport pm_fixture_dependency\n"
            f"out = subprocess.run([sys.executable, '-c', {child_code!r}], capture_output=True, text=True)\n"
            "print('CHILD=' + out.stdout.strip())")
    result = json.loads(code_execution_tool.execute_code(
        cell,
        task_id="fork-child-pythonpath",
    ))
    assert result["status"] == "success", result
    child_entries = result["output"].split("CHILD=", 1)[1].strip().split(os.pathsep)
    assert str(packages) not in child_entries
    assert str(booted_packages) not in child_entries
    assert child_entries[-1] == str(user_lib)
