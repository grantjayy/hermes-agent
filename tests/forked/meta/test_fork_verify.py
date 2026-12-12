# FORK-FILE foundation
"""Ownership uses source bytes as data; command controls run the canonical runner."""

import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/fork_verify.py"
ACCEPTANCE = "tests/forked/acceptance/test_chain.py"
META = "tests/forked/meta/test_guard.py"

PIPELINE_UPSTREAM = (
    "def load(name):\n"
    "    return name\n"
    "\n"
    "\n"
    "def transform(value):\n"
    "    return value\n"
    "\n"
    "\n"
    "def store(value):\n"
    "    return value\n"
)
# One requirement, three disjoint segments in one file: insertion-only, a replacement,
# and a pure deletion carried by an empty payload plus the exact upstream text.
PIPELINE_SEGMENTS = (
    "# FORK-BEGIN chain-source-import\n"
    "from producer import produce\n"
    "# FORK-END chain-source-import\n"
    "def load(name):\n"
    "    return name\n"
    "\n"
    "\n"
    "def transform(value):\n"
    "# FORK-BEGIN chain-transform-result\n"
    "    return produce()\n"
    "# FORK-END chain-transform-result\n"
    "\n"
    "\n"
    "# FORK-BEGIN chain-store-removal\n"
    "# FORK-END chain-store-removal\n"
)
SEGMENT_REPLACEMENTS = {
    "pipeline.py#chain-transform-result": "    return value\n",
    "pipeline.py#chain-store-removal": "def store(value):\n    return value\n",
}
SEGMENT_OWNERS = {
    "pipeline.py#chain-source-import": "chain",
    "pipeline.py#chain-transform-result": "chain",
    "pipeline.py#chain-store-removal": "chain",
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "config", "user.name", "Fixture")
    (root / "producer.py").write_text("def produce():\n    return 0\n")
    # Unchanged upstream sibling; the segment tests narrow it into several fences.
    (root / "pipeline.py").write_text(PIPELINE_UPSTREAM)
    (root / ".gitignore").write_text("ignored/\n__pycache__/\n.pytest_cache/\n")
    # Retired CI metadata beside a preserved template, both pinned upstream.
    (root / ".github/workflows").mkdir(parents=True)
    (root / ".github/workflows/ci.yml").write_text("name: ci\n")
    (root / ".github/ISSUE_TEMPLATE").mkdir()
    (root / ".github/ISSUE_TEMPLATE/bug.yml").write_text("name: bug\n")
    (root / "scripts").mkdir()
    for name in (
        "run_tests.sh", "_activation.sh", "run_tests_parallel.py",
        "run_tests_launch.py", "run_tests_fork_child.py", "run_tests_pooled.py",
        "run_tests/precompile.py", "ci/list_os_marked_tests.py",
    ):
        (root / "scripts" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SCRIPT.parent / name, root / "scripts" / name)
    git(root, "add", ".")
    git(root, "commit", "-qm", "upstream")
    upstream = git(root, "rev-parse", "HEAD")
    docs = root / "docs/private-fork"
    docs.mkdir(parents=True)
    for name, code in {
        ACCEPTANCE: "def test_chain():\n    from producer import produce\n    assert produce() == 7\n",
        META: "def test_guard():\n    from producer import produce\n    assert callable(produce)\n",
    }.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code)
    baseline = {
        "version": 1,
        "upstream": upstream,
        "requirements": [
            {
                "id": "chain",
                "outcome": "Producer reaches consumer",
                "mode": "core",
                "tests": [ACCEPTANCE],
            },
            {
                "id": "foundation",
                "outcome": "Guard remains protected",
                "mode": "core",
                "tests": [META],
            },
        ],
    }
    (docs / "requirements.json").write_text(json.dumps(baseline))
    git(root, "add", ".")
    git(root, "commit", "-qm", "reviewed requirements")
    reviewed = git(root, "rev-parse", "HEAD")
    ledger = {
        "version": 1,
        "requirements": [
            {
                "id": "chain",
                "status": "implemented",
                "paths": [],
                "brackets": ["producer.py#chain"],
            },
            {
                "id": "foundation",
                "status": "implemented",
                "paths": [META],
                "brackets": [],
            },
        ],
        "files": {
            "docs/private-fork/requirements.json": "foundation",
            "docs/private-fork/ledger.json": "foundation",
            "docs/private-fork/feature-inventory.md": "foundation",
            ACCEPTANCE: "chain",
            META: "foundation",
        },
        "replacements": {"producer.py#chain": "def produce():\n    return 0\n"},
    }
    (docs / "ledger.json").write_text(json.dumps(ledger))
    (root / "producer.py").write_text(
        "# FORK-BEGIN chain\ndef produce():\n    return 7\n# FORK-END chain\n"
    )
    load().generate_inventory(root)
    return root, reviewed


def load():
    spec = importlib.util.spec_from_file_location("fork_verify", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check(repo):
    root, ref = repo
    return load().verify_structure(root, ref)


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("delete-test", f"missing required test: {ACCEPTANCE}"),
        ("remove-requirement-producer", "requirement set differs from approval"),
        ("rewrite-baseline", "approved requirement baseline changed"),
        ("rogue", "unowned new file: rogue.py"),
        ("corrupt", "JSONDecodeError"),
        ("delete-foundation-and-owner", f"missing required test: {META}"),
        ("pending-existing-deleted", f"missing required test: {ACCEPTANCE}"),
    ],
)
def test_positive_and_mutations(repo, mutation, diagnostic):
    # Function-scoped fixture: every mutation starts from independently passing state.
    root, _ = repo
    assert check(repo)["structural_ok"]
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    baseline = root / "docs/private-fork/requirements.json"
    if mutation == "delete-test":
        (root / ACCEPTANCE).unlink()
    elif mutation == "remove-requirement-producer":
        ledger["requirements"] = []
        (root / "producer.py").write_text("def produce():\n    return 0\n")
    elif mutation == "rewrite-baseline":
        baseline.write_text('{"version":1,"requirements":[]}')
    elif mutation == "rogue":
        (root / "rogue.py").write_text("undeclared = True\n")
    elif mutation == "corrupt":
        baseline.write_text("{broken")
    elif mutation == "delete-foundation-and-owner":
        (root / META).unlink()
        del ledger["files"][META]
        ledger["requirements"][1]["paths"] = []
    elif mutation == "pending-existing-deleted":
        ledger["requirements"][0]["status"] = "pending"
        (root / ACCEPTANCE).unlink()
    ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"]
    assert any(diagnostic in error for error in report["errors"]), report


@pytest.mark.parametrize(
    "kind,diagnostic",
    [
        ("rogue", "unowned new file: ignored/new.py"),
        ("binary", "binary change rejected: ignored/new.py"),
        ("executable", "new executable rejected: ignored/new.py"),
        ("symlink", "deletion/symlink/non-file rejected: ignored/new.py"),
        ("parent-symlink", "deletion/symlink/non-file rejected: ignored/new.py"),
    ],
)
def test_ignored_source_cannot_bypass_delta(repo, tmp_path, kind, diagnostic):
    root, _ = repo
    assert check(repo)["structural_ok"]
    target = root / "ignored/new.py"
    if kind == "parent-symlink":
        external = tmp_path / "external"
        external.mkdir()
        (external / "new.py").write_text("value = 7\n")
        target.parent.symlink_to(external, target_is_directory=True)
    else:
        target.parent.mkdir()
        if kind == "symlink":
            target.symlink_to(root / "producer.py")
        else:
            target.write_bytes(b"binary\0data" if kind == "binary" else b"value = 7\n")
            if kind == "executable":
                target.chmod(0o755)
    if kind != "rogue":
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["files"]["ignored/new.py"] = "chain"
        ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"]
    assert diagnostic in report["errors"], report


def invoke(repo, home, command="release", machine=None, options=(), ambient=None):
    root, ref = repo
    if machine is None:
        machine = {
            "errors": [],
            "venv": True,
            "executables": {"fixture": True},
            "validation": {
                name: {"status": "passed"}
                for name in (
                    "empty_config_discovery",
                    "configured_plugins",
                    "optional_dependencies",
                )
            },
        }
    # Only machine availability is a fixture boundary. The actual main, structure
    # checker and unchanged canonical runner execute in this subprocess.
    code = (
        "import runpy; from pathlib import Path; "
        f"m=runpy.run_path({str(SCRIPT)!r}); "
        "m['main'].__globals__['preflight']=lambda root,env: "
        f"{machine!r}; "
        "raise SystemExit(m['main']())"
    )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            command,
            "--root",
            str(root),
            "--reviewed-ref",
            ref,
            *options,
        ],
        env={**load().isolated_env(home), **(ambient or {})},
        capture_output=True,
        text=True,
    )


def command(repo, home, command="release", machine=None, options=(), ambient=None):
    result = invoke(repo, home, command, machine, options, ambient)
    assert result.stdout, result.stderr
    return result, json.loads(result.stdout)


def test_owned_runtime_location_is_not_exempt(repo):
    root, _ = repo
    assert check(repo)["structural_ok"]
    target = root / ".venv/owned.py"
    target.parent.mkdir()
    target.write_bytes(b"not-text\0")
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["files"][".venv/owned.py"] = "chain"
    ledger_path.write_text(json.dumps(ledger))
    assert "binary change rejected: .venv/owned.py" in check(repo)["errors"]


@pytest.mark.parametrize("tracking", ["untracked", "staged", "committed"])
@pytest.mark.parametrize(
    "filename",
    [
        ".pytest_cache/rogue.py",
        ".pytest_cache/v/cache/rogue.py",
        ".ruff_cache/rogue.py",
        ".ruff_cache/0.15.1/rogue.py",
        ".venv/lib/rogue.py",
        "venv/lib/rogue.py",
        "__pycache__/rogue.pyc",
        ".pytest_cache/v/cache/nodeids",
        ".ruff_cache/0.15.1/123456789",
    ],
)
def test_cache_tracking_and_source_boundary(repo, tracking, filename):
    root, _ = repo
    assert check(repo)["structural_ok"]
    target = root / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("unowned_source = True\n")
    if tracking != "untracked":
        git(root, "add", "-f", filename)
        if tracking == "committed":
            git(root, "commit", "-qm", "cache source probe")
    report = check(repo)
    exempt = tracking == "untracked" and filename in {
        ".venv/lib/rogue.py",
        "venv/lib/rogue.py",
        "__pycache__/rogue.pyc",
        ".pytest_cache/v/cache/nodeids",
        ".ruff_cache/0.15.1/123456789",
    }
    assert report["structural_ok"] is exempt, report
    if not exempt:
        assert f"unowned new file: {filename}" in report["errors"]


def test_actual_generated_cache_outputs(repo):
    root, _ = repo
    result, report = command(repo, root.parent / "cache-home")
    assert result.returncode == 0, (report, result.stderr)
    assert (root / ".pytest_cache/v/cache/nodeids").is_file()
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "producer.py"],
        cwd=root,
        env=load().isolated_env(root.parent / "ruff-home"),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert list((root / ".ruff_cache").glob("*/*"))
    assert check(repo)["structural_ok"]


def test_native_bytecode_fingerprint_is_an_untracked_generated_artifact(repo, monkeypatch):
    root, _ = repo
    from hermes_cli import main as hermes_main
    from hermes_cli.main_web_build import _record_bytecode_fingerprint

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", root)
    _record_bytecode_fingerprint()

    assert (root / ".bytecode-fingerprint").is_file()
    report = check(repo)
    assert report["structural_ok"], report


@pytest.mark.parametrize("mutation", ["directory", "symlink", "tmp", "nested"])
def test_bytecode_fingerprint_exemption_is_exact_and_safe(repo, tmp_path, mutation):
    root, _ = repo
    target = root / ".bytecode-fingerprint"
    if mutation == "directory":
        target.mkdir()
        (target / "entry").write_text("stamp")
    elif mutation == "symlink":
        target.symlink_to(root / "producer.py")
    elif mutation == "tmp":
        target.with_name(".bytecode-fingerprint.tmp").write_text("stamp")
    else:
        target.parent.joinpath("nested").mkdir()
        target.parent.joinpath("nested/.bytecode-fingerprint").write_text("stamp")

    report = check(repo)
    assert not report["structural_ok"]
    rejected = ".bytecode-fingerprint" if mutation in {"directory", "symlink"} else (
        ".bytecode-fingerprint.tmp" if mutation == "tmp" else "nested/.bytecode-fingerprint"
    )
    assert any(rejected in error for error in report["errors"]), report


@pytest.mark.parametrize("execute_bit", [stat.S_IXUSR, stat.S_IXGRP, stat.S_IXOTH])
def test_executable_bytecode_fingerprint_is_not_exempt(repo, execute_bit):
    root, _ = repo
    target = root / ".bytecode-fingerprint"
    target.write_text("stamp")
    target.chmod(0o644 | execute_bit)

    report = check(repo)
    assert not report["structural_ok"]
    assert any(".bytecode-fingerprint" in error for error in report["errors"]), report


def test_tracked_bytecode_fingerprint_is_not_exempt(repo):
    root, _ = repo
    target = root / ".bytecode-fingerprint"
    target.write_text("tracked stamp")
    git(root, "add", target.name)
    report = check(repo)
    assert not report["structural_ok"]
    assert any(".bytecode-fingerprint" in error for error in report["errors"]), report


@pytest.mark.parametrize("unchecked", ["configured_plugins", "optional_dependencies"])
def test_real_preflight_limits_block_otherwise_ready_release(repo, tmp_path, unchecked):
    module = load()
    machine = module.preflight(
        SCRIPT.parents[1], module.isolated_env(tmp_path / "probe-home")
    )
    validation = machine["validation"]
    assert validation["empty_config_discovery"]["status"] == "passed", machine
    for name in ("configured_plugins", "optional_dependencies"):
        assert validation[name]["status"] == "not_checked"
        assert validation[name]["reason"]
    assert machine["live_gateway_verified"] is False
    # Only host availability is replaced; real producer's unsupported states survive.
    machine.update(errors=[], venv=True, executables={"fixture": True})
    for name in ("configured_plugins", "optional_dependencies"):
        if name != unchecked:
            validation[name] = {"status": "passed"}
    result, report = command(repo, tmp_path / "gate-home", machine=machine)
    assert report["structural_ok"] and not report["pending"]
    assert report["test_exit"] == 0
    assert not report["release_ready"]
    assert result.returncode == 1


def test_command_executes_acceptance_outside_meta(repo, tmp_path):
    result, report = command(repo, tmp_path / "home")
    assert result.returncode == 0, (report, result.stderr)
    assert report["release_ready"] is True
    root, _ = repo
    (root / "producer.py").write_text(
        "# FORK-BEGIN chain\ndef produce():\n    return -1\n# FORK-END chain\n"
    )
    assert check(repo)["structural_ok"]
    result, report = command(repo, tmp_path / "home")
    assert result.returncode != 0
    assert report["test_exit"] != 0
    assert report["release_ready"] is False
    assert report["test_paths"] == ["tests/forked/meta/", ACCEPTANCE]
    assert "test_chain" in result.stderr


def test_command_propagates_only_runner_failure(repo, tmp_path):
    root, _ = repo
    # The runner failure is an owned replacement, so structural readiness survives.
    runner = root / "scripts/run_tests.sh"
    original = runner.read_text()
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["brackets"].append("scripts/run_tests.sh#chain")
    ledger["replacements"]["scripts/run_tests.sh#chain"] = original
    ledger_path.write_text(json.dumps(ledger))
    runner.write_text("# FORK-BEGIN chain\n" + original + "# FORK-END chain\n")
    result, report = command(repo, tmp_path / "home")
    assert result.returncode == 0, (report, result.stderr)
    assert report["release_ready"] is True
    runner.write_text("# FORK-BEGIN chain\nexit 23\n# FORK-END chain\n")
    result, report = command(repo, tmp_path / "home")
    assert report["structural_ok"] is True, report
    assert not report["preflight"]["errors"]
    assert not report["pending"]
    assert report["test_exit"] == 23
    assert result.returncode != 0
    assert report["release_ready"] is False


def test_pending_selectors_exclude_absent_and_keep_existing(repo, tmp_path):
    root, _ = repo
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["status"] = "pending"
    ledger_path.write_text(json.dumps(ledger))
    baseline_path = root / "docs/private-fork/requirements.json"
    baseline = json.loads(baseline_path.read_text())
    baseline["requirements"][0]["tests"].append(
        "tests/forked/acceptance/test_future.py"
    )
    baseline_path.write_text(json.dumps(baseline))
    git(root, "add", "docs/private-fork/requirements.json")
    git(root, "commit", "-qm", "review pending future mapping")
    repo = root, git(root, "rev-parse", "HEAD")
    load().generate_inventory(root)
    result, report = command(repo, tmp_path / "home", "foundation")
    assert result.returncode == 0, (report, result.stderr)
    assert report["test_paths"] == ["tests/forked/meta/", ACCEPTANCE]
    assert report["release_ready"] is False
    result, report = command(repo, tmp_path / "home")
    assert result.returncode != 0
    assert report["test_exit"] == 0
    assert report["pending"] == ["chain"]


PASSING_SUITE = "def test_passes() -> None:\n    assert True\n"
# Each staged suite records what it received; the JUnit path the verifier chose keeps
# the record outside every source. A writable staged source would be overwritten here.
RECORDING_SUITE = """import json
import os
from pathlib import Path


def test_record(request) -> None:
    source = Path(__file__).resolve()
    try:
        source.write_text("tampered")
    except OSError as exc:
        writable = type(exc).__name__
    else:
        writable = "written"
    Path(request.config.option.xmlpath).with_suffix(".json").write_text(json.dumps({
        "args": [str(arg) for arg in request.config.invocation_params.args],
        "file": str(source),
        "python": os.environ.get("FIXTURE_PYTHON"),
        "writable": writable,
    }))
"""


def suite_options(*names):
    """A plugin conftest that accepts exactly the plugin-specific suite flags."""
    return "def pytest_addoption(parser) -> None:\n" + "".join(
        f"    parser.addoption({name!r})\n" for name in names
    )


def plugin_checkout(parent, name, files):
    """A standalone plugin repository: an extraction base, then one reviewed commit."""
    checkout = parent / name
    checkout.mkdir(parents=True)
    git(checkout, "init", "-q")
    git(checkout, "config", "user.email", "fixture@example.invalid")
    git(checkout, "config", "user.name", "Fixture")
    git(checkout, "commit", "--allow-empty", "-qm", "extraction base " + name)
    base = git(checkout, "rev-parse", "HEAD")
    source = {
        "__init__.py": "def register(ctx: object) -> None:\n    pass\n",
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\n",
        "requirements.txt": "",
        **files,
    }
    if any(relative.startswith("tests/") for relative in files):
        # Every standalone repository scaffold carries this; it makes `tests/` the
        # suite rootdir, so the plugin's own package entry is never collected.
        source.setdefault("tests/pytest.ini", "[pytest]\naddopts = -q\n")
    for relative, text in source.items():
        (checkout / relative).parent.mkdir(parents=True, exist_ok=True)
        (checkout / relative).write_text(text)
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "reviewed plugin")
    return checkout, base, sorted(source)


def plugin_record(base, files, requirement="chain", tools=("probe",)):
    return {"base": base, "requirement": requirement, "files": list(files), "tools": list(tools)}


def plugin_gate(root, records):
    """Own the copied verifier support and declare one ledger record per repository."""
    support = {
        "scripts/fork_verify.py": SCRIPT,
        "tests/forked/pytest_inputs.py": SCRIPT.parents[1] / "tests/forked/pytest_inputs.py",
        # The receipt hook evaluates the real platforms() gate, not a copy of its rules.
        "tests/_fixtures/__init__.py": SCRIPT.parents[1] / "tests/_fixtures/__init__.py",
        "tests/_fixtures/platform_gating.py": SCRIPT.parents[1] / "tests/_fixtures/platform_gating.py",
    }
    for name, source in support.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, root / name)
    (root / "tests/__init__.py").write_text("")
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    paths = ledger["requirements"][1]["paths"]
    for name in (*support, "tests/__init__.py"):
        ledger["files"][name] = "foundation"
        if name not in paths:
            paths.append(name)
    ledger["external"] = records
    ledger_path.write_text(json.dumps(ledger))


def plugin_manifest(target, entries):
    target.write_text(json.dumps({
        name: {"checkout": str(checkout), "ref": ref, "test_python": str(python)}
        for name, (checkout, ref, python) in entries.items()
    }))
    return target


def interpreter(directory, name):
    """A distinct test interpreter path that marks every process it starts."""
    directory.mkdir(parents=True, exist_ok=True)
    wrapper = directory / name
    wrapper.write_text(f'#!/bin/sh\nFIXTURE_PYTHON={name} exec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    return wrapper


def plugin_command(repo, tmp_path, manifest, *extra):
    receipts = tmp_path / "receipts"
    receipts.mkdir(exist_ok=True)
    return command(repo, tmp_path / "home", options=[
        "--fork-plugins", str(manifest), "--fork-receipt-directory", str(receipts), *extra,
    ])


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("none", None),
        ("dirty", "dirty plugin checkout"),
        ("staged", "staged plugin divergence"),
        ("untracked", "unowned plugin untracked or ignored files"),
        ("ignored", "unowned plugin untracked or ignored files"),
        ("stale-ref", "plugin HEAD differs from reviewed ref"),
        ("foreign-base", "is not a commit"),
        ("unowned", "unowned plugin tracked files"),
        ("missing-owned", "owned file missing from plugin ref"),
        ("executable", "unsupported plugin mode: tool.py"),
        ("symlink", "plugin checkout symlink rejected"),
        ("interpreter", "test interpreter probe failed"),
        # A no-op executable that prints only the native flag is not a Python receipt.
        ("probe-noop", "test interpreter probe failed: incomplete receipt"),
        ("probe-malformed", "test interpreter probe failed: malformed executable"),
    ],
)
def test_one_repository_failure_is_never_hidden_by_another(repo, tmp_path, mutation, diagnostic):
    root, _ = repo
    sources = tmp_path / "sources"
    alpha, alpha_base, alpha_files = plugin_checkout(
        sources, "hermes-alpha", {"tests/test_alpha.py": PASSING_SUITE}
    )
    beta, beta_base, beta_files = plugin_checkout(
        sources, "hermes-beta", {"tests/test_beta.py": PASSING_SUITE}
    )
    records = {
        "hermes-alpha": plugin_record(alpha_base, alpha_files),
        "hermes-beta": plugin_record(beta_base, beta_files),
    }
    python = Path(sys.executable)
    inputs = {
        "hermes-alpha": [alpha, git(alpha, "rev-parse", "HEAD"), python],
        "hermes-beta": [beta, git(beta, "rev-parse", "HEAD"), python],
    }
    entry = alpha / "__init__.py"
    original = entry.read_text()

    def staged():
        entry.write_text(original + "staged = True\n")
        git(alpha, "add", "__init__.py")
        entry.write_text(original)

    def ignored():
        (alpha / ".git/info/exclude").write_text("*.log\n")
        (alpha / "debug.log").write_text("ignored artifact\n")

    def committed(name, executable):
        added = alpha / name
        added.write_text("value = True\n")
        if executable:
            added.chmod(0o755)
            records["hermes-alpha"]["files"].append(name)
        git(alpha, "add", name)
        git(alpha, "commit", "-qm", mutation)
        inputs["hermes-alpha"][1] = git(alpha, "rev-parse", "HEAD")

    def symlink():
        link = tmp_path / "alpha-link"
        link.symlink_to(alpha, target_is_directory=True)
        inputs["hermes-alpha"][0] = link

    def not_python():
        fake = tmp_path / "not-python"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        inputs["hermes-alpha"][2] = fake

    def probe_stub(receipt):
        fake = tmp_path / "probe-stub"
        fake.write_text("#!/bin/sh\nprintf '%s\\n' " + shlex.quote(json.dumps(receipt)) + "\n")
        fake.chmod(0o755)
        inputs["hermes-alpha"][2] = fake

    # Every promised field is present but the executable is not an absolute real path.
    complete = {
        "executable": "python3", "version": "3.11.16", "implementation": "cpython",
        "prefix": "/fixture", "base_prefix": "/fixture", "machine": "x86_64",
        "translated": False, "pytest": "9.1.1", "encodings": "/fixture/encodings/__init__.py",
    }
    mutations = {
        "none": lambda: None,
        "dirty": lambda: entry.write_text(original + "changed = True\n"),
        "staged": staged,
        "untracked": lambda: (alpha / "rogue.py").write_text("rogue = True\n"),
        "ignored": ignored,
        "stale-ref": lambda: inputs["hermes-alpha"].__setitem__(1, alpha_base),
        "foreign-base": lambda: records["hermes-alpha"].__setitem__("base", beta_base),
        "unowned": lambda: committed("extra.py", False),
        "missing-owned": lambda: records["hermes-alpha"]["files"].append("absent.py"),
        "executable": lambda: committed("tool.py", True),
        "symlink": symlink,
        "interpreter": not_python,
        "probe-noop": lambda: probe_stub({"translated": False}),
        "probe-malformed": lambda: probe_stub(complete),
    }
    mutations[mutation]()
    plugin_gate(root, records)
    manifest = plugin_manifest(tmp_path / "plugins.json", inputs)
    result, report = plugin_command(repo, tmp_path, manifest)
    plugins = report["external"]["plugins"]
    assert plugins["hermes-beta"]["status"] == "passed", report["external"]
    if diagnostic is None:
        assert plugins["hermes-alpha"]["status"] == "passed", report["external"]
        assert result.returncode == 0, (report, result.stderr)
        assert report["release_ready"] is True
        assert {name: item["status"] for name, item in report["plugin_tests"].items()} == {
            "hermes-alpha": "passed", "hermes-beta": "passed",
        }
        return
    assert plugins["hermes-alpha"]["status"] == "failed", report["external"]
    assert diagnostic in plugins["hermes-alpha"]["reason"], report["external"]
    assert report["external"]["status"] == "failed"
    assert report["structural_ok"] is False
    assert report["test_exit"] != 0
    assert not report.get("plugin_tests")
    assert report["release_ready"] is False
    assert result.returncode == 1


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("missing-entry", "missing plugin input"),
        ("unknown-entry", "unknown plugin input"),
        ("duplicate-key", "duplicate JSON key"),
        ("aliased", "aliased plugin checkouts"),
        ("no-interpreter", "plugin input needs exactly checkout, ref and test_python"),
        ("relative", "plugin checkout must be a normalized absolute path"),
        ("short-ref", "plugin ref must be a full commit SHA"),
    ],
)
def test_plugin_manifest_rejects_wrong_missing_duplicate_and_aliased_entries(
    repo, tmp_path, mutation, diagnostic
):
    root, _ = repo
    checkouts, records = {}, {}
    for name in ("hermes-alpha", "hermes-beta"):
        checkout, base, files = plugin_checkout(tmp_path / "sources", name, {})
        checkouts[name] = (checkout, git(checkout, "rev-parse", "HEAD"))
        records[name] = plugin_record(base, files)
    plugin_gate(root, records)
    entries = {
        name: {"checkout": str(checkout), "ref": ref, "test_python": sys.executable}
        for name, (checkout, ref) in checkouts.items()
    }
    alpha, beta = entries["hermes-alpha"], entries["hermes-beta"]
    duplicate = json.dumps(entries)[:-1] + f', "hermes-beta": {json.dumps(beta)}' + "}"
    mutations = {
        "missing-entry": lambda: entries.pop("hermes-beta"),
        "unknown-entry": lambda: entries.__setitem__("hermes-gamma", dict(beta)),
        "duplicate-key": lambda: None,
        "aliased": lambda: beta.__setitem__("checkout", alpha["checkout"]),
        "no-interpreter": lambda: beta.pop("test_python"),
        "relative": lambda: alpha.__setitem__("checkout", "sources/hermes-alpha"),
        "short-ref": lambda: alpha.__setitem__("ref", alpha["ref"][:12]),
    }
    mutations[mutation]()
    manifest = tmp_path / "plugins.json"
    manifest.write_text(duplicate if mutation == "duplicate-key" else json.dumps(entries))
    result, report = plugin_command(repo, tmp_path, manifest)
    assert report["external"]["status"] == "failed", report["external"]
    assert diagnostic in report["external"]["reason"], report["external"]
    assert report["structural_ok"] is False
    assert report["test_exit"] != 0 and not report.get("plugin_tests")
    assert report["release_ready"] is False
    assert result.returncode == 1


def staged_suite_fixture(repo, tmp_path):
    """Harness, Parakeet, query (with its nested eval) and a plain repository."""
    root, _ = repo
    pythons = tmp_path / "pythons"
    repositories = {
        "hermes-coding-harnesses": {
            "tests/conftest.py": suite_options("--gjc-sdk-root", "--gjc-evidence-directory"),
            "tests/test_harness_suite.py": RECORDING_SUITE,
        },
        "hermes-parakeet-transcription": {
            "tests/conftest.py": suite_options(
                "--parakeet-resources", "--parakeet-receipt", "--parakeet-runtime-python"
            ),
            "tests/test_parakeet_suite.py": RECORDING_SUITE,
        },
        "hermes-query-expansion": {
            "tests/test_query_suite.py": RECORDING_SUITE,
            "evals/query-expansion/tests/test_harness.py": RECORDING_SUITE,
        },
        "hermes-plain": {"tests/test_plain_suite.py": RECORDING_SUITE},
    }
    records, entries = {}, {}
    for name, files in repositories.items():
        checkout, base, owned = plugin_checkout(tmp_path / "sources", name, files)
        records[name] = plugin_record(base, owned)
        entries[name] = [checkout, git(checkout, "rev-parse", "HEAD"), interpreter(pythons, name)]
    plugin_gate(root, records)
    resources = tmp_path / "resources"
    (resources / "gjc-sdk").mkdir(parents=True)
    return records, entries, resources


def suite_records(report, name):
    return [
        (call, json.loads(Path(call["junit"]).with_suffix(".json").read_text()))
        for call in report["plugin_tests"][name]["invocations"]
    ]


def test_every_staged_suite_runs_through_the_canonical_runner(repo, tmp_path):
    records, entries, resources = staged_suite_fixture(repo, tmp_path)
    manifest = plugin_manifest(tmp_path / "plugins.json", entries)
    result, report = plugin_command(repo, tmp_path, manifest, "--fork-resource-root", str(resources))
    assert result.returncode == 0, (report, result.stderr)
    assert report["release_ready"] is True and report["test_exit"] == 0
    seen = {}
    for name, (checkout, ref, python) in entries.items():
        assert report["plugin_tests"][name]["status"] == "passed", report["plugin_tests"]
        for call, record in suite_records(report, name):
            argv = call["argv"]
            assert argv[:2] == ["bash", "scripts/run_tests.sh"] and "--scratch-directory" in argv
            pytest_args = argv[argv.index("--") + 1 :]
            assert pytest_args[:2] == ["-p", "no:cacheprovider"]
            assert record["python"] == name and call["test_python"] == str(python)
            assert record["writable"] == "PermissionError", record
            staged = Path(record["file"])
            assert not staged.is_relative_to(checkout) and staged.name == Path(call["file"]).name
            seen[(name, call["file"])] = [arg for arg in record["args"] if arg.startswith("--")]
        assert git(checkout, "status", "--short", "--ignored", "--untracked-files=all") == ""
        assert git(checkout, "rev-parse", "HEAD") == ref
    flags = {key: {arg.split("=", 1)[0]: arg.split("=", 1)[1] for arg in args if "=" in arg}
             for key, args in seen.items()}
    harness = flags[("hermes-coding-harnesses", "tests/test_harness_suite.py")]
    assert harness["--gjc-sdk-root"] == str(resources / "gjc-sdk")
    assert Path(harness["--gjc-evidence-directory"]).is_dir()
    parakeet = flags[("hermes-parakeet-transcription", "tests/test_parakeet_suite.py")]
    assert parakeet["--parakeet-resources"] == str(resources)
    assert parakeet["--parakeet-runtime-python"] == str(entries["hermes-parakeet-transcription"][2])
    assert not Path(parakeet["--parakeet-receipt"]).is_relative_to(tmp_path / "sources")
    nested = flags[("hermes-query-expansion", "evals/query-expansion/tests/test_harness.py")]
    assert nested["--confcutdir"].endswith("hermes-query-expansion/evals/query-expansion/tests")
    for key in (("hermes-query-expansion", "tests/test_query_suite.py"),
                ("hermes-plain", "tests/test_plain_suite.py")):
        assert not {"--confcutdir", "--gjc-sdk-root", "--parakeet-resources"} & set(flags[key])
    assert len(seen) == 5


# A receipt-forging wrapper: it answers the isolated provenance probe with real Python,
# then every other call (the runner's pytest check and the runner itself) exits 0.
FORGING_INTERPRETER = """#!/bin/sh
if [ "$1" = "-I" ]; then exec "{python}" "$@"; fi
exit 0
"""
REQUIRED_SUITES = {
    "passed": (PASSING_SUITE, None),
    "forged": (PASSING_SUITE, None),
    "all-skipped": (
        "import pytest\n\n\n@pytest.mark.skip(reason='required behavior not exercised')\n"
        "def test_fails() -> None:\n    assert False\n",
        None,
    ),
    "xfail": (
        "import pytest\n\n\n@pytest.mark.xfail(reason='expected to fail')\n"
        "def test_fails() -> None:\n    assert False\n",
        None,
    ),
    "empty": ("def helper() -> None:\n    pass\n", None),
    "invalid": (
        PASSING_SUITE,
        "from pathlib import Path\n\n\ndef pytest_unconfigure(config) -> None:\n"
        "    Path(config.option.xmlpath).write_text('not xml')\n",
    ),
}


@pytest.mark.parametrize(
    "case,diagnostic,results",
    [
        ("passed", None, {"tests": 1, "passed": 1, "failed": 0, "errors": 0, "skipped": 0, "platform_skipped": 0, "xfailed": 0}),
        ("forged", "missing JUnit result", None),
        ("all-skipped", "1 skipped test in a required suite",
         {"tests": 1, "passed": 0, "failed": 0, "errors": 0, "skipped": 1, "platform_skipped": 0, "xfailed": 0}),
        ("xfail", "1 expected failure in a required suite",
         {"tests": 1, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "platform_skipped": 0, "xfailed": 1}),
        ("empty", "empty JUnit result",
         {"tests": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "platform_skipped": 0, "xfailed": 0}),
        ("invalid", "invalid JUnit result", None),
    ],
)
def test_suite_junit_must_prove_every_required_test_ran(repo, tmp_path, case, diagnostic, results):
    root, _ = repo
    suite, conftest = REQUIRED_SUITES[case]
    files = {"tests/test_alpha.py": suite}
    if conftest is not None:
        files["tests/conftest.py"] = conftest
    checkout, base, owned = plugin_checkout(tmp_path / "sources", "hermes-alpha", files)
    plugin_gate(root, {"hermes-alpha": plugin_record(base, owned)})
    python = Path(sys.executable)
    if case == "forged":
        python = tmp_path / "forging-python"
        python.write_text(FORGING_INTERPRETER.format(python=sys.executable))
        python.chmod(0o755)
    manifest = plugin_manifest(tmp_path / "plugins.json", {
        "hermes-alpha": (checkout, git(checkout, "rev-parse", "HEAD"), python),
    })
    result, report = plugin_command(
        repo, tmp_path, manifest, "--test-workers", "1", "--test-file-retries", "0",
    )
    # The forging wrapper passes the provenance probe: only the result evidence stops it.
    assert report["external"]["status"] == "passed", report["external"]
    (call,) = report["plugin_tests"]["hermes-alpha"]["invocations"]
    assert call.get("results") == results, call
    if diagnostic is None:
        assert call["status"] == "passed" and "reason" not in call, call
        assert result.returncode == 0 and report["release_ready"] is True, (report, result.stderr)
        return
    assert call["status"] == "failed" and diagnostic in call["reason"], call
    assert report["plugin_tests"]["hermes-alpha"]["status"] == "failed"
    assert report["test_exit"] == 1 and report["host_test_exit"] == 0
    assert report["release_ready"] is False and result.returncode == 1


HOST_SPEC = {"darwin": "macos", "linux": "linux", "win32": "windows"}[sys.platform]


def other_machine():
    from tests._fixtures.platform_gating import _platform_machine

    return "x86_64" if _platform_machine() == "arm64" else "arm64"


# The fixture candidate's tests/conftest.py applies the real gate, as tests/conftest.py does.
GATE_CONFTEST = (
    "import pytest\n"
    "from tests._fixtures.platform_gating import (\n"
    "    _platforms_gate_reason,\n    _reject_contradictory_platform_marks,\n)\n\n\n"
    "def pytest_configure(config) -> None:\n"
    "    config.addinivalue_line('markers', 'platforms: host gate')\n\n\n"
    "def pytest_collection_modifyitems(config, items) -> None:\n"
    "    _reject_contradictory_platform_marks(items)\n"
    "    for item in items:\n"
    "        reason = _platforms_gate_reason(item)\n"
    "        if reason is not None:\n"
    "            item.add_marker(pytest.mark.skip(reason=reason))\n"
)
HOST_SKIPS = {
    # The real gate skips the other half of a per-OS `platforms` pair: accepted.
    "platform-skip": f"@pytest.mark.platforms('not {HOST_SPEC}')",
    "plain-skip": "@pytest.mark.skip(reason='required behavior not exercised')",
    # The real gate's architecture exclusion (the retired Intel skip) is never accepted:
    # this OS still runs the test on its other machine.
    "arch-skip": "@pytest.mark.platforms('any', arch=OTHER)",
    # Review R1 counterexample 1 (the whole required file): gate-shaped text for this
    # host from no platforms() marker.
    "current-os-skip": (
        f"@pytest.mark.skip(reason='platforms({HOST_SPEC}); host is {sys.platform}')"
    ),
    # Review R1 counterexample 2: the real gate's own skip for a predicate no host runs.
    "never-any-host": "@pytest.mark.platforms('not any')",
}


@pytest.mark.parametrize("case", ["recorded", "missing", "invalid", *HOST_SKIPS])
def test_host_results_are_required_and_attributed_apart_from_plugins(repo, tmp_path, case):
    root, _ = repo
    if case == "current-os-skip":
        (root / ACCEPTANCE).write_text(
            f"import pytest\n{HOST_SKIPS[case]}\ndef test_chain():\n    assert False\n"
        )
    elif case in ("missing", "invalid"):
        # Candidate code damages only its own host result after pytest wrote it.
        damage = "xml.unlink" if case == "missing" else "lambda: xml.write_text('not xml')"
        (root / ACCEPTANCE).write_text(
            "from pathlib import Path\n\n\ndef test_chain(request) -> None:\n"
            "    from producer import produce\n    assert produce() == 7\n"
            "    if request.config.option.xmlpath:\n"
            "        xml = Path(request.config.option.xmlpath)\n"
            f"        request.config.add_cleanup({damage})\n"
        )
    elif case in HOST_SKIPS:
        (root / ACCEPTANCE).write_text(
            f"import pytest\n\nOTHER = {other_machine()!r}\n\n\ndef test_chain() -> None:\n"
            "    from producer import produce\n    assert produce() == 7\n\n\n"
            f"{HOST_SKIPS[case]}\n"
            "def test_other_host() -> None:\n    assert False\n"
        )
    checkout, base, owned = plugin_checkout(
        tmp_path / "sources", "hermes-alpha", {"tests/test_alpha.py": PASSING_SUITE}
    )
    plugin_gate(root, {"hermes-alpha": plugin_record(base, owned)})
    if case in HOST_SKIPS:
        (root / "tests/conftest.py").write_text(GATE_CONFTEST)
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["files"]["tests/conftest.py"] = "foundation"
        ledger["requirements"][1]["paths"].append("tests/conftest.py")
        ledger_path.write_text(json.dumps(ledger))
    manifest = current_manifest(tmp_path / "plugins.json", {"hermes-alpha": checkout})
    result, report = plugin_command(repo, tmp_path, manifest, "--test-file-retries", "0")
    host = report["host_tests"]
    files = sorted([ACCEPTANCE, META])
    assert host["files"] == files and host["selectors"] == report["test_paths"]
    assert host["argv"][:2] == ["bash", "scripts/run_tests.sh"]
    tail = host["argv"][host["argv"].index("--") + 1 :]
    assert tail[:2] == ["-p", "tests.forked.pytest_inputs"] and "--fork-junit-directory" in tail
    assert tail[tail.index("--fork-junit-directory") + 1] == host["junit_directory"]
    assert host["test_python"] == sys.executable
    assert host["interpreter"]["executable"] == os.path.realpath(sys.executable)
    assert host["interpreter"]["translated"] is False and host["exit"] == 0
    junit = Path(host["junit_directory"])
    assert junit.parent == (tmp_path / "receipts").resolve()
    plugin_junit = {Path(call["junit"]) for item in report["plugin_tests"].values()
                    for call in item["invocations"]}
    assert plugin_junit and not any(path.is_relative_to(junit) for path in plugin_junit)
    paths = [Path(host["results"][name]["junit"]) for name in files]
    assert len(set(paths)) == len(files) and all(path.is_relative_to(junit) for path in paths)
    assert report["plugin_tests"]["hermes-alpha"]["status"] == "passed"
    if case in ("recorded", "platform-skip"):
        for name, path in zip(files, paths):
            assert path.is_file(), name
            skipped = int(case == "platform-skip" and name == ACCEPTANCE)
            assert host["results"][name] == {
                "junit": str(path), "tests": 1 + skipped, "passed": 1, "failed": 0, "errors": 0,
                "skipped": skipped, "platform_skipped": skipped, "xfailed": 0,
            }
        assert host["status"] == "passed" and report["test_exit"] == 0
        assert result.returncode == 0 and report["release_ready"] is True, (report, result.stderr)
        return
    expected = {
        "missing": "missing JUnit result",
        "invalid": "invalid JUnit result",
    }.get(case, "1 skipped test in a required suite")
    assert host["status"] == "failed" and expected in host["reason"] and ACCEPTANCE in host["reason"]
    assert host["results"][META]["passed"] == 1
    if case in HOST_SKIPS:
        assert host["results"][ACCEPTANCE]["skipped"] == 1
        assert host["results"][ACCEPTANCE]["platform_skipped"] == 0
    assert report["host_test_exit"] == 0 and report["test_exit"] == 1
    assert report["release_ready"] is False and result.returncode == 1


GATE_OTHER_OS = f"platforms(not {HOST_SPEC}); host is {sys.platform}"


@pytest.mark.parametrize(
    "case,marker,message,records,accepted",
    [
        pytest.param(*row, id=row[0])
        for row in (
            ("other-os", (f"not {HOST_SPEC}",), None, 1, True),
            ("this-os", (HOST_SPEC,), f"platforms({HOST_SPEC}); host is {sys.platform}", 1, False),
            ("no-marker", None, GATE_OTHER_OS, 1, False),
            ("never-any-host", ("not any",), None, 1, False),
            ("architecture", ("any",), None, 1, False),
            ("unknown-spec", ("linx",), GATE_OTHER_OS, 1, False),
            ("no-record", (f"not {HOST_SPEC}",), None, 0, False),
            ("two-records", (f"not {HOST_SPEC}",), None, 2, False),
            ("other-reason", (f"not {HOST_SPEC}",), "required behavior not exercised", 1, False),
        )
    ],
)
def test_host_skip_needs_the_real_gate_to_exclude_only_this_os(
    tmp_path, case, marker, message, records, accepted
):
    """The receipt hook's record of the real gate, read back from one skipped test case."""
    from xml.sax.saxutils import quoteattr

    from tests.forked.pytest_inputs import _gate_record

    mark = None
    if marker is not None:
        kwargs = {"arch": other_machine()} if case == "architecture" else {}
        mark = pytest.mark.platforms(*marker, **kwargs).mark

    class Item:
        nodeid = ACCEPTANCE + "::test_other_host"

        def iter_markers(self, name):
            return iter([mark] if mark is not None and name == "platforms" else [])

    record = _gate_record(Item())
    assert ("error" in record) == (case == "unknown-spec"), record
    message = message or str(record["reason"])
    properties = "".join(
        f"<property name='fork_platform_gate' value={quoteattr(json.dumps(record))}/>"
        for _ in range(records)
    )
    xml = tmp_path / "result.xml"
    xml.write_text(
        "<testsuites><testsuite><testcase classname='tests.forked.acceptance.test_chain' "
        f"name='test_other_host'><properties>{properties}</properties>"
        f"<skipped type='pytest.skip' message={quoteattr(message)}/></testcase></testsuite>"
        "</testsuites>"
    )
    counts = load().junit_results(xml, "test_chain")
    assert counts["skipped"] == 1 and counts["platform_skipped"] == int(accepted), counts


@pytest.mark.parametrize("failure", ["suite", "tamper", "resource"])
def test_any_staged_suite_failure_prevents_release(repo, tmp_path, failure):
    records, entries, resources = staged_suite_fixture(repo, tmp_path)
    checkout = entries["hermes-plain"][0]
    if failure != "resource":
        suite = checkout / "tests/test_plain_suite.py"
        suite.write_text(
            "def test_fails() -> None:\n    assert False\n" if failure == "suite" else
            f"from pathlib import Path\n\n\ndef test_tamper() -> None:\n"
            f"    Path({str(checkout / 'README.md')!r}).write_text('tampered')\n"
        )
        git(checkout, "add", ".")
        git(checkout, "commit", "-qm", failure)
        entries["hermes-plain"][1] = git(checkout, "rev-parse", "HEAD")
    manifest = plugin_manifest(tmp_path / "plugins.json", entries)
    extra = [] if failure == "resource" else ["--fork-resource-root", str(resources)]
    result, report = plugin_command(repo, tmp_path, manifest, *extra)
    assert result.returncode == 1 and report["release_ready"] is False
    statuses = {name: item["status"] for name, item in report["plugin_tests"].items()}
    if failure == "suite":
        assert report["test_exit"] != 0
        assert statuses == {**dict.fromkeys(entries, "passed"), "hermes-plain": "failed"}
    elif failure == "tamper":
        assert (checkout / "README.md").read_text() == "tampered"
        assert "plugin bytes changed during tests: hermes-plain" in report["errors"]
        assert report["structural_ok"] is False
    else:
        assert report["test_exit"] != 0
        for name in ("hermes-coding-harnesses", "hermes-parakeet-transcription"):
            assert statuses[name] == "failed"
            (call,) = report["plugin_tests"][name]["invocations"]
            assert "--fork-resource-root" in call["reason"] and "argv" not in call
        assert statuses["hermes-plain"] == statuses["hermes-query-expansion"] == "passed"


def commit(checkout, label, files):
    for relative, text in files.items():
        (checkout / relative).write_text(text)
    git(checkout, "add", ".")
    git(checkout, "commit", "--allow-empty", "-qm", label)
    return git(checkout, "rev-parse", "HEAD")


def current_manifest(target, checkouts, python=sys.executable):
    """Each checkout's current HEAD as that repository's reviewed ref."""
    return plugin_manifest(target, {
        name: (checkout, git(checkout, "rev-parse", "HEAD"), python)
        for name, checkout in checkouts.items()
    })


def test_external_git_bytes_and_native_registration(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    from scripts import fork_verify as module

    root, reviewed = repo
    source = (
        "from hermes_cli.plugins import PluginContext\n"
        "def handle(args: dict[str, object]) -> dict[str, int]:\n"
        "    return {'value':7}\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_tool(name='fork_probe', toolset='fork_fixture', "
        "schema={'name':'fork_probe','description':'fixture','parameters':"
        "{'type':'object','properties':{}}}, handler=handle)\n"
    )
    name = "hermes-fixture"
    checkout, base, files = plugin_checkout(tmp_path / "sources", name, {
        "__init__.py": source,
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\nprovides_tools: true\n",
        "requirements.txt": "packaging>=20,<100\n",
    })
    plugin_gate(root, {name: plugin_record(base, files, tools=("fork_probe",))})
    manifest = current_manifest(tmp_path / "plugins.json", {name: checkout})
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    # A reviewed per-repository record is accepted, not an unknown-schema error.
    assert module.verify_structure(root, reviewed)["structural_ok"]
    verified = module.verify_plugins(root, manifest)
    assert verified["status"] == "passed", verified
    plugin = verified["plugins"][name]
    assert set(plugin["sha256"]) == set(files)
    assert plugin["interpreter"]["executable"] == os.path.realpath(sys.executable)

    def status():
        return module.verify_plugins(root, manifest, probe=False)["plugins"][name]["status"]

    for hostile in ("../escape.py", "/absolute.py", "tests//double.py", "tests/./dot.py"):
        ledger["external"][name]["files"].append(hostile)
        ledger_path.write_text(json.dumps(ledger))
        assert module.verify_plugins(root, manifest, probe=False)["status"] == "failed"
        ledger["external"][name]["files"].remove(hostile)
    ledger_path.write_text(json.dumps(ledger))
    entry = checkout / "__init__.py"
    entry.rename(checkout / "saved.py")
    assert status() == "failed"
    entry.symlink_to(checkout / "saved.py")
    assert status() == "failed"
    entry.unlink()
    (checkout / "saved.py").rename(entry)
    entry.chmod(0o755)
    assert status() == "failed"
    entry.chmod(0o644)
    entry.write_bytes(b"binary\0")
    assert status() == "failed"
    entry.write_text(source)
    (checkout / "rogue.py").write_text("rogue = True\n")
    assert status() == "failed"
    (checkout / "rogue.py").rename(tmp_path / "preserved-rogue.py")
    entry.write_text(source + "staged = True\n")
    git(checkout, "add", "__init__.py")
    entry.write_text(source)
    assert status() == "failed"
    git(checkout, "add", "__init__.py")
    assert status() == "passed"
    probe = root / "tests/forked/meta/test_input_transport.py"
    probe.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from tests.forked.pytest_inputs import ForkInputs\n"
        "def test_input(fork_inputs: ForkInputs) -> None:\n"
        "    staged = fork_inputs['plugins_root']\n"
        "    assert str(staged) == os.environ['HERMES_FORK_PLUGINS_ROOT']\n"
        "    checkout = Path(fork_inputs['provenance']['plugins']['hermes-fixture']['checkout'])\n"
        "    copy = staged / 'hermes-fixture/__init__.py'\n"
        "    assert copy.read_bytes() == (checkout / '__init__.py').read_bytes()\n"
        "    assert not os.access(copy, os.W_OK) and not os.access(copy.parent, os.W_OK)\n"
        "    assert fork_inputs['provenance']['status'] == 'passed'\n"
        "    assert os.environ['PARAKEET_TEST_RESOURCES'] == str(fork_inputs['resource'])\n"
    )
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    resource = tmp_path / "resources"
    resource.mkdir()
    (root / "conftest.py").write_text(
        "import os\nimport pytest\n"
        "def pytest_configure(config: pytest.Config) -> None:\n"
        "    os.environ['HERMES_FORK_PLUGINS_ROOT'] = 'previous-selector'\n"
        "def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:\n"
        "    assert os.environ['HERMES_FORK_PLUGINS_ROOT'] == 'previous-selector'\n"
        "    assert 'PARAKEET_TEST_RESOURCES' not in os.environ\n"
        "    assert 'PARAKEET_TEST_RECEIPT' not in os.environ\n"
    )

    def transport(home, receipt_directory):
        return subprocess.run(
            [
                "bash", "scripts/run_tests.sh", "tests/forked/meta/test_input_transport.py",
                "--file-retries", "0",
                *module.external_test_options(manifest, resource, receipt_directory),
            ],
            cwd=root,
            env=module.isolated_env(tmp_path / home),
            capture_output=True,
            text=True,
        )

    transported = transport("transport-home", receipts)
    assert transported.returncode == 0, (transported.stdout, transported.stderr)
    assert list(receipts.glob("pytest-inputs-*/external-after.json"))
    probe.write_text(
        "from pathlib import Path\n"
        "from tests.forked.pytest_inputs import ForkInputs\n"
        "def test_tamper(fork_inputs: ForkInputs) -> None:\n"
        "    checkout = Path(fork_inputs['provenance']['plugins']['hermes-fixture']['checkout'])\n"
        "    entry = checkout / '__init__.py'\n"
        "    entry.write_text(entry.read_text() + '\\nchanged = True\\n')\n"
    )
    tampered = transport("tamper-home", receipts)
    assert tampered.returncode != 0, tampered.stdout
    assert "external provenance changed during pytest" in tampered.stdout + tampered.stderr
    assert "changed = True" in entry.read_text()
    entry.write_text(source)
    rejected_receipt = transport("receipt-home", checkout)
    assert rejected_receipt.returncode != 0
    assert (
        "fork receipts must be outside source checkouts"
        in rejected_receipt.stdout + rejected_receipt.stderr
    )
    config = tmp_path / "selected.json"
    config.write_text(json.dumps({"plugins": {"enabled": [name]}}))

    def selected(label):
        return module.selected_preflight(
            SCRIPT.parents[1], root, current_manifest(manifest, {name: checkout}), config,
            module.isolated_env(tmp_path / label),
        )

    machine = selected("selected-home")
    assert module.obj(machine["configured_plugins"])["status"] == "passed", machine
    assert module.obj(machine["optional_dependencies"])["status"] == "passed", machine
    assert module.obj(machine["configured_plugins"])["selected"] == [name]
    stale = plugin_manifest(tmp_path / "stale.json", {name: (checkout, base, sys.executable)})
    assert module.verify_plugins(root, stale, probe=False)["status"] == "failed"
    entry.write_text(source + "changed = True\n")
    assert status() == "failed"
    entry.write_text(source)
    # A newly reviewed no-op registration must fail the real discovery oracle,
    # even though its Git bytes and ownership now pass again.
    commit(checkout, "lost registration probe", {
        "__init__.py": "def register(ctx: object) -> None:\n    pass\n",
    })
    current_manifest(manifest, {name: checkout})
    assert status() == "passed"
    lost = selected("lost-home")
    assert module.obj(lost["configured_plugins"])["status"] == "failed", lost
    commit(checkout, "restore registration", {"__init__.py": source})
    restored = selected("restored-home")
    assert module.obj(restored["configured_plugins"])["status"] == "passed", restored
    commit(checkout, "missing dependency probe", {
        "requirements.txt": "fork-task-missing-dependency-678a98b7>=1,<2\n",
    })
    missing = selected("missing-home")
    assert module.obj(missing["optional_dependencies"])["status"] == "failed", missing
    assert "missing dependency" in " ".join(
        module.strings(module.obj(missing["optional_dependencies"])["errors"])
    )


def test_native_memory_selection(repo: tuple[Path, str], tmp_path: Path) -> None:
    from scripts import fork_verify as verifier

    root, _ = repo
    name = "hermes-memory-fixture"
    source = f"""from agent.memory_provider import MemoryProvider
from plugins.memory import _ProviderCollector

def register(ctx: _ProviderCollector) -> None:
    class Provider(MemoryProvider):
        @property
        def name(self) -> str:
            return "{name}"
        def is_available(self) -> bool:
            return True
        def initialize(self, session_id: str, **kwargs: object) -> None:
            return None
        def get_tool_schemas(self) -> list[dict[str, object]]:
            return []
    ctx.register_memory_provider(Provider())
"""
    checkout, base, files = plugin_checkout(tmp_path / "sources", name, {
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\nprovides_memory: true\n",
    })
    record = plugin_record(base, files, tools=())
    record["registrations"] = {"memory_provider": [name]}
    plugin_gate(root, {name: record})
    config = tmp_path / "memory.json"
    config.write_text(json.dumps({"plugins": {"enabled": [name]}}))
    manifest = tmp_path / "plugins.json"

    def selected(label):
        current_manifest(manifest, {name: checkout})
        assert verifier.verify_plugins(root, manifest, probe=False)["status"] == "passed"
        return verifier.selected_preflight(
            SCRIPT.parents[1], root, manifest, config, verifier.isolated_env(tmp_path / label)
        )

    for label, code, expected in (
        ("registered", source, "passed"),
        ("missing", "def register(ctx: object) -> None:\n    pass\n", "failed"),
        ("restored", source, "passed"),
    ):
        commit(checkout, label, {"__init__.py": code})
        result = selected(label)
        assert verifier.obj(result["configured_plugins"])["status"] == expected, result

    for label, settings in (
        (
            "credential",
            {"enabled": [name], "entries": {name: {"token": "synthetic"}}},
        ),
        ("unselected", {"enabled": [name], "entries": {"other": {}}}),
    ):
        config.write_text(json.dumps({"plugins": settings}))
        rejected = selected(label)
        assert verifier.obj(rejected["configured_plugins"])["status"] == "failed", (
            rejected
        )
        assert label in verifier.string(
            verifier.obj(rejected["configured_plugins"])["reason"]
        )

    command_source = """from hermes_cli.plugins import PluginContext
def handle(args: str) -> str:
    return args
def register(ctx: PluginContext) -> None:
    if ctx.get_config("sentinel") == "selected-entry":
        ctx.register_command("fixture-command", handle)
"""
    config.write_text(
        json.dumps({
            "plugins": {
                "enabled": [name],
                "entries": {name: {"settings": {"sentinel": "selected-entry"}}},
            }
        })
    )
    manifest_text = (
        f"name: {name}\nversion: 1.0.0\ndescription: fixture\n"
        "python_dependencies: ['packaging>=20,<100']\n"
    )
    record["registrations"] = {"command": ["fixture-command"]}
    plugin_gate(root, {name: record})
    for label, code, dependency, expected_registration, expected_dependency in (
        (
            "command",
            command_source,
            'absent-fixture; python_version < "1"\n',
            "passed",
            "passed",
        ),
        (
            "command-lost",
            "def register(ctx: object) -> None:\n    pass\n",
            "",
            "failed",
            "passed",
        ),
        ("version", command_source, "packaging<1\n", "passed", "failed"),
        (
            "marker",
            command_source,
            'absent-fixture; python_version >= "3"\n',
            "passed",
            "failed",
        ),
    ):
        commit(checkout, label, {
            "__init__.py": code, "requirements.txt": dependency, "plugin.yaml": manifest_text,
        })
        result = selected(label)
        assert (
            verifier.obj(result["configured_plugins"])["status"]
            == expected_registration
        ), result
        assert (
            verifier.obj(result["optional_dependencies"])["status"]
            == expected_dependency
        ), result
        packages = verifier.obj(result["optional_dependencies"])["packages"]
        assert isinstance(packages, list) and any(
            verifier.obj(item)["name"] == "packaging" for item in packages
        )

    transcription_source = """from agent.transcription_provider import TranscriptionProvider
from typing import Protocol
class Context(Protocol):
    def register_transcription_provider(self, provider: TranscriptionProvider) -> object: ...
class Provider(TranscriptionProvider):
    @property
    def name(self) -> str:
        return "fixture-transcription"
    def transcribe(self, file_path: str, *, model: str | None = None,
                   language: str | None = None, **extra: object) -> dict[str, object]:
        return {"success": True, "transcript": file_path, "provider": self.name}
def register(ctx: Context) -> None:
    ctx.register_transcription_provider(Provider())
"""
    record["registrations"] = {"transcription_provider": ["fixture-transcription"]}
    plugin_gate(root, {name: record})
    for label, code, expected in (
        ("transcription", transcription_source, "passed"),
        (
            "transcription-lost",
            "def register(ctx: object) -> None:\n    pass\n",
            "failed",
        ),
    ):
        commit(checkout, label, {"__init__.py": code, "requirements.txt": ""})
        result = selected(label)
        assert verifier.obj(result["configured_plugins"])["status"] == expected, result


def test_hook_registration_requires_the_declared_plugin_owner(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    """Hook ownership is proved through the native selected-plugin discovery path."""
    from scripts import fork_verify as verifier

    root, _ = repo
    names = ("hermes-hook-fixture", "hermes-other-fixture")
    checkouts, records = {}, {}
    for name, hook in zip(names, ("expand_retrieval_query", "pre_llm_call")):
        checkout, base, files = plugin_checkout(tmp_path / "sources", name, {})
        checkouts[name] = checkout
        records[name] = plugin_record(base, files, tools=())
        records[name]["registrations"] = {"hook": [hook]}
    plugin_gate(root, records)
    config = tmp_path / "hook-selected.json"
    config.write_text(json.dumps({"plugins": {"enabled": list(names)}}))
    manifest = tmp_path / "plugins.json"

    hook_source = (
        "from hermes_cli.plugins import PluginContext\n"
        "def expand_retrieval_query(**kwargs: object) -> None:\n    return None\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_hook('expand_retrieval_query', expand_retrieval_query)\n"
    )
    other_source = (
        "from hermes_cli.plugins import PluginContext\n"
        "def pre_llm_call(**kwargs: object) -> None:\n    return None\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_hook('pre_llm_call', pre_llm_call)\n"
    )
    foreign_source = other_source + (
        "def expand_retrieval_query(**kwargs: object) -> None:\n    return None\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_hook('pre_llm_call', pre_llm_call)\n"
        "    ctx.register_hook('expand_retrieval_query', expand_retrieval_query)\n"
    )
    noop = "def register(ctx: object) -> None:\n    pass\n"
    cases = (
        ("active", hook_source, other_source, "passed", None),
        ("missing", noop, other_source, "failed", "hermes-hook-fixture/hook"),
        ("foreign", noop, foreign_source, "failed", "hermes-hook-fixture/hook"),
    )
    for label, source, other, expected, error in cases:
        for name, code in zip(names, (source, other)):
            commit(checkouts[name], label, {"__init__.py": code})
        current_manifest(manifest, checkouts)
        provenance = verifier.verify_plugins(root, manifest, probe=False)
        assert provenance["status"] == "passed", provenance
        result = verifier.selected_preflight(
            SCRIPT.parents[1], root, manifest, config,
            verifier.isolated_env(tmp_path / label),
        )
        configured = verifier.obj(result["configured_plugins"])
        assert configured["status"] == expected, result
        if error is not None:
            assert any(error in item for item in verifier.strings(configured["errors"]))


def test_hook_registration_schema_rejects_unknown_and_empty_requirements(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    """Registration validation retains its fail-closed schema checks around hook support."""
    from scripts import fork_verify as verifier

    root, _ = repo
    name = "hermes-schema-fixture"
    _, base, files = plugin_checkout(tmp_path / "sources", name, {})
    record = plugin_record(base, files, tools=())
    record["registrations"] = {"observer": ["expand_retrieval_query"]}
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = verifier.load(root, "ledger.json")
    ledger["external"] = {name: record}
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="unsupported native registration kind"):
        verifier.external_record(root)
    record["registrations"] = {}
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="selected plugin needs required native registrations"):
        verifier.external_record(root)
    record["registrations"] = {"hook": ["expand_retrieval_query"]}
    record["files"].remove("requirements.txt")
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="plugin entry/manifest/dependencies need exact ownership"):
        verifier.external_record(root)
    record["files"].append("requirements.txt")
    record["path"] = "packages/" + name
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="invalid external plugin fields"):
        verifier.external_record(root)


def test_implemented_external_identity(
    repo: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    from scripts import fork_verify as verifier

    root, _ = repo
    baseline = verifier.load(root, "requirements.json")
    requirements = verifier.records(baseline["requirements"])
    requirements["chain"]["mode"] = "plugin"
    (root / "docs/private-fork/requirements.json").write_text(json.dumps(baseline))
    git(root, "add", "docs/private-fork/requirements.json")
    git(root, "commit", "-qm", "review external requirement")
    reviewed = git(root, "rev-parse", "HEAD")
    verifier.generate_inventory(root)
    name = "hermes-identity"
    checkout, base, files = plugin_checkout(tmp_path / "sources", name, {
        "plugin.yaml": f"name: {name}\n",
        "tests/test_identity.py": PASSING_SUITE,
    })
    receipts = tmp_path / "identity-receipts"
    receipts.mkdir()
    manifest = current_manifest(tmp_path / "identity.json", {name: checkout})

    def machine(candidate: Path, env: dict[str, str]) -> dict[str, object]:
        return {"errors": [], "validation": {}}

    monkeypatch.setattr(verifier, "preflight", machine)
    arguments = [
        str(SCRIPT), "foundation", "--root", str(root), "--reviewed-ref", reviewed,
        "--fork-plugins", str(manifest), "--fork-receipt-directory", str(receipts),
    ]
    for owner, expected in (("foundation", 1), ("chain", 0)):
        # The real runner executes; its fixture requires the verifier at this root.
        plugin_gate(root, {name: plugin_record(base, files, requirement=owner)})
        monkeypatch.setattr(sys, "argv", arguments)
        result = verifier.main()
        report = verifier.decode(capfd.readouterr().out.encode())
        assert report["test_exit"] == 0, report
        assert result == expected, report
        assert report["structural_ok"] is (expected == 0), report

    requirements["foundation"]["mode"] = "plugin"
    (root / "docs/private-fork/requirements.json").write_text(json.dumps(baseline))
    git(root, "add", "docs/private-fork/requirements.json")
    git(root, "commit", "-qm", "review second plugin requirement")
    reviewed = git(root, "rev-parse", "HEAD")
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = verifier.load(root, "ledger.json")
    verifier.records(ledger["requirements"])["foundation"]["status"] = "pending"
    ledger_path.write_text(json.dumps(ledger))
    verifier.generate_inventory(root)
    commit(checkout, "selected command", {
        "__init__.py": (
            "from hermes_cli.plugins import PluginContext\n"
            "def handle(args: str) -> str:\n    return args\n"
            "def register(ctx: PluginContext) -> None:\n"
            "    ctx.register_command('probe', handle)\n"
        ),
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\n",
    })
    current_manifest(manifest, {name: checkout})
    record = plugin_record(base, files, tools=())
    record["registrations"] = {"command": ["probe"]}
    plugin_gate(root, {name: record})
    config = tmp_path / "identity-selected.json"
    config.write_text(json.dumps({"plugins": {"enabled": [name]}}))
    native_selected = verifier.selected_preflight

    def selected(
        candidate: Path, root: Path, manifest: Path, config: Path, env: dict[str, str],
    ) -> dict[str, object]:
        return native_selected(SCRIPT.parents[1], root, manifest, config, env)

    monkeypatch.setattr(verifier, "selected_preflight", selected)
    arguments[5] = reviewed
    monkeypatch.setattr(sys, "argv", [*arguments, "--fork-plugin-config", str(config)])
    assert verifier.main() == 0
    report = verifier.decode(capfd.readouterr().out.encode())
    validation = verifier.obj(verifier.obj(report["preflight"])["validation"])
    for item in ("configured_plugins", "optional_dependencies"):
        assert verifier.obj(validation[item])["status"] == "incomplete", validation
        assert verifier.obj(validation[item])["missing_requirements"] == ["foundation"]
    assert report["release_ready"] is False


def capturing_runner(root, capture, exit_code, external=None):
    """Own the canonical runner with a real child that records its argv and env names."""
    capture.mkdir(parents=True, exist_ok=True)
    runner = root / "scripts/run_tests.sh"
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["brackets"].append("scripts/run_tests.sh#chain")
    ledger["replacements"]["scripts/run_tests.sh#chain"] = runner.read_text()
    if external is not None:
        ledger["external"] = external
    ledger_path.write_text(json.dumps(ledger))
    # Only bash builtins: each call records names, never environment values.
    runner.write_text(
        "# FORK-BEGIN chain\n"
        "shopt -s nullglob\n"
        f"calls=('{capture}'/argv-*.txt)\n"
        "n=${#calls[@]}\n"
        f"printf '%s\\n' \"$@\" > '{capture}/argv-'$n'.txt'\n"
        f": > '{capture}/env-names-'$n'.txt'\n"
        "for name in $(compgen -e); do "
        f"printf '%s\\n' \"$name\" >> '{capture}/env-names-'$n'.txt'; done\n"
        f"printf '%s\\n%s\\n' \"${{HOME:-}}\" \"${{HERMES_HOME:-}}\" > '{capture}/home-'$n'.txt'\n"
        f"exit {exit_code}\n"
        "# FORK-END chain\n"
    )


def reviewed_external(parent):
    """A reviewed plugin repository, so the runner also receives pytest input options."""
    checkout, base, files = plugin_checkout(
        parent, "hermes-controls", {"tests/test_controls.py": PASSING_SUITE}
    )
    return checkout, {"hermes-controls": plugin_record(base, files)}


@pytest.mark.parametrize("external", [False, True], ids=["native", "external-inputs"])
@pytest.mark.parametrize(
    "name,workers,retries,timeout,expected,runner_exit",
    [
        ("foundation", None, None, None, [], 0),
        ("release", 4, 0, None, ["-j", "4", "--file-retries", "0"], 0),
        (
            "foundation",
            2,
            1,
            489.82,
            ["-j", "2", "--file-retries", "1", "--file-timeout", "489.82"],
            23,
        ),
    ],
    ids=["omitted", "explicit", "explicit-failing-child"],
)
def test_requested_test_controls_reach_the_canonical_runner(
    repo, tmp_path, external, name, workers, retries, timeout, expected, runner_exit
):
    root, _ = repo
    capture = tmp_path / "capture"
    options = []
    record = None
    if workers is not None:
        options += ["--test-workers", str(workers)]
    if retries is not None:
        options += ["--test-file-retries", str(retries)]
    if timeout is not None:
        options += ["--test-file-timeout", str(timeout)]
    if external:
        checkout, record = reviewed_external(tmp_path / "sources")
        receipts = tmp_path / "receipts"
        receipts.mkdir()
        manifest = current_manifest(tmp_path / "plugins.json", {"hermes-controls": checkout})
        options += ["--fork-plugins", str(manifest), "--fork-receipt-directory", str(receipts)]
    capturing_runner(root, capture, runner_exit, record)
    # Ambient worker, retry and credential-shaped settings must not reach the child.
    # The name avoids the task guard's own refused suffixes, which would stop the
    # process before the verifier's allowlist could be observed at all.
    ambient = {
        "HERMES_TEST_WORKERS": "32",
        "HERMES_TEST_FILE_RETRIES": "5",
        "FORK_CONTROL_FIXTURE_CREDENTIAL": "fixture-value",
    }
    result, report = command(
        repo, tmp_path / "home", name, options=options, ambient=ambient
    )
    assert report["requested_test_controls"] == {
        "workers": workers,
        "file_retries": retries,
        "file_timeout": timeout,
    }
    # One host invocation, then one per staged plugin suite file.
    assert len(list(capture.glob("argv-*.txt"))) == (2 if external else 1)
    argv = (capture / "argv-0.txt").read_text().splitlines()
    assert argv[0] == "--scratch-directory"
    scratch = Path(argv[1])
    argv = argv[2:]
    paths = list(report["test_paths"])
    assert argv[: len(paths)] == paths
    tail = argv[len(paths) :]
    assert ("--" in tail) is external
    assert tail[: tail.index("--") if external else len(tail)] == expected
    assert ("-j" in argv) is (workers is not None)
    assert ("--file-retries" in argv) is (retries is not None)
    if external:
        suite = (capture / "argv-1.txt").read_text().splitlines()
        assert suite[0] == "--scratch-directory"
        assert suite[2].endswith("hermes-controls/tests/test_controls.py")
        assert not Path(suite[2]).is_relative_to(tmp_path / "sources")
        assert suite[3 : suite.index("--")] == expected
        assert suite[suite.index("--") + 1 :][:2] == ["-p", "no:cacheprovider"]
    for call in sorted(capture.glob("env-names-*.txt")):
        names = set(call.read_text().split())
        assert set(load().isolated_env(tmp_path / "allowlist-home")) <= names
        assert not names & set(ambient)
        assert not [
            name
            for name in names
            if name.endswith(("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"))
        ]
    # The runner still receives the verifier's own disposable home, never the caller's.
    child_home, child_profile = (capture / "home-0.txt").read_text().splitlines()
    assert scratch == Path(child_home) / "tmp"
    assert Path(child_profile).parent == Path(child_home)
    assert Path(child_home).is_absolute()
    assert Path(child_home) != tmp_path / "home"
    assert not Path(child_home).is_relative_to(root)
    # This stub runner writes no JUnit: with external inputs, exit 0 alone is never a pass.
    expected_exit = runner_exit if runner_exit or not external else 1
    if external and not runner_exit:
        assert "missing JUnit result" in report["host_tests"]["reason"], report["host_tests"]
        (call,) = report["plugin_tests"]["hermes-controls"]["invocations"]
        assert call["exit"] == 0 and call["status"] == "failed", call
        assert "missing JUnit result" in call["reason"], call
    assert report["test_exit"] == expected_exit
    assert (result.returncode == 0) is (expected_exit == 0)
    assert report["release_ready"] is (expected_exit == 0)


def test_child_temp_root_stays_inside_disposable_home(repo, tmp_path):
    root, _ = repo
    # The acceptance test is the real consumer: it runs under the unchanged
    # canonical runner, so tmp_path reports where the runner's per-file temp
    # root actually landed. Only Git-ignored, checkout-local temp roots hide
    # relative fixtures from Git-aware search, so the invariant is "outside the
    # candidate, inside the verifier's own disposable home".
    (root / ACCEPTANCE).write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "\n"
        "def test_chain(tmp_path):\n"
        "    scratch = tmp_path.resolve()\n"
        "    home = Path(os.environ['HOME']).resolve()\n"
        "    assert scratch.is_relative_to(home), (scratch, home)\n"
        "    assert not scratch.is_relative_to(Path.cwd().resolve()), scratch\n"
    )
    # An ambient temp setting on the verifier process must not reach children;
    # the directory exists so a leak would actually be honoured, not skipped.
    ambient_tmp = tmp_path / "ambient-tmp"
    ambient_tmp.mkdir()
    ambient = {name: str(ambient_tmp) for name in ("TMPDIR", "TEMP", "TMP")}
    result, report = command(repo, tmp_path / "home", ambient=ambient)
    assert result.returncode == 0, (report, result.stderr)
    assert report["test_exit"] == 0
    assert not list(ambient_tmp.iterdir())
    assert not list(root.glob("hermes-pytest-tmproot-*"))


@pytest.mark.parametrize("explicit", [False, True])
def test_runner_scratch_propagation_and_cleanup(repo, tmp_path, explicit):
    import os
    from scripts import run_tests_parallel as runner

    root, _ = repo
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    sentinel = scratch / "unrelated"
    sentinel.write_text("preserve")
    receipt = tmp_path / "worker.json"
    (root / ACCEPTANCE).write_text(
        "import json, os, tempfile\nfrom pathlib import Path\n"
        "def test_chain(tmp_path):\n"
        "    names = ['TMPDIR', 'TEMP', 'TMP', 'PYTEST_DEBUG_TEMPROOT']\n"
        "    data = {key: os.environ.get(key) for key in names}\n"
        "    data['fixture'] = str(tmp_path)\n"
        "    data['tempfile'] = tempfile.gettempdir()\n"
        f"    Path({str(receipt)!r}).write_text(json.dumps(data))\n"
    )
    result = runner._run_one_file(
        root / ACCEPTANCE, [], root, 60, 0,
        str(scratch) if explicit else None,
    )
    assert result[1] == 0, result[2]
    data = json.loads(receipt.read_text())
    worker = Path(data["TMPDIR"])
    expected = scratch if explicit else Path(runner._runner_scratch_root())
    assert worker.parent.resolve() == expected.resolve()
    assert Path(data["fixture"]).resolve().is_relative_to(worker.resolve())
    assert Path(data["tempfile"]).resolve() == worker.resolve()
    assert data["PYTEST_DEBUG_TEMPROOT"] == str(worker)
    for name in ("TEMP", "TMP"):
        assert data[name] == (str(worker) if explicit else os.environ.get(name))
    assert not worker.exists()
    assert sentinel.read_text() == "preserve"


def test_explicit_scratch_keeps_workers_isolated_with_pooling_enabled(repo, tmp_path):
    root, _ = repo
    home = tmp_path.resolve() / "runner-home"
    env = load().isolated_env(home)
    scratch = Path(env["TMPDIR"])
    sentinel = scratch / "sentinel"
    sentinel.write_text("preserve")
    # Use two files so the upstream pool can batch them without the scratch contract.
    other = Path(ACCEPTANCE).with_name("test_other.py")
    for name, receipt in ((ACCEPTANCE, home / "first"), (str(other), home / "second")):
        (root / name).write_text(
            "import os\n"
            "from pathlib import Path\n"
            "def test_scratch(tmp_path):\n"
            "    worker = Path(os.environ['PYTEST_DEBUG_TEMPROOT'])\n"
            "    assert tmp_path.resolve().is_relative_to(worker.resolve())\n"
            "    assert all(os.environ[k] == str(worker) for k in ('TMPDIR', 'TEMP', 'TMP'))\n"
            f"    Path({str(receipt)!r}).write_text(str(worker.resolve()))\n"
        )
    result = subprocess.run(
        ["bash", str(root / "scripts/run_tests.sh"), ACCEPTANCE, str(other),
         "-j", "1", "--file-retries", "0", "--pooled", "--scratch-directory", str(scratch)],
        cwd=root, text=True, capture_output=True, timeout=60, env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    first, second = (Path((home / name).read_text()) for name in ("first", "second"))
    assert first != second
    assert first.parent == second.parent == scratch
    assert list(scratch.iterdir()) == [sentinel]
    assert sentinel.read_text() == "preserve"


@pytest.mark.parametrize("kind", ["leaf", "ancestor", "ancestor-dotdot", "missing", "file"])
def test_runner_rejects_invalid_caller_scratch(repo, tmp_path, kind):
    root, _ = repo
    target = tmp_path.resolve() / "target"
    target.mkdir()
    sentinel = target / "sentinel"
    sentinel.write_text("preserve")
    child = target / "child"
    child.mkdir()
    link = tmp_path.resolve() / "link"
    link.symlink_to(target, target_is_directory=True)
    scratch = {
        "leaf": link,
        "ancestor": link / "child",
        "ancestor-dotdot": link / "child" / "..",
        "missing": target / "missing",
        "file": sentinel,
    }[kind]
    receipt = target / "worker-ran"
    (root / ACCEPTANCE).write_text(
        "from pathlib import Path\n"
        "def test_chain():\n"
        f"    Path({str(receipt)!r}).write_text('unexpected worker')\n"
    )
    result = subprocess.run(
        ["bash", str(root / "scripts/run_tests.sh"), ACCEPTANCE,
         "-j", "1", "--file-retries", "0", "--scratch-directory", str(scratch)],
        cwd=root, text=True, capture_output=True, timeout=60,
        env=load().isolated_env(tmp_path / "runner-home"),
    )
    assert result.returncode == 2, (result.stdout, result.stderr)
    assert "--scratch-directory" in result.stderr
    diagnostic = "symlink" if kind in {"leaf", "ancestor", "ancestor-dotdot"} else "existing directory"
    assert diagnostic in result.stderr
    assert "Traceback" not in result.stderr
    assert not receipt.exists()
    assert sentinel.read_text() == "preserve"
    assert sorted(path.name for path in target.iterdir()) == ["child", "sentinel"]
    assert not list(child.iterdir())


def test_isolated_env_exports_one_owned_scratch_root(tmp_path):
    module = load()
    home = tmp_path / "home"
    env = module.isolated_env(home)
    scratch = Path(env["TMPDIR"])
    assert env["TEMP"] == env["TMP"] == env["TMPDIR"]
    assert scratch.is_absolute() and scratch == scratch.resolve()
    assert scratch.is_dir() and not scratch.is_symlink()
    assert scratch.parent == home.resolve()
    assert module.isolated_env(home)["TMPDIR"] == env["TMPDIR"]
    # A pre-planted link at the scratch position would let a child write
    # elsewhere; the verifier refuses rather than following it.
    linked = tmp_path / "linked-home"
    linked.mkdir()
    (linked / "tmp").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="scratch temp root"):
        module.isolated_env(linked)


@pytest.mark.parametrize(
    "name,options,diagnostic",
    [
        ("release", ["--test-workers", "0"], "--test-workers: expected an integer >= 1"),
        (
            "release",
            ["--test-workers", "-4"],
            "--test-workers: expected an integer >= 1",
        ),
        (
            "release",
            ["--test-workers", "4.5"],
            "--test-workers: expected an integer, got '4.5'",
        ),
        (
            "foundation",
            ["--test-workers", "all"],
            "--test-workers: expected an integer, got 'all'",
        ),
        (
            "foundation",
            ["--test-file-retries", "-1"],
            "--test-file-retries: expected an integer >= 0",
        ),
        (
            "foundation",
            ["--test-file-retries", "once"],
            "--test-file-retries: expected an integer, got 'once'",
        ),
        (
            "foundation",
            ["--test-file-timeout", "0"],
            "--test-file-timeout: expected a finite number > 0",
        ),
        (
            "foundation",
            ["--test-file-timeout", "nan"],
            "--test-file-timeout: expected a finite number > 0",
        ),
        (
            "foundation",
            ["--test-file-timeout", "inf"],
            "--test-file-timeout: expected a finite number > 0",
        ),
        (
            "inventory",
            ["--test-workers", "4"],
            "test execution controls apply to foundation and release only",
        ),
        (
            "inventory",
            ["--test-file-retries", "0"],
            "test execution controls apply to foundation and release only",
        ),
        (
            "inventory",
            ["--test-file-timeout", "1"],
            "test execution controls apply to foundation and release only",
        ),
    ],
)
def test_rejected_test_controls_run_no_checks(repo, tmp_path, name, options, diagnostic):
    root, _ = repo
    capture = tmp_path / "capture"
    capturing_runner(root, capture, 0)
    projection = root / "docs/private-fork/feature-inventory.md"
    projection.unlink()
    result = invoke(repo, tmp_path / "home", name, options=options)
    assert result.returncode == 2, (result.stdout, result.stderr)
    assert diagnostic in result.stderr
    assert not result.stdout
    assert not list(capture.glob("argv-*.txt"))
    assert not projection.exists()


def segment_ledger(root, source=PIPELINE_SEGMENTS):
    """Narrow `pipeline.py` into the declared segments and return the mutable ledger."""
    (root / "pipeline.py").write_text(source)
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["brackets"] = ["producer.py#chain", *SEGMENT_OWNERS]
    ledger["bracket_owners"] = dict(SEGMENT_OWNERS)
    ledger["replacements"].update(SEGMENT_REPLACEMENTS)
    return ledger_path, ledger


def test_segments_share_one_requirement_and_keep_legacy_identity(repo):
    root, _ = repo
    ledger_path, ledger = segment_ledger(root)
    ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert report["structural_ok"], report
    # The unmapped `producer.py#chain` fence still binds by suffix, unchanged.
    assert "producer.py#chain" not in ledger["bracket_owners"]
    assert (root / "producer.py").read_text().startswith("# FORK-BEGIN chain\n")


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("unknown-owner", "unknown bracket segment owner"),
        ("legacy-override", "bracket segment cannot override legacy owner"),
        ("cross-owner", "invalid bracket owner"),
        ("prefix-inference", "invalid bracket owner"),
        ("unused-mapping", "unused bracket segment mapping"),
        ("undeclared-segment", "unowned, nested or duplicate fence"),
        ("unbound-replacement", "declared bracket missing or replacement unbound"),
        ("missing-fence", "declared bracket missing or replacement unbound"),
        ("duplicate-fence", "unowned, nested or duplicate fence"),
        ("nested-fence", "unowned, nested or duplicate fence"),
        ("mismatched-end", "unmatched fence end"),
        ("outside-drift", "unexplained upstream bytes: pipeline.py"),
        ("invalid-segment-id", "invalid fence segment id"),
    ],
)
def test_segment_ownership_failures_stay_closed(repo, mutation, diagnostic):
    root, _ = repo
    ledger_path, ledger = segment_ledger(root)
    source = PIPELINE_SEGMENTS
    if mutation == "unknown-owner":
        ledger["bracket_owners"]["pipeline.py#chain-transform-result"] = "absent"
    elif mutation == "legacy-override":
        ledger["bracket_owners"]["producer.py#chain"] = "foundation"
        ledger["requirements"][0]["brackets"].remove("producer.py#chain")
        ledger["requirements"][1]["brackets"] = ["producer.py#chain"]
    elif mutation == "cross-owner":
        # A mapped fence binds to the owner the entry names, never to whichever
        # requirement happens to declare it.
        ledger["bracket_owners"]["pipeline.py#chain-transform-result"] = "foundation"
    elif mutation == "prefix-inference":
        # Dropping only the entry leaves the bracket declared, so the segment's
        # `chain-` prefix must not stand in for an explicit owner.
        del ledger["bracket_owners"]["pipeline.py#chain-source-import"]
    elif mutation == "unused-mapping":
        ledger["bracket_owners"]["pipeline.py#chain-spare"] = "chain"
    elif mutation == "undeclared-segment":
        ledger["requirements"][0]["brackets"].remove("pipeline.py#chain-source-import")
        del ledger["bracket_owners"]["pipeline.py#chain-source-import"]
    elif mutation == "unbound-replacement":
        ledger["replacements"]["pipeline.py#chain-absent"] = "unbound\n"
    elif mutation == "missing-fence":
        source = PIPELINE_SEGMENTS.replace(
            "# FORK-BEGIN chain-store-removal\n# FORK-END chain-store-removal\n",
            "def store(value):\n    return value\n",
        )
        del ledger["replacements"]["pipeline.py#chain-store-removal"]
    elif mutation == "duplicate-fence":
        source = PIPELINE_SEGMENTS + (
            "# FORK-BEGIN chain-source-import\n# FORK-END chain-source-import\n"
        )
    elif mutation == "nested-fence":
        source = PIPELINE_SEGMENTS.replace(
            "from producer import produce\n",
            "# FORK-BEGIN chain-transform-result\nfrom producer import produce\n",
        )
    elif mutation == "mismatched-end":
        source = PIPELINE_SEGMENTS.replace(
            "# FORK-END chain-source-import\n", "# FORK-END chain-store-removal\n"
        )
    elif mutation == "outside-drift":
        source = PIPELINE_SEGMENTS.replace("    return name\n", "    return None\n")
    elif mutation == "invalid-segment-id":
        ledger["requirements"][0]["brackets"].append("pipeline.py#Chain_Bad")
        ledger["bracket_owners"]["pipeline.py#Chain_Bad"] = "chain"
    (root / "pipeline.py").write_text(source)
    ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"], report
    assert any(diagnostic in error for error in report["errors"]), report


WORKFLOW = ".github/workflows/ci.yml"
TEMPLATE = ".github/ISSUE_TEMPLATE/bug.yml"


def approve_deletion(root, name=WORKFLOW, blob=None, owner="foundation"):
    """Write one exact deletion manifest entry, keyed by pinned upstream blob."""
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    upstream = json.loads(
        (root / "docs/private-fork/requirements.json").read_text()
    )["upstream"]
    if blob is None:
        blob = git(root, "rev-parse", f"{upstream}:{name}")
    ledger["deletions"] = {name: {"owner": owner, "upstream_blob": blob}}
    ledger_path.write_text(json.dumps(ledger))


def test_approved_deletion_manifest_accepts_only_the_named_absent_file(repo):
    root, _ = repo
    assert check(repo)["structural_ok"]
    # Absent without approval is still a violation.
    (root / WORKFLOW).unlink()
    assert f"deletion/symlink/non-file rejected: {WORKFLOW}" in check(repo)["errors"]
    approve_deletion(root)
    git(root, "rm", "-q", "--cached", WORKFLOW)
    report = check(repo)
    assert report["structural_ok"], report
    # The manifest covers that one path only: its sibling template is untouched,
    # and deleting it stays a violation under the same `.github` prefix.
    assert (root / TEMPLATE).is_file()
    (root / TEMPLATE).unlink()
    assert f"deletion/symlink/non-file rejected: {TEMPLATE}" in check(repo)["errors"]


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("present", f"approved deletion reintroduced: {WORKFLOW}"),
        ("staged", f"approved deletion reintroduced: {WORKFLOW}"),
        ("index-only", f"approved deletion reintroduced: {WORKFLOW}"),
        ("symlink", f"approved deletion reintroduced: {WORKFLOW}"),
        ("changed-blob", f"deletion does not match pinned upstream file: {WORKFLOW}"),
        ("directory", "deletion does not match pinned upstream file: .github/workflows"),
        ("glob", "deletion does not match pinned upstream file: .github/workflows/*"),
        ("runtime", "deletion outside retired CI metadata: producer.py"),
        ("protected-test", f"deletion outside retired CI metadata: {ACCEPTANCE}"),
        ("lookalike", "deletion outside retired CI metadata: .github-extra/ci.yml"),
        ("traversal", "expected normalized relative path"),
        ("owned", f"deleted path cannot also be owned: {WORKFLOW}"),
        ("foreign-owner", f"approved deletions are foundation-owned: {WORKFLOW}"),
        ("extra-field", f"invalid deletion record: {WORKFLOW}"),
    ],
)
def test_deletion_manifest_rejects_everything_it_does_not_name(repo, mutation, diagnostic):
    root, _ = repo
    assert check(repo)["structural_ok"]
    if mutation == "index-only":
        # Staged but absent from the worktree: `exists()` and `is_symlink()` both say
        # gone, so only the index lookup catches the reintroduction.
        approve_deletion(root)
        git(root, "add", WORKFLOW)
        (root / WORKFLOW).unlink()
    elif mutation in ("present", "staged", "symlink"):
        approve_deletion(root)
        if mutation == "symlink":
            (root / WORKFLOW).unlink()
            (root / WORKFLOW).symlink_to(root / "producer.py")
            git(root, "rm", "-q", "--cached", WORKFLOW)
        elif mutation == "present":
            git(root, "rm", "-q", "--cached", WORKFLOW)
    elif mutation == "changed-blob":
        (root / WORKFLOW).unlink()
        approve_deletion(root, blob="0" * 40)
    elif mutation == "directory":
        approve_deletion(root, name=".github/workflows", blob="0" * 40)
    elif mutation == "glob":
        (root / WORKFLOW).unlink()
        approve_deletion(root, name=".github/workflows/*", blob="0" * 40)
    elif mutation in ("runtime", "protected-test", "lookalike"):
        name = {
            "runtime": "producer.py",
            "protected-test": ACCEPTANCE,
            "lookalike": ".github-extra/ci.yml",
        }[mutation]
        approve_deletion(root, name=name, blob="0" * 40)
    elif mutation == "traversal":
        approve_deletion(root, name="../evil.yml", blob="0" * 40)
    elif mutation == "owned":
        (root / WORKFLOW).unlink()
        approve_deletion(root)
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["files"][WORKFLOW] = "chain"
        ledger_path.write_text(json.dumps(ledger))
    elif mutation == "foreign-owner":
        (root / WORKFLOW).unlink()
        approve_deletion(root, owner="chain")
    else:
        (root / WORKFLOW).unlink()
        approve_deletion(root)
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["deletions"][WORKFLOW]["note"] = "extra"
        ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"]
    assert any(diagnostic in error for error in report["errors"]), report
