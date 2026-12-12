# FORK-FILE foundation
"""Explicit nonsecret plugin inputs through the unchanged native runner."""

from __future__ import annotations

from collections.abc import Generator
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import TypedDict
from unittest import mock

import pytest
from scripts.fork_verify import (
    PLATFORM_GATE_PROPERTY,
    PLATFORM_HOSTS,
    PLATFORM_MACHINES,
    host_junit_name,
    obj,
    receipt_directory,
    release,
    seal,
    stage_changed,
    stage_plugin,
    string,
    verify_plugins,
)
from tests._fixtures import platform_gating


class ForkInputs(TypedDict):
    plugins_root: Path
    resource: Path | None
    receipts: Path
    provenance: dict[str, object]


def _option(request: pytest.FixtureRequest, name: str) -> str | None:
    value: object = request.config.getoption("--fork-" + name)
    if value is not None and not isinstance(value, str):
        raise pytest.UsageError("fork input option must be a string")
    return value


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("private external verification")
    for name in ("plugins", "resource-root", "receipt-directory", "junit-directory"):
        group.addoption("--fork-" + name, default=None)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """One host runner call starts one pytest per file; each writes its own JUnit.

    The verifier passes one directory. The file this process was given selects a
    distinct name in it, before pytest's JUnit plugin reads the configured path.
    """
    value: object = config.getoption("--fork-junit-directory")
    if value is None:
        return
    if not isinstance(value, str):
        raise pytest.UsageError("fork JUnit directory must be a string")
    if config.option.xmlpath:
        raise pytest.UsageError("--fork-junit-directory replaces --junitxml")
    directory = _absolute(value, directory=True)
    candidate = Path(__file__).resolve().parents[2]
    if len(config.args) != 1:
        raise pytest.UsageError("fork JUnit directory needs exactly one test file")
    selected = Path(config.args[0]).resolve()
    if not selected.is_file() or not selected.is_relative_to(candidate):
        raise pytest.UsageError("fork JUnit test file must be inside the candidate")
    config.option.xmlpath = str(
        directory / host_junit_name(selected.relative_to(candidate).as_posix())
    )


def _gate_record(item: pytest.Item) -> dict[str, object]:
    """The platforms() gate's own verdict for one test: here, and on every supported host.

    The gate reads the host from its module globals, so each other host is evaluated by
    substituting only those two inputs; the predicate logic is never copied here.
    """
    try:
        reason = platform_gating._platforms_gate_reason(item)
        runs: dict[str, dict[str, bool]] = {}
        for host in PLATFORM_HOSTS:
            runs[host] = {}
            for machine in PLATFORM_MACHINES:
                with (
                    mock.patch.object(platform_gating, "sys", SimpleNamespace(platform=host)),
                    mock.patch.object(platform_gating, "_platform_machine", lambda m=machine: m),
                ):
                    runs[host][machine] = platform_gating._platforms_gate_reason(item) is None
    except pytest.UsageError as exc:
        # An unknown spec or keyword is no predicate at all: recorded, never accepted.
        return {"host": sys.platform, "error": str(exc)}
    return {"host": sys.platform, "reason": reason, "runs": runs}


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Host receipts carry one gate record per collected test, written before any runs.

    The verifier accepts a host skip only when this record shows the real platforms()
    gate excluding this OS and admitting another supported host. Exactly one record per
    test case lets a second, test-written property invalidate the skip instead of
    replacing the gate's verdict.
    """
    if config.getoption("--fork-junit-directory") is None:
        return
    for item in items:
        item.user_properties.append(
            (PLATFORM_GATE_PROPERTY, json.dumps(_gate_record(item), sort_keys=True))
        )


def _absolute(value: str, *, directory: bool) -> Path:
    target = Path(value)
    if not target.is_absolute() or any(
        p.is_symlink() for p in (target, *target.parents)
    ):
        raise pytest.UsageError("fork input must be an absolute non-symlink path")
    if not (target.is_dir() if directory else target.is_file()):
        raise pytest.UsageError("fork input must already exist: " + value)
    return target.resolve()


@pytest.fixture(scope="session", autouse=True)
def fork_inputs(
    request: pytest.FixtureRequest,
) -> Generator[ForkInputs | None, None, None]:
    options = {
        name: _option(request, name)
        for name in ("plugins", "resource-root", "receipt-directory")
    }
    if not any(options.values()):
        yield None
        return
    manifest_value, receipts_value = options["plugins"], options["receipt-directory"]
    if manifest_value is None or receipts_value is None:
        raise pytest.UsageError("fork plugins require a manifest and receipt directory")
    candidate = Path(__file__).resolve().parents[2]
    manifest = _absolute(manifest_value, directory=False)
    before = verify_plugins(candidate, manifest, probe=False)
    if before["status"] != "passed":
        raise pytest.UsageError("external ownership rejected: " + str(before))
    plugins = obj(before["plugins"])
    try:
        receipts = receipt_directory(
            Path(receipts_value),
            candidate,
            [Path(string(obj(item)["checkout"])) for item in plugins.values()],
        )
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from None
    receipts = Path(tempfile.mkdtemp(prefix="pytest-inputs-", dir=receipts))
    resource_value = options["resource-root"]
    resource = _absolute(resource_value, directory=True) if resource_value else None
    (receipts / "external-before.json").write_text(
        json.dumps(before, sort_keys=True), encoding="utf-8"
    )
    # Retained tests read one private read-only snapshot, never a verified checkout.
    staged = Path(tempfile.mkdtemp(prefix="fork-plugins-")).resolve(strict=True)
    for name, plugin in plugins.items():
        stage_plugin(obj(plugin), staged / name)
    seal(staged)
    selectors = {
        "HERMES_FORK_PLUGINS_ROOT": str(staged),
        "PARAKEET_TEST_RECEIPT": str(receipts / "decode-results.json"),
    }
    if resource is not None:
        selectors["PARAKEET_TEST_RESOURCES"] = str(resource)
    previous = {name: os.environ.get(name) for name in selectors}
    os.environ.update(selectors)
    try:
        yield {
            "plugins_root": staged,
            "resource": resource,
            "receipts": receipts,
            "provenance": before,
        }
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        after = verify_plugins(candidate, manifest, probe=False)
        changed = [
            name for name, plugin in plugins.items() if stage_changed(obj(plugin), staged / name)
        ]
        release(staged)
        (receipts / "external-after.json").write_text(
            json.dumps(after, sort_keys=True), encoding="utf-8"
        )
        if after != before or changed:
            pytest.fail(
                "external provenance changed during pytest: "
                + repr(changed or "verified checkout")
            )
