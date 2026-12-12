# FORK-FILE browser-credentials
"""Automatic credential actions through native plugin discovery and dispatch."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict
import pytest

from hermes_cli.plugins import PluginManager
from tools.registry import registry


FILES = (
    "__init__.py",
    "plugin.yaml",
    "requirements.txt",
    "browser.py",
    "keepass.py",
    "README.md",
)
NAMES = {"browser_create_login", "browser_fill_login"}


JSON = None | bool | int | float | str | list["JSON"] | dict[str, "JSON"]


def validated(value: object) -> JSON:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [validated(item) for item in value]
    return mapped(value)


def mapped(value: object) -> dict[str, JSON]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise AssertionError("Invalid fixture object")
    return {key: validated(item) for key, item in value.items()}


def decoded(value: object) -> dict[str, JSON]:
    assert isinstance(value, (str, bytes, bytearray))
    return mapped(json.loads(value))


def test_native_credential_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        Path(os.environ["HERMES_FORK_PLUGINS_ROOT"])
        / "hermes-browser-credentials"
    )
    home = tmp_path / "profile"
    package = home / "plugins/hermes-browser-credentials"
    package.mkdir(parents=True)
    for name in FILES:
        path = source / name
        if path.exists():
            assert not path.is_symlink()
            (package / name).write_bytes(path.read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        json.dumps({"plugins": {"enabled": ["hermes-browser-credentials"]}})
    )
    manager = PluginManager()
    manager.discover_and_load()
    try:
        definitions = {
            item["function"]["name"]: item["function"]
            for item in registry.get_definitions(NAMES)
        }
        assert set(definitions) == NAMES, (
            "Native discovery must emit both credential actions"
        )
        for name in NAMES:
            parameters = definitions[name]["parameters"]
            assert parameters["additionalProperties"] is False
            assert (
                not {"password", "master_password", "database_path", "cdp_url"}
                & parameters["properties"].keys()
            )
            result = decoded(registry.dispatch(name, {}, scope=manager.scope_key))
            assert result["success"] is False
            assert result["password_exposed_to_model"] is False
    finally:
        manager.unload()
