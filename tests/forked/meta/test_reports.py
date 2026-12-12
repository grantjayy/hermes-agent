# FORK-FILE reports
"""Selected commands enter through native discovery and real offline executables."""

import asyncio
import importlib
import json
import os
from pathlib import Path
import sys

import pytest
import yaml

from hermes_cli.plugins import (
    PluginManager,
    get_plugin_command_handler,
    get_plugin_commands,
    resolve_plugin_command_result,
)

COMMANDS = {"alloy-sync-models"}
RETIRED = {"ai-usage", "ai_usage", "aiusage"}


def _stage_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: dict[str, object]
) -> tuple[Path, str]:
    """Stage the delivered package into a disposable profile and reach it through the
    same native discovery the acceptance test above uses; returns the profile home and
    the discovered package module name."""
    from hermes_cli.plugins import (
        _reset_plugin_managers_for_tests,
        get_plugin_command_handler,
    )

    _reset_plugin_managers_for_tests()
    source = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"]) / "hermes-usage-reports"
    home = tmp_path / "profile"
    destination = home / "plugins/hermes-usage-reports"
    destination.mkdir(parents=True)
    # The exact file list is supplied by the verified external ownership binding.
    ledger = json.loads(
        (Path(__file__).parents[3] / "docs/private-fork/ledger.json").read_text()
    )
    staged = [
        relative
        for relative in ledger["external"]["hermes-usage-reports"]["files"]
        if not relative.startswith(("tests/", "."))  # suite and repository metadata
    ]
    assert staged, "external reports binding absent from ledger.external"
    for relative in staged:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / relative).read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        yaml.safe_dump({
            "plugins": {
                "enabled": ["hermes-usage-reports"],
                "entries": {"hermes-usage-reports": {"settings": settings}},
            }
        })
    )
    handler = get_plugin_command_handler("alloy-sync-models")
    assert handler is not None, "normal discovery must expose the selected commands"
    return home, handler.__module__


def _usage_fixture(tmp_path: Path, body: str) -> Path:
    # Spaces and shell punctuation must remain part of the exact executable path.
    script = tmp_path / "report entrypoint ; literal"
    script.write_text("#!" + sys.executable + "\n" + body)
    script.chmod(0o700)
    return script


def test_selected_commands_use_native_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gateway.config import PlatformConfig
    import discord
    from discord.ext import commands
    from plugins.platforms.discord.adapter import DiscordAdapter

    _stage_reports(tmp_path, monkeypatch, {})
    manager = PluginManager()
    manager.discover_and_load()
    assert COMMANDS <= set(get_plugin_commands())
    assert not RETIRED & set(get_plugin_commands())
    for name in COMMANDS:
        handler = get_plugin_command_handler(name)
        assert handler is not None
        result = resolve_plugin_command_result(handler(""))
        assert isinstance(result, str) and result.startswith("Configuration error:")
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="synthetic-discord"))
    client = commands.Bot(command_prefix="!", intents=discord.Intents.none())
    adapter._client = client
    adapter._register_slash_commands()
    picker = [command.name for command in client.tree.get_commands()]
    assert picker.count("alloy-sync-models") == 1
    assert not RETIRED & set(picker)
    assert len(picker) <= 100  # Discord's application-command limit.


def test_alloy_receipt_parser_preserves_typed_redaction_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, package = _stage_reports(tmp_path, monkeypatch, {})
    alloy = importlib.import_module(package + ".alloy")
    secret = "arbitrary exact credential ! with spaces"
    receipt = alloy.parse_receipt(
        json.dumps({
            "status": "ok " + secret,
            "Models Synced": 3,
            "Providers Synced": 2,
            "ignored": secret,
        })
        + json.dumps([{"source": secret, "models": 3, "providers": 2, "status": "ok"}]),
        secret,
    )
    assert secret not in receipt.render() and "3" in receipt.render()
    for malformed in (
        secret,
        "{}",
        "[]",
        '{"status":"ok","Models Synced":true,"Providers Synced":0}',
    ):
        with pytest.raises(alloy.ReportError) as invalid:
            alloy.parse_receipt(malformed, secret)
        assert secret not in str(invalid.value)


def test_alloy_native_handler_preserves_minimal_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.secret_scope import reset_secret_scope, set_secret_scope

    _stage_reports(tmp_path, monkeypatch, {"alloy_endpoint": "https://alloy.invalid"})
    secret = "arbitrary exact credential ! with spaces"
    fixture = _usage_fixture(
        tmp_path,
        "import json, sys\n"
        "assert sys.argv[1:] == ['--format', 'json', 'admin', 'sync', 'models']\n"
        "print(json.dumps({'status': 'ok', 'Models Synced': 7, 'Providers Synced': 2}))\n",
    )
    real_spawn = asyncio.create_subprocess_exec
    environments: list[dict[str, str]] = []

    async def spawn(program, *args, **kwargs):
        assert program == "alloy"
        environments.append(kwargs["env"].copy())
        # The host child guard rejects credential-shaped names even for fixtures.
        kwargs["env"] = {"HOME": os.environ["HOME"], "PATH": os.defpath}
        return await real_spawn(str(fixture), *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    scope = set_secret_scope({"ALLOY_RUNTIME_ADMIN_KEY": secret})
    try:
        handler = get_plugin_command_handler("alloy-sync-models")
        assert handler is not None
        result = resolve_plugin_command_result(handler(""))
        assert isinstance(result, str) and "Models synced: 7" in result
        assert secret not in result
    finally:
        reset_secret_scope(scope)
    assert environments == [
        {
            "PATH": os.environ.get("PATH", os.defpath),
            "ALLOY_RUNTIME_API_URL": "https://alloy.invalid",
            "ALLOY_RUNTIME_API_KEY": secret,
        }
    ]
