# FORK-FILE mark
"""hermes-thread-mark must load through native discovery and own the native /mark interaction."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def _load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"])
    source = root / "hermes-thread-mark"
    home = tmp_path / "profile"
    destination = home / "plugins/hermes-thread-mark"
    destination.mkdir(parents=True)
    ledger = json.loads((Path(__file__).parents[3] / "docs/private-fork/ledger.json").read_text())
    record = ledger["external"]["hermes-thread-mark"]
    assert record["requirement"] == "mark"
    # The plugin's own suite and repository metadata stay out of the discovery directory.
    for relative in record["files"]:
        if "/" not in relative and not relative.startswith("."):
            (destination / relative).write_bytes((source / relative).read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["hermes-thread-mark"]}}))
    from hermes_cli.plugins import discover_plugins, get_plugin_commands

    discover_plugins(force=True)
    entry = get_plugin_commands()["mark"]
    return importlib.import_module(entry["handler"].__module__)


def test_mark_toggles_and_owns_native_interaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load(tmp_path, monkeypatch)
    assert module.apply_args("Fix", ["top"]) == "🔺 Fix"
    assert module.apply_args("🔺 Fix", ["top", "wait", "low"]) == "🐌 ⏱️ Fix"
    assert module.apply_args("🔺 🔁 Fix", ["clear"]) == "Fix"

    import discord
    from discord.ext import commands
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="synthetic-discord"))
    client = commands.Bot(command_prefix="!", intents=discord.Intents.none())
    adapter._client = client
    adapter._register_slash_commands()
    payload = client.tree.get_command("mark").to_dict(client.tree)
    adapter._wire_plugin_handlers(client)
    command = client.tree.get_command("mark")
    assert command.callback.__module__ == module.__name__
    assert command.to_dict(client.tree) == payload

    class Thread(discord.Thread):
        __slots__ = ()

        def __init__(self) -> None:
            self.id, self.name = 1, "Deploy"

        async def edit(self, *, name=None, reason=None, **_kwargs):
            self.name = name
            return self

    async def allow(_interaction, _text):
        return True

    monkeypatch.setattr(adapter, "_check_slash_authorization", allow)
    dispatched: list[object] = []
    monkeypatch.setattr(adapter, "handle_message", dispatched.append)
    thread = Thread()
    interaction = SimpleNamespace(
        channel=thread,
        response=SimpleNamespace(defer=lambda **_kw: asyncio.sleep(0)),
        followup=SimpleNamespace(send=lambda *_a, **_kw: asyncio.sleep(0)),
    )
    asyncio.run(command.callback(interaction, args="top"))
    assert thread.name == "🔺 Deploy"
    assert dispatched == []
