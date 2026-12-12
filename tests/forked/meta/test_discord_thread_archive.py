# FORK-FILE discord-thread-archive
"""Config -> gateway loader -> Discord adapter -> thread creation, without live Discord.

Every thread the gateway creates takes ``discord.thread_auto_archive_duration``; unset and invalid
values keep upstream 1440, and an explicit ``/thread`` duration still wins.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


def _adapter(monkeypatch, yaml_text):
    from gateway.config import Platform, load_gateway_config
    from hermes_constants import get_hermes_home
    from plugins.platforms.discord import adapter as module
    from plugins.platforms.discord.adapter import DiscordAdapter

    # discord.py is the true external boundary; the canonical test venv may not install it.
    stub = SimpleNamespace(
        DMChannel=type("DMChannel", (), {}), Thread=type("Thread", (), {}), Interaction=object,
        ChannelType=SimpleNamespace(public_thread=object()),
        app_commands=SimpleNamespace(describe=lambda **kwargs: (lambda fn: fn)),
    )
    monkeypatch.setattr(module, "discord", stub)
    monkeypatch.setattr(module, "DISCORD_AVAILABLE", True)

    (get_hermes_home() / "config.yaml").write_text(yaml_text)
    monkeypatch.setenv("DISCORD_BOT_TOKEN", "fixture-token")
    adapter = DiscordAdapter(load_gateway_config().platforms[Platform.DISCORD])
    adapter._check_slash_authorization = AsyncMock(return_value=True)
    return adapter


def _parent(thread_id=777):
    thread = SimpleNamespace(id=thread_id, name="t", send=AsyncMock())
    seed = SimpleNamespace(create_thread=AsyncMock(return_value=thread))
    return SimpleNamespace(create_thread=AsyncMock(return_value=thread), send=AsyncMock(return_value=seed)), seed


def _archive(mock):
    mock.assert_awaited_once()
    return mock.await_args.kwargs["auto_archive_duration"]


@pytest.mark.asyncio
async def test_configured_week_reaches_every_gateway_thread_path(monkeypatch):
    adapter = _adapter(monkeypatch, "discord:\n  thread_auto_archive_duration: 10080\n")

    # Mention auto-thread, direct and seed-message fallback.
    thread = SimpleNamespace(id=1, name="help")
    message = SimpleNamespace(content="please help", create_thread=AsyncMock(return_value=thread),
                              channel=SimpleNamespace(send=AsyncMock()),
                              author=SimpleNamespace(display_name="Alice"))
    await adapter._auto_create_thread(message)
    assert _archive(message.create_thread) == 10080

    seed = SimpleNamespace(create_thread=AsyncMock(return_value=thread))
    failing = SimpleNamespace(content="please help", create_thread=AsyncMock(side_effect=RuntimeError("no")),
                              channel=SimpleNamespace(send=AsyncMock(return_value=seed)),
                              author=SimpleNamespace(display_name="Alice"))
    await adapter._auto_create_thread(failing)
    assert seed.create_thread.await_count >= 1
    assert all(c.kwargs["auto_archive_duration"] == 10080 for c in seed.create_thread.await_args_list)

    # Handoff (also used by continuable cron delivery), direct and seed-message fallback.
    parent, _ = _parent()
    adapter._client = SimpleNamespace(get_channel=lambda _id: parent)
    assert await adapter.create_handoff_thread("123", "handoff") == "777"
    assert _archive(parent.create_thread) == 10080
    from plugins.platforms.discord.adapter import discord

    assert parent.create_thread.await_args.kwargs["type"] is discord.ChannelType.public_thread

    parent, seed = _parent()
    parent.create_thread = AsyncMock(side_effect=RuntimeError("no"))
    adapter._client = SimpleNamespace(get_channel=lambda _id: parent)
    assert await adapter.create_handoff_thread("123", "handoff") == "777"
    assert _archive(parent.create_thread) == 10080
    assert _archive(seed.create_thread) == 10080


@pytest.mark.asyncio
async def test_slash_thread_uses_config_unless_duration_is_explicit(monkeypatch):
    adapter = _adapter(monkeypatch, "discord:\n  thread_auto_archive_duration: 10080\n")
    adapter._dispatch_thread_session = AsyncMock()
    adapter._client = SimpleNamespace(get_channel=lambda _id: None, fetch_channel=AsyncMock())

    def interaction(parent):
        return SimpleNamespace(channel=SimpleNamespace(parent=parent), channel_id=123,
                               user=SimpleNamespace(display_name="Alice", id=42),
                               guild=SimpleNamespace(name="G"),
                               followup=SimpleNamespace(send=AsyncMock()),
                               response=SimpleNamespace(defer=AsyncMock(), is_done=lambda: False))

    tree = SimpleNamespace(commands={})
    tree.command = lambda *, name, description: (lambda fn: tree.commands.setdefault(name, fn))
    adapter._register_thread_slash(tree, "thread", "Create a thread")

    parent, _ = _parent()
    await tree.commands["thread"](interaction(parent), name="Plan", message="")
    assert _archive(parent.create_thread) == 10080

    parent, _ = _parent()
    await tree.commands["thread"](interaction(parent), name="Plan", message="", auto_archive_duration=60)
    assert _archive(parent.create_thread) == 60

    result = await adapter._create_thread(interaction(parent), name="Plan", auto_archive_duration=9999)
    assert "auto_archive_duration must be one of" in result["error"]


@pytest.mark.parametrize("yaml_text", ["discord:\n  auto_thread: true\n",
                                       "discord:\n  thread_auto_archive_duration: 9999\n",
                                       "discord:\n  thread_auto_archive_duration: week\n"])
@pytest.mark.asyncio
async def test_unset_or_invalid_keeps_upstream_day(monkeypatch, yaml_text):
    adapter = _adapter(monkeypatch, yaml_text)
    thread = SimpleNamespace(id=1, name="help")
    message = SimpleNamespace(content="hi", create_thread=AsyncMock(return_value=thread),
                              channel=SimpleNamespace(send=AsyncMock()),
                              author=SimpleNamespace(display_name="Alice"))
    await adapter._auto_create_thread(message)
    assert _archive(message.create_thread) == 1440
