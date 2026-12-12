# FORK-FILE discord-conversations
"""Native ingress, semantic rename, presentation and visible slash delivery."""

from pathlib import Path
from datetime import datetime, timezone
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock


import pytest


def test_discord_config_controls_reply_presentation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_constants import get_hermes_home
    from gateway.config import Platform, load_gateway_config
    from plugins.platforms.discord.adapter import DiscordAdapter

    home = get_hermes_home()
    (home / "config.yaml").write_text(
        'discord:\n  reply_to_mode: "off"\n', encoding="utf-8"
    )
    monkeypatch.delenv("DISCORD_REPLY_TO_MODE", raising=False)
    cfg = load_gateway_config()
    adapter = DiscordAdapter(cfg.platforms[Platform.DISCORD])
    assert adapter._reply_reference_for_send("123", SimpleNamespace(id=456)) is None
    formatted = adapter.format_message(
        "| Item | Result |\n| --- | --- |\n| Fixture | Passed |"
    )
    assert "Fixture" in formatted and "Passed" in formatted
    assert "| --- |" not in formatted


@pytest.mark.asyncio
async def test_native_thread_creation_uses_readable_placeholder() -> None:
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    adapter = DiscordAdapter(PlatformConfig())
    thread = SimpleNamespace(id=456)
    message = SimpleNamespace(
        content="<@123> Investigate fixture",
        author=SimpleNamespace(display_name="Fixture"),
        create_thread=AsyncMock(return_value=thread),
    )
    created = await adapter._auto_create_thread(message)
    assert created is thread
    assert message.create_thread.call_args.kwargs["name"] == "Investigate fixture"
    assert thread._hermes_auto_thread_initial_name == "Investigate fixture"


@pytest.mark.asyncio
async def test_configured_ingress_creates_thread_and_delivers_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import discord
    from hermes_constants import get_hermes_home
    from gateway.config import Platform, load_gateway_config
    from plugins.platforms.discord.adapter import DiscordAdapter

    (get_hermes_home() / "config.yaml").write_text(
        "discord:\n  auto_thread: true\n  history_backfill: false\n"
        'display:\n  platforms:\n    discord:\n      tool_progress: "off"\n'
        "auxiliary:\n  title_generation:\n    enabled: true\n    language: French\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DISCORD_AUTO_THREAD", raising=False)
    monkeypatch.setenv("HERMES_DISCORD_TEXT_BATCH_DELAY_SECONDS", "0")
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    adapter = DiscordAdapter(load_gateway_config().platforms[Platform.DISCORD])
    adapter._allowed_user_ids = adapter._get_allowed_users()
    bot = SimpleNamespace(id=123)
    adapter._client = SimpleNamespace(user=bot)
    guild = SimpleNamespace(id=99, name="Fixture guild")
    channel = SimpleNamespace(id=10, name="fixture", guild=guild, topic=None)
    thread = SimpleNamespace(
        id=456, name="Investigate fixture", parent=channel, parent_id=10, guild=guild
    )
    message = SimpleNamespace(
        id=789,
        content="<@123> Investigate fixture",
        mentions=[bot],
        channel=channel,
        guild=guild,
        author=SimpleNamespace(
            id=42, name="fixture", display_name="Fixture", bot=False
        ),
        attachments=[],
        reference=None,
        created_at=datetime.now(timezone.utc),
        type=discord.MessageType.default,
        create_thread=AsyncMock(return_value=thread),
    )
    events = []

    async def consume(event):
        events.append(event)
        return None

    adapter.set_message_handler(consume)
    try:
        assert await adapter._handle_message(message)
        await asyncio.gather(*list(adapter._background_tasks))
        assert len(events) == 1
        assert events[0].text == "Investigate fixture"
        assert events[0].source.chat_id == "456"
        assert events[0].source.parent_chat_id == "10"
        assert events[0].source.auto_thread_created is True
        assert message.create_thread.call_args.kwargs["name"] == "Investigate fixture"
        from agent import title_generator
        from gateway.run import GatewayRunner

        def llm(**kwargs):
            assert "French" in kwargs["messages"][0]["content"]
            assert "Investigate fixture" in kwargs["messages"][1]["content"]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"title": "Enquête de fixture"}'
                        )
                    )
                ]
            )

        monkeypatch.setattr(title_generator, "call_llm", llm)
        title = title_generator.generate_title(events[0].text)
        assert title == "Enquête de fixture"
        thread.edit = AsyncMock()
        adapter._client.get_channel = lambda channel_id: (
            thread if channel_id == 456 else None
        )
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = load_gateway_config()
        runner._gateway_loop = asyncio.get_running_loop()
        runner.adapters = {Platform.DISCORD: adapter}
        display = runner._run_agent_display_settings(events[0].source)
        assert display.tool_progress_enabled is False
        from queue import Queue
        from gateway.turn_context import TurnContext
        from gateway.run_turn_runner import TurnRunner

        progress = Queue()
        context = TurnContext(
            source=events[0].source,
            _run_still_current=lambda: True,
            progress_queue=progress,
            tool_progress_enabled=display.tool_progress_enabled,
            progress_mode=display.progress_mode,
        )
        TurnRunner(runner, context).progress_callback(
            "tool.started", "read_file", "fixture.txt", args={"path": "fixture.txt"}
        )
        assert progress.empty()
        from persistence.conversation.sessions import NewSession
        from persistence.core.identity import SessionId
        from persistence_assembly import open_persistence, profile_scope

        renamed = asyncio.Event()

        async def edit_thread(**kwargs):
            renamed.set()

        thread.edit.side_effect = edit_thread
        session_id = SessionId("fixture-session")
        with open_persistence(profile_scope(home=get_hermes_home())) as store:
            store.sessions.create(NewSession(session_id=session_id, source="discord"))
            title_owner = SimpleNamespace(session_id=session_id)
            TurnRunner(runner, context)._attach_session_title_callback(
                title_owner, context
            )
            await asyncio.to_thread(
                title_generator.auto_title_session,
                store,
                session_id,
                events[0].text,
                title_callback=title_owner._on_session_title,
                persistence=store,
            )
            await asyncio.wait_for(renamed.wait(), timeout=5)
            assert store.sessions.get_title(session_id) == title
        assert thread.edit.call_args.kwargs["name"] == title
        thread.name = "Human selected title"
        thread.edit.reset_mock()
        await runner._rename_discord_auto_thread_for_session_title(
            events[0].source, "fixture-session", title
        )
        thread.edit.assert_not_called()
        channel.send = AsyncMock(return_value=SimpleNamespace(id=900))
        adapter._client.get_channel = lambda channel_id: (
            channel if channel_id == 10 else thread
        )
        interaction = SimpleNamespace(
            channel=channel,
            channel_id=10,
            guild=guild,
            guild_id=99,
            user=message.author,
            response=SimpleNamespace(defer=AsyncMock()),
            delete_original_response=AsyncMock(),
        )

        async def dispatch_command(event):
            handled, reply = await runner._hm_dispatch_idle_commands(
                event, event.source, adapter._event_session_key(event)
            )
            assert handled
            return reply

        adapter.set_message_handler(dispatch_command)
        await adapter._run_simple_slash(interaction, "/version")
        await asyncio.gather(*list(adapter._background_tasks))
        assert channel.send.called
        visible = str(channel.send.call_args)
        assert "Hermes" in visible
        interaction.delete_original_response.assert_awaited_once()
    finally:
        for key in list(adapter._session_tasks):
            await adapter.cancel_session_processing(key)


def test_runtime_footer_shows_effective_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The footer model field reads ``<model>:<effort>`` from the same resolver the turn uses:
    global ``agent.reasoning_effort``, then a per-model override, then a session ``/reasoning``."""
    from hermes_constants import get_hermes_home
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    home = get_hermes_home()
    (home / "config.yaml").write_text(
        "agent:\n"
        "  reasoning_effort: medium\n"
        "  reasoning_overrides:\n"
        "    fixture-fast: low\n"
        "display:\n"
        "  runtime_footer:\n"
        "    enabled: true\n"
        "    fields: [model, context_pct]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("gateway.run._hermes_home", home)
    runner = GatewayRunner(GatewayConfig())
    source = SessionSource(platform=Platform.DISCORD, chat_id="10", chat_type="thread", thread_id="10", user_id="7")

    def footer(model: str) -> str:
        result = {"model": model, "last_prompt_tokens": 17, "context_length": 100}
        return runner._hmwa_runtime_footer_line(result, source, None)

    assert footer("anthropic/claude-opus-5-5") == "claude-opus-5-5:medium · 17%"
    assert footer("fixture-fast") == "fixture-fast:low · 17%"
    runner._set_session_reasoning_override(runner._session_key_for_source(source), {"enabled": True, "effort": "high"})
    assert footer("anthropic/claude-opus-5-5") == "claude-opus-5-5:high · 17%"
    runner._set_session_reasoning_override(runner._session_key_for_source(source), {"enabled": False})
    assert footer("anthropic/claude-opus-5-5") == "claude-opus-5-5:none · 17%"
