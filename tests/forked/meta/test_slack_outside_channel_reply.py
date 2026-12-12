# FORK-FILE slack-outside-channel-reply
"""Outside-channel redirects exercise real inbound routing and Slack send."""

from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack import adapter as slack


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.delenv("SLACK_OUTSIDE_CHANNEL_REPLY", raising=False)
    instance = slack.SlackAdapter(
        PlatformConfig(
            extra={
                "allowed_channels": ["C-support"],
                "outside_channel_reply": "please submit this through the Internal Support form",
                "allow_bots": "all",
            }
        )
    )
    instance._app = SimpleNamespace()
    instance._bot_user_id = "UBOT"
    instance._team_bot_user_ids["T1"] = "UBOT"
    instance._user_is_bot_cache[("T1", "Uhuman")] = False
    instance._user_name_cache[("T1", "Uhuman")] = "Human"
    client = SimpleNamespace(chat_postMessage=AsyncMock(return_value={"ts": "900.0"}))
    monkeypatch.setattr(instance, "_get_client", lambda *args, **kwargs: client)
    instance.handle_message = AsyncMock()
    instance.stop_typing = AsyncMock()
    return instance, client


def event(
    text: str = "<@UBOT> help",
    *,
    ts: str = "101.0",
    thread: Optional[str] = "100.0",
    channel: str = "C-other",
) -> dict[str, str]:
    message = {
        "type": "message",
        "channel": channel,
        "channel_type": "channel",
        "team": "T1",
        "user": "Uhuman",
        "text": text,
        "ts": ts,
        "client_msg_id": ts,
    }
    if thread is not None:
        message["thread_ts"] = thread
    return message


@pytest.mark.asyncio
@pytest.mark.parametrize("thread", ["100.0", None])
async def test_redirect_sends_once_and_never_dispatches(adapter, thread):
    instance, client = adapter
    await instance._handle_slack_message(event(thread=thread))
    client.chat_postMessage.assert_awaited_once()
    payload = client.chat_postMessage.await_args.kwargs
    assert payload["text"] == instance.config.extra["outside_channel_reply"]
    assert payload["thread_ts"] == (thread or "101.0")
    assert payload["channel"] == "C-other"
    instance.handle_message.assert_not_awaited()
    await instance._handle_slack_message(event(ts="102.0", thread=thread or "101.0"))
    assert client.chat_postMessage.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["unmentioned", "bot", "peer_bot", "unset", "ignored", "no_allowlist", "wake_word"],
)
async def test_ineligible_redirect_is_silent(adapter, case):
    instance, client = adapter
    message = event()
    message.update(
        {
            "unmentioned": {"text": "help"},
            "bot": {"bot_id": "Bpeer"},
            "wake_word": {"text": "Ada help"},
        }.get(case, {})
    )
    instance.config.extra.update(
        {
            "ignored": {"ignored_channels": ["C-other"]},
            "no_allowlist": {"allowed_channels": []},
            "wake_word": {"mention_patterns": ["Ada"]},
        }.get(case, {})
    )
    if case == "peer_bot":
        instance._user_is_bot_cache[("T1", "Uhuman")] = True
    if case == "unset":
        instance.config.extra.pop("outside_channel_reply")
    if case == "no_allowlist":
        instance._has_active_session_for_thread = lambda **kwargs: False
    await instance._handle_slack_message(message)
    client.chat_postMessage.assert_not_awaited()
    if case == "no_allowlist":
        instance.handle_message.assert_awaited_once()
    else:
        instance.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_inside_allowed_channel_dispatches(adapter):
    instance, client = adapter
    instance._fetch_thread_context = AsyncMock(return_value="")
    instance._fetch_thread_parent_text = AsyncMock(return_value="")
    await instance._handle_slack_message(event(channel="C-support", thread=None))
    instance.handle_message.assert_awaited_once()
    client.chat_postMessage.assert_not_awaited()


@pytest.mark.asyncio
async def test_cooldown_expiry_and_saturation_keep_active_threads(adapter, monkeypatch):
    instance, client = adapter
    instance._MENTIONED_THREADS_MAX = 1
    clock = [0.0]
    monkeypatch.setattr(slack.time, "monotonic", lambda: clock[0])
    await instance._handle_slack_message(event())
    clock[0] = 599.0
    await instance._handle_slack_message(event(ts="102.0", thread="200.0"))
    await instance._handle_slack_message(event(ts="103.0"))
    assert client.chat_postMessage.await_count == 1
    assert len(instance._outside_channel_replies) == 1
    clock[0] = 600.0
    await instance._handle_slack_message(event(ts="104.0"))
    assert client.chat_postMessage.await_count == 2
    instance.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_env_reply_is_verbatim_and_threaded_even_with_flat_replies(
    adapter, monkeypatch
):
    instance, client = adapter
    instance.config.extra.pop("outside_channel_reply")
    instance.config.extra["reply_in_thread"] = False
    reply = "  **Use the form** {channel}\nhttps://example.com/support  "
    monkeypatch.setenv("SLACK_OUTSIDE_CHANNEL_REPLY", reply)
    await instance._handle_slack_message(event(thread=None))
    payload = client.chat_postMessage.await_args.kwargs
    assert payload["text"] == reply
    assert payload["thread_ts"] == "101.0"
    instance.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_dm_keeps_normal_dispatch(adapter):
    instance, client = adapter
    message = event(channel="D-human", thread=None)
    message["channel_type"] = "im"
    await instance._handle_slack_message(message)
    instance.handle_message.assert_awaited_once()
    client.chat_postMessage.assert_not_awaited()


def test_yaml_bridge_preserves_reply(monkeypatch):
    monkeypatch.delenv("SLACK_OUTSIDE_CHANNEL_REPLY", raising=False)
    reply = "  Use the form {no_template}  "
    extra = slack._apply_yaml_config({}, {"outside_channel_reply": reply})
    assert extra is not None
    assert extra["outside_channel_reply"] == reply


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, 123])
@pytest.mark.parametrize("channel", ["C-support", "D-human"])
async def test_non_string_reply_keeps_normal_dispatch(adapter, caplog, value, channel):
    instance, client = adapter
    instance.config.extra["outside_channel_reply"] = value
    message = event(channel=channel, thread=None)
    if channel.startswith("D"):
        message["channel_type"] = "im"
    await instance._handle_slack_message(message)
    instance.handle_message.assert_awaited_once()
    client.chat_postMessage.assert_not_awaited()
    warnings = [record for record in caplog.records if record.levelname == "WARNING"]
    assert [record.getMessage() for record in warnings] == [
        "[Slack] outside_channel_reply must be a string; redirect disabled"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "setting", ["rich_blocks", "markdown_blocks", "reply_broadcast"]
)
async def test_redirect_stays_plain_text_without_broadcast(adapter, setting):
    instance, client = adapter
    reply = "  **Use the form** https://example.com/support  "
    instance.config.extra.update({
        "outside_channel_reply": reply,
        setting: True,
        "feedback_buttons": True,
    })
    await instance._handle_slack_message(event())
    client.chat_postMessage.assert_awaited_once()
    payload = client.chat_postMessage.await_args.kwargs
    assert payload["text"] == reply
    assert payload["thread_ts"] == "100.0"
    assert "blocks" not in payload
    assert "reply_broadcast" not in payload
    instance.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_group_dm_mention_without_channel_type_never_redirects(adapter):
    instance, client = adapter
    message = event(channel="G-group")
    message["type"] = "app_mention"
    message.pop("channel_type")
    await instance._handle_slack_message(message)
    client.chat_postMessage.assert_not_awaited()
    instance.handle_message.assert_not_awaited()
