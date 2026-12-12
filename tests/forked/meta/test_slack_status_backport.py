# FORK-FILE slack-status-backport
"""Upstream #110374: status feedback stays independent of tool messages."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.display_config import resolve_display_setting
from plugins.platforms.slack import adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("supported", [True, False])
async def test_working_and_clear_follow_selected_api_contract(monkeypatch, supported):
    monkeypatch.setattr(adapter, "_AGENT_SESSIONS_SUPPORTED", supported)
    client = SimpleNamespace(
        agents_sessions_setStatus=AsyncMock(),
        assistant_threads_setStatus=AsyncMock(),
    )
    configuration = {"display": {"platforms": {"slack": {"tool_progress": "off"}}}}
    assert resolve_display_setting(configuration, "slack", "tool_progress") == "off"
    setter = adapter._session_status_method(client)
    for status in ("is working...", ""):
        await setter(channel_id="C-test", thread_ts="1.000001", status=status)
    selected = client.agents_sessions_setStatus if supported else client.assistant_threads_setStatus
    assert [call.kwargs["status"] for call in selected.await_args_list] == (
        ["processing", "active"] if supported else ["is working...", ""]
    )
    assert all(call.kwargs["thread_ts"] == "1.000001" for call in selected.await_args_list)
    unused = client.assistant_threads_setStatus if supported else client.agents_sessions_setStatus
    unused.assert_not_awaited()
