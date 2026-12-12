# FORK-FILE stopped-turn-no-followup
"""A turn that /stop invalidated starts no queued follow-up (upstream #124646).

/stop bumps the session's run generation while the stopped turn is still unwinding. The turn then
drained its pending slot or leftover /steer and ran it as a follow-up under the dead generation:
untracked, so no later /stop reached it, holding the session turn lease, and its reply discarded.
"""

import pytest

from gateway.platforms.base import MessageEvent
from tests.gateway.test_queued_followup_processing_hooks import (
    SESSION_KEY,
    HookRecordingAdapter,
    _install_fake_agent,
    _make_runner,
    _source,
    _TwoTurnAgent,
)


class _SteeredAgent:
    """Records each message it runs. The first turn returns a /steer that arrived too late to inject."""

    calls: list = []

    def __init__(self, **kwargs):
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **_kwargs):
        type(self).calls.append(message)
        result = {"final_response": "", "messages": [], "api_calls": 1}
        if len(type(self).calls) == 1:
            result.update(interrupted=True, pending_steer="steered message")
        return result


def _stop_while_worker_finishes(monkeypatch, runner, then=lambda: None):
    original = runner._run_agent_await_turn_worker

    async def await_then_stop(*args, **kwargs):
        response = await original(*args, **kwargs)
        runner._invalidate_session_run_generation(SESSION_KEY, reason="stop_command")
        then()
        return response

    monkeypatch.setattr(runner, "_run_agent_await_turn_worker", await_then_stop)


async def _first_turn(runner):
    await runner._run_agent(
        message="first", context_prompt="", history=[], source=_source(),
        session_id="sess-stop", session_key=SESSION_KEY,
        run_generation=runner._begin_session_run_generation(SESSION_KEY),
    )


def _setup(monkeypatch, tmp_path, agent_cls):
    agent_cls.calls = []
    _install_fake_agent(monkeypatch, tmp_path, agent_cls)
    adapter = HookRecordingAdapter()
    return _make_runner(adapter), adapter


@pytest.mark.asyncio
async def test_stopped_turn_does_not_run_its_leftover_steer(monkeypatch, tmp_path):
    runner, _adapter = _setup(monkeypatch, tmp_path, _SteeredAgent)
    _stop_while_worker_finishes(monkeypatch, runner)

    await _first_turn(runner)

    assert _SteeredAgent.calls == ["first"]


@pytest.mark.asyncio
async def test_stopped_turn_leaves_the_pending_slot_to_the_next_turn(monkeypatch, tmp_path):
    runner, adapter = _setup(monkeypatch, tmp_path, _TwoTurnAgent)
    queued = MessageEvent(text="queued message", source=_source(), message_id="queued")
    _stop_while_worker_finishes(
        monkeypatch, runner, then=lambda: adapter._pending_messages.__setitem__(SESSION_KEY, queued))

    await _first_turn(runner)

    assert _TwoTurnAgent.calls == ["first"]
    assert adapter._pending_messages[SESSION_KEY] is queued


@pytest.mark.asyncio
async def test_current_turn_still_runs_its_queued_follow_ups(monkeypatch, tmp_path):
    runner, adapter = _setup(monkeypatch, tmp_path, _SteeredAgent)
    adapter._pending_messages[SESSION_KEY] = MessageEvent(
        text="queued message", source=_source(), message_id="queued")

    await _first_turn(runner)

    # The steer runs first, then the queued message, all under the same live generation.
    assert _SteeredAgent.calls == ["first", "steered message", "queued message"]
