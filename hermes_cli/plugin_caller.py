# FORK-FILE harnesses
"""Immutable native caller facts for owner-bound plugin operations.

The snapshot exposes identities, not credentials or paths. It is observational:
model arguments cannot set it and generated terminal task IDs are never owners.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os

from agent.delegation_context import (
    is_delegated_child_process_context,
    is_dispatcher_owned_worker_context,
)
from gateway.session_context import get_session_env
from hermes_constants import hermes_home_key
from approval.context import _approval_session_id, _approval_tool_call_id


@dataclass(frozen=True, slots=True)
class WorkerOwner:
    """Effective board identity and durable task; retry run IDs are excluded.

    ``board`` includes a digest of the native resolved database identity so
    equal slugs in separate board roots cannot share authority. No path leaks.
    """

    board: str
    task: str


@dataclass(frozen=True, slots=True)
class PluginCaller:
    """Read-only snapshot; retain for comparison, never mutate to change scope.

    ``profile_id`` is opaque and separates custom profile homes with equal
    display names. ``tool_call_id`` is correlation, not owner authority.
    """

    profile_id: str
    session_id: str | None
    worker: WorkerOwner | None
    tool_call_id: str | None


def current_plugin_caller(profile_scope: str) -> PluginCaller | None:
    """Read existing context at dispatch; refuse a foreign profile context.

    The approval dispatch binding supplies correlation without extending handler
    kwargs or introducing a parallel caller store. Nested public dispatch retains
    that binding; concurrent native dispatches already use separate ContextVars.
    """
    if hermes_home_key() != profile_scope:
        return None
    child = is_delegated_child_process_context()
    session_id = (
        get_session_env("HERMES_SESSION_ID")
        if child
        else _approval_session_id.get() or get_session_env("HERMES_SESSION_ID")
    )
    worker = None
    if (
        is_dispatcher_owned_worker_context()
        and not child
        and not get_session_env("HERMES_CRON_SESSION")
    ):
        board = os.environ.get("HERMES_KANBAN_BOARD", "")
        task = os.environ.get("HERMES_KANBAN_TASK", "")
        if board and task:
            from hermes_cli.kanban_db import get_current_board, kanban_db_path

            board = get_current_board()
            board = (
                board
                + ":"
                + hashlib.sha256(
                    str(kanban_db_path(board).resolve()).encode()
                ).hexdigest()
            )
            worker = WorkerOwner(board, task)
    if not session_id and worker is None:
        return None
    return PluginCaller(
        profile_id=hashlib.sha256(profile_scope.encode()).hexdigest(),
        session_id=session_id or None,
        worker=worker,
        tool_call_id=_approval_tool_call_id.get() or None,
    )
