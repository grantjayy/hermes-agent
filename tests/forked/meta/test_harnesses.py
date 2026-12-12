# FORK-FILE harnesses
"""Claude subset of the pending twelve-tool harnesses requirement."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
import sys
import threading
from typing import TYPE_CHECKING
import weakref

import pytest

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginManager
    from tests.forked.gjc_provider_fixture import FakeProvider

HARNESS_FILES = (
    "__init__.py",
    "plugin.yaml",
    "requirements.txt",
    "claude.py",
    "receipts.py",
    "schemas.py",
    "results.py",
    "binary.py",
    "gjc.py",
    "gjc_schemas.py",
    "sdk_adapter.ts",
    "sdk-pin.json",
    "previews.py",
)


def loopback_transport() -> object:
    """Platform adapter whose only substitution is the outbound chat transport."""
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.base import BasePlatformAdapter, SendResult

    class Transport(BasePlatformAdapter):
        async def connect(self, *, is_reconnect: bool = False) -> bool:
            return True

        async def disconnect(self) -> None:
            self._mark_disconnected()

        async def send(
            self,
            chat_id: str,
            content: str,
            reply_to: str | None = None,
            metadata: dict[str, object] | None = None,
        ) -> SendResult:
            return SendResult(success=True)

        async def get_chat_info(self, chat_id: str) -> dict[str, str]:
            return {"id": chat_id, "type": "dm"}

    return Transport(PlatformConfig(enabled=True), Platform.TELEGRAM)


def claude_fixture(directory: Path) -> Path:
    """Build the only substituted executable from maintained nonexecutable text."""
    import sys

    fixture = directory / "claude-fixture"
    fixture.write_text(
        "#!" + sys.executable + "\n"
        "import json,sys,os,signal\n"
        "from pathlib import Path\n"
        "with (Path.cwd()/'claude-argv.jsonl').open('a') as stream:\n"
        " stream.write(json.dumps({'argv':sys.argv[1:],'cwd':os.getcwd()})+'\\n')\n"
        "prompt=sys.stdin.read()\n"
        "key='--resume' if '--resume' in sys.argv else '--session-id'\n"
        "sid=sys.argv[sys.argv.index(key)+1]\n"
        "if prompt=='fixture:active':\n"
        " signal.alarm(20); signal.pause()\n"
        "elif prompt=='fixture:malformed': print('{')\n"
        "elif prompt=='fixture:missing': print(json.dumps({'type':'assistant'}))\n"
        "elif prompt=='fixture:overflow': print('x'*200001)\n"
        "else:\n"
        " failed=prompt=='fixture:error'\n"
        " print(json.dumps({'type':'result','subtype':'error_during_execution' if failed else 'success','is_error':failed,'session_id':sid,'result':prompt}))\n",
        encoding="utf-8",
    )
    fixture.chmod(0o700)
    return fixture


@pytest.mark.asyncio
async def test_native_completion_target_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.base import MessageEvent
    from gateway.run import GatewayRunner
    from persistence import SessionId
    from persistence.conversation.sessions import NewSession

    home = tmp_path / "completion-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    runner = GatewayRunner(GatewayConfig())
    # The runner's own profile store: a pinned runner._session_db gives it no persistence.
    db = runner.persistence
    assert db is not None

    adapter = loopback_transport()
    accepted: list[MessageEvent] = []
    arrived = asyncio.Event()
    release = asyncio.Event()

    async def inference(event: MessageEvent) -> None:
        accepted.append(event)
        arrived.set()
        await release.wait()

    adapter.set_message_handler(inference)
    runner.adapters[Platform.TELEGRAM] = adapter
    try:
        db.sessions.create(NewSession(session_id=SessionId("completion-owner"), source="cli"))
        assert await runner._classify_completion_target("completion-owner") == "deliver"
        assert await runner._classify_completion_target("missing") == "terminal"

        # An unreadable store defers the claim instead of dropping or delivering it.
        def unreadable(_session_id: object) -> None:
            raise RuntimeError("store read failed")

        with monkeypatch.context() as patch:
            patch.setattr(db.sessions, "get", unreadable)
            assert (
                await runner._classify_completion_target("completion-owner") == "retry"
            )
        assert await runner._classify_completion_target("completion-owner") == "deliver"
        event = {
            "type": "completion",
            "session_id": "proc-completion",
            "started_at": 1,
            "parent_session_id": "completion-owner",
            "platform": "telegram",
            "chat_id": "fixture-chat",
            "chat_type": "dm",
            "session_key": "agent:main:telegram:dm:fixture-chat",
        }
        assert await runner._deliver_completion_notification("completed", event) is True
        await asyncio.wait_for(arrived.wait(), 5)
        assert len(accepted) == 1
        assert accepted[0].metadata["gateway_session_id"] == "completion-owner"
        assert await runner._deliver_completion_notification("duplicate", event) is None
        assert len(accepted) == 1
        busy = dict(event, session_id="proc-busy", started_at=2)
        assert (
            await runner._deliver_completion_notification("busy-completion", busy)
            is True
        )
        assert len(accepted) == 1
        release.set()
        await asyncio.gather(*list(adapter._background_tasks))
        pending = list(adapter._background_tasks)
        if pending:
            await asyncio.gather(*pending)
        assert len(accepted) == 2
        db.sessions.create(NewSession(session_id=SessionId("rotating-owner"), source="cli"))
        db.sessions.end(SessionId("rotating-owner"), "compression")
        assert await runner._classify_completion_target("rotating-owner") == "retry"
        db.sessions.end(SessionId("completion-owner"), "session_reset")
        assert (
            await runner._classify_completion_target("completion-owner") == "terminal"
        )
        assert (
            await runner._deliver_completion_notification(
                "stale", dict(event, session_id="proc-stale")
            )
            is None
        )
        assert len(accepted) == 2
    finally:
        release.set()
        tasks = list(adapter._background_tasks)
        if tasks:
            await asyncio.gather(*tasks)
        runner.session_store.close_all_db_handles()
        runner.close_all_session_db_handles()


def test_native_dispatch_exposes_immutable_caller_without_handler_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hermes_cli.plugins import PluginContext, PluginManager
    from hermes_cli.plugins_manifest import PluginManifest
    from model_tools import handle_function_call
    from tools.registry import registry
    from gateway.session_context import set_current_session_id

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager = PluginManager()
    manifest = PluginManifest(name="caller-probe")
    context = PluginContext(manifest, manager)
    received: list[object] = []

    def handler(args: dict[str, object], **kwargs: object) -> str:
        accessor = getattr(context, "caller", None)
        assert accessor is not None, "native public caller accessor is missing"
        received.append(accessor)
        assert kwargs.get("session_id") == "ordinary-session"
        return json.dumps({"ok": True})

    context.register_tool(
        "caller_probe",
        "caller_probe",
        {
            "name": "caller_probe",
            "description": "Fixture",
            "parameters": {"type": "object", "properties": {}},
        },
        handler,
    )
    set_current_session_id("ordinary-session")
    result = handle_function_call(
        "caller_probe",
        {},
        task_id="generated-turn",
        session_id="ordinary-session",
        tool_call_id="call-identity",
    )
    assert json.loads(result) == {"ok": True}, result
    assert len(received) == 1
    snapshot = received[0]
    from hermes_cli.plugin_caller import PluginCaller

    assert isinstance(snapshot, PluginCaller)
    assert getattr(snapshot, "session_id") == "ordinary-session"
    assert getattr(snapshot, "tool_call_id") == "call-identity"
    assert getattr(snapshot, "worker") is None
    with pytest.raises((AttributeError, TypeError)):
        setattr(snapshot, "session_id", "foreign")
    assert registry.get_entry("caller_probe", scope=manager.scope_key) is not None

    from agent.delegation_context import (
        delegated_child_context,
        non_dispatcher_owned_context,
    )

    monkeypatch.setenv("HERMES_KANBAN_BOARD", "board-a")
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    from hermes_cli.kanban_db import create_board

    create_board("board-a")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "task-a")
    worker = context.caller
    assert worker is not None and worker.worker is not None
    assert worker.worker.board.startswith("board-a:")
    assert worker.worker.task == "task-a"
    from hermes_cli.kanban_db import scoped_current_board

    create_board("board-b")
    with scoped_current_board("board-b"):
        effective = context.caller
        assert effective is not None and effective.worker is not None
        assert effective.worker.board.startswith("board-b:")
        assert effective.worker.board != worker.worker.board
    with delegated_child_context("child-session"):
        child = context.caller
        assert child is not None and child.worker is None
        assert child.session_id == "child-session"
    with non_dispatcher_owned_context():
        cron = context.caller
        assert cron is not None and cron.worker is None
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", "1")
    child_process = context.caller
    assert child_process is not None and child_process.worker is None
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override

    other_home = tmp_path / "other-profile"
    other_home.mkdir()
    token = set_hermes_home_override(other_home)
    try:
        assert context.caller is None
        other_context = PluginContext(manifest, PluginManager())
        other = other_context.caller
        assert other is not None
        assert other.profile_id != snapshot.profile_id
    finally:
        reset_hermes_home_override(token)
    from gateway.session_context import scoped_current_session_id

    monkeypatch.delenv("HERMES_KANBAN_TASK")
    with scoped_current_session_id(""):
        assert context.caller is None
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT")
    snapshots = []

    def nested(args: dict[str, object], **kwargs: object) -> str:
        before = context.caller
        snapshots.append(before)
        response = context.dispatch_tool(
            "caller_probe", {}, session_id="ordinary-session"
        )
        snapshots.append(context.caller)
        return response

    context.register_tool(
        "nested_probe",
        "caller_probe",
        {
            "name": "nested_probe",
            "description": "Nested fixture",
            "parameters": {"type": "object", "properties": {}},
        },
        nested,
    )
    handle_function_call(
        "nested_probe", {}, session_id="ordinary-session", tool_call_id="nested-call"
    )
    assert snapshots[0] == snapshots[1]
    assert snapshots[0].tool_call_id == "nested-call"
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)

    def concurrent_call(number: int) -> tuple[str, str | None]:
        scoped_home = tmp_path / ("concurrent-" + str(number))
        scoped_home.mkdir()
        token = set_hermes_home_override(scoped_home)
        try:
            local = PluginContext(manifest, PluginManager())
            with scoped_current_session_id("concurrent-session-" + str(number)):
                barrier.wait(timeout=5)
                caller = local.caller
                assert caller is not None
                return caller.profile_id, caller.session_id
        finally:
            reset_hermes_home_override(token)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(concurrent_call, (1, 2)))
    assert results[0][0] != results[1][0]
    assert results[0][1] != results[1][1]
    import subprocess
    import sys
    from agent.delegation_context import delegated_child_subprocess_env

    monkeypatch.setenv("HERMES_KANBAN_BOARD", "subprocess-board")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "subprocess-task")
    with delegated_child_context("subprocess-child"):
        environment = delegated_child_subprocess_env()
        assert environment is not None
        command = "from hermes_cli.plugins import PluginContext,PluginManager; from hermes_cli.plugins_manifest import PluginManifest; c=PluginContext(PluginManifest(name='child'),PluginManager()).caller; assert c is None or c.worker is None"
        completed = subprocess.run(
            [sys.executable, "-c", command],
            env=environment,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stderr


def test_native_cli_notification_switch_and_consumption() -> None:
    import queue
    from cli import HermesCLI
    from terminal_backends.process_registry import process_registry

    cli = object.__new__(HermesCLI)
    cli.session_id = "cli-owner"
    cli._session_db = None
    cli._pending_input = queue.Queue()
    assert cli._owns_process_notification({"session_key": "cli-owner"})
    assert not cli._owns_process_notification({"session_key": "previous-cli"})
    event = {
        "type": "completion",
        "session_id": "proc_fixture",
        "session_key": "cli-owner",
        "command": "harmless-fixture",
        "exit_code": 0,
        "output": "completed",
        "started_at": 1,
    }
    process_registry.completion_queue.put(event)
    cli._drain_process_notifications("cli-fixture")
    assert not cli._pending_input.empty()
    cli._pending_input.get_nowait()
    cli._drain_process_notifications("cli-fixture")
    assert cli._pending_input.empty()


@pytest.fixture(autouse=True)
def no_installed_hermes_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    # Test executables are explicit. Do not inspect the installed launcher's
    # parent directory when preparing an isolated terminal child.
    from terminal_backends import local

    monkeypatch.setattr(local, "_resolve_hermes_bin_dir", lambda: None)


def test_dispatcher_produced_owner_survives_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from http.server import ThreadingHTTPServer
    from unittest.mock import patch

    import psutil

    from hermes_cli.boot_bootstrap import record_path
    from hermes_cli.gateway_runtime_discovery import query_identify
    from hermes_cli.kanban_db import claim_task, create_board, create_task, reclaim_task
    from hermes_cli.kanban_db_connect import connect
    from hermes_cli.kanban_db_dispatch import _default_spawn
    from tests.forked.harness_worker_fixture import Model, install_fixture
    from tests.waiting import wait_until

    root = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"])
    home = tmp_path / "dispatcher-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-not-a-credential")
    fixture = claude_fixture(tmp_path)
    destination = home / "plugins/hermes-coding-harnesses"
    destination.mkdir(parents=True)
    for name in HARNESS_FILES:
        (destination / name).write_bytes(
            (root / "hermes-coding-harnesses" / name).read_bytes()
        )
    source = Path(__file__).resolve().parents[3]
    # Observes the managed worker from inside the agent's process; substitutes nothing.
    proof = home / "plugins/harness-retry-proof"
    proof.mkdir(parents=True)
    (proof / "plugin.yaml").write_text(
        "name: harness-retry-proof\nversion: 0.1.0\n"
        "description: Owner-bound harness proof inside the managed Kanban worker\n"
    )
    (proof / "__init__.py").write_text(
        "import sys\nsys.path.insert(0, " + repr(str(source)) + ")\n"
        "from tests.forked.harness_worker_fixture import register\n"
    )
    model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    model.workspace = str(tmp_path)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    (home / "config.yaml").write_text(json.dumps({
        "model": {"default": "fixture-model", "provider": "custom",
                  "base_url": f"http://127.0.0.1:{model.server_port}/v1"},
        # A zero timeout runs hooks on the tool's own thread, inside its caller context.
        "plugins": {"enabled": ["hermes-coding-harnesses", "harness-retry-proof"],
                    "hook_callback_timeout": 0,
                    "entries": {"hermes-coding-harnesses": {"settings": {"executable": str(fixture)}}}},
        "curator": {"enabled": False},
        "gateway": {"multiplex_profiles": False},
        # This test is the only dispatcher: the owner must not spawn its own attempts.
        "kanban": {"dispatch_in_gateway": False},
        "auxiliary": {"title_generation": {"enabled": False}},
    }))
    source_launchers = source / ".hermes/bin"
    launcher_before = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in source_launchers.glob("*") if path.is_file()
    }
    create_board("dispatch-board")
    # Upstream 63e44332f5: a worker whose run is not the card's live run exits before working,
    # so the card must exist on the board and be claimed like a dispatcher would.
    conn = connect(board="dispatch-board")
    task_id = create_task(
        conn, title="Fixture", assignee="default", workspace_kind="dir",
        workspace_path=str(tmp_path), board="dispatch-board",
    )

    # Keep the real Popen handle so this parent reaps its own worker. The
    # dispatcher's PID-only return discards that ownership on POSIX.
    real_popen = subprocess.Popen
    spawned = []

    def spawn_worker(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        spawned.append(process)
        return process

    def logs() -> str:
        paths = [*home.rglob(task_id + ".log"), *tmp_path.glob("owner-*.log"),
                 *(home / "logs").glob("*.log")]
        return "\n".join(path.name + ":\n" + path.read_text() for path in paths)

    def ready() -> bool:
        try:
            return query_identify(home, timeout=2).get("state") == "ready"
        except (OSError, ValueError):
            return False

    # Each attempt gets a fresh profile owner and install identity, so the retry crosses an
    # owner restart. The owner is the bare gateway module entry, which runs the same real boot
    # maintenance as the CLI start the worker client would launch; with HOME and HERMES_HOME both
    # re-homed it is a sandboxed child the live-system guard admits, and it stays ours to stop.
    owners, served = [], []
    try:
        for attempt in (1, 2):
            for key, value in install_fixture(tmp_path / f"attempt-{attempt}").items():
                monkeypatch.setenv(key, value)
            gateway_log = (tmp_path / f"owner-{attempt}.log").open("wb")
            served.append(real_popen(
                [sys.executable, "-m", "gateway.run"],
                cwd=source, env=dict(os.environ), stdin=subprocess.DEVNULL,
                stdout=gateway_log, stderr=subprocess.STDOUT,
            ))
            gateway_log.close()
            wait_until(lambda: ready() or served[-1].poll() is not None, timeout=120,
                       what="profile owner ready")
            assert served[-1].poll() is None, logs()
            if attempt == 2:
                reclaim_task(conn, task_id, reason="retry")
            task = claim_task(conn, task_id)
            assert task is not None
            with patch("hermes_cli.kanban_db_dispatch.subprocess.Popen", side_effect=spawn_worker):
                pid = _default_spawn(task, str(tmp_path), board="dispatch-board")
            assert pid is not None
            process = spawned[-1]
            assert process.pid == pid
            try:
                # Each attempt starts a full Hermes process. This bound catches a hung worker;
                # it is not a speed check, so it leaves room for a slow host under load.
                code = process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
                pytest.fail("Worker timed out:\n" + logs())
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
            if code != 0:
                pytest.fail(logs())
            assert query_identify(home, timeout=5)["pid"] == served[-1].pid
            receipt = tmp_path / ("worker-" + str(task.current_run_id) + ".json")
            if not receipt.is_file():
                pytest.fail("No owner proof:\n" + logs())
            owners.append(json.loads(receipt.read_text()))
            if "error" in owners[-1]:
                pytest.fail(owners[-1]["error"])
            # The agent ran in a worker this attempt's owner spawned, not in the dispatcher's worker
            # client. Parentage is recorded while the agent runs: the owner closes its per-turn
            # managed worker once the result lands, so it may already be gone here.
            assert owners[-1]["parent"] == served[-1].pid
            assert owners[-1]["pid"] not in (served[-1].pid, process.pid)
            served[-1].terminate()
            served[-1].wait(timeout=180)
            wait_until(lambda: not psutil.pid_exists(owners[-1]["pid"]), timeout=10,
                       what="managed worker gone with its owner")
            install = Path(os.environ["HERMES_INSTALL_ROOT"])
            runtime = Path(os.environ["HERMES_RUNTIME_DIR"])
            assert owners[-1]["install"] == str(install)
            assert install.is_relative_to(tmp_path) and not install.is_relative_to(source)
            assert runtime.is_relative_to(tmp_path) and not runtime.is_relative_to(source)
            bootstrap = json.loads(record_path(install).read_text(encoding="utf-8"))
            assert bootstrap["identity"] == "native-worker-fixture"
            assert bootstrap["results"]["expose_cli"]["ok"] is True
            assert "skipped" not in bootstrap["results"]["expose_cli"]
            for name in ("hermes", "hermes-acp"):
                assert (install / ".hermes/bin" / name).is_file()
            assert {
                path.name: (path.read_bytes(), path.stat().st_mtime_ns)
                for path in source_launchers.glob("*") if path.is_file()
            } == launcher_before
    finally:
        for owner in served:
            if owner.poll() is None:
                owner.kill()
            owner.wait(timeout=10)
        model.shutdown()
        model.server_close()
        conn.close()
    assert served[0].pid != served[1].pid
    assert owners[0]["pid"] != owners[1]["pid"]
    assert owners[0]["install"] != owners[1]["install"]
    assert owners[0]["board"] == owners[1]["board"]
    assert owners[0]["run_id"] == owners[1]["run_id"]
    assert owners[0]["task"] == task.id
