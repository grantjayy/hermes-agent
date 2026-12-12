# FORK-FILE harnesses
"""Owner-managed Kanban worker with only the external inference endpoint substituted.

The dispatcher's worker client starts the profile owner, whose managed worker runs the agent
(``gateway.session_kanban``). ``Model`` is the loopback inference endpoint. ``register`` loads as
a profile plugin inside that managed worker, so the owner-bound proofs run in the agent's own
process with the identity ``bind_worker_context`` bound for the claimed attempt.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import sys
import traceback


class Model(BaseHTTPRequestHandler):
    """Chat completions: start ``native-worker-result`` once per attempt, then finish."""

    def log_message(self, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tools = body.get("tools") or []
        names = {tool.get("function", {}).get("name") for tool in tools}
        message: dict[str, object] = {"role": "assistant", "content": "fixture finished"}
        finish = "stop"
        if not tools:
            message["content"] = "Fixture"
        elif not any(m.get("role") == "tool" for m in body.get("messages", [])):
            name, arguments = "claude_run", {
                "cwd": self.server.workspace, "prompt": "native-worker-result"}
            # Deferred tool search offers plugin tools through its own dispatcher.
            if "tool_call" in names:
                name, arguments = "tool_call", {"name": "claude_run", "arguments": arguments}
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "index": 0, "id": "worker-owned-call", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}]}
            finish = "tool_calls"
        payload = json.dumps({"id": "fixture", "object": "chat.completion", "created": 1,
            "model": "fixture-model",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode()
        kind = "application/json"
        if body.get("stream"):
            payload = ("data: " + json.dumps({"id": "fixture", "object": "chat.completion.chunk",
                "created": 1, "model": "fixture-model",
                "choices": [{"index": 0, "delta": message, "finish_reason": finish}]})
                + "\n\ndata: [DONE]\n\n").encode()
            kind = "text/event-stream"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def install_fixture(directory: Path) -> dict[str, str]:
    """Test-owned install identity for the owner's real CLI boot maintenance.

    HOME alone does not relocate boot's install-local launcher publication. Reuse only the
    already-running test interpreter.
    """
    install, runtime, user_home = directory / "install", directory / "runtime", directory / "home"
    for path in (install, runtime, user_home):
        path.mkdir(parents=True)
    python_root = Path(sys.executable).parent
    if os.name != "nt":
        python_root = python_root.parent
    (runtime / "facts.json").write_text(json.dumps({
        "schema": 1,
        "packages": {"python": {"version": "fixture", "entry": str(python_root)}},
    }), encoding="utf-8")
    (install / "install-stamp.json").write_text(json.dumps({
        "tag": "native-worker-fixture", "runtimeDir": str(runtime),
        "updateMechanism": "git",
    }), encoding="utf-8")
    return {"HOME": str(user_home), "HERMES_INSTALL_ROOT": str(install),
            "HERMES_RUNTIME_DIR": str(runtime)}


def register(ctx: object) -> None:
    ctx.register_hook("post_tool_call", _prove_owner)


def _prove_owner(tool_name: str, args: dict, **_: object) -> None:
    if "claude_run" not in (tool_name, args.get("name")):
        return
    receipt = Path(os.environ["HERMES_KANBAN_WORKSPACE"]) / (
        "worker-" + os.environ["HERMES_KANBAN_RUN_ID"] + ".json")
    try:
        proof = _owner_proof()
    except BaseException:
        # Hook failures are only logged by the dispatcher; the receipt carries them to the test.
        receipt.write_text(json.dumps({"error": traceback.format_exc()}))
        raise
    receipt.write_text(json.dumps(proof))


def _owner_proof() -> dict[str, object]:
    from hermes_cli.plugins import PluginContext, PluginManager
    from hermes_cli.plugins_manifest import PluginManifest
    from model_tools import handle_function_call
    from pm.paths import install_root

    caller = PluginContext(PluginManifest(name="worker-proof"), PluginManager()).caller
    assert caller is not None and caller.worker is not None
    runs = json.loads(
        handle_function_call("claude_sessions", {}, session_id="retry-proof")
    )["runs"]
    assert len(runs) == 1, runs
    result = json.loads(
        handle_function_call(
            "harness_wait",
            {"handle": runs[0]["handle"], "timeout_seconds": 10},
            session_id="retry-proof",
        )
    )
    assert result.get("result") == "native-worker-result", result
    from agent.delegation_context import (
        delegated_child_context,
        non_dispatcher_owned_context,
        delegated_child_subprocess_env,
    )
    import subprocess

    for boundary in (
        delegated_child_context("worker-child"),
        non_dispatcher_owned_context(),
    ):
        with boundary:
            for name in (
                "claude_status",
                "claude_cancel",
                "claude_result",
                "harness_wait",
            ):
                arguments = (
                    {"handle": runs[0]["handle"]}
                    if name == "harness_wait"
                    else {"run_id": runs[0]["run_id"]}
                )
                denied = json.loads(
                    handle_function_call(name, arguments, session_id="worker-child")
                )
                assert denied == {"error": "run_owned_by_other_session"}, denied
    with delegated_child_context("worker-subprocess"):
        environment = delegated_child_subprocess_env()
        program = (
            "import json; from model_tools import handle_function_call; result=json.loads(handle_function_call('claude_result', "
            + repr({"run_id": runs[0]["run_id"]})
            + ",session_id='worker-child')); assert result=={'error':'run_owned_by_other_session'}, result"
        )
        child = subprocess.run(
            [sys.executable, "-c", program],
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            capture_output=True,
            text=True,
        )
        assert child.returncode == 0, child.stderr
    return {
        "board": caller.worker.board,
        "task": caller.worker.task,
        "run_id": runs[0]["run_id"],
        "pid": os.getpid(),
        "parent": os.getppid(),
        "install": str(install_root()),
    }
