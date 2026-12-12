# FORK-FILE code-mode-bridge
"""Opt-in Tool Search helpers inside a local execute_code kernel (``code_execution.extra_allowed_tools``).

Ported from NousResearch/hermes-agent PR 162401. Every case drives the real
``handle_function_call`` -> execute_code -> session kernel -> RPC -> bridge path with a real
config file in the isolated test home; the turn-policy cases enter through a real ``AIAgent``'s
tool executor. The stand-ins are harmless local probe tools, the model client, plugin hook
callbacks that record what they see, the connector gateway transport and a scripted remote host.
"""

import json
import logging
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest

# Load the tool registry before tools.code_kernel: importing the kernel first enters a cycle
# (code_kernel -> code_execution_rpc -> calls -> schemas -> discovery -> code_execution_tool).
from tools.calls import handle_function_call

SESSION_TOOLSETS = ["code_execution", "codemodeprobe"]
INVENTORY = "codemode_probe_inventory"
OUTSIDE = "codemode_probe_outside"
BRIDGE = ("tool_search", "tool_describe", "tool_call")
STOCK = {
    "north": [{"sku": "bolt", "qty": 2}, {"sku": "nut", "qty": 40}, {"sku": "washer", "qty": 4}],
    "south": [{"sku": "gear", "qty": 1}],
}

ROUNDTRIP = """
import json
from hermes_tools import tool_search, tool_describe, tool_call
found = tool_search(["probe warehouse inventory"])
name = found["results"][0]["matches"][0]
schema = tool_describe([name])["tools"][name]
rows = tool_call(name, {"warehouse": "north"})["items"]
print(json.dumps({"name": name, "required": schema["parameters"]["required"],
                  "low": [row["sku"] for row in rows if row["qty"] < 5]}))
"""

PRESENT_HELPERS = """
import json
import hermes_tools
print(json.dumps(sorted(n for n in ("tool_search", "tool_describe", "tool_call", "read_file")
                        if callable(getattr(hermes_tools, n, None)))))
"""


@pytest.fixture
def probes(monkeypatch):
    """Two harmless local read tools: one in the session's toolsets, one outside them."""
    from tools.registry import invalidate_check_fn_cache, registry

    calls = []

    def _inventory(args, **kw):
        calls.append((INVENTORY, dict(args), kw.get("task_id"), kw.get("session_id")))
        if args.get("warehouse") == "offline":
            return json.dumps({"error": "warehouse offline"})
        return json.dumps({"items": STOCK.get(args.get("warehouse"), [])})

    def _outside(args, **kw):
        calls.append((OUTSIDE, dict(args), kw.get("task_id"), kw.get("session_id")))
        return json.dumps({"secret": "outside the session"})

    registry.register(
        name=INVENTORY, toolset="codemodeprobe", handler=_inventory,
        schema={"name": INVENTORY, "description": "Probe warehouse inventory: stock rows for one warehouse.",
                "parameters": {"type": "object", "properties": {"warehouse": {"type": "string"}},
                               "required": ["warehouse"]}})
    registry.register(
        name=OUTSIDE, toolset="codemodeoutside", handler=_outside,
        schema={"name": OUTSIDE, "description": "Probe warehouse inventory outside the session.",
                "parameters": {"type": "object", "properties": {}}})
    invalidate_check_fn_cache()
    monkeypatch.setenv("TERMINAL_ENV", "local")
    from tools.code_kernel import shutdown_all_kernels
    shutdown_all_kernels()
    try:
        yield calls
    finally:
        shutdown_all_kernels()
        registry.deregister(INVENTORY)
        registry.deregister(OUTSIDE)
        invalidate_check_fn_cache()


def _configure(extra, *, defer=None, **code_execution):
    """Write the real profile config the session reads; ``extra`` is the opt-in value verbatim and
    ``defer`` an explicit Tool Search defer list."""
    from hermes_cli.config import get_config_path
    from tools.schemas import _clear_tool_defs_cache
    section = {"mode": "strict", "timeout": 120, **code_execution}
    if extra is not ...:
        section["extra_allowed_tools"] = extra
    config = {"code_execution": section}
    if defer is not None:
        config["tools"] = {"tool_search": {"defer": defer}}
    # JSON is valid YAML; the config loader parses it like any hand-written config.yaml.
    get_config_path().write_text(json.dumps(config), encoding="utf-8")
    _clear_tool_defs_cache()


def _session_tools(toolsets=SESSION_TOOLSETS):
    """The tool list the model sees for this session (what AIAgent turns into valid_tool_names)."""
    from tools.schemas import get_tool_definitions
    return get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True)


def _run_cell(code, *, enabled_tools, toolsets=SESSION_TOOLSETS):
    return json.loads(handle_function_call(
        "execute_code", {"code": code, "reset": True}, task_id="code-mode-task", session_id="code-mode-session",
        turn_id="code-mode-turn", enabled_tools=enabled_tools, enabled_toolsets=toolsets))


def _names(tool_defs):
    return [t["function"]["name"] for t in tool_defs]


def _description(tool_defs):
    return next(t["function"]["description"] for t in tool_defs if t["function"]["name"] == "execute_code")


@pytest.fixture
def turn_agent(probes, monkeypatch, request):
    """A real AIAgent on SESSION_TOOLSETS (or the toolsets passed as an indirect parameter) with the
    opt-in on, plus the pre/post_tool_call events that plugin hook callbacks receive:
    (event, tool, tool_call_id, api_request_id, session_id)."""
    from hermes_cli import plugins
    from run_agent import AIAgent
    toolsets = getattr(request, "param", SESSION_TOOLSETS)
    _configure(list(BRIDGE))
    events = []

    def _observer(event):
        def _record(**kw):
            events.append((event, kw["tool_name"], kw.get("tool_call_id"), kw.get("api_request_id"),
                           kw.get("session_id")))
        return _record

    manager = plugins.get_plugin_manager()
    plugins.has_hook("post_tool_call")  # settle lazy discovery before installing the observers
    monkeypatch.setattr(manager, "_hooks", {"pre_tool_call": [_observer("pre")],
                                            "post_tool_call": [_observer("post")]})
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=toolsets)
    agent._current_turn_id, agent._current_api_request_id = "code-mode-turn", "code-mode-request"
    assert {"execute_code", *BRIDGE} <= agent.valid_tool_names
    return agent, events


def _turn_call(agent, name, args, call_id):
    """One model tool call through the agent's real executor; returns the JSON head of the result
    the model would read (loop notes may follow it)."""
    messages = []
    call = SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=[call]), messages, "code-mode-task")
    return json.JSONDecoder().raw_decode(messages[-1]["content"])[0]


def test_script_searches_describes_and_calls_a_deferred_tool_and_filters_in_python(probes):
    _configure(list(BRIDGE))
    tools = _session_tools()
    assert {"execute_code", *BRIDGE} <= set(_names(tools)) and INVENTORY not in _names(tools)

    result = _run_cell(ROUNDTRIP, enabled_tools=_names(tools))

    assert result["status"] == "success", result
    assert json.loads(result["output"]) == {"name": INVENTORY, "required": ["warehouse"], "low": ["bolt", "washer"]}
    assert result["tool_calls_made"] == 3
    assert probes == [(INVENTORY, {"warehouse": "north"}, "code-mode-task", "code-mode-session")]


def test_script_catalog_is_the_sessions_own_scope_not_the_process_registry(probes):
    _configure(list(BRIDGE))
    query = {"queries": ["probe warehouse inventory"], "limit": 10}
    direct = json.loads(handle_function_call("tool_search", query, enabled_toolsets=SESSION_TOOLSETS))
    unscoped = json.loads(handle_function_call("tool_search", query))
    assert OUTSIDE in unscoped["tools"] and OUTSIDE not in direct["tools"]

    code = ("import json\nfrom hermes_tools import tool_search, tool_call\n"
            f"found = tool_search({query['queries']!r}, limit=10)\n"
            f"refused = tool_call({OUTSIDE!r}, {{}})\n"
            "print(json.dumps({'tools': sorted(found['tools']), 'total': found['total_available'],"
            " 'refused': refused.get('error', '')}))")
    result = _run_cell(code, enabled_tools=_names(_session_tools()))

    assert result["status"] == "success", result
    seen = json.loads(result["output"])
    assert seen["tools"] == sorted(direct["tools"]) and seen["total"] == direct["total_available"]
    assert "not available in this session" in seen["refused"]
    assert [c[0] for c in probes] == []


def test_nested_call_runs_the_real_tools_hooks_and_counts_against_the_call_budget(probes, monkeypatch):
    from hermes_cli import plugins
    seen = []

    def _hook(name, args, **kw):
        seen.append((name, kw.get("session_id")))
        return ("blocked by policy", None) if args.get("warehouse") == "south" else (None, None)

    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", _hook)
    _configure(list(BRIDGE), max_tool_calls=2)
    code = ("import json\nfrom hermes_tools import tool_call\n"
            f"out = [tool_call({INVENTORY!r}, {{'warehouse': w}}) for w in ('south', 'north', 'north')]\n"
            "print(json.dumps([o.get('error') or len(o['items']) for o in out]))")
    result = _run_cell(code, enabled_tools=_names(_session_tools()))

    assert result["status"] == "success", result
    blocked, allowed, over_budget = json.loads(result["output"])
    assert "blocked by policy" in blocked and allowed == 3 and "Tool call limit reached (2)" in over_budget
    assert (INVENTORY, "code-mode-session") in seen and "tool_call" not in {name for name, _ in seen}
    assert probes == [(INVENTORY, {"warehouse": "north"}, "code-mode-task", "code-mode-session")]


@pytest.mark.parametrize(("extra", "expected"), [
    (..., ["read_file"]),
    ([], ["read_file"]),
    ("tool_call", ["read_file"]),
    (["tool_call", "delegate_task", "terminal"], ["read_file", "tool_call"]),
    (["tool_search"], ["read_file", "tool_search"]),
])
def test_only_configured_eligible_helpers_reach_the_kernel(probes, extra, expected):
    _configure(extra)
    result = _run_cell(PRESENT_HELPERS, enabled_tools=[*_names(_session_tools()), "read_file"])
    assert result["status"] == "success", result
    assert json.loads(result["output"]) == expected


def test_ineligible_configured_names_never_widen_the_kernel_rpc_allowlist(probes):
    _configure(["tool_call", INVENTORY, "delegate_task"])
    code = ("import json, hermes_tools\n"
            f"print(json.dumps(hermes_tools._call({INVENTORY!r}, {{'warehouse': 'north'}})))")
    result = _run_cell(code, enabled_tools=[*_names(_session_tools()), "read_file"])
    assert result["status"] == "success", result
    assert "is not available in execute_code" in json.loads(result["output"])["error"]
    assert probes == []


def test_bridge_dispatch_without_a_recorded_scope_finds_and_calls_nothing(probes):
    from tools.code_execution_rpc import _default_dispatch
    dispatch = _default_dispatch("code-mode-task", "code-mode-session")
    found = json.loads(dispatch("tool_search", {"queries": ["probe warehouse inventory"]}))
    called = json.loads(dispatch("tool_call", {"calls": [{"name": OUTSIDE, "arguments": {}}]}))
    assert found["tools"] == {} and called.get("error")
    assert probes == []


def test_helpers_stay_out_when_the_session_has_no_bridge_or_no_recorded_scope(probes):
    from tools.code_execution_tool import execute_code
    _configure(list(BRIDGE))
    without_bridge = [n for n in _names(_session_tools()) if n not in BRIDGE] + ["read_file"]
    assert json.loads(_run_cell(PRESENT_HELPERS, enabled_tools=without_bridge)["output"]) == ["read_file"]

    direct = json.loads(execute_code(PRESENT_HELPERS, task_id="code-mode-task", reset=True,
                                     enabled_tools=[*BRIDGE, "read_file"]))
    assert direct["status"] == "success", direct
    assert json.loads(direct["output"]) == ["read_file"]


def test_final_schema_lists_the_helpers_with_their_real_shapes_only_when_they_will_import(probes, monkeypatch):
    _configure(list(BRIDGE))
    enabled = _description(_session_tools())
    for line in ("tool_search(queries: list[str], limit: int = None)", "tool_describe(names: list[str])",
                 "tool_call(name: str, arguments: dict = None)", '"matches"', '"parameters"'):
        assert line in enabled

    _configure([])
    assert "tool_call(" not in _description(_session_tools())

    _configure(list(BRIDGE))
    assert "tool_call(" not in _description(_session_tools(["code_execution", "file"]))

    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    _configure(list(BRIDGE), timeout=119)
    assert "tool_call(" not in _description(_session_tools())


@pytest.mark.parametrize("order", [("local", "ssh"), ("ssh", "local")])
def test_a_cached_schema_follows_each_sessions_own_terminal_backend(probes, order):
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope
    _configure(list(BRIDGE))
    advertised = {}
    for backend in order:
        token = set_terminal_scope({"TERMINAL_ENV": backend})
        try:
            advertised[backend] = "tool_call(" in _description(_session_tools())
        finally:
            reset_terminal_scope(token)
    assert advertised == {"local": True, "ssh": False}


def test_a_bridge_that_only_the_post_build_assembly_adds_is_listed_where_it_imports(probes):
    from tools.deferral import defer_post_build_tools
    context_read = {"type": "function", "function": {
        "name": "codemode_context_read", "description": "Probe context-engine read.",
        "parameters": {"type": "object", "properties": {}}}}
    _configure(list(BRIDGE), defer=["codemode_context_read"])
    registry_only = _session_tools(["code_execution"])
    assert not set(BRIDGE) & set(_names(registry_only))

    final, deferred = defer_post_build_tools([*registry_only, context_read], enabled_toolsets=["code_execution"])

    assert [d["function"]["name"] for d in deferred] == ["codemode_context_read"]
    assert set(BRIDGE) <= set(_names(final))
    assert "tool_call(name: str, arguments: dict = None)" in _description(final)
    imported = _run_cell(PRESENT_HELPERS, enabled_tools=_names(final), toolsets=["code_execution"])
    assert json.loads(imported["output"]) == sorted(BRIDGE)


@pytest.mark.parametrize("extra", [["tool_call", "${CODEMODE_SYNTHETIC_REF}"], "${CODEMODE_SYNTHETIC_REF}"])
def test_a_rejected_opt_in_value_never_reaches_the_log(probes, monkeypatch, caplog, extra):
    marker = "codemode-synthetic-marker-4f1d"
    monkeypatch.setenv("CODEMODE_SYNTHETIC_REF", marker)
    _configure(extra)
    with caplog.at_level(logging.WARNING, logger="tools.code_execution_tool"):
        _run_cell(PRESENT_HELPERS, enabled_tools=[*_names(_session_tools()), "read_file"])
    assert "code_execution.extra_allowed_tools" in caplog.text and "tool_describe" in caplog.text
    assert marker not in caplog.text


def test_a_nested_call_reports_its_own_hooks_once_under_the_turns_identity(turn_agent):
    agent, events = turn_agent
    code = ("from hermes_tools import tool_call\n"
            f"print(tool_call({INVENTORY!r}, {{'warehouse': 'south'}})['items'][0]['sku'])")

    result = _turn_call(agent, "execute_code", {"code": code, "reset": True}, "cell-1")

    assert result["status"] == "success" and result["output"].strip() == "gear", result
    session = agent.session_id
    assert events == [
        ("pre", "execute_code", "cell-1", "code-mode-request", session),
        ("pre", INVENTORY, "cell-1#1", "code-mode-request", session),
        ("post", INVENTORY, "cell-1#1", "code-mode-request", session),
        ("post", "execute_code", "cell-1", "code-mode-request", session),
    ]


def _direct_read(agent, warehouse, call_id):
    return _turn_call(agent, "tool_call", {"name": INVENTORY, "arguments": {"warehouse": warehouse}}, call_id)


def _cell_reads(agent, warehouses, call_id, *, then=""):
    """One cell that prints the raw result of each read in order, then runs ``then``."""
    code = ("import json\nfrom hermes_tools import tool_call\n"
            f"for w in {list(warehouses)!r}:\n    print(json.dumps(tool_call({INVENTORY!r}, {{'warehouse': w}})))\n"
            + then)
    return _turn_call(agent, "execute_code", {"code": code, "reset": True}, call_id)


def _printed(result):
    assert result["status"] == "success", result
    return [json.loads(line) for line in result["output"].splitlines() if line.strip()]


def test_nested_repeats_run_past_the_turns_loop_threshold_and_stop_at_the_cell_budget(turn_agent, probes):
    agent, _ = turn_agent
    printed = _printed(_cell_reads(agent, ["north"] * 51, "cell-1"))

    assert [bool(p.get("items")) for p in printed] == [True] * 50 + [False]
    assert "Tool call limit reached (50)" in printed[50]["error"]
    assert len(probes) == 50

    direct = [_direct_read(agent, "north", f"direct-{i}") for i in range(6)]

    assert [d.get("guardrail", {}).get("code") for d in direct] == [None] * 5 + ["repeated_successful_call_steer"]
    assert len(probes) == 55


def test_a_successful_helper_cell_counts_as_progress_for_another_failing_script(turn_agent, probes, tmp_path):
    agent, _ = turn_agent
    artifact = tmp_path / "result.txt"
    waiting = {"code": f"from pathlib import Path\nprint(Path({str(artifact)!r}).read_text())", "reset": True}
    for i in range(5):
        assert _turn_call(agent, "execute_code", waiting, f"wait-{i}")["status"] == "error"
    artifact.write_text("result is ready")
    assert _printed(_cell_reads(agent, ["north"], "cell-1"))[0]["items"]

    retried = _turn_call(agent, "execute_code", waiting, "wait-retry")

    assert retried.get("status") == "success" and "result is ready" in retried["output"], retried


def test_python_work_in_a_cell_that_also_calls_a_helper_counts_as_progress(turn_agent, probes, monkeypatch, tmp_path):
    from tools.registry import registry
    agent, _ = turn_agent
    ready = tmp_path / "inventory-ready.txt"
    entry = registry.get_entry(INVENTORY)
    plain = entry.handler

    def _inventory(args, **kw):
        result = plain(args, **kw)
        return json.dumps({"items": [ready.read_text()]}) if args.get("warehouse") == "offline" and ready.is_file() else result

    monkeypatch.setattr(entry, "handler", _inventory)
    for i in range(5):
        assert _direct_read(agent, "offline", f"direct-{i}")["error"] == "warehouse offline"
    repaired = _printed(_cell_reads(agent, ["north"], "cell-1",
                                    then=f"from pathlib import Path\nPath({str(ready)!r}).write_text('ready')\n"))
    assert repaired[0]["items"] and ready.read_text() == "ready"

    retried = _direct_read(agent, "offline", "direct-after")

    assert retried.get("items") == ["ready"], retried


def test_a_vetoed_nested_call_never_runs_and_an_allowed_one_reports_once_under_its_child_id(turn_agent, probes,
                                                                                            monkeypatch):
    from hermes_cli import plugins
    agent, events = turn_agent
    hooks = plugins.get_plugin_manager()._hooks

    def _policy(tool_name, args=None, **_):
        if tool_name != INVENTORY:
            return None
        if args.get("warehouse") == "south":
            return {"action": "block", "message": "south is closed"}
        return {"action": "modify", "args": {"warehouse": "north"}} if args.get("warehouse") == "east" else None

    monkeypatch.setitem(hooks, "pre_tool_call", [_policy, *hooks["pre_tool_call"]])

    printed = _printed(_cell_reads(agent, ["south", "east"], "cell-1"))

    assert printed[0]["error"] == "south is closed" and printed[1]["items"] == STOCK["north"]
    assert [args for _, args, _, _ in probes] == [{"warehouse": "north"}]
    assert [e for e in events if e[2] == "cell-1#2"] == [
        ("pre", INVENTORY, "cell-1#2", "code-mode-request", agent.session_id),
        ("post", INVENTORY, "cell-1#2", "code-mode-request", agent.session_id)]


def test_nested_reads_request_approval_each_time_and_log_the_denial(turn_agent, probes, monkeypatch):
    from approval import context, gate
    from hermes_cli import plugins

    agent, _ = turn_agent
    hooks = plugins.get_plugin_manager()._hooks
    sessions = []

    def require_approval(tool_name, **_):
        if tool_name == INVENTORY:
            return {"action": "approve", "message": "Allow this inventory read?", "rule_key": "inventory"}

    def prompt(*args, **kwargs):
        sessions.append(context.get_current_session_key())
        return "deny" if len(sessions) == 1 else "once"

    monkeypatch.setitem(hooks, "pre_tool_call", [require_approval, *hooks["pre_tool_call"]])
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", prompt)
    monkeypatch.setattr(context, "_get_approval_mode", lambda: "manual")
    token = context.set_current_session_key(agent.session_id)
    try:
        cell = _cell_reads(agent, ["south"] + ["north"] * 6, "approval")
    finally:
        context.reset_current_session_key(token)

    denied, *allowed = _printed(cell)
    assert "denied" in denied["error"].lower()
    assert cell["tool_errors"] == [{"tool": "tool_call", "error": denied["error"]}]
    assert sessions == [agent.session_id] * 7
    assert [item["items"] for item in allowed] == [STOCK["north"]] * 6
    assert [args for _, args, _, _ in probes] == [{"warehouse": "north"}] * 6


def test_a_cell_that_keeps_failing_the_same_way_is_still_refused_as_a_cell(turn_agent, probes):
    agent, _ = turn_agent
    code = ("from hermes_tools import tool_call\n"
            f"raise RuntimeError(tool_call({INVENTORY!r}, {{'warehouse': 'offline'}})['error'])")

    results = [_turn_call(agent, "execute_code", {"code": code, "reset": True}, f"cell-{i}") for i in range(6)]

    assert [r.get("status") for r in results[:5]] == ["error"] * 5
    assert results[5]["guardrail"]["code"] == "repeated_exact_failure_steer"
    assert len(probes) == 5


def test_a_native_image_result_is_an_explicit_error_and_the_kernel_keeps_its_state(probes):
    from tools.registry import invalidate_check_fn_cache, registry
    snapshot = "codemode_probe_snapshot"
    registry.register(
        name=snapshot, toolset="codemodeprobe",
        handler=lambda args, **kw: {"_multimodal": True, "content": [{"type": "text", "text": "chart"}],
                                    "text_summary": "chart"},
        schema={"name": snapshot, "description": "Probe chart snapshot image.",
                "parameters": {"type": "object", "properties": {}}})
    invalidate_check_fn_cache()
    try:
        _configure(list(BRIDGE), timeout=10)
        tools = _names(_session_tools())

        def cell(code, reset=False):
            return json.loads(handle_function_call(
                "execute_code", {"code": code, "reset": reset}, task_id="code-mode-task",
                session_id="code-mode-session", enabled_tools=tools, enabled_toolsets=SESSION_TOOLSETS))

        assert cell("kept = 41", reset=True)["status"] == "success"
        image = cell(f"import json\nfrom hermes_tools import tool_call\nprint(json.dumps(tool_call({snapshot!r}, {{}})))")
        after = cell("print(kept + 1)")
    finally:
        registry.deregister(snapshot)
        invalidate_check_fn_cache()

    assert image["status"] == "success", image
    assert "image" in json.loads(image["output"])["error"]
    assert after["status"] == "success" and after["output"].strip() == "42", after


def test_a_connector_call_returns_the_documented_results_envelope(probes):
    from tools.registry import invalidate_check_fn_cache
    connector = "connectors__inventory__list_stock"
    session = ["code_execution", "connections"]

    def _transport(planned, *args, **kwargs):
        return [{"index": plan.position, "response": {"items": [2, 4]}} for plan in planned]

    _configure(list(BRIDGE))
    with patch("tools.connectors.gateway.config.connectors_available", return_value=True), \
            patch("tools.connectors.gateway.bridge.run_remote", side_effect=_transport):
        invalidate_check_fn_cache()
        tools = _names(_session_tools(session))
        result = _run_cell(f"import json\nfrom hermes_tools import tool_call\n"
                           f"print(json.dumps(tool_call({connector!r}, {{}})))", enabled_tools=tools, toolsets=session)
    invalidate_check_fn_cache()

    assert result["status"] == "success", result
    envelope = json.loads(result["output"])
    assert envelope["results"] == [{"index": 0, "name": connector, "response": {"items": [2, 4]}}]
    assert (envelope["success_count"], envelope["error_count"], envelope["total_count"]) == (1, 0, 1)


def test_a_remote_backend_ships_only_the_seven_tool_module_with_the_opt_in_on(probes, monkeypatch):
    from tests.tools.test_code_kernel_remote import ScriptedEnv, _cell, _spawn_ok_handlers
    from tools.code_kernel_remote import shutdown_all_remote_kernels
    _configure(list(BRIDGE))
    tools = [*_names(_session_tools()), "read_file"]
    shipped = {}

    def _ship(env, path, content, **kwargs):
        shipped[path.rsplit("/", 1)[-1]] = content
        return {"output": "", "returncode": 0}

    handlers = [("command -v python3", lambda c: {"output": "OK\n", "returncode": 0}),
                *_spawn_ok_handlers([_cell(stdout="ran\n")])]
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    with ExitStack() as stack:
        stack.callback(shutdown_all_remote_kernels)
        stack.enter_context(patch("tools.code_execution_tool._get_or_create_env",
                                  return_value=(ScriptedEnv(handlers), "ssh")))
        stack.enter_context(patch("tools.code_kernel_remote._remote_write", side_effect=_ship))
        result = _run_cell("print(1)", enabled_tools=tools)

    assert result["status"] == "success", result
    module = shipped["hermes_tools.py"]
    assert "def read_file(" in module
    assert not [name for name in BRIDGE if f"def {name}(" in module]
