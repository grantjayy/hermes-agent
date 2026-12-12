# FORK-FILE project-routing
"""Native profile routing and disabled legacy-memory contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


PROVIDER = '''from agent.memory_provider import MemoryProvider
import json
class FixtureMemory(MemoryProvider):
    name = "local_memory_fixture"
    def is_available(self): return True
    def initialize(self, session_id, **kwargs): self.session_id, self.calls = session_id, []
    def get_tool_schemas(self):
        return [{"name": "fixture_recall", "description": "Echo", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}]
    def handle_tool_call(self, tool_name, args, **kwargs):
        self.calls.append(args["query"])
        return json.dumps({"recalled": args["query"], "session": self.session_id})
def register(ctx): ctx.register_memory_provider(FixtureMemory())
'''


@pytest.fixture
def profile_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    proj = tmp_path / "proj-research"
    (proj / ".git").mkdir(parents=True)
    profile = home / "profiles" / "research"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text(
        f"terminal:\n  cwd: {proj}\nskills:\n  trusted_project_dirs: [{proj}]\n"
        "memory:\n  memory_enabled: false\n  user_profile_enabled: false\n"
    )
    (home / "config.yaml").write_text(yaml.safe_dump({
        "gateway": {"multiplex_profiles": True, "profile_routes": [
            {"platform": "discord", "guild_id": "G1", "chat_id": "CHAN1", "profile": "research"},
            {"platform": "discord", "guild_id": "G1", "chat_id": "CHAN1", "thread_id": "THREAD9", "profile": "research-thread"},
        ]}
    }))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for key in ("TERMINAL_CWD", "HONCHO_API_KEY", "HONCHO_HOST"):
        monkeypatch.delenv(key, raising=False)
    import hermes_cli.config as config
    config._LOAD_CONFIG_CACHE = {}
    config._RAW_CONFIG_CACHE = {}
    return home, profile, proj


def test_profile_routes_bind_channel_and_thread(profile_env):
    home, _, _ = profile_env
    from gateway.config import load_gateway_config
    from gateway.profile_routing import match_profile_route, parse_profile_routes
    raw = yaml.safe_load((home / "config.yaml").read_text())["gateway"]["profile_routes"]
    routes = parse_profile_routes(raw)
    def match(chat, thread=None, parent=None):
        route = match_profile_route(routes, platform="discord", guild_id="G1", chat_id=chat, thread_id=thread, parent_chat_id=parent)
        return route.profile if route else None
    assert match("CHAN1") == "research"
    assert match("THREAD5", "THREAD5", "CHAN1") == "research"
    assert match("THREAD9", "THREAD9", "CHAN1") == "research-thread"
    assert match("OTHER") is None
    cfg = load_gateway_config()
    assert cfg.multiplex_profiles is True
    def match_loaded(chat, thread=None, parent=None):
        route = match_profile_route(cfg.profile_routes, platform="discord", guild_id="G1", chat_id=chat, thread_id=thread, parent_chat_id=parent)
        return route.profile if route else None
    assert match_loaded("CHAN1") == "research"
    assert match_loaded("THREAD5", "THREAD5", "CHAN1") == "research"
    assert match_loaded("THREAD9", "THREAD9", "CHAN1") == "research-thread"
    assert match_loaded("OTHER") is None


def test_profile_runtime_scope_follows_profile_cwd(profile_env):
    home, profile, proj = profile_env
    from agent.runtime_cwd import scope_terminal_cwd
    from agent.skill_utils import find_project_root
    from gateway.run import _profile_runtime_scope
    from hermes_constants import get_hermes_home
    with _profile_runtime_scope(profile, {}):
        assert get_hermes_home() == profile
        assert scope_terminal_cwd() == str(proj)
        assert find_project_root() == proj
    assert get_hermes_home() == home


def test_honcho_session_key_is_thread_local(profile_env, monkeypatch):
    # Upstream removed its bundled Honcho provider (7e53b3ef82); the fork's provider is
    # hermes-honcho-memory from its plugin repository, discovered natively from the profile plugins dir.
    import os
    import shutil
    _, profile, proj = profile_env
    package = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"]) / "hermes-honcho-memory"
    shutil.copytree(package, profile / "plugins" / "hermes-honcho-memory")
    (profile / "config.yaml").write_text((profile / "config.yaml").read_text() + "  provider: hermes-honcho-memory\n")
    (profile / ".env").write_text("HONCHO_API_KEY=fixture-only\n")
    from gateway.run import _profile_runtime_scope
    from plugins.memory import load_memory_provider
    keys = {}
    with _profile_runtime_scope(profile, None):
        for thread in ("THREAD5", "THREAD6"):
            provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
            assert provider is not None, "hermes-honcho-memory not discovered in the routed profile"
            provider.initialize("s1", hermes_home=str(profile), agent_identity="research",
                                platform="discord", gateway_session_key=f"agent:main:discord:thread:{thread}")
            try:
                keys[thread] = provider._identity.conversation
                assert provider._identity.gateway_conversation is True
            finally:
                provider.shutdown()
    assert keys["THREAD5"] != keys["THREAD6"]
    assert "THREAD5" in keys["THREAD5"] and "THREAD6" in keys["THREAD6"]


def test_disabled_local_memory_hides_tool_and_dispatch_refuses(profile_env):
    home, _, _ = profile_env
    plugin = home / "plugins" / "local_memory_fixture"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(PROVIDER)
    (home / "config.yaml").write_text("memory:\n  provider: local_memory_fixture\n  memory_enabled: false\n  user_profile_enabled: false\nagent:\n  environment_probe: false\ncheckpoints:\n  enabled: false\n")
    memories = home / "memories"
    memories.mkdir()
    files = [memories / "MEMORY.md", memories / "USER.md"]
    originals = [b"memory sentinel\n", b"user sentinel\n"]
    for path, data in zip(files, originals): path.write_bytes(data)
    from run_agent import AIAgent
    agent = AIAgent(model="fixture-model", provider="custom", api_key="fixture-only", base_url="http://127.0.0.1:1/v1", platform="discord", enabled_toolsets=["memory"], quiet_mode=True, skip_context_files=True)
    try:
        names = {tool["function"]["name"] for tool in agent.tools}
        assert "memory" not in names and "fixture_recall" in names
        assert agent._memory_store is None and "memory" not in agent.valid_tool_names
        agent.valid_tool_names.add("memory")
        from agent.agent_runtime_helpers import invoke_tool
        from agent.tool_executor import execute_tool_calls_concurrent, execute_tool_calls_segmented, execute_tool_calls_sequential
        routes = [("invoke", invoke_tool)]
        for name, executor in (("sequential", execute_tool_calls_sequential), ("concurrent", execute_tool_calls_concurrent), ("segmented", execute_tool_calls_segmented)):
            routes.append((name, executor))
        for route, executor in routes:
            for target in ("memory", "user"):
                args = {"action": "add", "target": target, "content": "forged"}
                if route == "invoke": result = json.loads(executor(agent, "memory", args, "fixture-task"))
                else:
                    call = SimpleNamespace(id="call", function=SimpleNamespace(name="memory", arguments=json.dumps(args)))
                    messages = []
                    executor(agent, SimpleNamespace(tool_calls=[call]), messages, "fixture-task")
                    result = json.loads(messages[0]["content"].split("\n\n", 1)[0])
                assert "error" in result
                assert [p.read_bytes() for p in files] == originals
        # Provider tools still dispatch through the same routes while the legacy tool is gone.
        provider = agent._memory_manager.get_provider("local_memory_fixture")
        for route, executor in routes:
            seen = len(provider.calls)
            args = {"query": "actual provider payload"}
            if route == "invoke": result = json.loads(executor(agent, "fixture_recall", args, "fixture-task"))
            else:
                call = SimpleNamespace(id="call", function=SimpleNamespace(name="fixture_recall", arguments=json.dumps(args)))
                messages = []
                executor(agent, SimpleNamespace(tool_calls=[call]), messages, "fixture-task")
                result = json.loads(messages[0]["content"].split("\n\n", 1)[0])
            assert result == {"recalled": "actual provider payload", "session": agent.session_id}
            assert len(provider.calls) == seen + 1
    finally:
        agent._memory_manager.shutdown_all()


def test_memory_context_wrapper_marks_recall_as_background():
    from agent.memory_manager import build_memory_context_block, sanitize_context
    wrapped = build_memory_context_block("fact")
    # Recall is replayed with every later request; it must not read as this turn's work.
    assert "Treat as background reference from past and parallel conversations" in wrapped
    assert "are not your open work" in wrapped
    assert "Your current task comes only from this conversation" in wrapped
    assert "authoritative reference data" not in wrapped
    assert "should inform all responses" not in wrapped
    assert "informational background data" not in wrapped
    # Every wrapper this host ever emitted is stripped when a provider echoes it back.
    upstream = ("[System note: The following is recalled memory context, NOT new user input. Treat as "
                "authoritative reference data \u2014 this is the agent's persistent memory and should inform all responses.]")
    for note in (upstream, wrapped.split("\n")[1]):
        assert sanitize_context(note + "\n\nfact").strip() == "fact"
    old = "[System note: The following is recalled memory context, NOT new user input. Treat as informational background data.]"
    assert "informational background data" not in sanitize_context(old)
    # A provider that returns the historical fork wrapper is stripped and rewrapped exactly once.
    rewrapped = build_memory_context_block(old + "\n\nfact")
    assert rewrapped.count("[System note:") == 1
    assert rewrapped.count("<memory-context>") == 1
    assert "informational background data" not in rewrapped
