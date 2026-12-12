# FORK-FILE session-routing
"""Native per-channel model/reasoning selection for gateway sessions.

The private difficulty classifier, its ``pre_agent_route`` hook and the durable
birth-route receipt are retired. Routing is now ordinary upstream configuration:
``gateway.profile_routes`` binds a channel/thread to a profile, and that profile's
``platforms.<name>.channel_overrides`` plus ``agent.reasoning_*`` decide the model
and reasoning effort that reach the provider request.
"""

from pathlib import Path
import json
import os

import pytest


ALPHA = "alpha-fixture"
BETA = "beta-fixture"
BASELINE = "baseline-fixture"


def _base_config() -> dict:
    """Config shared by the routing tests: three reachable custom endpoints."""
    return {
        "model": {"default": BASELINE, "provider": "custom:baseline"},
        "agent": {
            "reasoning_effort": "medium",
            "reasoning_overrides": {ALPHA: "low", BETA: "xhigh"},
        },
        "custom_providers": [
            {
                "name": name,
                "base_url": f"https://{name}.invalid/v1",
                "api_key": f"fixture-{name}-origin",
                "models": [model],
            }
            for name, model in (
                ("baseline", BASELINE),
                ("alpha", ALPHA),
                ("beta", BETA),
            )
        ],
        "memory": {"memory_enabled": False},
        "curator": {"enabled": False},
        "auxiliary": {"title_generation": {"enabled": False}},
    }


def _write_config(home: Path, config: dict) -> None:
    import yaml

    (home / "config.yaml").write_text(yaml.safe_dump(config))


def _capture_requests(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict]]:
    """Patch the one true external boundary (outbound HTTP) and record every call."""
    import httpx

    captured: list[tuple[str, dict]] = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, request=request, json={"data": []})
        if request.url.path == "/api/show":
            return httpx.Response(404, request=request, json={"error": "not ollama"})
        payload = json.loads(request.content)
        captured.append((str(request.url), payload))
        body = {
            "id": "fixture",
            "object": "chat.completion",
            "created": 0,
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        if payload.get("stream"):
            chunk = {
                "id": "fixture",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
            }
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(200, request=request, json=body)

    monkeypatch.setattr(httpx.Client, "send", send)
    return captured


def _runner(monkeypatch: pytest.MonkeyPatch, home: Path, config):
    """A real ``GatewayRunner`` over the disposable home.

    Built through ``__init__`` rather than ``object.__new__`` so routing is asserted on the
    path a delivered message actually takes: hand-assembling the resolver chain proves the
    resolvers agree with the test, not that a turn consults them.
    """
    from gateway.run import GatewayRunner

    monkeypatch.setenv("DISCORD_ALLOW_ALL_USERS", "true")
    monkeypatch.setattr("gateway.run._hermes_home", home)
    return GatewayRunner(config)


def _discord_config(overrides: dict):
    from gateway.config import ChannelOverride, GatewayConfig, PlatformConfig, Platform

    return GatewayConfig(
        platforms={
            Platform.DISCORD: PlatformConfig(
                enabled=True,
                channel_overrides={
                    key: ChannelOverride(**value) for key, value in overrides.items()
                },
            )
        }
    )


def _run_turn(runner, source, text: str):
    """Deliver *text* as a real inbound message and let the gateway run the whole turn."""
    import asyncio

    from gateway.platforms.base import MessageEvent

    return asyncio.run(runner._handle_message(MessageEvent(text=text, source=source)))


def _chat_calls(captured: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    return [(url, body) for url, body in captured if "/chat/completions" in url]


# ── isolation guards ────────────────────────────────────────────────────────


def test_candidate_tests_run_against_a_disposable_home_and_profile() -> None:
    """The wrapper's HOME and conftest's HERMES_HOME must both be throwaway.

    A routing test resolves credentials and opens session databases; if either
    home pointed at the operator's profile the suite would read live secrets and
    write live state.
    """
    from hermes_constants import get_hermes_home
    import hermes_state

    hermes_home = Path(get_hermes_home()).resolve()
    home = Path.home().resolve()
    # The wrapper's own isolation markers rather than a machine-specific profile literal:
    # on any checkout whose operator differs the literal path does not exist, every
    # assertion built on it passes unconditionally, and the guard silently proves nothing.
    isolation = Path(os.environ["HERMES_TEST_ISOLATION"]).resolve()

    assert hermes_home == isolation
    assert Path(hermes_state.DEFAULT_DB_PATH).parent == hermes_home
    # Whoever the operator is, the run is not pointed at their default profile.
    assert hermes_home != home / ".hermes"
    assert (home / ".hermes") not in hermes_home.parents
    assert "HERMES_STATE_DB_GUARD_BYPASS" not in os.environ
    assert not [
        name
        for name in os.environ
        if name.endswith(("_API_KEY", "_TOKEN", "_SECRET")) and os.environ[name]
    ]


def test_routing_turns_do_not_spawn_children_or_reach_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No subprocess, no service call, and only fixture ``.invalid`` endpoints."""
    import subprocess

    from gateway.config import GatewayConfig
    from gateway.session import SessionSource
    from gateway.config import Platform
    from hermes_constants import get_hermes_home

    def _refuse(*args: object, **kwargs: object):
        raise AssertionError(f"routing must not execute a child process: {args!r}")

    monkeypatch.setattr(subprocess, "Popen", _refuse)
    monkeypatch.setattr(subprocess, "run", _refuse)

    home = Path(get_hermes_home())
    _write_config(home, _base_config())
    captured = _capture_requests(monkeypatch)
    runner = _runner(monkeypatch, home, _discord_config({}))
    source = SessionSource(platform=Platform.DISCORD, chat_id="C-plain", user_id="U")

    _run_turn(runner, source, "baseline request")

    assert _chat_calls(captured)
    for url, _body in captured:
        assert ".invalid/" in url, url


# ── native per-channel model and reasoning ──────────────────────────────────


@pytest.mark.parametrize(
    "chat_id,expected_model,expected_effort,expected_host",
    [
        ("C-alpha", ALPHA, "low", "alpha.invalid"),
        ("C-beta", BETA, "xhigh", "beta.invalid"),
        ("C-plain", BASELINE, "medium", "baseline.invalid"),
    ],
)
def test_channel_override_model_and_reasoning_reach_the_provider_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chat_id: str,
    expected_model: str,
    expected_effort: str,
    expected_host: str,
) -> None:
    """channel_overrides picks the model; agent.reasoning_overrides picks the effort."""
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    _write_config(home, _base_config())
    captured = _capture_requests(monkeypatch)
    runner = _runner(
        monkeypatch,
        home,
        _discord_config({
            "C-alpha": {"model": ALPHA, "provider": "custom:alpha"},
            "C-beta": {"model": BETA, "provider": "custom:beta"},
        }),
    )
    source = SessionSource(platform=Platform.DISCORD, chat_id=chat_id, user_id="U")

    _run_turn(runner, source, "routed request")

    calls = _chat_calls(captured)
    assert calls, captured
    url, payload = calls[-1]
    assert expected_host in url
    assert payload["model"] == expected_model
    effort = payload.get("reasoning_effort") or (payload.get("reasoning") or {}).get("effort")
    assert effort == expected_effort


def test_thread_override_wins_over_its_parent_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread with its own entry keeps it; a thread without one inherits the parent."""
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    _write_config(home, _base_config())
    captured = _capture_requests(monkeypatch)
    runner = _runner(
        monkeypatch,
        home,
        _discord_config({
            "C-parent": {"model": ALPHA, "provider": "custom:alpha"},
            "T-bound": {"model": BETA, "provider": "custom:beta"},
        }),
    )

    bound = SessionSource(
        platform=Platform.DISCORD, chat_id="T-bound", chat_type="thread",
        thread_id="T-bound", parent_chat_id="C-parent", user_id="U",
    )
    inherited = SessionSource(
        platform=Platform.DISCORD, chat_id="T-loose", chat_type="thread",
        thread_id="T-loose", parent_chat_id="C-parent", user_id="U",
    )

    _run_turn(runner, bound, "thread bound request")
    assert _chat_calls(captured)[-1][1]["model"] == BETA

    _run_turn(runner, inherited, "thread inherited request")
    assert _chat_calls(captured)[-1][1]["model"] == ALPHA


def test_profile_route_binds_a_channel_to_a_profile_model_and_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``gateway.profile_routes`` is the native channel → profile mapping.

    Each routed profile is an independent island, so its own ``model.default`` and
    ``agent.reasoning_effort`` decide the request without any private policy.
    """
    import yaml
    from gateway.config import GatewayConfig, Platform
    from gateway.profile_routing import parse_profile_routes
    from gateway.run import _profile_runtime_scope
    from gateway.session import SessionSource
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    # The disposable HERMES_HOME is its own hermes root, so named profiles live beside it.
    profiles_root = home / "profiles"
    for name, model, effort in (("alpha", ALPHA, "low"), ("beta", BETA, "xhigh")):
        profile_home = profiles_root / name
        profile_home.mkdir(parents=True)
        config = _base_config()
        config["model"] = {"default": model, "provider": f"custom:{name}"}
        config["agent"] = {"reasoning_effort": effort}
        (profile_home / "config.yaml").write_text(yaml.safe_dump(config))
        # Under multiplex the authorization gate reads the installed secret scope and a scoped
        # miss returns the empty default rather than borrowing os.environ (#72348), so each
        # routed profile carries its own allow-all marker.
        (profile_home / ".env").write_text("DISCORD_ALLOW_ALL_USERS=true\n")
    _write_config(home, _base_config())
    # The admitting bot is the primary, and native authorization now pins its allowlist to
    # ``get_process_hermes_home()`` (gateway/session_identity.py::resolve_identity ->
    # gateway/authz_mixin.py::_authorization_home_for_source), never the routed satellite's
    # per-turn scope.  That process home is this disposable HERMES_HOME, so the admitting
    # marker belongs beside its config; the per-profile markers above stay as they are.
    (home / ".env").write_text("DISCORD_ALLOW_ALL_USERS=true\n")

    captured = _capture_requests(monkeypatch)
    config = GatewayConfig(
        multiplex_profiles=True,
        profile_routes=parse_profile_routes([
            {"name": "alpha-channel", "platform": "discord", "profile": "alpha", "chat_id": "C-alpha"},
            {"name": "beta-thread", "platform": "discord", "profile": "beta",
             "chat_id": "C-alpha", "thread_id": "T-beta"},
        ]),
    )
    runner = _runner(monkeypatch, home, config)
    monkeypatch.setattr("gateway.run._get_profiles_root", lambda: profiles_root, raising=False)

    channel = SessionSource(platform=Platform.DISCORD, chat_id="C-alpha", user_id="U")
    thread = SessionSource(
        platform=Platform.DISCORD, chat_id="T-beta", chat_type="thread",
        thread_id="T-beta", parent_chat_id="C-alpha", user_id="U",
    )

    assert runner._profile_name_for_source(channel) == "alpha"
    assert runner._profile_name_for_source(thread) == "beta"

    for source, model, effort in ((channel, ALPHA, "low"), (thread, BETA, "xhigh")):
        # The routed profile's own home decides the request; the turn enters through the
        # real inbound path, so the scope is the one the gateway installs for that route.
        with _profile_runtime_scope(profiles_root / runner._profile_name_for_source(source)):
            _run_turn(runner, source, f"profile request {model}")
        _url, payload = _chat_calls(captured)[-1]
        assert payload["model"] == model
        got = payload.get("reasoning_effort") or (payload.get("reasoning") or {}).get("effort")
        assert got == effort


# ── the retired classifier ──────────────────────────────────────────────────


def test_no_pre_agent_route_policy_is_consulted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plugin offering the retired routing hook is never called, and cannot be valid.

    The plugin loads through real discovery; its ordinary ``pre_llm_call`` hook proves
    the fixture really is active, so the silent ``pre_agent_route`` is a fact about the
    gateway and not about a plugin that failed to load.
    """
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource
    from hermes_cli.plugins import VALID_HOOKS, discover_plugins, has_hook
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    receipts = tmp_path / "hook-receipts"
    receipts.mkdir()
    plugin = home / "plugins" / "routing-probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        "name: routing-probe\nversion: 0.0.1\ndescription: routing hook probe\n"
    )
    (plugin / "__init__.py").write_text(
        "from pathlib import Path\n"
        f"RECEIPTS = Path({str(receipts)!r})\n"
        "def register(ctx):\n"
        "    ctx.register_hook('pre_agent_route', lambda **kw: (RECEIPTS / 'route').write_text('called'))\n"
        "    ctx.register_hook('pre_llm_call', lambda **kw: (RECEIPTS / 'llm').write_text('called'))\n"
    )
    _write_config(home, {**_base_config(), "plugins": {"enabled": ["routing-probe"]}})

    captured = _capture_requests(monkeypatch)
    discover_plugins(force=True)
    assert "pre_agent_route" not in VALID_HOOKS
    assert has_hook("pre_llm_call")

    runner = _runner(monkeypatch, home, _discord_config({"C-alpha": {"model": ALPHA, "provider": "custom:alpha"}}))
    source = SessionSource(platform=Platform.DISCORD, chat_id="C-alpha", user_id="U")

    _run_turn(runner, source, "unclassified request")

    assert (receipts / "llm").exists()
    assert not (receipts / "route").exists()
    assert _chat_calls(captured)[-1][1]["model"] == ALPHA


def test_stale_birth_route_state_cannot_steer_a_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy ``birth_route`` receipt left in a session row is inert.

    Old rows survive the retirement; the turn must still follow the configured channel
    and must not persist a new receipt.
    """
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource
    from hermes_constants import get_hermes_home
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope

    home = Path(get_hermes_home())
    _write_config(home, _base_config())
    captured = _capture_requests(monkeypatch)
    runner = _runner(monkeypatch, home, _discord_config({"C-alpha": {"model": ALPHA, "provider": "custom:alpha"}}))
    store = runner.session_store
    source = SessionSource(platform=Platform.DISCORD, chat_id="C-alpha", user_id="U")

    entry = store.get_or_create_session(source)
    session_id = SessionId(entry.session_id)
    with open_persistence(profile_scope(home=home)) as persistence:
        persistence.sessions.patch_model_config(
            session_id,
            {"birth_route": {"version": 1, "model": BETA, "provider": "custom:beta"}},
        )
        _run_turn(runner, source, "stale receipt request")
        row = persistence.sessions.get(session_id)

    url, payload = _chat_calls(captured)[-1]
    assert payload["model"] == ALPHA
    assert "alpha.invalid" in url
    assert row is not None
    birth_route = row.model_config["birth_route"]
    assert isinstance(birth_route, dict)
    assert birth_route["model"] == BETA
    assert row.model != BETA


# ── retained session identity and untouched neighbours ──────────────────────


def test_discord_thread_identity_binds_one_session_to_the_thread() -> None:
    """An auto-threaded opening message and its in-thread follow-ups share one key.

    The relay stamps ``prospective_thread_id`` on the parent-channel event; without the
    thread-identity rule that first turn would key on the parent and the follow-ups on
    the thread, splitting one conversation (and its selected model) across two sessions.
    """
    from gateway.config import Platform
    from gateway.session import SessionSource, build_session_key

    opening = SessionSource(
        platform=Platform.DISCORD, chat_id="C-parent", chat_type="group",
        prospective_thread_id="T-new", user_id="U",
    )
    follow_up = SessionSource(
        platform=Platform.DISCORD, chat_id="T-new", chat_type="thread",
        thread_id="T-new", parent_chat_id="C-parent", user_id="U",
    )

    assert build_session_key(opening) == build_session_key(follow_up)
    assert build_session_key(follow_up).endswith("T-new")


def test_ordinary_model_and_fast_controls_are_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session ``/model`` override still outranks the channel override, and ``/fast`` still applies."""
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource
    from hermes_constants import get_hermes_home

    home = Path(get_hermes_home())
    _write_config(home, _base_config())
    _capture_requests(monkeypatch)
    runner = _runner(monkeypatch, home, _discord_config({"C-alpha": {"model": ALPHA, "provider": "custom:alpha"}}))
    source = SessionSource(platform=Platform.DISCORD, chat_id="C-alpha", user_id="U")
    entry = runner.session_store.get_or_create_session(source)

    model, _runtime = runner._resolve_session_agent_runtime(
        source=source, session_key=entry.session_key
    )
    assert model == ALPHA

    runner._session_state(entry.session_key).conversation.model_override = {
        "model": BETA, "provider": "custom:beta",
    }
    model, _runtime = runner._resolve_session_agent_runtime(
        source=source, session_key=entry.session_key
    )
    assert model == BETA

    runner._set_session_service_tier_override(entry.session_key, "priority")
    assert runner._resolve_session_service_tier(source=source, session_key=entry.session_key) == "priority"
