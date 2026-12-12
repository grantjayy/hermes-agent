# FORK-FILE model-shortcut
"""`!m <alias> <prompt>` through native plugin discovery, the real inbound hook, the native alias
switch pipeline, the real session store, native restart rehydration and the turn's real runtime
resolution. No network: the alias provider is a named custom endpoint resolved by real code; only
the default and channel (openrouter) providers are faked."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, SessionStore

PLUGIN = "hermes-model-shortcut"
CONFIG = {
    "plugins": {"enabled": [PLUGIN]},
    "model": {"default": "default-model", "provider": "custom", "base_url": "https://default.invalid/v1",
              "api_key": "k-default"},
    "custom_providers": [{"name": "pool", "base_url": "https://pool.invalid/v1", "api_key": "k-pool"}],
    "model_aliases": {
        "alpha": {"model": "alpha-model", "provider": "custom:pool", "reasoning_effort": "high"},
        "ownkey": {"model": "own-model", "provider": "custom", "base_url": "https://own.invalid/v1",
                   "api_key": "k-own"},
    },
}
AUTHORIZED, CHAT_ONLY = "100000000000000001", "42"
CHANNEL = "chan-with-provider-override"


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from gateway.run import GatewayRunner
    from hermes_cli import config as config_mod
    from hermes_cli import plugins as plugins_mod
    import hermes_state

    root = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"]).resolve()
    home = tmp_path / "hermes"
    target = home / "plugins" / PLUGIN
    target.mkdir(parents=True)
    for name in ("__init__.py", "plugin.yaml", "requirements.txt", "README.md"):
        shutil.copyfile(root / PLUGIN / name, target / name)
    (home / "config.yaml").write_text(json.dumps(CONFIG))  # JSON is valid YAML; PyYAML is gone
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", f"{AUTHORIZED},{CHAT_ONLY}")
    monkeypatch.setenv("SLACK_ALLOWED_USERS", AUTHORIZED)
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    monkeypatch.setattr(hermes_state, "SessionDB", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no db")))
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins(force=True)

    def make_runner(store: SessionStore, extra: dict | None = None):
        runner = object.__new__(GatewayRunner)
        platform = PlatformConfig(enabled=True, extra=extra or {},
                                  channel_overrides={CHANNEL: ChannelOverride(provider="openrouter")})
        runner.config = GatewayConfig(platforms={Platform.DISCORD: platform})
        runner.session_store = store
        runner.pairing_store = SimpleNamespace(is_approved=lambda *a, **k: False)
        adapter = SimpleNamespace(send=AsyncMock())
        runner.adapters = {Platform.DISCORD: adapter}
        runner._delivery_adapter_for = lambda source: adapter
        runner._session_model_overrides = {}
        return runner, adapter

    def make_store() -> SessionStore:
        return SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())

    yield SimpleNamespace(make_runner=make_runner, make_store=make_store, home=home)
    plugins_mod._reset_plugin_managers_for_tests()


def test_gateway_internals_the_plugin_uses_still_exist():
    """Contract: if upstream renames one of these, !m stops working; this test says which."""
    from gateway.run import GatewayRunner
    from gateway.session_state import SessionState

    for name in ("_is_user_authorized_for_source", "_check_slash_access", "_normalize_source_for_session_key",
                 "_session_key_for_source", "_session_state",
                 "_delivery_adapter_for", "_thread_metadata_for_source"):
        assert callable(getattr(GatewayRunner, name, None)), name
    from hermes_cli.commands import resolve_command
    assert resolve_command("/reasoning").name == "reasoning" and resolve_command("model").name == "model"
    assert callable(getattr(SessionStore, "get_session_metadata", None))
    assert callable(getattr(GatewayRunner, "_hm_quick_commands", None))
    conversation = SessionState().conversation
    assert hasattr(conversation, "model_override") and hasattr(conversation, "reasoning_override")
    assert "auto_thread_created" in SessionSource.__dataclass_fields__
