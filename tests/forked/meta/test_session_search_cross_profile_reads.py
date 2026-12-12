# FORK-FILE session-search-cross-profile-reads
"""`session_search.cross_profile_reads: true` lets one routed profile read other profiles.

Under a multiplexed gateway only the default profile may name another profile (#87779). The
setting in a secondary profile's own config.yaml opts that one profile in. Every other profile
in the same process stays confined, and any value other than the boolean true keeps the guard.
"""

import json
from pathlib import Path

import pytest

from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search

OWNER = "owner secret marker"
ZED = "zed own marker"


def _seed(home: Path, sid: str, text: str, config_yaml: str = "{}\n") -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(config_yaml, encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, sid, "discord")
        seed_messages(db, sid, {"role": "user", "content": text})


def _hosts(tmp_path, monkeypatch, eva_config: str) -> tuple[Path, Path, Path]:
    root = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))  # the multiplexer's launch home
    eva = root / "profiles" / "eva"
    zed = root / "profiles" / "zed"
    _seed(root, "s_owner", OWNER)
    _seed(eva, "s_eva", "eva own marker", eva_config)
    _seed(zed, "s_zed", ZED)
    from agent import secret_scope
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    return root, eva, zed


def _as(home: Path, **kwargs) -> dict:
    token = set_hermes_home_override(home)
    try:
        return json.loads(session_search(**kwargs))
    finally:
        reset_hermes_home_override(token)


def test_default_is_off():
    assert DEFAULT_CONFIG["session_search"] == {"cross_profile_reads": False}


def test_opted_in_profile_reads_other_profiles(tmp_path, monkeypatch):
    _root, eva, _zed = _hosts(tmp_path, monkeypatch, "session_search:\n  cross_profile_reads: true\n")
    for kwargs in ({"session_id": "s_owner", "profile": "default"}, {"session_id": "default/s_owner"}):
        result = _as(eva, **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert result["messages"][0]["content"] == OWNER
    found = _as(eva, query="secret", profile="default")
    assert found["success"] is True and OWNER in json.dumps(found), found
    sibling = _as(eva, session_id="s_zed", profile="zed")
    assert sibling["success"] is True and sibling["messages"][0]["content"] == ZED
    # A bare-id miss again points at the sanctioned profile= form.
    miss = _as(eva, session_id="s_owner")
    assert miss["success"] is False and "profile=" in miss["error"]


def test_other_profiles_in_the_same_process_stay_confined(tmp_path, monkeypatch):
    _root, eva, zed = _hosts(tmp_path, monkeypatch, "session_search:\n  cross_profile_reads: true\n")
    assert _as(eva, session_id="s_owner", profile="default")["success"] is True
    for kwargs in ({"session_id": "s_owner", "profile": "default"}, {"session_id": "default/s_owner"},
                   {"query": "secret", "profile": "default"}, {"session_id": "s_eva", "profile": "eva"}):
        result = _as(zed, **kwargs)
        assert result["success"] is False, (kwargs, result)
        assert OWNER not in json.dumps(result) and "default profile" in result["error"]


@pytest.mark.parametrize("eva_config", [
    "{}\n",
    "session_search:\n  cross_profile_reads: false\n",
    "session_search:\n  cross_profile_reads: 'true'\n",
    "session_search:\n  cross_profile_reads: 1\n",
    "session_search: true\n",
])
def test_anything_but_boolean_true_keeps_the_guard(tmp_path, monkeypatch, eva_config):
    _root, eva, _zed = _hosts(tmp_path, monkeypatch, eva_config)
    result = _as(eva, session_id="s_owner", profile="default")
    assert result["success"] is False, result
    assert OWNER not in json.dumps(result) and "default profile" in result["error"]


def test_a_host_wide_managed_value_never_opts_a_profile_in(tmp_path, monkeypatch):
    _root, eva, zed = _hosts(tmp_path, monkeypatch, "session_search:\n  cross_profile_reads: true\n")
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("session_search:\n  cross_profile_reads: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    from hermes_cli.managed_scope import invalidate_managed_cache
    invalidate_managed_cache()
    try:
        result = _as(zed, session_id="s_owner", profile="default")
        assert result["success"] is False and OWNER not in json.dumps(result), result
        assert _as(eva, session_id="s_owner", profile="default")["success"] is True
    finally:
        monkeypatch.delenv("HERMES_MANAGED_DIR")
        invalidate_managed_cache()


def test_an_unreadable_config_after_an_opt_in_revokes_it(tmp_path, monkeypatch):
    _root, eva, _zed = _hosts(tmp_path, monkeypatch, "session_search:\n  cross_profile_reads: true\n")
    assert _as(eva, session_id="s_owner", profile="default")["success"] is True
    # The operator turns it off but saves a YAML error elsewhere in the file.
    (eva / "config.yaml").write_text(
        "session_search:\n  cross_profile_reads: false\nbroken: [unclosed\n", encoding="utf-8")
    result = _as(eva, session_id="s_owner", profile="default")
    assert result["success"] is False and OWNER not in json.dumps(result), result
