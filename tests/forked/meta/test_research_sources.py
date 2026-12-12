# FORK-FILE research-sources
"""Synthetic provider fixtures through external plugin discovery and dispatch."""

import json
import os
from pathlib import Path

import pytest
import requests
import yaml

from hermes_cli.plugins import PluginManager
from tools.registry import registry

FILES = (
    "plugin.yaml",
    "__init__.py",
    "sources.py",
    "schemas.py",
    "requirements.txt",
    "README.md",
)
NAMES = {"youtube_search", "youtube_transcript", "reddit_search", "reddit_read"}


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    root = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"]).resolve()
    source = root / "hermes-research-sources"
    home = tmp_path / "profile"
    dest = home / "plugins/hermes-research-sources"
    dest.mkdir(parents=True)
    for name in FILES:
        path = source / name
        assert not path.is_symlink()
        if path.exists():
            assert path.resolve().is_relative_to(root)
            (dest / name).write_bytes(path.read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["hermes-research-sources"]}})
    )
    manager = PluginManager()
    manager.discover_and_load()
    assert all(
        registry.get_entry(name, scope=manager.scope_key) is not None for name in NAMES
    ), "Normal discovery must register all four research tools"
    yield manager
    manager.discover_and_load(force=True)


def test_emitted_model_definitions(plugin):
    assert registry.current_scope_key() == plugin.scope_key
    definitions = {
        d["function"]["name"]: d["function"] for d in registry.get_definitions(NAMES)
    }
    assert set(definitions) == NAMES
    contracts = {
        "youtube_search": (
            {"queries"},
            {
                "queries",
                "max_results_per_query",
                "order",
                "published_after",
                "published_before",
                "video_duration",
                "region_code",
            },
        ),
        "youtube_transcript": (
            {"url"},
            {"url", "language", "include_timestamps", "max_chars"},
        ),
        "reddit_search": (
            {"query"},
            {"query", "subreddit", "sort", "time_filter", "limit"},
        ),
        "reddit_read": ({"url_or_id"}, {"url_or_id"}),
    }
    for name, (required, properties) in contracts.items():
        params = definitions[name]["parameters"]
        assert set(params["required"]) == required
        assert set(params["properties"]) == properties
        assert params["type"] == "object" and params["additionalProperties"] is False
        assert definitions[name]["description"]
    search = definitions["youtube_search"]["parameters"]["properties"]
    assert set(search["order"]["enum"]) == {
        "relevance",
        "date",
        "rating",
        "viewCount",
        "title",
    }
    assert set(search["video_duration"]["enum"]) == {"short", "medium", "long"}
    reddit = definitions["reddit_search"]["parameters"]["properties"]
    assert set(reddit["sort"]["enum"]) == {"relevance", "hot", "top", "new", "comments"}
    assert set(reddit["time_filter"]["enum"]) == {
        "hour",
        "day",
        "week",
        "month",
        "year",
        "all",
    }
