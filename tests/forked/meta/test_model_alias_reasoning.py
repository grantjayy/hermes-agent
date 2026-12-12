# FORK-FILE model-alias-reasoning
"""Protect carried upstream alias reasoning metadata."""
from hermes_cli.model_switch import _load_direct_aliases


def test_alias_reasoning_preserves_disabled_value(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "model_aliases": {"chosen": {"model": "example", "reasoning_effort": False}}})
    assert _load_direct_aliases()["chosen"].reasoning_effort is False
