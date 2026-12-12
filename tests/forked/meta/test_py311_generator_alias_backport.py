# FORK-FILE py311-generator-alias-backport
"""Backport upstream PR 135362: the scripted prelude module imports on Python 3.11."""
import importlib
import typing


def test_scripted_prelude_imports_with_a_complete_generator_alias():
    module = importlib.import_module("agent.turn_scripted_prelude")
    assert typing.get_origin(module.Prelude) is not None
    assert len(typing.get_args(module.Prelude)) == 3
