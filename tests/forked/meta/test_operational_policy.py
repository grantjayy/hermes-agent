# FORK-FILE operational-policy
"""Safe native consent decisions; this never executes the proposed operation."""

from pathlib import Path

import pytest


def test_example_reaches_manual_consent_and_browser_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from browser.session_cloud import allow_private_urls, reset_caches, use_real_profile
    from hermes_constants import get_hermes_home
    from approval.gate import check_all_command_guards

    example = (
        Path(__file__).resolve().parents[3] / "docs/private-fork/native-config.yaml"
    )
    (get_hermes_home() / "config.yaml").write_bytes(example.read_bytes())
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    answers = iter(("deny", "once", "deny"))
    prompts: list[str] = []

    def human(command: str, description: str, **kwargs: object) -> str:
        prompts.append(description)
        return next(answers)

    decisions = [
        check_all_command_guards(
            "rm -r ./disposable-fixture", "local", approval_callback=human
        )
        for _ in range(3)
    ]
    assert [item["approved"] for item in decisions] == [False, True, False]
    assert len(prompts) == 3  # once never silently authorizes the next operation
    reset_caches()
    assert use_real_profile() is False
    assert allow_private_urls() is False
    # Control: the same readers follow the file, so the False answers above come from the example.
    config = get_hermes_home() / "config.yaml"
    config.write_text(
        config.read_text()
        .replace("use_real_profile: false", "use_real_profile: true")
        .replace("allow_private_urls: false", "allow_private_urls: true")
    )
    reset_caches()
    assert use_real_profile() is True
    assert allow_private_urls() is True


def test_disabled_automatic_maintenance_reads_example() -> None:
    from hermes_constants import get_hermes_home
    from agent.background_review import load_background_review_settings
    from agent.curator import should_run_now
    from run_agent import AIAgent

    example = (
        Path(__file__).resolve().parents[3] / "docs/private-fork/native-config.yaml"
    )
    home = get_hermes_home()
    (home / "config.yaml").write_bytes(example.read_bytes())
    assert load_background_review_settings()[0] is False
    from agent.turn_finalizer import finalize_turn

    agent = AIAgent(
        model="fixture-model",
        provider="custom",
        api_key="fixture-not-a-secret",
        base_url="https://fixture.invalid/v1",
        enabled_toolsets=[],
        disabled_toolsets=[],
        skip_memory=True,
        skip_context_files=True,
        quiet_mode=True,
    )
    try:
        result = finalize_turn(
            agent,
            final_response="Fixture completed.",
            api_call_count=1,
            interrupted=False,
            failed=False,
            messages=[
                {"role": "user", "content": "Fixture review candidate"},
                {"role": "assistant", "content": "Fixture completed."},
            ],
            conversation_history=[],
            effective_task_id="fixture",
            turn_id="fixture-turn",
            user_message="Fixture review candidate",
            original_user_message="Fixture review candidate",
            _should_review_memory=True,
            _turn_exit_reason="text_response(stop)",
        )
        assert result["final_response"] == "Fixture completed."
        assert not result.get("cleanup_errors")
        assert getattr(agent, "_background_review_run", None) is None
    finally:
        agent.close()
    assert should_run_now() is False
    assert not (home / "skills/.curator_state").exists()
