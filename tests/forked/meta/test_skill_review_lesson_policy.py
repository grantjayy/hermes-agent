# FORK-FILE skill-review-lesson-policy
"""Background skill review writes a lesson only when the run taught something new.

The upstream review prompts tell the reviewer to update at least one skill per session
("Be ACTIVE"), so reviews append incident text after most sessions and the most-loaded skills
grow to the 100,000-character cap. These checks fail on the upstream prompt text.
"""

from agent import background_review as review

PROMPTS = {
    "skill": review._SKILL_REVIEW_PROMPT,
    "combined": review._COMBINED_REVIEW_PROMPT,
}


def test_no_review_prompt_demands_an_update_every_session():
    for name, prompt in PROMPTS.items():
        assert "Be ACTIVE" not in prompt, name
        assert "missed learning opportunity" not in prompt, name
        assert "should NOT be the default" not in prompt, name
        assert "only when the session taught something that changes how the next run goes" in prompt, name
        assert "without a correction, a deviation, or a new technique" in prompt, name


def test_a_run_that_followed_its_skills_saves_nothing():
    prompt = review._SKILL_REVIEW_PROMPT
    assert prompt.rstrip().endswith("say 'Nothing to save.' and stop. Otherwise, act.")
    assert "If the session ran as its skills describe" in prompt


def test_the_lesson_block_says_where_a_lesson_goes_and_never_saves_a_step_log():
    block = review._LESSON_LAYER_BLOCK
    assert "Where a lesson goes. SKILL.md holds the rules that apply to every run of the task" in block
    assert "references/<topic>.md" in block
    assert "A run that followed its skill and went as expected writes nothing." in block
    assert "Never write a log of the steps a run took" in block
    assert "would the next run do something differently because of this text?" in block
    for prompt in PROMPTS.values():
        assert block in prompt
