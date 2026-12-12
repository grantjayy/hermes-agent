# FORK-FILE workspace-skills
"""Native project discovery and full loading, without migration."""

import json
from pathlib import Path

import pytest
import yaml


def test_trust_precedence_full_load_and_disabled_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hermes_constants import get_hermes_home
    from tools import skills_tool  # noqa: F401 -- native registration
    from tools.registry import registry

    home = get_hermes_home()
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    monkeypatch.chdir(project)
    body = (
        "Beginning\n"
        + "Detailed guidance.\n" * 6000
        + "Middle sentinel\nEnd sentinel\n"
    )

    def skill(root: Path, name: str, text: str) -> None:
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Local guidance.\n---\n{text}",
            encoding="utf-8",
        )

    skill(home / "skills", "shared", "Profile fallback")
    skill(project / ".agents/skills", "shared", body)
    skill(project / ".hermes/skills", "second", "Second supported root")

    def configure(trusted: bool, disabled: list[str]) -> None:
        (home / "config.yaml").write_text(
            yaml.safe_dump({
                "skills": {
                    "trusted_project_dirs": [str(project)] if trusted else [],
                    "disabled": disabled,
                }
            }),
            encoding="utf-8",
        )

    def view(name: str) -> dict:
        return json.loads(registry.dispatch("skill_view", {"name": name}))

    configure(False, [])
    assert "Profile fallback" in view("shared")["content"]
    assert not view("second")["success"]
    configure(True, [])
    listed = json.loads(registry.dispatch("skills_list", {}))["skills"]
    assert {"shared", "second"} <= {item["name"] for item in listed}
    loaded = view("shared")
    assert body in loaded["content"]
    assert Path(loaded["skill_dir"]) == project / ".agents/skills/shared"
    configure(True, ["shared"])
    assert not view("shared")["success"]
    assert "shared" not in {
        item["name"]
        for item in json.loads(registry.dispatch("skills_list", {}))["skills"]
    }
    assert view("second")["success"]
