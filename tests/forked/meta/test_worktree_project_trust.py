# FORK-FILE worktree-project-trust
"""A linked git worktree inherits its main checkout's project-skill trust, and only through git's own two-way link."""

import json
import subprocess
from pathlib import Path

import pytest


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, check=True, capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    main = tmp_path / "main"
    folder = main / ".agents" / "skills" / "repo-only"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: repo-only\ndescription: Repo guidance.\n---\nRepo sentinel\n", encoding="utf-8"
    )
    _git("init", "-q", cwd=main)
    _git("add", ".", cwd=main)
    _git("commit", "-q", "-m", "init", cwd=main)
    return main


def _trust(*roots: Path) -> None:
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        # JSON is valid YAML, and the test environment ships no PyYAML.
        json.dumps({"skills": {"trusted_project_dirs": [str(r) for r in roots]}}), encoding="utf-8"
    )


def _view(name: str) -> dict:
    from tools import skills_tool  # native registration
    from tools.registry import registry

    return json.loads(registry.dispatch("skill_view", {"name": name}))


def test_worktree_of_trusted_repo_loads_repo_skills(repo: Path, tmp_path: Path, monkeypatch) -> None:
    worktree = tmp_path / "wt"
    _git("worktree", "add", "-q", str(worktree), cwd=repo)
    _trust(repo)
    monkeypatch.chdir(worktree)

    from agent.skill_utils import get_project_skills_dirs

    assert get_project_skills_dirs() == [(worktree / ".agents" / "skills").resolve()]
    loaded = _view("repo-only")
    assert loaded["success"] and "Repo sentinel" in loaded["content"]
    assert Path(loaded["skill_dir"]).resolve().is_relative_to(worktree.resolve())


def test_worktree_of_untrusted_repo_stays_untrusted(repo: Path, tmp_path: Path, monkeypatch) -> None:
    worktree = tmp_path / "wt"
    _git("worktree", "add", "-q", str(worktree), cwd=repo)
    _trust(tmp_path / "elsewhere")
    monkeypatch.chdir(worktree)

    from agent.skill_utils import get_project_skills_dirs

    assert get_project_skills_dirs() == []
    assert not _view("repo-only")["success"]


def test_relative_links_are_followed(repo: Path, tmp_path: Path) -> None:
    worktree = tmp_path / "wt"
    _git("worktree", "add", "-q", str(worktree), cwd=repo)
    admin = repo / ".git" / "worktrees" / "wt"
    # The shape `git worktree add --relative-paths` writes.
    (worktree / ".git").write_text("gitdir: ../main/.git/worktrees/wt\n", encoding="utf-8")
    (admin / "gitdir").write_text("../../../../wt/.git\n", encoding="utf-8")
    _trust(repo)

    from agent.skill_utils import is_project_root_trusted

    assert is_project_root_trusted(worktree)


def test_forged_git_file_cannot_borrow_trust(repo: Path, tmp_path: Path) -> None:
    real = tmp_path / "wt"
    _git("worktree", "add", "-q", str(real), cwd=repo)
    _trust(repo)
    forged = tmp_path / "forged"
    forged.mkdir()

    from agent.skill_utils import is_project_root_trusted

    # Points at a real worktree admin folder whose back-link names another checkout.
    (forged / ".git").write_text(f"gitdir: {repo / '.git' / 'worktrees' / 'wt'}\n", encoding="utf-8")
    assert not is_project_root_trusted(forged)
    # Points at an admin folder that git never created.
    (forged / ".git").write_text(f"gitdir: {repo / '.git' / 'worktrees' / 'forged'}\n", encoding="utf-8")
    assert not is_project_root_trusted(forged)
    # A symlinked .git marker that aliases the real worktree's .git file.
    (forged / ".git").unlink()
    (forged / ".git").symlink_to(real / ".git")
    assert not is_project_root_trusted(forged)
    (forged / ".git").unlink()
    # Points straight at the trusted repo's git folder.
    (forged / ".git").write_text(f"gitdir: {repo / '.git'}\n", encoding="utf-8")
    assert not is_project_root_trusted(forged)
    assert is_project_root_trusted(real)
