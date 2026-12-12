# FORK-FILE redact-phones-toggle
"""`security.redact_phones: false` unmasks E.164 phone numbers and nothing else."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PHONE = "+16235551234"
MASKED_PHONE = "+162****1234"
API_KEY = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
BEARER = "Authorization: Bearer " + "Zx9Yw8Vu7Ts6Rq5Po4Nm3Lk2Ji1Hg0"
SAMPLE = f"Lead phone {PHONE}, OPENAI key {API_KEY}\n{BEARER}"

# A fresh interpreter per case: the bridge runs at hermes_cli.main import and
# agent.redact snapshots the flag at its own import, exactly as the gateway does.
_PROBE = (
    "import json, sys\n"
    "import hermes_cli.main\n"
    "from agent.redact import redact_sensitive_text\n"
    "from hermes_cli.config import load_config\n"
    "print(json.dumps({\n"
    "    'plain': redact_sensitive_text(sys.argv[1]),\n"
    "    'forced': redact_sensitive_text(sys.argv[1], force=True),\n"
    "    'loaded': load_config()['security']['redact_phones'],\n"
    "}))\n"
)


def _probe(home: Path, config_yaml: str) -> dict[str, object]:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(config_yaml, encoding="utf-8")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"HERMES_REDACT_PHONES", "HERMES_REDACT_SECRETS"}
    }
    env["HERMES_HOME"] = str(home)
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, SAMPLE],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def _assert_secrets_masked(text: object) -> None:
    assert isinstance(text, str)
    assert API_KEY not in text
    assert "Zx9Yw8Vu7Ts6Rq5Po4Nm3Lk2Ji1Hg0" not in text


@pytest.mark.parametrize("config_yaml", ["{}\n", "security:\n  redact_phones: true\n"])
def test_phone_numbers_are_masked_by_default(tmp_path: Path, config_yaml: str) -> None:
    result = _probe(tmp_path / "home", config_yaml)
    assert result["loaded"] is True
    for key in ("plain", "forced"):
        text = result[key]
        assert isinstance(text, str)
        assert PHONE not in text
        assert MASKED_PHONE in text
        _assert_secrets_masked(text)


@pytest.mark.parametrize("redact_secrets", [True, False])
def test_redact_phones_false_keeps_phone_numbers_and_still_masks_keys(
    tmp_path: Path, redact_secrets: bool
) -> None:
    config_yaml = (
        "security:\n"
        "  redact_phones: false\n"
        f"  redact_secrets: {str(redact_secrets).lower()}\n"
    )
    result = _probe(tmp_path / "home", config_yaml)
    assert result["loaded"] is False
    forced = result["forced"]
    assert isinstance(forced, str)
    assert PHONE in forced
    _assert_secrets_masked(forced)
    if redact_secrets:
        plain = result["plain"]
        assert isinstance(plain, str)
        assert PHONE in plain
        _assert_secrets_masked(plain)
