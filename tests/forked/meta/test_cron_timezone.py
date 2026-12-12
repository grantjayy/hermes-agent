# FORK-FILE cron-timezone
"""Profile configuration owns both the native clock and persisted cron schedule."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest


def test_profile_clock_and_cron_storage_are_scoped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hermes_time
    from cron.jobs import create_job, load_jobs, use_cron_store
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    hermes_time.reset_cache()
    try:
        for name in ("UTC", "Asia/Tokyo", "America/New_York", "UTC"):
            home = tmp_path / name.replace("/", "-")
            home.mkdir(exist_ok=True)
            (home / "config.yaml").write_text(f"timezone: {name}\n", encoding="utf-8")
            token = set_hermes_home_override(str(home))
            try:
                assert hermes_time.get_timezone() == ZoneInfo(name)
                assert hermes_time.now().tzinfo == ZoneInfo(name)
                with use_cron_store(home):
                    create_job(
                        name="daily", prompt="Isolated fixture", schedule="0 14 * * *"
                    )
                    persisted = load_jobs()[-1]
                stamp = datetime.fromisoformat(persisted["next_run_at"])
                assert (stamp.hour, stamp.minute) == (14, 0)
                assert stamp.utcoffset() == stamp.astimezone(ZoneInfo(name)).utcoffset()
                assert (home / "cron/jobs.json").is_file()
            finally:
                reset_hermes_home_override(token)
    finally:
        hermes_time.reset_cache()
