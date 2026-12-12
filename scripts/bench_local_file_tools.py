# FORK-FILE local-file-speed
"""Measure registered local file-tool calls with per-call shell spawn counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _percentile_90(values: list[float]) -> float:
    return sorted(values)[max(0, int(len(values) * 0.9) - 1)]


def _fixture(root: Path) -> None:
    for index in range(100):
        path = root / "nested" / f"item-{index}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"local-benchmark-needle {index}\n", encoding="utf-8")
    (root / "large.txt").write_text(
        "noise\n" * 49_999 + "local-benchmark-needle\n", encoding="utf-8"
    )
    (root / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / "ignored").mkdir()
    (root / "ignored" / "ignored.py").write_text(
        "local-benchmark-needle\n", encoding="utf-8"
    )
    (root / ".hidden").mkdir()
    (root / ".hidden" / "hidden.py").write_text(
        "local-benchmark-needle\n", encoding="utf-8"
    )
    (root / "binary.bin").write_bytes(b"\0binary")
    (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")


def _measure(
    call: Callable[[], dict],
    validate: Callable[[dict], None],
    calls: int,
    count: list[int],
) -> dict[str, object]:
    values: list[float] = []
    spawns: list[int] = []
    cold_before = count[0]
    cold_started = time.perf_counter()
    validate(call())
    cold_ms = (time.perf_counter() - cold_started) * 1000
    cold_spawns = count[0] - cold_before
    for _ in range(calls):
        before = count[0]
        started = time.perf_counter()
        validate(call())
        values.append((time.perf_counter() - started) * 1000)
        spawns.append(count[0] - before)
    return {
        "cold_ms": cold_ms,
        "cold_spawns": cold_spawns,
        "warm_ms": values,
        "warm_spawns": spawns,
        "median_ms": statistics.median(values),
        "p90_ms": _percentile_90(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--warm-calls", type=int, default=100)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _fixture(root)
        from terminal_backends.environment_output import ProcessHandle
        from terminal_backends.local import LocalEnvironment
        from tools.builtin.files.tool import _get_file_ops, clear_file_ops_cache
        from tools.builtin.files.tracking import _read_tracker, _read_tracker_lock
        from tools.registry import registry
        from tools.terminal_tool import (
            _active_environments,
            clear_task_env_overrides,
            register_task_env_overrides,
        )

        class CountingLocalEnvironment(LocalEnvironment):
            def __init__(self, cwd: str):
                super().__init__(cwd=cwd)
                self.execute_count = 0

            def execute(
                self,
                command: str,
                cwd: str = "",
                *,
                timeout: int | None = None,
                stdin_data: str | None = None,
                rewrite_compound_background: bool = True,
                bounded_capture: bool = False,
                yield_handler: Callable[[ProcessHandle, str], dict] | None = None,
            ) -> dict:
                self.execute_count += 1
                return super().execute(
                    command,
                    cwd,
                    timeout=timeout,
                    stdin_data=stdin_data,
                    rewrite_compound_background=rewrite_compound_background,
                    bounded_capture=bounded_capture,
                    yield_handler=yield_handler,
                )

        task_id = "local-file-speed-benchmark"
        env = CountingLocalEnvironment(cwd=directory)
        count = [0]
        _active_environments[task_id] = env
        clear_file_ops_cache(task_id)
        try:
            register_task_env_overrides(
                task_id, {"env_type": "local", "cwd": directory}
            )

            def dispatch(name: str, **args: object) -> dict[str, object]:
                with _read_tracker_lock:
                    _read_tracker.pop(task_id, None)
                    _read_tracker.pop("default", None)
                result = registry.dispatch(name, args, task_id=task_id)
                with _read_tracker_lock:
                    _read_tracker.pop(task_id, None)
                    _read_tracker.pop("default", None)
                decoded = json.loads(result) if isinstance(result, str) else result
                if isinstance(decoded, dict) and decoded.get("error"):
                    raise RuntimeError(str(decoded["error"]))
                if not isinstance(decoded, dict):
                    raise RuntimeError(f"{name} returned {type(decoded).__name__}")
                return decoded

            def measured_dispatch(name: str, **args: object) -> dict[str, object]:
                before = env.execute_count
                result = dispatch(name, **args)
                count[0] += env.execute_count - before
                return result

            def read(path: str, **args: object) -> dict[str, object]:
                result = measured_dispatch("read_file", path=path, **args)
                if result.get("error"):
                    raise RuntimeError(str(result["error"]))
                return result

            def search(**args: object) -> dict[str, object]:
                result = measured_dispatch("search_files", **args)
                if "total_count" not in result:
                    raise RuntimeError("search_files returned no total_count")
                return result

            def positive(result: dict) -> None:
                if result.get("total_count", 0) <= 0:
                    raise RuntimeError("workload returned no results")

            def no_results(result: dict) -> None:
                if result.get("total_count") != 0:
                    raise RuntimeError("zero-match workload returned results")

            def expected_read(result: dict) -> None:
                if "local-benchmark-needle" not in str(result.get("content", "")):
                    raise RuntimeError("read workload returned unexpected content")

            def expected_file(result: dict) -> None:
                files = result.get("files", [])
                if not any(str(path).endswith("nested/item-0.py") for path in files):
                    raise RuntimeError("file workload returned no target")

            def expected_count(result: dict) -> None:
                if not isinstance(result.get("counts"), dict):
                    raise RuntimeError("count workload returned no counts")

            workloads = {
                "read_small": (lambda: read("nested/item-0.py"), expected_read),
                "read_large_offset": (
                    lambda: read("large.txt", offset=49_990, limit=20),
                    expected_read,
                ),
                "content_small": (
                    lambda: search(pattern="local-benchmark-needle", path="nested"),
                    positive,
                ),
                "content_medium": (
                    lambda: search(pattern="local-benchmark-needle", path="."),
                    positive,
                ),
                "content_zero": (
                    lambda: search(pattern="not-present-benchmark", path="."),
                    no_results,
                ),
                "files_discovery": (
                    lambda: search(pattern="item-0.py", path=".", target="files"),
                    expected_file,
                ),
                "files_modified": (
                    lambda: search(
                        pattern="item-0.py", path=".", target="files", order="modified"
                    ),
                    expected_file,
                ),
                "count": (
                    lambda: search(
                        pattern="local-benchmark-needle", path=".", output_mode="count"
                    ),
                    expected_count,
                ),
            }
            measured = {
                name: _measure(call, validate, args.warm_calls, count)
                for name, (call, validate) in workloads.items()
            }

            def launch_floor() -> dict:
                before = env.execute_count
                result = env.execute("true")
                count[0] += env.execute_count - before
                return {"returncode": result["returncode"]}

            floor = _measure(
                launch_floor,
                lambda result: (
                    None
                    if result.get("returncode") == 0
                    else (_ for _ in ()).throw(RuntimeError("launch floor failed"))
                ),
                args.warm_calls,
                count,
            )
            owner = _get_file_ops(task_id)
        finally:
            clear_file_ops_cache(task_id)
            _active_environments.pop(task_id, None)
            clear_task_env_overrides(task_id)
        local_module = sys.modules.get("tools.file_operations_local")
        Path(args.output).write_text(
            json.dumps(
                {
                    "label": args.label,
                    "python": sys.executable,
                    "file_operations": sys.modules["tools.builtin.files.operations"].__file__,
                    "file_tools": sys.modules["tools.builtin.files.tool"].__file__,
                    "file_operations_local": getattr(local_module, "__file__", None),
                    "owner_class": f"{type(owner).__module__}.{type(owner).__qualname__}",
                    "owner_uses_instrumented_environment": getattr(owner, "env", None)
                    is env,
                    "workloads": measured,
                    "launch_floor": floor,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
