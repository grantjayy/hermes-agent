# FORK-FILE foundation
"""Selected native registration checks in a disposable process."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import sys
from types import ModuleType

import yaml
from packaging.requirements import Requirement

from scripts.fork_verify import obj, string, strings


def module_within(module: ModuleType | None, directory: Path) -> bool:
    return bool(
        module
        and module.__file__
        and Path(module.__file__).resolve().is_relative_to(directory.resolve())
    )


def inspect(selection: dict[str, object], home: Path) -> dict[str, object]:
    import hermes_constants
    import hermes_cli.plugins
    import tools.registry
    import plugins.memory
    from agent.memory_provider import MemoryProvider
    from hermes_cli.plugins import PluginManager

    for module in (
        hermes_constants,
        hermes_cli.plugins,
        tools.registry,
        plugins.memory,
    ):
        if not module_within(module, Path.cwd()):
            raise ValueError("non-candidate native import")
    errors: list[str] = []
    dependencies: list[dict[str, str]] = []
    discovery: list[str] = []
    for name in selection:
        directory = home / "plugins" / name
        manifest = obj(yaml.safe_load((directory / "plugin.yaml").read_text()))
        if manifest.get("name") != name:
            raise ValueError("manifest name mismatch")
        declared = strings(manifest.get("python_dependencies", []))
        if manifest.get("pip_dependencies") or manifest.get("external_dependencies"):
            raise ValueError("unsupported manifest dependency form")
        for line in [
            *(directory / "requirements.txt").read_text().splitlines(),
            *declared,
        ]:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            requirement = Requirement(line)
            if requirement.url or requirement.extras:
                raise ValueError("unsupported dependency URL/extras")
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                version = importlib.metadata.version(requirement.name)
                if version not in requirement.specifier:
                    errors.append("dependency version mismatch: " + requirement.name)
                dependencies.append({"name": requirement.name, "version": version})
            except importlib.metadata.PackageNotFoundError:
                errors.append("missing dependency: " + requirement.name)
    manager = PluginManager()
    try:
        manager.discover_and_load()
        found = {string(obj(row)["key"]): obj(row) for row in manager.list_plugins()}
        for name, raw in selection.items():
            plugin = obj(raw)
            required_tools = strings(plugin["tools"])
            registrations = {
                kind: strings(keys)
                for kind, keys in obj(plugin.get("registrations", {})).items()
            }
            directory = home / "plugins" / name
            memory = registrations.pop("memory_provider", [])
            if memory:
                provider = plugins.memory.load_memory_provider(
                    name, register_skills=False
                )
                if not isinstance(provider, MemoryProvider):
                    discovery.append(
                        "required native registration missing: "
                        + name
                        + "/memory_provider"
                    )
                else:
                    try:
                        if memory != [provider.name] or not module_within(
                            sys.modules.get(type(provider).__module__), directory
                        ):
                            discovery.append(
                                "memory provider identity/provenance mismatch: " + name
                            )
                    finally:
                        provider.shutdown()
            if memory and not required_tools and not any(registrations.values()):
                continue
            row = found.get(name)
            if not row or not row["enabled"] or row["error"] or row["source"] != "user":
                discovery.append("selected plugin not loaded: " + name)
                continue
            loaded = manager._plugins[name]
            if not module_within(loaded.module, directory):
                discovery.append("plugin provenance mismatch: " + name)
            if set(required_tools) - set(loaded.tools_registered):
                discovery.append("required registration missing: " + name)
            active = {
                (item.kind, item.key)
                for item in manager._ownership_ledger.get(name, [])
                if item.active
            }
            for kind, keys in registrations.items():
                if any((kind, key) not in active for key in keys):
                    discovery.append(
                        "required native registration missing: " + name + "/" + kind
                    )
    finally:
        manager.unload()
    return {
        "configured_plugins": {
            "status": "failed" if discovery else "passed",
            "selected": list(selection),
            "scope": "selected subset only",
            "errors": discovery,
        },
        "optional_dependencies": {
            "status": "failed" if errors else "passed",
            "selected": list(selection),
            "errors": errors,
            "packages": dependencies,
        },
    }


def main() -> None:
    selection = obj(json.loads(sys.argv[1]))
    # Decode each process-boundary field before invoking native code.
    for raw in selection.values():
        plugin = obj(raw)
        string(plugin["base"])
        string(plugin["requirement"])
        strings(plugin["files"])
        strings(plugin["tools"])
        for keys in obj(plugin.get("registrations", {})).values():
            strings(keys)
    print(json.dumps(inspect(selection, Path(sys.argv[2]))))


if __name__ == "__main__":
    main()
