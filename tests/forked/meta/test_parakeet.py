# FORK-FILE parakeet
"""External Parakeet must be discovered and selected by the native STT consumer."""
from pathlib import Path
import os
import platform
import shutil
import wave

import pytest
import yaml

FILES = ("__init__.py", "decode.py", "plugin.yaml", "requirements.txt", "README.md")


def test_native_parakeet_selection(tmp_path, monkeypatch):
    from hermes_cli.plugins import discover_plugins
    from speech.transcription.transcriber import transcribe_audio

    home = Path(os.environ["HERMES_HOME"])
    external = os.environ.get("HERMES_FORK_PLUGINS_ROOT")
    if external:
        source = Path(external) / "hermes-parakeet-transcription"
        target = home / "plugins/hermes-parakeet-transcription"
        target.mkdir(parents=True)
        for name in FILES:
            shutil.copyfile(source / name, target / name)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["hermes-parakeet-transcription"]},
        "stt": {"provider": "parakeet", "parakeet": {"model": "unsupported-model"}},
    }))
    audio = tmp_path / "input.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(32000))
    discover_plugins(force=True)
    result = transcribe_audio(str(audio))
    assert result["success"] is False
    assert "requires model" in result["error"], result
    from agent.transcription_registry import get_provider
    provider = get_provider("parakeet")
    assert provider is not None
    assert "English only" in provider.transcribe(str(audio), language="fr")["error"]
    missing = transcribe_audio(str(tmp_path / "missing.wav"))
    assert missing["success"] is False and missing["error"]
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["hermes-parakeet-transcription"]},
        "stt": {"provider": "parakeet"},
    }))
    import sys
    with monkeypatch.context() as absent:
        absent.setitem(sys.modules, "onnx_asr", None)
        failure = transcribe_audio(str(audio))
        assert not failure["success"] and failure["provider"] == "parakeet"
        assert "dependency unavailable: onnx_asr" in failure["error"]
    with monkeypatch.context() as absent:
        absent.setenv("PATH", str(tmp_path))
        # decode.py imports onnx_asr, numpy and soundfile before it looks for ffmpeg. An
        # interpreter without the decoder packages (the Intel gate) would stop at the
        # first import, so each missing module gets an empty stand-in here; installed
        # modules stay real.
        import importlib.util
        import types
        for name in ("onnx_asr", "numpy", "soundfile"):
            if name not in sys.modules and importlib.util.find_spec(name) is None:
                absent.setitem(sys.modules, name, types.ModuleType(name))
        failure = transcribe_audio(str(audio))
        assert not failure["success"] and failure["provider"] == "parakeet"
        assert "dependency unavailable: ffmpeg" in failure["error"]
