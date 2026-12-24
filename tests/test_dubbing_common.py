import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dubbing_common import Settings

REPO = Path(__file__).resolve().parents[1]
ENV_NAMES = (
    "OLLAMA_URL", "OLLAMA_MODEL", "WHISPER_MODEL", "ASR_DEVICE", "COSYVOICE_ROOT", "COSYVOICE_MODEL_DIR",
    "COSYVOICE_PYTHON", "FFMPEG", "FFPROBE", "DUBBING_OUTPUT_DIR",
)


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    """Isolate from_env from the real environment and home; return the shared config path (not yet written)."""
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "multi-agents/.ai-company/config.json"
    path.parent.mkdir(parents=True)
    return path


def test_default_paths_stay_anchored_at_the_repository_root(config_file, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = Settings.from_env()
    assert settings == Settings()
    assert settings.cosyvoice_root == REPO / "vendor/CosyVoice"
    assert settings.cosyvoice_model == REPO / "models/Fun-CosyVoice3-0.5B"
    assert settings.output_root == REPO / "data/jobs"
    assert settings.cosyvoice_python == sys.executable


def test_from_env_reads_only_connection_values_from_shared_config(config_file):
    config_file.write_text(json.dumps({
        "ollama_url": "http://gpu:11434", "ollama_model": "shared:7b", "whisper_model": "large", "ffmpeg": "other",
    }), encoding="utf-8")
    assert Settings.from_env() == Settings(ollama_url="http://gpu:11434", ollama_model="shared:7b")


def test_environment_overrides_shared_config_and_resolves_paths(config_file, tmp_path, monkeypatch):
    config_file.write_text(json.dumps({"ollama_url": "http://gpu:11434", "ollama_model": "shared:7b"}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    values = {name: f"value-{name}" for name in ENV_NAMES}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    base = tmp_path.resolve()
    assert Settings.from_env() == Settings(
        ollama_url=values["OLLAMA_URL"], ollama_model=values["OLLAMA_MODEL"],
        whisper_model=values["WHISPER_MODEL"], asr_device=values["ASR_DEVICE"],
        cosyvoice_root=base / values["COSYVOICE_ROOT"], cosyvoice_model=base / values["COSYVOICE_MODEL_DIR"],
        cosyvoice_python=values["COSYVOICE_PYTHON"], ffmpeg=values["FFMPEG"], ffprobe=values["FFPROBE"],
        output_root=base / values["DUBBING_OUTPUT_DIR"],
    )


@pytest.mark.parametrize("content", [b"{broken", b'["http://gpu:11434"]', b"null", b"\xff\xfe\x00"])
def test_unusable_shared_config_falls_back_to_defaults(config_file, content):
    config_file.write_bytes(content)
    assert Settings.from_env() == Settings()


def test_dubbing_common_imports_none_of_its_users():
    code = 'import sys, dubbing_common; assert not {"dubbing", "translation", "live_bar"} & set(sys.modules)'
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True, check=False, timeout=15,
    )
    assert result.returncode == 0, result.stderr
