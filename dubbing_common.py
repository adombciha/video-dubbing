"""Shared settings and exceptions for dubbing.py, translation.py and live_bar.py; must not import them."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


class DubbingError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:latest"
    whisper_model: str = "small"
    asr_device: str = "auto"
    cosyvoice_root: Path = ROOT / "vendor/CosyVoice"
    cosyvoice_model: Path = ROOT / "models/Fun-CosyVoice3-0.5B"
    cosyvoice_python: str = sys.executable
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    output_root: Path = ROOT / "data/jobs"
    # Tests inject a fake HTTP adapter here; None means urllib.request.urlopen.
    ollama_opener: Callable[..., Any] | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_env(cls) -> Settings:
        # Reuse connection values only; never import or mutate the other project.
        config_path = Path.home() / "multi-agents/.ai-company/config.json"
        config: dict[str, Any] = {}
        if config_path.is_file():
            try:
                value = json.loads(config_path.read_text(encoding="utf-8"))
                config = value if isinstance(value, dict) else {}
            except (OSError, ValueError):
                pass
        return cls(
            ollama_url=os.getenv("OLLAMA_URL", config.get("ollama_url", cls.ollama_url)),
            ollama_model=os.getenv("OLLAMA_MODEL", config.get("ollama_model", cls.ollama_model)),
            whisper_model=os.getenv("WHISPER_MODEL", "small"),
            asr_device=os.getenv("ASR_DEVICE", "auto"),
            cosyvoice_root=Path(os.getenv("COSYVOICE_ROOT", str(cls.cosyvoice_root))).resolve(),
            cosyvoice_model=Path(os.getenv("COSYVOICE_MODEL_DIR", str(cls.cosyvoice_model))).resolve(),
            cosyvoice_python=os.getenv("COSYVOICE_PYTHON", sys.executable),
            ffmpeg=os.getenv("FFMPEG", "ffmpeg"),
            ffprobe=os.getenv("FFPROBE", "ffprobe"),
            output_root=Path(os.getenv("DUBBING_OUTPUT_DIR", str(cls.output_root))).resolve(),
        )


@dataclass
class Segment:
    id: int
    start: float
    end: float
    source: str
    target: str = ""
