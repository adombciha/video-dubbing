"""CosyVoice protocol shared by the main program and the worker.

The worker runs in its own environment, so this module must stay stdlib-only
and conservative in syntax; it must never import torch.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

RESPONSE_PREFIX = "DUBBING_RESPONSE "
SAMPLE_RATE = 24000
REQUEST_NAME = "tts-request.json"
LOG_NAME = "cosyvoice.log"
TIMING_NAME = "cosyvoice-timing.jsonl"


def speech_name(segment_id: int) -> str:
    return f"speech-{segment_id}.wav"


def format_request(path: Path) -> str:
    return json.dumps({"request": str(path)}) + "\n"


def read_request(line: str) -> Path:
    return Path(json.loads(line)["request"])


def reply(stream: TextIO, status: str, **details: Any) -> None:
    stream.write(RESPONSE_PREFIX + json.dumps({"status": status, **details}, ensure_ascii=False) + "\n")
    stream.flush()


def parse_reply(line: str) -> str | None:
    """Return the payload after the response prefix, or None for any other line."""
    if line.startswith(RESPONSE_PREFIX):
        return line[len(RESPONSE_PREFIX):]
    return None


@contextmanager
def timed_phase(path: Path | None, phase: str, **details: Any) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        record = {"phase": phase, "seconds": round(time.perf_counter() - started, 4), **details}
        line = json.dumps(record, ensure_ascii=False)
        if path:
            with path.open("a", encoding="utf-8") as output:
                output.write(line + "\n")
        print("TIMING " + line, file=sys.stderr, flush=True)
