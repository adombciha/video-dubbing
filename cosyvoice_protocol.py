"""CosyVoice protocol shared by the main program and the worker.

The worker runs in its own environment, so this module must stay stdlib-only
and conservative in syntax; it must never import torch.
"""

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

RESPONSE_PREFIX = "DUBBING_RESPONSE "
SAMPLE_RATE = 24000
REQUEST_NAME = "tts-request.json"
LOG_NAME = "cosyvoice.log"
TIMING_NAME = "cosyvoice-timing.jsonl"


def speech_name(segment_id):
    return f"speech-{segment_id}.wav"


def format_request(path):
    return json.dumps({"request": str(path)}) + "\n"


def read_request(line):
    return Path(json.loads(line)["request"])


def reply(stream, status, **details):
    stream.write(RESPONSE_PREFIX + json.dumps({"status": status, **details}, ensure_ascii=False) + "\n")
    stream.flush()


def parse_reply(line):
    """Return the payload after the response prefix, or None for any other line."""
    if line.startswith(RESPONSE_PREFIX):
        return line[len(RESPONSE_PREFIX):]
    return None


@contextmanager
def timed_phase(path, phase, **details):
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
