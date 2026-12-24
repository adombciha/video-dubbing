"""Ollama HTTP request layer shared by file-mode and live-mode translation."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from dubbing_common import DubbingError, Settings


def ollama_request(settings: Settings, endpoint: str, payload: dict[str, Any] | None = None, timeout: float = 180) -> Any:
    parsed = urllib.parse.urlsplit(settings.ollama_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
        raise DubbingError("OLLAMA_URL 必須是有效的 HTTP 或 HTTPS 位址。")
    request = urllib.request.Request(
        settings.ollama_url.rstrip("/") + endpoint,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with (settings.ollama_opener or urllib.request.urlopen)(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(2048).decode("utf-8", errors="replace").strip()
        raise DubbingError(f"Ollama HTTP {exc.code}（{settings.ollama_url}）：{detail or exc.reason}") from exc
    except (OSError, ValueError, urllib.error.URLError) as exc:
        raise DubbingError(f"Ollama 請求失敗（{settings.ollama_url}）：{exc}") from exc


def classify_ollama_error(exc: DubbingError) -> str | None:
    """Return "think_unsupported", "repeat_limit" or None for an ollama_request failure."""
    cause = exc.__cause__
    if not isinstance(cause, urllib.error.HTTPError):
        return None
    message = str(exc).lower()
    if cause.code == 400 and "think" in message:
        return "think_unsupported"
    if cause.code == 500 and "token repeat limit reached" in message:
        return "repeat_limit"
    return None


def answer_truncated(response: object) -> bool:
    """True when Ollama stopped because it hit the output or context length."""
    return isinstance(response, dict) and response.get("done_reason") == "length"


def translation_payload(
    settings: Settings, system: str, user: str, *, keep_alive: int | str, schema: dict[str, Any] | None = None,
    num_ctx: int | None = None, num_predict: int | None = None, extra_options: dict[str, Any] | None = None,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """One Ollama chat payload for both modes; File mode and Live mode differ only in keep_alive, num_ctx and num_predict."""
    options: dict[str, Any] = {"temperature": 0}
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if num_predict is not None:
        options["num_predict"] = num_predict
    options.update(extra_options or {})
    payload: dict[str, Any] = {
        "model": settings.ollama_model, "stream": False, "keep_alive": keep_alive, "options": options,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if schema is not None:
        payload["format"] = schema
    if disable_thinking:
        payload["think"] = False
    return payload
