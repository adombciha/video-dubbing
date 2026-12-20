"""HTTP-level fake for Ollama: inject it as ``Settings(ollama_opener=...)`` instead of patching module globals."""

import io
import json
import urllib.error
from urllib.parse import urlsplit


class FakeOllama:
    """HTTP-level stand-in for urllib.request.urlopen; pass as Settings(ollama_opener=FakeOllama(...)).

    Each reply is a dict (200 JSON body) or a ``(status, message)`` tuple (HTTPError with body ``{"error": message}``).
    Pass ``ps_models`` (or reassign ``fake.ps_models``) to control the ``models`` list returned for ``/api/ps``.
    """

    def __init__(self, *replies, ps_models=None):
        self.replies = list(replies)
        self.ps_models = list(ps_models or [])
        self.calls = []

    def __call__(self, request, timeout=None):
        path = urlsplit(request.full_url).path
        body = None if request.data is None else json.loads(request.data)
        self.calls.append((path, body, timeout))
        if path == "/api/ps":
            return io.BytesIO(json.dumps({"models": self.ps_models}).encode())
        if not self.replies:
            raise AssertionError("unexpected Ollama call")
        reply = self.replies.pop(0)
        if isinstance(reply, tuple):
            status, message = reply
            raise urllib.error.HTTPError(request.full_url, status, "error", {},
                                         io.BytesIO(json.dumps({"error": message}).encode()))
        return io.BytesIO(json.dumps(reply).encode())

    @property
    def chat_payloads(self):
        return [body for path, body, _ in self.calls if path == "/api/chat"]
