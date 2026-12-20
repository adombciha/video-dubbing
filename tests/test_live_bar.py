import asyncio
import json
import shutil
import socket
import subprocess
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import live_bar as live
from dubbing import MAX_TEXT_CHARS, REPEAT_RETRY_OPTIONS, DubbingError, Settings


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("DUBBING_USERNAME", raising=False)
    monkeypatch.delenv("DUBBING_PASSWORD", raising=False)
    engines = []

    class Engine:
        def __init__(self, settings, source, target):
            self.source, self.target = source, target
            self.open = Mock()
            self.close = Mock()
            self.process = Mock(return_value={**live.PROTOCOL["server"]["result"], "source": "Hello", "text": "你好"})
            engines.append(self)

    monkeypatch.setattr(live, "LiveEngine", Engine)
    with TestClient(live.create_app(Settings())) as app:
        yield app, engines


def connect(app):
    return app.websocket_connect("/ws/live", headers={"origin": "http://testserver"})


def test_uvicorn_accepts_real_websocket_upgrade(client):
    app, engines = client

    async def check_upgrade():
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.setblocking(False)
            host, port = listener.getsockname()
            server = live.uvicorn.Server(live.uvicorn.Config(
                app.app, loop="asyncio", log_level="warning", timeout_graceful_shutdown=2,
            ))
            task = asyncio.create_task(server.serve(sockets=[listener]))
            writer = None
            try:
                reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=5)
                writer.write((
                    f"GET /ws/live HTTP/1.1\r\nHost: {host}:{port}\r\n"
                    f"Origin: http://{host}:{port}\r\n"
                    "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                    "Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii"))
                await writer.drain()
                response = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
                assert response.startswith(b"HTTP/1.1 101 "), response.decode("ascii", errors="replace")
                headers = response.decode("ascii").split("\r\n")
                accept = next(line.split(":", 1)[1].strip() for line in headers
                              if line.lower().startswith("sec-websocket-accept:"))
                assert accept == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
            finally:
                if writer is not None:
                    writer.close()
                    await writer.wait_closed()
                server.should_exit = True
                await asyncio.wait_for(task, timeout=5)

    asyncio.run(check_upgrade())
    assert not engines


def test_audio_decoding_checks_size_and_keeps_pcm_values():
    samples = np.tile(np.array([-32768, 0, 16384, 32767], dtype="<i2"), 100)
    audio = live.decode_audio(samples.tobytes())
    np.testing.assert_allclose(audio[:4], [-1, 0, 0.5, 32767 / 32768])
    assert len(live.decode_audio(bytes(live.MIN_PCM_BYTES))) == live.MIN_PCM_BYTES // 2
    for data in (None, b"", bytes(live.MIN_PCM_BYTES - 2), b"x" * 321, bytes(live.MAX_PCM_BYTES + 2)):
        with pytest.raises(DubbingError):
            live.decode_audio(data)


def test_protocol_examples_are_self_consistent_and_match_constants():
    for kind, example in live.PROTOCOL["server"].items():
        assert example["type"] == kind
    assert list(live.LANGUAGES) == live.PROTOCOL["languages"]
    assert live.RATE == 16000
    assert live.MAX_PCM_BYTES == 16000 * 6 * 2
    assert live.MIN_PCM_BYTES == 320
    assert live.parse_config(json.dumps(live.PROTOCOL["client"]["config"])) == ("en", "zh")
    assert live.PROTOCOL["chunk"]["browser_max_seconds"] < live.PROTOCOL["chunk"]["server_max_seconds"]


def test_server_messages_match_protocol(client):
    app, _ = client
    with connect(app) as socket:
        socket.send_json(live.PROTOCOL["client"]["config"])
        loading = socket.receive_json()
        ready = socket.receive_json()
        assert loading["type"] == "loading"
        assert set(loading) == set(live.PROTOCOL["server"]["loading"])
        assert ready["type"] == "ready"
        assert set(ready) == set(live.PROTOCOL["server"]["ready"])
        socket.send_bytes(bytes(live.MIN_PCM_BYTES))
        result = socket.receive_json()
        assert result["type"] == "result"
        assert set(result) == set(live.PROTOCOL["server"]["result"])
        socket.send_text(live.PROTOCOL["client"]["stop"])
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    with connect(app) as socket:
        socket.send_json({"source": "xx", "target": "zh"})
        error = socket.receive_json()
        assert error["type"] == "error"
        assert set(error) == set(live.PROTOCOL["server"]["error"])


def test_protocol_file_is_served_as_json(client):
    app, _ = client
    response = app.get("/static/protocol.json")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == live.PROTOCOL


@pytest.mark.parametrize("source,target", list(product(live.LANGUAGES, repeat=2)))
def test_three_language_pairs_stream_and_release_engine(client, source, target):
    app, engines = client
    with connect(app) as socket:
        socket.send_json({"source": source, "target": target})
        assert socket.receive_json()["type"] == "loading"
        assert socket.receive_json()["type"] == "ready"
        socket.send_bytes(np.full(1600, 1000, dtype="<i2").tobytes())
        assert socket.receive_json()["text"] == "你好"
        socket.send_text("stop")
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    assert (engines[0].source, engines[0].target) == (source, target)
    engines[0].open.assert_called_once()
    engines[0].close.assert_called_once()


def test_invalid_language_and_pcm_do_not_reach_model(client):
    app, engines = client
    with connect(app) as socket:
        socket.send_json({"source": "xx", "target": "zh"})
        assert socket.receive_json()["type"] == "error"
    assert not engines
    with connect(app) as socket:
        socket.send_json({"source": "en", "target": "ja"})
        socket.receive_json()
        socket.receive_json()
        socket.send_bytes(b"invalid")
        assert socket.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    engines[0].process.assert_not_called()
    engines[0].close.assert_called_once()


def test_only_one_capture_can_use_models_and_disconnect_releases_it(client):
    app, engines = client
    with connect(app) as first:
        first.send_json({"source": "ja", "target": "zh"})
        first.receive_json()
        first.receive_json()
        with connect(app) as second:
            assert "已有字幕工作" in second.receive_json()["message"]
        assert len(engines) == 1
    with connect(app) as again:
        again.send_json({"source": "en", "target": "zh"})
        again.receive_json()
        assert again.receive_json()["type"] == "ready"
    assert len(engines) == 2
    assert all(engine.close.call_count == 1 for engine in engines)


def test_client_disconnect_during_close_does_not_escape_asgi(client):
    app, engines = client
    messages = iter([
        {"type": "websocket.connect"},
        {"type": "websocket.receive", "text": '{"source":"en","target":"zh"}'},
        {"type": "websocket.disconnect", "code": 1001},
    ])

    async def receive():
        return next(messages)

    async def send(message):
        if message["type"] == "websocket.close":
            raise OSError("Client connection already closed")

    asyncio.run(app.app({
        "type": "websocket", "scheme": "ws", "path": "/ws/live", "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"origin", b"http://testserver")],
    }, receive, send))
    engines[0].close.assert_called_once()


def test_origin_and_optional_login_protect_audio_endpoints(client, monkeypatch):
    app, engines = client
    with pytest.raises(WebSocketDisconnect), app.websocket_connect("/ws/live", headers={"origin": "https://unrelated.test"}):
        pass
    assert not engines
    monkeypatch.setenv("DUBBING_USERNAME", "demo")
    monkeypatch.setenv("DUBBING_PASSWORD", "local-password")
    with TestClient(live.create_app(Settings())) as protected:
        assert protected.get("/").status_code == 401
        assert protected.get("/static/app.js").status_code == 401
        assert protected.get("/", auth=("demo", "local-password")).status_code == 200
        with pytest.raises(WebSocketDisconnect), connect(protected):
            pass
        with protected.websocket_connect("/ws/live", headers={
            "origin": "http://testserver", "authorization": "Basic ZGVtbzpsb2NhbC1wYXNzd29yZA==",
        }) as socket:
            socket.send_json({"source": "en", "target": "ja"})
            socket.receive_json()
            assert socket.receive_json()["type"] == "ready"


@pytest.mark.parametrize("failure", ["open", "process"])
def test_inference_failures_report_error_and_cleanup(client, failure, monkeypatch):
    app, engines = client
    original_factory = live.LiveEngine

    def failing_engine(*args):
        engine = original_factory(*args)
        getattr(engine, failure).side_effect = DubbingError("GPU or Ollama unavailable")
        return engine

    monkeypatch.setattr(live, "LiveEngine", failing_engine)
    with connect(app) as socket:
        socket.send_json({"source": "en", "target": "zh"})
        socket.receive_json()
        if failure == "process":
            assert socket.receive_json()["type"] == "ready"
            socket.send_bytes(bytes(3200))
        assert socket.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect):
            socket.receive_json()
    engines[0].close.assert_called_once()


@pytest.mark.parametrize("actual_context", [None, 0, "32768", 2048, 32768])
def test_engine_reuses_medium_gpu_and_keeps_japanese_translation(monkeypatch, actual_context):
    model = SimpleNamespace(model=SimpleNamespace(unload_model=Mock()), transcribe=Mock(
        side_effect=lambda *a, **k: (iter([SimpleNamespace(text="こんにちは")]), None)))
    factory = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=factory))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 1))
    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": [{"name": settings.ollama_model, "context_length": actual_context},
                               {"name": "another-model", "context_length": 65536}]}
        return {"message": {"content": json.dumps({"text": "你好"})}}

    request = Mock(side_effect=response)
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(whisper_model="medium", asr_device="cuda"), "ja", "zh")
    engine.open()
    assert engine.process(np.ones(1600, dtype=np.float32))["text"] == "你好"
    engine.process(np.ones(1600, dtype=np.float32))
    payload = request.call_args.args[2]
    assert "繁體中文" in payload["messages"][0]["content"]
    assert payload["keep_alive"] == "3m" and payload["think"] is False
    expected_context = actual_context if type(actual_context) is int and actual_context > 0 else 2048
    assert payload["options"]["num_ctx"] == expected_context
    preload = next(call.args[2] for call in request.call_args_list if call.args[1] == "/api/generate")
    assert preload["options"]["num_ctx"] == expected_context
    assert factory.call_count == 1 and factory.call_args.kwargs["compute_type"] == "int8_float16"
    assert all(call.kwargs["language"] == "ja" for call in model.transcribe.call_args_list)
    for call in model.transcribe.call_args_list:
        assert call.kwargs["beam_size"] == call.kwargs["best_of"] == 1
        assert call.kwargs["temperature"] == 0
        assert call.kwargs["without_timestamps"] is True
    engine.close()
    model.model.unload_model.assert_called_once()
    assert request.call_args.args[2]["keep_alive"] == 0


def test_engine_uses_cpu_int8_without_gpu(monkeypatch):
    factory = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=factory))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 0))
    request = Mock()
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(asr_device="auto"), "en", "en")
    engine.open()
    request.assert_not_called()
    assert factory.call_args.kwargs["device"] == "cpu"
    assert factory.call_args.kwargs["compute_type"] == "int8"
    assert factory.call_args.kwargs["local_files_only"] is True
    assert factory.call_args.kwargs["download_root"].endswith("models/whisper")


def test_translation_tracks_context_changes_from_other_clients(monkeypatch):
    contexts = iter([32768, 4096])
    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": [{"name": settings.ollama_model, "context_length": next(contexts)}]}
        return {"message": {"content": '{"text":"你好"}'}}

    request = Mock(side_effect=response)
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(), "en", "zh")
    for context in (32768, 4096):
        assert engine.translate("Hello") == "你好"
        assert request.call_args.args[2]["options"]["num_ctx"] == context


def test_live_timings_include_lazy_asr_iteration_and_translation(monkeypatch):
    clock = [10.0]

    def transcribe(*args, **kwargs):
        def segments():
            clock[0] += 0.75
            yield SimpleNamespace(text="Hello")
        return segments(), None

    def translate(text):
        clock[0] += 0.25
        return "你好"

    monkeypatch.setattr(live.time, "perf_counter", lambda: clock[0])
    engine = live.LiveEngine(Settings(), "en", "zh")
    engine.whisper = SimpleNamespace(transcribe=transcribe)
    engine.translate = translate
    result = engine.process(np.ones(live.RATE * 3, dtype=np.float32))
    assert set(result) == set(live.PROTOCOL["server"]["result"])
    assert result["asr_seconds"] == 0.75
    assert result["translation_seconds"] == 0.25
    assert result["seconds"] == 1
    assert result["audio_seconds"] == 3


def test_silence_reports_timings_without_requesting_translation(monkeypatch):
    engine = live.LiveEngine(Settings(), "en", "zh")
    engine.whisper = SimpleNamespace(transcribe=Mock(return_value=(iter([]), None)))
    engine.translate = Mock()
    result = engine.process(np.zeros(live.RATE * 3, dtype=np.float32))
    assert result["source"] == result["text"] == ""
    assert result["translation_seconds"] == 0
    engine.translate.assert_not_called()


@pytest.mark.parametrize("retry_fails", [False, True])
def test_repeat_abort_retries_once_and_does_not_lose_the_next_segment(monkeypatch, retry_fails):
    inputs = iter(["Hello", "Goodbye"])
    requests = []

    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": []}
        requests.append((deepcopy(payload), timeout))
        if len(requests) == 1 or (len(requests) == 2 and retry_fails):
            raise DubbingError("prediction aborted, token repeat limit reached") from HTTPError(
                settings.ollama_url, 500, "Internal Server Error", {}, None,
            )
        content = "你好" if len(requests) == 2 else '{"text":"再見"}'
        return {"message": {"content": content}, "done_reason": "stop"}

    monkeypatch.setattr(live, "ollama_request", response)
    engine = live.LiveEngine(Settings(), "en", "zh")
    engine.whisper = SimpleNamespace(transcribe=lambda *args, **kwargs: (
        [SimpleNamespace(text=next(inputs))], None,
    ))
    audio = np.ones(live.RATE, dtype=np.float32)
    result = engine.process(audio)
    assert result["source"] == "Hello"
    assert result["translation_failed"] is retry_fails
    assert result["text"] == ("" if retry_fails else "你好")
    assert engine.process(audio)["text"] == "再見"
    first, retry, next_segment = requests
    assert "format" in first[0] and "format" in next_segment[0]
    assert "format" not in retry[0]
    assert retry[0]["options"]["temperature"] > first[0]["options"]["temperature"]
    assert retry[0]["messages"][1] == first[0]["messages"][1]
    assert retry[1] < first[1]


def test_unrelated_500_reports_the_original_failure(monkeypatch):
    error = HTTPError("http://localhost:11434/api/chat", 500, "Internal Server Error", {}, None)

    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": []}
        raise DubbingError("model runner stopped") from error

    request = Mock(side_effect=response)
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(), "en", "zh")
    with pytest.raises(DubbingError, match="model runner stopped"):
        engine.translate("Hello")
    assert [call.args[1] for call in request.call_args_list] == ["/api/ps", "/api/chat"]


def test_live_think_unsupported_falls_back_and_remembers_for_next_call(monkeypatch):
    chat_payloads = []

    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": []}
        chat_payloads.append(deepcopy(payload))
        if len(chat_payloads) == 1:
            raise DubbingError("HTTP 400: model does not support thinking") from HTTPError(
                settings.ollama_url, 400, "Bad Request", {}, None,
            )
        return {"message": {"content": '{"text":"你好"}'}, "done_reason": "stop"}

    monkeypatch.setattr(live, "ollama_request", response)
    engine = live.LiveEngine(Settings(), "en", "zh")
    assert engine.translate("Hello") == "你好"
    assert engine.translate("World") == "你好"
    assert len(chat_payloads) == 3
    assert chat_payloads[0]["think"] is False
    assert "think" not in chat_payloads[1]
    assert "think" not in chat_payloads[2]
    assert engine.no_thinking is False


def test_live_unrelated_400_does_not_disable_thinking_or_retry(monkeypatch):
    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": []}
        raise DubbingError("HTTP 400: invalid model parameter") from HTTPError(
            settings.ollama_url, 400, "Bad Request", {}, None,
        )

    request = Mock(side_effect=response)
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(), "en", "zh")
    with pytest.raises(DubbingError, match="invalid model parameter"):
        engine.translate("Hello")
    assert [call.args[1] for call in request.call_args_list] == ["/api/ps", "/api/chat"]
    assert engine.no_thinking is True


def test_live_max_text_chars_boundary_and_repeat_options_preserved(monkeypatch):
    at_limit = "x" * MAX_TEXT_CHARS
    over_limit = "x" * (MAX_TEXT_CHARS + 1)
    original_retry_options = dict(REPEAT_RETRY_OPTIONS)
    chat_payloads = []

    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": []}
        chat_payloads.append(deepcopy(payload))
        if len(chat_payloads) == 1:
            return {"message": {"content": json.dumps({"text": at_limit})}, "done_reason": "stop"}
        if len(chat_payloads) == 2:
            return {"message": {"content": json.dumps({"text": over_limit})}, "done_reason": "stop"}
        if len(chat_payloads) == 3:
            raise DubbingError("prediction aborted, token repeat limit reached") from HTTPError(
                settings.ollama_url, 500, "Internal Server Error", {}, None,
            )
        return {"message": {"content": at_limit}, "done_reason": "stop"}

    monkeypatch.setattr(live, "ollama_request", response)
    engine = live.LiveEngine(Settings(), "en", "zh")

    assert engine.translate("ok") == at_limit
    assert chat_payloads[0]["format"]["properties"]["text"]["maxLength"] == MAX_TEXT_CHARS

    with pytest.raises(DubbingError, match="格式錯誤"):
        engine.translate("too long")

    assert engine.translate("repeat") == at_limit
    retry_options = chat_payloads[3]["options"]
    assert retry_options["temperature"] == REPEAT_RETRY_OPTIONS["temperature"]
    assert retry_options["repeat_penalty"] == REPEAT_RETRY_OPTIONS["repeat_penalty"]
    assert retry_options["num_ctx"] == chat_payloads[2]["options"]["num_ctx"]
    assert retry_options["num_predict"] == chat_payloads[2]["options"]["num_predict"]
    assert REPEAT_RETRY_OPTIONS == original_retry_options


@pytest.mark.parametrize("target", live.LANGUAGES)
def test_live_translation_targets_are_explicit_and_bad_json_is_rejected(monkeypatch, target):
    request = Mock(return_value={"message": {"content": json.dumps({"text": "translated"})}})
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(), "ja" if target != "ja" else "en", target)
    assert engine.translate("example") == "translated"
    assert live.LANGUAGES[target] in request.call_args.args[2]["messages"][0]["content"]
    request.return_value = {"message": {"content": '{"text":""}'}}
    with pytest.raises(DubbingError, match="格式錯誤"):
        engine.translate("example")


def test_live_truncated_structured_answer_is_rejected(monkeypatch):
    request = Mock(return_value={"message": {"content": json.dumps({"text": "partial"})}, "done_reason": "length"})
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(), "en", "ja")
    with pytest.raises(DubbingError, match="格式錯誤"):
        engine.translate("example")


def test_live_truncated_structured_answer_stops_without_retry(monkeypatch):
    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": []}
        return {"message": {"content": json.dumps({"text": "partial"})}, "done_reason": "length"}

    request = Mock(side_effect=response)
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(), "en", "ja")
    with pytest.raises(DubbingError, match="格式錯誤"):
        engine.translate("example")
    assert [call.args[1] for call in request.call_args_list] == ["/api/ps", "/api/chat"]


def test_live_truncated_plain_text_retry_raises_segment_error(monkeypatch):
    def response(settings, endpoint, payload=None, timeout=180):
        if endpoint == "/api/ps":
            return {"models": []}
        if "format" in payload:
            raise DubbingError("prediction aborted, token repeat limit reached") from HTTPError(
                settings.ollama_url, 500, "Internal Server Error", {}, None,
            )
        return {"message": {"content": "partial"}, "done_reason": "length"}

    request = Mock(side_effect=response)
    monkeypatch.setattr(live, "ollama_request", request)
    engine = live.LiveEngine(Settings(), "en", "zh")
    with pytest.raises(live.ChunkTranslationError) as exc_info:
        engine.translate("Hello")
    assert isinstance(exc_info.value.__cause__, DubbingError)
    assert "格式錯誤" in str(exc_info.value.__cause__)
    assert [call.args[1] for call in request.call_args_list] == ["/api/ps", "/api/chat", "/api/chat"]


def test_live_translation_error_uses_chunk_name():
    assert hasattr(live, "ChunkTranslationError")
    assert issubclass(live.ChunkTranslationError, DubbingError)
    assert not hasattr(live, "SegmentTranslationError")


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for audio frontend checks")
def test_audio_frontend_self_checks():
    result = subprocess.run(["node", "--test", str(Path(__file__).with_name("live_bar.test.mjs"))],
                            capture_output=True, text=True, check=False, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_protocol_file_has_expected_shape_and_values():
    protocol = json.loads((live.ASSETS / "protocol.json").read_text(encoding="utf-8"))
    assert set(protocol) == {"sample_rate", "languages", "chunk", "client", "server"}
    assert set(protocol["server"]) == {"loading", "ready", "error", "result"}
    assert set(protocol["chunk"]) == {"browser_max_seconds", "server_max_seconds", "server_min_bytes"}
    assert protocol["languages"] == ["zh", "en", "ja"]
    assert protocol["client"]["stop"] == "stop"
    assert protocol["chunk"]["server_max_seconds"] * protocol["sample_rate"] * 2 == live.MAX_PCM_BYTES


def test_protocol_message_texts_match_what_the_server_sends(client):
    app, _ = client
    with connect(app) as socket:
        socket.send_json(live.PROTOCOL["client"]["config"])
        assert socket.receive_json() == live.PROTOCOL["server"]["loading"]
        assert socket.receive_json() == live.PROTOCOL["server"]["ready"]
        socket.send_bytes(b"invalid")
        assert socket.receive_json() == live.PROTOCOL["server"]["error"]
    with pytest.raises(DubbingError, match=live.PROTOCOL["server"]["error"]["message"]):
        live.decode_audio(bytes(live.MIN_PCM_BYTES - 2))


def test_websocket_chunk_limits_follow_protocol(client):
    app, engines = client
    with connect(app) as socket:
        socket.send_json(live.PROTOCOL["client"]["config"])
        socket.receive_json()
        socket.receive_json()
        socket.send_bytes(bytes(live.MAX_PCM_BYTES))
        assert socket.receive_json()["type"] == "result"
        socket.send_bytes(bytes(live.MAX_PCM_BYTES + 2))
        assert socket.receive_json()["type"] == "error"
    assert engines[0].process.call_count == 1


def test_javascript_modules_are_served_next_to_the_protocol_file(client):
    app, _ = client
    for name in ("audio.mjs", "app.js", "protocol.json"):
        assert app.get(f"/static/{name}").status_code == 200
    assert "./protocol.json" in app.get("/static/audio.mjs").text


def test_index_language_options_match_protocol():
    import re
    html = (live.ASSETS / "index.html").read_text(encoding="utf-8")
    for select_id in ("source", "target"):
        block = re.search(rf'<select id="{select_id}">(.*?)</select>', html, re.S).group(1)
        assert set(re.findall(r'<option value="([^"]+)"', block)) == set(live.PROTOCOL["languages"])


# --- fake HTTP adapter (issue #1, part 4) ---
from fake_ollama import FakeOllama  # noqa: E402


def test_live_think_400_over_http_disables_think_and_remembers():
    answer = {"message": {"content": '{"text":"你好"}'}, "done_reason": "stop"}
    fake = FakeOllama((400, "model does not support thinking"), answer, answer)
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    assert engine.translate("Hello") == "你好"
    assert engine.translate("Hello") == "你好"
    payloads = fake.chat_payloads
    assert payloads[0]["think"] is False
    assert "think" not in payloads[1] and "think" not in payloads[2]
    assert engine.no_thinking is False


def test_live_repeat_500_over_http_retries_as_plain_text():
    fake = FakeOllama((500, "prediction aborted, token repeat limit reached"),
                      {"message": {"content": "你好"}, "done_reason": "stop"})
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    assert engine.translate("Hello") == "你好"
    retry = fake.chat_payloads[1]
    assert "format" not in retry
    assert retry["options"]["repeat_penalty"] == 1.1
    assert retry["options"]["num_ctx"] == 2048 and retry["options"]["num_predict"] == 256
    assert retry["messages"][0]["content"].endswith("Return only the translated text.")


def test_live_truncated_over_http_is_rejected_without_retry():
    fake = FakeOllama({"message": {"content": '{"text":"你"}'}, "done_reason": "length"})
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    with pytest.raises(DubbingError, match="格式錯誤"):
        engine.translate("Hello")
    assert len(fake.chat_payloads) == 1


def test_live_think_400_then_repeat_500_over_http_keeps_think_off_on_plain_retry():
    fake = FakeOllama(
        (400, "model does not support thinking"),
        (500, "prediction aborted, token repeat limit reached"),
        {"message": {"content": "你好"}, "done_reason": "stop"},
    )
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    assert engine.translate("Hello") == "你好"
    assert engine.no_thinking is False
    payloads = fake.chat_payloads
    assert len(payloads) == 3
    assert payloads[0]["think"] is False and "format" in payloads[0]
    assert "think" not in payloads[1] and "format" in payloads[1]
    assert "think" not in payloads[2] and "format" not in payloads[2]
    assert payloads[2]["options"] == {
        "temperature": 0.2, "num_ctx": 2048, "num_predict": 256, "repeat_penalty": 1.1,
    }
    chat_timeouts = [timeout for path, _, timeout in fake.calls if path == "/api/chat"]
    assert chat_timeouts == [45, 45, 12]


def test_live_repeat_500_then_truncated_plain_retry_over_http_raises_chunk_error():
    fake = FakeOllama(
        (500, "prediction aborted, token repeat limit reached"),
        {"message": {"content": "你"}, "done_reason": "length"},
    )
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    with pytest.raises(live.ChunkTranslationError) as exc_info:
        engine.translate("Hello")
    assert isinstance(exc_info.value.__cause__, DubbingError)
    assert "格式錯誤" in str(exc_info.value.__cause__)
    assert len(fake.chat_payloads) == 2


def test_live_repeat_500_then_think_400_on_plain_retry_over_http_recovers():
    fake = FakeOllama(
        (500, "prediction aborted, token repeat limit reached"),
        (400, "model does not support thinking"),
        {"message": {"content": "你好"}, "done_reason": "stop"},
    )
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    assert engine.translate("Hello") == "你好"
    assert engine.no_thinking is False
    payloads = fake.chat_payloads
    assert len(payloads) == 3
    assert payloads[1]["think"] is False and "format" not in payloads[1]
    assert "think" not in payloads[2] and "format" not in payloads[2]
    chat_timeouts = [timeout for path, _, timeout in fake.calls if path == "/api/chat"]
    assert chat_timeouts == [45, 12, 12]


def test_live_close_releases_ollama_through_injected_opener():
    fake = FakeOllama({"done": True})
    engine = live.LiveEngine(Settings(ollama_model="custom:7b", ollama_opener=fake), "en", "zh")
    engine.ollama_loaded = True
    engine.close()
    assert engine.ollama_loaded is False
    assert fake.calls == [("/api/generate", {"model": "custom:7b", "keep_alive": 0, "stream": False}, 10)]
