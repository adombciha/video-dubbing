import json
import sys
from dataclasses import replace

import pytest

import cosyvoice_protocol
import dubbing
from dubbing_common import DubbingError, Settings


@pytest.fixture
def session(tmp_path, monkeypatch):
    worker = tmp_path / "cosyvoice_worker.py"
    prefix = repr(cosyvoice_protocol.RESPONSE_PREFIX)
    worker.write_text('''import json, os, sys, time
PREFIX = ''' + prefix + '''
def reply(**data):
    print(PREFIX + json.dumps(data), flush=True)
print("startup output", flush=True)
print("worker warning", file=sys.stderr, flush=True)
reply(status="ready")
for line in sys.stdin:
    path = json.loads(line)["request"]
    mode = json.load(open(path)).get("mode", "success")
    if mode == "error":
        reply(status="error", error="inference failed")
        break
    if mode == "exit":
        sys.exit(3)
    if mode == "timeout":
        time.sleep(30)
    if mode == "malformed":
        print(PREFIX + "invalid-json", flush=True)
        continue
    open(path + ".handled", "w").write(str(os.getpid()))
    reply(status="done", request="wrong-request" if mode == "mismatch" else path)
''')
    monkeypatch.setattr(dubbing, "ROOT", tmp_path)
    settings = replace(Settings(), cosyvoice_python=sys.executable)
    return dubbing.CosyVoiceSession(settings, tmp_path, timeout=1)


def test_multiple_requests_share_one_process_and_close_cleanly(session, tmp_path):
    requests = [tmp_path / "one.json", tmp_path / "two.json"]
    with session as voice:
        for path in requests:
            path.write_text("{}")
            voice.synthesize(path)
        pid = voice.process.pid
    assert all((tmp_path / (path.name + ".handled")).read_text() == str(pid) for path in requests)
    assert session.process.poll() == 0
    assert not session.reader.is_alive()
    assert session.log.closed
    log = (tmp_path / "cosyvoice.log").read_text()
    assert "startup output" in log and "worker warning" in log


@pytest.mark.parametrize("mode", ["error", "exit", "timeout", "malformed", "mismatch"])
def test_failed_requests_stop_process_and_reader(session, tmp_path, mode):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"mode": mode}))
    with pytest.raises(DubbingError), session as voice:
        voice.synthesize(request)
    assert session.process.poll() is not None
    assert not session.reader.is_alive()
    assert session.log.closed


def test_failed_process_start_closes_log(session):
    session.settings = replace(session.settings, cosyvoice_python="/missing/python")
    with pytest.raises(DubbingError, match="無法啟動"), session:
        pass
    assert session.log.closed


def _make_custom_session(tmp_path, monkeypatch, body, timeout=5):
    worker = tmp_path / "cosyvoice_worker.py"
    prefix = repr(cosyvoice_protocol.RESPONSE_PREFIX)
    worker.write_text(
        "import json, os, signal, subprocess, sys, time\n"
        f"PREFIX = {prefix}\n"
        "def reply(**data):\n"
        "    print(PREFIX + json.dumps(data), flush=True)\n"
        + body,
        encoding="utf-8",
    )
    monkeypatch.setattr(dubbing, "ROOT", tmp_path)
    settings = replace(Settings(), cosyvoice_python=sys.executable)
    return dubbing.CosyVoiceSession(settings, tmp_path, timeout=timeout)


def test_startup_error_after_ready_and_exit_is_reported_before_send_error(tmp_path, monkeypatch):
    session = _make_custom_session(
        tmp_path,
        monkeypatch,
        'reply(status="ready")\n'
        'reply(status="error", error="post-ready failure")\n'
        'sys.exit(1)\n',
    )
    request = tmp_path / "req.json"
    request.write_text("{}")
    with pytest.raises(DubbingError) as exc_info, session as voice:
        voice.process.wait(timeout=5)
        voice.synthesize(request)
    assert "CosyVoice 執行失敗" in str(exc_info.value)
    assert "post-ready failure" in str(exc_info.value)
    assert "無法傳送 CosyVoice 工作" not in str(exc_info.value)
    assert not session.reader.is_alive()
    assert session.log.closed


def test_protocol_error_between_rounds_is_reported_instead_of_send_error(tmp_path, monkeypatch):
    session = _make_custom_session(
        tmp_path,
        monkeypatch,
        'reply(status="ready")\n'
        'line = sys.stdin.readline()\n'
        'path = json.loads(line)["request"]\n'
        'reply(status="done", request=path)\n'
        'reply(status="error", error="between-round failure")\n'
        'sys.exit(1)\n',
    )
    req1, req2 = tmp_path / "one.json", tmp_path / "two.json"
    req1.write_text("{}")
    req2.write_text("{}")
    with pytest.raises(DubbingError) as exc_info, session as voice:
        voice.synthesize(req1)
        voice.process.wait(timeout=5)
        voice.synthesize(req2)
    assert "CosyVoice 執行失敗" in str(exc_info.value)
    assert "between-round failure" in str(exc_info.value)
    assert "無法傳送 CosyVoice 工作" not in str(exc_info.value)
    assert not session.reader.is_alive()
    assert session.log.closed


def test_delayed_exit_after_stdin_close_reports_worker_exit_and_log(tmp_path, monkeypatch):
    import time

    marker = tmp_path / "stdin-closed"
    session = _make_custom_session(
        tmp_path,
        monkeypatch,
        'reply(status="ready")\n'
        'line = sys.stdin.readline()\n'
        'path = json.loads(line)["request"]\n'
        'reply(status="done", request=path)\n'
        'os.close(0)\n'
        f'open({str(marker)!r}, "w").write("1")\n'
        'time.sleep(0.25)\n'
        'print("delayed fatal error", file=sys.stderr, flush=True)\n'
        'sys.exit(4)\n',
        timeout=5,
    )
    req1, req2 = tmp_path / "one.json", tmp_path / "two.json"
    req1.write_text("{}")
    req2.write_text("{}")
    with pytest.raises(DubbingError) as exc_info, session as voice:
        voice.synthesize(req1)
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        voice.synthesize(req2)
    assert "CosyVoice 工作程序已結束" in str(exc_info.value)
    assert "delayed fatal error" in str(exc_info.value)
    assert not session.reader.is_alive()
    assert session.log.closed


def test_exit_with_grandchild_holding_stdout_falls_back_without_long_hang(tmp_path, monkeypatch):
    import os
    import signal
    import time

    pid_file = tmp_path / "grandchild.pid"
    session = _make_custom_session(
        tmp_path,
        monkeypatch,
        'reply(status="ready")\n'
        'line = sys.stdin.readline()\n'
        'path = json.loads(line)["request"]\n'
        'reply(status="done", request=path)\n'
        'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.DEVNULL, stdout=sys.stdout)\n'
        f'open({str(pid_file)!r}, "w").write(str(child.pid))\n'
        'sys.exit(5)\n',
        timeout=20,
    )
    req1, req2 = tmp_path / "one.json", tmp_path / "two.json"
    req1.write_text("{}")
    req2.write_text("{}")
    with session as voice:
        try:
            voice.synthesize(req1)
            voice.process.wait(timeout=5)
            started = time.monotonic()
            with pytest.raises(DubbingError, match="無法傳送 CosyVoice 工作"):
                voice.synthesize(req2)
            elapsed = time.monotonic() - started
            assert elapsed < 10
        finally:
            if pid_file.exists():
                child_pid = int(pid_file.read_text())
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    assert not session.reader.is_alive()
    assert session.log.closed


def test_send_error_is_never_masked_as_success_when_done_is_already_queued(tmp_path, monkeypatch):
    session = _make_custom_session(
        tmp_path,
        monkeypatch,
        'reply(status="ready")\n'
        'line = sys.stdin.readline()\n'
        'path = json.loads(line)["request"]\n'
        'reply(status="done", request=path)\n'
        'for _ in sys.stdin:\n'
        '    pass\n',
    )

    class BrokenStdin:
        def write(self, _data):
            raise OSError("broken pipe")

        def flush(self):
            raise OSError("broken pipe")

        def close(self):
            pass

    req1, req2 = tmp_path / "one.json", tmp_path / "two.json"
    req1.write_text("{}")
    req2.write_text("{}")
    with session as voice:
        voice.synthesize(req1)
        real_stdin = voice.process.stdin
        voice.process.kill()
        voice.process.wait(timeout=5)
        voice.reader.join(timeout=5)
        while not voice.responses.empty():
            voice.responses.get_nowait()
        voice.responses.put(json.dumps({"status": "done", "request": str(req2.resolve())}))
        voice.process.stdin = BrokenStdin()
        try:
            with pytest.raises(DubbingError, match="無法傳送 CosyVoice 工作"):
                voice.synthesize(req2)
        finally:
            voice.process.stdin = real_stdin
    assert not session.reader.is_alive()
    assert session.log.closed


def test_closed_stdin_value_error_is_wrapped_as_dubbing_error(session, tmp_path):
    req1, req2 = tmp_path / "one.json", tmp_path / "two.json"
    req1.write_text("{}")
    req2.write_text("{}")
    with pytest.raises(DubbingError, match="CosyVoice 工作程序已結束"), session as voice:
        voice.synthesize(req1)
        voice.process.stdin.close()
        voice.synthesize(req2)
    assert not session.reader.is_alive()
    assert session.log.closed
