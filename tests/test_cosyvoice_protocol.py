"""Run the real cosyvoice_worker.py --serve against fake torch / CosyVoice modules."""

import ast
import io
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import cosyvoice_protocol as protocol
import cosyvoice_worker
import dubbing
from dubbing_common import DubbingError, Settings

FAKE_MODULES = {
    "torch.py": '''__version__ = "fake"
class cuda:
    is_available = staticmethod(lambda: False)
def cat(chunks, dim):
    return [x for chunk in chunks for x in chunk]
''',
    "torchaudio.py": '''import wave
class functional:
    resample = staticmethod(lambda speech, src, dst: speech)
def save(path, speech, rate, encoding, bits_per_sample):
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(int(x).to_bytes(2, "little", signed=True) for x in speech))
''',
    "cosyvoice/__init__.py": "",
    "cosyvoice/cli/__init__.py": "",
    "cosyvoice/cli/cosyvoice.py": '''from types import SimpleNamespace
class Samples(list):
    def cpu(self):
        return self
class AutoModel:
    sample_rate = 24000
    def __init__(self, model_dir):
        self.frontend = SimpleNamespace(spk2info={}, speech_tokenizer_session=object())
    def add_zero_shot_spk(self, text, ref, spk):
        self.frontend.spk2info[spk] = {}
    def inference_cross_lingual(self, text, ref, stream=False, **kw):
        if "FAIL" in text:
            raise RuntimeError("fake failure")
        yield {"tts_speech": Samples([1000, -1000] * 2400)}
''',
}


@pytest.fixture
def fake_cosyvoice_root(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    root = tmp_path / "fake_root"
    for name, source in FAKE_MODULES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(source)
    return root


def make_session(tmp_path, fake_root):
    settings = replace(Settings(), cosyvoice_python=sys.executable,
                       cosyvoice_root=fake_root, cosyvoice_model=tmp_path)
    return dubbing.CosyVoiceSession(settings, tmp_path, timeout=30)


def write_request(folder, target="Hello", reference="ref.wav"):
    folder.mkdir(exist_ok=True)
    request = folder / protocol.REQUEST_NAME
    request.write_text(json.dumps({"reference": reference, "segments": [
        {"id": 1, "target": target}, {"id": 2, "target": target}]}, ensure_ascii=False), encoding="utf-8")
    return request


def test_real_worker_serves_requests_with_protocol_files(tmp_path, fake_cosyvoice_root):
    session = make_session(tmp_path, fake_cosyvoice_root)
    folders = [tmp_path / "a", tmp_path / "b"]
    with session as voice:
        for folder in folders:
            voice.synthesize(write_request(folder))
    for folder in folders:
        for segment_id in (1, 2):
            assert dubbing.wav_info(folder / protocol.speech_name(segment_id)) > 0
    phases = [json.loads(line)["phase"] for line in (tmp_path / protocol.TIMING_NAME).read_text().splitlines()]
    assert phases.count("speech") == 4
    assert phases.count("model_load") == 1
    assert session.process.returncode == 0


def test_real_worker_failure_is_reported_by_session(tmp_path, fake_cosyvoice_root):
    session = make_session(tmp_path, fake_cosyvoice_root)
    with pytest.raises(DubbingError, match="fake failure"), session as voice:
        voice.synthesize(write_request(tmp_path / "a", target="FAIL"))
    assert session.process.poll() is not None
    assert not session.reader.is_alive()


def test_response_prefix_has_one_definition(tmp_path, monkeypatch, fake_cosyvoice_root):
    app = tmp_path / "app"
    app.mkdir()
    shutil.copy(dubbing.ROOT / "cosyvoice_worker.py", app / "cosyvoice_worker.py")
    source = (dubbing.ROOT / "cosyvoice_protocol.py").read_text(encoding="utf-8")
    assert "DUBBING_RESPONSE " in source
    (app / "cosyvoice_protocol.py").write_text(source.replace("DUBBING_RESPONSE ", "CHANGED_PREFIX "), encoding="utf-8")
    monkeypatch.setattr(dubbing, "ROOT", app)
    monkeypatch.setattr(protocol, "RESPONSE_PREFIX", "CHANGED_PREFIX ")
    session = make_session(tmp_path, fake_cosyvoice_root)
    with session as voice:
        voice.synthesize(write_request(tmp_path / "a"))
    assert dubbing.wav_info(tmp_path / "a" / protocol.speech_name(1)) > 0


def test_protocol_module_has_no_torch_dependency_and_uses_conservative_syntax(tmp_path):
    source = (dubbing.ROOT / "cosyvoice_protocol.py").read_text(encoding="utf-8")
    ast.parse(source, filename="cosyvoice_protocol.py", feature_version=(3, 8))
    trap = tmp_path / "trap"
    trap.mkdir()
    (trap / "torch.py").write_text('raise AssertionError("torch must not be imported")\n', encoding="utf-8")
    code = (
        f"import sys; sys.path[:0] = [{str(trap)!r}, {str(dubbing.ROOT)!r}]; "
        "import cosyvoice_protocol; assert 'torch' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    for removed in ("RESPONSE_PREFIX", "reply", "timed_phase"):
        assert not hasattr(cosyvoice_worker, removed)


def test_protocol_request_and_reply_round_trip_with_unicode_and_errors(monkeypatch, tmp_path):
    request_path = tmp_path / "測試 影片" / protocol.REQUEST_NAME
    encoded = protocol.format_request(request_path)
    assert encoded.endswith("\n") and encoded.count("\n") == 1
    decoded = protocol.read_request(encoded)
    assert isinstance(decoded, Path) and decoded == request_path
    with pytest.raises(json.JSONDecodeError):
        protocol.read_request("not-json\n")
    with pytest.raises(KeyError):
        protocol.read_request("{}\n")

    flushed = []

    class TrackingBuffer(io.StringIO):
        def flush(self):
            flushed.append(True)
            super().flush()

    buf = TrackingBuffer()
    protocol.reply(buf, "done", request=str(request_path), note="完成")
    assert flushed
    line = buf.getvalue()
    assert "完成" in line
    payload = protocol.parse_reply(line)
    assert json.loads(payload) == {"status": "done", "request": str(request_path), "note": "完成"}
    assert protocol.parse_reply("normal log\n") is None
    assert protocol.parse_reply(" " + line) is None
    assert protocol.parse_reply("") is None

    monkeypatch.setattr(protocol, "RESPONSE_PREFIX", "ALT_PREFIX ")
    assert protocol.parse_reply(line) is None
    alt_buf = io.StringIO()
    protocol.reply(alt_buf, "ready")
    assert json.loads(protocol.parse_reply(alt_buf.getvalue())) == {"status": "ready"}


def test_timed_phase_records_success_error_and_none_path(tmp_path, capsys):
    timings = tmp_path / protocol.TIMING_NAME
    with protocol.timed_phase(timings, "shorten", attempt=1, note="縮句"):
        pass
    with pytest.raises(ValueError, match="boom"):
        with protocol.timed_phase(timings, "speech", segment_id=2):
            raise ValueError("boom")
    with protocol.timed_phase(None, "no_file", ok=True):
        pass

    file_records = [json.loads(line) for line in timings.read_text(encoding="utf-8").splitlines()]
    assert [r["phase"] for r in file_records] == ["shorten", "speech"]
    assert file_records[0]["note"] == "縮句" and file_records[0]["seconds"] >= 0
    assert file_records[1]["segment_id"] == 2 and file_records[1]["seconds"] >= 0

    stderr_lines = capsys.readouterr().err.splitlines()
    assert len(stderr_lines) == 3
    assert all(line.startswith("TIMING ") for line in stderr_lines)
    stderr_records = [json.loads(line[len("TIMING "):]) for line in stderr_lines]
    assert [r["phase"] for r in stderr_records] == ["shorten", "speech", "no_file"]
    assert stderr_records[2]["ok"] is True


def test_real_worker_rejects_mismatched_reference_in_same_session(tmp_path, fake_cosyvoice_root):
    session = make_session(tmp_path, fake_cosyvoice_root)
    with pytest.raises(DubbingError, match="same reference voice"), session as voice:
        voice.synthesize(write_request(tmp_path / "a", reference="ref-a.wav"))
        voice.synthesize(write_request(tmp_path / "b", reference="ref-b.wav"))
    assert session.process.poll() is not None
    assert not session.reader.is_alive()
    assert session.log.closed


def test_real_worker_handles_unicode_paths_and_redirects_worker_stdout_to_log(tmp_path, fake_cosyvoice_root):
    session = make_session(tmp_path, fake_cosyvoice_root)
    folder = tmp_path / "配音 測試"
    with session as voice:
        voice.synthesize(write_request(folder, target="你好，世界"))
    assert dubbing.wav_info(folder / protocol.speech_name(1)) > 0
    assert dubbing.wav_info(folder / protocol.speech_name(2)) > 0
    log = (tmp_path / protocol.LOG_NAME).read_text(encoding="utf-8")
    assert "Generated segment 1" in log
    assert "TIMING " in log


@pytest.mark.parametrize("extra", [[], ["--serve"], ["--check"]])
def test_real_worker_rejects_positional_request(tmp_path, fake_cosyvoice_root, extra):
    folder = tmp_path / "single"
    request = write_request(folder, target="Standalone")
    timings = tmp_path / protocol.TIMING_NAME
    result = subprocess.run(
        [sys.executable, str(dubbing.ROOT / "cosyvoice_worker.py"), str(request),
         "--root", str(fake_cosyvoice_root), "--model", str(tmp_path), "--timings", str(timings), *extra],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
    assert str(request) in result.stderr
    assert protocol.RESPONSE_PREFIX not in result.stdout
    assert not list(folder.glob("speech-*.wav"))
    assert not timings.exists()


def test_real_worker_requires_a_mode(tmp_path, fake_cosyvoice_root):
    result = subprocess.run(
        [sys.executable, str(dubbing.ROOT / "cosyvoice_worker.py"),
         "--root", str(fake_cosyvoice_root), "--model", str(tmp_path)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2
    assert "--check" in result.stderr
    assert "--serve" in result.stderr


def run_real_worker(fake_root: Path, model: Path, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(dubbing.ROOT / "cosyvoice_worker.py"),
         "--root", str(fake_root), "--model", str(model), *flags],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
    )


def cosyvoice_dependency_check(fake_root: Path, model: Path) -> tuple:
    """Run the main program's own health check, which calls the real worker with --check."""
    settings = replace(Settings(), cosyvoice_python=sys.executable, cosyvoice_root=fake_root,
                       cosyvoice_model=model, whisper_model=str(model))
    checks = {label: (ok, detail) for label, ok, detail in dubbing.check_environment(settings, online=False)}
    return checks["CosyVoice 依賴"]


def test_environment_check_accepts_real_worker_without_loading_weights(tmp_path, fake_cosyvoice_root):
    with (fake_cosyvoice_root / "cosyvoice/cli/cosyvoice.py").open("a", encoding="utf-8") as module:
        module.write('def refuse(self, model_dir):\n'
                     '    raise AssertionError("weights loaded")\n'
                     'AutoModel.__init__ = refuse\n')
    ok, detail = cosyvoice_dependency_check(fake_cosyvoice_root, tmp_path)
    assert ok, detail
    assert detail.startswith("CosyVoice imports OK")
    assert protocol.RESPONSE_PREFIX not in detail


def test_real_worker_check_failure_is_reported_without_protocol_lines(tmp_path, fake_cosyvoice_root):
    (fake_cosyvoice_root / "cosyvoice/cli/cosyvoice.py").write_text(
        'raise ImportError("missing dependency")\n', encoding="utf-8")
    result = run_real_worker(fake_cosyvoice_root, tmp_path, "--check")
    assert result.returncode != 0
    assert "missing dependency" in result.stderr
    assert protocol.RESPONSE_PREFIX not in result.stdout
    ok, detail = cosyvoice_dependency_check(fake_cosyvoice_root, tmp_path)
    assert not ok
    assert "missing dependency" in detail


def test_real_worker_check_with_serve_only_checks_and_keeps_stdout_clean(tmp_path, fake_cosyvoice_root):
    timings = tmp_path / protocol.TIMING_NAME
    result = run_real_worker(fake_cosyvoice_root, tmp_path, "--check", "--serve", "--timings", str(timings))
    assert result.returncode == 0, result.stderr
    assert "imports OK" in result.stderr
    assert result.stdout == ""
    phases = [json.loads(line)["phase"] for line in timings.read_text(encoding="utf-8").splitlines()]
    assert "model_load" not in phases


def test_real_worker_startup_error_is_reported_by_session(tmp_path, fake_cosyvoice_root):
    (fake_cosyvoice_root / "cosyvoice/cli/cosyvoice.py").write_text(
        'class AutoModel:\n'
        '    def __init__(self, model_dir):\n'
        '        raise RuntimeError("model dir corrupt")\n',
        encoding="utf-8",
    )
    session = make_session(tmp_path, fake_cosyvoice_root)
    with pytest.raises(DubbingError, match="model dir corrupt"), session as voice:
        voice.synthesize(write_request(tmp_path / "a"))
    assert session.process.poll() is not None
    assert not session.reader.is_alive()
    assert session.log.closed


def test_real_worker_startup_error_after_process_exit_is_still_reported(tmp_path, fake_cosyvoice_root):
    (fake_cosyvoice_root / "cosyvoice/cli/cosyvoice.py").write_text(
        'class AutoModel:\n'
        '    def __init__(self, model_dir):\n'
        '        raise RuntimeError("model dir corrupt")\n',
        encoding="utf-8",
    )
    session = make_session(tmp_path, fake_cosyvoice_root)
    with pytest.raises(DubbingError, match="model dir corrupt"), session as voice:
        voice.process.wait(timeout=15)
        voice.synthesize(write_request(tmp_path / "a"))
    assert not session.reader.is_alive()
    assert session.log.closed


def test_real_worker_startup_exit_without_protocol_error_reports_log(tmp_path, fake_cosyvoice_root):
    (fake_cosyvoice_root / "cosyvoice/cli/cosyvoice.py").write_text(
        'import sys\n'
        'print("fatal native crash", file=sys.stderr, flush=True)\n'
        'sys.exit(2)\n',
        encoding="utf-8",
    )
    session = make_session(tmp_path, fake_cosyvoice_root)
    with pytest.raises(DubbingError) as exc_info, session as voice:
        voice.process.wait(timeout=15)
        voice.synthesize(write_request(tmp_path / "a"))
    assert "CosyVoice 工作程序已結束" in str(exc_info.value)
    assert "fatal native crash" in str(exc_info.value)
    assert not session.reader.is_alive()
    assert session.log.closed


def test_real_worker_crash_between_rounds_reports_exit_and_log(tmp_path, fake_cosyvoice_root):
    session = make_session(tmp_path, fake_cosyvoice_root)
    with pytest.raises(DubbingError) as exc_info, session as voice:
        voice.synthesize(write_request(tmp_path / "a"))
        voice.process.kill()
        voice.process.wait(timeout=5)
        voice.synthesize(write_request(tmp_path / "b"))
    assert "CosyVoice 工作程序已結束" in str(exc_info.value)
    assert "Generated segment 2" in str(exc_info.value)
    assert not session.reader.is_alive()
    assert session.log.closed


def test_synthesize_reports_send_error_when_stdin_fails_on_live_worker(tmp_path, fake_cosyvoice_root):
    session = make_session(tmp_path, fake_cosyvoice_root)
    session.timeout = 2

    class BrokenStdin:
        def write(self, _data):
            raise OSError("pipe error")

        def flush(self):
            raise OSError("pipe error")

        def close(self):
            pass

    with session as voice:
        voice.synthesize(write_request(tmp_path / "a"))
        real_stdin = voice.process.stdin
        voice.process.stdin = BrokenStdin()
        try:
            assert voice.process.poll() is None
            with pytest.raises(DubbingError, match="無法傳送 CosyVoice 工作"):
                voice.synthesize(write_request(tmp_path / "b"))
        finally:
            voice.process.stdin = real_stdin
    assert not session.reader.is_alive()
    assert session.log.closed
