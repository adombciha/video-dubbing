"""Run the real cosyvoice_worker.py --serve against fake torch / CosyVoice modules."""

import json
import shutil
import sys
from dataclasses import replace

import pytest

import cosyvoice_protocol as protocol
import dubbing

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
    settings = replace(dubbing.Settings(), cosyvoice_python=sys.executable,
                       cosyvoice_root=fake_root, cosyvoice_model=tmp_path)
    return dubbing.CosyVoiceSession(settings, tmp_path, timeout=30)


def write_request(folder, target="Hello"):
    folder.mkdir(exist_ok=True)
    request = folder / protocol.REQUEST_NAME
    request.write_text(json.dumps({"reference": "ref.wav", "segments": [
        {"id": 1, "target": target}, {"id": 2, "target": target}]}))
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
    with pytest.raises(dubbing.DubbingError, match="fake failure"), session as voice:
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
