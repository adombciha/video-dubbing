import array
import copy
import io
import json
import math
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import wave
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import cosyvoice_protocol as protocol
import dubbing as d
import translation
from dubbing_common import DubbingError, Segment, Settings
from fake_ollama import FakeOllama


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("test reached real urllib.request.urlopen; pass Settings(ollama_opener=FakeOllama(...))")
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def make_wav(path, seconds, amplitude=1500):
    samples = array.array("h", (int(amplitude * math.sin(2 * math.pi * 220 * n / d.SAMPLE_RATE))
                               for n in range(round(seconds * d.SAMPLE_RATE))))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, d.SAMPLE_RATE, 0, "NONE", "not compressed"))
        target.writeframes(samples.tobytes())
    return path


@pytest.fixture
def job(tmp_path):
    video, audio = tmp_path / "original.mp4", tmp_path / "original.wav"
    video.write_bytes(b"original video")
    make_wav(audio, 4)
    return d.Job(tmp_path, video, audio, 4, "zh", "en", [
        Segment(1, 0.5, 1.5, "產品售價 100 元。", "The product costs 100 dollars."),
        Segment(2, 2.5, 3.5, "按一下開始。", "Press Start."),
    ])


def translation_response(rows):
    return {"message": {"content": json.dumps({"segments": rows})}}


def chat_reply(rows, done_reason=None):
    reply = translation_response(rows)
    return reply if done_reason is None else {**reply, "done_reason": done_reason}


@pytest.fixture
def fake_cosyvoice_session(monkeypatch):
    def unset(request):
        raise AssertionError("set fake_cosyvoice_session.synthesize first")

    fake = SimpleNamespace(synthesize=unset)

    class Session:
        def __init__(self, settings, folder):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def synthesize(self, request):
            fake.synthesize(request)

    monkeypatch.setattr(d, "CosyVoiceSession", Session)
    return fake


def test_translations_preserve_ids_and_release_ollama(job):
    fake = FakeOllama(translation_response([{"id": 1, "text": " Price: $100. "}, {"id": 2, "text": "Press Start."}]))
    translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert [s.target for s in job.segments] == ["Price: $100.", "Press Start."]
    payload = fake.chat_payloads[-1]
    assert payload["keep_alive"] == 0
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"]["temperature"] == 0
    shape = payload["format"]["properties"]["segments"]
    assert shape["minItems"] == shape["maxItems"] == 2
    assert shape["items"]["properties"]["id"]["enum"] == [1, 2]
    assert "numbers" in payload["messages"][0]["content"]
    assert [r["id"] for r in json.loads(payload["messages"][1]["content"])] == [1, 2]


@pytest.mark.parametrize("rows", [
    [{"id": 1, "text": "first"}],
    [{"id": 1, "text": "first"}, {"id": 1, "text": "duplicate"}],
    [{"id": 2, "text": "second"}, {"id": 1, "text": "first"}],
    [{"id": 1, "text": "first"}, {"id": 2, "text": " "}],
    [{"id": True, "text": "boolean"}, {"id": 2, "text": "second"}],
    [{"id": 1, "text": "first"}, {"id": 2, "text": 123}],
    None,
])
def test_bad_translation_never_partially_applies(job, rows):
    before = [s.target for s in job.segments]
    reply = translation_response(rows)
    fake = FakeOllama(reply, reply)
    with pytest.raises(DubbingError, match="缺段"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert [s.target for s in job.segments] == before


def test_reverse_translation_uses_taiwan_traditional_chinese(job):
    fake = FakeOllama(translation_response([{"id": 1, "text": "售價 100 元。"}, {"id": 2, "text": "按開始。"}]))
    translation.translate_segments(job.segments, "zh", Settings(ollama_opener=fake))
    assert "繁體中文（臺灣用語）" in fake.chat_payloads[-1]["messages"][0]["content"]


def test_invalid_translation_retries_once_then_applies_complete_batch(job):
    fake = FakeOllama(
        translation_response([{"id": 1, "text": "partial"}]),
        translation_response([{"id": 1, "text": "Complete first"}, {"id": 2, "text": "Complete second"}]),
    )

    def opener(request, timeout=None):
        if fake.chat_payloads:  # second chat call
            assert [s.target for s in job.segments] == ["The product costs 100 dollars.", "Press Start."]
        return fake(request, timeout)

    translation.translate_segments(job.segments, "en", Settings(ollama_opener=opener))
    assert len(fake.chat_payloads) == 2
    assert "segment count" in fake.chat_payloads[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == ["Complete first", "Complete second"]


def test_answer_truncated_detects_length_done_reason():
    assert translation.answer_truncated({"done_reason": "length"}) is True
    assert translation.answer_truncated({"done_reason": "stop"}) is False
    assert translation.answer_truncated({}) is False
    assert translation.answer_truncated([]) is False
    assert translation.answer_truncated(None) is False


def test_truncated_translation_retries_even_when_json_parses(job):
    fake = FakeOllama(
        chat_reply([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}], done_reason="length"),
        chat_reply([{"id": 1, "text": "Whole A"}, {"id": 2, "text": "Whole B"}], done_reason="stop"),
    )

    def opener(request, timeout=None):
        if fake.chat_payloads:  # second chat call
            assert [s.target for s in job.segments] == ["The product costs 100 dollars.", "Press Start."]
        return fake(request, timeout)

    translation.translate_segments(job.segments, "en", Settings(ollama_opener=opener))
    assert len(fake.chat_payloads) == 2
    assert "answer truncated" in fake.chat_payloads[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == ["Whole A", "Whole B"]


def test_truncated_translation_twice_raises_without_applying(job):
    before = [s.target for s in job.segments]
    cut = chat_reply([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}], done_reason="length")
    fake = FakeOllama(cut, cut)
    with pytest.raises(DubbingError, match="answer truncated"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert [s.target for s in job.segments] == before


@pytest.mark.parametrize("response", [
    "length",
    123,
    {"done_reason": None},
    {"done_reason": ""},
    {"done_reason": "LENGTH"},
    {"done_reason": True},
])
def test_answer_truncated_handles_non_dict_and_non_length_values(response):
    assert translation.answer_truncated(response) is False


def test_truncated_answer_prioritizes_truncation_over_malformed_or_missing_content(job):
    before = [s.target for s in job.segments]
    fake = FakeOllama(
        {"done_reason": "length"},
        {"message": {"content": '{"segments": ['}, "done_reason": "length"},
    )
    with pytest.raises(DubbingError, match="answer truncated"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert "answer truncated" in fake.chat_payloads[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == before


def test_think_fallback_then_truncated_answer_raises_after_two_calls(job):
    before = [s.target for s in job.segments]
    fake = FakeOllama(
        (400, "model does not support thinking"),
        chat_reply([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}], done_reason="length"),
    )
    with pytest.raises(DubbingError, match="answer truncated"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert fake.chat_payloads[0]["think"] is False and "think" not in fake.chat_payloads[1]
    assert [s.target for s in job.segments] == before


def test_repeat_limit_then_truncated_answer_raises_after_two_calls(job):
    before = [s.target for s in job.segments]
    fake = FakeOllama(
        (500, "prediction aborted, token repeat limit reached"),
        chat_reply([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}], done_reason="length"),
    )
    with pytest.raises(DubbingError, match="answer truncated"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert fake.chat_payloads[1]["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert [s.target for s in job.segments] == before


def test_truncated_answer_then_repeat_limit_raises_after_two_calls(job):
    before = [s.target for s in job.segments]
    fake = FakeOllama(
        chat_reply([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}], done_reason="length"),
        (500, "prediction aborted, token repeat limit reached"),
    )
    with pytest.raises(DubbingError, match="token repeat limit reached"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert "answer truncated" in fake.chat_payloads[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == before


def test_truncated_retry_does_not_leak_prompt_to_next_batch():
    segments = [Segment(n, n, n + 0.5, str(n)) for n in range(1, 15)]
    batch1 = [{"id": n, "text": f"t{n}"} for n in range(1, 13)]
    batch2 = [{"id": n, "text": f"t{n}"} for n in range(13, 15)]
    fake = FakeOllama(
        chat_reply(batch1, done_reason="length"),
        chat_reply(batch1, done_reason="stop"),
        chat_reply(batch2, done_reason="stop"),
    )
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 3
    assert "answer truncated" in fake.chat_payloads[1]["messages"][0]["content"]
    assert "answer truncated" not in fake.chat_payloads[2]["messages"][0]["content"]
    assert [s.target for s in segments] == [f"t{n}" for n in range(1, 15)]


def test_invalid_translation_stops_after_two_calls(job):
    empty = translation_response([])
    fake = FakeOllama(empty, empty)
    with pytest.raises(DubbingError, match="已重試一次"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2


def test_unsupported_thinking_falls_back_without_disabling_validation(job):
    fake = FakeOllama(
        (400, "model does not support thinking"),
        translation_response([{"id": 1, "text": "First"}, {"id": 2, "text": "Second"}]),
    )
    translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert fake.chat_payloads[0]["think"] is False and "think" not in fake.chat_payloads[1]
    assert fake.chat_payloads[0]["format"] == fake.chat_payloads[1]["format"]
    assert [s.target for s in job.segments] == ["First", "Second"]


def ollama_error(message, code, *, with_cause=True):
    error = DubbingError(message)
    if with_cause:
        error.__cause__ = urllib.error.HTTPError("http://localhost:11434/api/chat", code, "err", None, None)
    return error


def test_classify_ollama_error_detects_think_and_repeat():
    assert translation.classify_ollama_error(ollama_error("HTTP 400: model does not support thinking", 400)) == "think_unsupported"
    assert translation.classify_ollama_error(ollama_error("HTTP 500: prediction aborted, Token Repeat Limit Reached", 500)) == "repeat_limit"
    assert translation.classify_ollama_error(ollama_error("HTTP 500: think failed", 500)) is None
    assert translation.classify_ollama_error(ollama_error("HTTP 400: repeat limit", 400)) is None
    assert translation.classify_ollama_error(ollama_error("model does not support thinking", 400, with_cause=False)) is None
    assert translation.classify_ollama_error(ollama_error("token repeat limit reached", 500, with_cause=False)) is None
    assert translation.classify_ollama_error(ollama_error("HTTP 404: think not found", 404)) is None


def test_repeat_limit_retries_batch_once_with_repeat_penalty(job):
    fake = FakeOllama(
        (500, "prediction aborted, token repeat limit reached"),
        translation_response([{"id": 1, "text": "First"}, {"id": 2, "text": "Second"}]),
    )
    translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert [s.target for s in job.segments] == ["First", "Second"]
    assert fake.chat_payloads[0]["options"] == {"temperature": 0}
    assert fake.chat_payloads[1]["options"]["repeat_penalty"] == 1.1
    assert fake.chat_payloads[1]["options"]["temperature"] == 0.2


def test_repeat_limit_twice_raises_without_applying(job):
    before = [s.target for s in job.segments]
    repeat = (500, "token repeat limit reached")
    fake = FakeOllama(repeat, repeat)
    with pytest.raises(DubbingError):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert [s.target for s in job.segments] == before


@pytest.mark.parametrize(("raised", "expected"), [
    (lambda: urllib.error.HTTPError("http://localhost:11434/api/chat", 400, "Bad Request", {}, io.BytesIO(b'{"error":"MODEL DOES NOT SUPPORT THINKING"}')), "think_unsupported"),
    (lambda: urllib.error.HTTPError("http://localhost:11434/api/chat", 500, "Server Error", {}, io.BytesIO(b'{"error":"prediction aborted, token repeat limit reached"}')), "repeat_limit"),
    (lambda: urllib.error.HTTPError("http://localhost:11434/api/chat", 500, "Server Error", {}, io.BytesIO(b'{"error":"repeat limit"}')), None),
    (lambda: urllib.error.URLError("token repeat limit reached"), None),
])
def test_classify_ollama_error_with_real_ollama_request_errors(monkeypatch, raised, expected):
    def urlopen(*args, **kwargs):
        raise raised()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(DubbingError) as exc_info:
        translation.ollama_request(Settings(), "/api/chat", {"model": "test"})
    assert translation.classify_ollama_error(exc_info.value) == expected


def test_think_fallback_then_repeat_limit_raises_after_two_calls(job):
    before = [s.target for s in job.segments]
    fake = FakeOllama(
        (400, "model does not support thinking"),
        (500, "prediction aborted, token repeat limit reached"),
    )
    with pytest.raises(DubbingError, match="token repeat limit reached"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert fake.chat_payloads[0]["think"] is False and "think" not in fake.chat_payloads[1]
    assert fake.chat_payloads[1]["options"] == {"temperature": 0}
    assert [s.target for s in job.segments] == before


def test_unrelated_ollama_error_does_not_retry_translation(job):
    before = [s.target for s in job.segments]
    fake = FakeOllama((500, "model runner stopped"))
    with pytest.raises(DubbingError, match="model runner stopped"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 1
    assert [s.target for s in job.segments] == before


def test_repeat_limit_retry_does_not_leak_to_next_batch_or_mutate_shared_options():
    segments = [Segment(n, n, n + 0.5, str(n)) for n in range(1, 15)]
    original_retry_options = dict(translation.REPEAT_RETRY_OPTIONS)
    batch1 = [{"id": n, "text": f"t{n}"} for n in range(1, 13)]
    batch2 = [{"id": n, "text": f"t{n}"} for n in range(13, 15)]
    fake = FakeOllama(
        (500, "prediction aborted, token repeat limit reached"),
        translation_response(batch1),
        translation_response(batch2),
    )
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 3
    assert fake.chat_payloads[1]["think"] is False
    assert fake.chat_payloads[1]["format"] == fake.chat_payloads[0]["format"]
    assert fake.chat_payloads[1]["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert fake.chat_payloads[2]["options"] == {"temperature": 0}
    assert translation.REPEAT_RETRY_OPTIONS == original_retry_options
    assert segments[-1].target == "t14"


def test_max_text_chars_boundary_in_translation_and_edits(job):
    assert translation.MAX_TEXT_CHARS == 4000
    at_limit = "a" * translation.MAX_TEXT_CHARS
    over_limit = "a" * (translation.MAX_TEXT_CHARS + 1)

    fake = FakeOllama(translation_response([{"id": 1, "text": at_limit}, {"id": 2, "text": "ok"}]))
    translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    schema_text = fake.chat_payloads[-1]["format"]["properties"]["segments"]["items"]["properties"]["text"]
    assert schema_text["maxLength"] == translation.MAX_TEXT_CHARS
    assert job.segments[0].target == at_limit

    over_reply = translation_response([{"id": 1, "text": over_limit}, {"id": 2, "text": "ok"}])
    with pytest.raises(DubbingError, match="excessive text"):
        translation.translate_segments(job.segments, "en", Settings(ollama_opener=FakeOllama(over_reply, over_reply)))
    assert job.segments[0].target == at_limit

    d.apply_edits(job, [["1", "", at_limit, at_limit], ["2", "", "第二句", "second"]])
    assert job.segments[0].source == at_limit and job.segments[0].target == at_limit

    for bad_rows in (
        [["1", "", over_limit, "ok"], ["2", "", "第二句", "second"]],
        [["1", "", "ok", over_limit], ["2", "", "第二句", "second"]],
    ):
        with pytest.raises(DubbingError, match=f"原文及譯文各限 {translation.MAX_TEXT_CHARS} 字"):
            d.apply_edits(job, bad_rows)
        assert job.segments[0].source == at_limit and job.segments[0].target == at_limit


def test_translation_batches_keep_global_ids():
    segments = [Segment(n, n, n + 0.5, str(n)) for n in range(1, 15)]
    batch1 = [{"id": n, "text": f"translated {n}"} for n in range(1, 13)]
    batch2 = [{"id": n, "text": f"translated {n}"} for n in range(13, 15)]
    fake = FakeOllama(translation_response(batch1), translation_response(batch2))
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    calls = [[r["id"] for r in json.loads(p["messages"][1]["content"])] for p in fake.chat_payloads]
    assert calls == [list(range(1, 13)), [13, 14]]
    assert segments[-1].target == "translated 14"


@pytest.mark.parametrize("language", ["en", "zh"])
def test_shortening_uses_measured_duration_and_preserves_source_context(job, language):
    segment = job.segments[0]
    fake = FakeOllama(translation_response([{"id": 1, "text": "100"}]))
    previous = segment.target
    translation.translate_segments([segment], language, Settings(ollama_opener=fake), timing={
        1: {"seconds": 1, "previous_text": previous, "previous_seconds": 3},
    })
    payload = fake.chat_payloads[-1]
    row = json.loads(payload["messages"][1]["content"])[0]
    assert row["text"] == segment.source
    assert row["previous_text"] == previous
    assert row["seconds"] == 1 and row["previous_seconds"] == 3
    assert row["max_words" if language == "en" else "max_characters"] >= 1
    assert "essential facts" in payload["messages"][0]["content"]
    assert "actual speech" in payload["messages"][0]["content"]


@pytest.mark.parametrize("segments", [[], [Segment(1, 1, 0, "wrong")], [Segment(1, 0, float("nan"), "wrong")],
    [Segment(1, 0, 2, "one"), Segment(2, 1, 3, "two")], [Segment(2, 0, 1, "wrong")],
    [Segment(1, 0, 5, "long")], [Segment(1, 0, 1, " ")]])
def test_invalid_transcripts_are_rejected(segments):
    with pytest.raises(DubbingError):
        d.validate_segments(segments, 4)


def test_edits_are_validated_before_changing_job(job):
    rows = [["1", "display only", "修正原文", "New translation"], ["2", "display only", " ", "second"]]
    original = job.segments[0].source
    with pytest.raises(DubbingError):
        d.apply_edits(job, rows)
    assert job.segments[0].source == original
    rows[1][2] = "第二句"
    d.apply_edits(job, rows)
    assert job.segments[0].source == "修正原文"
    saved = json.loads((job.folder / "job.json").read_text())
    assert saved["segments"][0]["target"] == "New translation"


def test_reordered_edits_are_rejected(job):
    with pytest.raises(DubbingError, match="重排"):
        d.apply_edits(job, [["2", "", "second", "two"], ["1", "", "first", "one"]])


def test_assembly_places_all_speech_and_pads_silence(job, tmp_path):
    clips = [make_wav(tmp_path / "a.wav", 1), make_wav(tmp_path / "b.wav", 0.5)]
    output, ends = d.assemble_audio(job, clips, tmp_path, Settings())
    assert ends == [1.5, 3]
    with wave.open(str(output), "rb") as audio:
        assert audio.getnframes() == 4 * d.SAMPLE_RATE
        samples = array.array("h", audio.readframes(audio.getnframes()))
    assert not any(samples[:round(0.5 * d.SAMPLE_RATE)])
    assert any(samples[round(0.5 * d.SAMPLE_RATE):round(1.5 * d.SAMPLE_RATE)])
    assert not any(samples[round(1.5 * d.SAMPLE_RATE):round(2.5 * d.SAMPLE_RATE)])
    assert any(samples[round(2.5 * d.SAMPLE_RATE):3 * d.SAMPLE_RATE])
    assert not any(samples[3 * d.SAMPLE_RATE:])


def test_large_overflow_reports_all_segments_without_cutting(job, tmp_path):
    clips = [make_wav(tmp_path / "a.wav", 2.8), make_wav(tmp_path / "b.wav", 2)]
    with pytest.raises(DubbingError) as error:
        d.assemble_audio(job, clips, tmp_path, Settings())
    assert "第 1 段" in str(error.value) and "第 2 段" in str(error.value)
    assert not (tmp_path / "dubbed.wav").exists()
    assert d.wav_info(clips[0]) == round(2.8 * d.SAMPLE_RATE)


def test_small_overflow_speeds_up_only_when_needed(monkeypatch, job, tmp_path):
    clips = [make_wav(tmp_path / "a.wav", 2.15), make_wav(tmp_path / "b.wav", 0.5)]
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        make_wav(Path(command[-1]), 1.99)

    monkeypatch.setattr(d, "run_command", run)
    _, ends = d.assemble_audio(job, clips, tmp_path, Settings())
    assert len(calls) == 1
    speed = float(calls[0][calls[0].index("-af") + 1].split("=")[1])
    assert 1 < speed <= 1.2
    assert ends[0] == 2.49


def test_silent_or_empty_tts_is_rejected(tmp_path):
    for seconds in [0, 1]:
        with pytest.raises(DubbingError, match="靜音"):
            d.wav_info(make_wav(tmp_path / "silent.wav", seconds, amplitude=0))


def test_srt_matches_actual_voice_times(job, tmp_path):
    path = tmp_path / "translation.srt"
    job.segments[0].target = "Product\n\nname"
    d.write_srt(path, job.segments, [2.49, 3])
    text = path.read_text(encoding="utf-8-sig")
    assert "00:00:00,500 --> 00:00:02,490" in text
    assert "Product name" in text
    assert "00:00:02,500 --> 00:00:03,000" in text


@pytest.mark.parametrize("metadata", [
    {"streams": [{"codec_type": "video"}], "format": {"duration": "3"}},
    {"streams": [{"codec_type": "video"}, {"codec_type": "audio"}], "format": {"duration": "nan"}},
    {"streams": [{"codec_type": "video"}, {"codec_type": "audio"}], "format": {"duration": "301"}},
    {},
])
def test_video_validation_rejects_missing_audio_and_invalid_duration(monkeypatch, tmp_path, metadata):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"data")
    monkeypatch.setattr(d, "run_command", lambda *a, **k: json.dumps(metadata))
    with pytest.raises(DubbingError):
        d.probe_video(video, Settings())


def test_command_errors_and_timeout_are_actionable(monkeypatch):
    monkeypatch.setattr(d.subprocess, "run", Mock(side_effect=subprocess.TimeoutExpired(["ffmpeg"], 10)))
    with pytest.raises(DubbingError, match="超過 10 秒"):
        d.run_command(["ffmpeg"], timeout=10)
    monkeypatch.setattr(d.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=1, stderr="bad file", stdout="")))
    with pytest.raises(DubbingError, match="bad file"):
        d.run_command(["ffmpeg"])


def test_ollama_connection_failure_is_not_silently_ignored(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", Mock(side_effect=OSError("connection refused")))
    with pytest.raises(DubbingError, match="connection refused"):
        translation.ollama_request(Settings(), "/api/tags")


def test_ollama_http_error_preserves_server_detail(monkeypatch):
    error = urllib.error.HTTPError("http://localhost:11434/api/chat", 404, "Not Found", None,
                                   io.BytesIO(b'{"error":"model gemma4:latest not found"}'))
    monkeypatch.setattr(urllib.request, "urlopen", Mock(side_effect=error))
    with pytest.raises(DubbingError, match="HTTP 404.*gemma4:latest not found"):
        translation.ollama_request(Settings(), "/api/chat", {"model": "gemma4:latest"})


def test_prepare_stages_original_and_saves_both_languages(monkeypatch, tmp_path):
    original = tmp_path / "user's demo.MOV"
    original.write_bytes(b"never overwrite me")
    fake = FakeOllama(translation_response([{"id": 1, "text": "Hello"}]))
    settings = replace(Settings(), output_root=tmp_path / "jobs", ollama_opener=fake)
    monkeypatch.setattr(d, "probe_video", lambda *args: 4)

    def run(command, **kwargs):
        if "transcribe" in command:
            d.atomic_json(Path(command[4]), [{"id": 1, "start": 0.5, "end": 3.5, "source": "你好"}])
        else:
            make_wav(Path(command[-1]), 4)

    monkeypatch.setattr(d, "run_command", run)
    job = d.prepare_video(str(original), "中文 → 英文", settings)
    assert original.read_bytes() == b"never overwrite me"
    assert job.video != original and job.video.read_bytes() == original.read_bytes()
    assert (job.source_language, job.target_language) == ("zh", "en")
    assert json.loads((job.folder / "job.json").read_text())["segments"][0]["target"] == "Hello"


def test_prepare_translation_failure_keeps_the_recognized_job(monkeypatch, tmp_path):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    transcript = [{"id": n, "start": float(n), "end": n + 0.5, "source": f"第 {n} 句"} for n in range(1, 14)]
    fake = FakeOllama(translation_response([{"id": n, "text": f"Line {n}"} for n in range(1, 13)]),
                      (500, "model runner stopped"))
    settings = replace(Settings(), output_root=tmp_path / "jobs", ollama_opener=fake)
    monkeypatch.setattr(d, "probe_video", lambda *args: 20)

    def run(command, **kwargs):
        if "transcribe" in command:
            d.atomic_json(Path(command[4]), transcript)
        else:
            Path(command[-1]).write_bytes(b"audio")

    monkeypatch.setattr(d, "run_command", run)
    with pytest.raises(d.TranslationStepError, match="model runner stopped") as exc:
        d.prepare_video(str(original), "中文 → 英文", settings)
    job = exc.value.job
    sources = [item["source"] for item in transcript]
    targets = [f"Line {n}" for n in range(1, 13)] + [""]
    assert [segment.source for segment in job.segments] == sources
    assert [segment.target for segment in job.segments] == targets
    saved = json.loads((job.folder / "job.json").read_text(encoding="utf-8"))
    assert [segment["source"] for segment in saved["segments"]] == sources
    assert [segment["target"] for segment in saved["segments"]] == targets
    assert set(saved) == {field.name for field in fields(d.Job)}


def test_prepare_recognition_failure_carries_no_job(monkeypatch, tmp_path):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    settings = replace(Settings(), output_root=tmp_path / "jobs")
    monkeypatch.setattr(d, "probe_video", lambda *args: 4)

    def run(command, **kwargs):
        if "transcribe" in command:
            raise DubbingError("asr broke")

    monkeypatch.setattr(d, "run_command", run)
    with pytest.raises(DubbingError, match="asr broke") as exc:
        d.prepare_video(str(original), "中文 → 英文", settings)
    assert not isinstance(exc.value, d.TranslationStepError)


@pytest.mark.parametrize(
    ("opener_factory", "match"),
    [
        (lambda: Mock(side_effect=OSError("connection refused")), "connection refused"),
        (lambda: Mock(side_effect=TimeoutError("timed out")), "timed out"),
        (lambda: FakeOllama({"message": {"content": "not json"}}, {"message": {"content": "still not json"}}),
         "翻譯回傳缺段、重複或格式錯誤"),
        (lambda: FakeOllama({"done_reason": "length", "message": {"content": "{}"}},
                            {"done_reason": "length", "message": {"content": "{}"}}),
         "answer truncated"),
    ],
    ids=["connection-refused", "timeout", "two-invalid-json", "two-truncated"],
)
def test_prepare_first_batch_translation_failure_keeps_blank_targets(monkeypatch, tmp_path, opener_factory, match):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    transcript = [
        {"id": 1, "start": 0.5, "end": 1.5, "source": "第一句"},
        {"id": 2, "start": 2.0, "end": 3.0, "source": "第二句"},
    ]
    settings = replace(Settings(), output_root=tmp_path / "jobs", ollama_opener=opener_factory())
    monkeypatch.setattr(d, "probe_video", lambda *args: 4)

    def run(command, **kwargs):
        if "transcribe" in command:
            d.atomic_json(Path(command[4]), transcript)
        else:
            Path(command[-1]).write_bytes(b"audio")

    monkeypatch.setattr(d, "run_command", run)
    with pytest.raises(d.TranslationStepError, match=match) as exc:
        d.prepare_video(str(original), "中文 → 英文", settings)
    assert isinstance(exc.value.__cause__, DubbingError)
    job = exc.value.job
    assert [(s.source, s.target) for s in job.segments] == [("第一句", ""), ("第二句", "")]
    saved = json.loads((job.folder / "job.json").read_text(encoding="utf-8"))
    assert [(s["source"], s["target"]) for s in saved["segments"]] == [("第一句", ""), ("第二句", "")]


@pytest.mark.parametrize("stage", ["probe", "ffmpeg", "empty-transcript"])
def test_prepare_pre_translation_failures_never_raise_translation_step_error(monkeypatch, tmp_path, stage):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video")
    settings = replace(Settings(), output_root=tmp_path / "jobs")
    if stage == "probe":
        monkeypatch.setattr(d, "probe_video", Mock(side_effect=DubbingError("probe broke")))
    else:
        monkeypatch.setattr(d, "probe_video", lambda *args: 4)

    def run(command, **kwargs):
        if "transcribe" not in command:
            if stage == "ffmpeg":
                raise DubbingError("ffmpeg broke")
            Path(command[-1]).write_bytes(b"audio")
        else:
            d.atomic_json(Path(command[4]), [])

    monkeypatch.setattr(d, "run_command", run)
    with pytest.raises(DubbingError) as exc:
        d.prepare_video(str(original), "中文 → 英文", settings)
    assert not isinstance(exc.value, d.TranslationStepError)


def test_render_outputs_and_keeps_original_untouched(monkeypatch, job, tmp_path, fake_cosyvoice_session):
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").touch()
    settings = replace(Settings(), cosyvoice_model=model)
    before = job.video.read_bytes()
    commands = []

    def synthesize(path):
        for n in [1, 2]:
            make_wav(path.parent / f"speech-{n}.wav", 0.6)

    def run(command, **kwargs):
        commands.append(command)
        if command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            Path(command[-1]).write_bytes(b"rendered")

    fake_cosyvoice_session.synthesize = synthesize
    monkeypatch.setattr(d, "run_command", run)
    output, translated, source = d.render_job(job, None, settings)
    assert output.read_bytes() == b"rendered"
    assert translated.is_file() and source.is_file()
    assert job.video.read_bytes() == before
    mux = commands[-1]
    assert [mux[index + 1] for index, value in enumerate(mux) if value == "-map"] == ["0:v:0", "1:a:0"]
    assert mux[mux.index("-pix_fmt") + 1] == "yuv420p"
    assert mux[mux.index("-movflags") + 1] == "+faststart"


@pytest.mark.parametrize("durations", [[3, 1], [3, 3, 1], [3, 3, 3], [2.15, 1]])
def test_render_shortens_only_overflow_and_limits_retries(monkeypatch, job, tmp_path, durations, fake_cosyvoice_session):
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").touch()
    reply = translation_response([{"id": 1, "text": "Price: $100."}])
    fake = FakeOllama(*[reply] * (len(durations) - 1))
    settings = replace(Settings(), cosyvoice_model=model, ollama_opener=fake)
    job.save()
    before = copy.deepcopy(job.segments)
    saved = (job.folder / "job.json").read_bytes()
    requests = []

    def synthesize(path):
        request = json.loads(path.read_text())
        requests.append(request)
        for segment in request["segments"]:
            seconds = durations[len(requests) - 1] if segment["id"] == 1 else 0.6
            make_wav(path.parent / f"speech-{segment['id']}.wav", seconds)

    def run(command, **kwargs):
        if command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            Path(command[-1]).write_bytes(b"rendered")

    fake_cosyvoice_session.synthesize = synthesize
    monkeypatch.setattr(d, "run_command", run)
    if durations[-1] == 3:
        with pytest.raises(d.SpeechTimingError, match="兩輪"):
            d.render_job(job, None, settings)
        assert job.segments == before
        assert (job.folder / "job.json").read_bytes() == saved
        assert not list(job.folder.glob("render-*/dubbed.mp4"))
    else:
        output, subtitles, _ = d.render_job(job, None, settings)
        assert output.is_file()
        assert job.segments[0].target == "Price: $100."
        assert job.segments[1] == before[1]
        assert "Price: $100." in subtitles.read_text()
        assert json.loads((job.folder / "job.json").read_text())["segments"][0]["target"] == "Price: $100."
    assert len(requests) == len(durations)
    assert [segment["id"] for segment in requests[0]["segments"]] == [1, 2]
    assert all([segment["id"] for segment in request["segments"]] == [1] for request in requests[1:])
    assert len(fake.chat_payloads) == len(durations) - 1
    folder = next(job.folder.glob("render-*"))
    backup = json.loads((folder / "original-segments.json").read_text())
    assert [segment["target"] for segment in backup] == [segment.target for segment in before]
    assert d.wav_info(folder / "speech-1.wav") == round(durations[0] * d.SAMPLE_RATE)


@pytest.mark.parametrize("durations", [[3, 1], [3, 3, 3]])
def test_shorten_timing_is_written_by_main_program_only(monkeypatch, job, tmp_path, durations, fake_cosyvoice_session):
    assert d.TIMING_NAME != protocol.TIMING_NAME
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").touch()
    reply = translation_response([{"id": 1, "text": "Price: $100."}])
    fake = FakeOllama(*[reply] * (len(durations) - 1))
    settings = replace(Settings(), cosyvoice_model=model, ollama_opener=fake)
    requests = []

    def synthesize(path):
        request = json.loads(path.read_text())
        requests.append(request)
        for segment in request["segments"]:
            seconds = durations[len(requests) - 1] if segment["id"] == 1 else 0.6
            make_wav(path.parent / f"speech-{segment['id']}.wav", seconds)

    def run(command, **kwargs):
        if command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            Path(command[-1]).write_bytes(b"rendered")

    fake_cosyvoice_session.synthesize = synthesize
    monkeypatch.setattr(d, "run_command", run)
    if durations[-1] == 3:
        with pytest.raises(d.SpeechTimingError):
            d.render_job(job, None, settings)
    else:
        d.render_job(job, None, settings)
    folder = next(job.folder.glob("render-*"))
    records = [json.loads(line) for line in (folder / d.TIMING_NAME).read_text(encoding="utf-8").splitlines()]
    assert [r["phase"] for r in records] == ["shorten"] * (len(durations) - 1)
    assert [r["attempt"] for r in records] == list(range(1, len(durations)))
    assert not (folder / protocol.TIMING_NAME).exists()


@pytest.mark.parametrize("failure", ["translation", "speech", "mux"])
def test_failed_automatic_fitting_never_changes_user_translations(monkeypatch, job, tmp_path, failure, fake_cosyvoice_session):
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").touch()
    if failure == "translation":
        empty = translation_response([])
        fake = FakeOllama(empty, empty)
    else:
        fake = FakeOllama(translation_response([{"id": 1, "text": "Price: $100."}]))
    settings = replace(Settings(), cosyvoice_model=model, ollama_opener=fake)
    job.save()
    before = copy.deepcopy(job.segments)
    saved = (job.folder / "job.json").read_bytes()
    calls = []

    def synthesize(path):
        request = json.loads(path.read_text())
        calls.append(request)
        if len(calls) == 2 and failure == "speech":
            raise DubbingError("speech failed")
        for segment in request["segments"]:
            make_wav(path.parent / f"speech-{segment['id']}.wav",
                     3 if segment["id"] == 1 and len(calls) == 1 else 0.6)

    def run(command, **kwargs):
        if command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            raise DubbingError("mux failed")

    fake_cosyvoice_session.synthesize = synthesize
    monkeypatch.setattr(d, "run_command", run)
    with pytest.raises(DubbingError):
        d.render_job(job, None, settings)
    assert job.segments == before
    assert (job.folder / "job.json").read_bytes() == saved
    assert job.video.read_bytes() == b"original video"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe required")
@pytest.mark.parametrize("needs_shortening", [False, True])
def test_real_ffmpeg_timing_and_browser_compatible_mux(tmp_path, monkeypatch, needs_shortening, fake_cosyvoice_session):
    settings = Settings()
    video = tmp_path / "original.mp4"
    d.run_command([settings.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=4",
                   "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)])
    duration = d.probe_video(video, settings)
    job = d.Job(tmp_path, video, tmp_path / "original.wav", duration, "zh", "en", [
        Segment(1, 0.5, 1.5, "第一句", "First"), Segment(2, 2.5, 3.5, "第二句", "Second"),
    ])
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").touch()
    fake = FakeOllama(translation_response([{"id": 1, "text": "Short first"}]))
    settings = replace(settings, cosyvoice_model=model, ollama_opener=fake)
    reference = make_wav(tmp_path / "reference.wav", 3)
    real_run = d.run_command
    original_bytes = video.read_bytes()
    speech_requests = []

    def synthesize(path):
        segments = json.loads(path.read_text())["segments"]
        speech_requests.append([segment["id"] for segment in segments])
        for segment in segments:
            seconds = (3 if needs_shortening and len(speech_requests) == 1 else 2.1) if segment["id"] == 1 else 1
            make_wav(path.parent / f"speech-{segment['id']}.wav", seconds)

    fake_cosyvoice_session.synthesize = synthesize
    output, translation, source = d.render_job(job, str(reference), settings)
    assert abs(d.probe_video(output, settings) - duration) < 0.1
    with wave.open(str(output.parent / "dubbed.wav"), "rb") as result:
        assert result.getnframes() == round(duration * d.SAMPLE_RATE)
    metadata = json.loads(real_run([settings.ffprobe, "-v", "error", "-show_streams", "-of", "json", str(output)]))
    streams = {item["codec_type"]: item for item in metadata["streams"]}
    assert streams["video"]["codec_name"] == "h264" and streams["video"]["pix_fmt"] == "yuv420p"
    assert streams["audio"]["codec_name"] == "aac"
    assert translation.is_file() and source.is_file()
    assert video.read_bytes() == original_bytes
    assert speech_requests == ([[1, 2], [1]] if needs_shortening else [[1, 2]])
    if needs_shortening:
        assert "Short first" in translation.read_text()
        assert "第一句" in source.read_text()
        assert d.wav_info(output.parent / "speech-1.wav") == 3 * d.SAMPLE_RATE


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe required")
@pytest.mark.parametrize("offset", [0, 2])
def test_prepare_keeps_audio_start_offset(tmp_path, monkeypatch, offset):
    settings = replace(
        Settings(),
        output_root=tmp_path / "jobs",
        ollama_opener=FakeOllama(translation_response([{"id": 1, "text": "Hello"}])),
    )
    video = tmp_path / f"offset-{offset}.mp4"
    d.run_command([
        settings.ffmpeg, "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=4",
        "-itsoffset", str(offset), "-f", "lavfi", "-i", f"sine=frequency=440:duration={4 - offset}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video),
    ])
    real_run = d.run_command

    def run(command, **kwargs):
        if "transcribe" in command:
            d.atomic_json(Path(command[4]), [{"id": 1, "start": 2.5, "end": 3.5, "source": "你好"}])
            return ""
        return real_run(command, **kwargs)

    monkeypatch.setattr(d, "run_command", run)
    job = d.prepare_video(str(video), "中文 → 英文", settings)
    with wave.open(str(job.audio), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
        frames = audio.getnframes()
        samples = array.array("h", audio.readframes(frames))
    if sys.byteorder != "little":
        samples.byteswap()
    assert abs(frames / 16000 - 4) < 0.1
    first_sound = next(index for index, sample in enumerate(samples) if abs(sample) > 1000)
    assert abs(first_sound / 16000 - offset) < 0.1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe required")
@pytest.mark.parametrize("audio_input, audio_filter, output_options, seconds, sounding", [
    pytest.param(["-itsoffset", "1.5"], "atrim=end=4", [], 4, [(1.5, 4)], id="late-track-in-mkv"),
    pytest.param([], "atrim=end=2", [], 2, [(0, 2)], id="early-end-is-not-padded"),
    pytest.param([], "aselect='not(between(t,1,2))'", [], 4, [(0, 1), (2, 4)], id="gap-inside-track"),
    pytest.param([], "anull", ["-output_ts_offset", "10"], 4, [(0, 4)], id="whole-file-starts-late"),
])
def test_prepare_places_speech_on_the_picture_timeline(
    tmp_path, monkeypatch, audio_input, audio_filter, output_options, seconds, sounding,
):
    settings = replace(
        Settings(),
        output_root=tmp_path / "jobs",
        ollama_opener=FakeOllama(translation_response([{"id": 1, "text": "Hello"}])),
    )
    video = tmp_path / "timeline.mkv"
    d.run_command([
        settings.ffmpeg, "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=4",
        *audio_input, "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
        "-map", "0:v:0", "-map", "1:a:0", "-af", audio_filter,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", *output_options, str(video),
    ])
    real_run = d.run_command

    def run(command, **kwargs):
        if "transcribe" in command:
            d.atomic_json(Path(command[4]), [{"id": 1, "start": 0.5, "end": 1.5, "source": "你好"}])
            return ""
        return real_run(command, **kwargs)

    monkeypatch.setattr(d, "run_command", run)
    job = d.prepare_video(str(video), "中文 → 英文", settings)
    with wave.open(str(job.audio), "rb") as audio:
        samples = array.array("h", audio.readframes(audio.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    assert abs(len(samples) / 16000 - seconds) < 0.1
    # Loudness per 0.1 s block; blocks near an edge of the expected sound are ignored.
    for block in range(len(samples) // 1600):
        middle = (block + 0.5) * 0.1
        if any(abs(middle - edge) < 0.15 for span in sounding for edge in span):
            continue
        loud = max(map(abs, samples[block * 1600:(block + 1) * 1600])) > 1000
        assert loud == any(start < middle < end for start, end in sounding), f"at {middle:.2f} s"


def test_prepare_extracts_audio_on_the_video_timeline(monkeypatch, tmp_path):
    original = tmp_path / "demo.mp4"
    original.write_bytes(b"video bytes")
    fake = FakeOllama(translation_response([{"id": 1, "text": "Hello"}]))
    settings = replace(Settings(), output_root=tmp_path / "jobs", ollama_opener=fake)
    monkeypatch.setattr(d, "probe_video", lambda *args: 4)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "transcribe" in command:
            d.atomic_json(Path(command[4]), [{"id": 1, "start": 0.5, "end": 3.5, "source": "你好"}])
        else:
            make_wav(Path(command[-1]), 4)
        return ""

    monkeypatch.setattr(d, "run_command", run)
    d.prepare_video(str(original), "中文 → 英文", settings)
    extract = next(command for command in commands if "transcribe" not in command)
    assert extract[extract.index("-af") + 1] == "aresample=async=1:first_pts=0"
    assert extract[extract.index("-map") + 1] == "0:a:0"
    assert extract[extract.index("-ac") + 1] == "1"
    assert extract[extract.index("-ar") + 1] == "16000"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe required")
def test_real_corrupt_and_audio_free_videos_are_rejected(tmp_path):
    settings = Settings()
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real movie")
    with pytest.raises(DubbingError, match="執行失敗"):
        d.probe_video(corrupt, settings)
    silent = tmp_path / "no-audio.mp4"
    d.run_command([settings.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=160x120:d=1",
                   "-an", "-c:v", "libx264", str(silent)])
    with pytest.raises(DubbingError, match="聲音軌"):
        d.probe_video(silent, settings)


GOOD_ROWS = [{"id": 1, "text": "One"}, {"id": 2, "text": "Two"}]


def http_segments():
    return [Segment(1, 0, 1, "一"), Segment(2, 1, 2, "二")]


def test_translation_payload_modes_differ_only_in_mode_parameters():
    settings, schema = Settings(), {"type": "object"}
    file_mode = translation.translation_payload(settings, "sys", "user", keep_alive=0, schema=schema)
    live_mode = translation.translation_payload(settings, "sys", "user", keep_alive="3m", schema=schema,
                                      num_ctx=2048, num_predict=256)
    assert file_mode["keep_alive"] == 0 and live_mode["keep_alive"] == "3m"
    assert live_mode["options"] == {"temperature": 0, "num_ctx": 2048, "num_predict": 256}
    assert file_mode["options"] == {"temperature": 0}
    assert {**live_mode, "keep_alive": 0, "options": {"temperature": 0}} == file_mode
    assert file_mode["think"] is False
    assert "think" not in translation.translation_payload(settings, "sys", "user", keep_alive=0, disable_thinking=False)
    before = dict(translation.REPEAT_RETRY_OPTIONS)
    retry = translation.translation_payload(settings, "sys", "user", keep_alive=0, extra_options=translation.REPEAT_RETRY_OPTIONS)
    assert retry["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert translation.REPEAT_RETRY_OPTIONS == before
    assert "format" not in retry


def test_file_mode_think_400_over_http_disables_think_and_applies():
    fake = FakeOllama((400, "model does not support thinking"),
                      {"message": {"content": json.dumps({"segments": GOOD_ROWS})}})
    segments = http_segments()
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert "think" not in fake.chat_payloads[1]
    assert [s.target for s in segments] == ["One", "Two"]


def test_file_mode_repeat_500_over_http_retries_with_repeat_options():
    fake = FakeOllama((500, "prediction aborted, token repeat limit reached"),
                      {"message": {"content": json.dumps({"segments": GOOD_ROWS})}})
    segments = http_segments()
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    assert fake.chat_payloads[1]["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert [s.target for s in segments] == ["One", "Two"]


def test_file_mode_truncated_over_http_retries_and_never_applies_cut_answer():
    cut = {"message": {"content": json.dumps({"segments": [{"id": 1, "text": "cut"}, {"id": 2, "text": "off"}]})},
           "done_reason": "length"}
    good = {"message": {"content": json.dumps({"segments": GOOD_ROWS})}, "done_reason": "stop"}
    fake = FakeOllama(cut, good)
    segments = http_segments()
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    assert [s.target for s in segments] == ["One", "Two"]
    assert "answer truncated" in fake.chat_payloads[1]["messages"][0]["content"]

    segments = http_segments()
    with pytest.raises(DubbingError, match="answer truncated"):
        translation.translate_segments(segments, "en", Settings(ollama_opener=FakeOllama(cut, cut)))
    assert [s.target for s in segments] == ["", ""]


def test_default_settings_use_urllib_urlopen(monkeypatch):
    seen = Mock(return_value=io.BytesIO(b"{}"))
    monkeypatch.setattr(urllib.request, "urlopen", seen)
    assert translation.ollama_request(Settings(), "/api/tags") == {}
    seen.assert_called_once()


def test_settings_opener_ignored_by_eq_hash_repr_and_kept_by_replace():
    class UnhashableOpener:
        __hash__ = None

        def __call__(self, request, timeout=None):
            return io.BytesIO(b"{}")

    opener_a = FakeOllama()
    opener_b = UnhashableOpener()
    base = Settings()
    with_a = Settings(ollama_opener=opener_a)
    with_b = Settings(ollama_opener=opener_b)
    assert with_a == base == with_b
    assert hash(with_a) == hash(base) == hash(with_b)
    assert "ollama_opener" not in repr(with_a)
    updated = replace(with_a, ollama_model="custom:1b")
    assert updated.ollama_opener is opener_a
    assert updated.ollama_model == "custom:1b"
    assert Settings.from_env().ollama_opener is None


def test_translation_payload_returns_fresh_dicts_and_preserves_mode_options():
    settings = Settings(ollama_model="custom:7b")
    first = translation.translation_payload(
        settings, "sys", "user", keep_alive="3m", num_ctx=4096, num_predict=128,
        extra_options=translation.REPEAT_RETRY_OPTIONS,
    )
    assert first["model"] == "custom:7b"
    assert first["stream"] is False
    assert first["options"] == {"temperature": 0.2, "num_ctx": 4096, "num_predict": 128, "repeat_penalty": 1.1}

    first["options"]["temperature"] = 99
    first["messages"].append({"role": "assistant", "content": "mutated"})
    second = translation.translation_payload(settings, "sys", "user", keep_alive=0, num_ctx=0, num_predict=0)
    assert second["options"] == {"temperature": 0, "num_ctx": 0, "num_predict": 0}
    assert len(second["messages"]) == 2

    with pytest.raises(TypeError):
        translation.translation_payload(settings, "sys", "user", 0)


def test_ollama_request_validates_url_before_opener_and_wraps_opener_errors():
    fake = FakeOllama({"models": []})
    with pytest.raises(DubbingError, match="HTTP"):
        translation.ollama_request(Settings(ollama_url="ftp://localhost:11434", ollama_opener=fake), "/api/tags")
    assert fake.calls == []

    def fail(request, timeout=None):
        raise urllib.error.URLError("connection reset")

    with pytest.raises(DubbingError, match="connection reset"):
        translation.ollama_request(Settings(ollama_opener=fail), "/api/tags")


def test_fake_ollama_handles_ps_filters_chat_payloads_and_rejects_extra_calls():
    fake = FakeOllama({"models": [{"name": "m"}]})
    settings = Settings(ollama_opener=fake)
    assert translation.ollama_request(settings, "/api/ps", timeout=5) == {"models": []}
    assert translation.ollama_request(settings, "/api/tags", timeout=7) == {"models": [{"name": "m"}]}
    assert fake.calls == [("/api/ps", None, 5), ("/api/tags", None, 7)]
    assert fake.chat_payloads == []
    with pytest.raises(AssertionError, match="unexpected Ollama call"):
        translation.ollama_request(settings, "/api/chat", {"model": "m"})


def test_file_mode_think_400_resets_for_next_batch_over_http():
    segments = [Segment(n, n, n + 0.5, str(n)) for n in range(1, 14)]
    batch1 = [{"id": n, "text": f"t{n}"} for n in range(1, 13)]
    batch2 = [{"id": 13, "text": "t13"}]
    fake = FakeOllama(
        (400, "model does not support thinking"),
        {"message": {"content": json.dumps({"segments": batch1})}},
        {"message": {"content": json.dumps({"segments": batch2})}},
    )
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    payloads = fake.chat_payloads
    assert len(payloads) == 3
    assert payloads[0]["think"] is False
    assert "think" not in payloads[1]
    assert payloads[2]["think"] is False
    assert [s.target for s in segments] == [f"t{n}" for n in range(1, 14)]


def test_default_settings_are_refused_before_reaching_real_urlopen(job):
    before = [s.target for s in job.segments]
    with pytest.raises(AssertionError, match="real urllib.request.urlopen"):
        translation.translate_segments(job.segments, "en", Settings())
    assert [s.target for s in job.segments] == before


def test_file_mode_translation_posts_chat_to_configured_url_and_wraps_http_error(job):
    fake = FakeOllama((500, "model runner stopped"))
    settings = Settings(ollama_url="http://ollama.test:1234", ollama_opener=fake)
    with pytest.raises(DubbingError, match=r"Ollama HTTP 500（http://ollama\.test:1234）.*model runner stopped"):
        translation.translate_segments(job.segments, "en", settings)
    assert [path for path, _, _ in fake.calls] == ["/api/chat"]


def test_retry_after_invalid_reply_sends_same_batch_rows_both_times(job):
    fake = FakeOllama(
        translation_response([{"id": 1, "text": "only one"}]),
        translation_response([{"id": 1, "text": "A"}, {"id": 2, "text": "B"}]),
    )
    translation.translate_segments(job.segments, "en", Settings(ollama_opener=fake))
    first, second = fake.chat_payloads
    assert first["messages"][1] == second["messages"][1]
    assert first["messages"][0]["content"] != second["messages"][0]["content"]
    assert [s.target for s in job.segments] == ["A", "B"]
