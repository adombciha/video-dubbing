import array
import copy
import io
import json
import math
import shutil
import subprocess
import sys
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import cosyvoice_protocol as protocol
import dubbing as d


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
        d.Segment(1, 0.5, 1.5, "產品售價 100 元。", "The product costs 100 dollars."),
        d.Segment(2, 2.5, 3.5, "按一下開始。", "Press Start."),
    ])


def translation_response(rows):
    return {"message": {"content": json.dumps({"segments": rows})}}


@pytest.fixture
def fake_cosyvoice_session(monkeypatch):
    class Session:
        def __init__(self, settings, folder):
            self.settings = settings

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def synthesize(self, request):
            d.run_command([self.settings.cosyvoice_python, str(d.ROOT / "cosyvoice_worker.py"), str(request),
                           "--root", str(self.settings.cosyvoice_root), "--model", str(self.settings.cosyvoice_model)])

    monkeypatch.setattr(d, "CosyVoiceSession", Session)


def test_translations_preserve_ids_and_release_ollama(monkeypatch, job):
    request = Mock(return_value=translation_response([{"id": 1, "text": " Price: $100. "}, {"id": 2, "text": "Press Start."}]))
    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(job.segments, "en", d.Settings())
    assert [s.target for s in job.segments] == ["Price: $100.", "Press Start."]
    payload = request.call_args.args[2]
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
def test_bad_translation_never_partially_applies(monkeypatch, job, rows):
    before = [s.target for s in job.segments]
    monkeypatch.setattr(d, "ollama_request", lambda *a, **k: translation_response(rows))
    with pytest.raises(d.DubbingError, match="缺段"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert [s.target for s in job.segments] == before


def test_reverse_translation_uses_taiwan_traditional_chinese(monkeypatch, job):
    request = Mock(return_value=translation_response([{"id": 1, "text": "售價 100 元。"}, {"id": 2, "text": "按開始。"}]))
    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(job.segments, "zh", d.Settings())
    assert "繁體中文（臺灣用語）" in request.call_args.args[2]["messages"][0]["content"]


def test_invalid_translation_retries_once_then_applies_complete_batch(monkeypatch, job):
    requests = []

    def request(settings, endpoint, payload):
        requests.append(copy.deepcopy(payload))
        if len(requests) == 1:
            return translation_response([{"id": 1, "text": "partial"}])
        assert [s.target for s in job.segments] == ["The product costs 100 dollars.", "Press Start."]
        return translation_response([{"id": 1, "text": "Complete first"}, {"id": 2, "text": "Complete second"}])

    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(job.segments, "en", d.Settings())
    assert len(requests) == 2
    assert "segment count" in requests[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == ["Complete first", "Complete second"]


def test_answer_truncated_detects_length_done_reason():
    assert d.answer_truncated({"done_reason": "length"}) is True
    assert d.answer_truncated({"done_reason": "stop"}) is False
    assert d.answer_truncated({}) is False
    assert d.answer_truncated([]) is False
    assert d.answer_truncated(None) is False


def test_truncated_translation_retries_even_when_json_parses(monkeypatch, job):
    requests = []

    def request(settings, endpoint, payload):
        requests.append(copy.deepcopy(payload))
        if len(requests) == 1:
            return {**translation_response([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}]),
                    "done_reason": "length"}
        assert [s.target for s in job.segments] == ["The product costs 100 dollars.", "Press Start."]
        return {**translation_response([{"id": 1, "text": "Whole A"}, {"id": 2, "text": "Whole B"}]),
                "done_reason": "stop"}

    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(job.segments, "en", d.Settings())
    assert len(requests) == 2
    assert "answer truncated" in requests[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == ["Whole A", "Whole B"]


def test_truncated_translation_twice_raises_without_applying(monkeypatch, job):
    before = [s.target for s in job.segments]
    request = Mock(return_value={**translation_response([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}]),
                                 "done_reason": "length"})
    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="answer truncated"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert request.call_count == 2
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
    assert d.answer_truncated(response) is False


def test_truncated_answer_prioritizes_truncation_over_malformed_or_missing_content(monkeypatch, job):
    before = [s.target for s in job.segments]
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            return {"done_reason": "length"}
        return {"message": {"content": '{"segments": ['}, "done_reason": "length"}

    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="answer truncated"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert len(calls) == 2
    assert "answer truncated" in calls[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == before


def test_think_fallback_then_truncated_answer_raises_after_two_calls(monkeypatch, job):
    before = [s.target for s in job.segments]
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            raise ollama_error("HTTP 400: model does not support thinking", 400)
        return {**translation_response([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}]),
                "done_reason": "length"}

    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="answer truncated"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert len(calls) == 2
    assert calls[0]["think"] is False and "think" not in calls[1]
    assert [s.target for s in job.segments] == before


def test_repeat_limit_then_truncated_answer_raises_after_two_calls(monkeypatch, job):
    before = [s.target for s in job.segments]
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            raise ollama_error("HTTP 500: prediction aborted, token repeat limit reached", 500)
        return {**translation_response([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}]),
                "done_reason": "length"}

    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="answer truncated"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert len(calls) == 2
    assert calls[1]["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert [s.target for s in job.segments] == before


def test_truncated_answer_then_repeat_limit_raises_after_two_calls(monkeypatch, job):
    before = [s.target for s in job.segments]
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            return {**translation_response([{"id": 1, "text": "Cut A"}, {"id": 2, "text": "Cut B"}]),
                    "done_reason": "length"}
        raise ollama_error("HTTP 500: prediction aborted, token repeat limit reached", 500)

    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="token repeat limit reached"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert len(calls) == 2
    assert "answer truncated" in calls[1]["messages"][0]["content"]
    assert [s.target for s in job.segments] == before


def test_truncated_retry_does_not_leak_prompt_to_next_batch(monkeypatch):
    segments = [d.Segment(n, n, n + 0.5, str(n)) for n in range(1, 15)]
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        rows = json.loads(payload["messages"][1]["content"])
        response = translation_response([{"id": r["id"], "text": "t" + r["text"]} for r in rows])
        if len(calls) == 1:
            return {**response, "done_reason": "length"}
        return {**response, "done_reason": "stop"}

    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(segments, "en", d.Settings())
    assert len(calls) == 3
    assert "answer truncated" in calls[1]["messages"][0]["content"]
    assert "answer truncated" not in calls[2]["messages"][0]["content"]
    assert [s.target for s in segments] == [f"t{n}" for n in range(1, 15)]


def test_invalid_translation_stops_after_two_calls(monkeypatch, job):
    request = Mock(return_value=translation_response([]))
    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="已重試一次"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert request.call_count == 2


def test_unsupported_thinking_falls_back_without_disabling_validation(monkeypatch, job):
    calls = []
    error = d.DubbingError("HTTP 400: model does not support thinking")
    error.__cause__ = d.urllib.error.HTTPError("http://localhost:11434/api/chat", 400, "Bad Request", None, None)

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            raise error
        return translation_response([{"id": 1, "text": "First"}, {"id": 2, "text": "Second"}])

    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(job.segments, "en", d.Settings())
    assert calls[0]["think"] is False and "think" not in calls[1]
    assert calls[0]["format"] == calls[1]["format"]
    assert [s.target for s in job.segments] == ["First", "Second"]


def ollama_error(message, code, *, with_cause=True):
    error = d.DubbingError(message)
    if with_cause:
        error.__cause__ = d.urllib.error.HTTPError("http://localhost:11434/api/chat", code, "err", None, None)
    return error


def test_classify_ollama_error_detects_think_and_repeat():
    assert d.classify_ollama_error(ollama_error("HTTP 400: model does not support thinking", 400)) == "think_unsupported"
    assert d.classify_ollama_error(ollama_error("HTTP 500: prediction aborted, Token Repeat Limit Reached", 500)) == "repeat_limit"
    assert d.classify_ollama_error(ollama_error("HTTP 500: think failed", 500)) is None
    assert d.classify_ollama_error(ollama_error("HTTP 400: repeat limit", 400)) is None
    assert d.classify_ollama_error(ollama_error("model does not support thinking", 400, with_cause=False)) is None
    assert d.classify_ollama_error(ollama_error("token repeat limit reached", 500, with_cause=False)) is None
    assert d.classify_ollama_error(ollama_error("HTTP 404: think not found", 404)) is None


def test_repeat_limit_retries_batch_once_with_repeat_penalty(monkeypatch, job):
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            raise ollama_error("HTTP 500: prediction aborted, token repeat limit reached", 500)
        return translation_response([{"id": 1, "text": "First"}, {"id": 2, "text": "Second"}])

    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(job.segments, "en", d.Settings())
    assert len(calls) == 2
    assert [s.target for s in job.segments] == ["First", "Second"]
    assert calls[0]["options"] == {"temperature": 0}
    assert calls[1]["options"]["repeat_penalty"] == 1.1
    assert calls[1]["options"]["temperature"] == 0.2


def test_repeat_limit_twice_raises_without_applying(monkeypatch, job):
    before = [s.target for s in job.segments]
    request = Mock(side_effect=ollama_error("HTTP 500: token repeat limit reached", 500))
    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError):
        d.translate_segments(job.segments, "en", d.Settings())
    assert request.call_count == 2
    assert [s.target for s in job.segments] == before


@pytest.mark.parametrize(("raised", "expected"), [
    (lambda: d.urllib.error.HTTPError("http://localhost:11434/api/chat", 400, "Bad Request", {}, io.BytesIO(b'{"error":"MODEL DOES NOT SUPPORT THINKING"}')), "think_unsupported"),
    (lambda: d.urllib.error.HTTPError("http://localhost:11434/api/chat", 500, "Server Error", {}, io.BytesIO(b'{"error":"prediction aborted, token repeat limit reached"}')), "repeat_limit"),
    (lambda: d.urllib.error.HTTPError("http://localhost:11434/api/chat", 500, "Server Error", {}, io.BytesIO(b'{"error":"repeat limit"}')), None),
    (lambda: d.urllib.error.URLError("token repeat limit reached"), None),
])
def test_classify_ollama_error_with_real_ollama_request_errors(monkeypatch, raised, expected):
    def urlopen(*args, **kwargs):
        raise raised()

    monkeypatch.setattr(d.urllib.request, "urlopen", urlopen)
    with pytest.raises(d.DubbingError) as exc_info:
        d.ollama_request(d.Settings(), "/api/chat", {"model": "test"})
    assert d.classify_ollama_error(exc_info.value) == expected


def test_think_fallback_then_repeat_limit_raises_after_two_calls(monkeypatch, job):
    before = [s.target for s in job.segments]
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            raise ollama_error("HTTP 400: model does not support thinking", 400)
        raise ollama_error("HTTP 500: prediction aborted, token repeat limit reached", 500)

    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="token repeat limit reached"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert len(calls) == 2
    assert calls[0]["think"] is False and "think" not in calls[1]
    assert calls[1]["options"] == {"temperature": 0}
    assert [s.target for s in job.segments] == before


def test_unrelated_ollama_error_does_not_retry_translation(monkeypatch, job):
    before = [s.target for s in job.segments]
    request = Mock(side_effect=ollama_error("HTTP 500: model runner stopped", 500))
    monkeypatch.setattr(d, "ollama_request", request)
    with pytest.raises(d.DubbingError, match="model runner stopped"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert request.call_count == 1
    assert [s.target for s in job.segments] == before


def test_repeat_limit_retry_does_not_leak_to_next_batch_or_mutate_shared_options(monkeypatch):
    segments = [d.Segment(n, n, n + 0.5, str(n)) for n in range(1, 15)]
    original_retry_options = dict(d.REPEAT_RETRY_OPTIONS)
    calls = []

    def request(settings, endpoint, payload):
        calls.append(copy.deepcopy(payload))
        if len(calls) == 1:
            raise ollama_error("HTTP 500: prediction aborted, token repeat limit reached", 500)
        rows = json.loads(payload["messages"][1]["content"])
        return translation_response([{"id": r["id"], "text": "t" + r["text"]} for r in rows])

    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(segments, "en", d.Settings())
    assert len(calls) == 3
    assert calls[1]["think"] is False
    assert calls[1]["format"] == calls[0]["format"]
    assert calls[1]["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert calls[2]["options"] == {"temperature": 0}
    assert d.REPEAT_RETRY_OPTIONS == original_retry_options
    assert segments[-1].target == "t14"


def test_max_text_chars_boundary_in_translation_and_edits(monkeypatch, job):
    assert d.MAX_TEXT_CHARS == 4000
    at_limit = "a" * d.MAX_TEXT_CHARS
    over_limit = "a" * (d.MAX_TEXT_CHARS + 1)

    request = Mock(return_value=translation_response([{"id": 1, "text": at_limit}, {"id": 2, "text": "ok"}]))
    monkeypatch.setattr(d, "ollama_request", request)
    d.translate_segments(job.segments, "en", d.Settings())
    schema_text = request.call_args.args[2]["format"]["properties"]["segments"]["items"]["properties"]["text"]
    assert schema_text["maxLength"] == d.MAX_TEXT_CHARS
    assert job.segments[0].target == at_limit

    monkeypatch.setattr(d, "ollama_request", Mock(return_value=translation_response([{"id": 1, "text": over_limit}, {"id": 2, "text": "ok"}])))
    with pytest.raises(d.DubbingError, match="excessive text"):
        d.translate_segments(job.segments, "en", d.Settings())
    assert job.segments[0].target == at_limit

    d.apply_edits(job, [["1", "", at_limit, at_limit], ["2", "", "第二句", "second"]])
    assert job.segments[0].source == at_limit and job.segments[0].target == at_limit

    for bad_rows in (
        [["1", "", over_limit, "ok"], ["2", "", "第二句", "second"]],
        [["1", "", "ok", over_limit], ["2", "", "第二句", "second"]],
    ):
        with pytest.raises(d.DubbingError, match=f"原文及譯文各限 {d.MAX_TEXT_CHARS} 字"):
            d.apply_edits(job, bad_rows)
        assert job.segments[0].source == at_limit and job.segments[0].target == at_limit


def test_translation_batches_keep_global_ids(monkeypatch):
    segments = [d.Segment(n, n, n + 0.5, str(n)) for n in range(1, 15)]
    calls = []

    def response(settings, endpoint, payload):
        rows = json.loads(payload["messages"][1]["content"])
        calls.append([r["id"] for r in rows])
        return translation_response([{"id": r["id"], "text": "translated " + r["text"]} for r in rows])

    monkeypatch.setattr(d, "ollama_request", response)
    d.translate_segments(segments, "en", d.Settings())
    assert calls == [list(range(1, 13)), [13, 14]]
    assert segments[-1].target == "translated 14"


@pytest.mark.parametrize("language", ["en", "zh"])
def test_shortening_uses_measured_duration_and_preserves_source_context(monkeypatch, job, language):
    segment = job.segments[0]
    request = Mock(return_value=translation_response([{"id": 1, "text": "100"}]))
    monkeypatch.setattr(d, "ollama_request", request)
    previous = segment.target
    d.translate_segments([segment], language, d.Settings(), timing={
        1: {"seconds": 1, "previous_text": previous, "previous_seconds": 3},
    })
    payload = request.call_args.args[2]
    row = json.loads(payload["messages"][1]["content"])[0]
    assert row["text"] == segment.source
    assert row["previous_text"] == previous
    assert row["seconds"] == 1 and row["previous_seconds"] == 3
    assert row["max_words" if language == "en" else "max_characters"] >= 1
    assert "essential facts" in payload["messages"][0]["content"]
    assert "actual speech" in payload["messages"][0]["content"]


@pytest.mark.parametrize("segments", [[], [d.Segment(1, 1, 0, "wrong")], [d.Segment(1, 0, float("nan"), "wrong")],
    [d.Segment(1, 0, 2, "one"), d.Segment(2, 1, 3, "two")], [d.Segment(2, 0, 1, "wrong")],
    [d.Segment(1, 0, 5, "long")], [d.Segment(1, 0, 1, " ")]])
def test_invalid_transcripts_are_rejected(segments):
    with pytest.raises(d.DubbingError):
        d.validate_segments(segments, 4)


def test_edits_are_validated_before_changing_job(job):
    rows = [["1", "display only", "修正原文", "New translation"], ["2", "display only", " ", "second"]]
    original = job.segments[0].source
    with pytest.raises(d.DubbingError):
        d.apply_edits(job, rows)
    assert job.segments[0].source == original
    rows[1][2] = "第二句"
    d.apply_edits(job, rows)
    assert job.segments[0].source == "修正原文"
    saved = json.loads((job.folder / "job.json").read_text())
    assert saved["segments"][0]["target"] == "New translation"


def test_reordered_edits_are_rejected(job):
    with pytest.raises(d.DubbingError, match="重排"):
        d.apply_edits(job, [["2", "", "second", "two"], ["1", "", "first", "one"]])


def test_assembly_places_all_speech_and_pads_silence(job, tmp_path):
    clips = [make_wav(tmp_path / "a.wav", 1), make_wav(tmp_path / "b.wav", 0.5)]
    output, ends = d.assemble_audio(job, clips, tmp_path, d.Settings())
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
    with pytest.raises(d.DubbingError) as error:
        d.assemble_audio(job, clips, tmp_path, d.Settings())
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
    _, ends = d.assemble_audio(job, clips, tmp_path, d.Settings())
    assert len(calls) == 1
    speed = float(calls[0][calls[0].index("-af") + 1].split("=")[1])
    assert 1 < speed <= 1.2
    assert ends[0] == 2.49


def test_silent_or_empty_tts_is_rejected(tmp_path):
    for seconds in [0, 1]:
        with pytest.raises(d.DubbingError, match="靜音"):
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
    with pytest.raises(d.DubbingError):
        d.probe_video(video, d.Settings())


def test_command_errors_and_timeout_are_actionable(monkeypatch):
    monkeypatch.setattr(d.subprocess, "run", Mock(side_effect=subprocess.TimeoutExpired(["ffmpeg"], 10)))
    with pytest.raises(d.DubbingError, match="超過 10 秒"):
        d.run_command(["ffmpeg"], timeout=10)
    monkeypatch.setattr(d.subprocess, "run", Mock(return_value=SimpleNamespace(returncode=1, stderr="bad file", stdout="")))
    with pytest.raises(d.DubbingError, match="bad file"):
        d.run_command(["ffmpeg"])


def test_ollama_connection_failure_is_not_silently_ignored(monkeypatch):
    monkeypatch.setattr(d.urllib.request, "urlopen", Mock(side_effect=OSError("connection refused")))
    with pytest.raises(d.DubbingError, match="connection refused"):
        d.ollama_request(d.Settings(), "/api/tags")


def test_ollama_http_error_preserves_server_detail(monkeypatch):
    error = d.urllib.error.HTTPError("http://localhost:11434/api/chat", 404, "Not Found", None,
                                   io.BytesIO(b'{"error":"model gemma4:latest not found"}'))
    monkeypatch.setattr(d.urllib.request, "urlopen", Mock(side_effect=error))
    with pytest.raises(d.DubbingError, match="HTTP 404.*gemma4:latest not found"):
        d.ollama_request(d.Settings(), "/api/chat", {"model": "gemma4:latest"})


def test_prepare_stages_original_and_saves_both_languages(monkeypatch, tmp_path):
    original = tmp_path / "user's demo.MOV"
    original.write_bytes(b"never overwrite me")
    settings = replace(d.Settings(), output_root=tmp_path / "jobs")
    monkeypatch.setattr(d, "probe_video", lambda *args: 4)

    def run(command, **kwargs):
        if "transcribe" in command:
            d.atomic_json(Path(command[4]), [{"id": 1, "start": 0.5, "end": 3.5, "source": "你好"}])
        else:
            make_wav(Path(command[-1]), 4)

    monkeypatch.setattr(d, "run_command", run)
    monkeypatch.setattr(d, "ollama_request", lambda *a, **k: translation_response([{"id": 1, "text": "Hello"}]))
    job = d.prepare_video(str(original), "中文 → 英文", settings)
    assert original.read_bytes() == b"never overwrite me"
    assert job.video != original and job.video.read_bytes() == original.read_bytes()
    assert (job.source_language, job.target_language) == ("zh", "en")
    assert json.loads((job.folder / "job.json").read_text())["segments"][0]["target"] == "Hello"


def test_render_outputs_and_keeps_original_untouched(monkeypatch, job, tmp_path, fake_cosyvoice_session):
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").touch()
    settings = replace(d.Settings(), cosyvoice_model=model)
    before = job.video.read_bytes()
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "cosyvoice_worker.py" in command[1]:
            request_path = Path(command[2])
            for n in [1, 2]:
                make_wav(request_path.parent / f"speech-{n}.wav", 0.6)
        elif command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            Path(command[-1]).write_bytes(b"rendered")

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
    settings = replace(d.Settings(), cosyvoice_model=model)
    job.save()
    before = copy.deepcopy(job.segments)
    saved = (job.folder / "job.json").read_bytes()
    requests = []

    def run(command, **kwargs):
        if command[1] == str(d.ROOT / "cosyvoice_worker.py"):
            path = Path(command[2])
            request = json.loads(path.read_text())
            requests.append(request)
            for segment in request["segments"]:
                seconds = durations[len(requests) - 1] if segment["id"] == 1 else 0.6
                make_wav(path.parent / f"speech-{segment['id']}.wav", seconds)
        elif command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            Path(command[-1]).write_bytes(b"rendered")

    translate = Mock(return_value=translation_response([{"id": 1, "text": "Price: $100."}]))
    monkeypatch.setattr(d, "run_command", run)
    monkeypatch.setattr(d, "ollama_request", translate)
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
    assert translate.call_count == len(durations) - 1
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
    settings = replace(d.Settings(), cosyvoice_model=model)
    requests = []

    def run(command, **kwargs):
        if command[1] == str(d.ROOT / "cosyvoice_worker.py"):
            path = Path(command[2])
            request = json.loads(path.read_text())
            requests.append(request)
            for segment in request["segments"]:
                seconds = durations[len(requests) - 1] if segment["id"] == 1 else 0.6
                make_wav(path.parent / f"speech-{segment['id']}.wav", seconds)
        elif command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            Path(command[-1]).write_bytes(b"rendered")

    monkeypatch.setattr(d, "run_command", run)
    monkeypatch.setattr(d, "ollama_request", Mock(return_value=translation_response([{"id": 1, "text": "Price: $100."}])))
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
    settings = replace(d.Settings(), cosyvoice_model=model)
    job.save()
    before = copy.deepcopy(job.segments)
    saved = (job.folder / "job.json").read_bytes()
    calls = []

    def run(command, **kwargs):
        if command[1] == str(d.ROOT / "cosyvoice_worker.py"):
            path = Path(command[2])
            request = json.loads(path.read_text())
            calls.append(request)
            if len(calls) == 2 and failure == "speech":
                raise d.DubbingError("speech failed")
            for segment in request["segments"]:
                make_wav(path.parent / f"speech-{segment['id']}.wav",
                         3 if segment["id"] == 1 and len(calls) == 1 else 0.6)
        elif command[-1].endswith(".wav"):
            make_wav(Path(command[-1]), 3)
        else:
            raise d.DubbingError("mux failed")

    response = [] if failure == "translation" else [{"id": 1, "text": "Price: $100."}]
    monkeypatch.setattr(d, "run_command", run)
    monkeypatch.setattr(d, "ollama_request", Mock(return_value=translation_response(response)))
    with pytest.raises(d.DubbingError):
        d.render_job(job, None, settings)
    assert job.segments == before
    assert (job.folder / "job.json").read_bytes() == saved
    assert job.video.read_bytes() == b"original video"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and ffprobe required")
@pytest.mark.parametrize("needs_shortening", [False, True])
def test_real_ffmpeg_timing_and_browser_compatible_mux(tmp_path, monkeypatch, needs_shortening, fake_cosyvoice_session):
    settings = d.Settings()
    video = tmp_path / "original.mp4"
    d.run_command([settings.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=4",
                   "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)])
    duration = d.probe_video(video, settings)
    job = d.Job(tmp_path, video, tmp_path / "original.wav", duration, "zh", "en", [
        d.Segment(1, 0.5, 1.5, "第一句", "First"), d.Segment(2, 2.5, 3.5, "第二句", "Second"),
    ])
    model = tmp_path / "model"
    model.mkdir()
    (model / "cosyvoice3.yaml").touch()
    settings = replace(settings, cosyvoice_model=model)
    reference = make_wav(tmp_path / "reference.wav", 3)
    real_run = d.run_command
    original_bytes = video.read_bytes()
    speech_requests = []

    def synthesize_only(command, **kwargs):
        if len(command) > 1 and command[1] == str(d.ROOT / "cosyvoice_worker.py"):
            request_path = Path(command[2])
            segments = json.loads(request_path.read_text())["segments"]
            speech_requests.append([segment["id"] for segment in segments])
            for segment in segments:
                seconds = (3 if needs_shortening and len(speech_requests) == 1 else 2.1) if segment["id"] == 1 else 1
                make_wav(request_path.parent / f"speech-{segment['id']}.wav", seconds)
            return ""
        return real_run(command, **kwargs)

    monkeypatch.setattr(d, "run_command", synthesize_only)
    monkeypatch.setattr(d, "ollama_request", Mock(return_value=translation_response([{"id": 1, "text": "Short first"}])))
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
def test_real_corrupt_and_audio_free_videos_are_rejected(tmp_path):
    settings = d.Settings()
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a real movie")
    with pytest.raises(d.DubbingError, match="執行失敗"):
        d.probe_video(corrupt, settings)
    silent = tmp_path / "no-audio.mp4"
    d.run_command([settings.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=160x120:d=1",
                   "-an", "-c:v", "libx264", str(silent)])
    with pytest.raises(d.DubbingError, match="聲音軌"):
        d.probe_video(silent, settings)


# --- fake HTTP adapter (issue #1, part 4) ---
from fake_ollama import FakeOllama  # noqa: E402

GOOD_ROWS = [{"id": 1, "text": "One"}, {"id": 2, "text": "Two"}]


def http_segments():
    return [d.Segment(1, 0, 1, "一"), d.Segment(2, 1, 2, "二")]


def test_translation_payload_modes_differ_only_in_mode_parameters():
    settings, schema = d.Settings(), {"type": "object"}
    file_mode = d.translation_payload(settings, "sys", "user", keep_alive=0, schema=schema)
    live_mode = d.translation_payload(settings, "sys", "user", keep_alive="3m", schema=schema,
                                      num_ctx=2048, num_predict=256)
    assert file_mode["keep_alive"] == 0 and live_mode["keep_alive"] == "3m"
    assert live_mode["options"] == {"temperature": 0, "num_ctx": 2048, "num_predict": 256}
    assert file_mode["options"] == {"temperature": 0}
    assert {**live_mode, "keep_alive": 0, "options": {"temperature": 0}} == file_mode
    assert file_mode["think"] is False
    assert "think" not in d.translation_payload(settings, "sys", "user", keep_alive=0, disable_thinking=False)
    before = dict(d.REPEAT_RETRY_OPTIONS)
    retry = d.translation_payload(settings, "sys", "user", keep_alive=0, extra_options=d.REPEAT_RETRY_OPTIONS)
    assert retry["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert d.REPEAT_RETRY_OPTIONS == before
    assert "format" not in retry


def test_file_mode_think_400_over_http_disables_think_and_applies():
    fake = FakeOllama((400, "model does not support thinking"),
                      {"message": {"content": json.dumps({"segments": GOOD_ROWS})}})
    segments = http_segments()
    d.translate_segments(segments, "en", d.Settings(ollama_opener=fake))
    assert len(fake.chat_payloads) == 2
    assert "think" not in fake.chat_payloads[1]
    assert [s.target for s in segments] == ["One", "Two"]


def test_file_mode_repeat_500_over_http_retries_with_repeat_options():
    fake = FakeOllama((500, "prediction aborted, token repeat limit reached"),
                      {"message": {"content": json.dumps({"segments": GOOD_ROWS})}})
    segments = http_segments()
    d.translate_segments(segments, "en", d.Settings(ollama_opener=fake))
    assert fake.chat_payloads[1]["options"] == {"temperature": 0.2, "repeat_penalty": 1.1}
    assert [s.target for s in segments] == ["One", "Two"]


def test_file_mode_truncated_over_http_retries_and_never_applies_cut_answer():
    cut = {"message": {"content": json.dumps({"segments": [{"id": 1, "text": "cut"}, {"id": 2, "text": "off"}]})},
           "done_reason": "length"}
    good = {"message": {"content": json.dumps({"segments": GOOD_ROWS})}, "done_reason": "stop"}
    fake = FakeOllama(cut, good)
    segments = http_segments()
    d.translate_segments(segments, "en", d.Settings(ollama_opener=fake))
    assert [s.target for s in segments] == ["One", "Two"]
    assert "answer truncated" in fake.chat_payloads[1]["messages"][0]["content"]

    segments = http_segments()
    with pytest.raises(d.DubbingError, match="answer truncated"):
        d.translate_segments(segments, "en", d.Settings(ollama_opener=FakeOllama(cut, cut)))
    assert [s.target for s in segments] == ["", ""]


def test_default_settings_use_urllib_urlopen(monkeypatch):
    seen = Mock(return_value=io.BytesIO(b"{}"))
    monkeypatch.setattr(d.urllib.request, "urlopen", seen)
    assert d.ollama_request(d.Settings(), "/api/tags") == {}
    seen.assert_called_once()


def test_settings_opener_ignored_by_eq_hash_repr_and_kept_by_replace():
    class UnhashableOpener:
        __hash__ = None

        def __call__(self, request, timeout=None):
            return io.BytesIO(b"{}")

    opener_a = FakeOllama()
    opener_b = UnhashableOpener()
    base = d.Settings()
    with_a = d.Settings(ollama_opener=opener_a)
    with_b = d.Settings(ollama_opener=opener_b)
    assert with_a == base == with_b
    assert hash(with_a) == hash(base) == hash(with_b)
    assert "ollama_opener" not in repr(with_a)
    updated = replace(with_a, ollama_model="custom:1b")
    assert updated.ollama_opener is opener_a
    assert updated.ollama_model == "custom:1b"
    assert d.Settings.from_env().ollama_opener is None


def test_translation_payload_returns_fresh_dicts_and_preserves_mode_options():
    settings = d.Settings(ollama_model="custom:7b")
    first = d.translation_payload(
        settings, "sys", "user", keep_alive="3m", num_ctx=4096, num_predict=128,
        extra_options=d.REPEAT_RETRY_OPTIONS,
    )
    assert first["model"] == "custom:7b"
    assert first["stream"] is False
    assert first["options"] == {"temperature": 0.2, "num_ctx": 4096, "num_predict": 128, "repeat_penalty": 1.1}

    first["options"]["temperature"] = 99
    first["messages"].append({"role": "assistant", "content": "mutated"})
    second = d.translation_payload(settings, "sys", "user", keep_alive=0, num_ctx=0, num_predict=0)
    assert second["options"] == {"temperature": 0, "num_ctx": 0, "num_predict": 0}
    assert len(second["messages"]) == 2

    with pytest.raises(TypeError):
        d.translation_payload(settings, "sys", "user", 0)


def test_ollama_request_validates_url_before_opener_and_wraps_opener_errors():
    fake = FakeOllama({"models": []})
    with pytest.raises(d.DubbingError, match="HTTP"):
        d.ollama_request(d.Settings(ollama_url="ftp://localhost:11434", ollama_opener=fake), "/api/tags")
    assert fake.calls == []

    def fail(request, timeout=None):
        raise d.urllib.error.URLError("connection reset")

    with pytest.raises(d.DubbingError, match="connection reset"):
        d.ollama_request(d.Settings(ollama_opener=fail), "/api/tags")


def test_fake_ollama_handles_ps_filters_chat_payloads_and_rejects_extra_calls():
    fake = FakeOllama({"models": [{"name": "m"}]})
    settings = d.Settings(ollama_opener=fake)
    assert d.ollama_request(settings, "/api/ps", timeout=5) == {"models": []}
    assert d.ollama_request(settings, "/api/tags", timeout=7) == {"models": [{"name": "m"}]}
    assert fake.calls == [("/api/ps", None, 5), ("/api/tags", None, 7)]
    assert fake.chat_payloads == []
    with pytest.raises(AssertionError, match="unexpected Ollama call"):
        d.ollama_request(settings, "/api/chat", {"model": "m"})


def test_file_mode_think_400_resets_for_next_batch_over_http():
    segments = [d.Segment(n, n, n + 0.5, str(n)) for n in range(1, 14)]
    batch1 = [{"id": n, "text": f"t{n}"} for n in range(1, 13)]
    batch2 = [{"id": 13, "text": "t13"}]
    fake = FakeOllama(
        (400, "model does not support thinking"),
        {"message": {"content": json.dumps({"segments": batch1})}},
        {"message": {"content": json.dumps({"segments": batch2})}},
    )
    d.translate_segments(segments, "en", d.Settings(ollama_opener=fake))
    payloads = fake.chat_payloads
    assert len(payloads) == 3
    assert payloads[0]["think"] is False
    assert "think" not in payloads[1]
    assert payloads[2]["think"] is False
    assert [s.target for s in segments] == [f"t{n}" for n in range(1, 14)]
