import http.client
import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

import dubbing
import live_bar as live
import translation
from dubbing_common import DubbingError, Segment, Settings
from fake_ollama import FakeOllama

THINK = (400, "model does not support thinking")
REPEAT = (500, "prediction aborted, token repeat limit reached")


@pytest.fixture(autouse=True)
def no_real_ollama(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("test reached real urllib.request.urlopen; pass Settings(ollama_opener=FakeOllama(...))")
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def reply(content, **extra):
    return {"message": {"content": content}, **extra}


def request(fake, **options):
    options.setdefault("on_repeat_limit", lambda attempt: attempt)
    parse = options.pop("parse", json.loads)
    return translation.request_translation(
        Settings(ollama_opener=fake), "user", translation.TranslationAttempt("system", parse),
        keep_alive=0, invalid_message="bad answer ({reason})", **options)


def test_think_fallback_uses_the_only_retry_without_callback():
    fake = FakeOllama(THINK, REPEAT)
    on_repeat_limit = Mock()
    with pytest.raises(DubbingError, match="token repeat limit reached"):
        request(fake, on_repeat_limit=on_repeat_limit)
    assert len(fake.chat_payloads) == 2
    on_repeat_limit.assert_not_called()


def test_think_fallback_is_free_with_callback():
    fake = FakeOllama(THINK, REPEAT, reply('{"ok": 1}'))
    on_think_unsupported = Mock()
    assert request(fake, on_think_unsupported=on_think_unsupported) == {"ok": 1}
    on_think_unsupported.assert_called_once_with()
    assert len(fake.chat_payloads) == 3
    assert all("think" not in payload for payload in fake.chat_payloads[1:])


def test_think_error_after_think_is_off_is_raised():
    fake = FakeOllama(THINK, THINK)
    with pytest.raises(DubbingError, match="does not support thinking"):
        request(fake, on_think_unsupported=Mock())
    assert len(fake.chat_payloads) == 2

    fake = FakeOllama(THINK)
    with pytest.raises(DubbingError, match="does not support thinking"):
        request(fake, on_think_unsupported=Mock(), disable_thinking=False)
    assert len(fake.chat_payloads) == 1


def test_truncated_answer_is_reported_before_parsing():
    fake = FakeOllama(reply('{"ok": 1}', done_reason="length"))
    parse = Mock()
    with pytest.raises(DubbingError, match=r"bad answer \(answer truncated\)"):
        request(fake, parse=parse)
    parse.assert_not_called()
    assert len(fake.chat_payloads) == 1


def test_invalid_answer_retries_once_with_the_replacement_attempt():
    def on_invalid(attempt, exc):
        return replace(attempt, system=attempt.system + " fix it")

    fake = FakeOllama(reply("not json"), reply('{"ok": 1}'))
    assert request(fake, on_invalid=on_invalid) == {"ok": 1}
    assert fake.chat_payloads[1]["messages"][0]["content"] == "system fix it"

    fake = FakeOllama(reply("not json"), reply("still not json"))
    with pytest.raises(DubbingError, match="bad answer"):
        request(fake, on_invalid=on_invalid)
    assert len(fake.chat_payloads) == 2


def test_repeat_limit_retries_only_once():
    fake = FakeOllama(REPEAT, REPEAT)
    with pytest.raises(DubbingError, match="Ollama HTTP 500.*token repeat limit reached"):
        request(fake)
    assert len(fake.chat_payloads) == 2


def test_live_repeated_think_error_is_a_plain_failure_and_is_remembered():
    fake = FakeOllama(THINK, THINK)
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    with pytest.raises(DubbingError) as error:
        engine.translate("Hello")
    assert not isinstance(error.value, live.ChunkTranslationError)
    assert len(fake.chat_payloads) == 2
    assert engine.no_thinking is False


def test_live_failed_plain_retry_keeps_the_retry_error_as_cause():
    fake = FakeOllama(REPEAT, (500, "model runner stopped"))
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    with pytest.raises(live.ChunkTranslationError) as error:
        engine.translate("Hello")
    assert "model runner stopped" in str(error.value.__cause__)


def test_think_fallback_without_callback_blocks_invalid_answer_retry():
    fake = FakeOllama(THINK, reply("not json"))
    on_invalid = Mock()
    with pytest.raises(DubbingError, match="bad answer"):
        request(fake, on_invalid=on_invalid)
    assert len(fake.chat_payloads) == 2
    on_invalid.assert_not_called()


def test_think_fallback_with_callback_still_allows_invalid_answer_retry():
    fake = FakeOllama(THINK, reply("not json"), reply('{"ok": 1}'))
    on_think_unsupported = Mock()
    on_invalid = Mock(side_effect=lambda attempt, exc: replace(attempt, system=attempt.system + " retry"))
    assert request(fake, on_think_unsupported=on_think_unsupported, on_invalid=on_invalid) == {"ok": 1}
    on_think_unsupported.assert_called_once_with()
    assert on_invalid.call_count == 1
    assert len(fake.chat_payloads) == 3
    assert fake.chat_payloads[0]["think"] is False
    assert all("think" not in payload for payload in fake.chat_payloads[1:])
    assert fake.chat_payloads[2]["messages"][0]["content"] == "system retry"


def test_think_error_after_retry_respects_callback_mode():
    fake = FakeOllama(REPEAT, THINK)
    with pytest.raises(DubbingError, match="does not support thinking"):
        request(fake)
    assert len(fake.chat_payloads) == 2
    assert fake.chat_payloads[1]["think"] is False

    fake = FakeOllama(REPEAT, THINK, reply('{"ok": 1}'))
    on_think_unsupported = Mock()
    assert request(fake, on_think_unsupported=on_think_unsupported) == {"ok": 1}
    on_think_unsupported.assert_called_once_with()
    assert len(fake.chat_payloads) == 3
    assert fake.chat_payloads[1]["think"] is False
    assert "think" not in fake.chat_payloads[2]


def test_retry_budget_is_shared_between_repeat_limit_and_invalid_answer():
    on_invalid = Mock()
    fake = FakeOllama(REPEAT, reply("not json"))
    with pytest.raises(DubbingError, match="bad answer"):
        request(fake, on_invalid=on_invalid)
    assert len(fake.chat_payloads) == 2
    on_invalid.assert_not_called()

    on_repeat_limit = Mock()
    fake = FakeOllama(reply("not json"), REPEAT)
    with pytest.raises(DubbingError, match="token repeat limit reached"):
        request(fake, on_repeat_limit=on_repeat_limit, on_invalid=lambda attempt, exc: attempt)
    assert len(fake.chat_payloads) == 2
    on_repeat_limit.assert_not_called()


def test_replacement_attempt_updates_timeout_schema_options_and_parser():
    fake = FakeOllama(REPEAT, reply("  plain result  "))
    first = translation.TranslationAttempt("json system", json.loads, schema={"type": "object"}, timeout=45)
    replacement = translation.TranslationAttempt(
        "plain system", str.strip, schema=None, extra_options=translation.REPEAT_RETRY_OPTIONS, timeout=12,
    )
    result = translation.request_translation(
        Settings(ollama_opener=fake), "hello", first,
        keep_alive="3m", num_ctx=4096, num_predict=128, invalid_message="bad ({reason})",
        on_repeat_limit=lambda attempt: replacement,
    )
    assert result == "plain result"
    assert [timeout for _, _, timeout in fake.calls] == [45, 12]
    first_payload, retry_payload = fake.chat_payloads
    assert first_payload["format"] == {"type": "object"}
    assert "format" not in retry_payload
    assert retry_payload["keep_alive"] == "3m"
    assert retry_payload["options"] == {
        "temperature": translation.REPEAT_RETRY_OPTIONS["temperature"],
        "repeat_penalty": translation.REPEAT_RETRY_OPTIONS["repeat_penalty"],
        "num_ctx": 4096,
        "num_predict": 128,
    }


@pytest.mark.parametrize("bad_envelope", [{}, {"message": None}, {"message": {}}])
def test_malformed_response_envelope_reports_cause_or_retries(bad_envelope):
    fake = FakeOllama(bad_envelope)
    with pytest.raises(DubbingError, match="bad answer") as error:
        request(fake)
    assert isinstance(error.value.__cause__, (KeyError, TypeError))
    assert len(fake.chat_payloads) == 1

    fake = FakeOllama(bad_envelope, reply('{"ok": 1}'))
    seen = []
    assert request(fake, on_invalid=lambda attempt, exc: seen.append(exc) or attempt) == {"ok": 1}
    assert len(seen) == 1 and isinstance(seen[0], (KeyError, TypeError))
    assert len(fake.chat_payloads) == 2


def test_unrelated_ollama_error_invokes_no_callbacks():
    fake = FakeOllama((500, "model runner stopped"))
    on_repeat_limit, on_invalid, on_think_unsupported = Mock(), Mock(), Mock()
    with pytest.raises(DubbingError, match="model runner stopped"):
        request(
            fake,
            on_repeat_limit=on_repeat_limit,
            on_invalid=on_invalid,
            on_think_unsupported=on_think_unsupported,
        )
    assert len(fake.chat_payloads) == 1
    on_repeat_limit.assert_not_called()
    on_invalid.assert_not_called()
    on_think_unsupported.assert_not_called()


def test_file_mode_resets_thinking_on_next_batch_and_keeps_default_timeout():
    segments = [Segment(n, n, n + 0.5, f"src {n}") for n in range(1, 15)]
    batch1 = {"message": {"content": json.dumps({"segments": [{"id": n, "text": f"t{n}"} for n in range(1, 13)]})}}
    batch2 = {"message": {"content": json.dumps({"segments": [{"id": n, "text": f"t{n}"} for n in range(13, 15)]})}}
    fake = FakeOllama(THINK, batch1, batch2)
    translation.translate_segments(segments, "en", Settings(ollama_opener=fake))
    assert [s.target for s in segments] == [f"t{n}" for n in range(1, 15)]
    assert len(fake.chat_payloads) == 3
    assert fake.chat_payloads[0]["think"] is False
    assert "think" not in fake.chat_payloads[1]
    assert fake.chat_payloads[2]["think"] is False
    assert [timeout for path, _, timeout in fake.calls if path == "/api/chat"] == [180, 180, 180]


def test_parse_segment_translations_validates_and_strips():
    batch = [Segment(1, 0.0, 1.0, "a"), Segment(2, 1.0, 2.0, "b")]
    valid = json.dumps({"segments": [{"id": 1, "text": "  first  "}, {"id": 2, "text": "\tsecond\n"}]})
    assert translation.parse_segment_translations(valid, batch) == ["first", "second"]

    for payload, expected in (
        (json.dumps({"segments": [{"id": 1, "text": "only one"}]}), "segment count"),
        (json.dumps({"segments": "not a list"}), "segment count"),
        (json.dumps({"segments": [{"id": True, "text": "a"}, {"id": 2, "text": "b"}]}), "segment id"),
        (json.dumps({"segments": [{"id": 2, "text": "a"}, {"id": 1, "text": "b"}]}), "segment id"),
        (json.dumps({"segments": [{"id": 1, "text": "   "}, {"id": 2, "text": "b"}]}), "empty or excessive text"),
        (json.dumps({"segments": [{"id": 1, "text": "x" * (translation.MAX_TEXT_CHARS + 1)}, {"id": 2, "text": "b"}]}), "empty or excessive text"),
    ):
        with pytest.raises(ValueError, match=expected):
            translation.parse_segment_translations(payload, batch)


@pytest.mark.parametrize("bad_plain", ["   ", "", "x" * (translation.MAX_TEXT_CHARS + 1)])
def test_live_plain_retry_rejects_blank_or_oversized_text_as_chunk_error(bad_plain, caplog):
    fake = FakeOllama(REPEAT, reply(bad_plain, done_reason="stop"))
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    with caplog.at_level("WARNING", logger=live.LOGGER.name):
        with pytest.raises(live.ChunkTranslationError) as error:
            engine.translate("Hello")
    assert isinstance(error.value.__cause__, DubbingError)
    assert "格式錯誤" in str(error.value.__cause__)
    assert len(fake.chat_payloads) == 2
    assert any("retrying as plain text" in record.message for record in caplog.records)


def test_live_think_error_before_invalid_answer_still_remembers_no_thinking():
    fake = FakeOllama(THINK, reply("not json", done_reason="stop"))
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    with pytest.raises(DubbingError, match="格式錯誤") as error:
        engine.translate("Hello")
    assert not isinstance(error.value, live.ChunkTranslationError)
    assert len(fake.chat_payloads) == 2
    assert engine.no_thinking is False


def test_live_same_language_skips_ollama_except_chinese():
    fake = FakeOllama()
    assert live.LiveEngine(Settings(ollama_opener=fake), "en", "en").translate("Hello") == "Hello"
    assert fake.calls == []

    fake_zh = FakeOllama(reply('{"text": " 軟體 "}', done_reason="stop"))
    assert live.LiveEngine(Settings(ollama_opener=fake_zh), "zh", "zh").translate("软件") == "軟體"
    assert len(fake_zh.chat_payloads) == 1


def test_translation_code_lives_only_in_the_translation_module():
    for name in ("TranslationAttempt", "request_translation", "parse_segment_translations", "translate_segments"):
        assert getattr(translation, name).__module__ == "translation"
    assert Segment.__module__ == "dubbing_common"
    for name in (
        "TranslationAttempt",
        "request_translation",
        "parse_segment_translations",
        "REPEAT_RETRY_OPTIONS",
        "TARGET_LANGUAGES",
        "translation_payload",
        "classify_ollama_error",
        "answer_truncated",
    ):
        assert not hasattr(dubbing, name), f"dubbing should not expose {name}"


def test_translation_module_does_not_import_dubbing():
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", 'import sys, translation; assert "dubbing" not in sys.modules'],
        cwd=repo_root,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_dubbing_still_runs_as_a_script(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    missing = tmp_path / "missing.wav"
    out = tmp_path / "out.json"
    result = subprocess.run(
        [
            sys.executable, "dubbing.py", "transcribe", str(missing), str(out),
            "--language", "en", "--model", "small", "--device", "cpu",
        ],
        cwd=repo_root,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 1
    assert "missing.wav" in result.stderr
    assert "Traceback" not in result.stderr
    assert not out.exists()


def test_file_mode_rejects_unsupported_language_before_calling_ollama():
    segments = [Segment(1, 0, 1, "a")]
    fake = FakeOllama()
    with pytest.raises(DubbingError, match="不支援的翻譯語系。"):
        translation.translate_segments(segments, "fr", Settings(ollama_opener=fake))
    assert fake.calls == []
    assert segments[0].target == ""


def test_file_mode_japanese_reports_progress_and_keeps_earlier_batches_on_failure():
    segments = [Segment(n, n, n + 0.5, f"src {n}") for n in range(1, 15)]
    batch1 = reply(json.dumps({"segments": [{"id": n, "text": f"訳{n}"} for n in range(1, 13)]}))
    fake = FakeOllama(batch1, (500, "model runner stopped"))
    progress = Mock()
    with pytest.raises(DubbingError, match="model runner stopped"):
        translation.translate_segments(segments, "ja", Settings(ollama_opener=fake), progress)
    progress.assert_called_once_with(12 / 14, "翻譯中")
    assert [s.target for s in segments] == [f"訳{n}" for n in range(1, 13)] + ["", ""]
    system, user = (message["content"] for message in fake.chat_payloads[0]["messages"])
    assert "自然な話し言葉の日本語" in system
    assert json.loads(user)[0] == {"id": 1, "text": "src 1", "seconds": 0.5, "max_characters": 2}


def truncated_body_case():
    opener = MagicMock()
    error = http.client.IncompleteRead(b"x", 9)
    opener.return_value.__enter__.return_value.read.side_effect = error
    return opener, error


@pytest.mark.parametrize("opener, error", [
    truncated_body_case(),
    *((Mock(side_effect=error), error) for error in (
        http.client.BadStatusLine("SSH-2.0"), http.client.InvalidURL("nonnumeric port: '1143a'"))),
], ids=["IncompleteRead", "BadStatusLine", "InvalidURL"])
def test_ollama_request_wraps_broken_http_replies(opener, error):
    with pytest.raises(DubbingError, match="Ollama 請求失敗") as exc:
        translation.ollama_request(Settings(ollama_opener=opener), "/api/tags")
    assert exc.value.__cause__ is error
    assert translation.classify_ollama_error(exc.value) is None


@pytest.mark.parametrize("url", ["http://localhost：11434", "http://[::1:11434"])
def test_ollama_request_rejects_unparsable_urls_before_opener(url):
    fake = FakeOllama()
    with pytest.raises(DubbingError, match="OLLAMA_URL"):
        translation.ollama_request(Settings(ollama_url=url, ollama_opener=fake), "/api/tags")
    assert fake.calls == []


@pytest.mark.parametrize("read_error", [http.client.IncompleteRead(b"x", 9), ConnectionResetError("reset")])
def test_ollama_http_error_with_unreadable_body_keeps_the_status(read_error):
    class Body(io.BytesIO):
        def read(self, *args):
            raise read_error

    error = urllib.error.HTTPError("http://ollama", 500, "Server Error", None, Body())
    with pytest.raises(DubbingError, match="HTTP 500.*Server Error") as exc:
        translation.ollama_request(Settings(ollama_opener=Mock(side_effect=error)), "/api/tags")
    assert exc.value.__cause__ is error


class FailingBody(io.BytesIO):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def read(self, *args):
        raise self.error


@pytest.mark.parametrize("kind", ["incomplete_read", "bad_status_line", "invalid_url", "http_error_bad_body"])
def test_request_translation_does_not_retry_broken_http_replies(kind):
    if kind == "incomplete_read":
        opener = Mock(side_effect=lambda *args, **kwargs: FailingBody(http.client.IncompleteRead(b"x", 9)))
    elif kind == "bad_status_line":
        opener = Mock(side_effect=http.client.BadStatusLine("SSH-2.0"))
    elif kind == "invalid_url":
        opener = Mock(side_effect=http.client.InvalidURL("nonnumeric port: '1143a'"))
    else:
        http_err = urllib.error.HTTPError(
            "http://ollama/api/chat", 500, "Server Error", None,
            FailingBody(http.client.IncompleteRead(b"x", 9)),
        )
        opener = Mock(side_effect=http_err)

    on_repeat_limit, on_invalid, on_think_unsupported = Mock(), Mock(), Mock()
    with pytest.raises(DubbingError):
        translation.request_translation(
            Settings(ollama_opener=opener),
            "user",
            translation.TranslationAttempt("system", json.loads),
            keep_alive=0,
            invalid_message="bad answer ({reason})",
            on_repeat_limit=on_repeat_limit,
            on_invalid=on_invalid,
            on_think_unsupported=on_think_unsupported,
        )
    assert opener.call_count == 1
    on_repeat_limit.assert_not_called()
    on_invalid.assert_not_called()
    on_think_unsupported.assert_not_called()


def test_ollama_request_does_not_swallow_assertion_errors():
    fake = FakeOllama()
    with pytest.raises(AssertionError, match="unexpected Ollama call"):
        translation.ollama_request(Settings(ollama_opener=fake), "/api/tags")

    error = urllib.error.HTTPError(
        "http://ollama/api/tags", 500, "Server Error", None,
        FailingBody(AssertionError("unexpected body read")),
    )
    with pytest.raises(AssertionError, match="unexpected body read"):
        translation.ollama_request(Settings(ollama_opener=Mock(side_effect=error)), "/api/tags")


def test_ollama_request_closes_response_when_body_read_drops():
    body = FailingBody(http.client.IncompleteRead(b"x", 9))
    with pytest.raises(DubbingError, match="Ollama 請求失敗"):
        translation.ollama_request(Settings(ollama_opener=Mock(return_value=body)), "/api/tags")
    assert body.closed is True


@pytest.mark.parametrize("reason, expected", [
    ("model does not support think", "think_unsupported"),
    ("Bad Request", None),
])
def test_ollama_http_error_with_unreadable_body_classifies_from_reason(reason, expected):
    body = FailingBody(http.client.IncompleteRead(b"x", 9))
    error = urllib.error.HTTPError("http://ollama/api/chat", 400, reason, None, body)
    with pytest.raises(DubbingError, match=f"HTTP 400.*{reason}") as exc:
        translation.ollama_request(Settings(ollama_opener=Mock(side_effect=error)), "/api/chat")
    assert exc.value.__cause__ is error
    assert translation.classify_ollama_error(exc.value) == expected
    assert body.closed is True


def test_ollama_request_wraps_unparsable_url_value_error_as_cause():
    with pytest.raises(DubbingError, match="OLLAMA_URL") as exc:
        translation.ollama_request(Settings(ollama_url="http://[::1:11434", ollama_opener=FakeOllama()), "/api/tags")
    assert isinstance(exc.value.__cause__, ValueError)
    assert translation.classify_ollama_error(exc.value) is None
