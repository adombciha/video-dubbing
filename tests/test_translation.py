import json
import urllib.request
from dataclasses import replace
from unittest.mock import Mock

import pytest

import dubbing as d
import live_bar as live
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
    return d.request_translation(
        d.Settings(ollama_opener=fake), "user", d.TranslationAttempt("system", parse),
        keep_alive=0, invalid_message="bad answer ({reason})", **options)


def test_think_fallback_uses_the_only_retry_without_callback():
    fake = FakeOllama(THINK, REPEAT)
    on_repeat_limit = Mock()
    with pytest.raises(d.DubbingError, match="token repeat limit reached"):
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
    with pytest.raises(d.DubbingError, match="does not support thinking"):
        request(fake, on_think_unsupported=Mock())
    assert len(fake.chat_payloads) == 2

    fake = FakeOllama(THINK)
    with pytest.raises(d.DubbingError, match="does not support thinking"):
        request(fake, on_think_unsupported=Mock(), disable_thinking=False)
    assert len(fake.chat_payloads) == 1


def test_truncated_answer_is_reported_before_parsing():
    fake = FakeOllama(reply('{"ok": 1}', done_reason="length"))
    parse = Mock()
    with pytest.raises(d.DubbingError, match=r"bad answer \(answer truncated\)"):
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
    with pytest.raises(d.DubbingError, match="bad answer"):
        request(fake, on_invalid=on_invalid)
    assert len(fake.chat_payloads) == 2


def test_repeat_limit_retries_only_once():
    fake = FakeOllama(REPEAT, REPEAT)
    with pytest.raises(d.DubbingError, match="Ollama HTTP 500.*token repeat limit reached"):
        request(fake)
    assert len(fake.chat_payloads) == 2


def test_live_repeated_think_error_is_a_plain_failure_and_is_remembered():
    fake = FakeOllama(THINK, THINK)
    engine = live.LiveEngine(d.Settings(ollama_opener=fake), "en", "zh")
    with pytest.raises(d.DubbingError) as error:
        engine.translate("Hello")
    assert not isinstance(error.value, live.ChunkTranslationError)
    assert len(fake.chat_payloads) == 2
    assert engine.no_thinking is False


def test_live_failed_plain_retry_keeps_the_retry_error_as_cause():
    fake = FakeOllama(REPEAT, (500, "model runner stopped"))
    engine = live.LiveEngine(d.Settings(ollama_opener=fake), "en", "zh")
    with pytest.raises(live.ChunkTranslationError) as error:
        engine.translate("Hello")
    assert "model runner stopped" in str(error.value.__cause__)
