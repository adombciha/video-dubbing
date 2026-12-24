import pytest

import live_bar as live
import translation
from dubbing_common import Settings
from fake_ollama import FakeOllama


def test_ps_models_default_empty_and_ps_never_consumes_replies():
    fake = FakeOllama({"done": True})
    settings = Settings(ollama_opener=fake)
    assert fake.ps_models == []
    assert translation.ollama_request(settings, "/api/ps") == {"models": []}
    assert translation.ollama_request(settings, "/api/ps") == {"models": []}
    assert len(fake.replies) == 1
    assert translation.ollama_request(settings, "/api/generate", {"keep_alive": 0}) == {"done": True}
    assert fake.replies == []


def test_ps_models_are_copied_and_can_be_reassigned_between_calls():
    models = [{"name": "m", "context_length": 8192}]
    fake = FakeOllama(ps_models=models)
    models.append({"name": "late", "context_length": 1})
    settings = Settings(ollama_opener=fake)
    assert translation.ollama_request(settings, "/api/ps") == {"models": [{"name": "m", "context_length": 8192}]}
    fake.ps_models = [{"name": "other", "context_length": 4096}]
    assert translation.ollama_request(settings, "/api/ps") == {"models": [{"name": "other", "context_length": 4096}]}
    assert FakeOllama(ps_models=None).ps_models == []


def test_translation_ignores_ps_context_of_other_models():
    fake = FakeOllama({"message": {"content": '{"text":"你好"}'}},
                      ps_models=[{"name": "another-model", "context_length": 65536}])
    engine = live.LiveEngine(Settings(ollama_opener=fake), "en", "zh")
    assert engine.translate("Hello") == "你好"
    assert fake.chat_payloads[0]["options"]["num_ctx"] == 2048


def test_unexpected_chat_call_is_reported_when_replies_run_out():
    fake = FakeOllama()
    with pytest.raises(AssertionError, match="unexpected Ollama call"):
        translation.ollama_request(Settings(ollama_opener=fake), "/api/chat", {})
