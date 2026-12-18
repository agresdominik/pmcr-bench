import json

import httpx
import pytest

from pmcr.config import LLMCfg, StageLLM, load_config
from pmcr.llm import LLM, image_message

LLM_ENV_VARS = (
    "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLAMA_API_KEY", "MISTRAL_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_llm_env(monkeypatch):
    for name in LLM_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def config_file(tmp_path):
    path = tmp_path / "pipeline.yml"
    path.write_text("cutoff: 2026-06-01\n")
    return path


def test_llama_remains_the_default(tmp_path):
    cfg = load_config(config_file(tmp_path), env_file=None)
    assert cfg.llm.provider == "llama"
    assert cfg.llm.base_url == "http://localhost:8080/v1"


def test_mistral_environment_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.mistral.ai/v1")
    monkeypatch.setenv("LLM_MODEL", "test-vision-model")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral-key")

    cfg = load_config(config_file(tmp_path), env_file=None)

    assert cfg.llm.provider == "mistral"
    assert cfg.llm.base_url == "https://api.mistral.ai/v1"
    assert cfg.llm.model == "test-vision-model"
    assert cfg.llm.api_key == "test-mistral-key"


def test_mistral_accepts_generic_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    monkeypatch.setenv("LLM_API_KEY", "test-generic-key")
    cfg = load_config(config_file(tmp_path), env_file=None)
    assert cfg.llm.api_key == "test-generic-key"


def test_llama_api_key_alias_is_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_API_KEY", "test-llama-key")
    cfg = load_config(config_file(tmp_path), env_file=None)
    assert cfg.llm.provider == "llama"
    assert cfg.llm.api_key == "test-llama-key"


def test_invalid_provider_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        load_config(config_file(tmp_path), env_file=None)


def capture_chat_payload(monkeypatch, cfg):
    captured = {}
    real_client = httpx.Client

    def handler(request):
        captured["path"] = request.url.path
        captured["authorization"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
        })

    transport = httpx.MockTransport(handler)

    def client_factory(**kwargs):
        return real_client(transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    llm = LLM(cfg)
    result = llm.chat_json(
        [{"role": "user", "content": "Return JSON"}],
        {"type": "object"},
        "test_schema",
        StageLLM(max_tokens=50),
        tries=1,
    )
    assert result == {"ok": True}
    return captured


def test_mistral_chat_payload(monkeypatch):
    cfg = LLMCfg(
        provider="mistral",
        base_url="https://api.mistral.ai/v1",
        model="test-vision-model",
        api_key="test-key",
        seed=42,
    )
    captured = capture_chat_payload(monkeypatch, cfg)
    payload = captured["payload"]

    assert captured["path"] == "/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-key"
    assert payload["random_seed"] == 42
    assert payload["response_format"]["json_schema"] == {
        "name": "test_schema", "strict": True, "schema": {"type": "object"},
    }
    for unsupported in ("seed", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty",
                        "chat_template_kwargs"):
        assert unsupported not in payload


def test_llama_chat_payload_is_preserved(monkeypatch):
    cfg = LLMCfg(
        provider="llama",
        base_url="http://localhost:8080/v1",
        model="test-local-model",
        api_key="test-key",
        seed=42,
    )
    payload = capture_chat_payload(monkeypatch, cfg)["payload"]

    assert payload["seed"] == 42
    assert payload["min_p"] == 0.0
    assert payload["presence_penalty"] == 0.0
    assert payload["frequency_penalty"] == 0.0
    assert payload["repeat_penalty"] == 1.0
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "random_seed" not in payload


def test_image_message_provider_formats():
    data_url = "data:image/png;base64,abc123"
    mistral = image_message("Inspect", data_url, "mistral")
    llama = image_message("Inspect", data_url)

    assert mistral["content"][0] == {"type": "image_url", "image_url": data_url}
    assert llama["content"][0] == {"type": "image_url", "image_url": {"url": data_url}}
