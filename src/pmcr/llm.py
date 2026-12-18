"""Client for llama-server and Mistral (/v1/chat/completions).

Calls use deterministic settings where supported and constrain output to a JSON
schema. Provider-specific payload and image formatting live in this module.
"""

from __future__ import annotations

import json
import time

import httpx

from .config import LLMCfg, StageLLM


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, cfg: LLMCfg):
        if not cfg.api_key:
            key = "MISTRAL_API_KEY (or LLM_API_KEY)" if cfg.provider == "mistral" else "LLM_API_KEY (or LLAMA_API_KEY)"
            raise LLMError(f"No LLM API key: set {key} in .env")
        self.cfg = cfg
        self.client = httpx.Client(
            base_url=cfg.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            timeout=httpx.Timeout(cfg.timeout_s, connect=15.0),
        )

    def props(self) -> dict:
        """Runtime model info for provenance, without calling non-llama endpoints."""
        if self.cfg.provider == "mistral":
            return {"provider": "mistral", "model": self.cfg.model}
        root = self.cfg.base_url.rstrip("/").removesuffix("/v1")
        try:
            resp = self.client.get(f"{root}/props")
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError):
            return {}
        return {
            "build_info": data.get("build_info"),
            "model_path": data.get("model_path"),
            "modalities": data.get("modalities"),
            "n_ctx": (data.get("default_generation_settings") or {}).get("n_ctx"),
        }

    def _payload(self, messages: list[dict], schema: dict, name: str, stage: StageLLM) -> dict:
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": stage.temperature,
            "top_p": 1.0,
            "max_tokens": stage.max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        if self.cfg.provider == "mistral":
            payload["random_seed"] = self.cfg.seed
        else:
            payload.update({
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "repeat_penalty": 1.0,
                "seed": self.cfg.seed,
                "chat_template_kwargs": {"enable_thinking": stage.thinking},
            })
        return payload

    def chat_json(self, messages: list[dict], schema: dict, name: str, stage: StageLLM, tries: int = 3) -> dict:
        payload = self._payload(messages, schema, name, stage)
        delay = 5.0
        for attempt in range(tries):
            try:
                resp = self.client.post("/chat/completions", json=payload)
            except httpx.TransportError as e:
                if attempt == tries - 1:
                    service = "Mistral API" if self.cfg.provider == "mistral" else "llama-server"
                    raise LLMError(f"{service} unreachable: {e}") from e
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code in (502, 503) and attempt < tries - 1:  # model (re)loading
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code != 200:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            if choice.get("finish_reason") == "length":
                raise LLMError(f"output hit max_tokens={stage.max_tokens}")
            try:
                return json.loads(content)
            except json.JSONDecodeError as e:
                raise LLMError(f"invalid JSON from model: {content[:300]}") from e
        raise LLMError("unreachable")


def image_message(text: str, data_url: str, provider: str = "llama") -> dict:
    image_url = data_url if provider == "mistral" else {"url": data_url}
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": image_url},
        {"type": "text", "text": text},
    ]}
