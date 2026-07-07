"""Provider wrappers — API calls to each model provider.
Supports hot-reload: providers re-read their config on each call.
"""

import json
import httpx
from typing import AsyncGenerator


class ProviderError(Exception):
    def __init__(self, message: str, provider: str, model: str, status_code: int = 0):
        self.provider = provider
        self.model = model
        self.status_code = status_code
        super().__init__(f"[{provider}/{model}] {message} (HTTP {status_code})")


class DeepSeekProvider:
    """Call DeepSeek models directly."""

    def __init__(self):
        self._client = None

    async def _get_client(self):
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    async def chat(self, messages: list[dict], model: str = "deepseek-v4-flash",
                   api_key: str = "") -> str:
        if not api_key:
            raise ProviderError("No API key configured", "deepseek", model)

        client = await self._get_client()
        resp = await client.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}",
                      "Content-Type": "application/json"},
            json={"model": model, "messages": messages, "stream": False},
        )
        if resp.status_code != 200:
            raise ProviderError(resp.text, "deepseek", model, resp.status_code)

        data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None


class OpenRouterProvider:
    """Call models via OpenRouter (fallback + multi-model access)."""

    def __init__(self):
        self._client = None

    async def _get_client(self):
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0,
                                              headers={"HTTP-Referer": "https://github.com/AeloxCom/model-router",
                                                        "X-Title": "Aelox Model Router"})
        return self._client

    async def chat(self, messages: list[dict], model: str = "deepseek/deepseek-chat",
                   api_key: str = "") -> str:
        if not api_key:
            raise ProviderError("No API key configured", "openrouter", model)

        client = await self._get_client()
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": messages, "stream": False},
        )
        if resp.status_code != 200:
            raise ProviderError(resp.text, "openrouter", model, resp.status_code)

        data = resp.json()
        return data["choices"][0]["message"]["content"]

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None


class AnthropicProvider:
    """Call Anthropic Claude models directly."""

    def __init__(self):
        self._client = None

    async def _get_client(self):
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client

    async def chat(self, messages: list[dict], model: str = "claude-sonnet-4-20250514",
                   api_key: str = "") -> str:
        if not api_key:
            raise ProviderError("No API key configured", "anthropic", model)

        # Convert OpenAI-style messages to Anthropic format
        system_msgs = [m["content"] for m in messages if m["role"] == "system"]
        other_msgs = [m for m in messages if m["role"] != "system"]

        anthro_messages = []
        for m in other_msgs:
            role = "assistant" if m["role"] == "assistant" else "user"
            anthro_messages.append({"role": role, "content": m["content"]})

        body = {
            "model": model,
            "messages": anthro_messages,
            "max_tokens": 4096,
        }
        if system_msgs:
            body["system"] = system_msgs[-1]

        client = await self._get_client()
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=body,
        )
        if resp.status_code != 200:
            raise ProviderError(resp.text, "anthropic", model, resp.status_code)

        data = resp.json()
        text_parts = [b["text"] for b in data["content"] if b["type"] == "text"]
        return "\n".join(text_parts)

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None


# ── Provider instances (singletons, share connections) ──
_providers: dict[str, DeepSeekProvider | OpenRouterProvider | AnthropicProvider] = {}


def get_provider(provider_name: str):
    """Get or create a provider instance (lazy init, shares connections)."""
    if provider_name not in _providers:
        if provider_name == "deepseek":
            _providers["deepseek"] = DeepSeekProvider()
        elif provider_name == "openrouter":
            _providers["openrouter"] = OpenRouterProvider()
        elif provider_name == "anthropic":
            _providers["anthropic"] = AnthropicProvider()
        else:
            raise ValueError(f"Unknown provider: {provider_name}")
    return _providers[provider_name]


async def call_model(messages: list[dict], model_id: str) -> str:
    """Unified call: looks up model config, gets API key, calls the right provider.
    Re-reads config on each call so hot-reload works immediately.
    """
    import config as cfg

    # Reload config from global state
    cfg_mod = cfg.MODELS
    if not cfg_mod or model_id not in cfg_mod:
        raise ValueError(f"Unknown model_id: {model_id}")

    model_cfg = cfg_mod[model_id]
    provider_name = model_cfg["provider"]
    provider_model = model_cfg["model"]

    # Get API key from env
    api_key = cfg.get_api_key(provider_name)

    provider = get_provider(provider_name)

    if provider_name == "deepseek":
        return await provider.chat(messages, provider_model, api_key)
    elif provider_name == "openrouter":
        return await provider.chat(messages, provider_model, api_key)
    elif provider_name == "anthropic":
        return await provider.chat(messages, provider_model, api_key)
    else:
        raise ValueError(f"Unsupported provider: {provider_name}")


async def close_all():
    """Cleanup all provider connections."""
    for p in _providers.values():
        try:
            await p.close()
        except Exception:
            pass
    _providers.clear()
