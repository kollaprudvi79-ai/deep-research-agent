"""Text-completion adapters. `get_llm(None)` returns None and the agent runs fully offline."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class OpenAICompatible:
    """OpenAI, OpenRouter, or any self-hosted OpenAI-compatible server (vLLM, Ollama)."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, label: str = "openai"):
        from openai import OpenAI
        self.name, self.model = f"{label}:{model}", model
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "none"))

    def complete(self, prompt: str, system: str = "") -> Completion:
        t0 = time.perf_counter()
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        r = self.client.chat.completions.create(model=self.model, messages=msgs, temperature=0)
        return Completion(r.choices[0].message.content or "", self.name, r.usage.prompt_tokens,
                          r.usage.completion_tokens, time.perf_counter() - t0)


class Anthropic:
    def __init__(self, model: str):
        import anthropic
        self.name, self.model, self.client = f"anthropic:{model}", model, anthropic.Anthropic()

    def complete(self, prompt: str, system: str = "") -> Completion:
        t0 = time.perf_counter()
        r = self.client.messages.create(model=self.model, max_tokens=1500, temperature=0, system=system,
                                        messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in r.content if b.type == "text")
        return Completion(text, self.name, r.usage.input_tokens, r.usage.output_tokens, time.perf_counter() - t0)


def get_llm(spec: str | None):
    spec = spec or os.environ.get("DRA_LLM")
    if not spec:
        return None
    kind, _, model = spec.partition(":")
    if kind == "openai":
        return OpenAICompatible(model)
    if kind == "openrouter":
        return OpenAICompatible(model, "https://openrouter.ai/api/v1", os.environ.get("OPENROUTER_API_KEY"), "openrouter")
    if kind == "vllm":
        return OpenAICompatible(model, os.environ.get("DRA_VLLM_URL", "http://localhost:8000/v1"), "none", "vllm")
    if kind == "anthropic":
        return Anthropic(model)
    raise ValueError(f"unknown llm spec {spec!r}")
