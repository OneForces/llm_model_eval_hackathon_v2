from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class OllamaGeneration:
    model: str
    content: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    tokens_per_second: float | None
    total_duration_ms: float | None
    raw: dict[str, Any]


class OllamaClient:
    def __init__(self, base_url: str, timeout_s: float = 900.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    async def health(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{self.base_url}/api/version")
            r.raise_for_status()
            return r.json()

    async def tags(self) -> list[str]:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(f"{self.base_url}/api/tags")
            r.raise_for_status()
            data = r.json()
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    async def pull(self, model: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(
                f"{self.base_url}/api/pull",
                json={"name": model, "stream": False},
            )
            r.raise_for_status()
            return r.json()

    async def chat(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> OllamaGeneration:
        payload = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": 4096,
            },
        }
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            r = await client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
        latency_ms = (time.perf_counter() - started) * 1000.0
        content = (data.get("message") or {}).get("content") or data.get("response") or ""

        eval_count = data.get("eval_count")
        prompt_eval_count = data.get("prompt_eval_count")
        eval_duration_ns = data.get("eval_duration")
        total_duration_ns = data.get("total_duration")
        tps = None
        if eval_count and eval_duration_ns:
            seconds = max(eval_duration_ns / 1_000_000_000, 1e-9)
            tps = eval_count / seconds

        return OllamaGeneration(
            model=model,
            content=content.strip(),
            latency_ms=latency_ms,
            prompt_tokens=prompt_eval_count,
            completion_tokens=eval_count,
            tokens_per_second=tps,
            total_duration_ms=(total_duration_ns / 1_000_000) if total_duration_ns else None,
            raw=data,
        )
