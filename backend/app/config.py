from __future__ import annotations

import os
from functools import lru_cache
from pydantic import BaseModel


class Settings(BaseModel):
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_models: list[str]
    default_max_tokens: int = int(os.getenv("DEFAULT_MAX_TOKENS", "220"))
    default_temperature: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.2"))
    cors_allow_origins: str = os.getenv("CORS_ALLOW_ORIGINS", "*")


def _parse_models(value: str | None) -> list[str]:
    raw = value or "gemma3:270m,qwen2.5:0.5b,llama3.2:1b,gemma3:1b"
    parts = []
    for item in raw.replace(";", ",").replace(" ", ",").split(","):
        item = item.strip()
        if item:
            parts.append(item)
    return parts


@lru_cache
def get_settings() -> Settings:
    return Settings(ollama_models=_parse_models(os.getenv("OLLAMA_MODELS")))
