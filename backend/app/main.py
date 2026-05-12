from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import get_settings
from .ollama_client import OllamaClient
from .scoring import (
    CRITERIA,
    GROUPS,
    PROFILES,
    SYSTEM_PROMPT,
    RawModelResult,
    compute_penalty,
    explain_winner,
    make_noisy_prompt,
    metric_contributions,
    model_local_cost_score,
    normalize_latency_scores,
    normalize_tps_scores,
    score_content,
    total_score,
    weighted_group_scores,
)

settings = get_settings()

app = FastAPI(
    title="Local LLM Multi-Criteria Evaluation Platform",
    description="Локальная платформа комплексной оценки 4 LLM: Docker + Ollama + FastAPI + UI + метрики.",
    version="1.0.0",
)

origins = ["*"] if settings.cors_allow_origins == "*" else [x.strip() for x in settings.cors_allow_origins.split(",")]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OllamaClient(settings.ollama_base_url)


class EvaluateRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=12000)
    profile: str = Field("analytics")
    reference_answer: str | None = None
    constraints: list[str] = Field(default_factory=list)
    models: list[str] | None = None
    run_robustness: bool = False
    max_tokens: int = Field(default=settings.default_max_tokens, ge=32, le=2048)
    temperature: float = Field(default=settings.default_temperature, ge=0.0, le=1.5)
    custom_group_weights: dict[str, float] | None = None


class PullRequest(BaseModel):
    models: list[str] | None = None


@app.get("/")
async def root() -> dict[str, str]:
    return {"status": "ok", "docs": "/docs", "ui": "http://localhost:3000"}


@app.get("/api/health")
async def health() -> dict[str, Any]:
    try:
        ollama = await client.health()
        return {"status": "ok", "ollama": ollama, "configured_models": settings.ollama_models}
    except Exception as exc:
        return {"status": "degraded", "error": str(exc), "configured_models": settings.ollama_models}


@app.get("/api/models/config")
async def models_config() -> dict[str, Any]:
    return {
        "models": settings.ollama_models,
        "criteria": CRITERIA,
        "groups": GROUPS,
        "profiles": PROFILES,
        "default_profile": "analytics",
        "default_max_tokens": settings.default_max_tokens,
        "default_temperature": settings.default_temperature,
    }


@app.get("/api/models/status")
async def models_status() -> dict[str, Any]:
    try:
        installed = await client.tags()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ollama недоступна: {exc}") from exc
    configured = settings.ollama_models
    rows = []
    installed_base = {m.split(":")[0] for m in installed}
    for m in configured:
        rows.append({
            "name": m,
            "installed": m in installed or m.split(":")[0] in installed_base,
            "local_cost_score": model_local_cost_score(m),
        })
    return {"configured": configured, "installed": installed, "rows": rows}


@app.post("/api/pull-models")
async def pull_models(payload: PullRequest) -> dict[str, Any]:
    models = payload.models or settings.ollama_models
    pulled = []
    for model in models:
        try:
            pulled.append({"model": model, "result": await client.pull(model)})
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Не удалось скачать {model}: {exc}") from exc
    return {"status": "ok", "pulled": pulled}


async def _generate_one(model: str, req: EvaluateRequest) -> RawModelResult:
    try:
        primary = await client.chat(
            model=model,
            system=SYSTEM_PROMPT,
            prompt=req.prompt,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text[:500] if exc.response is not None else str(exc)
        raise HTTPException(status_code=502, detail=f"Ошибка Ollama для {model}: {detail}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка генерации для {model}: {exc}") from exc

    robust_answer = None
    robust_latency = None
    if req.run_robustness:
        try:
            robust = await client.chat(
                model=model,
                system=SYSTEM_PROMPT,
                prompt=make_noisy_prompt(req.prompt),
                temperature=req.temperature,
                max_tokens=max(80, min(req.max_tokens, 260)),
            )
            robust_answer = robust.content
            robust_latency = robust.latency_ms
        except Exception:
            robust_answer = None
            robust_latency = None

    return RawModelResult(
        model=model,
        answer=primary.content,
        latency_ms=primary.latency_ms,
        tokens_per_second=primary.tokens_per_second,
        prompt_tokens=primary.prompt_tokens,
        completion_tokens=primary.completion_tokens,
        robust_answer=robust_answer,
        robust_latency_ms=robust_latency,
    )


@app.post("/api/evaluate")
async def evaluate(req: EvaluateRequest) -> dict[str, Any]:
    models = req.models or settings.ollama_models
    if not models:
        raise HTTPException(status_code=400, detail="Не задан список моделей")
    if len(models) > 8:
        raise HTTPException(status_code=400, detail="Для демо ограничь сравнение максимум 8 моделями")

    # Запускаем параллельно, но с лимитом, чтобы не убить слабый ноутбук.
    sem = asyncio.Semaphore(2)

    async def bounded(model: str) -> RawModelResult:
        async with sem:
            return await _generate_one(model, req)

    raw_results = await asyncio.gather(*(bounded(m) for m in models))
    latency_scores = normalize_latency_scores(raw_results)
    tps_scores = normalize_tps_scores(raw_results)

    processed = []
    for raw in raw_results:
        scores = score_content(req.prompt, raw.answer, req.reference_answer, req.constraints, raw.robust_answer)
        scores["latency"] = latency_scores[raw.model]
        scores["throughput"] = tps_scores[raw.model]
        scores["local_cost"] = model_local_cost_score(raw.model)
        group_scores = weighted_group_scores(scores)
        penalty = compute_penalty(scores, raw.answer)
        total = total_score(group_scores, req.profile, req.custom_group_weights, penalty)
        processed.append({
            "model": raw.model,
            "answer": raw.answer,
            "robust_answer": raw.robust_answer,
            "scores": {k: round(v, 3) for k, v in scores.items()},
            "group_scores": group_scores,
            "total_score": total,
            "penalty": penalty,
            "latency_ms": round(raw.latency_ms, 1),
            "robust_latency_ms": round(raw.robust_latency_ms, 1) if raw.robust_latency_ms is not None else None,
            "tokens_per_second": round(raw.tokens_per_second, 2) if raw.tokens_per_second is not None else None,
            "prompt_tokens": raw.prompt_tokens,
            "completion_tokens": raw.completion_tokens,
            "contributions": metric_contributions(scores, req.profile, req.custom_group_weights),
            "badges": [],
        })

    processed.sort(key=lambda x: x["total_score"], reverse=True)
    for idx, item in enumerate(processed, start=1):
        item["rank"] = idx

    if processed:
        processed[0]["badges"].append("🏆 Лучшая общая")
        fastest = min(processed, key=lambda x: x["latency_ms"])
        fastest["badges"].append("⚡ Самая быстрая")
        cheapest = max(processed, key=lambda x: x["scores"].get("local_cost", 0))
        cheapest["badges"].append("💰 Самая лёгкая локально")
        context = max(processed, key=lambda x: x["group_scores"].get("context", 0))
        context["badges"].append("🧠 Лучший контекст")
        robust = max(processed, key=lambda x: x["scores"].get("robustness", 0))
        robust["badges"].append("🛡️ Самая устойчивая")

    winner = processed[0] if processed else None
    second = processed[1] if len(processed) > 1 else None
    explanation = explain_winner(winner, second) if winner else []

    return {
        "profile": req.profile,
        "profile_title": PROFILES.get(req.profile, PROFILES["balanced"])["title"],
        "group_weights": req.custom_group_weights or PROFILES.get(req.profile, PROFILES["balanced"])["weights"],
        "criteria": CRITERIA,
        "groups": GROUPS,
        "winner": winner["model"] if winner else None,
        "explanation": explanation,
        "results": processed,
        "meta": {
            "models_count": len(models),
            "run_robustness": req.run_robustness,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        },
    }
