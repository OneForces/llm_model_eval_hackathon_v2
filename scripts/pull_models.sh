#!/bin/sh
set -eu

BASE_URL="${OLLAMA_BASE_URL:-http://ollama:11434}"
RAW_MODELS="${OLLAMA_MODELS:-gemma3:270m,qwen2.5:0.5b,llama3.2:1b,gemma3:1b}"
MODELS=$(echo "$RAW_MODELS" | tr ',' ' ')

printf '[model-puller] waiting for Ollama at %s ...\n' "$BASE_URL"
i=0
until curl -sf "$BASE_URL/api/version" >/dev/null; do
  i=$((i+1))
  if [ "$i" -gt 180 ]; then
    echo "[model-puller] Ollama is not ready after 180 seconds"
    exit 1
  fi
  sleep 2
done

printf '[model-puller] Ollama is ready. Models: %s\n' "$MODELS"
for model in $MODELS; do
  if curl -sf "$BASE_URL/api/tags" | grep -F "\"name\":\"$model\"" >/dev/null 2>&1; then
    printf '[model-puller] skip %s: already installed\n' "$model"
    continue
  fi

  printf '[model-puller] pulling %s ...\n' "$model"
  curl -fS -N "$BASE_URL/api/pull" \
    -H 'Content-Type: application/json' \
    -d "{\"name\":\"$model\",\"stream\":true}"
  printf '\n[model-puller] pulled %s\n' "$model"
done

printf '[model-puller] all models are installed\n'
