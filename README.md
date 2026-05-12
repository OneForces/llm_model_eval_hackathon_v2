# Local LLM Arena — платформа комплексной оценки 4 локальных моделей

Docker-проект для хакатона: **Ollama + FastAPI + статический high-tech UI**. При первом запуске автоматически скачивает 4 локальные модели и даёт интерфейс для многокритериальной оценки.

## Что изменено в v2

Главный фикс: фронтенд больше **не делает `npm install` вообще**. UI собран как статический HTML/CSS/JS и сразу отдаётся через Nginx. Поэтому сборка фронта занимает секунды, а не 10–20 минут.

Также добавлено:

- статический high-tech dashboard без React-зависимостей;
- статус скачивания моделей прямо в UI;
- radar chart без внешних библиотек;
- heatmap метрик;
- лидерборд;
- объяснение победителя;
- экспорт Markdown-отчёта и CSV;
- более лёгкий набор моделей по умолчанию;
- `model-puller` теперь пропускает уже скачанные модели и показывает поток прогресса.

## Модели по умолчанию

```env
gemma3:270m,qwen2.5:0.5b,llama3.2:1b,gemma3:1b
```

Это компактный набор для демо. Он быстрее скачивается и проще запускается на CPU. Если нужна более сильная четвёрка, поменяйте `.env`:

```env
OLLAMA_MODELS=llama3.2:1b,qwen2.5:1.5b,gemma3:1b,phi3:mini
```

## Быстрый запуск

```bash

docker compose up --build
```

Открыть:

- UI: http://localhost:3000
- Backend docs: http://localhost:8000/docs
- Ollama API: http://localhost:11434

## Если обновляете старую версию

Чтобы не потерять уже скачанные модели, **не выполняйте** `docker compose down -v`.

```bash
docker compose down
unzip -o llm_model_eval_hackathon_v2_fast_frontend.zip
cd llm_model_eval_hackathon_v2
docker compose up --build -d
```

Если хотите оставить старую папку, просто скопируйте поверх файлы `frontend/`, `scripts/pull_models.sh`, `.env.example`, `README.md`.

## Проверка статуса моделей

```bash
docker compose ps
curl http://localhost:8000/api/models/status
```

Логи скачивания моделей:

```bash
docker logs -f llm-eval-model-puller
```

## Как пользоваться на защите

1. Открыть UI на `http://localhost:3000`.
2. Убедиться, что 4 модели отмечены как скачанные.
3. Выбрать профиль весов: `Аналитика и СППР`, `Программирование`, `Образование` или `Скорость и экономия`.
4. Ввести задачу и ограничения.
5. Запустить сравнение.
6. Показать рейтинг, radar chart, heatmap метрик и блок «Почему победила модель».
7. Скачать Markdown-отчёт и CSV с метриками.

## Метрики

Группы критериев:

1. Качество ответа.
2. Надёжность.
3. Контекстная согласованность.
4. Практическая применимость.
5. Скорость и локальные ресурсы.

Формула:

```text
K(m) = Σ Wg × ScoreGroup(m,g) − Penalty(m)
```

Где `Wg` — вес группы в выбранном профиле, `ScoreGroup` — средневзвешенная оценка критериев группы, `Penalty` — штраф за критические проблемы.

## API

Запуск оценки:

```bash
curl -X POST http://localhost:8000/api/evaluate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "Сравни архитектуры локальной оценки LLM для хакатона",
    "profile": "analytics",
    "constraints": ["Структурированный ответ", "Не выдумывать факты"],
    "run_robustness": false,
    "max_tokens": 220,
    "temperature": 0.2
  }'
```

## Полезные команды

Остановить без удаления моделей:

```bash
docker compose down
```

Остановить и удалить скачанные модели:

```bash
docker compose down -v
```

Пересобрать только UI:

```bash
docker compose build frontend --progress=plain
docker compose up -d frontend
```

## Важно

- Сборка фронта теперь не зависит от npm и не должна зависать на `npm install`.
- Первый запуск всё равно может быть долгим из-за скачивания LLM-моделей в volume `ollama-models`.
- Ответы моделей не отправляются во внешние API: всё работает через локальный Ollama.
