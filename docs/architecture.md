# Архитектура

Карта потоков и точек изменения. Пользовательская документация — `README.md`,
причины решений — `docs/decisions.md`.

## 1. Точка входа

`src/main.py`:

- загружает `.env` (`EnvSettings`) и `config.yaml` (`load_config`);
- настраивает логирование и runtime-каталоги;
- создаёт сервисы и передаёт их в `dispatcher.workflow_data`;
- регистрирует middleware (`message`: `Access → Context → RateLimit`,
  `callback_query`: `Access`) и роутеры;
- запускает health server и фоновые циклы;
- запускает polling.

Новый сервис: файл в `src/services/`, создание в `main.py`, ключ в `workflow_data`,
параметр в handler.

## 2. Поток сообщения

`src/handlers/message.py::handle_message`:

1. игнор ботов и команд, проверка адресации (mention, text_mention, reply или
   имя/алиас из `llm.assistant_trigger_names` при `llm.respond_to_name`);
2. стикер/GIF/фото/картинка → `_handle_vision_media` (описание фото
   сохраняется в историю);
3. неподдерживаемое медиа (видео, кружок) → отказ;
4. приватная очистка контекста (`privacy.py`) и явные команды памяти
   («запомни …», «что ты обо мне помнишь») — раньше остальных фич;
5. strong digest;
6. явный пересказ видео (`video_summary` + ссылка) → `_handle_video_summary`;
7. явная ссылка → media/web;
8. guard;
9. weak digest → `IntentRouter`;
10. явная музыка;
11. prefilter → router;
12. help;
13. обычный LLM (с блоком долгой памяти `<<<USER_MEMORY>>>` и фоновым
    пакетным обновлением памяти); при `reactions.enabled` короткий ответ может
    нести маркер `[[react:эмодзи]]` → реакция на сообщение (D-022); при
    `memes.enabled` маркер `[[meme: идея]]` или явная просьба «скинь мем» →
    фоновая генерация рисованного мема через `memes.py` (D-024).

Порядок важен и зафиксирован D-006, D-015, D-017 и D-018. Менять его — только
осознанно и с тестами.

## 3. Слои

- `handlers` — Telegram I/O и выбор сценария.
- `services` — бизнес-логика и слой данных (`src/services/database.py`: SQLite,
  история, TTL/pinned, detailed_requests, `user_memory`; память — `memory.py`;
  приватная очистка — `privacy.py`; реакции — `reactions.py`; мемы — `memes.py`;
  пересказ видео — `video_summary.py` и клиент DeepSeek ASR `asr.py`).
- `middlewares` — доступ, сохранение контекста, rate limit.
- `utils` — общие функции, тексты, логирование.

Поток: handler → service → database / внешний API → handler отвечает пользователю.

## 4. Конфиг и данные

- `.env` → `EnvSettings` в `src/config.py`.
- `config.yaml` → pydantic-модели; у конфиг-моделей `extra="forbid"`.
- Новый ключ YAML без поля в модели ломает запуск.
- Новый env-параметр: `EnvSettings` + `.env.example` + README.
- SQLite: `data/bot.db`, `src/services/database.py`; сообщения привязаны к
  `(chat_id, thread_id)`, `thread_id` берётся из `message.message_thread_id`.
  Долгая память — таблица `user_memory` (`user_id`, `chat_id` = 0 при
  `memory.scope: per_user`); адресованные сообщения помечаются `is_addressed`.
  Приватная очистка удаляет строки и перезаписывает страницы
  (`PRAGMA secure_delete=ON`, `wal_checkpoint(TRUNCATE)`).
- Очистка и удаление: фоновые циклы в `src/main.py`.
- HTTP `/health`: `health.host` / `health.port`, `src/services/health.py`;
  при `status: "degraded"` тоже возвращает 200.

## 5. Рецепты изменений

### Новая команда

1. Handler в `src/handlers/commands.py`.
2. Пункт меню в `set_my_commands` в `src/main.py`.
3. Текст в `src/utils/texts.py`.
4. Тест в `tests/test_handlers.py`.
5. Запись в `docs/decisions.md`, если меняется поведение.

### Новый ключ `config.yaml`

1. Поле в `src/config.py`.
2. Пример в `config.example.yaml`.
3. Раздел README «Миграция config.yaml».
4. `tests/test_config.py`.
5. Решение, если меняется дефолт или поведение.

### Новая env-переменная

1. Поле в `EnvSettings`.
2. `.env.example`.
3. README.
4. Использование в `main.py` или сервисе.

### Новый триггер или правило роутинга

1. Deterministic-триггер — `src/services/digest.py`, музыка — `src/services/music.py`,
   мемы — `src/services/memes.py`.
2. Неоднозначные фразы — `src/services/intent.py`.
3. Порядок — `handle_message`.
4. Тесты `test_digest.py`, `test_intent.py`, `test_handlers.py`.
5. Связанные решения: D-002, D-004, D-006.

### Новый сервис

1. Файл в `src/services/`.
2. Создание в `src/main.py`.
3. Ключ в `dispatcher.workflow_data`.
4. Параметр в handler.
5. Тест.
6. Обновить `AGENTS.md` и этот файл.

### Новая зависимость

1. `requirements.txt` или `requirements-dev.txt`.
2. `Dockerfile` при необходимости.
3. README, если меняется установка.
4. Решение, если выбор архитектурный.

## 6. Связанные решения

- Контекст и история: D-001, D-003, D-007, D-008, D-011, D-013.
- Дайджест и роутер: D-002, D-004.
- Музыка: D-005, D-009.
- Ссылки и приоритеты: D-006, D-015.
- Пересказ видео и ASR: D-015.
- Vision и медиа: D-010, D-011, D-014.
- Память и приватность: D-017, D-018.
- Реакции: D-022.
- Мемы: D-024.
