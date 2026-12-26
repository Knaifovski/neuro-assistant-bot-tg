# AGENTS.md

Правила для AI-агентов в репозитории AiTgBot. Пользовательская документация и
структура проекта — в `README.md`.

## Журнал решений

Единственный источник истины по значимым продуктовым и техническим решениям —
`docs/decisions.md`. Когда и как его обновлять — в разделах «Когда обновлять»
и «Правила ведения» этого файла. Не дублируй решения в README и других файлах.

### Перед планированием значимого изменения

1. Найди связанные требования в `docs/decisions.md`.
2. Если план меняет или отменяет существующее требование, явно напиши в плане:

   > В `docs/decisions.md` есть требование `D-XXX`: «…».
   > В планируемом изменении оно будет **скорректировано / удалено**.

3. Дождись подтверждения пользователя и только потом приступай к реализации.
4. После подтверждения обнови или удали запись и синхронизируй индекс решений.

## Карта изменений

| Задача | Сначала смотреть | Тесты |
|---|---|---|
| Запуск, DI, middleware, фоновые задачи | `src/main.py` | `tests/test_handlers.py`, `tests/test_main.py` |
| Команды и меню Telegram | `src/handlers/commands.py`, `src/main.py`, `src/utils/texts.py` | `tests/test_handlers.py` |
| Кнопка «Подробнее» | `src/handlers/callback.py`, `src/services/database.py` | `tests/test_callback.py` |
| Роутинг сообщений | `src/handlers/message.py::handle_message` | `tests/test_handlers.py` |
| LLM и промпты | `src/services/llm.py`, `src/services/context.py`, `src/config.py`, `config.example.yaml` | `tests/test_llm.py`, `tests/test_context.py` |
| Контекст и история | `src/services/context.py`, `src/services/database.py`, `src/middlewares/context.py` | `tests/test_context.py` |
| Память о пользователях | `src/services/memory.py`, `src/services/context.py`, `src/handlers/message.py`, `src/handlers/commands.py`, `src/services/digest.py` | `tests/test_memory.py` |
| Реакции-эмодзи | `src/services/reactions.py`, `src/services/llm.py`, `src/handlers/message.py::_handle_llm` | `tests/test_reactions.py`, `tests/test_llm.py`, `tests/test_handlers.py` |
| Мемы | `src/services/memes.py`, `src/services/llm.py`, `src/handlers/message.py::_handle_llm` | `tests/test_memes.py`, `tests/test_llm.py`, `tests/test_handlers.py` |
| Приватная очистка контекста | `src/services/privacy.py`, `src/services/database.py`, `src/handlers/message.py`, `src/handlers/commands.py` | `tests/test_privacy.py` |
| Дайджест, саммари, роутер | `src/services/digest.py`, `src/services/intent.py`, `src/services/summaries.py` | `tests/test_digest.py`, `tests/test_intent.py` |
| Музыка и видео | `src/services/music.py`, `src/services/media.py`, `src/handlers/message.py::_handle_music` / `_handle_media` | `tests/test_music.py`, `tests/test_media.py` |
| Веб и ссылки | `src/services/web.py`, `src/handlers/message.py::_handle_web` | `tests/test_web.py` |
| Пересказ видео | `src/services/video_summary.py`, `src/services/asr.py`, `src/handlers/message.py::_handle_video_summary` | `tests/test_video_summary.py`, `tests/test_asr.py` |
| Стикеры, GIF, фото и vision | `src/services/vision.py`, `src/services/frames.py`, `src/handlers/message.py::_handle_vision_media` | `tests/test_vision.py`, `tests/test_frames.py`, `tests/test_handlers.py` |
| Конфиг и env | `src/config.py`, `.env.example`, `config.example.yaml`, README | `tests/test_config.py` |
| Зависимости и Docker | `requirements*.txt`, `Dockerfile`, `docker-compose.yml`, `src/services/health.py` | `tests/test_health.py` |
| Доступ и rate limit | `src/middlewares/access.py`, `src/middlewares/ratelimit.py`, `src/services/access.py`, `src/services/ratelimit.py` | `tests/test_access.py`, `tests/test_ratelimit.py` |
| БД и фоновые задачи | `src/services/database.py`, `src/main.py` | `tests/test_context.py`, `tests/test_handlers.py` |
| Логи, ошибки, утилиты | `src/utils/logging.py`, `src/utils/errors.py`, `src/utils/telegram.py`, `src/utils/text.py`, `src/utils/texts.py` | `tests/test_logging.py`, `tests/test_errors.py`, `tests/test_telegram_utils.py` |

Перед правкой:

1. Найди тест по ключевому слову: `rg "фича" tests`.
2. Открой `handle_message` или нужный `_handle_*`, а не весь `message.py`.
3. Проверь `docs/decisions.md` на связанное решение.
4. Подробные потоки и рецепты — в `docs/architecture.md`.

Если добавил/удалил сервис, handler, middleware или точку входа — обнови эту
таблицу и `docs/architecture.md`.

## Команды

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
pytest tests/test_music.py -q
python -m src.main
```

Для запуска нужны `.env` и `config.yaml` — их нет в git.

## Конфиг и секреты

- Не коммить `.env`, `config.yaml`, `cookies.txt`, `data/`, `logs/`, `tmp_media/`.
- Новые ключи добавляй в `config.example.yaml`.
- При изменении конфига обновляй README, раздел «Миграция config.yaml».
- Если меняется дефолт или поведение — добавь запись в `docs/decisions.md`.
- Секреты не пиши в логи, тесты и сообщения об ошибках.

## Код и тесты

- Минимальный diff; не рефакторь несвязанные файлы.
- Следуй текущему стилю: `async/await`, pydantic-конфиги, существующие сервисы.
- Документация и пользовательские тексты — на русском; код и идентификаторы —
  на английском.
- Пользовательские тексты — в `src/utils/texts.py`.
- Тесты локальные: сеть, Telegram, LLM, yt-dlp и HTTP не вызывай; используй
  моки и фейки.
- На изменение поведения добавляй или обновляй тест.
- Сначала запускай целевой тест, потом весь `pytest`.

## Границы изменений

- `TechnicalSolution.txt` — исходное ТЗ; не переписывай без запроса.
- Не трогай `.venv`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, `data/`,
  `logs/`, `tmp_media/`.
- Не добавляй зависимости без необходимости.
- Не коммить без явной просьбы.
- Если задача неоднозначна — задай вопрос, а не угадывай.

## Чеклист завершения

- [ ] `pytest` проходит.
- [ ] Если менялись ключи/дефолты — обновлены `config.example.yaml` и README.
- [ ] Если изменение значимое — обновлён `docs/decisions.md`.
- [ ] Связанные `D-XXX` проверены; изменения/удаления требований анонсированы
      и подтверждены.
- [ ] Карта изменений и `docs/architecture.md` актуальны, если менялась структура.
- [ ] Секреты и временные файлы не попали в diff.
