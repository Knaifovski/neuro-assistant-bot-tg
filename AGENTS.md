# AGENTS.md

Правила для AI-агентов в репозитории AiTgBot. Пользовательская документация и
структура проекта — в `README.md`.

## Журнал решений

Единственный источник истины по значимым продуктовым и техническим решениям —
`docs/decisions.md`. Не дублируй решения в README и других файлах.

### Когда обновлять журнал

Значимое изменение:

- меняет пользовательское поведение;
- меняет роутинг, триггеры или приоритеты;
- добавляет, удаляет или меняет ключ/дефолт конфига;
- меняет схему БД или миграцию;
- фиксирует архитектурный выбор или tradeoff;
- заменяет ранее принятое решение.

Незначимое изменение:

- багфикс, возвращающий задуманное поведение;
- рефакторинг без изменения поведения;
- тесты, форматирование, опечатки;
- косметическая правка документации.

Если сомневаешься — добавь короткую запись.

### Перед планированием значимого изменения

1. Найди связанные требования в `docs/decisions.md`.
2. Если план меняет или отменяет существующее требование, явно напиши в плане:

   > В `docs/decisions.md` есть требование `D-XXX`: «…».
   > В планируемом изменении оно будет **скорректировано / удалено**.

3. Дождись подтверждения пользователя и только потом приступай к реализации.
4. После подтверждения обнови или удали запись и синхронизируй индекс решений.

### Формат записи

- Добавь новый `D-XXX` или обнови существующий.
- Если решение отменяет старое — создай новый `D-XXX`, удали старую запись
  и укажи в новом решении «Отменяет D-XXX».
- Обнови индекс в `docs/decisions.md`.
- Пиши по-русски, кратко: контекст, решение, причина, последствия.
- Не копируй код и большие списки — указывай путь к файлу или конфигу.

## Карта изменений

| Задача | Сначала смотреть | Тесты |
|---|---|---|
| Запуск, DI, middleware, фоновые задачи | `src/main.py` | `tests/test_handlers.py` |
| Команды и меню Telegram | `src/handlers/commands.py`, `src/main.py`, `src/utils/texts.py` | `tests/test_handlers.py` |
| Кнопка «Подробнее» | `src/handlers/callback.py`, `src/services/database.py` | `tests/test_callback.py` |
| Роутинг сообщений | `src/handlers/message.py::handle_message` | `tests/test_handlers.py` |
| LLM и промпты | `src/services/llm.py`, `src/services/context.py`, `src/config.py`, `config.example.yaml` | `tests/test_llm.py`, `tests/test_context.py` |
| Контекст и история | `src/services/context.py`, `src/services/database.py`, `src/middlewares/context.py` | `tests/test_context.py` |
| Дайджест, саммари, роутер | `src/services/digest.py`, `src/services/intent.py`, `src/services/summaries.py` | `tests/test_digest.py`, `tests/test_intent.py` |
| Музыка и видео | `src/services/music.py`, `src/services/media.py`, `_handle_music` / `_handle_media` | `tests/test_music.py`, `tests/test_media.py` |
| Веб и ссылки | `src/services/web.py`, `_handle_web` | `tests/test_web.py` |
| Стикеры, GIF, фото и vision | `src/services/vision.py`, `src/services/frames.py`, `_handle_vision_media` | `tests/test_vision.py`, `tests/test_frames.py`, `tests/test_handlers.py` |
| Конфиг и env | `src/config.py`, `.env.example`, `config.example.yaml`, README | `tests/test_config.py` |
| Зависимости и Docker | `requirements*.txt`, `Dockerfile`, `docker-compose.yml`, `src/services/health.py` | smoke + `/health` |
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
