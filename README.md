# neuro-assistant-bot

Личный Telegram-бот на aiogram 3.x: отвечает через DeepSeek, помнит контекст, делает
подробные ответы по кнопке и скачивает видео с YouTube/Instagram через yt-dlp.

## Возможности

- **ЛС** — отвечает только владельцу (`OWNER_ID`).
- **Группы** — работает только там, где состоит владелец; отвечает на `@упоминание` бота
  или reply на его сообщение.
- **Контекст** — сообщения без тега сохраняются в SQLite и учитываются в следующих ответах
  (последние 5 сообщений + текст сообщения, на которое ответили).
- **DeepSeek** — короткий ответ до 200 символов; по словам «подробно/подробнее/детально/
  разверни» — до 1000 символов.
- **Кнопка «🔎 Подробнее»** — детальный ответ с TTL 10 минут и кэшем повторных нажатий.
- **Видео** — YouTube/Instagram, pre-check размера, лимит 50 МБ, прогресс скачивания,
  удаление файла после отправки.
- **Ошибки** — всегда ответ `⚠️ Не смог обработать запрос: {reason}` в разрешённых чатах.
- **Rate limit** — 10 запросов в минуту на пользователя.
- **Ops** — JSON-логи с ротацией 10 МБ × 5, команда `/health`, HTTP `/health` для Docker.

## Быстрый старт (Docker)

### 1. Подготовьте бота

1. Создайте бота у [@BotFather](https://t.me/BotFather), получите `BOT_TOKEN`.
2. Получите API-ключ DeepSeek: <https://platform.deepseek.com/>.
3. Узнайте свой Telegram ID (например, через [@userinfobot](https://t.me/userinfobot)).

### 2. Важно: privacy mode

Чтобы бот видел сообщения без тега и мог сохранять их в контекст, **выключите privacy mode**:

- `@BotFather` → `/setprivacy` → выберите бота → `Disable`.
- После изменения настроек **удалите и заново добавьте бота в группу** (Telegram применяет
  настройку при следующем добавлении).
- Альтернатива — сделать бота администратором группы. Но privacy mode всё равно лучше
  выключить.

Если privacy mode включён, бот будет получать только упоминания/reply/команды, и контекст
будет неполным. Отвечать он всё равно сможет.

### 3. Конфигурация

```bash
cp .env.example .env
cp config.example.yaml config.yaml
```

Заполните `.env`:

```env
BOT_TOKEN=123456789:AA...
DEEPSEEK_API_KEY=sk-...
OWNER_ID=123456789
```

Секреты в git не попадают: `.env`, `config.yaml`, `cookies.txt` есть в `.gitignore`.

### 4. Каталоги и права

```bash
mkdir -p data logs tmp_media
```

В контейнере бот работает от пользователя UID/GID `1000`. На Linux выдайте права на
bind-mount каталоги:

```bash
sudo chown -R 1000:1000 data logs tmp_media
```

`config.yaml` должен быть читаем пользователем UID 1000 (достаточно `644`).

### 5. Запуск

```bash
docker compose up -d --build
docker compose logs -f
```

Проверка:

```bash
docker compose exec bot python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8080/health').read().decode())"
```

Остановка:

```bash
docker compose down
```

## Локальный запуск (без Docker)

Нужны Python 3.11+, `ffmpeg`, `yt-dlp`. Для YouTube желателен JS-runtime (Deno или Node).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
cp config.example.yaml config.yaml
# заполните .env

mkdir -p data logs tmp_media
python -m src.main
```

`config.yaml` и `.env` ищутся в текущем каталоге. Путь к конфигу можно переопределить:

```bash
CONFIG_PATH=/path/to/config.yaml python -m src.main
```

## Конфигурация

Основные параметры — в `config.yaml`:

| Секция | Что задаёт |
|---|---|
| `llm` | DeepSeek API, модель, таймаут, лимиты токенов/символов, системный промпт, `detailed_suffix`, глубина истории |
| `media` | лимит 50 МБ, таймауты, максимальная высота, `cookies_file`, JS-runtime, доп. аргументы yt-dlp |
| `rate_limit` | 10 запросов/60 сек, исключение для владельца |
| `database` | путь к SQLite и сколько сообщений хранить на чат |
| `logging` | уровень, каталог, ротация 10 МБ × 5 |
| `health` | адрес/порт HTTP-эндпоинта |
| `access` | TTL кэша проверки присутствия владельца |
| `detailed_callback_ttl_seconds` | TTL кнопки «Подробнее» (600 сек) |

Если меняете `health.port`, обновите URL в `healthcheck` в `docker-compose.yml`.

Ключи `max_output_tokens_short`, `max_output_tokens_detailed`, `detailed_suffix` названы
так же, как в ТЗ.

## Cookies для YouTube/Instagram

Публичные видео обычно работают без cookies. Для приватного контента, Instagram и части
YouTube может понадобиться `cookies.txt` в формате Netscape:

1. Положите файл рядом с проектом.
2. В `config.yaml` укажите `media.cookies_file: cookies.txt`.
3. В `docker-compose.yml` раскомментируйте volume:

```yaml
- ./cookies.txt:/app/cookies.txt:ro
```

Файл содержит сессионные данные — не коммитьте его.

## Health

- Telegram: `/health` — только для владельца. Показывает LLM ping, версию yt-dlp,
  свободное место и uptime.
- HTTP: `GET /health` на порту `8080` внутри контейнера. Используется Docker healthcheck.
  Наружу порт не проброшен.

Пример ответа:

```json
{
  "status": "ok",
  "uptime_seconds": 123.4,
  "llm_ok": true,
  "ytdlp_version": "2026.11.23",
  "disk_free_mb": 80270
}
```

## Тесты

```bash
source .venv/bin/activate
pytest
```

Тесты полностью локальные: сеть и Telegram API не используются, LLM/yt-dlp замоканы.

## Структура

```text
src/
├── main.py              # запуск, DI, polling, health server, graceful shutdown
├── config.py            # .env + config.yaml, pydantic-валидация
├── handlers/
│   ├── message.py       # обычные сообщения, LLM, видео
│   ├── callback.py      # кнопка «Подробнее», TTL и кэш
│   └── commands.py      # /start, /help, /health, chat_member
├── services/
│   ├── llm.py           # DeepSeek API
│   ├── media.py         # yt-dlp: probe, pre-check, download, cleanup
│   ├── context.py       # история и сборка промпта
│   ├── database.py      # SQLite (WAL), история, detailed_requests
│   ├── access.py        # owner/чат, кэш getChatMember
│   ├── ratelimit.py     # скользящее окно
│   └── health.py        # /health + aiohttp сервер
├── middlewares/
│   ├── access.py
│   ├── context.py
│   └── ratelimit.py
└── utils/
    ├── errors.py        # безопасные причины ошибок
    ├── logging.py       # JSON + ротация
    ├── telegram.py      # mention/reply, typing, detailed-слова
    └── texts.py
```

## Ограничения и нюансы

- **50 МБ** — лимит Telegram на видео от бота. Файлы больше отклоняются ещё до скачивания
  (если yt-dlp сообщил размеры), а также проверяются после скачивания.
- **5 секунд p95** — целевой показатель, но внешний DeepSeek API не гарантирует latency.
  Бот использует короткий `max_tokens` и не включает стриминг.
- **Присутствие владельца** определяется через `getChatMember` и кэшируется на 5 минут.
  После выхода владельца из группы бот может ещё до 5 минут считать чат разрешённым.
- **Instagram** часто требует cookies/авторизации. Без них часть ссылок завершится
  сообщением об ошибке.
- **YouTube** может требовать JS-runtime и/или cookies. В Docker-образ уже добавлен Deno.
  Локально установите Deno/Node или задайте `media.js_runtimes`.
- **Rate limit** хранится в памяти и сбрасывается при перезапуске контейнера.
- **Контекст** хранится в SQLite (`./data/bot.db`) и переживает перезапуск. Команды и
  сообщения ботов в историю не пишутся.
- **Видео без подписи** (стикеры, голосовые и т.п.) в контекст не сохраняются — только
  текст и подписи к медиа.

## Troubleshooting

- **`Не найден config.yaml`** — скопируйте `config.example.yaml` в `config.yaml`.
- **`Permission denied` на data/logs/tmp_media** — см. раздел про UID 1000.
- **`yt-dlp не установлен`** — проверьте `media.ytdlp_path` и `docker compose logs`.
- **Видео не скачивается** — проверьте `yt-dlp --version`, cookies и наличие `ffmpeg`.
- **Docker healthcheck unhealthy** — проверьте `docker compose logs`; HTTP-сервер слушает
  `0.0.0.0:8080` внутри контейнера.
- **Бот не видит сообщения без тега** — включён privacy mode в BotFather.
