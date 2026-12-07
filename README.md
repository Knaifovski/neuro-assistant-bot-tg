# neuro-assistant-bot

Личный Telegram-бот на aiogram 3.x: отвечает через DeepSeek, помнит контекст, делает
подробные ответы по кнопке, читает веб-страницы и скачивает видео с YouTube/Instagram
через yt-dlp.

## Возможности

- **ЛС** — отвечает только владельцу (`OWNER_ID`).
- **Группы** — работает только там, где состоит владелец; отвечает на `@упоминание` бота
  или reply на его сообщение.
- **Контекст** — сообщения без тега сохраняются в SQLite и учитываются в следующих ответах
  (последние 5 сообщений + текст сообщения, на которое ответили).
- **DeepSeek** — короткий ответ до 600 символов (с приоритетом краткости); по словам
  «подробно/подробнее/детально/разверни» — до 1000 символов.
- **Личность** — Сашка (Сашенька, Санечек, Санёчек, Сандалик, Санёк, Саня, Сашуля),
  дерзкий свой человек с сухим и чёрным юмором. Может подколоть и жёстко ответить на
  хамство, но без повода не токсичит. К другим участникам — «бро», «братик», «чумба».
- **Веб-страницы** — бот читает любую http(s)-ссылку, извлекает основной текст статьи
  и отвечает по нему. YouTube/Instagram по-прежнему скачиваются как видео.
- **Кнопка «🔎 Подробнее»** — детальный ответ с TTL 10 минут и кэшем повторных нажатий.
- **Видео** — YouTube/Instagram, pre-check размера, лимит 50 МБ, прогресс скачивания,
  удаление файла после отправки.
- **Ошибки** — всегда ответ `⚠️ Не смог обработать запрос: {reason}` в разрешённых чатах.
- **Rate limit** — 10 запросов в минуту на пользователя.
- **Ops** — JSON-логи с ротацией 10 МБ × 5, команда `/health`, HTTP `/health` для Docker.

## Когда бот вызывает LLM

Не каждое сообщение уходит в модель:

- **ЛС owner** — все текстовые сообщения, кроме команд.
- **Группа** — только сообщения с `@username` или reply на сообщение бота. Остальные
  сохраняются в SQLite и попадают в промпт только как часть последних 5 сообщений, когда
  бот всё-таки отвечает.
- **Команды** `/start`, `/help`, `/health` — без LLM.
- **YouTube/Instagram** — скачивание через `yt-dlp`, без LLM, если видео получено.
- **Обычная ссылка** — загрузка страницы + один запрос к LLM.
- **«🔎 Подробнее»** — отдельный запрос к LLM.
- **Rate limit** — при превышении LLM не вызывается.

Так в группе можно общаться без тега: токены не тратятся, но история копится для контекста.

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

## Обновление приложения

Порядок обновления:

1. Забрать свежий код.
2. **Обновить `config.yaml`** по разделу [«Миграция config.yaml»](#миграция-configyaml) ниже.
   Без этого старые значения из вашего конфига переопределят новые дефолты.
3. Пересобрать образ и перезапустить контейнер.
4. Проверить health и логи.

```bash
cd /path/to/neuro-assistant-bot-tg
git pull

# 1. Сохраните локальный конфиг перед правкой
cp config.yaml config.yaml.bak

# 2. Обязательно отредактируйте config.yaml:
#    - short_char_limit: 600
#    - max_output_tokens_short: 450
#    - добавьте/проверьте web:
#    - перенесите persona_prompt/system_prompt/detailed_suffix из config.example.yaml
#    Подробнее — в разделе «Миграция config.yaml» ниже.

# 3. Только после правки конфига — пересборка
docker compose up -d --build
docker compose logs -f
```

Проверка после обновления:

```bash
docker compose exec bot python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8080/health').read().decode())"
```

Важно: `docker compose restart` **не** пересоберёт образ и не установит новые зависимости.
Нужен именно `up -d --build`. А `git pull` не обновит `config.yaml`, потому что он не
хранится в git — его нужно править вручную.

Локальный запуск:

```bash
source .venv/bin/activate
git pull

# также обновите config.yaml по разделу ниже

pip install -r requirements-dev.txt
python -m src.main
```

### Миграция config.yaml

`config.yaml` не хранится в git, поэтому новые ключи нужно добавить вручную. Сравните свой
файл с `config.example.yaml` и обновите:

```yaml
llm:
  assistant_name: "Сашка"
  assistant_aliases:
    - "Сашенька"
    - "Санечек"
    - "Санёчек"
    - "Сандалик"
    - "Санёк"
    - "Саня"
    - "Сашуля"
  max_output_tokens_short: 450
  short_char_limit: 600

web:
  enabled: true
  timeout_seconds: 20
  max_bytes: 2097152
  max_chars: 12000
  max_redirects: 5
  min_text_chars: 100
```

Если в старом `config.yaml` осталось `short_char_limit: 200`, оно переопределит новый
дефолт — поменяйте на `600`. Секция `web` при отсутствии возьмёт значения по умолчанию,
но лучше прописать её явно. Поля личности (`assistant_name`, `assistant_aliases`,
`persona_prompt`) тоже имеют дефолты; чтобы изменить характер, перенесите их из
`config.example.yaml`. Если `persona_prompt` уже есть в вашем конфиге — замените его на
новый, иначе старый характер переопределит дефолт. Также желательно перенести новые
`system_prompt` и `detailed_suffix` — в них есть требование заканчивать мысль.
Схема SQLite не менялась, база `data/bot.db` совместима.

## Что нового

- **Чтение веб-страниц.** Любая http(s)-ссылка (кроме YouTube/Instagram) загружается через
  `httpx`, основной текст извлекается `trafilatura` и передаётся в DeepSeek. Бот может
  ответить, что это за игра, или пересказать статью.
- **Короткие ответы до 600 символов** вместо жёстких 200. В промпте добавлено требование
  заканчивать мысль; если ответ всё же длиннее, обрезка идёт по предложению/слову, а не
  на полуслове.
- **Подробный ответ** остался до 1000 символов.
- **Личность и самоидентификация.** Бот знает свой `@username`, имя и прозвища
  (Сашка, Сашенька, Санечек, Санёчек, Сандалик, Санёк, Саня, Сашуля), больше не путает себя с
  другим ботом. Характер — дерзкий свой человек с сухим и чёрным юмором: обычный вопрос —
  нормальный ответ, хамство — жёсткий ответ с матом и абсурдными гиперболами.
- **Честный fallback для сайтов.** Если страница отдала 403, не ответила, не является
  HTML или текст не извлёкся — бот сообщает причину, а не выдумывает содержание.
- **Безопасность веб-запросов.** Запрещены localhost/приватные IP, проверяются редиректы,
  ограничены размер страницы и время загрузки.
- **Новая зависимость:** `trafilatura` (плюс `charset-normalizer`); из-за этого нужна
  пересборка Docker-образа.

Ограничение: страницы за Cloudflare, тяжёлым JavaScript и платные статьи без headless-
браузера могут не читаться — в этом случае будет честное сообщение об ошибке.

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
| `llm` | DeepSeek API, модель, таймаут, лимиты, имя и прозвища бота, `persona_prompt`, системный промпт, `detailed_suffix`, глубина истории |
| `media` | лимит 50 МБ, таймауты, максимальная высота, `cookies_file`, JS-runtime, доп. аргументы yt-dlp |
| `web` | чтение страниц: таймаут, размер HTML, лимит текста в промпт, редиректы, User-Agent |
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

Тесты полностью локальные: сеть и Telegram API не используются, LLM/yt-dlp/HTTP-запросы
замоканы (извлечение HTML проверяется на локальном образце).

## Структура

```text
src/
├── main.py              # запуск, DI, polling, health server, graceful shutdown
├── config.py            # .env + config.yaml, pydantic-валидация
├── handlers/
│   ├── message.py       # обычные сообщения, LLM, видео, веб-страницы
│   ├── callback.py      # кнопка «Подробнее», TTL и кэш
│   └── commands.py      # /start, /help, /health, chat_member
├── services/
│   ├── llm.py           # DeepSeek API
│   ├── media.py         # yt-dlp: probe, pre-check, download, cleanup
│   ├── web.py           # httpx + trafilatura, SSRF-защита и лимиты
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
    ├── text.py          # sentence-aware обрезка
    └── texts.py
```

## Ограничения и нюансы

- **50 МБ** — лимит Telegram на видео от бота. Файлы больше отклоняются ещё до скачивания
  (если yt-dlp сообщил размеры), а также проверяются после скачивания.
- **5 секунд p95** — целевой показатель для обычных текстовых ответов, но внешний DeepSeek
  API не гарантирует latency. Запросы с чтением веб-страницы заведомо дольше: загрузка
  страницы + LLM.
- **Веб-страницы** — читаются HTML и text/plain. Cloudflare, тяжёлый JavaScript, paywall и
  сайты с обязательным логином могут не отдавать текст; бот сообщит причину.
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
- **`ModuleNotFoundError: trafilatura`** — образ не пересобран после обновления; выполните
  `docker compose up -d --build`.
- **Видео не скачивается** — проверьте `yt-dlp --version`, cookies и наличие `ffmpeg`.
- **Страница не читается** — проверьте `web.timeout_seconds`, доступность сайта, нет ли 403
  или Cloudflare; смотрите `web_fetch_failed` в логах.
- **Docker healthcheck unhealthy** — проверьте `docker compose logs`; HTTP-сервер слушает
  `0.0.0.0:8080` внутри контейнера.
- **Бот не видит сообщения без тега** — включён privacy mode в BotFather.
