# neuro-assistant-bot

Личный Telegram-бот на aiogram 3.x: отвечает через DeepSeek, помнит контекст, делает
подробные ответы по кнопке, читает веб-страницы, ищет и скачивает музыку, а также видео
с YouTube/Instagram через yt-dlp.

## Возможности

- **ЛС** — отвечает только владельцу (`OWNER_ID`).
- **Группы** — работает только там, где состоит владелец; отвечает на `@упоминание` бота
  или reply на его сообщение.
- **Контекст** — сообщения без тега сохраняются в SQLite и учитываются в следующих ответах
  (окно `context.context_window_messages`, по умолчанию 10 сообщений + текст сообщения,
  на которое ответили).
- **Хранение контекста** — до `context.buffer_size` сообщений на чат, TTL обычных
  сообщений `context.ttl_hours` (24 часа), последние `context.pinned_last_n` (10)
  сообщений закреплены и не удаляются по TTL. Очистка — при старте и раз в
  `context.cleanup_interval_minutes`.
- **Дайджест и саммари** — «что я пропустил?», «дайджест», «сводка чата»,
  «саммари по 50 сообщениям». Бот делает reply на сообщение с триггером и кратко
  пересказывает обсуждение. Поддерживаются периоды «за сегодня/вчера/час/N часов/неделю»
  и автоопределение горячего всплеска по паузам между сообщениями.
- **DeepSeek** — короткий ответ до 600 символов (с приоритетом краткости); по словам
  «подробно/подробнее/детально/разверни» — до 1000 символов.
- **Стикеры** — статические стикеры с упоминанием бота распознаются через DeepSeek Vision
  (`deepseek-flash`) и передаются в обычный LLM как контекст. Анимированные и видео-стикеры
  обрабатываются по связанному `emoji`.
- **Личность** — Сашка (Сашенька, Санечек, Санёчек, Сандалик, Санёк, Саня, Сашуля),
  дерзкий свой человек с сухим и чёрным юмором. Может подколоть и жёстко ответить на
  хамство, но без повода не токсичит. К другим участникам — «бро», «братик», «чумба».
- **Веб-страницы** — бот читает любую http(s)-ссылку, извлекает основной текст статьи
  и отвечает по нему. YouTube/Instagram по-прежнему скачиваются как видео.
- **Кнопка «🔎 Подробнее»** — детальный ответ с TTL 10 минут и кэшем повторных нажатий.
- **Видео** — YouTube/Instagram, pre-check размера, лимит 50 МБ, прогресс скачивания,
  удаление файла после отправки.
- **Музыка** — по фразам «найди трек/песню/музыку» ищет на YouTube, отбирает кандидатов
  локальным скорингом и DeepSeek, скачивает mp3 192 kbps (до 3 треков) и присылает
  аудио ответом. Локальные файлы удаляются сразу, сообщения с треками — через 10 минут.
- **Ошибки** — безопасный ответ в разрешённых чатах: обычно
  `⚠️ Не смог обработать запрос: {reason}`, для дайджеста — `Не смог сделать сводку: {reason}`.
- **Rate limit** — 10 запросов в минуту на пользователя.
- **Ops** — JSON-логи с ротацией 10 МБ × 5, команда `/health`, HTTP `/health` для Docker.

## Когда бот вызывает LLM

Не каждое сообщение уходит в модель:

- **ЛС owner** — все текстовые сообщения, кроме команд.
- **Группа** — только сообщения с `@username` или reply на сообщение бота. Остальные
  сохраняются в SQLite и попадают в промпт только как часть окна
  `context.context_window_messages`, когда бот всё-таки отвечает.
- **Команды** `/start`, `/help`, `/health` — без LLM.
- **Дайджест/саммари** — по триггерной фразе в адресованном сообщении: один запрос
  к LLM на сводку. «Суть» сообщений бота при включённом `generate_bot_summary`
  генерируется лениво и пакетно.
- **YouTube/Instagram** — скачивание через `yt-dlp`, без LLM, если видео получено.
- **Музыкальный триггер** — `yt-dlp` ищет кандидатов, затем локальный скоринг и
  (если включено) один LLM-запрос для ранжирования. Обычный LLM для понимания
  намерения не используется.
- **Обычная ссылка** — загрузка страницы + один запрос к LLM.
- **Статический стикер** — скачивание `.webp`, один запрос к DeepSeek Vision, затем
  обычный LLM с описанием стикера.
- **Анимированный/видео-стикер** — без Vision; `emoji` стикера передаётся в обычный LLM.
- **Видео, GIF, кружки** — Vision не применяется; бот сообщает, что не распознаёт такие медиа.
- **«🔎 Подробнее»** — отдельный запрос к LLM.
- **Rate limit** — при превышении LLM и Vision не вызываются.

Так в группе можно общаться без тега: токены не тратятся, но история копится для контекста.

## Пример музыки

```text
@NeuroSashkaBot найди трек kme dota звание
```

Бот ищет 8 кандидатов, отбирает подходящие, скачивает mp3 и присылает аудио ответом.
По умолчанию — до 3 треков, сообщения с аудио удаляются через 10 минут.

Триггеры настраиваются в `music.trigger_phrases`; по умолчанию есть варианты
«найди трек», «найди тречок», «найди музон», «скачай песню», «кинь тречок»,
«скинь музло», «закинь трек», «поищи музыку» и другие.

Ошибки музыки: «Не нашёл трек…», «Нашёл, но скачать не смог…», «файл больше лимита
Telegram (50 МБ)», «Скачивание заняло слишком много времени» или
«Ошибка при поиске: причина».

## Пример дайджеста

```text
@NeuroSashkaBot что я пропустил?
@NeuroSashkaBot дайджест за час
@NeuroSashkaBot сводка по последним 100
@NeuroSashkaBot саммари по 50 сообщениям
```

- Без периода бот ищет «горячий всплеск»: идёт от последнего сообщения назад,
  пока пауза между соседними сообщениями не превысит `digest.burst_gap_minutes`.
  Если всплеск не найден — берёт все сообщения из БД или последние
  `digest.message_count`.
- «По N сообщениям» имеет приоритет над периодом. N ограничивается
  `context.buffer_size` и фактическим количеством сообщений.
- Период больше `context.ttl_hours` не считается частично: бот честно сообщает,
  что данные столько не хранятся.
- Сообщения бота попадают в дайджест при
  `digest.include_bot_messages_in_digest=true`; вместо полного текста может
  использоваться `summary`, если включён `generate_bot_summary`.

Бот видит только сообщения с момента добавления в чат. Историю «до» Telegram
ботам не отдаёт — это ограничение платформы.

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

context:
  buffer_size: 300
  ttl_hours: 24
  pinned_last_n: 10
  pinned_ttl_hours: 0
  cleanup_interval_minutes: 60
  context_window_messages: 10
  include_bot_messages_in_context: false
  generate_bot_summary: false
  use_bot_summary_in_context: true

digest:
  enabled: true
  trigger_phrases:
    - "что я пропустил"
    - "что пропустил"
    - "дайджест"
    - "дайджеста"
    - "сводка чата"
    - "сводка"
    - "сводку"
    - "саммари"
  message_count: 50
  max_output_tokens: 800
  max_input_chars: 30000
  max_output_chars: 4000
  include_bot_messages_in_digest: true
  use_bot_summary_in_digest: true
  burst_gap_minutes: 30
  burst_fallback_to_all: true
  summary_by_count_enabled: true
  min_messages_for_summary: 5
  period_patterns:
    - pattern: 'за\s+сегодня'
      kind: today
    - pattern: 'за\s+вчера'
      kind: yesterday
    - pattern: 'за\s+(?:последний\s+)?час'
      kind: hours
      hours: 1
    - pattern: 'за\s+(?:последние\s+)?(?P<hours>\d+)\s+час(?:а|ов)?'
      kind: hours
      hours_group: hours
    - pattern: 'за\s+(?:последнюю\s+)?неделю'
      kind: hours
      hours: 168

vision:
  enabled: true
  model: deepseek-flash
  timeout_seconds: 30
  download_timeout_seconds: 30
  max_output_tokens: 120
  max_description_chars: 400
  detail: low
  max_file_size_kb: 1024

web:
  enabled: true
  timeout_seconds: 20
  max_bytes: 2097152
  max_chars: 12000
  max_redirects: 5
  min_text_chars: 100

music:
  enabled: true
  search_count: 8
  max_tracks: 3
  llm_rerank: true
  min_confidence: 0.55
  min_local_score: 0.35
  max_duration_sec: 900
  reject_live: true
  audio_format: "mp3"
  audio_quality: "192"
  search_timeout_sec: 30
  download_timeout_sec: 120
  max_file_size_mb: 50
  delete_sent_after_sec: 600
```

Если в старом `config.yaml` осталось `short_char_limit: 200`, оно переопределит новый
дефолт — поменяйте на `600`. Секции `vision`, `web` и `music` при отсутствии возьмут значения
по умолчанию, но лучше прописать их явно. `music.delete_sent_after_sec: 0` отключает
автоудаление сообщений с треками. Поля личности (`assistant_name`, `assistant_aliases`,
`persona_prompt`) тоже имеют дефолты; чтобы изменить характер, перенесите их из
`config.example.yaml`. Если `persona_prompt` уже есть в вашем конфиге — замените его на
новый, иначе старый характер переопределит дефолт. Также желательно перенести новые
`system_prompt` и `detailed_suffix` — в них есть требование заканчивать мысль.
Таблица `messages` мигрирует автоматически: добавятся `is_bot`, `author_name`, `summary`,
`is_pinned` и `created_ts`. Старые строки не теряются при миграции, но при первом старте
бот пересчитывает закреплённые сообщения (`context.pinned_last_n`) и удаляет всё, что
просрочено по новым `ttl_hours`/`pinned_ttl_hours`.

Старые ключи `llm.history_messages` и `database.context_keep` принимаются, но больше не
влияют на работу — используйте `context.context_window_messages` и
`context.buffer_size`. В логах будет предупреждение `deprecated_config_key`.

Если в вашем `config.yaml` есть `llm.history_messages`, он не сломает запуск, но глубина
контекста теперь задаётся только в `context`.

## Что нового

- **Хранение контекста с TTL и закреплением.** До `context.buffer_size` сообщений на чат,
  обычные сообщения живут `context.ttl_hours`, последние `context.pinned_last_n` не
  удаляются по TTL. Очистка при старте и по расписанию.
- **Дайджест и саммари.** Триггеры «что я пропустил», «дайджест», «сводка чата»,
  «саммари по N сообщениям». Периоды, автоопределение всплеска, ограничения по TTL и
  buffer_size, reply на сообщение с триггером.
- **Ленивая суть сообщений бота.** При `context.generate_bot_summary=true` бот пакетно
  сокращает свои сообщения и кэширует `summary` в SQLite.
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
- **Поиск и скачивание музыки.** Триггеры «найди трек/песню/музыку», поиск 8 кандидатов,
  локальный скоринг + DeepSeek-ранжирование, до 3 аудио, mp3 192 kbps.
- **Автоудаление треков.** Локальные файлы удаляются сразу после отправки; сообщения с
  аудио в Telegram — через `delete_sent_after_sec` (по умолчанию 10 минут), с сохранением
  задач в SQLite между перезапусками.
- **Стикеры и Vision.** Статические стикеры отправляются в `deepseek-flash` как base64 WebP,
  описание попадает в обычный LLM. Анимированные и видео-стикеры используют `emoji`.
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
| `llm` | DeepSeek API, модель, таймаут, лимиты, имя и прозвища бота, `persona_prompt`, системный промпт, `detailed_suffix` |
| `vision` | распознавание статических стикеров: `deepseek-flash`, промпт, лимиты и `detail` |
| `media` | лимит 50 МБ, таймауты, максимальная высота, `cookies_file`, JS-runtime, доп. аргументы yt-dlp |
| `web` | чтение страниц: таймаут, размер HTML, лимит текста в промпт, редиректы, User-Agent |
| `music` | триггеры, поиск/ранжирование, до 3 треков, mp3 192 kbps, лимиты и автоудаление |
| `context` | buffer_size, TTL, закреплённые сообщения, окно контекста и флаги сообщений бота |
| `digest` | триггеры, периоды, всплеск, лимиты и промпт дайджеста/саммари |
| `rate_limit` | 10 запросов/60 сек, исключение для владельца |
| `database` | путь к SQLite (устаревший `context_keep` игнорируется) |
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
│   ├── message.py       # обычные сообщения, LLM, стикеры, видео, веб-страницы
│   ├── callback.py      # кнопка «Подробнее», TTL и кэш
│   └── commands.py      # /start, /help, /health, chat_member
├── services/
│   ├── llm.py           # DeepSeek API
│   ├── vision.py        # DeepSeek Vision: base64 WebP → описание стикера
│   ├── media.py         # yt-dlp: probe, pre-check, download, cleanup
│   ├── music.py         # поиск YouTube, скоринг/LLM-ранжирование, mp3, cleanup
│   ├── web.py           # httpx + trafilatura, SSRF-защита и лимиты
│   ├── context.py       # история, окно контекста и сборка промпта
│   ├── summaries.py     # ленивая пакетная summary для сообщений бота
│   ├── digest.py        # дайджест, периоды, всплеск, саммари по N
│   ├── database.py      # SQLite (WAL), история, TTL/pinned, detailed_requests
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
    ├── text.py          # sentence-aware обрезка и русские склонения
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
- **Музыка** — поиск идёт через YouTube; приватные, geo-заблокированные и DRM-треки могут
  не скачаться. Лимит — 50 МБ на файл, до `max_tracks` треков за запрос, таймаут
  скачивания 120 сек. Автоудаление сообщений с аудио работает, только если у бота есть
  право удалять свои сообщения; Telegram ограничивает удаление 48 часами.
- **Rate limit** хранится в памяти и сбрасывается при перезапуске контейнера.
- **Контекст** хранится в SQLite (`./data/bot.db`) и переживает перезапуск. Команды и
  сообщения сторонних ботов в историю не пишутся; сообщения самого бота пишутся с флагом
  `is_bot`.
- **TTL контекста** — по умолчанию 24 часа. Последние `pinned_last_n` сообщений
  закреплены и остаются после TTL; остальные удаляются при старте и раз в
  `cleanup_interval_minutes`.
- **Источник дайджеста** — только сообщения, которые бот видел сам с момента добавления
  в чат. Telegram не отдаёт ботам историю «до»; частичных сводок за периоды больше
  `ttl_hours` нет.
- **Периоды «сегодня/вчера»** считаются по локальной таймзоне сервера. В Docker задайте
  `TZ`, например `TZ=Europe/Moscow`, иначе контейнер будет жить по UTC.
- **Видео без подписи** (стикеры, голосовые и т.п.) в контекст не сохраняются — только
  текст и подписи к медиа.
- **Vision** работает только со статическими изображениями. Бот не анализирует видео,
  анимации, GIF, анимированные и видео-стикеры. Для анимированных/видео-стикеров
  используется их `emoji`, для остальных медиа — короткий отказ.

## Troubleshooting

- **`Не найден config.yaml`** — скопируйте `config.example.yaml` в `config.yaml`.
- **`Permission denied` на data/logs/tmp_media** — см. раздел про UID 1000.
- **`yt-dlp не установлен`** — проверьте `media.ytdlp_path` и `docker compose logs`.
- **`ModuleNotFoundError: trafilatura`** — образ не пересобран после обновления; выполните
  `docker compose up -d --build`.
- **Видео не скачивается** — проверьте `yt-dlp --version`, cookies и наличие `ffmpeg`.
- **Музыка не ищется/не скачивается** — проверьте `music.trigger_phrases`, `yt-dlp`,
  cookies и `ffmpeg`; смотрите `music_*` в логах.
- **Треки не удаляются из чата** — проверьте `music.delete_sent_after_sec`, права бота на
  удаление сообщений и `scheduled_message_delete_failed` в логах.
- **Дайджест говорит, что мало сообщений** — проверьте `digest.min_messages_for_summary`,
  `context.buffer_size` и TTL: старые сообщения могли быть удалены.
- **Сводка за вчера/неделю не делается** — это ожидаемо, если период больше
  `context.ttl_hours`; бот не делает частичных сводок.
- **Стикер не распознаётся** — проверьте `vision.enabled`, `vision.model: deepseek-flash`,
  ключ `DEEPSEEK_API_KEY` и логи `sticker_*`. Анимация и видео в Vision не отправляются.
- **Страница не читается** — проверьте `web.timeout_seconds`, доступность сайта, нет ли 403
  или Cloudflare; смотрите `web_fetch_failed` в логах.
- **Docker healthcheck unhealthy** — проверьте `docker compose logs`; HTTP-сервер слушает
  `0.0.0.0:8080` внутри контейнера.
- **Бот не видит сообщения без тега** — включён privacy mode в BotFather.
