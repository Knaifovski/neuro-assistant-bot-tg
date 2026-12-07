from __future__ import annotations

FALLBACK_TEMPLATE = "⚠️ Не смог обработать запрос: {reason}"
RATE_LIMIT_TEMPLATE = "⏳ Слишком много запросов. Попробуйте через {seconds} сек."

DETAIL_BUTTON_TEXT = "🔎 Подробнее"
DETAIL_CALLBACK_PREFIX = "detail:"

DETAIL_EXPIRED_TEXT = "⌛ Время на подробный ответ истекло. Задайте вопрос заново."
DETAIL_NOT_FOUND_TEXT = "Запрос не найден. Задайте вопрос заново."
DETAIL_ALREADY_GONE_TEXT = "Сообщение больше недоступно."
DETAIL_WORKING_TEXT = "Готовлю подробный ответ…"

HEALTH_DENIED_TEXT = "Команда /health доступна только владельцу."

HEALTH_TEMPLATE = (
    "🩺 Статус бота\n"
    "LLM: {llm}\n"
    "yt-dlp: {ytdlp}\n"
    "Свободно на диске: {disk} МБ\n"
    "Uptime: {uptime}"
)

START_TEXT = (
    "Привет! Я личный ассистент.\n\n"
    "В личке просто напишите вопрос. В группе — упомяните меня через @ или "
    "ответьте на моё сообщение.\n"
    "Ссылку на YouTube/Instagram можно прислать для скачивания видео (до 50 МБ)."
)

HELP_TEXT = (
    "Как пользоваться:\n"
    "• ЛС — пишите вопрос без тега.\n"
    "• Группа — @упоминание или reply на моё сообщение.\n"
    "• «подробно/подробнее/детально/разверни» — развёрнутый ответ.\n"
    "• «🔎 Подробнее» под коротким ответом — детали (10 минут).\n"
    "• Ссылка YouTube/Instagram — скачать видео до 50 МБ.\n"
    "• /health — статус (только владелец)."
)

MEDIA_PROBE_TEXT = "⏳ Проверяю видео…"
MEDIA_DOWNLOADING_TEMPLATE = "⏳ Скачиваю видео: {percent}%"
MEDIA_UPLOADING_TEXT = "📤 Отправляю видео…"
MEDIA_DEFAULT_TITLE = "Видео"

MUSIC_SEARCHING_TEXT = "🔎 Ищу трек…"
MUSIC_DOWNLOADING_TEMPLATE = "⬇️ Скачиваю аудио: {current}/{total}…"
MUSIC_EMPTY_QUERY_TEMPLATE = "Уточни название трека после «{trigger}»."
