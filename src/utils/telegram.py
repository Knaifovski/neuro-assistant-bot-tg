from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache

from aiogram import Bot
from aiogram.types import Message

logger = logging.getLogger(__name__)

DETAILED_WORDS_RE = re.compile(
    r"(?<![\w])("
    r"подробн\w*|детальн\w*|разверн\w*|"
    r"разжуй|разжевать|по\s+шагам|распиши|расписать|углубленно"
    r")(?![\w])",
    re.IGNORECASE,
)

HELP_RE = re.compile(
    r"(?<![\w])("
    r"что\s+ты\s+умеешь|что\s+умеешь|"
    r"какие\s+(?:есть\s+)?команд\w*|"
    r"помощь\s+по\s+боту|"
    r"как\s+пользоваться|"
    r"что\s+ты\s+можешь|что\s+можешь"
    r")(?![\w])",
    re.IGNORECASE,
)

HELP_EXACT_RE = re.compile(r"^\s*(?:помощь|help|хелп)\s*[!?.]*\s*$", re.IGNORECASE)

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


@dataclass(frozen=True)
class BotIdentity:
    id: int
    username: str
    first_name: str = ""


@dataclass(frozen=True)
class VisionMedia:
    """Медиа, которое можно отправить в Vision."""

    kind: str
    file_id: str
    file_size: int | None = None
    thumbnail_id: str | None = None
    thumbnail_size: int | None = None
    emoji: str | None = None
    is_static: bool = False
    can_extract_frame: bool = False
    is_gif: bool = False
    store_in_history: bool = False

    @property
    def kind_accusative(self) -> str:
        return "гифку" if self.is_gif else self.kind


def message_text(message: Message) -> str:
    return (message.text or message.caption or "").strip()


def message_author_name(message: Message) -> str | None:
    """Уникальная подпись автора: «Имя (@username)», иначе имя, @username или id."""

    user = getattr(message, "from_user", None)
    if user is None:
        return None
    name = str(getattr(user, "full_name", "") or "").strip()
    username = str(getattr(user, "username", "") or "").strip()
    handle = ""
    if username:
        handle = username if username.startswith("@") else f"@{username}"
    if name and handle and handle.casefold() != name.casefold():
        return f"{name} ({handle})"[:100]
    if name:
        return name[:100]
    if handle:
        return handle[:100]
    return str(user.id)[:100]


def message_has_media(message: Message) -> bool:
    return any(
        getattr(message, name, None) is not None
        for name in ("photo", "sticker", "animation", "video", "video_note", "document")
    )


def _thumbnail_fields(thumbnail: object | None) -> tuple[str | None, int | None]:
    if thumbnail is None:
        return None, None
    file_id = getattr(thumbnail, "file_id", None)
    if not file_id:
        return None, None
    size = getattr(thumbnail, "file_size", None)
    return str(file_id), size if isinstance(size, int) else None


def _photo_size_bytes(photo: object) -> int | None:
    file_size = getattr(photo, "file_size", None)
    return file_size if isinstance(file_size, int) else None


def _photo_area(photo: object) -> int:
    width = getattr(photo, "width", 0)
    height = getattr(photo, "height", 0)
    if isinstance(width, int) and isinstance(height, int):
        return width * height
    return 0


def _photo_key(photo: object) -> tuple[int, int]:
    return (_photo_area(photo), _photo_size_bytes(photo) or 0)


def _pick_photo_size(
    photos: object,
    *,
    max_file_size_bytes: int | None,
) -> object | None:
    candidates = [
        photo for photo in photos or () if getattr(photo, "file_id", None)
    ]
    if not candidates:
        return None
    if max_file_size_bytes is None:
        return max(candidates, key=_photo_key)

    within_limit = [
        photo
        for photo in candidates
        if _photo_size_bytes(photo) is None
        or (_photo_size_bytes(photo) or 0) <= max_file_size_bytes
    ]
    if within_limit:
        return max(within_limit, key=_photo_key)
    return min(candidates, key=_photo_key)


def detect_vision_media(
    message: Message,
    *,
    max_file_size_bytes: int | None = None,
) -> VisionMedia | None:
    """Возвращает медиа, которое можно распознать через Vision, или None."""

    photo_size = _pick_photo_size(
        getattr(message, "photo", None),
        max_file_size_bytes=max_file_size_bytes,
    )
    if photo_size is not None:
        return VisionMedia(
            kind="фото",
            file_id=str(photo_size.file_id),
            file_size=_photo_size_bytes(photo_size),
            is_static=True,
            store_in_history=True,
        )

    sticker = getattr(message, "sticker", None)
    if sticker is not None:
        file_id = getattr(sticker, "file_id", None)
        if not file_id:
            return None
        emoji = str(getattr(sticker, "emoji", "") or "").strip() or None
        file_size = getattr(sticker, "file_size", None)
        if not isinstance(file_size, int):
            file_size = None

        is_animated = bool(getattr(sticker, "is_animated", False))
        is_video = bool(getattr(sticker, "is_video", False))
        if not is_animated and not is_video:
            return VisionMedia(
                kind="стикер",
                file_id=str(file_id),
                file_size=file_size,
                emoji=emoji,
                is_static=True,
            )

        thumbnail_id, thumbnail_size = _thumbnail_fields(
            getattr(sticker, "thumbnail", None)
        )
        return VisionMedia(
            kind="видео-стикер" if is_video else "анимированный стикер",
            file_id=str(file_id),
            file_size=file_size,
            thumbnail_id=thumbnail_id,
            thumbnail_size=thumbnail_size,
            emoji=emoji,
            can_extract_frame=is_video,
        )

    animation = getattr(message, "animation", None)
    if animation is not None:
        file_id = getattr(animation, "file_id", None)
        if not file_id:
            return None
        file_size = getattr(animation, "file_size", None)
        thumbnail_id, thumbnail_size = _thumbnail_fields(
            getattr(animation, "thumbnail", None)
        )
        return VisionMedia(
            kind="гифка",
            file_id=str(file_id),
            file_size=file_size if isinstance(file_size, int) else None,
            thumbnail_id=thumbnail_id,
            thumbnail_size=thumbnail_size,
            can_extract_frame=True,
            is_gif=True,
        )

    document = getattr(message, "document", None)
    if document is not None:
        mime_type = str(getattr(document, "mime_type", "") or "").lower()
        if mime_type == "image/gif":
            file_id = getattr(document, "file_id", None)
            if not file_id:
                return None
            file_size = getattr(document, "file_size", None)
            thumbnail_id, thumbnail_size = _thumbnail_fields(
                getattr(document, "thumbnail", None)
            )
            return VisionMedia(
                kind="гифка",
                file_id=str(file_id),
                file_size=file_size if isinstance(file_size, int) else None,
                thumbnail_id=thumbnail_id,
                thumbnail_size=thumbnail_size,
                can_extract_frame=True,
                is_gif=True,
            )
        if mime_type in {"image/jpeg", "image/jpg", "image/png", "image/webp"}:
            file_id = getattr(document, "file_id", None)
            if not file_id:
                return None
            file_size = getattr(document, "file_size", None)
            return VisionMedia(
                kind="картинка",
                file_id=str(file_id),
                file_size=file_size if isinstance(file_size, int) else None,
                is_static=True,
                store_in_history=True,
            )
    return None


def unsupported_media_kind(message: Message) -> str | None:
    """Возвращает тип медиа, которое бот не отправляет в Vision."""

    if getattr(message, "animation", None) is not None:
        return None

    if getattr(message, "video", None) is not None:
        return "видео"
    if getattr(message, "video_note", None) is not None:
        return "видео-кружок"

    document = getattr(message, "document", None)
    if document is not None:
        mime_type = str(getattr(document, "mime_type", "") or "").lower()
        if mime_type.startswith("video/"):
            return "видео"
    return None


def is_command(message: Message) -> bool:
    # Достаточно проверки префикса: Telegram-команды всегда начинаются с "/".
    return (message.text or "").lstrip().startswith("/")


def is_detailed_request(text: str) -> bool:
    return bool(DETAILED_WORDS_RE.search(text or ""))


def is_help_request(text: str) -> bool:
    value = text or ""
    return bool(HELP_RE.search(value) or HELP_EXACT_RE.match(value))


def _utf16_slice(text: str, offset: int, length: int) -> str:
    """Telegram считает offset/length в UTF-16 code units."""

    encoded = text.encode("utf-16-le")
    return encoded[offset * 2 : (offset + length) * 2].decode("utf-16-le", errors="ignore")


def _normalize_name(value: str) -> str:
    return value.casefold().replace("ё", "е").strip()


@lru_cache(maxsize=32)
def _assistant_name_pattern(names: tuple[str, ...]) -> re.Pattern[str] | None:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in names:
        value = _normalize_name(raw)
        if value and value not in seen:
            seen.add(value)
            normalized.append(value)
    if not normalized:
        return None
    alternatives = "|".join(
        re.escape(name) for name in sorted(normalized, key=len, reverse=True)
    )
    return re.compile(rf"(?<![\w@])(?:{alternatives})(?![\w@])")


def mentions_assistant_name(text: str, names: Sequence[str]) -> bool:
    """True, если в тексте есть имя/алиас ассистента как отдельное слово."""

    if not text or not names:
        return False
    pattern = _assistant_name_pattern(tuple(names))
    if pattern is None:
        return False
    without_urls = _URL_RE.sub(" ", text)
    return bool(pattern.search(_normalize_name(without_urls)))


def is_addressed_to_bot(
    message: Message,
    identity: BotIdentity,
    *,
    assistant_names: Sequence[str] = (),
) -> bool:
    if message.chat.type == "private":
        return True

    text = message.text or message.caption or ""
    entities = message.entities if message.text else message.caption_entities
    username = identity.username.casefold()

    for entity in entities or ():
        if entity.type == "mention" and username:
            mentioned = _utf16_slice(text, entity.offset, entity.length).lstrip("@").casefold()
            if mentioned == username:
                return True
        elif entity.type == "text_mention":
            user = getattr(entity, "user", None)
            if user is not None and user.id == identity.id:
                return True

    if assistant_names and mentions_assistant_name(text, assistant_names):
        return True

    replied = message.reply_to_message
    return bool(
        replied is not None
        and replied.from_user is not None
        and replied.from_user.id == identity.id
    )


def replied_text(message: Message) -> str | None:
    replied = message.reply_to_message
    if replied is None:
        return None
    text = (replied.text or replied.caption or "").strip()
    return text or None


def should_ignore_sender(message: Message) -> bool:
    if message.from_user is None:
        return True
    return bool(message.from_user.is_bot)


@asynccontextmanager
async def chat_action(
    bot: Bot | None,
    chat_id: int,
    action: str = "typing",
    *,
    interval: float = 4.0,
) -> AsyncIterator[None]:
    """Держит заданный статус («печатает», «загружает видео» и т.п.), пока идёт запрос."""

    if bot is None:  # pragma: no cover - защита от сообщений без привязанного бота
        yield
        return

    stop = asyncio.Event()

    async def send() -> None:
        try:
            await bot.send_chat_action(chat_id=chat_id, action=action)
        except Exception:
            logger.debug("send_chat_action failed", exc_info=True)

    async def loop() -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except TimeoutError:
                await send()

    # Первое действие отправляем сразу, не дожидаясь фоновой задачи: так анимация
    # появляется даже при очень быстром ответе.
    await send()
    task = asyncio.create_task(loop(), name=f"chat-action-{action}")
    try:
        yield
    finally:
        stop.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@asynccontextmanager
async def typing_indicator(bot: Bot, chat_id: int) -> AsyncIterator[None]:
    """Держит статус «печатает», пока выполняется запрос."""

    async with chat_action(bot, chat_id, "typing"):
        yield
