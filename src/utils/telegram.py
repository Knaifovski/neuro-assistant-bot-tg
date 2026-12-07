from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from aiogram import Bot
from aiogram.types import Message

logger = logging.getLogger(__name__)

DETAILED_WORDS_RE = re.compile(
    r"(?<![\w])(подробно|подробнее|подробней|детально|разверни|развернуть)(?![\w])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BotIdentity:
    id: int
    username: str
    first_name: str = ""


def message_text(message: Message) -> str:
    return (message.text or message.caption or "").strip()


def is_command(message: Message) -> bool:
    # Достаточно проверки префикса: Telegram-команды всегда начинаются с "/".
    return (message.text or "").lstrip().startswith("/")


def is_detailed_request(text: str) -> bool:
    return bool(DETAILED_WORDS_RE.search(text or ""))


def _utf16_slice(text: str, offset: int, length: int) -> str:
    """Telegram считает offset/length в UTF-16 code units."""

    encoded = text.encode("utf-16-le")
    return encoded[offset * 2 : (offset + length) * 2].decode("utf-16-le", errors="ignore")


def is_addressed_to_bot(message: Message, identity: BotIdentity) -> bool:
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
