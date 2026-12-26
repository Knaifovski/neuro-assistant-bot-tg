from __future__ import annotations

import logging

from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message

from src.services.memory import MemoryService
from src.utils.texts import (
    MEMORY_EMPTY_TEXT,
    MEMORY_FAILED_TEXT,
    MEMORY_GROUP_EMPTY_TEXT,
    MEMORY_GROUP_HEADER_TEMPLATE,
    MEMORY_GROUP_OFF_TEXT,
    MEMORY_HEADER_TEMPLATE,
    MEMORY_REMEMBER_EMPTY_TEXT,
    MEMORY_REMEMBERED_TEXT,
)

logger = logging.getLogger(__name__)


async def _safe_reply(message: Message, text: str) -> None:
    try:
        await message.reply(text)
    except TelegramAPIError:
        logger.warning("memory_reply_failed", exc_info=True)


async def handle_memory_show(
    message: Message,
    *,
    memory_service: MemoryService,
) -> None:
    user_id = message.from_user.id if message.from_user else None
    chat_type = getattr(message.chat, "type", "private")
    if chat_type != "private":
        if getattr(memory_service, "show_in_groups_mode", "brief") == "off":
            await _safe_reply(message, MEMORY_GROUP_OFF_TEXT)
            return
        try:
            public = await memory_service.get_public_text(
                user_id=user_id,
                chat_id=message.chat.id,
            )
        except Exception:
            logger.exception("memory_public_show_failed", extra={"chat_id": message.chat.id})
            await _safe_reply(message, MEMORY_FAILED_TEXT)
            return
        if not public:
            await _safe_reply(message, MEMORY_GROUP_EMPTY_TEXT)
            return
        await _safe_reply(message, MEMORY_GROUP_HEADER_TEMPLATE.format(memory=public))
        return
    try:
        memory = await memory_service.get_memory_text(
            user_id=user_id,
            chat_id=message.chat.id,
        )
    except Exception:
        logger.exception("memory_show_failed", extra={"chat_id": message.chat.id})
        await _safe_reply(message, MEMORY_FAILED_TEXT)
        return
    if not memory:
        await _safe_reply(message, MEMORY_EMPTY_TEXT)
        return
    await _safe_reply(message, MEMORY_HEADER_TEMPLATE.format(memory=memory))


async def handle_memory_remember(
    message: Message,
    *,
    fact: str,
    memory_service: MemoryService,
) -> None:
    fact = (fact or "").strip()
    if not fact:
        await _safe_reply(message, MEMORY_REMEMBER_EMPTY_TEXT)
        return
    user_id = message.from_user.id if message.from_user else None
    try:
        updated = await memory_service.remember(
            user_id=user_id,
            chat_id=message.chat.id,
            fact=fact,
        )
    except Exception:
        logger.exception("memory_remember_failed", extra={"chat_id": message.chat.id})
        updated = False
    await _safe_reply(message, MEMORY_REMEMBERED_TEXT if updated else MEMORY_FAILED_TEXT)
