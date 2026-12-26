from __future__ import annotations

import logging

from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message

from src.config import AppConfig
from src.services.database import Database
from src.services.privacy import PrivacyEraseResult, PrivacyRequest, PrivacyService
from src.utils.errors import fallback_message
from src.utils.text import plural_ru
from src.utils.texts import (
    PRIVACY_ERASED_TEMPLATE,
    PRIVACY_MEMORY_NOTE,
    PRIVACY_NOTHING_TEXT,
)

logger = logging.getLogger(__name__)


def _format_result(result: PrivacyEraseResult) -> str:
    if result.deleted <= 0:
        text = PRIVACY_NOTHING_TEXT
    else:
        word = plural_ru(result.deleted, "сообщение", "сообщения", "сообщений")
        text = PRIVACY_ERASED_TEMPLATE.format(count=result.deleted, word=word)
    if result.memory_cleared:
        text += PRIVACY_MEMORY_NOTE
    return text


async def execute_privacy_request(
    message: Message,
    request: PrivacyRequest,
    *,
    privacy_service: PrivacyService,
    db: Database,
    app_config: AppConfig,
    owner_id: int = 0,
) -> PrivacyEraseResult | None:
    user_id = message.from_user.id if message.from_user else None
    chat_type = getattr(message.chat, "type", "private")
    is_private = chat_type == "private"
    is_owner = bool(owner_id and user_id == owner_id)
    replied = message.reply_to_message
    replied_message_id = replied.message_id if replied is not None else None
    result: PrivacyEraseResult | None = None
    try:
        result = await privacy_service.execute(
            request,
            chat_id=message.chat.id,
            thread_id=getattr(message, "message_thread_id", None),
            user_id=user_id,
            command_message_id=message.message_id,
            is_owner=is_owner,
            is_private=is_private,
            replied_message_id=replied_message_id,
        )
        text = _format_result(result)
    except Exception as exc:
        logger.exception("privacy_erase_failed", extra={"chat_id": message.chat.id})
        text = fallback_message(exc)

    try:
        sent = await message.reply(text)
    except TelegramAPIError:
        logger.warning("privacy_reply_failed", exc_info=True)
        return result

    delay = app_config.privacy.confirmation_ttl_seconds
    if sent is not None and delay > 0:
        try:
            await db.schedule_deletion(
                chat_id=message.chat.id,
                message_id=sent.message_id,
                delay_seconds=delay,
            )
        except Exception:
            logger.exception(
                "privacy_delete_schedule_failed",
                extra={"chat_id": message.chat.id, "message_id": sent.message_id},
            )
    return result
