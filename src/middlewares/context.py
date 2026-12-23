from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

from src.services.context import ContextService
from src.utils.telegram import (
    is_command,
    message_author_name,
    message_text,
    should_ignore_sender,
)

logger = logging.getLogger(__name__)

Handler = Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]]


class ContextMiddleware(BaseMiddleware):
    """Сохраняет входящие сообщения в историю — даже без тега (Вариант Б)."""

    def __init__(self, context: ContextService) -> None:
        self._context = context

    async def __call__(
        self,
        handler: Handler,
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if isinstance(event, Message) and not should_ignore_sender(event) and not is_command(event):
            text = message_text(event)
            if text:
                try:
                    await self._context.store_user(
                        chat_id=event.chat.id,
                        message_id=event.message_id,
                        user_id=event.from_user.id if event.from_user else None,
                        text=text,
                        thread_id=getattr(event, "message_thread_id", None),
                        author_name=message_author_name(event),
                    )
                except Exception:
                    logger.exception(
                        "context_store_failed",
                        extra={"chat_id": event.chat.id, "message_id": event.message_id},
                    )

        return await handler(event, data)
