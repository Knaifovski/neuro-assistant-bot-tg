from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject

from src.services.access import AccessService

logger = logging.getLogger(__name__)

Handler = Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]]


class AccessMiddleware(BaseMiddleware):
    """Отсекает ЛС не-владельца и чаты, где владельца нет."""

    def __init__(self, access: AccessService, owner_id: int) -> None:
        self._access = access
        self._owner_id = owner_id

    def _chat(self, event: TelegramObject) -> Any | None:
        if isinstance(event, Message):
            return event.chat
        if isinstance(event, CallbackQuery):
            return event.message.chat if event.message is not None else None
        return None

    async def __call__(
        self,
        handler: Handler,
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        chat = self._chat(event)
        if chat is None:
            return None

        allowed = await self._access.is_chat_allowed(chat.id, chat.type)
        if not allowed:
            logger.debug(
                "access_denied",
                extra={"chat_id": chat.id, "chat_type": chat.type},
            )
            return None

        return await handler(event, data)
