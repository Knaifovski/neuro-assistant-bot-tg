from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

from src.config import LLMConfig, RateLimitConfig
from src.services.ratelimit import RateLimiter
from src.utils.telegram import (
    BotIdentity,
    is_addressed_to_bot,
    is_command,
    message_has_media,
    message_text,
    should_ignore_sender,
)
from src.utils.texts import RATE_LIMIT_TEMPLATE

logger = logging.getLogger(__name__)

Handler = Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]]


class RateLimitMiddleware(BaseMiddleware):
    """Считает только запросы к LLM/видео, а не обычные сообщения для контекста."""

    def __init__(
        self,
        limiter: RateLimiter,
        identity: BotIdentity,
        owner_id: int,
        config: RateLimitConfig,
        llm_config: LLMConfig | None = None,
    ) -> None:
        self._limiter = limiter
        self._identity = identity
        self._owner_id = owner_id
        self._config = config
        self._llm_config = llm_config

    async def __call__(
        self,
        handler: Handler,
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not isinstance(event, Message):
            return await handler(event, data)
        if should_ignore_sender(event) or is_command(event):
            return await handler(event, data)
        if not message_text(event) and not message_has_media(event):
            return await handler(event, data)
        assistant_names = (
            self._llm_config.assistant_trigger_names
            if self._llm_config is not None
            else ()
        )
        if not is_addressed_to_bot(
            event,
            self._identity,
            assistant_names=assistant_names,
        ):
            return await handler(event, data)

        user_id = event.from_user.id if event.from_user else 0
        if self._config.exempt_owner and user_id == self._owner_id:
            return await handler(event, data)

        allowed, remaining = await self._limiter.hit(user_id)
        if not allowed:
            logger.info(
                "rate_limited",
                extra={"user_id": user_id, "chat_id": event.chat.id, "retry_after": remaining},
            )
            try:
                await event.reply(RATE_LIMIT_TEMPLATE.format(seconds=remaining))
            except Exception:
                logger.warning("rate_limit_reply_failed", exc_info=True)
            return None

        return await handler(event, data)
