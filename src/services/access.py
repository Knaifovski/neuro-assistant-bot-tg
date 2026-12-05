from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from aiogram import Bot

logger = logging.getLogger(__name__)

_PRESENT_STATUSES = {"creator", "administrator", "member"}


@dataclass
class _CacheEntry:
    value: bool
    expires_at: float


class AccessService:
    """Проверяет, можно ли боту работать в чате.

    ЛС — только владелец. Группа — только если владелец состоит в ней.
    Результат проверки кэшируется, чтобы не дергать Telegram API на каждое сообщение.
    """

    def __init__(
        self,
        bot: Bot,
        owner_id: int,
        cache_ttl_seconds: float = 300.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bot = bot
        self.owner_id = owner_id
        self._cache_ttl = cache_ttl_seconds
        self._clock = clock
        self._cache: dict[int, _CacheEntry] = {}

    def is_owner(self, user_id: int | None) -> bool:
        return user_id is not None and user_id == self.owner_id

    async def is_chat_allowed(self, chat_id: int, chat_type: str) -> bool:
        if chat_type == "private":
            return chat_id == self.owner_id
        if chat_type not in {"group", "supergroup"}:
            return False
        return await self.owner_present(chat_id)

    async def owner_present(self, chat_id: int) -> bool:
        now = self._clock()
        cached = self._cache.get(chat_id)
        if cached is not None and cached.expires_at > now:
            return cached.value

        try:
            member = await self._bot.get_chat_member(chat_id=chat_id, user_id=self.owner_id)
            status = getattr(member, "status", "left")
            present = status in _PRESENT_STATUSES
            if status == "restricted":
                present = bool(getattr(member, "is_member", False))
        except Exception:
            logger.warning(
                "owner_presence_check_failed",
                extra={"chat_id": chat_id, "owner_id": self.owner_id},
                exc_info=True,
            )
            if cached is not None:
                return cached.value
            return False

        self._cache[chat_id] = _CacheEntry(value=present, expires_at=now + self._cache_ttl)
        return present

    def invalidate(self, chat_id: int) -> None:
        self._cache.pop(chat_id, None)
