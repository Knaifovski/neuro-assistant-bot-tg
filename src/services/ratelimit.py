from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """Скользящее окно: не больше N запросов за window_seconds на пользователя."""

    def __init__(
        self,
        *,
        limit: int,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._events: dict[int, deque[float]] = {}
        self._lock = asyncio.Lock()

    async def hit(self, user_id: int) -> tuple[bool, int]:
        """Регистрирует попытку. Возвращает (разрешено, секунд_до_сброса)."""

        now = self._clock()
        async with self._lock:
            events = self._events.setdefault(user_id, deque())
            boundary = now - self._window
            while events and events[0] <= boundary:
                events.popleft()

            if len(events) >= self._limit:
                remaining = max(1, math.ceil(self._window - (now - events[0])))
                return False, remaining

            events.append(now)
            return True, 0

    async def reset(self, user_id: int | None = None) -> None:
        async with self._lock:
            if user_id is None:
                self._events.clear()
            else:
                self._events.pop(user_id, None)
