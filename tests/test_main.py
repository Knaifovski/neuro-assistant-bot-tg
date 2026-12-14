from __future__ import annotations

import asyncio
from types import SimpleNamespace

from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError

from src.main import _deletion_loop


class FakeDatabase:
    def __init__(self, due: list[SimpleNamespace]) -> None:
        self._due = due
        self._calls = 0
        self.removed: list[int] = []

    async def get_due_deletions(self) -> list[SimpleNamespace]:
        self._calls += 1
        if self._calls == 1:
            return self._due
        return []

    async def remove_scheduled_deletion(self, deletion_id: int) -> None:
        self.removed.append(deletion_id)


class FakeBot:
    def __init__(self, errors: dict[int, Exception]) -> None:
        self._errors = errors
        self.deleted: list[int] = []

    async def delete_message(self, *, chat_id: int, message_id: int) -> None:
        if message_id in self._errors:
            raise self._errors[message_id]
        self.deleted.append(message_id)


async def test_deletion_loop_removes_and_keeps_transient_failures() -> None:
    due = [
        SimpleNamespace(id=1, chat_id=10, message_id=101),
        SimpleNamespace(id=2, chat_id=10, message_id=102),
        SimpleNamespace(id=3, chat_id=10, message_id=103),
    ]
    bot = FakeBot(
        {
            102: TelegramBadRequest(None, "message to delete not found"),  # type: ignore[arg-type]
            103: TelegramNetworkError(None, "network error"),  # type: ignore[arg-type]
        }
    )
    database = FakeDatabase(due)

    task = asyncio.create_task(_deletion_loop(bot, database))  # type: ignore[arg-type]
    try:
        await asyncio.sleep(0.05)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert bot.deleted == [101]
    # Успешное и постоянное (BadRequest) удаление убираются, временное — остаётся на повтор.
    assert database.removed == [1, 2]
