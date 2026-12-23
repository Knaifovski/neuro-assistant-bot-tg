from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from aiogram.types import Chat, Message, User

from src.config import ContextConfig, LLMConfig
from src.middlewares.context import ContextMiddleware
from src.services.context import ContextService
from src.services.database import Database


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


def make_message(*, thread_id: int | None = None) -> Message:
    return Message.model_construct(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=100, type="supergroup"),
        from_user=User(
            id=7,
            is_bot=False,
            first_name="Иван",
            last_name="Петров",
            username="ivan",
        ),
        text="привет из топика",
        message_thread_id=thread_id,
    )


async def test_context_middleware_stores_thread_id(database: Database) -> None:
    context = ContextService(
        database,
        LLMConfig(),
        ContextConfig(pinned_last_n=0),
    )
    middleware = ContextMiddleware(context)
    called: list[bool] = []

    async def handler(event, data):
        called.append(True)
        return "ok"

    await middleware(handler, make_message(thread_id=55), {})
    await middleware(handler, make_message(thread_id=77), {})

    assert called == [True, True]
    topic_55 = await database.get_recent_messages(100, limit=10, thread_id=55)
    topic_77 = await database.get_recent_messages(100, limit=10, thread_id=77)
    assert [item.text for item in topic_55] == ["привет из топика"]
    assert topic_55[0].author_name == "Иван Петров (@ivan)"
    assert [item.text for item in topic_77] == ["привет из топика"]
    assert await database.get_recent_messages(100, limit=10) == []
