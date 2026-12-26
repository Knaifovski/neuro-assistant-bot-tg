from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import pytest

from src.config import MemoryConfig, PrivacyConfig
from src.services.database import Database
from src.services.memory import MemoryService
from src.services.privacy import PrivacyRequest, PrivacyService


class DummyLLM:
    async def complete_raw(self, *args, **kwargs) -> str:
        return ""


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


async def add_message(
    database: Database,
    *,
    chat_id: int = 100,
    thread_id: int | None = None,
    message_id: int,
    user_id: int | None = 1,
    text: str = "сообщение",
    role: str = "user",
    is_bot: bool = False,
    now: float | None = None,
    pinned_last_n: int = 0,
) -> int:
    return await database.add_message(
        chat_id,
        message_id=message_id,
        user_id=None if is_bot else user_id,
        role=role,
        text=text,
        thread_id=thread_id,
        is_bot=is_bot,
        author_name="Бот" if is_bot else "Иван",
        buffer_size=300,
        pinned_last_n=pinned_last_n,
        ttl_hours=24,
        pinned_ttl_hours=0,
        now=now,
    )


def make_privacy(
    database: Database,
    *,
    memory: MemoryService | None = None,
    now_provider=None,
    **overrides,
) -> PrivacyService:
    values = {
        "enabled": True,
        "default_count": 20,
        "max_count": 300,
        "confirmation_ttl_seconds": 10,
        "wipe_memory": True,
    }
    values.update(overrides)
    return PrivacyService(
        database,
        PrivacyConfig(**values),
        memory_service=memory,
        now_provider=now_provider,
    )


def make_memory(database: Database) -> MemoryService:
    return MemoryService(
        database,
        MemoryConfig(enabled=True),
        DummyLLM(),  # type: ignore[arg-type]
    )


async def test_parse_natural_language_requests() -> None:
    service = PrivacyService(None, PrivacyConfig())  # type: ignore[arg-type]

    request = service.parse("@bot, предыдущие 20 сообщений не читать")
    assert request == PrivacyRequest(kind="recent", count=20)

    request = service.parse("забудь последние 5 сообщений")
    assert request == PrivacyRequest(kind="recent", count=5)

    request = service.parse("забудь последние сообщения")
    assert request == PrivacyRequest(kind="recent", count=20)

    assert service.parse("забудь всё") == PrivacyRequest(kind="all")
    assert service.parse("очисти контекст") == PrivacyRequest(kind="all")
    assert service.parse("не забудь последние 20 сообщений") is None
    assert service.parse("удали последние 9999 сообщений") == PrivacyRequest(
        kind="recent",
        count=300,
    )
    assert service.parse("просто болтаем о погоде") is None


async def test_parse_period_and_reply_anchor() -> None:
    now = datetime(2026, 12, 26, 15, 30).timestamp()
    service = PrivacyService(
        None,  # type: ignore[arg-type]
        PrivacyConfig(),
        now_provider=lambda: now,
    )

    today = service.parse("забудь всё за сегодня")
    assert today is not None
    assert today.kind == "period"
    assert today.since_ts is not None
    assert datetime.fromtimestamp(today.since_ts).hour == 0
    assert today.until_ts == pytest.approx(now)

    hours = service.parse("забудь всё за последние 2 часа")
    assert hours is not None
    assert hours.kind == "period"
    assert hours.since_ts == pytest.approx(now - 2 * 3600)

    assert service.parse("забудь всё до этого", has_reply=True) == PrivacyRequest(
        kind="before"
    )
    assert service.parse("забудь всё до этого", has_reply=False) is None


async def test_parse_command_args() -> None:
    service = PrivacyService(None, PrivacyConfig())  # type: ignore[arg-type]

    assert service.parse_command_args("") == PrivacyRequest(kind="recent", count=20)
    assert service.parse_command_args("7") == PrivacyRequest(kind="recent", count=7)
    assert service.parse_command_args("all") == PrivacyRequest(kind="all")
    assert service.parse_command_args("сегодня") is not None
    assert service.parse_command_args("сегодня").kind == "period"  # type: ignore[union-attr]
    assert service.parse_command_args("2h") is not None
    assert service.parse_command_args("2h").kind == "period"  # type: ignore[union-attr]
    assert service.parse_command_args("чепуха") is None


async def test_execute_recent_deletes_last_n_command_and_details(
    database: Database,
) -> None:
    for index in range(1, 26):
        await add_message(database, message_id=index, text=f"msg {index}")
    await add_message(database, message_id=10000, text="забудь последние 20 сообщений")
    request_id = await database.create_detailed_request(
        chat_id=100,
        user_id=1,
        payload="[]",
        ttl_seconds=600,
    )
    service = make_privacy(database)

    result = await service.execute(
        PrivacyRequest(kind="recent", count=20),
        chat_id=100,
        thread_id=None,
        user_id=1,
        command_message_id=10000,
        is_owner=True,
        is_private=True,
    )

    assert result.deleted == 20
    remaining = await database.get_recent_messages(100, limit=100)
    assert [item.text for item in remaining] == [f"msg {i}" for i in range(1, 6)]
    assert await database.find_message_db_id(100, 10000) is None
    assert await database.get_detailed_request(request_id) is None


async def test_execute_all_removes_pinned_and_bot_messages(database: Database) -> None:
    for index in range(1, 6):
        await add_message(
            database,
            message_id=index,
            is_bot=index == 5,
            role="assistant" if index == 5 else "user",
            pinned_last_n=2,
        )
    service = make_privacy(database)

    result = await service.execute(
        PrivacyRequest(kind="all"),
        chat_id=100,
        thread_id=None,
        user_id=1,
        command_message_id=None,
        is_owner=True,
        is_private=True,
    )

    assert result.deleted == 5
    assert await database.get_recent_messages(100, limit=100) == []


async def test_execute_respects_thread_scope(database: Database) -> None:
    await add_message(database, message_id=1, thread_id=55, text="топик 55")
    await add_message(database, message_id=2, thread_id=77, text="топик 77")
    service = make_privacy(database)

    result = await service.execute(
        PrivacyRequest(kind="all"),
        chat_id=100,
        thread_id=55,
        user_id=1,
        command_message_id=None,
        is_owner=True,
        is_private=False,
    )

    assert result.deleted == 1
    assert await database.get_recent_messages(100, limit=10, thread_id=55) == []
    assert len(await database.get_recent_messages(100, limit=10, thread_id=77)) == 1


async def test_execute_non_owner_deletes_only_own_messages(database: Database) -> None:
    await add_message(database, message_id=1, user_id=1, text="чужое")
    await add_message(database, message_id=2, user_id=2, text="моё")
    await add_message(database, message_id=3, user_id=2, text="моё ещё")
    service = make_privacy(database)

    result = await service.execute(
        PrivacyRequest(kind="all"),
        chat_id=100,
        thread_id=None,
        user_id=2,
        command_message_id=None,
        is_owner=False,
        is_private=False,
    )

    assert result.deleted == 2
    remaining = await database.get_recent_messages(100, limit=10)
    assert [item.text for item in remaining] == ["чужое"]


async def test_execute_before_reply_anchor(database: Database) -> None:
    for index in range(1, 6):
        await add_message(database, message_id=index, text=f"msg {index}")
    await add_message(database, message_id=10000, text="забудь всё до этого")
    service = make_privacy(database)

    result = await service.execute(
        PrivacyRequest(kind="before"),
        chat_id=100,
        thread_id=None,
        user_id=1,
        command_message_id=10000,
        is_owner=True,
        is_private=True,
        replied_message_id=3,
    )

    assert result.deleted == 3
    remaining = await database.get_recent_messages(100, limit=10)
    assert [item.text for item in remaining] == ["msg 4", "msg 5"]


async def test_execute_period(database: Database) -> None:
    now = time.time()
    await add_message(database, message_id=1, text="старое", now=now - 3 * 3600)
    await add_message(database, message_id=2, text="свежее", now=now - 600)
    await add_message(database, message_id=3, text="совсем свежее", now=now - 60)
    service = make_privacy(database, now_provider=lambda: now)

    request = service.parse("забудь всё за последние 2 часа")
    assert request is not None
    result = await service.execute(
        request,
        chat_id=100,
        thread_id=None,
        user_id=1,
        command_message_id=None,
        is_owner=True,
        is_private=True,
    )

    assert result.deleted == 2
    remaining = await database.get_recent_messages(100, limit=10)
    assert [item.text for item in remaining] == ["старое"]


async def test_execute_wipes_memory_and_resets_cursor(database: Database) -> None:
    memory = make_memory(database)
    await add_message(database, message_id=1, text="осталось")
    await add_message(database, message_id=2, text="удалить")
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="ПРОФИЛЬ\nИван",
        last_message_id=0,
        updated_at=1.0,
    )
    service = make_privacy(database, memory=memory)

    result = await service.execute(
        PrivacyRequest(kind="recent", count=1),
        chat_id=100,
        thread_id=None,
        user_id=1,
        command_message_id=None,
        is_owner=True,
        is_private=True,
    )

    assert result.deleted == 1
    assert result.memory_cleared == 1
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert row.content == ""
    assert row.last_message_id == 1
    remaining = await database.get_recent_messages(100, limit=10)
    assert [item.text for item in remaining] == ["осталось"]


async def test_execute_without_messages_reports_zero(database: Database) -> None:
    service = make_privacy(database)

    result = await service.execute(
        PrivacyRequest(kind="recent", count=20),
        chat_id=100,
        thread_id=None,
        user_id=1,
        command_message_id=None,
        is_owner=True,
        is_private=True,
    )

    assert result.deleted == 0
