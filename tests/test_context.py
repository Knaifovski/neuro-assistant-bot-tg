from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.config import ContextConfig, LLMConfig
from src.services.context import ContextService
from src.services.database import Database
from src.services.summaries import BotSummaryService
from src.utils.telegram import BotIdentity


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


def make_context_config(**overrides) -> ContextConfig:
    values = {
        "buffer_size": 100,
        "pinned_last_n": 0,
        "ttl_hours": 24,
    }
    values.update(overrides)
    return ContextConfig(**values)


async def add(
    database: Database,
    *,
    text: str,
    chat_id: int = 100,
    message_id: int | None = None,
    role: str = "user",
    is_bot: bool = False,
    author_name: str | None = None,
    now: float | None = None,
    buffer_size: int = 100,
    pinned_last_n: int = 0,
    ttl_hours: int = 24,
    pinned_ttl_hours: int = 0,
) -> int:
    return await database.add_message(
        chat_id,
        message_id=message_id,
        user_id=None if is_bot else 1,
        role=role,
        text=text,
        is_bot=is_bot,
        author_name=author_name,
        buffer_size=buffer_size,
        pinned_last_n=pinned_last_n,
        ttl_hours=ttl_hours,
        pinned_ttl_hours=pinned_ttl_hours,
        now=now,
    )


async def test_history_is_ordered_and_limited(database: Database) -> None:
    for index in range(1, 8):
        await add(database, message_id=index, text=f"message {index}")

    history = await database.get_history(100, limit=5)
    assert [item.text for item in history] == [
        "message 3",
        "message 4",
        "message 5",
        "message 6",
        "message 7",
    ]


async def test_history_excludes_current_message(database: Database) -> None:
    await add(database, message_id=1, text="old")
    await add(database, message_id=2, text="current")

    history = await database.get_history(100, limit=5, exclude_message_id=2)
    assert [item.text for item in history] == ["old"]


async def test_history_pruning_keeps_last_n(database: Database) -> None:
    for index in range(15):
        await add(
            database,
            message_id=index,
            text=f"message {index}",
            buffer_size=10,
            pinned_last_n=3,
            now=1000 + index,
        )

    history = await database.get_history(100, limit=100)
    assert len(history) == 10
    assert history[0].text == "message 5"
    assert history[-1].text == "message 14"
    assert [item.is_pinned for item in history[-3:]] == [True, True, True]


async def test_ttl_cleanup_keeps_pinned_messages(database: Database) -> None:
    base = 10_000.0
    for index in range(12):
        await add(
            database,
            message_id=index,
            text=f"message {index}",
            buffer_size=20,
            pinned_last_n=3,
            ttl_hours=1,
            now=base + index,
        )

    removed = await database.cleanup_expired_messages(
        ttl_hours=1,
        pinned_ttl_hours=0,
        now=base + 10_000,
    )
    remaining = await database.get_history(100, limit=100)
    assert removed == 9
    assert len(remaining) == 3
    assert all(item.is_pinned for item in remaining)


async def test_ttl_cleanup_removes_old_pinned_when_configured(database: Database) -> None:
    base = 10_000.0
    for index in range(5):
        await add(
            database,
            message_id=index,
            text=f"message {index}",
            buffer_size=20,
            pinned_last_n=2,
            ttl_hours=1,
            pinned_ttl_hours=1,
            now=base + index,
        )

    removed = await database.cleanup_expired_messages(
        ttl_hours=1,
        pinned_ttl_hours=1,
        now=base + 10_000,
    )
    assert removed == 5
    assert await database.count_messages(100) == 0


async def test_add_message_returns_database_id(database: Database) -> None:
    stored_id = await add(database, message_id=1, text="hello")
    assert stored_id > 0


async def test_context_window_and_bot_filter(database: Database) -> None:
    for index in range(5):
        await add(database, message_id=index, text=f"user {index}")
    await add(
        database,
        message_id=10,
        text="bot answer",
        role="assistant",
        is_bot=True,
        author_name="Сашка",
    )

    config = make_context_config(context_window_messages=3)
    service = ContextService(database, LLMConfig(), config)
    history = await service.get_history(chat_id=100)

    # Берём последние 3 сообщения окна, затем убираем из них бота.
    assert [item.text for item in history] == ["user 3", "user 4"]


class SummaryLLM:
    def __init__(self, response: str | None = None, *, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[list[dict[str, str]]] = []

    async def complete_raw(self, messages, *, max_tokens=500, temperature=0.1):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return self.response or ""


async def test_lazy_bot_summary_is_generated_and_cached(database: Database) -> None:
    await add(database, message_id=1, text="привет", author_name="Иван")
    await add(
        database,
        message_id=2,
        text="Длинный ответ бота, который нужно сократить.",
        role="assistant",
        is_bot=True,
        author_name="Сашка",
    )

    llm = SummaryLLM(
        json.dumps({"summaries": [{"id": 1, "summary": "Бот предложил созвониться."}]})
    )
    config = make_context_config(
        include_bot_messages_in_context=True,
        generate_bot_summary=True,
    )
    summaries = BotSummaryService(database, llm, config)  # type: ignore[arg-type]
    service = ContextService(database, LLMConfig(), config, summaries)

    history = await service.get_history(chat_id=100)
    assert len(history) == 2
    assert history[-1].summary == "Бот предложил созвониться."
    assert len(llm.calls) == 1

    # Повторный запрос берёт готовую summary из БД.
    history = await service.get_history(chat_id=100)
    assert history[-1].summary == "Бот предложил созвониться."
    assert len(llm.calls) == 1

    prompt = service.build_messages(history=history, current_text="что думаешь?")
    assert prompt.messages[-2] == {
        "role": "assistant",
        "content": "Бот предложил созвониться.",
    }


async def test_lazy_bot_summary_falls_back_to_text_on_llm_error(
    database: Database,
) -> None:
    await add(
        database,
        message_id=1,
        text="Ответ бота.",
        role="assistant",
        is_bot=True,
    )
    llm = SummaryLLM(error=RuntimeError("llm down"))
    config = make_context_config(
        include_bot_messages_in_context=True,
        generate_bot_summary=True,
    )
    summaries = BotSummaryService(database, llm, config)  # type: ignore[arg-type]
    service = ContextService(database, LLMConfig(), config, summaries)

    history = await service.get_history(chat_id=100)
    assert history[-1].summary == "Ответ бота."


async def test_bot_summary_is_not_generated_when_disabled(database: Database) -> None:
    await add(
        database,
        message_id=1,
        text="Ответ бота.",
        role="assistant",
        is_bot=True,
    )
    llm = SummaryLLM("{}")
    config = make_context_config(
        include_bot_messages_in_context=True,
        generate_bot_summary=False,
    )
    summaries = BotSummaryService(database, llm, config)  # type: ignore[arg-type]
    service = ContextService(database, LLMConfig(), config, summaries)

    history = await service.get_history(chat_id=100)
    assert history[-1].summary is None
    assert llm.calls == []


async def test_author_name_is_stored(database: Database) -> None:
    config = make_context_config()
    service = ContextService(database, LLMConfig(), config)
    await service.store_user(
        chat_id=100,
        message_id=1,
        user_id=1,
        text="привет",
        author_name="Иван Петров",
    )

    history = await service.get_history(chat_id=100)
    assert history[0].author_name == "Иван Петров"


async def test_context_uses_context_window(database: Database) -> None:
    for index in range(5):
        await add(database, message_id=index, text=f"message {index}")

    config = make_context_config(context_window_messages=2)
    service = ContextService(database, LLMConfig(), config)
    history = await service.get_history(chat_id=100)
    assert [item.text for item in history] == ["message 3", "message 4"]


async def test_migration_from_old_schema(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            message_id INTEGER,
            user_id INTEGER,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            text TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    connection.execute(
        """
        INSERT INTO messages (chat_id, message_id, user_id, role, text, created_at)
        VALUES (100, 1, 1, 'user', 'старое', '2026-12-07T10:00:00+00:00')
        """
    )
    connection.execute(
        """
        INSERT INTO messages (chat_id, message_id, user_id, role, text, created_at)
        VALUES (100, 2, NULL, 'assistant', 'ответ', '2026-12-07T10:01:00+00:00')
        """
    )
    connection.commit()
    connection.close()

    db = Database(path)
    await db.connect()
    try:
        messages = await db.get_recent_messages(100, limit=10)
        assert [item.text for item in messages] == ["старое", "ответ"]
        assert messages[0].created_ts > 0
        assert messages[1].is_bot is True
    finally:
        await db.close()


def test_build_prompt_uses_reply_and_detailed_suffix() -> None:
    config = LLMConfig(
        system_prompt="SYSTEM",
        detailed_suffix="SUFFIX",
        persona_prompt="",
    )
    service = ContextService(database=None, config=config, context_config=ContextConfig())  # type: ignore[arg-type]

    from src.services.database import StoredMessage

    history = [
        StoredMessage(role="user", text="u1"),
        StoredMessage(role="assistant", text="a1", is_bot=True),
        StoredMessage(role="user", text="u2"),
        StoredMessage(role="assistant", text="a2", is_bot=True),
        StoredMessage(role="user", text="u3"),
        StoredMessage(role="assistant", text="a3", is_bot=True),
    ]

    prompt = service.build_messages(
        history=history,
        current_text="current",
        replied_text="quoted",
        detailed=True,
    )

    assert prompt.messages[0] == {"role": "system", "content": "SYSTEM"}
    assert prompt.messages[-1]["role"] == "user"
    content = prompt.messages[-1]["content"]
    assert "quoted" in content
    assert "current" in content
    assert content.endswith("SUFFIX")
    # По умолчанию сообщения бота в контекст не попадают.
    assert [item["content"] for item in prompt.messages[1:-1]] == ["u1", "u2", "u3"]


def test_payload_json_roundtrip() -> None:
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]
    raw = ContextService.messages_to_json(messages)
    assert ContextService.messages_from_json(raw) == messages


def test_build_prompt_includes_web_context() -> None:
    config = LLMConfig(system_prompt="SYSTEM")
    service = ContextService(database=None, config=config, context_config=ContextConfig())  # type: ignore[arg-type]

    prompt = service.build_messages(
        history=[],
        current_text="это че за игра",
        extra_context="URL: https://example.com\nТекст страницы: Put Out The Sun",
    )

    content = prompt.messages[-1]["content"]
    assert "Put Out The Sun" in content
    assert "это че за игра" in content
    assert "Запрос пользователя:" in content


def test_system_prompt_contains_bot_identity_and_persona() -> None:
    config = LLMConfig(
        assistant_name="Сашка",
        assistant_aliases=["Сашенька", "Сандалик"],
        persona_prompt="PERSONA",
        system_prompt="RULES",
    )
    service = ContextService(database=None, config=config, context_config=ContextConfig())  # type: ignore[arg-type]

    prompt = service.build_messages(
        history=[],
        current_text="привет",
        bot_identity=BotIdentity(id=1, username="TestBot", first_name="Тест"),
    )

    system = prompt.messages[0]["content"]
    assert "@TestBot" in system
    assert "Сашка" in system
    assert "Сашенька" in system
    assert "Сандалик" in system
    assert "PERSONA" in system
    assert "RULES" in system
