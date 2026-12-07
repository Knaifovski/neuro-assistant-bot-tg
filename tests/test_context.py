from __future__ import annotations

from pathlib import Path

import pytest

from src.config import LLMConfig
from src.services.context import ContextService
from src.services.database import Database
from src.utils.telegram import BotIdentity


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


async def test_history_is_ordered_and_limited(database: Database) -> None:
    for index in range(1, 8):
        await database.add_message(
            100,
            message_id=index,
            user_id=1,
            role="user",
            text=f"message {index}",
            keep=100,
        )

    history = await database.get_history(100, limit=5)
    assert [item.text for item in history] == [
        "message 3",
        "message 4",
        "message 5",
        "message 6",
        "message 7",
    ]


async def test_history_excludes_current_message(database: Database) -> None:
    await database.add_message(100, message_id=1, user_id=1, role="user", text="old", keep=100)
    await database.add_message(100, message_id=2, user_id=1, role="user", text="current", keep=100)

    history = await database.get_history(100, limit=5, exclude_message_id=2)
    assert [item.text for item in history] == ["old"]


async def test_history_pruning(database: Database) -> None:
    for index in range(15):
        await database.add_message(
            100,
            message_id=index,
            user_id=1,
            role="user",
            text=f"message {index}",
            keep=10,
        )

    history = await database.get_history(100, limit=100)
    assert len(history) == 10
    assert history[0].text == "message 5"
    assert history[-1].text == "message 14"


async def test_detailed_request_cache_and_ttl(database: Database) -> None:
    request_id = await database.create_detailed_request(
        chat_id=100,
        user_id=1,
        payload='[{"role":"user","content":"hi"}]',
        ttl_seconds=600,
    )

    request = await database.get_detailed_request(request_id)
    assert request is not None
    assert request.answer is None
    assert not request.is_expired()

    await database.set_detailed_answer(request_id, "answer")
    request = await database.get_detailed_request(request_id)
    assert request is not None
    assert request.answer == "answer"
    assert request.is_expired(request.expires_at + 1)


async def test_scheduled_deletions(database: Database) -> None:
    deletion_id = await database.schedule_deletion(
        chat_id=100,
        message_id=500,
        delay_seconds=60,
        now=1000.0,
    )

    assert await database.get_due_deletions(now=1059.0) == []
    due = await database.get_due_deletions(now=1061.0)
    assert len(due) == 1
    assert due[0].chat_id == 100
    assert due[0].message_id == 500

    await database.remove_scheduled_deletion(deletion_id)
    assert await database.get_due_deletions(now=2000.0) == []


def test_build_prompt_uses_reply_and_detailed_suffix() -> None:
    config = LLMConfig(
        history_messages=5,
        system_prompt="SYSTEM",
        detailed_suffix="SUFFIX",
        persona_prompt="",
    )
    service = ContextService(database=None, config=config, context_keep=100)  # type: ignore[arg-type]

    from src.services.database import StoredMessage

    history = [
        StoredMessage(role="user", text="u1"),
        StoredMessage(role="assistant", text="a1"),
        StoredMessage(role="user", text="u2"),
        StoredMessage(role="assistant", text="a2"),
        StoredMessage(role="user", text="u3"),
        StoredMessage(role="assistant", text="a3"),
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
    # Берём последние 5 сообщений истории.
    assert [item["content"] for item in prompt.messages[1:-1]] == ["a1", "u2", "a2", "u3", "a3"]


def test_payload_json_roundtrip() -> None:
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]
    raw = ContextService.messages_to_json(messages)
    assert ContextService.messages_from_json(raw) == messages


def test_build_prompt_includes_web_context() -> None:
    config = LLMConfig(history_messages=5, system_prompt="SYSTEM")
    service = ContextService(database=None, config=config, context_keep=100)  # type: ignore[arg-type]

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
    service = ContextService(database=None, config=config, context_keep=100)  # type: ignore[arg-type]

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
    assert "не отрицай" in system.lower()
