from __future__ import annotations

from pathlib import Path

import pytest

from src.config import ContextConfig, DigestConfig, LLMConfig, MemoryConfig
from src.services.context import ContextService
from src.services.database import Database
from src.services.digest import DigestRequest, DigestService
from src.services.memory import (
    MemoryService,
    extract_public_section,
    redact_sensitive,
)
from src.utils.errors import LLMError


class FakeMemoryLLM:
    def __init__(self, responses: list[str | Exception] | None = None) -> None:
        self.responses = list(responses or [])
        self.raw_calls: list[dict] = []

    async def complete_raw(
        self,
        messages,
        *,
        max_tokens: int = 500,
        temperature: float = 0.1,
        thinking_disabled: bool = False,
    ) -> str:
        self.raw_calls.append(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "thinking_disabled": thinking_disabled,
            }
        )
        if not self.responses:
            return "ПРОФИЛЬ\nИван"
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


def make_context(database: Database) -> ContextService:
    return ContextService(
        database,
        LLMConfig(),
        ContextConfig(pinned_last_n=0),
    )


async def add_addressed(
    database: Database,
    *,
    user_id: int = 1,
    chat_id: int = 100,
    message_id: int,
    text: str,
    addressed: bool = True,
) -> int:
    context = make_context(database)
    row_id = await context.store_user(
        chat_id=chat_id,
        message_id=message_id,
        user_id=user_id,
        text=text,
        author_name="Иван",
    )
    if addressed:
        await database.mark_message_addressed(chat_id, message_id)
    return int(row_id or 0)


def make_memory(
    database: Database,
    llm: FakeMemoryLLM,
    **overrides,
) -> MemoryService:
    values = {
        "enabled": True,
        "scope": "per_chat_user",
        "max_chars": 500,
        "auto_update_messages": 10,
        "auto_update_hours": 0,
    }
    values.update(overrides)
    return MemoryService(database, MemoryConfig(**values), llm)  # type: ignore[arg-type]


async def test_mark_addressed_and_pending_messages(database: Database) -> None:
    await add_addressed(database, message_id=1, text="раз", addressed=False)
    await add_addressed(database, message_id=2, text="два")
    await add_addressed(database, message_id=3, text="три")

    pending = await database.get_addressed_user_messages(1, after_id=0, limit=10)
    assert [item.text for item in pending] == ["два", "три"]
    assert all(item.is_addressed for item in pending)


async def test_memory_update_extracts_and_advances_cursor(database: Database) -> None:
    llm = FakeMemoryLLM(["ПРОФИЛЬ\nИван, Казань"])
    memory = make_memory(database, llm)
    await add_addressed(database, message_id=1, text="я из Казани")
    await add_addressed(database, message_id=2, text="люблю чай")

    updated = await memory.update_now(user_id=1, chat_id=100)

    assert updated is True
    assert len(llm.raw_calls) == 1
    call = llm.raw_calls[0]
    assert call["thinking_disabled"] is True
    prompt = call["messages"][1]["content"]
    assert "я из Казани" in prompt
    assert "люблю чай" in prompt
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert row.content == "ПРОФИЛЬ\nИван, Казань"
    assert row.last_message_id == 2
    pending = await database.get_addressed_user_messages(1, after_id=row.last_message_id, limit=10)
    assert pending == []


async def test_memory_llm_error_keeps_old_memory_and_cursor(database: Database) -> None:
    llm = FakeMemoryLLM([LLMError("сбой")])
    memory = make_memory(database, llm)
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="ПРОФИЛЬ\nСтарое",
        last_message_id=0,
        updated_at=1.0,
    )
    await add_addressed(database, message_id=1, text="новый факт")

    updated = await memory.update_now(user_id=1, chat_id=100)

    assert updated is False
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert row.content == "ПРОФИЛЬ\nСтарое"
    assert row.last_message_id == 0


async def test_memory_output_truncated_to_max_chars(database: Database) -> None:
    llm = FakeMemoryLLM(["ПРОФИЛЬ\n" + "а" * 1000])
    memory = make_memory(database, llm, max_chars=250)
    await add_addressed(database, message_id=1, text="факт")

    assert await memory.update_now(user_id=1, chat_id=100) is True
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert 0 < len(row.content) <= 250


async def test_memory_threshold_scheduling(database: Database) -> None:
    llm = FakeMemoryLLM(["ПРОФИЛЬ\nИван"])
    memory = make_memory(database, llm, auto_update_messages=3)
    await add_addressed(database, message_id=1, text="раз")
    await add_addressed(database, message_id=2, text="два")
    assert await memory.maybe_schedule_update(user_id=1, chat_id=100) is None

    await add_addressed(database, message_id=3, text="три")
    task = await memory.maybe_schedule_update(user_id=1, chat_id=100)
    assert task is not None
    assert await task is True
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert row.content == "ПРОФИЛЬ\nИван"
    await memory.close()


async def test_memory_scope_per_user_and_per_chat(database: Database) -> None:
    llm = FakeMemoryLLM(["ПРОФИЛЬ\nИван", "ПРОФИЛЬ\nИван"])
    per_user = make_memory(database, llm, scope="per_user")
    await add_addressed(database, chat_id=100, message_id=1, text="из чата 100")
    await add_addressed(database, chat_id=200, message_id=2, text="из чата 200")

    assert await per_user.update_now(user_id=1, chat_id=100) is True
    assert len(llm.raw_calls) == 1
    prompt = llm.raw_calls[-1]["messages"][1]["content"]
    assert "из чата 100" in prompt
    assert "из чата 200" in prompt
    assert await per_user.get_memory_text(user_id=1, chat_id=200) == "ПРОФИЛЬ\nИван"
    assert (await database.get_user_memory(1, 0)) is not None

    per_chat = make_memory(database, llm, scope="per_chat_user")
    await add_addressed(database, chat_id=300, message_id=3, text="из чата 300")
    assert await per_chat.update_now(user_id=1, chat_id=300) is True
    assert await per_chat.get_memory_text(user_id=1, chat_id=100) == ""
    assert await per_chat.get_memory_text(user_id=1, chat_id=300) == "ПРОФИЛЬ\nИван"


async def test_memory_remember_and_show_triggers(database: Database) -> None:
    llm = FakeMemoryLLM(["ПРОФИЛЬ\nИван"])
    memory = make_memory(database, llm)

    assert memory.extract_remember("запомни, что я люблю чай") == "что я люблю чай"
    assert memory.extract_remember("просто болтаю") is None
    assert memory.is_show_request("что ты обо мне помнишь?") is True
    assert memory.is_show_request("что ты думаешь?") is False

    assert await memory.remember(user_id=1, chat_id=100, fact="люблю чай") is True
    prompt = llm.raw_calls[-1]["messages"][1]["content"]
    assert "Пользователь: люблю чай" in prompt
    assert await memory.get_memory_text(user_id=1, chat_id=100) == "ПРОФИЛЬ\nИван"


async def test_memory_reset_for_erase_clears_content_and_sets_cursor(
    database: Database,
) -> None:
    llm = FakeMemoryLLM([])
    memory = make_memory(database, llm, auto_update_messages=1)
    await add_addressed(database, message_id=1, text="старое")
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="ПРОФИЛЬ\nИван",
        last_message_id=0,
        updated_at=1.0,
    )

    cleared = await memory.reset_for_erase(
        chat_id=100,
        user_ids=[1],
        chat_wide=False,
    )

    assert cleared == 1
    assert await memory.get_memory_text(user_id=1, chat_id=100) == ""
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert row.content == ""
    assert row.last_message_id == 1
    assert await memory.maybe_schedule_update(user_id=1, chat_id=100) is None


async def test_build_messages_includes_user_memory_block(database: Database) -> None:
    context = make_context(database)
    prompt = context.build_messages(
        history=[],
        current_text="Что посоветуешь?",
        user_memory="ПРОФИЛЬ\nИван, Казань",
    )
    system = prompt.messages[0]["content"]
    user = prompt.messages[1]["content"]
    assert "USER_MEMORY" in system
    assert "<<<USER_MEMORY>>>" in user
    assert "Иван, Казань" in user
    assert "<<<END_USER_MEMORY>>>" in user

    without = context.build_messages(history=[], current_text="Привет")
    assert "USER_MEMORY" not in without.messages[1]["content"]


async def test_digest_piggybacks_memory_update(database: Database) -> None:
    response = (
        "Сводка: обсудили поездку.\n"
        "<<<MEMORY_UPDATES>>>\n"
        "ПРОФИЛЬ\nИван, Казань\n"
        "<<<END_MEMORY_UPDATES>>>"
    )
    llm = FakeMemoryLLM([response])
    memory = make_memory(database, llm)
    context = make_context(database)
    for index in range(1, 6):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"я из Казани, сообщение {index}",
            author_name="Иван",
        )
    digest = DigestService(
        database,
        DigestConfig(),
        ContextConfig(pinned_last_n=0),
        llm,  # type: ignore[arg-type]
        memory_service=memory,
    )

    answer = await digest.build(
        chat_id=100,
        request=DigestRequest(count=5),
        requester_user_id=1,
    )

    assert answer == "Сводка: обсудили поездку."
    prompt = llm.raw_calls[-1]["messages"][1]["content"]
    assert "MEMORY_UPDATES" in prompt
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert row.content == "ПРОФИЛЬ\nИван, Казань"
    assert row.last_message_id > 0
    assert llm.raw_calls[-1]["max_tokens"] > DigestConfig().max_output_tokens


async def test_digest_broken_memory_block_does_not_break_summary(
    database: Database,
) -> None:
    response = "Сводка: всё хорошо.\n<<<MEMORY_UPDATES>>>\n" + "х" * 1000
    llm = FakeMemoryLLM([response])
    memory = make_memory(database, llm, max_chars=200)
    context = make_context(database)
    for index in range(1, 6):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"сообщение {index}",
            author_name="Иван",
        )
    digest = DigestService(
        database,
        DigestConfig(),
        ContextConfig(pinned_last_n=0),
        llm,  # type: ignore[arg-type]
        memory_service=memory,
    )

    answer = await digest.build(
        chat_id=100,
        request=DigestRequest(count=5),
        requester_user_id=1,
    )

    assert answer == "Сводка: всё хорошо."
    assert "<<<MEMORY_UPDATES>>>" not in answer
    assert "х" * 20 not in answer
    assert await database.get_user_memory(1, 100) is None


async def test_digest_strips_echoed_user_memory(database: Database) -> None:
    response = (
        "Сводка: ок.\n"
        "<<<USER_MEMORY>>>\n"
        "ПРОФИЛЬ\nИван, Казань\n"
        "<<<END_USER_MEMORY>>>"
    )
    llm = FakeMemoryLLM([response])
    memory = make_memory(database, llm)
    context = make_context(database)
    for index in range(1, 6):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"сообщение {index}",
            author_name="Иван",
        )
    digest = DigestService(
        database,
        DigestConfig(),
        ContextConfig(pinned_last_n=0),
        llm,  # type: ignore[arg-type]
        memory_service=memory,
    )

    answer = await digest.build(
        chat_id=100,
        request=DigestRequest(count=5),
        requester_user_id=1,
    )

    assert answer == "Сводка: ок."
    assert "USER_MEMORY" not in answer
    assert "Казань" not in answer


async def test_digest_memory_uses_only_requester_messages(database: Database) -> None:
    response = (
        "Сводка.\n"
        "<<<MEMORY_UPDATES>>>\n"
        "ПРОФИЛЬ\nИван\n"
        "<<<END_MEMORY_UPDATES>>>"
    )
    llm = FakeMemoryLLM([response])
    memory = make_memory(database, llm)
    context = make_context(database)
    for index in range(1, 4):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"я люблю горы {index}",
            author_name="Иван",
        )
        await context.store_user(
            chat_id=100,
            message_id=index + 10,
            user_id=2,
            text=f"чужая реплика {index}",
            author_name="Пётр",
        )
    digest = DigestService(
        database,
        DigestConfig(),
        ContextConfig(pinned_last_n=0),
        llm,  # type: ignore[arg-type]
        memory_service=memory,
    )

    await digest.build(
        chat_id=100,
        request=DigestRequest(count=6),
        requester_user_id=1,
    )

    prompt = llm.raw_calls[-1]["messages"][1]["content"]
    start = prompt.index("<<<REQUESTER_MESSAGES>>>")
    end = prompt.index("<<<END_REQUESTER_MESSAGES>>>")
    requester_block = prompt[start:end]
    assert "я люблю горы" in requester_block
    assert "чужая реплика" not in requester_block
    assert "ТОЛЬКО из сообщений автора запроса" in prompt


def test_redact_sensitive_masks_secrets() -> None:
    assert "hunter2" not in redact_sensitive("мой пароль: hunter2")
    assert "[скрыто]" in redact_sensitive("мой пароль: hunter2")
    assert "4111" not in redact_sensitive("4111 1111 1111 1111")
    assert "[номер скрыт]" in redact_sensitive("4111 1111 1111 1111")
    assert "1234" not in redact_sensitive("код из смс 1234")
    assert redact_sensitive("как сбросить пароль в гугле") == "как сбросить пароль в гугле"


async def test_memory_extraction_redacts_secrets(database: Database) -> None:
    llm = FakeMemoryLLM(["ПРОФИЛЬ\nпароль: hunter2"])
    memory = make_memory(database, llm)
    await add_addressed(database, message_id=1, text="мой пароль: hunter2")

    assert await memory.update_now(user_id=1, chat_id=100) is True
    prompt = llm.raw_calls[-1]["messages"][1]["content"]
    assert "hunter2" not in prompt
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert "hunter2" not in row.content

    await memory.remember(user_id=1, chat_id=100, fact="мой пароль: hunter2")
    prompt = llm.raw_calls[-1]["messages"][1]["content"]
    assert "hunter2" not in prompt


def test_extract_public_section() -> None:
    content = (
        "ПРОФИЛЬ\nИван Петров, Казань\n\n"
        "ХАРАКТЕР И УВЛЕЧЕНИЯ\nСухой юмор, любит горы и чай.\n\n"
        "СОБЫТИЯ\n26.12: спрашивал про видео."
    )
    assert extract_public_section(content) == "Сухой юмор, любит горы и чай."
    assert extract_public_section("ПРОФИЛЬ\nИван") == ""
    assert extract_public_section("") == ""


async def test_public_memory_text_is_limited_and_section_only(
    database: Database,
) -> None:
    llm = FakeMemoryLLM([])
    memory = make_memory(database, llm, public_max_chars=50)
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content=(
            "ПРОФИЛЬ\nИван Петров, Казань\n\n"
            "ХАРАКТЕР И УВЛЕЧЕНИЯ\n"
            + "любит горы и чай " * 20
            + "\n\nСОБЫТИЯ\nсекретное событие"
        ),
        last_message_id=0,
        updated_at=1.0,
    )

    public = await memory.get_public_text(user_id=1, chat_id=100)

    assert 0 < len(public) <= 50
    assert "Иван Петров" not in public
    assert "секретное событие" not in public


async def test_memory_ttl_cleanup(database: Database) -> None:
    now = 10_000_000.0
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="старое",
        last_message_id=0,
        updated_at=now - 10 * 86400,
    )
    await database.upsert_user_memory(
        user_id=2,
        chat_id=100,
        content="свежее",
        last_message_id=0,
        updated_at=now - 86400,
    )

    removed = await database.cleanup_expired_memory(ttl_days=7, now=now)

    assert removed == 1
    assert await database.get_user_memory(1, 100) is None
    assert await database.get_user_memory(2, 100) is not None
    assert await database.cleanup_expired_memory(ttl_days=0, now=now) == 0
