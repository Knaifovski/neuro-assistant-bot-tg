from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.config import ContextConfig, DigestConfig
from src.services.database import Database
from src.services.digest import DigestError, DigestRequest, DigestService
from src.services.summaries import BotSummaryService
from src.utils.errors import LLMError

NOW = datetime(2026, 12, 7, 15, 0, tzinfo=UTC)


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


async def add(
    database: Database,
    *,
    text: str,
    minutes_ago: float | None = None,
    chat_id: int = 100,
    thread_id: int | None = None,
    message_id: int | None = None,
    role: str = "user",
    is_bot: bool = False,
    author_name: str | None = "Иван",
    summary: str | None = None,
    buffer_size: int = 300,
    pinned_last_n: int = 0,
    ttl_hours: int = 10000,
) -> int:
    created_ts = NOW.timestamp() - (minutes_ago or 0) * 60
    return await database.add_message(
        chat_id,
        message_id=message_id,
        user_id=None if is_bot else 1,
        role=role,
        text=text,
        thread_id=thread_id,
        is_bot=is_bot,
        author_name=author_name,
        summary=summary,
        buffer_size=buffer_size,
        pinned_last_n=pinned_last_n,
        ttl_hours=ttl_hours,
        pinned_ttl_hours=0,
        now=created_ts,
    )


class FakeLLM:
    def __init__(
        self,
        answer: str = "Сводка обсуждения.",
        *,
        error: Exception | None = None,
        summary_response: str | None = None,
    ) -> None:
        self.answer = answer
        self.error = error
        self.summary_response = summary_response
        self.calls: list[list[dict[str, str]]] = []

    async def complete_raw(self, messages, *, max_tokens=500, temperature=0.1):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        if "сокращаешь сообщения бота" in messages[0]["content"]:
            return self.summary_response or '{"summaries":[]}'
        return self.answer


def make_service(
    database: Database,
    *,
    digest_config: DigestConfig | None = None,
    context_config: ContextConfig | None = None,
    llm: FakeLLM | None = None,
    summaries: BotSummaryService | None = None,
) -> DigestService:
    llm = llm or FakeLLM()
    context_config = context_config or ContextConfig()
    summaries = summaries or BotSummaryService(database, llm, context_config)  # type: ignore[arg-type]
    return DigestService(
        database,
        digest_config or DigestConfig(),
        context_config,
        llm,  # type: ignore[arg-type]
        summaries,
        now_provider=lambda: NOW,
    )


def test_extract_request_prioritizes_count_over_period() -> None:
    service = make_service(database=None)  # type: ignore[arg-type]

    request = service.extract_request("саммари по 50 сообщениям за сегодня")
    assert request is not None
    assert request.count == 50
    assert request.period is None

    request = service.extract_request("дайджест за час")
    assert request is not None
    assert request.trigger == "дайджест"
    assert request.period is not None
    assert request.period.label == "час"

    request = service.extract_request("что я пропустил?")
    assert request is not None
    assert request.count is None
    assert request.period is None

    assert service.extract_request("просто вопрос") is None


def test_digest_strength_classification() -> None:
    service = make_service(database=None)  # type: ignore[arg-type]

    strong = [
        "дайджест",
        "саммари",
        "сводка",
        "дайджест за час",
        "саммари за час",
        "что я пропустил",
        "сводка чата",
        "саммари по 50 сообщениям",
    ]
    weak = [
        "дайджест новостей за час",
        "сводка за час",
        "сводка погоды",
        "саммари этого сообщения",
        "дайджест, пожалуйста",
    ]

    for text in strong:
        match = service.classify(text)
        assert match is not None, text
        assert match.strength == "strong", text

    for text in weak:
        match = service.classify(text)
        assert match is not None, text
        assert match.strength == "weak", text


def test_make_period_from_router_slots() -> None:
    service = make_service(database=None)  # type: ignore[arg-type]

    today = service.make_period("today")
    assert today is not None
    assert today.start_ts == NOW.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

    yesterday = service.make_period("yesterday")
    assert yesterday is not None
    assert yesterday.start_ts == (
        NOW.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    ).timestamp()

    hour = service.make_period("hour")
    assert hour is not None
    assert hour.start_ts == (NOW - timedelta(hours=1)).timestamp()

    hours = service.make_period("hours", 3)
    assert hours is not None
    assert hours.start_ts == (NOW - timedelta(hours=3)).timestamp()

    week = service.make_period("week")
    assert week is not None
    assert week.start_ts == (NOW - timedelta(hours=168)).timestamp()

    assert service.make_period("hours") is None
    assert service.make_period("unknown") is None


def test_request_from_router_intent() -> None:
    service = make_service(database=None)  # type: ignore[arg-type]

    auto = service.request_from_intent(intent="digest_auto")
    assert auto is not None
    assert auto.count is None
    assert auto.period is None

    count = service.request_from_intent(intent="digest_count", count=50)
    assert count is not None
    assert count.count == 50

    period = service.request_from_intent(
        intent="digest_period",
        period_kind="hours",
        period_hours=2,
    )
    assert period is not None
    assert period.period is not None
    assert period.period.label == "2 часа"

    assert service.request_from_intent(intent="digest_count") is None
    assert service.request_from_intent(intent="digest_period", period_kind="week") is not None
    assert service.request_from_intent(intent="chat") is None


def test_extract_request_supports_last_messages_phrasing() -> None:
    service = make_service(database=None)  # type: ignore[arg-type]

    cases = {
        "дай саммари за последние 300 сообщений": 300,
        "саммари за 50 сообщений": 50,
        "саммари последние 50 сообщений": 50,
        "дайджест за последние 100 сообщений": 100,
        "сводка по последним 100": 100,
        "саммари по 300 сообщениям": 300,
        "что я пропустил за последние 50 сообщений": 50,
        "что я пропустил последние 50 сообщений": 50,
    }
    for text, expected in cases.items():
        request = service.extract_request(text)
        assert request is not None, text
        assert request.count == expected, text
        assert request.period is None, text

    # «за 2 часа» — это период, а не количество сообщений.
    request = service.extract_request("саммари за 2 часа")
    assert request is not None
    assert request.count is None
    assert request.period is not None
    assert request.period.label == "2 часа"


def test_extract_request_count_parse_error() -> None:
    service = make_service(database=None)  # type: ignore[arg-type]

    request = service.extract_request("саммари по сообщениям")
    assert request is not None
    assert request.count_error is True

    request = service.extract_request("саммари за последние сообщения")
    assert request is not None
    assert request.count_error is True


def test_parse_period_today_hour_week_and_yesterday() -> None:
    service = make_service(database=None)  # type: ignore[arg-type]

    today = service.parse_period("дайджест за сегодня")
    assert today is not None
    assert today.start_ts == NOW.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    assert today.end_ts == NOW.timestamp()

    hour = service.parse_period("дайджест за час")
    assert hour is not None
    assert hour.start_ts == (NOW - timedelta(hours=1)).timestamp()

    two_hours = service.parse_period("дайджест за 2 часа")
    assert two_hours is not None
    assert two_hours.start_ts == (NOW - timedelta(hours=2)).timestamp()
    assert two_hours.label == "2 часа"

    week = service.parse_period("дайджест за неделю")
    assert week is not None
    assert week.start_ts == (NOW - timedelta(hours=168)).timestamp()

    yesterday = service.parse_period("дайджест за вчера")
    assert yesterday is not None
    assert yesterday.start_ts == (
        NOW.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    ).timestamp()


async def test_count_summary_clamps_to_actual(database: Database) -> None:
    for index in range(7):
        await add(database, message_id=index, text=f"сообщение {index}", minutes_ago=index + 1)
    llm = FakeLLM("Сводка.")
    service = make_service(database, llm=llm)

    answer = await service.build(
        chat_id=100,
        request=DigestRequest(count=50),
        exclude_message_id=None,
    )
    assert answer.startswith("В базе только 7 сообщений")
    assert "Сводка." in answer


async def test_count_summary_clamps_to_buffer_size(database: Database) -> None:
    for index in range(12):
        await add(
            database,
            message_id=index,
            text=f"сообщение {index}",
            minutes_ago=index + 1,
            buffer_size=10,
        )
    llm = FakeLLM("Сводка.")
    service = make_service(
        database,
        context_config=ContextConfig(buffer_size=10),
        llm=llm,
    )

    answer = await service.build(
        chat_id=100,
        request=DigestRequest(count=50),
        exclude_message_id=None,
    )
    assert answer.startswith("В базе только 10 сообщений")


async def test_count_summary_below_minimum(database: Database) -> None:
    service = make_service(database)

    answer = await service.build(
        chat_id=100,
        request=DigestRequest(count=3),
        exclude_message_id=None,
    )
    assert answer == "Минимум 5 сообщений для сводки."


async def test_count_summary_too_few_messages(database: Database) -> None:
    for index in range(3):
        await add(database, message_id=index, text=f"сообщение {index}")
    service = make_service(database)

    answer = await service.build(
        chat_id=100,
        request=DigestRequest(count=10),
        exclude_message_id=None,
    )
    assert answer == "Пока мало сообщений для сводки (нужно хотя бы 5)."


async def test_count_summary_parse_error(database: Database) -> None:
    service = make_service(database)

    answer = await service.build(
        chat_id=100,
        request=DigestRequest(count_error=True),
        exclude_message_id=None,
    )
    assert "Не понял, по скольким сообщениям" in answer


async def test_period_too_long_returns_stub(database: Database) -> None:
    service = make_service(database)
    request = service.extract_request("дайджест за вчера")
    assert request is not None

    answer = await service.build(chat_id=100, request=request)
    assert "хранятся в базе 24 часов" in answer
    assert "за вчера" in answer
    assert "последние 24 часов" in answer


async def test_period_without_data(database: Database) -> None:
    await add(database, message_id=1, text="старое", minutes_ago=120)
    service = make_service(database)
    request = service.extract_request("дайджест за час")
    assert request is not None

    answer = await service.build(chat_id=100, request=request)
    assert "За этот период сообщений в базе не осталось" in answer


async def test_period_summary_with_data(database: Database) -> None:
    for index in range(5):
        await add(database, message_id=index, text=f"свежее {index}", minutes_ago=10 + index)
    llm = FakeLLM("Сводка за час.")
    service = make_service(database, llm=llm)
    request = service.extract_request("дайджест за час")
    assert request is not None

    answer = await service.build(chat_id=100, request=request)
    assert answer == "Сводка за час."
    prompt = llm.calls[0][1]["content"]
    assert "свежее 0" in prompt
    assert "<<<CHAT>>>" in prompt


async def test_burst_detection_uses_last_consecutive_block(database: Database) -> None:
    await add(database, message_id=1, text="очень старое", minutes_ago=200)
    for index in range(5):
        await add(
            database,
            message_id=index + 2,
            text=f"свежее {index}",
            minutes_ago=10 - index,
        )
    llm = FakeLLM("Сводка.")
    service = make_service(database, llm=llm)

    answer = await service.build(chat_id=100, request=DigestRequest(trigger="дайджест"))
    assert answer == "Сводка."
    prompt = llm.calls[0][1]["content"]
    assert "свежее 0" in prompt
    assert "очень старое" not in prompt


async def test_burst_fallback_all_when_no_burst(database: Database) -> None:
    for index in range(5):
        await add(
            database,
            message_id=index,
            text=f"сообщение {index}",
            minutes_ago=300 - index * 50,
        )
    llm = FakeLLM("Сводка.")
    service = make_service(database, llm=llm)

    await service.build(chat_id=100, request=DigestRequest(trigger="дайджест"))
    prompt = llm.calls[0][1]["content"]
    assert "сообщение 0" in prompt
    assert "сообщение 4" in prompt


async def test_burst_fallback_to_message_count(database: Database) -> None:
    for index in range(5):
        await add(
            database,
            message_id=index,
            text=f"сообщение {index}",
            minutes_ago=300 - index * 50,
        )
    llm = FakeLLM("Сводка.")
    service = make_service(
        database,
        digest_config=DigestConfig(
            burst_fallback_to_all=False,
            message_count=2,
            min_messages_for_summary=2,
        ),
        llm=llm,
    )

    await service.build(chat_id=100, request=DigestRequest(trigger="дайджест"))
    prompt = llm.calls[0][1]["content"]
    assert "сообщение 4" in prompt
    assert "сообщение 3" in prompt
    assert "сообщение 0" not in prompt


async def test_transcript_overflow_keeps_newest_messages(database: Database) -> None:
    for index in range(4):
        await add(
            database,
            message_id=index,
            text=f"старое сообщение {index}",
            minutes_ago=300 - index * 50,
        )
    await add(database, message_id=4, text="свежее сообщение 4", minutes_ago=1)
    llm = FakeLLM("Сводка.")
    service = make_service(
        database,
        digest_config=DigestConfig(
            max_input_chars=120,
            min_messages_for_summary=5,
        ),
        llm=llm,
    )

    await service.build(chat_id=100, request=DigestRequest(trigger="дайджест"))
    prompt = llm.calls[0][1]["content"]
    assert "свежее сообщение 4" in prompt
    assert "старое сообщение 0" not in prompt


async def test_filtered_bot_messages_leave_empty_digest(database: Database) -> None:
    for index in range(5):
        await add(
            database,
            message_id=index,
            text=f"ответ бота {index}",
            role="assistant",
            is_bot=True,
            author_name="Сашка",
        )
    service = make_service(
        database,
        digest_config=DigestConfig(include_bot_messages_in_digest=False),
    )

    answer = await service.build(chat_id=100, request=DigestRequest(trigger="дайджест"))
    assert answer == "После фильтрации не осталось сообщений для сводки."


async def test_bot_summary_is_used_in_digest(database: Database) -> None:
    await add(database, message_id=1, text="вопрос", author_name="Иван")
    for index in range(4):
        await add(
            database,
            message_id=index + 2,
            text=f"Полный длинный ответ бота {index}",
            role="assistant",
            is_bot=True,
            author_name="Сашка",
            summary=f"Краткая суть {index}",
        )
    llm = FakeLLM("Сводка.")
    service = make_service(database, llm=llm)

    await service.build(chat_id=100, request=DigestRequest(trigger="дайджест"))
    prompt = llm.calls[0][1]["content"]
    assert "Краткая суть 0" in prompt
    assert "Полный длинный ответ бота 0" not in prompt


async def test_count_mode_ignores_period(database: Database) -> None:
    for index in range(5):
        await add(database, message_id=index, text=f"свежее {index}", minutes_ago=10 + index)
    llm = FakeLLM("Сводка по количеству.")
    service = make_service(database, llm=llm)

    request = service.extract_request("саммари по 5 сообщениям за вчера")
    assert request is not None
    assert request.count == 5

    answer = await service.build(chat_id=100, request=request)
    assert answer == "Сводка по количеству."


async def test_output_is_truncated_by_sentence(database: Database) -> None:
    for index in range(5):
        await add(database, message_id=index, text=f"сообщение {index}")
    llm = FakeLLM("Первое предложение. " + "Дальше очень длинный текст. " * 100)
    service = make_service(
        database,
        digest_config=DigestConfig(max_output_chars=80),
        llm=llm,
    )

    answer = await service.build(chat_id=100, request=DigestRequest(count=5))
    assert len(answer) <= 80
    assert answer.endswith("…")


async def test_digest_is_scoped_to_topic(database: Database) -> None:
    for index in range(5):
        await add(
            database,
            thread_id=10,
            message_id=index + 1,
            text=f"общение {index}",
            minutes_ago=50 - index * 5,
        )
    for index in range(5):
        await add(
            database,
            thread_id=20,
            message_id=index + 100,
            text=f"мемы {index}",
            minutes_ago=50 - index * 5,
        )
    llm = FakeLLM("Сводка.")
    service = make_service(database, llm=llm)

    await service.build(
        chat_id=100,
        thread_id=10,
        request=DigestRequest(trigger="дайджест"),
    )
    prompt = llm.calls[0][1]["content"]
    assert "общение 0" in prompt
    assert "мемы 0" not in prompt


async def test_llm_error_is_mapped_to_digest_error(database: Database) -> None:
    for index in range(5):
        await add(database, message_id=index, text=f"сообщение {index}")
    service = make_service(database, llm=FakeLLM(error=LLMError("LLM перегружен")))

    with pytest.raises(DigestError, match="Не смог сделать сводку: LLM перегружен"):
        await service.build(chat_id=100, request=DigestRequest(count=5))
