from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import load_config
from src.handlers.callback import handle_detail_callback
from src.services.context import ContextService
from src.services.database import Database
from src.services.ratelimit import RateLimiter
from src.utils.errors import LLMError
from src.utils.texts import DETAIL_CALLBACK_PREFIX

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeMessage:
    def __init__(self, chat_id: int = 100) -> None:
        self.chat = SimpleNamespace(id=chat_id)
        self.edits: list[tuple[str, object]] = []
        self.replies: list[str] = []
        self.markup_edits: list[object] = []

    async def edit_text(self, text: str, reply_markup=None) -> None:
        self.edits.append((text, reply_markup))

    async def edit_reply_markup(self, reply_markup=None) -> None:
        self.markup_edits.append(reply_markup)

    async def reply(self, text: str):
        self.replies.append(text)
        return SimpleNamespace(message_id=999)


class FakeBot:
    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []
        self.actions: list[tuple[int, str]] = []

    async def send_message(self, chat_id: int, text: str) -> None:
        self.sent.append((chat_id, text))

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))


class FakeCallback:
    def __init__(self, message: FakeMessage, data: str) -> None:
        self.message = message
        self.data = data
        self.from_user = SimpleNamespace(id=1)
        self.bot = FakeBot()
        self.answers: list[tuple[str, bool]] = []

    async def answer(self, text: str, show_alert: bool = False) -> None:
        self.answers.append((text, show_alert))


class FakeLLM:
    def __init__(self, answer: str = "Детальный ответ", error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls = 0

    async def complete(self, messages, *, detailed: bool = False) -> str:
        assert detailed
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.answer


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


def make_config():
    return load_config(PROJECT_ROOT / "config.example.yaml")


async def _call(callback: FakeCallback, database: Database, llm: FakeLLM) -> None:
    config = make_config()
    context = ContextService(database, config.llm, config.database.context_keep)
    limiter = RateLimiter(limit=10, window_seconds=60)
    await handle_detail_callback(
        callback,  # type: ignore[arg-type]
        db=database,
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        rate_limiter=limiter,
        app_config=config,
        owner_id=1,
    )


async def test_cached_answer_is_returned_without_llm(database: Database) -> None:
    request_id = await database.create_detailed_request(
        chat_id=100,
        user_id=1,
        payload="[]",
        ttl_seconds=600,
    )
    await database.set_detailed_answer(request_id, "Из кэша")
    message = FakeMessage()
    callback = FakeCallback(message, f"{DETAIL_CALLBACK_PREFIX}{request_id}")
    llm = FakeLLM()

    await _call(callback, database, llm)

    assert llm.calls == 0
    assert message.edits
    assert message.edits[0][0] == "Из кэша"
    assert message.edits[0][1] is not None
    assert callback.answers[-1][0] == "Готово"


async def test_expired_button_removes_keyboard(database: Database) -> None:
    request_id = await database.create_detailed_request(
        chat_id=100,
        user_id=1,
        payload="[]",
        ttl_seconds=-1,
    )
    message = FakeMessage()
    callback = FakeCallback(message, f"{DETAIL_CALLBACK_PREFIX}{request_id}")
    llm = FakeLLM()

    await _call(callback, database, llm)

    assert message.markup_edits == [None]
    assert callback.answers[-1][1] is True
    assert await database.get_detailed_request(request_id) is None


async def test_generation_edits_message_and_caches(database: Database) -> None:
    request_id = await database.create_detailed_request(
        chat_id=100,
        user_id=1,
        payload='[{"role":"user","content":"hi"}]',
        ttl_seconds=600,
    )
    message = FakeMessage()
    callback = FakeCallback(message, f"{DETAIL_CALLBACK_PREFIX}{request_id}")
    llm = FakeLLM("Подробно")

    await _call(callback, database, llm)

    assert llm.calls == 1
    assert message.edits[0][0] == "Подробно"
    assert (100, "typing") in callback.bot.actions
    request = await database.get_detailed_request(request_id)
    assert request is not None
    assert request.answer == "Подробно"


async def test_generation_error_sends_fallback(database: Database) -> None:
    request_id = await database.create_detailed_request(
        chat_id=100,
        user_id=1,
        payload='[{"role":"user","content":"hi"}]',
        ttl_seconds=600,
    )
    message = FakeMessage()
    callback = FakeCallback(message, f"{DETAIL_CALLBACK_PREFIX}{request_id}")
    llm = FakeLLM(error=LLMError("LLM недоступен"))

    await _call(callback, database, llm)

    assert message.replies
    assert message.replies[0].startswith("⚠️ Не смог обработать запрос:")
