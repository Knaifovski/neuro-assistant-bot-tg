from __future__ import annotations

from datetime import UTC, datetime

from aiogram.types import Chat, Message, PhotoSize, Sticker, User
from pydantic import Field

from src.config import LLMConfig, RateLimitConfig
from src.middlewares.ratelimit import RateLimitMiddleware
from src.services.ratelimit import RateLimiter
from src.utils.telegram import BotIdentity


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


async def test_rate_limit_allows_then_blocks() -> None:
    clock = Clock()
    limiter = RateLimiter(limit=3, window_seconds=60, clock=clock)

    for _ in range(3):
        allowed, remaining = await limiter.hit(1)
        assert allowed
        assert remaining == 0

    allowed, remaining = await limiter.hit(1)
    assert not allowed
    assert remaining == 60

    clock.now += 61
    allowed, remaining = await limiter.hit(1)
    assert allowed
    assert remaining == 0


async def test_rate_limit_remaining_time() -> None:
    clock = Clock(0.0)
    limiter = RateLimiter(limit=3, window_seconds=60, clock=clock)

    assert (await limiter.hit(1))[0]
    clock.now = 10.0
    assert (await limiter.hit(1))[0]
    clock.now = 20.0
    assert (await limiter.hit(1))[0]
    clock.now = 30.0

    allowed, remaining = await limiter.hit(1)
    assert not allowed
    assert remaining == 30


async def test_rate_limit_is_per_user() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60)

    assert (await limiter.hit(1))[0]
    assert not (await limiter.hit(1))[0]
    assert (await limiter.hit(2))[0]

    await limiter.reset()
    assert (await limiter.hit(1))[0]


class FakeStickerMessage(Message):
    replies: list[str] = Field(default_factory=list)

    async def reply(self, text: str, **kwargs) -> None:
        self.replies.append(text)


def make_sticker_message(message_id: int) -> FakeStickerMessage:
    return FakeStickerMessage(
        message_id=message_id,
        date=datetime.now(UTC),
        chat=Chat(id=100, type="private"),
        from_user=User(id=1, is_bot=False, first_name="User"),
        text="",
        sticker=Sticker(
            file_id="sticker",
            file_unique_id="unique",
            type="regular",
            width=512,
            height=512,
            is_animated=False,
            is_video=False,
        ),
    )


def make_photo_message(message_id: int) -> FakeStickerMessage:
    return FakeStickerMessage(
        message_id=message_id,
        date=datetime.now(UTC),
        chat=Chat(id=100, type="private"),
        from_user=User(id=1, is_bot=False, first_name="User"),
        text="",
        photo=[
            PhotoSize(
                file_id="photo",
                file_unique_id="unique-photo",
                width=1280,
                height=960,
            )
        ],
    )


def make_group_text_message(message_id: int, text: str) -> FakeStickerMessage:
    return FakeStickerMessage(
        message_id=message_id,
        date=datetime.now(UTC),
        chat=Chat(id=100, type="group"),
        from_user=User(id=1, is_bot=False, first_name="User"),
        text=text,
    )


async def test_name_trigger_counts_toward_rate_limit() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60)
    middleware = RateLimitMiddleware(
        limiter,
        BotIdentity(id=2, username="TestBot"),
        owner_id=999,
        config=RateLimitConfig(requests_per_minute=1),
        llm_config=LLMConfig(
            assistant_name="ТестБот",
            assistant_aliases=["ТестАлиас"],
            respond_to_name=True,
        ),
    )
    handled: list[int] = []

    async def handler(event, data):
        handled.append(event.message_id)

    plain = make_group_text_message(1, "просто болтаем")
    first = make_group_text_message(2, "ТестБот, привет")
    second = make_group_text_message(3, "ТестАлиас, ещё раз")

    await middleware(handler, plain, {})
    assert await middleware(handler, first, {}) is None
    assert await middleware(handler, second, {}) is None

    assert handled == [1, 2]
    assert second.replies
    assert "Слишком много запросов" in second.replies[0]


async def test_name_trigger_disabled_is_not_rate_limited() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60)
    middleware = RateLimitMiddleware(
        limiter,
        BotIdentity(id=2, username="TestBot"),
        owner_id=999,
        config=RateLimitConfig(requests_per_minute=1),
        llm_config=LLMConfig(
            assistant_name="ТестБот",
            assistant_aliases=["ТестАлиас"],
            respond_to_name=False,
        ),
    )
    handled: list[int] = []

    async def handler(event, data):
        handled.append(event.message_id)

    first = make_group_text_message(1, "ТестБот, привет")
    second = make_group_text_message(2, "ТестАлиас, ещё раз")

    assert await middleware(handler, first, {}) is None
    assert await middleware(handler, second, {}) is None

    assert handled == [1, 2]
    assert second.replies == []


async def test_sticker_without_caption_counts_toward_rate_limit() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60)
    middleware = RateLimitMiddleware(
        limiter,
        BotIdentity(id=2, username="TestBot"),
        owner_id=999,
        config=RateLimitConfig(requests_per_minute=1),
    )
    handled: list[int] = []

    async def handler(event, data):
        handled.append(event.message_id)

    first = make_sticker_message(1)
    second = make_sticker_message(2)

    assert await middleware(handler, first, {}) is None
    assert await middleware(handler, second, {}) is None

    assert handled == [1]
    assert second.replies
    assert "Слишком много запросов" in second.replies[0]


async def test_photo_without_caption_counts_toward_rate_limit() -> None:
    limiter = RateLimiter(limit=1, window_seconds=60)
    middleware = RateLimitMiddleware(
        limiter,
        BotIdentity(id=2, username="TestBot"),
        owner_id=999,
        config=RateLimitConfig(requests_per_minute=1),
    )
    handled: list[int] = []

    async def handler(event, data):
        handled.append(event.message_id)

    first = make_photo_message(1)
    second = make_photo_message(2)

    assert await middleware(handler, first, {}) is None
    assert await middleware(handler, second, {}) is None

    assert handled == [1]
    assert second.replies
    assert "Слишком много запросов" in second.replies[0]
