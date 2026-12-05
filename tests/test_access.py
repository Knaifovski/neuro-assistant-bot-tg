from __future__ import annotations

from types import SimpleNamespace

from src.services.access import AccessService


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeBot:
    def __init__(self) -> None:
        self.calls = 0
        self.status = "member"
        self.raise_error = False

    async def get_chat_member(self, chat_id: int, user_id: int):
        self.calls += 1
        if self.raise_error:
            raise RuntimeError("telegram is down")
        return SimpleNamespace(status=self.status, is_member=True)


async def test_private_chat_only_owner() -> None:
    service = AccessService(bot=FakeBot(), owner_id=10)  # type: ignore[arg-type]

    assert await service.is_chat_allowed(10, "private")
    assert not await service.is_chat_allowed(11, "private")


async def test_group_requires_owner_and_caches_result() -> None:
    clock = Clock()
    bot = FakeBot()
    service = AccessService(
        bot=bot,  # type: ignore[arg-type]
        owner_id=10,
        cache_ttl_seconds=60,
        clock=clock,
    )

    assert await service.is_chat_allowed(-100, "supergroup")
    assert await service.is_chat_allowed(-100, "supergroup")
    assert bot.calls == 1

    clock.now += 61
    assert await service.is_chat_allowed(-100, "supergroup")
    assert bot.calls == 2


async def test_owner_absent_and_restricted() -> None:
    bot = FakeBot()
    service = AccessService(bot=bot, owner_id=10)  # type: ignore[arg-type]

    bot.status = "left"
    assert not await service.is_chat_allowed(-100, "group")

    await service.owner_present(-100)
    bot.status = "restricted"
    service.invalidate(-100)
    assert await service.is_chat_allowed(-100, "group")


async def test_owner_check_error_uses_stale_cache_then_fails_closed() -> None:
    clock = Clock()
    bot = FakeBot()
    service = AccessService(
        bot=bot,  # type: ignore[arg-type]
        owner_id=10,
        cache_ttl_seconds=10,
        clock=clock,
    )

    assert await service.is_chat_allowed(-100, "group")
    clock.now += 11
    bot.raise_error = True
    assert await service.is_chat_allowed(-100, "group")

    service.invalidate(-100)
    assert not await service.is_chat_allowed(-100, "group")
