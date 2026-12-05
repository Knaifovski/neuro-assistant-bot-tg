from __future__ import annotations

from src.services.ratelimit import RateLimiter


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
