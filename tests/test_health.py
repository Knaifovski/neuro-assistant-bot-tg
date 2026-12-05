from __future__ import annotations

from pathlib import Path

from src.services.health import HealthService


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.result = True

    async def ping(self) -> bool:
        self.calls += 1
        return self.result


class FakeMedia:
    async def version(self) -> str:
        return "2026.01.01"


async def test_health_snapshot_and_cache(tmp_path: Path) -> None:
    clock = Clock()
    llm = FakeLLM()
    service = HealthService(
        llm=llm,  # type: ignore[arg-type]
        media=FakeMedia(),  # type: ignore[arg-type]
        temp_dir=tmp_path,
        ping_ttl_seconds=60,
        clock=clock,
    )

    snapshot = await service.snapshot()
    assert snapshot.llm_ok
    assert snapshot.status == "ok"
    assert snapshot.ytdlp_version == "2026.01.01"
    assert snapshot.disk_free_mb >= 0
    assert snapshot.uptime_seconds == 0

    clock.now += 30
    await service.snapshot()
    assert llm.calls == 1

    clock.now += 31
    await service.snapshot()
    assert llm.calls == 2

    llm.result = False
    clock.now += 61
    snapshot = await service.snapshot()
    assert not snapshot.llm_ok
    assert snapshot.status == "degraded"


async def test_health_format_text(tmp_path: Path) -> None:
    service = HealthService(
        llm=FakeLLM(),  # type: ignore[arg-type]
        media=FakeMedia(),  # type: ignore[arg-type]
        temp_dir=tmp_path,
        clock=Clock(),
    )
    text = (await service.snapshot()).format_text()
    assert "LLM: ✅" in text
    assert "yt-dlp: 2026.01.01" in text
    assert "Uptime:" in text
