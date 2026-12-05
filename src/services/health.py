from __future__ import annotations

import asyncio
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from aiohttp import web

from src.services.llm import LLMService
from src.services.media import MediaService
from src.utils.texts import HEALTH_TEMPLATE

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HealthSnapshot:
    uptime_seconds: float
    llm_ok: bool
    ytdlp_version: str
    disk_free_mb: int

    @property
    def status(self) -> str:
        return "ok" if self.llm_ok else "degraded"

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "uptime_seconds": round(self.uptime_seconds, 1),
            "llm_ok": self.llm_ok,
            "ytdlp_version": self.ytdlp_version,
            "disk_free_mb": self.disk_free_mb,
        }

    def format_text(self) -> str:
        uptime = str(timedelta(seconds=int(max(0, self.uptime_seconds))))
        disk = "?" if self.disk_free_mb < 0 else str(self.disk_free_mb)
        return HEALTH_TEMPLATE.format(
            llm="✅ доступен" if self.llm_ok else "❌ недоступен",
            ytdlp=self.ytdlp_version,
            disk=disk,
            uptime=uptime,
        )


class HealthService:
    def __init__(
        self,
        *,
        llm: LLMService,
        media: MediaService,
        temp_dir: Path,
        ping_ttl_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._llm = llm
        self._media = media
        self._temp_dir = temp_dir
        self._ping_ttl = ping_ttl_seconds
        self._clock = clock
        self._started_at = clock()
        self._llm_ok: bool | None = None
        self._llm_checked_at: float = 0.0
        self._llm_lock = asyncio.Lock()

    async def _refresh_llm(self) -> bool:
        now = self._clock()
        if self._llm_ok is not None and now - self._llm_checked_at < self._ping_ttl:
            return self._llm_ok

        async with self._llm_lock:
            now = self._clock()
            if self._llm_ok is not None and now - self._llm_checked_at < self._ping_ttl:
                return self._llm_ok
            self._llm_ok = await self._llm.ping()
            self._llm_checked_at = self._clock()
            return self._llm_ok

    def _disk_free_mb(self) -> int:
        try:
            free = shutil.disk_usage(self._temp_dir).free
        except OSError:
            logger.warning("disk_usage_failed", extra={"path": str(self._temp_dir)})
            return -1
        return int(free // (1024 * 1024))

    async def snapshot(self) -> HealthSnapshot:
        llm_ok, ytdlp_version, disk_free_mb = await asyncio.gather(
            self._refresh_llm(),
            self._media.version(),
            asyncio.to_thread(self._disk_free_mb),
        )
        return HealthSnapshot(
            uptime_seconds=max(0.0, self._clock() - self._started_at),
            llm_ok=llm_ok,
            ytdlp_version=ytdlp_version,
            disk_free_mb=disk_free_mb,
        )


def create_health_app(health: HealthService) -> web.Application:
    app = web.Application()

    async def handle_health(request: web.Request) -> web.Response:
        try:
            snapshot = await health.snapshot()
        except Exception:
            logger.exception("health_snapshot_failed")
            return web.json_response({"status": "error"}, status=500)
        return web.json_response(snapshot.as_dict())

    app.router.add_get("/health", handle_health)
    return app


async def start_health_server(
    health: HealthService,
    *,
    host: str,
    port: int,
) -> web.AppRunner:
    runner = web.AppRunner(create_health_app(health), access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    logger.info("health_server_started", extra={"host": host, "port": port})
    return runner
