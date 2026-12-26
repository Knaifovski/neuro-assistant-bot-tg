from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from src.config import PrivacyConfig
from src.services.database import Database
from src.services.digest import DigestPeriod, DigestService
from src.services.memory import MemoryService

logger = logging.getLogger(__name__)

_VERBS = (
    r"(?:забудь|забыть|сотри|стереть|удали|удалить|очисти|очистить|"
    r"сбрось|сбросить|не\s+читай|не\s+читать|не\s+учитывай|не\s+учитывать)"
)

_VERB_RE = re.compile(r"(?<![\w])" + _VERBS + r"(?![\w])")
_BEFORE_RE = re.compile(
    r"(?:(?<![\w])до(?:\s+этого)?(?:\s+(?:сообщения|момента|места))?(?![\w]))"
)
_ALL_RE = re.compile(
    r"(?<![\w])(?:вс[её]|всю|весь)(?![\w])"
    r"|(?:контекст\w*|истори\w*|переписк\w*)"
)
_COUNT_PATTERNS = (
    re.compile(r"(\d+)\s+(?:последн\w*|предыдущ\w*)\s+сообщени\w*"),
    re.compile(r"(?:последн\w*|предыдущ\w*)\s+(\d+)\s+сообщени\w*"),
    re.compile(r"(\d+)\s+(?:последн\w*|предыдущ\w*)"),
    re.compile(r"(\d+)\s+сообщени\w*"),
)
_LAST_WORD_RE = re.compile(r"(?:последн\w*|предыдущ\w*)\s+сообщени\w*")
_NEGATED_RE = re.compile(r"(?<![\w])не\s+забуд(?:ь|ься)", re.IGNORECASE)
_HOURS_RE = re.compile(r"(\d+)\s*(?:h|ч|час|часа|часов)(?![\w])")
_DAY_RE = re.compile(r"(\d+)\s*(?:d|д|день|дня|дней)(?![\w])")


@dataclass(frozen=True)
class PrivacyRequest:
    kind: Literal["recent", "period", "all", "before"]
    count: int | None = None
    since_ts: float | None = None
    until_ts: float | None = None
    period_label: str | None = None


@dataclass(frozen=True)
class PrivacyEraseResult:
    request: PrivacyRequest
    deleted: int = 0
    memory_cleared: int = 0
    chat_wide: bool = False


class PrivacyService:
    """Удаление контекста по явному запросу пользователя."""

    def __init__(
        self,
        database: Database,
        config: PrivacyConfig,
        *,
        memory_service: MemoryService | None = None,
        digest_service: DigestService | None = None,
        now_provider: Callable[[], float] | None = None,
    ) -> None:
        self._db = database
        self._config = config
        self._memory = memory_service
        self._digest = digest_service
        self._now = now_provider or time.time

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = (text or "").casefold().replace("ё", "е")
        return " ".join(normalized.split())

    def _clamp_count(self, count: int | None) -> int:
        value = self._config.default_count if count is None else int(count)
        return max(1, min(value, self._config.max_count))

    def _now_datetime(self) -> datetime:
        return datetime.fromtimestamp(self._now()).astimezone()

    def _period_today(self) -> PrivacyRequest:
        now = self._now_datetime()
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return PrivacyRequest(
            kind="period",
            since_ts=start.timestamp(),
            until_ts=now.timestamp(),
            period_label="сегодня",
        )

    def _period_yesterday(self) -> PrivacyRequest:
        now = self._now_datetime()
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        start = today - timedelta(days=1)
        return PrivacyRequest(
            kind="period",
            since_ts=start.timestamp(),
            until_ts=today.timestamp(),
            period_label="вчера",
        )

    def _period_hours(self, hours: int) -> PrivacyRequest:
        now_ts = self._now()
        label = f"{hours} ч"
        return PrivacyRequest(
            kind="period",
            since_ts=now_ts - hours * 3600,
            until_ts=now_ts,
            period_label=label,
        )

    def _parse_period(self, normalized: str) -> PrivacyRequest | None:
        if self._digest is not None:
            period: DigestPeriod | None = self._digest.parse_period(normalized)
            if period is not None:
                return PrivacyRequest(
                    kind="period",
                    since_ts=period.start_ts,
                    until_ts=period.end_ts,
                    period_label=period.label,
                )
        if re.search(r"(?<![\w])сегодня(?![\w])", normalized):
            return self._period_today()
        if re.search(r"(?<![\w])вчера(?![\w])", normalized):
            return self._period_yesterday()
        hours_match = _HOURS_RE.search(normalized)
        if hours_match is not None:
            hours = int(hours_match.group(1))
            if hours > 0:
                return self._period_hours(hours)
        if re.search(r"(?<![\w])час(?![\w])", normalized):
            return self._period_hours(1)
        return None

    def parse(self, text: str, *, has_reply: bool = False) -> PrivacyRequest | None:
        if not self._config.enabled:
            return None
        normalized = self._normalize(text)
        if not normalized:
            return None
        if _NEGATED_RE.search(normalized):
            return None
        if _VERB_RE.search(normalized) is None:
            return None

        if _BEFORE_RE.search(normalized) and re.search(
            r"(?<![\w])этого(?![\w])",
            normalized,
        ):
            if has_reply:
                return PrivacyRequest(kind="before")
            return None

        for pattern in _COUNT_PATTERNS:
            match = pattern.search(normalized)
            if match is not None:
                return PrivacyRequest(kind="recent", count=self._clamp_count(int(match.group(1))))
        if _LAST_WORD_RE.search(normalized):
            return PrivacyRequest(kind="recent", count=self._clamp_count(None))

        period = self._parse_period(normalized)
        if period is not None:
            return period

        if _ALL_RE.search(normalized):
            return PrivacyRequest(kind="all")
        return None

    def parse_command_args(self, args: str) -> PrivacyRequest | None:
        if not self._config.enabled:
            return None
        raw = self._normalize(args)
        if not raw:
            return PrivacyRequest(kind="recent", count=self._clamp_count(None))
        if raw in {"all", "все", "всё", "*"}:
            return PrivacyRequest(kind="all")
        if raw in {"today", "сегодня"}:
            return self._period_today()
        if raw in {"yesterday", "вчера"}:
            return self._period_yesterday()
        if raw in {"hour", "час"}:
            return self._period_hours(1)
        if re.fullmatch(r"\d+", raw):
            return PrivacyRequest(kind="recent", count=self._clamp_count(int(raw)))
        hours_match = re.fullmatch(r"(\d+)\s*(?:h|ч|час|часа|часов)", raw)
        if hours_match is not None and int(hours_match.group(1)) > 0:
            return self._period_hours(int(hours_match.group(1)))
        day_match = re.fullmatch(r"(\d+)\s*(?:d|д|день|дня|дней)", raw)
        if day_match is not None and int(day_match.group(1)) > 0:
            return self._period_hours(int(day_match.group(1)) * 24)
        return None

    async def execute(
        self,
        request: PrivacyRequest,
        *,
        chat_id: int,
        thread_id: int | None,
        user_id: int | None,
        command_message_id: int | None,
        is_owner: bool,
        is_private: bool,
        replied_message_id: int | None = None,
    ) -> PrivacyEraseResult:
        chat_wide = is_private or is_owner
        user_filter = None if chat_wide else user_id
        command_db_id = None
        if command_message_id is not None:
            command_db_id = await self._db.find_message_db_id(
                chat_id,
                command_message_id,
            )
        before_db_id = command_db_id

        result = PrivacyEraseResult(request=request, chat_wide=chat_wide)
        if request.kind == "before":
            if replied_message_id is None:
                deleted_result = None
            else:
                anchor_db_id = await self._db.find_message_db_id(
                    chat_id,
                    replied_message_id,
                )
                if anchor_db_id is None:
                    deleted_result = None
                else:
                    deleted_result = await self._db.delete_messages(
                        chat_id,
                        thread_id=thread_id,
                        user_id=user_filter,
                        upto_db_id=anchor_db_id,
                        before_db_id=before_db_id,
                    )
        elif request.kind == "period":
            deleted_result = await self._db.delete_messages(
                chat_id,
                thread_id=thread_id,
                user_id=user_filter,
                before_db_id=before_db_id,
                since_ts=request.since_ts,
                until_ts=request.until_ts,
            )
        elif request.kind == "recent":
            deleted_result = await self._db.delete_messages(
                chat_id,
                thread_id=thread_id,
                user_id=user_filter,
                before_db_id=before_db_id,
                limit=self._clamp_count(request.count),
            )
        else:
            deleted_result = await self._db.delete_messages(
                chat_id,
                thread_id=thread_id,
                user_id=user_filter,
                before_db_id=before_db_id,
            )

        deleted_count = deleted_result.count if deleted_result is not None else 0
        user_ids = list(deleted_result.user_ids) if deleted_result is not None else []

        if command_db_id is not None:
            await self._db.delete_message_by_db_id(command_db_id)
        if deleted_count > 0 or request.kind == "all":
            await self._db.purge_detailed_requests(chat_id)
            await self._db.checkpoint_wal()

        memory_cleared = 0
        if self._config.wipe_memory and self._memory is not None and self._memory.enabled:
            try:
                memory_users: list[int] = list(user_ids)
                if not chat_wide and user_id is not None:
                    memory_users.append(user_id)
                memory_cleared = await self._memory.reset_for_erase(
                    chat_id=chat_id,
                    user_ids=memory_users,
                    chat_wide=chat_wide,
                )
            except Exception:
                logger.exception(
                    "privacy_memory_reset_failed",
                    extra={"chat_id": chat_id, "user_id": user_id},
                )

        result = PrivacyEraseResult(
            request=request,
            deleted=deleted_count,
            memory_cleared=memory_cleared,
            chat_wide=chat_wide,
        )
        logger.info(
            "privacy_erased",
            extra={
                "chat_id": chat_id,
                "user_id": user_id,
                "kind": request.kind,
                "deleted": deleted_count,
                "chat_wide": chat_wide,
                "memory_cleared": memory_cleared,
            },
        )
        return result
