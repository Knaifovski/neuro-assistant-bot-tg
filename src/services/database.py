from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    message_id INTEGER,
    user_id INTEGER,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_chat_id
    ON messages (chat_id, id DESC);

CREATE TABLE IF NOT EXISTS detailed_requests (
    id TEXT PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    payload TEXT NOT NULL,
    answer TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_detailed_expires_at
    ON detailed_requests (expires_at);

CREATE TABLE IF NOT EXISTS scheduled_deletions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    delete_at REAL NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_scheduled_deletions_due
    ON scheduled_deletions (delete_at);
"""

_PRUNE_MESSAGES = """
DELETE FROM messages
WHERE chat_id = ?
  AND id NOT IN (
      SELECT id FROM messages
      WHERE chat_id = ?
      ORDER BY id DESC
      LIMIT ?
  )
"""


@dataclass(frozen=True)
class StoredMessage:
    role: str
    text: str
    user_id: int | None = None
    message_id: int | None = None


@dataclass(frozen=True)
class DetailedRequest:
    id: str
    chat_id: int
    user_id: int
    payload: str
    answer: str | None
    created_at: float
    expires_at: float

    def is_expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.time()) > self.expires_at


@dataclass(frozen=True)
class ScheduledDeletion:
    id: int
    chat_id: int
    message_id: int
    delete_at: float


class Database:
    """Единственное SQLite-соединение (WAL) для истории и кнопок «Подробнее»."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    @property
    def path(self) -> Path:
        return self._path

    async def connect(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self._path))
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.execute("PRAGMA busy_timeout=5000")
        await conn.executescript(_SCHEMA)
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    async def add_message(
        self,
        chat_id: int,
        *,
        message_id: int | None,
        user_id: int | None,
        role: str,
        text: str,
        keep: int,
    ) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported role: {role}")
        now = datetime.now(UTC).isoformat(timespec="seconds")
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO messages (chat_id, message_id, user_id, role, text, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, message_id, user_id, role, text, now),
            )
            await conn.execute(_PRUNE_MESSAGES, (chat_id, chat_id, keep))
            await conn.commit()

    async def get_history(
        self,
        chat_id: int,
        *,
        limit: int,
        exclude_message_id: int | None = None,
    ) -> list[StoredMessage]:
        if limit <= 0:
            return []
        sql = "SELECT role, text, user_id, message_id FROM messages WHERE chat_id = ?"
        params: list[object] = [chat_id]
        if exclude_message_id is not None:
            sql += " AND (message_id IS NULL OR message_id != ?)"
            params.append(exclude_message_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
            await cursor.close()

        return [
            StoredMessage(
                role=row["role"],
                text=row["text"],
                user_id=row["user_id"],
                message_id=row["message_id"],
            )
            for row in reversed(rows)
        ]

    async def create_detailed_request(
        self,
        *,
        chat_id: int,
        user_id: int,
        payload: str,
        ttl_seconds: int,
    ) -> str:
        request_id = uuid.uuid4().hex
        now = time.time()
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO detailed_requests
                    (id, chat_id, user_id, payload, answer, created_at, expires_at)
                VALUES (?, ?, ?, ?, NULL, ?, ?)
                """,
                (request_id, chat_id, user_id, payload, now, now + ttl_seconds),
            )
            # Держим таблицу маленькой: старые записи не нужны.
            await conn.execute(
                "DELETE FROM detailed_requests WHERE expires_at < ?",
                (now - 86400,),
            )
            await conn.commit()
        return request_id

    async def get_detailed_request(self, request_id: str) -> DetailedRequest | None:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, user_id, payload, answer, created_at, expires_at
                FROM detailed_requests
                WHERE id = ?
                """,
                (request_id,),
            )
            row = await cursor.fetchone()
            await cursor.close()

        if row is None:
            return None
        return DetailedRequest(
            id=row["id"],
            chat_id=row["chat_id"],
            user_id=row["user_id"],
            payload=row["payload"],
            answer=row["answer"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
        )

    async def set_detailed_answer(self, request_id: str, answer: str) -> None:
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                "UPDATE detailed_requests SET answer = ? WHERE id = ?",
                (answer, request_id),
            )
            await conn.commit()

    async def delete_detailed_request(self, request_id: str) -> None:
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                "DELETE FROM detailed_requests WHERE id = ?",
                (request_id,),
            )
            await conn.commit()

    async def purge_expired_details(self, *, older_than_seconds: int = 0) -> int:
        threshold = time.time() - older_than_seconds
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                "DELETE FROM detailed_requests WHERE expires_at < ?",
                (threshold,),
            )
            await conn.commit()
            return max(cursor.rowcount, 0)

    async def schedule_deletion(
        self,
        *,
        chat_id: int,
        message_id: int,
        delay_seconds: int,
        now: float | None = None,
    ) -> int:
        if delay_seconds <= 0:
            raise ValueError("delay_seconds must be positive")
        current = time.time() if now is None else now
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                INSERT INTO scheduled_deletions
                    (chat_id, message_id, delete_at, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (chat_id, message_id, current + delay_seconds, current),
            )
            await conn.commit()
            return int(cursor.lastrowid or 0)

    async def get_due_deletions(
        self,
        *,
        now: float | None = None,
        limit: int = 50,
    ) -> list[ScheduledDeletion]:
        current = time.time() if now is None else now
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT id, chat_id, message_id, delete_at
                FROM scheduled_deletions
                WHERE delete_at <= ?
                ORDER BY delete_at ASC
                LIMIT ?
                """,
                (current, limit),
            )
            rows = await cursor.fetchall()
            await cursor.close()

        return [
            ScheduledDeletion(
                id=row["id"],
                chat_id=row["chat_id"],
                message_id=row["message_id"],
                delete_at=row["delete_at"],
            )
            for row in rows
        ]

    async def remove_scheduled_deletion(self, deletion_id: int) -> None:
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                "DELETE FROM scheduled_deletions WHERE id = ?",
                (deletion_id,),
            )
            await conn.commit()
