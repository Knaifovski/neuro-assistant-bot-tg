from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    thread_id INTEGER,
    message_id INTEGER,
    user_id INTEGER,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    is_bot INTEGER NOT NULL DEFAULT 0,
    author_name TEXT,
    text TEXT NOT NULL,
    summary TEXT,
    is_pinned INTEGER NOT NULL DEFAULT 0,
    is_addressed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    created_ts REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS user_memory (
    user_id INTEGER NOT NULL,
    chat_id INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL DEFAULT '',
    last_message_id INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, chat_id)
);

CREATE TABLE IF NOT EXISTS detailed_requests (
    id TEXT PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    payload TEXT NOT NULL,
    answer TEXT,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS scheduled_deletions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    delete_at REAL NOT NULL,
    created_at REAL NOT NULL
);
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_messages_chat_id
    ON messages (chat_id, id DESC);

CREATE INDEX IF NOT EXISTS idx_messages_chat_created
    ON messages (chat_id, created_ts);

CREATE INDEX IF NOT EXISTS idx_messages_chat_thread
    ON messages (chat_id, thread_id, id DESC);

CREATE INDEX IF NOT EXISTS idx_messages_cleanup
    ON messages (is_pinned, created_ts);

CREATE INDEX IF NOT EXISTS idx_detailed_expires_at
    ON detailed_requests (expires_at);

CREATE INDEX IF NOT EXISTS idx_scheduled_deletions_due
    ON scheduled_deletions (delete_at);
"""

_MESSAGE_COLUMNS = (
    "id",
    "chat_id",
    "thread_id",
    "message_id",
    "user_id",
    "role",
    "is_bot",
    "author_name",
    "text",
    "summary",
    "is_pinned",
    "is_addressed",
    "created_at",
    "created_ts",
)

_PRUNE_MESSAGES = """
DELETE FROM messages
WHERE chat_id = ?
  AND is_pinned = 0
  AND id NOT IN (
      SELECT id FROM messages
      WHERE chat_id = ?
      ORDER BY created_ts DESC, id DESC
      LIMIT ?
  )
"""


@dataclass(frozen=True)
class StoredMessage:
    role: str
    text: str
    user_id: int | None = None
    message_id: int | None = None
    id: int = 0
    chat_id: int | None = None
    thread_id: int | None = None
    is_bot: bool = False
    author_name: str | None = None
    summary: str | None = None
    is_pinned: bool = False
    is_addressed: bool = False
    created_at: str = ""
    created_ts: float = 0.0


@dataclass(frozen=True)
class UserMemory:
    user_id: int
    chat_id: int
    content: str
    last_message_id: int
    updated_at: float


@dataclass(frozen=True)
class DeletedMessages:
    count: int
    user_ids: tuple[int, ...] = ()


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
        await conn.execute("PRAGMA secure_delete=ON")
        await conn.executescript(_BASE_SCHEMA)
        await self._migrate_messages(conn)
        await conn.executescript(_INDEXES)
        await conn.commit()
        self._conn = conn

    @staticmethod
    async def _migrate_messages(conn: aiosqlite.Connection) -> None:
        cursor = await conn.execute("PRAGMA table_info(messages)")
        rows = await cursor.fetchall()
        await cursor.close()
        columns = {row["name"] for row in rows}

        additions = {
            "thread_id": "thread_id INTEGER",
            "is_bot": "is_bot INTEGER NOT NULL DEFAULT 0",
            "author_name": "author_name TEXT",
            "summary": "summary TEXT",
            "is_pinned": "is_pinned INTEGER NOT NULL DEFAULT 0",
            "is_addressed": "is_addressed INTEGER NOT NULL DEFAULT 0",
            "created_ts": "created_ts REAL NOT NULL DEFAULT 0",
        }
        for name, definition in additions.items():
            if name not in columns:
                await conn.execute(f"ALTER TABLE messages ADD COLUMN {definition}")

        await conn.execute(
            """
            UPDATE messages
            SET created_ts = COALESCE(strftime('%s', created_at), 0)
            WHERE created_ts IS NULL OR created_ts = 0
            """
        )
        await conn.execute(
            "UPDATE messages SET is_bot = 1 WHERE role = 'assistant' AND is_bot = 0"
        )

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    @staticmethod
    def _add_thread_filter(
        sql: str,
        params: list[object],
        thread_id: int | None,
    ) -> tuple[str, list[object]]:
        if thread_id is None:
            return f"{sql} AND thread_id IS NULL", params
        params.append(thread_id)
        return f"{sql} AND thread_id = ?", params

    @staticmethod
    def _row_to_message(row: aiosqlite.Row) -> StoredMessage:
        return StoredMessage(
            id=row["id"],
            chat_id=row["chat_id"],
            thread_id=row["thread_id"],
            message_id=row["message_id"],
            user_id=row["user_id"],
            role=row["role"],
            is_bot=bool(row["is_bot"]),
            author_name=row["author_name"],
            text=row["text"],
            summary=row["summary"],
            is_pinned=bool(row["is_pinned"]),
            is_addressed=bool(row["is_addressed"]),
            created_at=row["created_at"],
            created_ts=float(row["created_ts"] or 0.0),
        )

    @staticmethod
    async def _repin_chat_locked(
        conn: aiosqlite.Connection,
        chat_id: int,
        pinned_last_n: int,
    ) -> None:
        await conn.execute(
            "UPDATE messages SET is_pinned = 0 WHERE chat_id = ?",
            (chat_id,),
        )
        if pinned_last_n <= 0:
            return
        await conn.execute(
            """
            UPDATE messages
            SET is_pinned = 1
            WHERE id IN (
                SELECT id FROM messages
                WHERE chat_id = ?
                ORDER BY created_ts DESC, id DESC
                LIMIT ?
            )
            """,
            (chat_id, pinned_last_n),
        )

    @staticmethod
    async def _cleanup_chat_locked(
        conn: aiosqlite.Connection,
        *,
        chat_id: int,
        ttl_hours: int,
        pinned_ttl_hours: int,
        now: float,
    ) -> int:
        removed = 0
        cursor = await conn.execute(
            """
            DELETE FROM messages
            WHERE chat_id = ?
              AND is_pinned = 0
              AND created_ts < ?
            """,
            (chat_id, now - ttl_hours * 3600),
        )
        removed += max(cursor.rowcount, 0)
        if pinned_ttl_hours > 0:
            cursor = await conn.execute(
                """
                DELETE FROM messages
                WHERE chat_id = ?
                  AND is_pinned = 1
                  AND created_ts < ?
                """,
                (chat_id, now - pinned_ttl_hours * 3600),
            )
            removed += max(cursor.rowcount, 0)
        return removed

    @staticmethod
    async def _prune_chat_locked(
        conn: aiosqlite.Connection,
        chat_id: int,
        buffer_size: int,
    ) -> None:
        await conn.execute(_PRUNE_MESSAGES, (chat_id, chat_id, buffer_size))

    async def add_message(
        self,
        chat_id: int,
        *,
        message_id: int | None,
        user_id: int | None,
        role: str,
        text: str,
        thread_id: int | None = None,
        is_bot: bool | None = None,
        author_name: str | None = None,
        summary: str | None = None,
        buffer_size: int = 300,
        pinned_last_n: int = 10,
        ttl_hours: int = 24,
        pinned_ttl_hours: int = 0,
        now: float | None = None,
        keep: int | None = None,
    ) -> int:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported role: {role}")
        if is_bot is None:
            is_bot = role == "assistant"
        if keep is not None:
            # Совместимость со старым API: keep задавал размер буфера.
            buffer_size = keep
        pinned_last_n = min(max(0, pinned_last_n), max(1, buffer_size))
        current_ts = time.time() if now is None else now
        created_at = datetime.fromtimestamp(current_ts, UTC).isoformat(timespec="seconds")
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                INSERT INTO messages
                    (chat_id, thread_id, message_id, user_id, role, is_bot,
                     author_name, text, summary, is_pinned, created_at, created_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    chat_id,
                    thread_id,
                    message_id,
                    user_id,
                    role,
                    int(is_bot),
                    author_name,
                    text,
                    summary,
                    created_at,
                    current_ts,
                ),
            )
            stored_id = int(cursor.lastrowid or 0)
            await self._repin_chat_locked(conn, chat_id, pinned_last_n)
            await self._cleanup_chat_locked(
                conn,
                chat_id=chat_id,
                ttl_hours=ttl_hours,
                pinned_ttl_hours=pinned_ttl_hours,
                now=current_ts,
            )
            await self._prune_chat_locked(conn, chat_id, buffer_size)
            await conn.commit()
        return stored_id

    async def update_user_message_text(
        self,
        chat_id: int,
        *,
        message_id: int,
        text: str,
    ) -> bool:
        """Обновляет текст пользовательского сообщения. Возвращает True, если строка была."""

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                UPDATE messages
                SET text = ?, summary = NULL
                WHERE chat_id = ? AND message_id = ? AND role = 'user'
                """,
                (text, chat_id, message_id),
            )
            updated = cursor.rowcount > 0
            await cursor.close()
            await conn.commit()
        return updated

    async def mark_message_addressed(self, chat_id: int, message_id: int) -> bool:
        """Помечает пользовательское сообщение адресованным боту."""

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                UPDATE messages
                SET is_addressed = 1
                WHERE chat_id = ? AND message_id = ? AND role = 'user'
                """,
                (chat_id, message_id),
            )
            updated = cursor.rowcount > 0
            await cursor.close()
            await conn.commit()
        return updated

    async def get_addressed_user_messages(
        self,
        user_id: int,
        *,
        after_id: int,
        limit: int,
        chat_id: int | None = None,
    ) -> list[StoredMessage]:
        if limit <= 0:
            return []
        sql = (
            f"SELECT {', '.join(_MESSAGE_COLUMNS)} FROM messages "
            "WHERE role = 'user' AND is_addressed = 1 AND user_id = ? AND id > ?"
        )
        params: list[object] = [user_id, after_id]
        if chat_id is not None:
            sql += " AND chat_id = ?"
            params.append(chat_id)
        sql += " ORDER BY id ASC LIMIT ?"
        params.append(limit)

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
            await cursor.close()
        return [self._row_to_message(row) for row in rows]

    async def get_user_memory(self, user_id: int, chat_id: int) -> UserMemory | None:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT user_id, chat_id, content, last_message_id, updated_at
                FROM user_memory
                WHERE user_id = ? AND chat_id = ?
                """,
                (user_id, chat_id),
            )
            row = await cursor.fetchone()
            await cursor.close()
        if row is None:
            return None
        return UserMemory(
            user_id=row["user_id"],
            chat_id=row["chat_id"],
            content=row["content"],
            last_message_id=row["last_message_id"],
            updated_at=float(row["updated_at"] or 0.0),
        )

    async def upsert_user_memory(
        self,
        *,
        user_id: int,
        chat_id: int,
        content: str,
        last_message_id: int,
        updated_at: float | None = None,
    ) -> None:
        current = time.time() if updated_at is None else updated_at
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                """
                INSERT INTO user_memory
                    (user_id, chat_id, content, last_message_id, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, chat_id) DO UPDATE SET
                    content = excluded.content,
                    last_message_id = excluded.last_message_id,
                    updated_at = excluded.updated_at
                """,
                (user_id, chat_id, content, last_message_id, current),
            )
            await conn.commit()

    async def delete_user_memory(self, user_id: int, chat_id: int | None = None) -> int:
        conn = self._require_conn()
        async with self._lock:
            if chat_id is None:
                cursor = await conn.execute(
                    "DELETE FROM user_memory WHERE user_id = ?",
                    (user_id,),
                )
            else:
                cursor = await conn.execute(
                    "DELETE FROM user_memory WHERE user_id = ? AND chat_id = ?",
                    (user_id, chat_id),
                )
            removed = max(cursor.rowcount, 0)
            await cursor.close()
            await conn.commit()
        return removed

    async def delete_chat_memory(self, chat_id: int) -> int:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                "DELETE FROM user_memory WHERE chat_id = ?",
                (chat_id,),
            )
            removed = max(cursor.rowcount, 0)
            await cursor.close()
            await conn.commit()
        return removed

    async def get_memory_user_ids(self, chat_id: int) -> list[int]:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                "SELECT user_id FROM user_memory WHERE chat_id = ?",
                (chat_id,),
            )
            rows = await cursor.fetchall()
            await cursor.close()
        return [int(row["user_id"]) for row in rows]

    async def cleanup_expired_memory(
        self,
        *,
        ttl_days: int,
        now: float | None = None,
    ) -> int:
        if ttl_days <= 0:
            return 0
        current = time.time() if now is None else now
        threshold = current - ttl_days * 86400
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                "DELETE FROM user_memory WHERE updated_at < ?",
                (threshold,),
            )
            removed = max(cursor.rowcount, 0)
            await cursor.close()
            await conn.commit()
        return removed

    async def get_max_message_id(
        self,
        *,
        chat_id: int | None = None,
        user_id: int | None = None,
    ) -> int:
        sql = "SELECT COALESCE(MAX(id), 0) AS max_id FROM messages WHERE 1 = 1"
        params: list[object] = []
        if chat_id is not None:
            sql += " AND chat_id = ?"
            params.append(chat_id)
        if user_id is not None:
            sql += " AND user_id = ?"
            params.append(user_id)
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(sql, params)
            row = await cursor.fetchone()
            await cursor.close()
        return int(row["max_id"]) if row is not None else 0

    async def find_message_db_id(self, chat_id: int, message_id: int) -> int | None:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT id FROM messages
                WHERE chat_id = ? AND message_id = ?
                ORDER BY id DESC LIMIT 1
                """,
                (chat_id, message_id),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return int(row["id"]) if row is not None else None

    async def get_message_by_message_id(
        self,
        chat_id: int,
        message_id: int,
    ) -> StoredMessage | None:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                f"SELECT {', '.join(_MESSAGE_COLUMNS)} FROM messages "
                "WHERE chat_id = ? AND message_id = ? "
                "ORDER BY id DESC LIMIT 1",
                (chat_id, message_id),
            )
            row = await cursor.fetchone()
            await cursor.close()
        return self._row_to_message(row) if row is not None else None

    async def delete_message_by_db_id(self, db_id: int) -> bool:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute("DELETE FROM messages WHERE id = ?", (db_id,))
            deleted = cursor.rowcount > 0
            await cursor.close()
            await conn.commit()
        return deleted

    async def _delete_messages_locked(
        self,
        where_sql: str,
        params: list[object],
        *,
        tail_sql: str = "",
    ) -> DeletedMessages:
        conn = self._require_conn()
        cursor = await conn.execute(
            f"SELECT id, user_id FROM messages WHERE {where_sql} {tail_sql}",
            params,
        )
        rows = await cursor.fetchall()
        await cursor.close()
        if not rows:
            return DeletedMessages(count=0)
        ids = [int(row["id"]) for row in rows]
        placeholders = ", ".join("?" for _ in ids)
        await conn.execute(
            f"DELETE FROM messages WHERE id IN ({placeholders})",
            ids,
        )
        user_ids = tuple(
            sorted({int(row["user_id"]) for row in rows if row["user_id"] is not None})
        )
        return DeletedMessages(count=len(ids), user_ids=user_ids)

    async def delete_messages(
        self,
        chat_id: int,
        *,
        thread_id: int | None,
        user_id: int | None = None,
        before_db_id: int | None = None,
        upto_db_id: int | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        limit: int | None = None,
    ) -> DeletedMessages:
        """Удаляет сообщения чата/топика по фильтрам (включая закреплённые)."""

        if limit is not None and limit <= 0:
            return DeletedMessages(count=0)
        where = "chat_id = ?"
        params: list[object] = [chat_id]
        where, params = self._add_thread_filter(where, params, thread_id)
        if user_id is not None:
            where += " AND user_id = ?"
            params.append(user_id)
        if before_db_id is not None:
            where += " AND id < ?"
            params.append(before_db_id)
        if upto_db_id is not None:
            where += " AND id <= ?"
            params.append(upto_db_id)
        if since_ts is not None:
            where += " AND created_ts >= ?"
            params.append(since_ts)
        if until_ts is not None:
            where += " AND created_ts < ?"
            params.append(until_ts)
        tail = "ORDER BY id DESC"
        if limit is not None:
            tail += " LIMIT ?"
            params.append(limit)
        conn = self._require_conn()
        async with self._lock:
            result = await self._delete_messages_locked(where, params, tail_sql=tail)
            await conn.commit()
        return result

    async def purge_detailed_requests(self, chat_id: int) -> int:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(
                "DELETE FROM detailed_requests WHERE chat_id = ?",
                (chat_id,),
            )
            removed = max(cursor.rowcount, 0)
            await cursor.close()
            await conn.commit()
        return removed

    async def checkpoint_wal(self) -> None:
        conn = self._require_conn()
        async with self._lock:
            await conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    async def get_recent_messages(
        self,
        chat_id: int,
        *,
        limit: int,
        thread_id: int | None = None,
        exclude_message_id: int | None = None,
        exclude_bots: bool = False,
        since_ts: float | None = None,
    ) -> list[StoredMessage]:
        if limit <= 0:
            return []
        sql = f"SELECT {', '.join(_MESSAGE_COLUMNS)} FROM messages WHERE chat_id = ?"
        params: list[object] = [chat_id]
        sql, params = self._add_thread_filter(sql, params, thread_id)
        if exclude_message_id is not None:
            sql += " AND (message_id IS NULL OR message_id != ?)"
            params.append(exclude_message_id)
        if exclude_bots:
            sql += " AND is_bot = 0"
        if since_ts is not None:
            sql += " AND created_ts >= ?"
            params.append(since_ts)
        sql += " ORDER BY created_ts DESC, id DESC LIMIT ?"
        params.append(limit)

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
            await cursor.close()

        return [self._row_to_message(row) for row in reversed(rows)]

    async def get_history(
        self,
        chat_id: int,
        *,
        limit: int,
        thread_id: int | None = None,
        exclude_message_id: int | None = None,
    ) -> list[StoredMessage]:
        """Совместимый alias для старого кода и тестов."""

        return await self.get_recent_messages(
            chat_id,
            limit=limit,
            thread_id=thread_id,
            exclude_message_id=exclude_message_id,
        )

    async def get_last_bot_message(
        self,
        chat_id: int,
        *,
        thread_id: int | None = None,
        exclude_message_id: int | None = None,
        since_ts: float | None = None,
    ) -> StoredMessage | None:
        sql = (
            f"SELECT {', '.join(_MESSAGE_COLUMNS)} FROM messages "
            "WHERE chat_id = ? AND is_bot = 1"
        )
        params: list[object] = [chat_id]
        sql, params = self._add_thread_filter(sql, params, thread_id)
        if exclude_message_id is not None:
            sql += " AND (message_id IS NULL OR message_id != ?)"
            params.append(exclude_message_id)
        if since_ts is not None:
            sql += " AND created_ts >= ?"
            params.append(since_ts)
        sql += " ORDER BY created_ts DESC, id DESC LIMIT 1"

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(sql, params)
            row = await cursor.fetchone()
            await cursor.close()
        return self._row_to_message(row) if row is not None else None

    async def get_messages_since(
        self,
        chat_id: int,
        *,
        since_ts: float,
        until_ts: float | None = None,
        limit: int = 300,
        thread_id: int | None = None,
        exclude_message_id: int | None = None,
    ) -> list[StoredMessage]:
        if limit <= 0:
            return []
        sql = (
            f"SELECT {', '.join(_MESSAGE_COLUMNS)} FROM messages "
            "WHERE chat_id = ? AND created_ts >= ?"
        )
        params: list[object] = [chat_id, since_ts]
        sql, params = self._add_thread_filter(sql, params, thread_id)
        if until_ts is not None:
            sql += " AND created_ts < ?"
            params.append(until_ts)
        if exclude_message_id is not None:
            sql += " AND (message_id IS NULL OR message_id != ?)"
            params.append(exclude_message_id)
        sql += " ORDER BY created_ts ASC, id ASC LIMIT ?"
        params.append(limit)

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(sql, params)
            rows = await cursor.fetchall()
            await cursor.close()

        return [self._row_to_message(row) for row in rows]

    async def count_messages(
        self,
        chat_id: int,
        *,
        since_ts: float | None = None,
        until_ts: float | None = None,
        thread_id: int | None = None,
        exclude_message_id: int | None = None,
    ) -> int:
        sql = "SELECT COUNT(*) AS total FROM messages WHERE chat_id = ?"
        params: list[object] = [chat_id]
        sql, params = self._add_thread_filter(sql, params, thread_id)
        if since_ts is not None:
            sql += " AND created_ts >= ?"
            params.append(since_ts)
        if until_ts is not None:
            sql += " AND created_ts < ?"
            params.append(until_ts)
        if exclude_message_id is not None:
            sql += " AND (message_id IS NULL OR message_id != ?)"
            params.append(exclude_message_id)

        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute(sql, params)
            row = await cursor.fetchone()
            await cursor.close()
        return int(row["total"]) if row is not None else 0

    async def set_message_summary(self, message_db_id: int, summary: str) -> None:
        conn = self._require_conn()
        async with self._lock:
            await conn.execute(
                "UPDATE messages SET summary = ? WHERE id = ?",
                (summary, message_db_id),
            )
            await conn.commit()

    async def cleanup_expired_messages(
        self,
        *,
        ttl_hours: int,
        pinned_ttl_hours: int = 0,
        now: float | None = None,
    ) -> int:
        current_ts = time.time() if now is None else now
        conn = self._require_conn()
        async with self._lock:
            if pinned_ttl_hours > 0:
                cursor = await conn.execute(
                    """
                    DELETE FROM messages
                    WHERE (is_pinned = 0 AND created_ts < ?)
                       OR (is_pinned = 1 AND created_ts < ?)
                    """,
                    (
                        current_ts - ttl_hours * 3600,
                        current_ts - pinned_ttl_hours * 3600,
                    ),
                )
            else:
                cursor = await conn.execute(
                    """
                    DELETE FROM messages
                    WHERE is_pinned = 0 AND created_ts < ?
                    """,
                    (current_ts - ttl_hours * 3600,),
                )
            await conn.commit()
            return max(cursor.rowcount, 0)

    async def repin_all_chats(self, pinned_last_n: int) -> int:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute("SELECT DISTINCT chat_id FROM messages")
            rows = await cursor.fetchall()
            await cursor.close()
            for row in rows:
                await self._repin_chat_locked(conn, int(row["chat_id"]), pinned_last_n)
            await conn.commit()
        return len(rows)

    async def prune_all_chats(self, buffer_size: int) -> int:
        conn = self._require_conn()
        async with self._lock:
            cursor = await conn.execute("SELECT DISTINCT chat_id FROM messages")
            rows = await cursor.fetchall()
            await cursor.close()
            for row in rows:
                await self._prune_chat_locked(conn, int(row["chat_id"]), buffer_size)
            await conn.commit()
        return len(rows)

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
