from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import LLMConfig
from src.services.database import Database, StoredMessage


@dataclass(frozen=True)
class BuiltPrompt:
    messages: list[dict[str, str]]
    detailed: bool


class ContextService:
    """История сообщений и сборка промпта для DeepSeek."""

    def __init__(self, database: Database, config: LLMConfig, context_keep: int) -> None:
        self._db = database
        self._config = config
        self._context_keep = context_keep

    async def store_user(
        self,
        *,
        chat_id: int,
        message_id: int | None,
        user_id: int | None,
        text: str,
    ) -> None:
        text = text.strip()
        if not text:
            return
        await self._db.add_message(
            chat_id,
            message_id=message_id,
            user_id=user_id,
            role="user",
            text=text[: self._config.max_input_chars],
            keep=self._context_keep,
        )

    async def store_assistant(self, *, chat_id: int, message_id: int | None, text: str) -> None:
        text = text.strip()
        if not text:
            return
        await self._db.add_message(
            chat_id,
            message_id=message_id,
            user_id=None,
            role="assistant",
            text=text[: self._config.max_input_chars],
            keep=self._context_keep,
        )

    async def get_history(
        self,
        *,
        chat_id: int,
        exclude_message_id: int | None = None,
    ) -> list[StoredMessage]:
        return await self._db.get_history(
            chat_id,
            limit=self._config.history_messages,
            exclude_message_id=exclude_message_id,
        )

    def build_messages(
        self,
        *,
        history: list[StoredMessage],
        current_text: str,
        replied_text: str | None = None,
        detailed: bool = False,
        extra_context: str | None = None,
    ) -> BuiltPrompt:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._config.system_prompt.strip()}
        ]

        for item in history[-self._config.history_messages :]:
            text = item.text.strip()
            if not text:
                continue
            messages.append(
                {
                    "role": item.role,
                    "content": text[: self._config.max_history_chars],
                }
            )

        current = (current_text or "").strip()[: self._config.max_input_chars]
        sections: list[str] = []
        if replied_text:
            replied = replied_text.strip()[: self._config.max_replied_chars]
            sections.append(f"Сообщение, на которое отвечают:\n{replied}")
        if extra_context:
            sections.append(extra_context.strip())
        if sections:
            sections.append(f"Запрос пользователя:\n{current}")
            current = "\n\n".join(sections)

        if detailed and self._config.detailed_suffix.strip():
            current = f"{current}\n\n{self._config.detailed_suffix.strip()}"

        messages.append({"role": "user", "content": current})
        return BuiltPrompt(messages=messages, detailed=detailed)

    @staticmethod
    def messages_to_json(messages: list[dict[str, str]]) -> str:
        import json

        return json.dumps(messages, ensure_ascii=False)

    @staticmethod
    def messages_from_json(payload: str) -> list[dict[str, Any]]:
        import json

        data = json.loads(payload)
        if not isinstance(data, list) or not data:
            raise ValueError("Invalid detailed payload")
        result: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                raise TypeError("Invalid detailed payload item")
            role = item.get("role")
            content = item.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise TypeError("Invalid detailed payload item")
            result.append({"role": role, "content": content})
        return result
