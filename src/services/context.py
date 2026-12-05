from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.config import LLMConfig
from src.services.database import Database, StoredMessage
from src.utils.telegram import BotIdentity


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

    def _build_system_prompt(self, bot_identity: BotIdentity | None) -> str:
        parts: list[str] = []

        if bot_identity is not None:
            username = (
                f"@{bot_identity.username}" if bot_identity.username else "Telegram-бот"
            )
            names: list[str] = [self._config.assistant_name]
            names.extend(self._config.assistant_aliases)
            if bot_identity.first_name:
                names.append(bot_identity.first_name)

            unique_names: list[str] = []
            seen: set[str] = set()
            for name in names:
                normalized = name.strip().casefold()
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    unique_names.append(name.strip())

            names_text = ", ".join(unique_names)
            parts.append(
                f"Ты — {username}. Твоё имя: {names_text}. "
                "Если пользователь обращается по этому username или этим именам — "
                "он обращается к тебе. Ты не сторонний бот: не отрицай своё имя и username."
            )

        persona = self._config.persona_prompt.strip()
        if persona:
            parts.append(persona)

        rules = self._config.system_prompt.strip()
        if rules:
            parts.append(rules)

        return "\n\n".join(parts)

    def build_messages(
        self,
        *,
        history: list[StoredMessage],
        current_text: str,
        replied_text: str | None = None,
        detailed: bool = False,
        extra_context: str | None = None,
        bot_identity: BotIdentity | None = None,
    ) -> BuiltPrompt:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt(bot_identity)}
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
