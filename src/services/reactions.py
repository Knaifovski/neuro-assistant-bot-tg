from __future__ import annotations

import re
import time
from collections.abc import Callable

from src.config import ReactionsConfig

# Список ReactionTypeEmoji из Telegram Bot API.
_TELEGRAM_REACTION_EMOJIS_RAW = (
    "❤",
    "👍",
    "👎",
    "🔥",
    "🥰",
    "👏",
    "😁",
    "🤔",
    "🤯",
    "😱",
    "🤬",
    "😢",
    "🎉",
    "🤩",
    "🤮",
    "💩",
    "🙏",
    "👌",
    "🕊",
    "🤡",
    "🥱",
    "🥴",
    "😍",
    "🐳",
    "❤‍🔥",
    "🌚",
    "🌭",
    "💯",
    "🤣",
    "⚡",
    "🍌",
    "🏆",
    "💔",
    "🤨",
    "😐",
    "🍓",
    "🍾",
    "💋",
    "🖕",
    "😈",
    "😴",
    "😭",
    "🤓",
    "👻",
    "👨‍💻",
    "👀",
    "🎃",
    "🙈",
    "😇",
    "😨",
    "🤝",
    "✍",
    "🤗",
    "🫡",
    "🎅",
    "🎄",
    "☃",
    "💅",
    "🤪",
    "🗿",
    "🆒",
    "💘",
    "🙉",
    "🦄",
    "😘",
    "💊",
    "🙊",
    "😎",
    "👾",
    "🤷‍♂",
    "🤷",
    "🤷‍♀",
    "😡",
)

_REACTION_MARKER_RE = re.compile(
    r"\[\[\s*react\s*:\s*([^\[\]]+?)\s*\]\]",
    re.IGNORECASE,
)


def _normalize_emoji(raw: str) -> str:
    return raw.strip().replace("\ufe0f", "")


_TELEGRAM_REACTION_EMOJIS = frozenset(
    _normalize_emoji(emoji) for emoji in _TELEGRAM_REACTION_EMOJIS_RAW
)


def normalize_reaction_emoji(raw: str | None) -> str | None:
    """Возвращает канонический эмодзи, если Telegram принимает его в реакциях."""

    if not raw:
        return None
    candidate = _normalize_emoji(raw)
    if not candidate or candidate not in _TELEGRAM_REACTION_EMOJIS:
        return None
    return candidate


def extract_reaction_marker(text: str) -> tuple[str, str | None]:
    """Вырезает служебный маркер [[react:эмодзи]] из ответа LLM.

    Реакция возвращается, только если маркер один и эмодзи допустим для Telegram.
    Маркеры вырезаются в любом случае, чтобы служебная разметка не попала в чат.
    """

    matches = list(_REACTION_MARKER_RE.finditer(text or ""))
    reaction: str | None = None
    if len(matches) == 1:
        reaction = normalize_reaction_emoji(matches[0].group(1))

    clean = _REACTION_MARKER_RE.sub("", text or "")
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    clean = re.sub(r"[ \t]+\n", "\n", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    return clean.strip(), reaction


class ReactionService:
    """Whitelist чатов и cooldown для реакций бота."""

    def __init__(
        self,
        config: ReactionsConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._clock = clock
        self._last_reaction_at: dict[int, float] = {}

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def allows_chat(self, chat_id: int) -> bool:
        if not self._config.enabled:
            return False
        if not self._config.chat_ids:
            return True
        return chat_id in self._config.chat_ids

    def try_acquire(self, chat_id: int) -> bool:
        """Проверяет чат и cooldown; при успехе резервирует слот реакции."""

        if not self.allows_chat(chat_id):
            return False
        now = self._clock()
        last = self._last_reaction_at.get(chat_id)
        if last is not None and now - last < self._config.cooldown_seconds:
            return False
        self._last_reaction_at[chat_id] = now
        return True
