from __future__ import annotations

from src.config import ReactionsConfig
from src.services.reactions import (
    ReactionService,
    extract_reaction_marker,
    normalize_reaction_emoji,
)


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_normalize_reaction_emoji_accepts_telegram_list() -> None:
    assert normalize_reaction_emoji("🤣") == "🤣"
    assert normalize_reaction_emoji("❤️") == "❤"
    assert normalize_reaction_emoji("❤️‍🔥") == "❤‍🔥"
    assert normalize_reaction_emoji("✍️") == "✍"


def test_normalize_reaction_emoji_rejects_unsupported() -> None:
    assert normalize_reaction_emoji("😂") is None
    assert normalize_reaction_emoji("😏") is None
    assert normalize_reaction_emoji("не эмодзи") is None
    assert normalize_reaction_emoji("") is None
    assert normalize_reaction_emoji(None) is None


def test_extract_reaction_marker_strips_marker_and_returns_emoji() -> None:
    text, reaction = extract_reaction_marker("Норм пошутил.\n[[react:🤣]]")

    assert text == "Норм пошутил."
    assert reaction == "🤣"


def test_extract_reaction_marker_without_marker() -> None:
    text, reaction = extract_reaction_marker("Обычный ответ.")

    assert text == "Обычный ответ."
    assert reaction is None


def test_extract_reaction_marker_drops_unsupported_emoji() -> None:
    text, reaction = extract_reaction_marker("Ответ.\n[[react:😂]]")

    assert text == "Ответ."
    assert reaction is None


def test_extract_reaction_marker_ignores_multiple_markers() -> None:
    text, reaction = extract_reaction_marker(
        "Ответ.\n[[react:🔥]]\n[[react:👍]]"
    )

    assert text == "Ответ."
    assert reaction is None


def test_extract_reaction_marker_only_marker_leaves_empty_text() -> None:
    text, reaction = extract_reaction_marker("[[react:🔥]]")

    assert text == ""
    assert reaction == "🔥"


def test_reaction_service_disabled_by_default() -> None:
    clock = FakeClock()
    service = ReactionService(ReactionsConfig(), clock=clock)

    assert service.enabled is False
    assert service.allows_chat(100) is False
    assert service.try_acquire(100) is False


def test_reaction_service_empty_whitelist_allows_any_chat() -> None:
    clock = FakeClock()
    service = ReactionService(
        ReactionsConfig(enabled=True, cooldown_seconds=0),
        clock=clock,
    )

    assert service.allows_chat(100) is True
    assert service.try_acquire(100) is True
    assert service.try_acquire(-200) is True


def test_reaction_service_whitelist_filters_chats() -> None:
    clock = FakeClock()
    service = ReactionService(
        ReactionsConfig(enabled=True, chat_ids=[100], cooldown_seconds=0),
        clock=clock,
    )

    assert service.allows_chat(100) is True
    assert service.allows_chat(200) is False
    assert service.try_acquire(200) is False


def test_reaction_service_cooldown_per_chat() -> None:
    clock = FakeClock()
    service = ReactionService(
        ReactionsConfig(enabled=True, cooldown_seconds=300),
        clock=clock,
    )

    assert service.try_acquire(100) is True
    assert service.try_acquire(100) is False
    assert service.try_acquire(200) is True

    clock.now += 299
    assert service.try_acquire(100) is False

    clock.now += 1
    assert service.try_acquire(100) is True
