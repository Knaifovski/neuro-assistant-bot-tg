from __future__ import annotations

from src.utils.errors import (
    AppError,
    LLMTimeoutError,
    MediaTooLargeError,
    fallback_message,
    user_reason,
)


def test_fallback_format_and_known_reasons() -> None:
    assert fallback_message(AppError()) == "⚠️ Не смог обработать запрос: внутренняя ошибка"
    assert "50 МБ" in fallback_message(MediaTooLargeError())
    assert "30" in fallback_message(LLMTimeoutError("LLM не ответил за 30 сек"))
    assert user_reason(ValueError("boom")) == "внутренняя ошибка"
    assert "если" not in fallback_message(ValueError("boom"))
