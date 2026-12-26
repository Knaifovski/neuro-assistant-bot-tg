from __future__ import annotations

from src.utils.texts import FALLBACK_TEMPLATE


class ConfigError(Exception):
    """Ошибка загрузки/валидации конфигурации."""


class AppError(Exception):
    """Базовая ошибка, которую можно показать пользователю в безопасном виде."""

    default_reason = "внутренняя ошибка"

    def __init__(self, reason: str | None = None) -> None:
        self.user_reason = reason or self.default_reason
        super().__init__(self.user_reason)


class LLMError(AppError):
    default_reason = "ошибка LLM"


class LLMTimeoutError(LLMError):
    default_reason = "LLM не ответил вовремя"


class VisionError(AppError):
    default_reason = "не удалось разобрать изображение"


class MediaError(AppError):
    default_reason = "не удалось скачать видео"


class UnsupportedMediaError(MediaError):
    default_reason = "ссылка не поддерживается"


class MediaTooLargeError(MediaError):
    default_reason = "видео больше 50 МБ"


class MediaTimeoutError(MediaError):
    default_reason = "скачивание видео превысило лимит времени"


class WebError(AppError):
    default_reason = "не удалось прочитать страницу"


class VideoSummaryError(AppError):
    default_reason = "не удалось пересказать видео"


class VideoTooLongError(VideoSummaryError):
    default_reason = "видео слишком длинное для пересказа"


class ASRError(AppError):
    default_reason = "не удалось распознать речь в видео"


class ASRTimeoutError(ASRError):
    default_reason = "распознавание речи заняло слишком много времени"


class MemeError(AppError):
    default_reason = "не удалось сделать мем"


def user_reason(exc: BaseException) -> str:
    if isinstance(exc, AppError):
        return exc.user_reason
    return AppError.default_reason


def fallback_message(exc: BaseException) -> str:
    return FALLBACK_TEMPLATE.format(reason=user_reason(exc))
