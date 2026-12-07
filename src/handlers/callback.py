from __future__ import annotations

import asyncio
import logging
from typing import Any
from weakref import WeakValueDictionary

from aiogram import F, Router
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)

from src.config import AppConfig
from src.services.context import ContextService
from src.services.database import Database
from src.services.llm import LLMService
from src.services.ratelimit import RateLimiter
from src.utils.errors import AppError, fallback_message
from src.utils.telegram import typing_indicator
from src.utils.texts import (
    DETAIL_BUTTON_TEXT,
    DETAIL_CALLBACK_PREFIX,
    DETAIL_EXPIRED_TEXT,
    DETAIL_NOT_FOUND_TEXT,
    DETAIL_WORKING_TEXT,
    RATE_LIMIT_TEMPLATE,
)

logger = logging.getLogger(__name__)
router = Router(name="callbacks")

# Защита от двойного нажатия: два callback не должны одновременно звать LLM.
# WeakValueDictionary не даёт словарю расти бесконечно: пока lock используется,
# на него есть сильная ссылка в задаче.
_detail_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def detail_keyboard(callback_data: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=DETAIL_BUTTON_TEXT, callback_data=callback_data)]
        ]
    )


async def _edit_message(callback: CallbackQuery, text: str) -> bool:
    message = callback.message
    if message is None or not hasattr(message, "edit_text"):
        return False

    markup = detail_keyboard(callback.data) if callback.data else None
    try:
        await message.edit_text(text, reply_markup=markup)
        return True
    except TelegramBadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return True
        logger.warning("detail_edit_failed", extra={"reason": str(exc)})
    except TelegramAPIError:
        logger.warning("detail_edit_failed", exc_info=True)

    # Если сообщение уже нельзя редактировать — отправляем новым, сохраняя кнопку.
    if not hasattr(message, "answer"):
        return False
    try:
        await message.answer(text, reply_markup=markup)
        return True
    except TelegramAPIError:
        logger.warning("detail_send_failed", exc_info=True)
        return False


async def _remove_keyboard(callback: CallbackQuery) -> None:
    message = callback.message
    if message is None or not hasattr(message, "edit_reply_markup"):
        return
    try:
        await message.edit_reply_markup(reply_markup=None)
    except TelegramAPIError:
        logger.debug("detail_keyboard_remove_failed", exc_info=True)


async def _send_fallback(callback: CallbackQuery, exc: BaseException) -> None:
    text = fallback_message(exc)
    message = callback.message
    if message is not None and hasattr(message, "reply"):
        try:
            await message.reply(text)
            return
        except TelegramAPIError:
            logger.warning("detail_fallback_reply_failed", exc_info=True)
    if message is not None:
        try:
            await callback.bot.send_message(chat_id=message.chat.id, text=text)
        except TelegramAPIError:
            logger.warning("detail_fallback_send_failed", exc_info=True)


async def _answer(callback: CallbackQuery, text: str, *, show_alert: bool = False) -> None:
    try:
        await callback.answer(text, show_alert=show_alert)
    except TelegramAPIError:
        logger.debug("callback_answer_failed", exc_info=True)


async def _process_detail_callback(
    callback: CallbackQuery,
    db: Database,
    context_service: ContextService,
    llm_service: LLMService,
    rate_limiter: RateLimiter,
    app_config: AppConfig,
    owner_id: int,
) -> None:
    if not callback.data:
        await _answer(callback, DETAIL_NOT_FOUND_TEXT, show_alert=True)
        return

    request_id = callback.data[len(DETAIL_CALLBACK_PREFIX) :]
    request = await db.get_detailed_request(request_id)
    if request is None:
        await _answer(callback, DETAIL_NOT_FOUND_TEXT, show_alert=True)
        return

    if callback.message is not None and request.chat_id != callback.message.chat.id:
        await _answer(callback, DETAIL_NOT_FOUND_TEXT, show_alert=True)
        return

    if request.is_expired():
        await _remove_keyboard(callback)
        await db.delete_detailed_request(request_id)
        await _answer(callback, DETAIL_EXPIRED_TEXT, show_alert=True)
        return

    if request.answer:
        await _edit_message(callback, request.answer)
        await _answer(callback, "Готово")
        return

    if not (app_config.rate_limit.exempt_owner and callback.from_user.id == owner_id):
        allowed, remaining = await rate_limiter.hit(callback.from_user.id)
        if not allowed:
            await _answer(
                callback,
                RATE_LIMIT_TEMPLATE.format(seconds=remaining),
                show_alert=True,
            )
            return

    lock = _detail_locks.get(request_id)
    if lock is None:
        lock = asyncio.Lock()
        _detail_locks[request_id] = lock
    await _answer(callback, DETAIL_WORKING_TEXT)

    async with lock:
        request = await db.get_detailed_request(request_id)
        if request is None:
            await _answer(callback, DETAIL_NOT_FOUND_TEXT, show_alert=True)
            return
        if request.is_expired():
            await _remove_keyboard(callback)
            await db.delete_detailed_request(request_id)
            await _answer(callback, DETAIL_EXPIRED_TEXT, show_alert=True)
            return
        if request.answer:
            await _edit_message(callback, request.answer)
            return

        try:
            messages: list[dict[str, Any]] = context_service.messages_from_json(
                request.payload
            )
            chat_id = (
                callback.message.chat.id
                if callback.message is not None
                else callback.from_user.id
            )
            async with typing_indicator(callback.bot, chat_id):
                answer = await llm_service.complete(messages, detailed=True)
                await db.set_detailed_answer(request_id, answer)
            await _edit_message(callback, answer)
        except AppError as exc:
            logger.warning(
                "detail_generation_failed",
                extra={"request_id": request_id},
            )
            await _send_fallback(callback, exc)
        except Exception as exc:
            logger.exception(
                "detail_generation_unexpected_error",
                extra={"request_id": request_id},
            )
            await _send_fallback(callback, exc)


@router.callback_query(F.data.startswith(DETAIL_CALLBACK_PREFIX))
async def handle_detail_callback(
    callback: CallbackQuery,
    db: Database,
    context_service: ContextService,
    llm_service: LLMService,
    rate_limiter: RateLimiter,
    app_config: AppConfig,
    owner_id: int,
) -> None:
    try:
        await _process_detail_callback(
            callback,
            db=db,
            context_service=context_service,
            llm_service=llm_service,
            rate_limiter=rate_limiter,
            app_config=app_config,
            owner_id=owner_id,
        )
    except Exception as exc:
        logger.exception("detail_callback_failed")
        await _send_fallback(callback, exc)


__all__ = ["detail_keyboard", "router"]
