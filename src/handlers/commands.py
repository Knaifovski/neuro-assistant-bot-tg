from __future__ import annotations

import logging

from aiogram import Router
from aiogram.filters import Command, CommandStart
from aiogram.types import ChatMemberUpdated, Message

from src.config import AppConfig
from src.handlers.memory import handle_memory_remember, handle_memory_show
from src.handlers.privacy import execute_privacy_request
from src.services.access import AccessService
from src.services.database import Database
from src.services.health import HealthService
from src.services.memory import MemoryService
from src.services.privacy import PrivacyService
from src.utils.errors import fallback_message
from src.utils.telegram import typing_indicator
from src.utils.texts import (
    HEALTH_DENIED_TEXT,
    HELP_TEXT,
    MEMORY_DISABLED_TEXT,
    MEMORY_REMEMBER_EMPTY_TEXT,
    PRIVACY_USAGE_TEXT,
    START_TEXT,
)

logger = logging.getLogger(__name__)
router = Router(name="commands")


@router.message(CommandStart())
async def handle_start(message: Message) -> None:
    await message.reply(START_TEXT)


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    await message.reply(HELP_TEXT)


def _command_args(message: Message) -> str:
    text = (message.text or "").strip()
    parts = text.split(maxsplit=1)
    return parts[1].strip() if len(parts) > 1 else ""


@router.message(Command("forget"))
async def handle_forget(
    message: Message,
    privacy_service: PrivacyService,
    db: Database,
    app_config: AppConfig,
    owner_id: int,
) -> None:
    if privacy_service is None or not privacy_service.enabled:
        await message.reply(PRIVACY_USAGE_TEXT)
        return
    request = privacy_service.parse_command_args(_command_args(message))
    if request is None:
        await message.reply(PRIVACY_USAGE_TEXT)
        return
    await execute_privacy_request(
        message,
        request,
        privacy_service=privacy_service,
        db=db,
        app_config=app_config,
        owner_id=owner_id,
    )


@router.message(Command("memory"))
async def handle_memory(
    message: Message,
    memory_service: MemoryService,
) -> None:
    if memory_service is None or not memory_service.enabled:
        await message.reply(MEMORY_DISABLED_TEXT)
        return
    await handle_memory_show(message, memory_service=memory_service)


@router.message(Command("remember"))
async def handle_remember(
    message: Message,
    memory_service: MemoryService,
) -> None:
    if memory_service is None or not memory_service.enabled:
        await message.reply(MEMORY_DISABLED_TEXT)
        return
    fact = _command_args(message)
    if not fact:
        await message.reply(MEMORY_REMEMBER_EMPTY_TEXT)
        return
    await handle_memory_remember(message, fact=fact, memory_service=memory_service)


@router.message(Command("health"))
async def handle_health(
    message: Message,
    health_service: HealthService,
    owner_id: int,
) -> None:
    if message.from_user is None or message.from_user.id != owner_id:
        await message.reply(HEALTH_DENIED_TEXT)
        return

    try:
        async with typing_indicator(message.bot, message.chat.id):
            snapshot = await health_service.snapshot()
    except Exception as exc:
        logger.exception("health_command_failed")
        await message.reply(fallback_message(exc))
        return

    await message.reply(snapshot.format_text())


@router.chat_member()
async def handle_chat_member(
    update: ChatMemberUpdated,
    access_service: AccessService,
) -> None:
    # Кэш присутствия владельца сбрасываем при его входе/выходе/смене роли.
    if update.new_chat_member.user.id == access_service.owner_id:
        access_service.invalidate(update.chat.id)
        logger.info(
            "owner_membership_changed",
            extra={
                "chat_id": update.chat.id,
                "status": update.new_chat_member.status,
            },
        )
