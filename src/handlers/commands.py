from __future__ import annotations

import logging

from aiogram import Router
from aiogram.filters import Command, CommandStart
from aiogram.types import ChatMemberUpdated, Message

from src.services.access import AccessService
from src.services.health import HealthService
from src.utils.errors import fallback_message
from src.utils.telegram import typing_indicator
from src.utils.texts import (
    HEALTH_DENIED_TEXT,
    HELP_TEXT,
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
