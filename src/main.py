from __future__ import annotations

import asyncio
import contextlib
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.types import BotCommand
from pydantic import ValidationError

from src.config import AppConfig, EnvSettings, ensure_runtime_dirs, load_config
from src.handlers import callback as callback_handlers
from src.handlers import commands as command_handlers
from src.handlers import message as message_handlers
from src.middlewares.access import AccessMiddleware
from src.middlewares.context import ContextMiddleware
from src.middlewares.ratelimit import RateLimitMiddleware
from src.services.access import AccessService
from src.services.asr import ASRService
from src.services.context import ContextService
from src.services.database import Database
from src.services.digest import DigestService
from src.services.health import HealthService, start_health_server
from src.services.intent import IntentRouter
from src.services.llm import LLMService
from src.services.media import MediaService
from src.services.memes import MemeService
from src.services.memory import MemoryService
from src.services.music import MusicService
from src.services.privacy import PrivacyService
from src.services.ratelimit import RateLimiter
from src.services.reactions import ReactionService
from src.services.summaries import BotSummaryService
from src.services.video_summary import VideoSummaryService
from src.services.vision import VisionService
from src.services.web import WebService
from src.utils.errors import ConfigError
from src.utils.logging import configure_logging
from src.utils.telegram import BotIdentity

logger = logging.getLogger(__name__)


async def _purge_loop(database: Database) -> None:
    while True:
        await asyncio.sleep(600)
        try:
            removed = await database.purge_expired_details(older_than_seconds=3600)
            if removed:
                logger.info("expired_details_purged", extra={"removed": removed})
        except Exception:
            logger.exception("expired_details_purge_failed")


async def _message_cleanup_loop(database: Database, app_config: AppConfig) -> None:
    interval = app_config.context.cleanup_interval_minutes * 60
    while True:
        await asyncio.sleep(interval)
        try:
            removed = await database.cleanup_expired_messages(
                ttl_hours=app_config.context.ttl_hours,
                pinned_ttl_hours=app_config.context.pinned_ttl_hours,
            )
            if removed:
                logger.info("expired_messages_purged", extra={"removed": removed})
            if app_config.memory.enabled and app_config.memory.ttl_days > 0:
                removed_memory = await database.cleanup_expired_memory(
                    ttl_days=app_config.memory.ttl_days,
                )
                if removed_memory:
                    logger.info(
                        "expired_memory_purged",
                        extra={"removed": removed_memory},
                    )
        except Exception:
            logger.exception("expired_messages_purge_failed")


async def _deletion_loop(bot: Bot, database: Database) -> None:
    while True:
        try:
            due = await database.get_due_deletions()
            for item in due:
                try:
                    await bot.delete_message(
                        chat_id=item.chat_id,
                        message_id=item.message_id,
                    )
                    logger.info(
                        "scheduled_message_deleted",
                        extra={
                            "chat_id": item.chat_id,
                            "message_id": item.message_id,
                        },
                    )
                except TelegramBadRequest as exc:
                    logger.info(
                        "scheduled_message_delete_failed",
                        extra={
                            "chat_id": item.chat_id,
                            "message_id": item.message_id,
                            "reason": str(exc),
                        },
                    )
                except TelegramAPIError as exc:
                    # Временная ошибка сети/Telegram: оставляем задачу на повтор.
                    logger.warning(
                        "scheduled_message_delete_deferred",
                        extra={
                            "chat_id": item.chat_id,
                            "message_id": item.message_id,
                            "reason": str(exc),
                        },
                    )
                    continue
                except Exception:
                    logger.exception(
                        "scheduled_message_delete_unexpected_error",
                        extra={
                            "chat_id": item.chat_id,
                            "message_id": item.message_id,
                        },
                    )
                try:
                    await database.remove_scheduled_deletion(item.id)
                except Exception:
                    logger.exception("scheduled_deletion_cleanup_failed")
        except Exception:
            logger.exception("scheduled_deletion_loop_failed")
        await asyncio.sleep(5)


async def main() -> None:
    try:
        env = EnvSettings()
        app_config = load_config(env.config_path)
        ensure_runtime_dirs(app_config)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        print(f"Ошибка .env: {details}", file=sys.stderr)
        raise SystemExit(1) from exc
    except (ConfigError, OSError) as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    configure_logging(app_config.logging)
    if "history_messages" in app_config.llm.model_fields_set:
        logger.warning(
            "deprecated_config_key",
            extra={
                "key": "llm.history_messages",
                "replacement": "context.hot_max_messages",
            },
        )
    if "context_keep" in app_config.database.model_fields_set:
        logger.warning(
            "deprecated_config_key",
            extra={
                "key": "database.context_keep",
                "replacement": "context.buffer_size",
            },
        )
    logger.info(
        "startup",
        extra={
            "owner_id": env.owner_id,
            "config_path": str(env.config_path),
            "model": app_config.llm.model,
        },
    )

    database = Database(app_config.database.path)
    await database.connect()
    await database.repin_all_chats(app_config.context.pinned_last_n)
    removed = await database.cleanup_expired_messages(
        ttl_hours=app_config.context.ttl_hours,
        pinned_ttl_hours=app_config.context.pinned_ttl_hours,
    )
    await database.prune_all_chats(app_config.context.buffer_size)
    if removed:
        logger.info("startup_expired_messages_purged", extra={"removed": removed})

    media = MediaService(app_config.media)
    await media.cleanup_temp_dir()
    ytdlp_version = await media.version()
    if ytdlp_version == "недоступен":
        logger.warning("ytdlp_unavailable", extra={"path": app_config.media.ytdlp_path})
    else:
        logger.info("ytdlp_ready", extra={"version": ytdlp_version})

    llm = LLMService(app_config.llm, env.deepseek_api_key)
    asr = ASRService(
        app_config.video_summary,
        base_url=app_config.llm.base_url,
        api_key=env.deepseek_api_key,
    )
    video_summary = VideoSummaryService(
        app_config.video_summary,
        media,
        asr,
        llm,
    )
    vision = VisionService(
        app_config.vision,
        env.deepseek_api_key,
        app_config.llm.base_url,
    )
    web = WebService(app_config.web)
    music = MusicService(app_config.music, app_config.media)
    limiter = RateLimiter(
        limit=app_config.rate_limit.requests_per_minute,
        window_seconds=app_config.rate_limit.window_seconds,
    )
    summaries = BotSummaryService(database, llm, app_config.context)
    context = ContextService(
        database,
        app_config.llm,
        app_config.context,
        summaries,
    )
    memory = MemoryService(database, app_config.memory, llm)
    digest = DigestService(
        database,
        app_config.digest,
        app_config.context,
        llm,
        summaries,
        memory_service=memory,
    )
    privacy = PrivacyService(
        database,
        app_config.privacy,
        memory_service=memory,
        digest_service=digest,
    )
    intent_router = IntentRouter(llm, app_config.intent_router)
    reactions = ReactionService(app_config.reactions)
    memes = MemeService(app_config.memes, llm)

    session = AiohttpSession(timeout=max(60.0, app_config.media.timeout_seconds))
    bot = Bot(token=env.bot_token, session=session)
    try:
        me = await bot.get_me()
    except Exception:
        logger.exception("bot_get_me_failed")
        await bot.session.close()
        await database.close()
        await llm.close()
        await asr.close()
        await vision.close()
        raise

    identity = BotIdentity(
        id=me.id,
        username=me.username or "",
        first_name=me.first_name or "",
    )
    access = AccessService(
        bot=bot,
        owner_id=env.owner_id,
        cache_ttl_seconds=app_config.access.owner_check_ttl_seconds,
    )
    health = HealthService(
        llm=llm,
        media=media,
        temp_dir=app_config.media.temp_dir,
        ping_ttl_seconds=app_config.health.llm_ping_ttl_seconds,
    )

    dispatcher = Dispatcher()
    dispatcher.message.outer_middleware(AccessMiddleware(access, env.owner_id))
    dispatcher.message.outer_middleware(ContextMiddleware(context))
    dispatcher.message.outer_middleware(
        RateLimitMiddleware(
            limiter,
            identity,
            env.owner_id,
            app_config.rate_limit,
            llm_config=app_config.llm,
        )
    )
    dispatcher.callback_query.outer_middleware(AccessMiddleware(access, env.owner_id))

    dispatcher.include_router(command_handlers.router)
    dispatcher.include_router(callback_handlers.router)
    dispatcher.include_router(message_handlers.router)

    dispatcher.workflow_data.update(
        {
            "app_config": app_config,
            "owner_id": env.owner_id,
            "bot_identity": identity,
            "access_service": access,
            "context_service": context,
            "digest_service": digest,
            "intent_router": intent_router,
            "memory_service": memory,
            "privacy_service": privacy,
            "db": database,
            "llm_service": llm,
            "vision_service": vision,
            "media_service": media,
            "video_summary_service": video_summary,
            "web_service": web,
            "music_service": music,
            "reaction_service": reactions,
            "meme_service": memes,
            "rate_limiter": limiter,
            "health_service": health,
        }
    )

    try:
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="Начать"),
                BotCommand(command="help", description="Как пользоваться"),
                BotCommand(command="memory", description="Что бот помнит о тебе"),
                BotCommand(command="remember", description="Запомнить факт"),
                BotCommand(command="forget", description="Удалить сообщения из контекста"),
                BotCommand(command="health", description="Статус (владелец)"),
            ]
        )
    except TelegramAPIError:
        logger.warning("set_my_commands_failed", exc_info=True)

    runner = None
    purge_task: asyncio.Task[None] | None = None
    deletion_task: asyncio.Task[None] | None = None
    message_cleanup_task: asyncio.Task[None] | None = None
    try:
        runner = await start_health_server(
            health,
            host=app_config.health.host,
            port=app_config.health.port,
        )
        purge_task = asyncio.create_task(_purge_loop(database), name="purge-loop")
        deletion_task = asyncio.create_task(
            _deletion_loop(bot, database),
            name="deletion-loop",
        )
        message_cleanup_task = asyncio.create_task(
            _message_cleanup_loop(database, app_config),
            name="message-cleanup-loop",
        )

        logger.info(
            "bot_started",
            extra={"bot_id": identity.id, "username": identity.username},
        )

        await dispatcher.start_polling(
            bot,
            allowed_updates=["message", "callback_query", "chat_member"],
            close_bot_session=False,
        )
    finally:
        if purge_task is not None:
            purge_task.cancel()
            await asyncio.gather(purge_task, return_exceptions=True)
        if deletion_task is not None:
            deletion_task.cancel()
            await asyncio.gather(deletion_task, return_exceptions=True)
        if message_cleanup_task is not None:
            message_cleanup_task.cancel()
            await asyncio.gather(message_cleanup_task, return_exceptions=True)
        if runner is not None:
            with contextlib.suppress(Exception):
                await runner.cleanup()
        with contextlib.suppress(Exception):
            await llm.close()
        with contextlib.suppress(Exception):
            await asr.close()
        with contextlib.suppress(Exception):
            await vision.close()
        with contextlib.suppress(Exception):
            await web.close()
        with contextlib.suppress(Exception):
            await memory.close()
        with contextlib.suppress(Exception):
            await database.close()
        with contextlib.suppress(Exception):
            await bot.session.close()
        logger.info("stopped")


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except SystemExit:
        raise
    except Exception:
        logging.getLogger(__name__).exception("fatal_error")
        raise SystemExit(1)


if __name__ == "__main__":
    run()
