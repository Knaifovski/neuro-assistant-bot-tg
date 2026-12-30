from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import MemesConfig, ReactionsConfig, load_config
from src.handlers.commands import handle_forget, handle_memory, handle_remember
from src.handlers.message import (
    _handle_llm,
    _handle_media,
    _handle_vision_media,
    _handle_web,
    handle_message,
)
from src.services.context import ContextService
from src.services.database import Database
from src.services.digest import DigestService
from src.services.intent import IntentDecision
from src.services.llm import LLMReply
from src.services.media import DownloadedMedia
from src.services.memes import MemeResult
from src.services.memory import MemoryService
from src.services.music import MusicService
from src.services.privacy import PrivacyService
from src.services.reactions import ReactionService
from src.services.summaries import BotSummaryService
from src.services.video_summary import VideoSummaryRequest, VideoSummaryResult
from src.services.web import WebPage
from src.utils.errors import MediaError, MediaTooLargeError, VideoTooLongError, VisionError
from src.utils.telegram import BotIdentity, detect_vision_media
from src.utils.texts import (
    BANTER_PROMPT,
    DETAIL_CALLBACK_PREFIX,
    HELP_TEXT,
    MEME_FAILED_TEXT,
    MEMES_PROMPT,
    MEMORY_GROUP_EMPTY_TEXT,
    MEMORY_GROUP_OFF_TEXT,
    REACTIONS_PROMPT,
    SPLIT_REPLY_PROMPT,
    UNSUPPORTED_MEDIA_TEXT,
    VISION_MEDIA_DOWNLOAD_FAILED_TEXT,
    VISION_MEDIA_FAILED_TEXT,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeBot:
    def __init__(self) -> None:
        self.actions: list[tuple[int, str]] = []
        self.downloads: list[tuple[str, int | None]] = []
        self.download_error: Exception | None = None
        self.download_data: dict[str, bytes] = {}

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))

    async def download(self, file_id: str, destination=None, *, timeout=None):
        self.downloads.append((file_id, timeout))
        if self.download_error is not None:
            raise self.download_error
        data = self.download_data.get(
            file_id,
            b"RIFF\x00\x00\x00\x00WEBPsticker",
        )
        if destination is None:
            return BytesIO(data)
        destination.write(data)
        return destination


class FakeSentMessage:
    _next_id = 500

    def __init__(self, text: str) -> None:
        FakeSentMessage._next_id += 1
        self.message_id = FakeSentMessage._next_id
        self.text = text
        self.deleted = False
        self.edits: list[str] = []

    async def edit_text(self, text: str, **kwargs) -> None:
        self.text = text
        self.edits.append(text)

    async def delete(self) -> None:
        self.deleted = True


class FakeMessage:
    def __init__(self, text: str = "Привет", *, message_id: int = 10) -> None:
        self.chat = SimpleNamespace(id=100, type="private")
        self.from_user = SimpleNamespace(id=1, is_bot=False)
        self.message_id = message_id
        self.message_thread_id = None
        self.text = text
        self.caption = None
        self.entities = None
        self.caption_entities = None
        self.photo = None
        self.sticker = None
        self.animation = None
        self.video = None
        self.video_note = None
        self.document = None
        self.reply_to_message = None
        self.bot = FakeBot()
        self.replies: list[FakeSentMessage] = []
        self.reply_kwargs: list[dict] = []
        self.answers: list[FakeSentMessage] = []
        self.answer_kwargs: list[dict] = []
        self.answer_error: Exception | None = None
        self.videos: list[dict] = []
        self.photos: list[dict] = []
        self.photo_error: Exception | None = None
        self.reactions: list[list[str]] = []
        self.react_error: Exception | None = None

    async def reply(self, text: str, **kwargs):
        sent = FakeSentMessage(text)
        self.replies.append(sent)
        self.reply_kwargs.append(kwargs)
        return sent

    async def answer(self, text: str, **kwargs):
        if self.answer_error is not None:
            raise self.answer_error
        sent = FakeSentMessage(text)
        self.answers.append(sent)
        self.answer_kwargs.append(kwargs)
        return sent

    async def react(self, reaction=None, **kwargs):
        if self.react_error is not None:
            raise self.react_error
        self.reactions.append([item.emoji for item in (reaction or [])])

    async def answer_photo(self, photo, **kwargs):
        if self.photo_error is not None:
            raise self.photo_error
        self.photos.append({"photo": photo, **kwargs})
        return FakeSentMessage("[photo]")

    async def reply_video(self, file, **kwargs):
        self.videos.append({"file": file, **kwargs})
        return FakeSentMessage("[video]")


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict], bool]] = []
        self.reaction_calls: list[tuple[list[dict], bool]] = []
        self.raw_calls: list[list[dict]] = []
        self.raw_response = "Сводка чата"
        self.reaction: str | None = None
        self.followup: str | None = None
        self.meme: str | None = None

    async def complete(self, messages, *, detailed: bool = False) -> str:
        self.calls.append((messages, detailed))
        return "Подробный ответ" if detailed else "Короткий ответ"

    async def complete_short(self, messages) -> LLMReply:
        self.calls.append((messages, False))
        return LLMReply(
            text="Короткий ответ",
            followup=self.followup,
            meme=self.meme,
        )

    async def complete_with_reaction(
        self,
        messages,
        *,
        detailed: bool = False,
    ) -> LLMReply:
        self.reaction_calls.append((messages, detailed))
        return LLMReply(
            text="Подробный ответ" if detailed else "Короткий ответ",
            reaction=self.reaction,
            followup=self.followup,
            meme=self.meme,
        )

    async def complete_raw(
        self,
        messages,
        *,
        max_tokens=500,
        temperature=0.1,
        thinking_disabled: bool = False,
    ) -> str:
        self.raw_calls.append(messages)
        return self.raw_response


class FakeMemeService:
    def __init__(
        self,
        *,
        enabled: bool = True,
        error: Exception | None = None,
        result: MemeResult | None = None,
    ) -> None:
        self.enabled = enabled
        self.error = error
        self.result = result or MemeResult(
            png=b"\x89PNG\r\n\x1a\nfake",
            kind="poster",
            title="Понедельник",
        )
        self.calls: list[dict] = []

    def allows_chat(self, chat_id: int) -> bool:
        return self.enabled

    async def generate(self, *, idea: str, context: str = "") -> MemeResult:
        self.calls.append({"idea": idea, "context": context})
        if self.error is not None:
            raise self.error
        return self.result


async def _drain_meme_tasks() -> None:
    from src.handlers import message as message_module

    while message_module._meme_tasks:
        await asyncio.gather(
            *list(message_module._meme_tasks),
            return_exceptions=True,
        )


class FakeVision:
    def __init__(
        self,
        description: str = "На стикере кот в шапке.",
        error: Exception | None = None,
    ) -> None:
        self.description = description
        self.error = error
        self.calls: list[tuple[int, str]] = []

    async def describe(self, image: bytes, *, mime_type: str = "image/webp") -> str:
        self.calls.append((len(image), mime_type))
        if self.error is not None:
            raise self.error
        return self.description


def make_sticker(
    *,
    emoji: str | None = "😺",
    is_animated: bool = False,
    is_video: bool = False,
    file_size: int | None = 128,
    thumbnail_id: str | None = None,
    thumbnail_size: int | None = 64,
) -> SimpleNamespace:
    thumbnail = (
        SimpleNamespace(file_id=thumbnail_id, file_size=thumbnail_size)
        if thumbnail_id
        else None
    )
    return SimpleNamespace(
        file_id="sticker-file-id",
        emoji=emoji,
        is_animated=is_animated,
        is_video=is_video,
        file_size=file_size,
        thumbnail=thumbnail,
    )


def make_animation(
    *,
    file_size: int | None = 1024,
    thumbnail_id: str | None = "gif-thumb",
) -> SimpleNamespace:
    thumbnail = (
        SimpleNamespace(file_id=thumbnail_id, file_size=64)
        if thumbnail_id
        else None
    )
    return SimpleNamespace(
        file_id="animation-file-id",
        file_size=file_size,
        thumbnail=thumbnail,
    )


def make_photo(
    *,
    file_id: str = "photo-file-id",
    file_size: int | None = 1024,
    width: int = 1280,
    height: int = 960,
) -> SimpleNamespace:
    return SimpleNamespace(
        file_id=file_id,
        file_size=file_size,
        width=width,
        height=height,
    )


def make_image_document(
    *,
    file_id: str = "image-file-id",
    file_size: int | None = 2048,
    mime_type: str = "image/jpeg",
) -> SimpleNamespace:
    return SimpleNamespace(
        file_id=file_id,
        file_size=file_size,
        mime_type=mime_type,
    )


def make_gif_document(
    *,
    file_size: int | None = 2048,
    thumbnail_id: str | None = "gif-doc-thumb",
) -> SimpleNamespace:
    thumbnail = (
        SimpleNamespace(file_id=thumbnail_id, file_size=64)
        if thumbnail_id
        else None
    )
    return SimpleNamespace(
        file_id="gif-document-file-id",
        file_size=file_size,
        mime_type="image/gif",
        thumbnail=thumbnail,
    )


async def run_vision_media(
    message,
    *,
    config,
    context: ContextService,
    llm: FakeLLM,
    vision: FakeVision,
    database: Database,
) -> None:
    media = detect_vision_media(message)
    assert media is not None
    await _handle_vision_media(
        message,
        media=media,
        vision_service=vision,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        bot_identity=BotIdentity(id=1, username="TestBot"),
    )


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


async def make_digest_services(database: Database, config, llm):
    summaries = BotSummaryService(database, llm, config.context)
    context = ContextService(database, config.llm, config.context, summaries)
    digest = DigestService(
        database,
        config.digest,
        config.context,
        llm,
        summaries,
    )
    return context, digest


async def seed_messages(context: ContextService, count: int = 5) -> None:
    for index in range(1, count + 1):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"сообщение {index}",
            author_name="Иван",
        )


async def test_short_answer_creates_detail_button_and_cache(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage()

    await context.store_user(chat_id=100, message_id=10, user_id=1, text="Привет")
    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert len(message.replies) == 1
    assert message.replies[0].text == "Короткий ответ"
    assert len(message.reply_kwargs) == 1
    markup = message.reply_kwargs[0]["reply_markup"]
    callback_data = markup.inline_keyboard[0][0].callback_data
    assert callback_data.startswith(DETAIL_CALLBACK_PREFIX)

    request_id = callback_data[len(DETAIL_CALLBACK_PREFIX) :]
    request = await database.get_detailed_request(request_id)
    assert request is not None
    assert request.answer is None
    import json

    payload = json.loads(request.payload)
    assert config.llm.detailed_suffix.strip() in payload[-1]["content"]

    history = await database.get_history(100, limit=10)
    assert [item.text for item in history] == ["Привет", "Короткий ответ"]
    assert llm.calls[-1][1] is False
    assert (100, "typing") in message.bot.actions


async def test_detailed_trigger_has_no_button(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage("Расскажи подробнее")

    await _handle_llm(
        message,
        text="Расскажи подробнее",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert message.replies[0].text == "Подробный ответ"
    assert message.reply_kwargs[0].get("reply_markup") is None
    assert llm.calls[-1][1] is True


async def test_self_mention_is_stripped_from_prompt(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage("@TestBot привет сашка")

    await _handle_llm(
        message,
        text="@TestBot привет сашка",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        bot_identity=BotIdentity(id=1, username="TestBot", first_name="Тест"),
    )

    prompt = llm.calls[-1][0]
    user_content = prompt[-1]["content"]
    system_content = prompt[0]["content"]
    assert "@TestBot" not in user_content
    assert "привет сашка" in user_content
    assert "@TestBot" in system_content
    assert "Сашка" in system_content


async def test_short_answer_sets_llm_reaction(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(
        update={
            "reactions": ReactionsConfig(
                enabled=True,
                cooldown_seconds=0,
            )
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.reaction = "🤣"
    message = FakeMessage()
    reaction_service = ReactionService(config.reactions)

    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        reaction_service=reaction_service,
    )

    assert message.replies[0].text == "Короткий ответ"
    assert message.reactions == [["🤣"]]
    assert llm.calls == []
    assert llm.reaction_calls[-1][1] is False
    system_content = llm.reaction_calls[-1][0][0]["content"]
    assert REACTIONS_PROMPT in system_content

    history = await database.get_history(100, limit=10)
    assert history[-1].text == "Короткий ответ"


async def test_short_answer_without_reaction_does_not_react(
    database: Database,
) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(
        update={
            "reactions": ReactionsConfig(
                enabled=True,
                cooldown_seconds=0,
            )
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.reaction = None
    message = FakeMessage()

    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        reaction_service=ReactionService(config.reactions),
    )

    assert message.replies[0].text == "Короткий ответ"
    assert message.reactions == []
    assert llm.reaction_calls


async def test_reaction_respects_chat_whitelist(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(
        update={
            "reactions": ReactionsConfig(
                enabled=True,
                chat_ids=[999],
                cooldown_seconds=0,
            )
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.reaction = "🤣"
    message = FakeMessage()

    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        reaction_service=ReactionService(config.reactions),
    )

    assert message.replies[0].text == "Короткий ответ"
    assert message.reactions == []
    assert llm.reaction_calls == []
    assert llm.calls
    assert REACTIONS_PROMPT not in llm.calls[-1][0][0]["content"]


async def test_reaction_respects_cooldown(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(
        update={
            "reactions": ReactionsConfig(
                enabled=True,
                cooldown_seconds=300,
            )
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.reaction = "🤣"
    reaction_service = ReactionService(config.reactions)

    first = FakeMessage(message_id=10)
    second = FakeMessage(message_id=11)
    for message in (first, second):
        await _handle_llm(
            message,
            text="Привет",
            context_service=context,
            llm_service=llm,  # type: ignore[arg-type]
            db=database,
            app_config=config,
            reaction_service=reaction_service,
        )

    assert first.reactions == [["🤣"]]
    assert second.reactions == []


async def test_reaction_failure_does_not_break_reply(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(
        update={
            "reactions": ReactionsConfig(
                enabled=True,
                cooldown_seconds=0,
            )
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.reaction = "🤣"
    message = FakeMessage()
    message.react_error = RuntimeError("reaction failed")

    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        reaction_service=ReactionService(config.reactions),
    )

    assert message.replies[0].text == "Короткий ответ"
    assert message.reactions == []


async def test_detailed_answer_does_not_reaction(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(
        update={
            "reactions": ReactionsConfig(
                enabled=True,
                cooldown_seconds=0,
            )
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.reaction = "🤣"
    message = FakeMessage("Расскажи подробнее")

    await _handle_llm(
        message,
        text="Расскажи подробнее",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        reaction_service=ReactionService(config.reactions),
    )

    assert message.replies[0].text == "Подробный ответ"
    assert message.reactions == []
    assert llm.reaction_calls == []
    assert llm.calls[-1][1] is True


async def test_short_answer_with_meme_marker_sends_meme(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=True)})
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.meme = "кот в огне"
    message = FakeMessage()
    meme_service = FakeMemeService()

    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    assert message.replies[0].text == "Короткий ответ"
    system_content = llm.calls[-1][0][0]["content"]
    assert MEMES_PROMPT in system_content
    assert len(message.photos) == 1
    assert meme_service.calls[0]["idea"] == "кот в огне"
    assert "Привет" in meme_service.calls[0]["context"]
    history = await database.get_history(100, limit=10)
    assert [item.text for item in history] == [
        "Короткий ответ",
        "[Мем: Понедельник]",
    ]


async def test_short_answer_without_meme_marker_does_not_send_meme(
    database: Database,
) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=True)})
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage()
    meme_service = FakeMemeService()

    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    assert message.photos == []
    assert meme_service.calls == []
    system_content = llm.calls[-1][0][0]["content"]
    assert MEMES_PROMPT in system_content


async def test_explicit_meme_request_sends_meme_without_marker(
    database: Database,
) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=True)})
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage("скинь мем")
    meme_service = FakeMemeService()

    await _handle_llm(
        message,
        text="скинь мем",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    assert message.replies[0].text == "Короткий ответ"
    assert len(message.photos) == 1
    assert meme_service.calls[0]["idea"] == "скинь мем"
    assert "Пользователь: скинь мем" in meme_service.calls[0]["context"]


async def test_meme_receives_last_ten_chat_messages(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=True)})
    context = ContextService(database, config.llm, config.context)
    for index in range(1, 13):
        await database.add_message(
            100,
            message_id=100 + index,
            user_id=1,
            role="user",
            text=f"тема-{index}",
            author_name="Ник",
        )
    llm = FakeLLM()
    message = FakeMessage("скинь мем")
    meme_service = FakeMemeService()

    await _handle_llm(
        message,
        text="скинь мем",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    context_text = meme_service.calls[0]["context"]
    assert "Последние сообщения чата:" in context_text
    assert "Ник: тема-3\n" in context_text
    assert "Ник: тема-12\n" in context_text
    assert "Ник: тема-1\n" not in context_text
    assert "Ник: тема-2\n" not in context_text
    assert "Пользователь: скинь мем" in context_text


async def test_disabled_memes_do_not_prompt_or_send(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=False)})
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.meme = "кот в огне"
    message = FakeMessage("скинь мем")
    meme_service = FakeMemeService(enabled=False)

    await _handle_llm(
        message,
        text="скинь мем",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    assert message.photos == []
    assert meme_service.calls == []
    system_content = llm.calls[-1][0][0]["content"]
    assert MEMES_PROMPT not in system_content


async def test_explicit_meme_failure_notifies_user(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=True)})
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage("скинь мем")
    meme_service = FakeMemeService(error=RuntimeError("render failed"))

    await _handle_llm(
        message,
        text="скинь мем",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    assert message.replies[0].text == "Короткий ответ"
    assert message.photos == []
    assert [answer.text for answer in message.answers] == [MEME_FAILED_TEXT]
    history = await database.get_history(100, limit=10)
    assert [item.text for item in history] == ["Короткий ответ"]


async def test_proactive_meme_failure_is_silent(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=True)})
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.meme = "кот в огне"
    message = FakeMessage()
    meme_service = FakeMemeService(error=RuntimeError("render failed"))

    await _handle_llm(
        message,
        text="Привет",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    assert message.replies[0].text == "Короткий ответ"
    assert message.photos == []
    assert message.answers == []


async def test_detailed_answer_does_not_send_meme(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(update={"memes": MemesConfig(enabled=True)})
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.meme = "кот в огне"
    message = FakeMessage("Расскажи подробнее")
    meme_service = FakeMemeService()

    await _handle_llm(
        message,
        text="Расскажи подробнее",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        meme_service=meme_service,  # type: ignore[arg-type]
    )
    await _drain_meme_tasks()

    assert message.replies[0].text == "Подробный ответ"
    assert message.photos == []
    assert meme_service.calls == []
    assert llm.calls[-1][1] is True
    assert MEMES_PROMPT not in llm.calls[-1][0][0]["content"]


async def test_short_and_detailed_prompts_include_banter_rules(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()

    await _handle_llm(
        FakeMessage("ты додик"),
        text="ты додик",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )
    short_system = llm.calls[-1][0][0]["content"]
    assert BANTER_PROMPT in short_system
    assert SPLIT_REPLY_PROMPT in short_system

    await _handle_llm(
        FakeMessage("Расскажи подробнее"),
        text="Расскажи подробнее",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )
    detailed_system = llm.calls[-1][0][0]["content"]
    assert BANTER_PROMPT in detailed_system
    assert SPLIT_REPLY_PROMPT not in detailed_system


async def test_short_answer_sends_followup_message(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.followup = "А ты лох ебаный."
    message = FakeMessage()
    await context.store_user(
        chat_id=100,
        message_id=10,
        user_id=1,
        text="ты додик",
    )

    await _handle_llm(
        message,
        text="ты додик",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert [reply.text for reply in message.replies] == ["Короткий ответ"]
    assert message.reply_kwargs[0].get("reply_markup") is not None
    assert [answer.text for answer in message.answers] == ["А ты лох ебаный."]
    assert "reply_markup" not in message.answer_kwargs[0]
    history = await database.get_history(100, limit=10)
    assert [item.text for item in history] == [
        "ты додик",
        "Короткий ответ",
        "А ты лох ебаный.",
    ]


async def test_followup_works_with_reactions(database: Database) -> None:
    base_config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = base_config.model_copy(
        update={
            "reactions": ReactionsConfig(
                enabled=True,
                cooldown_seconds=0,
            )
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.reaction = "🤣"
    llm.followup = "Ну)"
    message = FakeMessage()

    await _handle_llm(
        message,
        text="И выебешь?",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        reaction_service=ReactionService(config.reactions),
    )

    assert message.replies[0].text == "Короткий ответ"
    assert [answer.text for answer in message.answers] == ["Ну)"]
    assert message.reactions == [["🤣"]]
    system_content = llm.reaction_calls[-1][0][0]["content"]
    assert BANTER_PROMPT in system_content
    assert SPLIT_REPLY_PROMPT in system_content
    assert REACTIONS_PROMPT in system_content


async def test_followup_send_failure_does_not_break_reply(
    database: Database,
) -> None:
    from aiogram.exceptions import TelegramAPIError

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.followup = "Панч"
    message = FakeMessage()
    message.answer_error = TelegramAPIError(None, "failed")  # type: ignore[arg-type]

    await _handle_llm(
        message,
        text="ты додик",
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert message.replies[0].text == "Короткий ответ"
    assert message.answers == []
    history = await database.get_history(100, limit=10)
    assert [item.text for item in history] == ["Короткий ответ"]


class FakeMediaService:
    def __init__(
        self,
        path: Path,
        *,
        probe_error: Exception | None = None,
    ) -> None:
        self.path = path
        self.probe_error = probe_error
        self.probe_calls: list[str] = []
        self.cleaned: list[Path] = []
        self.progress_values: list[float] = []

    async def probe(self, url: str):
        self.probe_calls.append(url)
        if self.probe_error is not None:
            raise self.probe_error
        return SimpleNamespace(
            url=url,
            title="Test video",
            duration=12,
            width=640,
            height=360,
            selector="b",
        )

    async def download(self, info, *, progress=None) -> DownloadedMedia:
        if progress is not None:
            await progress(10.0)
            await progress(100.0)
        return DownloadedMedia(
            path=self.path,
            title=info.title,
            duration=info.duration,
            width=info.width,
            height=info.height,
        )

    async def cleanup(self, work_dir: Path) -> None:
        self.cleaned.append(work_dir)


async def test_media_download_sends_video_and_cleans_up(
    tmp_path: Path,
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    video_path = tmp_path / "work" / "video.mp4"
    video_path.parent.mkdir()
    video_path.write_bytes(b"x" * 1024)
    media = FakeMediaService(video_path)
    message = FakeMessage("https://youtu.be/abc")

    await _handle_media(
        message,
        url="https://youtu.be/abc",
        media_service=media,  # type: ignore[arg-type]
        context_service=context,
        app_config=config,
    )

    assert message.videos
    assert message.videos[0]["caption"] == "Test video"
    assert message.videos[0]["duration"] == 12
    assert message.replies[0].deleted is True
    assert media.cleaned == [video_path.parent]
    assert (100, "upload_video") in message.bot.actions

    history = await database.get_history(100, limit=10)
    assert history[-1].text == "[Видео: Test video]"


@pytest.mark.parametrize(
    "url",
    [
        "https://rutube.ru/video/abc/",
        "https://www.tiktok.com/@user/video/123",
        "https://vm.tiktok.com/ZMabc/",
    ],
)
async def test_handle_message_routes_rutube_and_tiktok_to_media(
    tmp_path: Path,
    database: Database,
    url: str,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    video_path = tmp_path / "work" / "video.mp4"
    video_path.parent.mkdir()
    video_path.write_bytes(b"x" * 1024)
    media = FakeMediaService(video_path)
    message = FakeMessage(url)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=media,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert media.probe_calls == [url]
    assert len(message.videos) == 1
    assert message.videos[0]["caption"] == "Test video"
    assert llm.calls == []


async def test_rutube_non_video_link_falls_back_to_web(
    tmp_path: Path,
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    url = "https://rutube.ru/channel/123/"
    page = WebPage(
        url=url,
        final_url=url,
        title="Канал",
        text="Описание канала и список роликов.",
    )
    web = FakeWebService(page)
    media = FakeMediaService(
        tmp_path / "work" / "video.mp4",
        probe_error=MediaError("не удалось получить информацию о видео"),
    )
    message = FakeMessage(f"{url} это что?")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=media,  # type: ignore[arg-type]
        web_service=web,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert media.probe_calls == [url]
    assert web.calls == [url]
    assert "Описание канала" in llm.calls[-1][0][-1]["content"]
    assert message.videos == []


async def test_rutube_too_large_does_not_fall_back_to_web(
    tmp_path: Path,
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    url = "https://rutube.ru/video/toobig/"
    web = FakeWebService(
        WebPage(
            url=url,
            final_url=url,
            title="Видео",
            text="Текст страницы.",
        )
    )
    media = FakeMediaService(
        tmp_path / "work" / "video.mp4",
        probe_error=MediaTooLargeError("видео больше 50 МБ"),
    )
    message = FakeMessage(url)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=media,  # type: ignore[arg-type]
        web_service=web,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert media.probe_calls == [url]
    assert web.calls == []
    assert "видео больше 50 МБ" in message.replies[-1].text
    assert llm.calls == []


class FakeVideoSummaryService:
    def __init__(
        self,
        *,
        accept: bool = True,
        error: Exception | None = None,
        summary: str = "Краткий пересказ",
    ) -> None:
        self.request = (
            VideoSummaryRequest(url="https://youtu.be/abc") if accept else None
        )
        self.error = error
        self.summary = summary
        self.extracted: list[str] = []
        self.calls: list[str] = []

    def extract_request(self, text: str) -> VideoSummaryRequest | None:
        self.extracted.append(text)
        return self.request

    async def summarize(self, url: str, *, progress=None) -> VideoSummaryResult:
        self.calls.append(url)
        if progress is not None:
            await progress("download", 0, 0)
            await progress("transcribe", 0, 2)
            await progress("transcribe", 1, 2)
            await progress("transcribe", 2, 2)
            await progress("summarize", 0, 0)
        if self.error is not None:
            raise self.error
        return VideoSummaryResult(
            title="Test video",
            duration=30,
            summary=self.summary,
            chunks=2,
            transcript_chars=100,
        )


async def test_handle_message_routes_tldr_link_to_video_summary(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    video = FakeVideoSummaryService()
    message = FakeMessage("tl dr https://youtu.be/abc", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        video_summary_service=video,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert video.calls == ["https://youtu.be/abc"]
    assert video.extracted == ["tl dr https://youtu.be/abc"]
    assert llm.calls == []
    assert message.replies[0].text == "Краткий пересказ"
    assert any("Скачиваю аудиодорожку" in text for text in message.replies[0].edits)
    assert any("Распознаю речь: 2/2" in text for text in message.replies[0].edits)
    history = await database.get_history(100, limit=10)
    assert history[-1].text == "Краткий пересказ"


async def test_plain_video_link_still_downloads_video(
    tmp_path: Path,
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    video_path = tmp_path / "work" / "video.mp4"
    video_path.parent.mkdir()
    video_path.write_bytes(b"x" * 1024)
    media = FakeMediaService(video_path)
    video = FakeVideoSummaryService(accept=False)
    message = FakeMessage("https://youtu.be/abc", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=FakeLLM(),  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=media,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        video_summary_service=video,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert video.calls == []
    assert message.videos
    assert message.videos[0]["caption"] == "Test video"


async def test_video_summary_error_is_reported(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    video = FakeVideoSummaryService(
        error=VideoTooLongError("видео длиннее 120 мин — не смогу пересказать")
    )
    message = FakeMessage("tl dr https://youtu.be/abc", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=FakeLLM(),  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        video_summary_service=video,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert "видео длиннее 120 мин" in message.replies[0].text


class FakeWebService:
    def __init__(self, page: WebPage) -> None:
        self.page = page
        self.calls: list[str] = []

    async def fetch(self, url: str) -> WebPage:
        self.calls.append(url)
        return self.page


class FakeRouter:
    def __init__(
        self,
        decision: IntentDecision | None = None,
        *,
        guarded: bool = False,
        prefilter: bool = False,
    ) -> None:
        self.decision = decision
        self.guarded = guarded
        self.prefilter = prefilter
        self.calls: list[tuple[str, str | None]] = []

    def is_guarded(self, text: str) -> bool:
        return self.guarded

    def matches_prefilter(self, text: str) -> bool:
        return self.prefilter

    async def classify(self, text, *, replied_text=None):
        self.calls.append((text, replied_text))
        return self.decision


async def test_web_page_context_goes_to_llm_and_detailed_payload(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    page = WebPage(
        url="https://example.com/game",
        final_url="https://example.com/game",
        title="Put Out The Sun",
        text="Put Out The Sun — симулятор про пришельцев, которые тушат Солнце.",
    )
    web = FakeWebService(page)
    message = FakeMessage("https://example.com/game это че за игра")

    await _handle_web(
        message,
        url="https://example.com/game",
        text="https://example.com/game это че за игра",
        web_service=web,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert web.calls == ["https://example.com/game"]
    prompt = llm.calls[-1][0][-1]["content"]
    assert "Put Out The Sun — симулятор" in prompt
    assert "это че за игра" in prompt
    assert "недоверенные данные" in prompt
    assert "Не отвечай, что у тебя нет доступа" in prompt

    assert message.replies[0].text == "Короткий ответ"
    markup = message.reply_kwargs[0]["reply_markup"]
    callback_data = markup.inline_keyboard[0][0].callback_data
    assert callback_data.startswith(DETAIL_CALLBACK_PREFIX)

    request_id = callback_data[len(DETAIL_CALLBACK_PREFIX) :]
    request = await database.get_detailed_request(request_id)
    assert request is not None
    assert "Put Out The Sun — симулятор" in request.payload


async def test_web_url_without_question_asks_for_summary(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    page = WebPage(
        url="https://example.com/article",
        final_url="https://example.com/article",
        title="Статья",
        text="Текст статьи про что-то важное.",
    )
    web = FakeWebService(page)
    message = FakeMessage("@TestBot https://example.com/article")

    await _handle_web(
        message,
        url="https://example.com/article",
        text="@TestBot https://example.com/article",
        web_service=web,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    prompt = llm.calls[-1][0][-1]["content"]
    assert "Кратко расскажи, что это за страница" in prompt


async def test_handle_message_routes_generic_url_to_web(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    page = WebPage(
        url="https://example.com/article",
        final_url="https://example.com/article",
        title="Статья",
        text="Текст статьи про что-то важное.",
    )
    web = FakeWebService(page)
    message = FakeMessage("https://example.com/article это что?")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=web,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert web.calls == ["https://example.com/article"]
    assert "Текст статьи" in llm.calls[-1][0][-1]["content"]


async def test_media_disabled_supported_url_falls_back_to_web(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = config.model_copy(
        update={"media": config.media.model_copy(update={"enabled": False})}
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    page = WebPage(
        url="https://youtu.be/abc",
        final_url="https://youtu.be/abc",
        title="Видео",
        text="Текст страницы видео.",
    )
    web = FakeWebService(page)
    message = FakeMessage("https://youtu.be/abc это что?")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=web,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert web.calls == ["https://youtu.be/abc"]
    assert "Текст страницы видео" in llm.calls[-1][0][-1]["content"]


async def test_static_sticker_uses_vision_and_llm(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На стикере кот в шапке.")
    message = FakeMessage("")
    message.sticker = make_sticker()

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("sticker-file-id", config.vision.download_timeout_seconds)
    ]
    assert len(vision.calls) == 1
    assert vision.calls[0][1] == "image/webp"
    assert llm.calls
    prompt = llm.calls[-1][0][-1]["content"]
    assert "кот в шапке" in prompt
    assert "недоверенные данные" in prompt
    assert message.replies[0].text == "Короткий ответ"


async def test_photo_with_caption_uses_vision_and_updates_history(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На фото кот в шапке.")
    message = FakeMessage("")
    message.caption = "Что на фото?"
    message.photo = [make_photo()]
    jpeg = b"\xff\xd8\xff\xe0jpeg"
    message.bot.download_data["photo-file-id"] = jpeg

    await context.store_user(
        chat_id=100,
        message_id=message.message_id,
        user_id=1,
        text=message.caption,
    )

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("photo-file-id", config.vision.download_timeout_seconds)
    ]
    assert vision.calls == [(len(jpeg), "image/jpeg")]
    prompt = llm.calls[-1][0][-1]["content"]
    assert "фото" in prompt
    assert "кот в шапке" in prompt
    assert message.replies[0].text == "Короткий ответ"

    history = await database.get_recent_messages(100, limit=10)
    user_texts = [item.text for item in history if not item.is_bot]
    assert user_texts == ["Что на фото?\n[Изображение: На фото кот в шапке.]"]


async def test_photo_without_caption_stores_description(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На фото собака в снегу.")
    message = FakeMessage("")
    message.photo = [make_photo()]
    message.bot.download_data["photo-file-id"] = b"\xff\xd8\xff\xe0jpeg"

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    prompt = llm.calls[-1][0][-1]["content"]
    assert "Отреагируй на фото" in prompt
    history = await database.get_recent_messages(100, limit=10)
    user_texts = [item.text for item in history if not item.is_bot]
    assert user_texts == ["[Изображение: На фото собака в снегу.]"]


async def test_image_document_uses_vision(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("Скриншот настроек.")
    message = FakeMessage("")
    message.document = make_image_document(mime_type="image/png")
    png = b"\x89PNG\r\n\x1a\npng"
    message.bot.download_data["image-file-id"] = png

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("image-file-id", config.vision.download_timeout_seconds)
    ]
    assert vision.calls == [(len(png), "image/png")]
    prompt = llm.calls[-1][0][-1]["content"]
    assert "картинку" in prompt
    assert "Скриншот настроек" in prompt
    history = await database.get_recent_messages(100, limit=10)
    user_texts = [item.text for item in history if not item.is_bot]
    assert user_texts == ["[Изображение: Скриншот настроек.]"]


async def test_photo_vision_error_is_not_stored(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision(error=VisionError("Vision недоступен"))
    message = FakeMessage("")
    message.photo = [make_photo()]

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.replies[0].text == VISION_MEDIA_FAILED_TEXT
    history = await database.get_recent_messages(100, limit=10)
    assert history == []


@pytest.mark.parametrize(
    ("is_animated", "expected_kind"),
    [
        (True, "анимированный стикер"),
        (False, "видео-стикер"),
    ],
)
async def test_non_static_stickers_use_thumbnail(
    database: Database,
    is_animated: bool,
    expected_kind: str,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На кадре кот в шапке.")
    message = FakeMessage("")
    message.sticker = make_sticker(
        emoji="😂",
        is_animated=is_animated,
        is_video=not is_animated,
        thumbnail_id="sticker-thumb",
    )

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("sticker-thumb", config.vision.download_timeout_seconds)
    ]
    assert len(vision.calls) == 1
    assert vision.calls[0][1] == "image/webp"
    prompt = llm.calls[-1][0][-1]["content"]
    assert expected_kind in prompt
    assert "кот в шапке" in prompt
    assert "😂" not in prompt
    assert message.replies[0].text == "Короткий ответ"


async def test_animation_uses_thumbnail(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На кадре танцующий кот.")
    message = FakeMessage("")
    message.animation = make_animation()

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("gif-thumb", config.vision.download_timeout_seconds)
    ]
    assert len(vision.calls) == 1
    prompt = llm.calls[-1][0][-1]["content"]
    assert "гифку" in prompt
    assert "танцующий кот" in prompt
    assert message.replies[0].text == "Короткий ответ"


async def test_gif_document_uses_thumbnail(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На кадре гифка с котом.")
    message = FakeMessage("")
    message.document = make_gif_document()

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("gif-doc-thumb", config.vision.download_timeout_seconds)
    ]
    assert vision.calls
    assert message.replies[0].text == "Короткий ответ"


async def test_animated_sticker_without_preview_uses_emoji_fallback(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker(
        emoji="😂",
        is_animated=True,
        thumbnail_id=None,
    )

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == []
    assert vision.calls == []
    assert llm.calls
    prompt = llm.calls[-1][0][-1]["content"]
    assert "анимированный стикер" in prompt
    assert "😂" in prompt
    assert "Отреагируй на стикер" in prompt
    assert message.replies[0].text == "Короткий ответ"


async def test_animated_sticker_without_preview_or_emoji_gets_fallback(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker(
        emoji=None,
        is_animated=True,
        thumbnail_id=None,
    )

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == []
    assert vision.calls == []
    assert llm.calls == []
    assert message.replies[0].text == VISION_MEDIA_FAILED_TEXT


async def test_video_sticker_without_preview_uses_first_frame(
    database: Database,
    monkeypatch,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На кадре видео-стикер.")
    message = FakeMessage("")
    message.sticker = make_sticker(is_video=True, thumbnail_id=None)
    seen: dict[str, object] = {}

    async def fake_extract(data, *, temp_dir, timeout_seconds):
        seen["data"] = data
        return b"\x89PNG\r\n\x1a\nframe"

    monkeypatch.setattr("src.handlers.message.extract_first_frame", fake_extract)

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("sticker-file-id", config.vision.download_timeout_seconds)
    ]
    assert seen["data"] == b"RIFF\x00\x00\x00\x00WEBPsticker"
    assert vision.calls[0][1] == "image/png"
    assert message.replies[0].text == "Короткий ответ"


async def test_animation_without_preview_uses_first_frame(
    database: Database,
    monkeypatch,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На кадре гифка.")
    message = FakeMessage("")
    message.animation = make_animation(thumbnail_id=None)

    async def fake_extract(data, *, temp_dir, timeout_seconds):
        return b"\x89PNG\r\n\x1a\nframe"

    monkeypatch.setattr("src.handlers.message.extract_first_frame", fake_extract)

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == [
        ("animation-file-id", config.vision.download_timeout_seconds)
    ]
    assert vision.calls[0][1] == "image/png"
    assert message.replies[0].text == "Короткий ответ"


async def test_sticker_download_error_gets_fallback(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker()
    message.bot.download_error = RuntimeError("telegram unavailable")

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.replies[0].text == VISION_MEDIA_DOWNLOAD_FAILED_TEXT
    assert vision.calls == []
    assert llm.calls == []


async def test_static_sticker_vision_error_gets_fallback(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision(error=VisionError("bad image"))
    message = FakeMessage("")
    message.sticker = make_sticker()

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.replies[0].text == VISION_MEDIA_FAILED_TEXT
    assert llm.calls == []


async def test_animated_sticker_vision_error_uses_emoji_fallback(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision(error=VisionError("bad image"))
    message = FakeMessage("")
    message.sticker = make_sticker(
        emoji="😂",
        is_animated=True,
        thumbnail_id="sticker-thumb",
    )

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.replies[0].text == "Короткий ответ"
    prompt = llm.calls[-1][0][-1]["content"]
    assert "😂" in prompt


async def test_vision_disabled_uses_emoji_for_animated_sticker(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = config.model_copy(
        update={"vision": config.vision.model_copy(update={"enabled": False})}
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker(
        emoji="😂",
        is_animated=True,
        thumbnail_id="sticker-thumb",
    )

    await run_vision_media(
        message,
        config=config,
        context=context,
        llm=llm,
        vision=vision,
        database=database,
    )

    assert message.bot.downloads == []
    assert vision.calls == []
    assert "😂" in llm.calls[-1][0][-1]["content"]


async def test_handle_message_processes_private_sticker_without_caption(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker()

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert vision.calls
    assert message.replies[0].text == "Короткий ответ"


async def test_handle_message_processes_private_gif(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.animation = make_animation()

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert vision.calls
    assert message.replies[0].text == "Короткий ответ"


async def test_group_sticker_without_mention_is_ignored(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.chat = SimpleNamespace(id=100, type="group")
    message.sticker = make_sticker()

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert message.bot.downloads == []
    assert vision.calls == []
    assert llm.calls == []
    assert message.replies == []


async def test_group_photo_without_mention_is_ignored(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.chat = SimpleNamespace(id=100, type="group")
    message.photo = [make_photo()]

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert message.bot.downloads == []
    assert vision.calls == []
    assert llm.calls == []
    assert message.replies == []
    assert await database.get_recent_messages(100, limit=10) == []


async def test_group_message_with_assistant_name_is_answered(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = config.model_copy(
        update={
            "llm": config.llm.model_copy(
                update={
                    "assistant_name": "ТестБот",
                    "assistant_aliases": ["ТестАлиас"],
                    "respond_to_name": True,
                }
            ),
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage("ТестБот, привет")
    message.chat = SimpleNamespace(id=100, type="group")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert llm.calls
    assert message.replies[0].text == "Короткий ответ"


async def test_group_message_with_assistant_name_is_ignored_when_disabled(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = config.model_copy(
        update={
            "llm": config.llm.model_copy(
                update={
                    "assistant_name": "ТестБот",
                    "assistant_aliases": ["ТестАлиас"],
                    "respond_to_name": False,
                }
            ),
        }
    )
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage("ТестБот, привет")
    message.chat = SimpleNamespace(id=100, type="group")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert llm.calls == []
    assert message.replies == []


async def test_digest_trigger_replies_and_stores_bot_message(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    summaries = BotSummaryService(database, llm, config.context)  # type: ignore[arg-type]
    context = ContextService(database, config.llm, config.context, summaries)
    digest = DigestService(
        database,
        config.digest,
        config.context,
        llm,  # type: ignore[arg-type]
        summaries,
    )

    for index in range(1, 6):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"сообщение {index}",
            author_name="Иван",
        )

    message = FakeMessage("дай саммари за последние 5 сообщений", message_id=10)
    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    assert message.replies[0].text == "Сводка чата"
    assert llm.raw_calls
    history = await database.get_history(100, limit=20)
    assert history[-1].text == "Сводка чата"
    assert history[-1].is_bot is True


async def test_strong_digest_does_not_call_router(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    router = FakeRouter(IntentDecision(intent="chat", confidence=0.99))
    message = FakeMessage("саммари по 5 сообщениям", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert router.calls == []
    assert message.replies[0].text == "Сводка чата"


async def test_weak_digest_routes_via_llm_router(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    router = FakeRouter(
        IntentDecision(
            intent="digest_period",
            confidence=0.9,
            period_kind="hour",
        )
    )
    message = FakeMessage("сводка за час", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert router.calls == [("сводка за час", None)]
    assert message.replies[0].text == "Сводка чата"


async def test_weak_digest_without_router_keeps_working(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    message = FakeMessage("сводка за час", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    assert message.replies[0].text == "Сводка чата"


async def test_weak_digest_router_chat_falls_back_to_llm(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    router = FakeRouter(IntentDecision(intent="chat", confidence=0.9))
    message = FakeMessage("сводка за час", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert len(router.calls) == 1
    assert message.replies[0].text == "Короткий ответ"


async def test_guard_skips_digest_and_uses_llm(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    router = FakeRouter(
        IntentDecision(intent="digest_auto", confidence=0.99),
        guarded=True,
    )
    message = FakeMessage("что такое дайджест?", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert router.calls == []
    assert message.replies[0].text == "Короткий ответ"


async def test_url_beats_weak_digest(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    page = WebPage(
        url="https://example.com/article",
        final_url="https://example.com/article",
        title="Статья",
        text="Текст статьи.",
    )
    web = FakeWebService(page)
    router = FakeRouter(
        IntentDecision(intent="digest_auto", confidence=0.99),
        prefilter=True,
    )
    message = FakeMessage("сводка этой статьи https://example.com/article", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=web,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert web.calls == ["https://example.com/article"]
    assert router.calls == []
    assert message.replies[0].text == "Короткий ответ"


async def test_help_request_returns_help_without_router(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    router = FakeRouter(IntentDecision(intent="digest_auto", confidence=0.99))
    message = FakeMessage("что ты умеешь?", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert router.calls == []
    assert message.replies[0].text == HELP_TEXT


async def test_prefilter_routes_paraphrase_to_digest(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    router = FakeRouter(
        IntentDecision(intent="digest_auto", confidence=0.9),
        prefilter=True,
    )
    message = FakeMessage("что тут было", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert len(router.calls) == 1
    assert message.replies[0].text == "Сводка чата"


async def test_prefilter_dry_run_falls_back_to_chat(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    config.intent_router.dry_run = True
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    router = FakeRouter(
        IntentDecision(intent="digest_auto", confidence=0.9),
        prefilter=True,
    )
    message = FakeMessage("что тут было", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert len(router.calls) == 1
    assert message.replies[0].text == "Короткий ответ"


async def test_detailed_new_word_sets_detailed_mode(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    router = FakeRouter(IntentDecision(intent="chat", confidence=0.99))
    message = FakeMessage("разжуй", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        intent_router=router,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert llm.calls[-1][1] is True
    assert message.replies[0].text == "Подробный ответ"


async def test_llm_always_includes_chat_history_by_default(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    await context.store_assistant(
        chat_id=100,
        message_id=99,
        text="прошлый ответ бота",
    )
    message = FakeMessage("Сколько будет 2+2?", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    prompt = llm.calls[-1][0]
    assert len(prompt) == 2
    user_content = prompt[-1]["content"]
    assert "<<<CHAT_HISTORY>>>" in user_content
    assert "сообщение 1" in user_content
    assert "прошлый ответ бота" in user_content
    assert "<<<CURRENT_REQUEST>>>" in user_content
    assert "2+2" in user_content
    assert "Не отвечай на сообщения из истории" in prompt[0]["content"]


async def test_llm_context_is_scoped_to_topic(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await context.store_user(
        chat_id=100,
        message_id=1,
        user_id=1,
        text="сообщение из общения",
        thread_id=10,
        author_name="Иван",
    )
    await context.store_user(
        chat_id=100,
        message_id=2,
        user_id=2,
        text="сообщение из мемов",
        thread_id=20,
        author_name="Пётр",
    )
    message = FakeMessage("что думаешь?", message_id=10)
    message.message_thread_id = 20

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    user_content = llm.calls[-1][0][-1]["content"]
    assert "сообщение из мемов" in user_content
    assert "сообщение из общения" not in user_content
    stored = await database.get_recent_messages(100, limit=10, thread_id=20)
    assert stored[-1].text == "Короткий ответ"
    assert stored[-1].thread_id == 20


async def test_llm_never_mode_excludes_chat_history(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    config = config.model_copy(
        update={"context": config.context.model_copy(update={"chat_history_mode": "never"})}
    )
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    message = FakeMessage("Сколько будет 2+2?", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    prompt = llm.calls[-1][0]
    user_content = prompt[-1]["content"]
    assert "<<<CHAT_HISTORY>>>" not in user_content
    assert "сообщение 1" not in user_content
    assert "<<<CURRENT_REQUEST>>>" in user_content


async def test_llm_trigger_includes_chat_history_and_last_bot(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    await context.store_assistant(
        chat_id=100,
        message_id=99,
        text="прошлый ответ бота",
    )
    message = FakeMessage("что думаешь?", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    prompt = llm.calls[-1][0]
    assert "Не отвечай на сообщения из истории" in prompt[0]["content"]
    user_content = prompt[-1]["content"]
    assert "<<<CHAT_HISTORY>>>" in user_content
    assert "сообщение 1" in user_content
    assert "[Последний ответ бота]" in user_content
    assert "прошлый ответ бота" in user_content
    assert "<<<CURRENT_REQUEST>>>" in user_content
    assert "что думаешь" in user_content


async def test_llm_reply_includes_chat_history_and_bot_author(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    await seed_messages(context)
    message = FakeMessage("охереть", message_id=10)
    message.from_user = SimpleNamespace(
        id=5,
        is_bot=False,
        full_name="Пётр",
        username="petr",
    )
    message.reply_to_message = SimpleNamespace(
        text="Синдром главного героя — это у меня не синдром, а образ жизни.",
        caption=None,
        from_user=SimpleNamespace(
            id=1,
            is_bot=True,
            full_name="TestBot",
            username="TestBot",
        ),
    )

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    prompt = llm.calls[-1][0]
    assert "Не отвечай на сообщения из истории" in prompt[0]["content"]
    assert "это твой собственный предыдущий ответ" in prompt[0]["content"]
    user_content = prompt[-1]["content"]
    assert "<<<CHAT_HISTORY>>>" in user_content
    assert "сообщение 5" in user_content
    assert "Автор запроса: Пётр (@petr)" in user_content
    assert "Сообщение, на которое отвечают:" in user_content
    assert "Автор: Сашка (это ты, бот)" in user_content
    assert "Синдром главного героя" in user_content
    assert "<<<CURRENT_REQUEST>>>" in user_content
    assert "охереть" in user_content


async def test_reply_to_unaddressed_photo_describes_it_lazily(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На скриншоте исправленная плашка.")
    photo_ts = datetime.now(UTC) - timedelta(minutes=1)
    user = SimpleNamespace(id=7, is_bot=False, full_name="Пётр", username="petr")
    await context.store_user(
        chat_id=100,
        message_id=1,
        user_id=7,
        text="раньше обсуждали отпуск",
        author_name="Пётр (@petr)",
    )
    await database.add_message(
        100,
        message_id=2,
        user_id=None,
        role="assistant",
        text="Старый ответ про отпуск",
        is_bot=True,
        author_name=config.llm.assistant_name,
        buffer_size=config.context.buffer_size,
        pinned_last_n=config.context.pinned_last_n,
        ttl_hours=config.context.ttl_hours,
        pinned_ttl_hours=config.context.pinned_ttl_hours,
        now=photo_ts.timestamp() - 30,
    )
    await context.store_user(
        chat_id=100,
        message_id=3,
        user_id=7,
        text="поправил",
        author_name="Пётр (@petr)",
        now=photo_ts.timestamp(),
    )
    replied = SimpleNamespace(
        photo=[make_photo()],
        document=None,
        caption="поправил",
        text=None,
        from_user=user,
        message_id=3,
        message_thread_id=None,
        date=photo_ts,
    )

    def make_reply(text: str, message_id: int) -> FakeMessage:
        reply = FakeMessage(text, message_id=message_id)
        reply.chat = SimpleNamespace(id=100, type="group")
        reply.from_user = user
        reply.reply_to_message = replied
        return reply

    message = make_reply("Саша что не так?", 20)
    jpeg = b"\xff\xd8\xff\xe0jpeg"
    message.bot.download_data["photo-file-id"] = jpeg

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert vision.calls == [(len(jpeg), "image/jpeg")]
    assert message.replies[0].text == "Короткий ответ"
    prompt = llm.calls[-1][0][-1]["content"]
    assert "Сообщение, на которое отвечают:" in prompt
    assert "поправил" in prompt
    assert "На скриншоте исправленная плашка." in prompt
    assert "Старый ответ про отпуск" not in prompt
    stored = await database.get_message_by_message_id(100, 3)
    assert stored is not None
    assert stored.text == (
        "поправил\n[Изображение: На скриншоте исправленная плашка.]"
    )

    second = make_reply("Саша а теперь?", 21)
    await handle_message(
        second,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert len(vision.calls) == 1
    second_prompt = llm.calls[-1][0][-1]["content"]
    assert "На скриншоте исправленная плашка." in second_prompt


async def test_reply_photo_vision_error_does_not_block_answer(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision(error=VisionError("Vision недоступен"))
    message = FakeMessage("Саша глянь", message_id=20)
    message.chat = SimpleNamespace(id=100, type="group")
    message.reply_to_message = SimpleNamespace(
        photo=[make_photo()],
        document=None,
        caption="поправил",
        text=None,
        from_user=SimpleNamespace(
            id=7, is_bot=False, full_name="Пётр", username="petr"
        ),
        message_id=3,
        message_thread_id=None,
    )
    message.bot.download_data["photo-file-id"] = b"\xff\xd8\xff\xe0jpeg"

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert len(vision.calls) == 1
    assert message.replies[0].text == "Короткий ответ"
    prompt = llm.calls[-1][0][-1]["content"]
    assert "[Изображение:" not in prompt
    history = await database.get_recent_messages(100, limit=10)
    assert all("[Изображение:" not in item.text for item in history)


async def test_llm_reply_to_other_user_has_author_without_bot_marker(
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    context, digest = await make_digest_services(database, config, llm)
    message = FakeMessage("что скажешь?", message_id=10)
    message.from_user = SimpleNamespace(
        id=5,
        is_bot=False,
        full_name="Пётр",
        username="petr",
    )
    message.reply_to_message = SimpleNamespace(
        text="вопрос другого участника",
        caption=None,
        from_user=SimpleNamespace(
            id=7,
            is_bot=False,
            full_name="Иван",
            username="ivan",
        ),
    )

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        digest_service=digest,
        db=database,
        app_config=config,
    )

    user_content = llm.calls[-1][0][-1]["content"]
    assert "Автор: Иван (@ivan)" in user_content
    assert "(это ты, бот)" not in user_content


async def test_unsupported_video_with_mention_gets_fallback(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.text = None
    message.caption = "@TestBot что это"
    message.caption_entities = [
        SimpleNamespace(type="mention", offset=0, length=len("@TestBot"))
    ]
    message.chat = SimpleNamespace(id=100, type="group")
    message.video = SimpleNamespace(file_id="video-file-id")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=vision,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
    )

    assert message.replies[0].text == UNSUPPORTED_MEDIA_TEXT
    assert vision.calls == []
    assert llm.calls == []


async def test_privacy_phrase_erases_messages_before_llm(database: Database) -> None:
    import time

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    memory = MemoryService(database, config.memory, llm)  # type: ignore[arg-type]
    privacy = PrivacyService(database, config.privacy, memory_service=memory)
    for index in range(1, 4):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"msg {index}",
        )
    message = FakeMessage("забудь последние 2 сообщения", message_id=10)

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
        memory_service=memory,
        privacy_service=privacy,
        owner_id=1,
    )

    assert "Удалил 2 сообщения из контекста" in message.replies[0].text
    remaining = await database.get_recent_messages(100, limit=10)
    assert [item.text for item in remaining] == ["msg 1"]
    assert llm.calls == []
    due = await database.get_due_deletions(now=time.time() + 60)
    assert len(due) == 1


async def test_memory_show_trigger_replies_with_memory(database: Database) -> None:
    import time

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    memory = MemoryService(database, config.memory, llm)  # type: ignore[arg-type]
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="ПРОФИЛЬ\nИван, Казань",
        last_message_id=0,
        updated_at=time.time(),
    )
    message = FakeMessage("что ты обо мне помнишь?")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
        memory_service=memory,
    )

    assert "Иван, Казань" in message.replies[0].text
    assert llm.calls == []


async def test_memory_remember_trigger_updates_memory(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.raw_response = "ПРОФИЛЬ\nлюбит чай"
    memory = MemoryService(database, config.memory, llm)  # type: ignore[arg-type]
    message = FakeMessage("запомни, что я люблю чай")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
        memory_service=memory,
    )

    assert "Запомнил" in message.replies[0].text
    row = await database.get_user_memory(1, 100)
    assert row is not None
    assert "любит чай" in row.content
    assert llm.calls == []


async def test_memory_is_injected_into_llm_prompt(database: Database) -> None:
    import time

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    memory = MemoryService(database, config.memory, llm)  # type: ignore[arg-type]
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="ПРОФИЛЬ\nИван, Казань",
        last_message_id=0,
        updated_at=time.time(),
    )
    message = FakeMessage("Привет")

    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
        memory_service=memory,
    )

    user_content = llm.calls[-1][0][-1]["content"]
    assert "<<<USER_MEMORY>>>" in user_content
    assert "Иван, Казань" in user_content


async def test_forget_and_memory_commands(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    llm.raw_response = "ПРОФИЛЬ\nИван"
    memory = MemoryService(database, config.memory, llm)  # type: ignore[arg-type]
    privacy = PrivacyService(database, config.privacy, memory_service=memory)
    for index in range(1, 4):
        await context.store_user(
            chat_id=100,
            message_id=index,
            user_id=1,
            text=f"msg {index}",
        )

    forget_message = FakeMessage("/forget 2", message_id=20)
    await handle_forget(
        forget_message,
        privacy_service=privacy,
        db=database,
        app_config=config,
        owner_id=1,
    )
    assert "Удалил 2 сообщения из контекста" in forget_message.replies[0].text
    remaining = await database.get_recent_messages(100, limit=10)
    assert [item.text for item in remaining] == ["msg 1"]

    remember_message = FakeMessage("/remember я из Казани", message_id=21)
    await handle_remember(remember_message, memory_service=memory)
    assert "Запомнил" in remember_message.replies[0].text

    memory_message = FakeMessage("/memory", message_id=22)
    await handle_memory(memory_message, memory_service=memory)
    assert "Иван" in memory_message.replies[0].text


async def _handle_group_memory_show(
    database: Database,
    *,
    memory_service: MemoryService,
) -> list[str]:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    message = FakeMessage("что ты обо мне помнишь? @TestBot")
    message.chat = SimpleNamespace(id=100, type="group")
    message.entities = [
        SimpleNamespace(
            type="mention",
            offset=message.text.index("@TestBot"),
            length=len("@TestBot"),
        )
    ]
    await handle_message(
        message,
        bot_identity=BotIdentity(id=1, username="TestBot"),
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        vision_service=None,  # type: ignore[arg-type]
        media_service=None,  # type: ignore[arg-type]
        web_service=None,  # type: ignore[arg-type]
        music_service=MusicService(config.music, config.media),
        db=database,
        app_config=config,
        memory_service=memory_service,
    )
    return [reply.text for reply in message.replies]


async def test_memory_show_in_group_is_brief(database: Database) -> None:
    import time

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    memory = MemoryService(database, config.memory, llm)  # type: ignore[arg-type]
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content=(
            "ПРОФИЛЬ\nИван Петров, Казань\n\n"
            "ХАРАКТЕР И УВЛЕЧЕНИЯ\nСухой юмор, любит горы и чай.\n\n"
            "СОБЫТИЯ\nсекретное событие"
        ),
        last_message_id=0,
        updated_at=time.time(),
    )

    replies = await _handle_group_memory_show(database, memory_service=memory)

    assert replies and replies[0].startswith("Если вкратце:")
    assert "Сухой юмор" in replies[0]
    assert "Иван Петров" not in replies[0]
    assert "секретное событие" not in replies[0]


async def test_memory_show_in_group_can_be_disabled(database: Database) -> None:
    import time

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    memory = MemoryService(
        database,
        config.memory.model_copy(update={"show_in_groups": "off"}),
        llm,  # type: ignore[arg-type]
    )
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="ПРОФИЛЬ\nИван\n\nХАРАКТЕР И УВЛЕЧЕНИЯ\nЛюбит горы.",
        last_message_id=0,
        updated_at=time.time(),
    )

    replies = await _handle_group_memory_show(database, memory_service=memory)

    assert replies == [MEMORY_GROUP_OFF_TEXT]


async def test_memory_show_in_group_without_public_section(database: Database) -> None:
    import time

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    llm = FakeLLM()
    memory = MemoryService(database, config.memory, llm)  # type: ignore[arg-type]
    await database.upsert_user_memory(
        user_id=1,
        chat_id=100,
        content="ПРОФИЛЬ\nИван Петров, Казань",
        last_message_id=0,
        updated_at=time.time(),
    )

    replies = await _handle_group_memory_show(database, memory_service=memory)

    assert replies == [MEMORY_GROUP_EMPTY_TEXT]
