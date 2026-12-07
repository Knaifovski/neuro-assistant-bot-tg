from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import load_config
from src.handlers.message import (
    _handle_llm,
    _handle_media,
    _handle_sticker,
    _handle_web,
    handle_message,
)
from src.services.context import ContextService
from src.services.database import Database
from src.services.digest import DigestService
from src.services.media import DownloadedMedia
from src.services.music import MusicService
from src.services.summaries import BotSummaryService
from src.services.web import WebPage
from src.utils.errors import VisionError
from src.utils.telegram import BotIdentity
from src.utils.texts import (
    DETAIL_CALLBACK_PREFIX,
    STICKER_DOWNLOAD_FAILED_TEXT,
    STICKER_VISION_FAILED_TEXT,
    UNSUPPORTED_MEDIA_TEXT,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeBot:
    def __init__(self) -> None:
        self.actions: list[tuple[int, str]] = []
        self.downloads: list[tuple[str, int | None]] = []
        self.download_error: Exception | None = None

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))

    async def download(self, file_id: str, destination=None, *, timeout=None):
        self.downloads.append((file_id, timeout))
        if self.download_error is not None:
            raise self.download_error
        data = b"RIFF\x00\x00\x00\x00WEBPsticker"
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
        self.text = text
        self.caption = None
        self.entities = None
        self.caption_entities = None
        self.sticker = None
        self.animation = None
        self.video = None
        self.video_note = None
        self.document = None
        self.reply_to_message = None
        self.bot = FakeBot()
        self.replies: list[FakeSentMessage] = []
        self.reply_kwargs: list[dict] = []
        self.videos: list[dict] = []

    async def reply(self, text: str, **kwargs):
        sent = FakeSentMessage(text)
        self.replies.append(sent)
        self.reply_kwargs.append(kwargs)
        return sent

    async def reply_video(self, file, **kwargs):
        self.videos.append({"file": file, **kwargs})
        return FakeSentMessage("[video]")


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict], bool]] = []
        self.raw_calls: list[list[dict]] = []

    async def complete(self, messages, *, detailed: bool = False) -> str:
        self.calls.append((messages, detailed))
        return "Подробный ответ" if detailed else "Короткий ответ"

    async def complete_raw(self, messages, *, max_tokens=500, temperature=0.1) -> str:
        self.raw_calls.append(messages)
        return "Сводка чата"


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
) -> SimpleNamespace:
    return SimpleNamespace(
        file_id="sticker-file-id",
        emoji=emoji,
        is_animated=is_animated,
        is_video=is_video,
        file_size=file_size,
    )


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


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


class FakeMediaService:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.cleaned: list[Path] = []
        self.progress_values: list[float] = []

    async def probe(self, url: str):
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


class FakeWebService:
    def __init__(self, page: WebPage) -> None:
        self.page = page
        self.calls: list[str] = []

    async def fetch(self, url: str) -> WebPage:
        self.calls.append(url)
        return self.page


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


async def test_static_sticker_uses_vision_and_llm(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision("На стикере кот в шапке.")
    message = FakeMessage("")
    message.sticker = make_sticker()

    await _handle_sticker(
        message,
        vision_service=vision,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        bot_identity=BotIdentity(id=1, username="TestBot"),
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


@pytest.mark.parametrize(
    ("is_animated", "is_video", "expected_kind"),
    [
        (True, False, "анимированный стикер"),
        (False, True, "видео-стикер"),
    ],
)
async def test_animated_and_video_stickers_use_emoji(
    database: Database,
    is_animated: bool,
    is_video: bool,
    expected_kind: str,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker(
        emoji="😂",
        is_animated=is_animated,
        is_video=is_video,
    )

    await _handle_sticker(
        message,
        vision_service=vision,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
        bot_identity=BotIdentity(id=1, username="TestBot"),
    )

    assert message.bot.downloads == []
    assert vision.calls == []
    assert llm.calls
    prompt = llm.calls[-1][0][-1]["content"]
    assert expected_kind in prompt
    assert "😂" in prompt
    assert "Отреагируй на стикер" in prompt
    assert message.replies[0].text == "Короткий ответ"


async def test_animated_sticker_without_emoji_gets_fallback(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker(emoji=None, is_animated=True)

    await _handle_sticker(
        message,
        vision_service=vision,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert message.bot.downloads == []
    assert vision.calls == []
    assert llm.calls == []
    assert "не могу его разобрать" in message.replies[0].text


async def test_sticker_download_error_gets_fallback(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision()
    message = FakeMessage("")
    message.sticker = make_sticker()
    message.bot.download_error = RuntimeError("telegram unavailable")

    await _handle_sticker(
        message,
        vision_service=vision,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert message.replies[0].text == STICKER_DOWNLOAD_FAILED_TEXT
    assert vision.calls == []
    assert llm.calls == []


async def test_sticker_vision_error_gets_fallback(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.context)
    llm = FakeLLM()
    vision = FakeVision(error=VisionError("bad image"))
    message = FakeMessage("")
    message.sticker = make_sticker()

    await _handle_sticker(
        message,
        vision_service=vision,  # type: ignore[arg-type]
        context_service=context,
        llm_service=llm,  # type: ignore[arg-type]
        db=database,
        app_config=config,
    )

    assert message.replies[0].text == STICKER_VISION_FAILED_TEXT
    assert llm.calls == []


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


async def test_unsupported_media_with_mention_gets_fallback(database: Database) -> None:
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
    message.animation = SimpleNamespace(file_id="gif-file-id")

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
