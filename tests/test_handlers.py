from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import load_config
from src.handlers.message import _handle_llm, _handle_media
from src.services.context import ContextService
from src.services.database import Database
from src.services.media import DownloadedMedia
from src.utils.texts import DETAIL_CALLBACK_PREFIX

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeBot:
    def __init__(self) -> None:
        self.actions: list[tuple[int, str]] = []

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))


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

    async def complete(self, messages, *, detailed: bool = False) -> str:
        self.calls.append((messages, detailed))
        return "Подробный ответ" if detailed else "Короткий ответ"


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
    context = ContextService(database, config.llm, config.database.context_keep)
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


async def test_detailed_trigger_has_no_button(database: Database) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.database.context_keep)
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
    context = ContextService(database, config.llm, config.database.context_keep)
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

    history = await database.get_history(100, limit=10)
    assert history[-1].text == "[Видео: Test video]"
