from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config import MusicConfig, load_config
from src.handlers.message import _handle_music
from src.services.context import ContextService
from src.services.database import Database
from src.services.music import (
    DownloadedAudio,
    MusicDownloadError,
    MusicDownloadForbidden,
    MusicNotFound,
    MusicRateLimited,
    MusicRequest,
    MusicService,
    MusicTrack,
    MusicTrackUnavailable,
    MusicYouTubeBlocked,
    classify_download_failure,
    dedupe_tracks,
    score_track,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(tmp_path / "bot.db")
    await db.connect()
    try:
        yield db
    finally:
        await db.close()


class FakeBot:
    def __init__(self) -> None:
        self.actions: list[tuple[int, str]] = []

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))


class FakeSent:
    _next_id = 700

    def __init__(self) -> None:
        FakeSent._next_id += 1
        self.message_id = FakeSent._next_id
        self.deleted = False
        self.edits: list[str] = []

    async def edit_text(self, text: str, **kwargs) -> None:
        self.edits.append(text)

    async def delete(self) -> None:
        self.deleted = True


class FakeMessage:
    def __init__(self, text: str = "запрос") -> None:
        self.chat = SimpleNamespace(id=100, type="private")
        self.from_user = SimpleNamespace(id=1, is_bot=False)
        self.message_id = 10
        self.text = text
        self.caption = None
        self.reply_to_message = None
        self.bot = FakeBot()
        self.replies: list[FakeSent] = []
        self.audios: list[dict] = []

    async def reply(self, text: str, **kwargs):
        sent = FakeSent()
        self.replies.append(sent)
        return sent

    async def reply_audio(self, file, **kwargs):
        self.audios.append({"file": file, **kwargs})
        return FakeSent()


class FakeMusicService:
    def __init__(self, tracks: list[MusicTrack], audio_path: Path) -> None:
        self.tracks = tracks
        self.audio_path = audio_path
        self.cleaned: list[Path] = []

    async def search(self, query: str) -> list[MusicTrack]:
        return self.tracks

    async def select(self, query, tracks, llm_service=None):
        return tracks[:2]

    async def download(self, track: MusicTrack) -> DownloadedAudio:
        return DownloadedAudio(
            path=self.audio_path,
            title=track.title,
            channel=track.channel,
            duration=track.duration,
        )

    async def cleanup(self, work_dir: Path) -> None:
        self.cleaned.append(work_dir)


def test_extract_request() -> None:
    config = MusicConfig()
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)

    assert service.extract_request("найди трек kme dota звание") == MusicRequest(
        trigger="найди трек",
        query="kme dota звание",
    )
    assert service.extract_request("Слушай, СКАЧАЙ ПЕСНЮ: Linkin Park Numb!") == MusicRequest(
        trigger="скачай песню",
        query="Linkin Park Numb",
    )
    assert service.extract_request("кинь тречок kme dota звание") == MusicRequest(
        trigger="кинь тречок",
        query="kme dota звание",
    )
    assert service.extract_request("Найди музон: Linkin Park Numb") == MusicRequest(
        trigger="найди музон",
        query="Linkin Park Numb",
    )
    assert service.extract_request("скинь музло kme dota") == MusicRequest(
        trigger="скинь музло",
        query="kme dota",
    )
    assert service.extract_request("найди трек") == MusicRequest(
        trigger="найди трек",
        query="",
    )
    assert service.extract_request("найди трекер") is None
    assert service.extract_request("кинь трекер") is None
    assert service.extract_request("просто вопрос") is None


def test_local_score_prefers_title_match() -> None:
    query = "kme dota звание"
    right = MusicTrack(
        id="1",
        url="https://example.com/1",
        title="Звание (Prod. By Mulstain)",
        channel="kme_dota - Topic",
        duration=118,
    )
    wrong = MusicTrack(
        id="2",
        url="https://example.com/2",
        title="Джентльмены",
        channel="kme_dota - Topic",
        duration=126,
    )

    assert score_track(query, right) > score_track(query, wrong)
    assert score_track(query, right) >= 0.35


def test_dedupe_tracks_merges_same_song() -> None:
    tracks = [
        MusicTrack(
            "1",
            "https://e/1",
            "Звание (Prod. By Mulstain)",
            "kme_dota",
            118,
        ),
        MusicTrack(
            "2",
            "https://e/2",
            "Звание",
            "kme_dota - Topic",
            118,
        ),
        MusicTrack(
            "3",
            "https://e/3",
            "Джентльмены",
            "kme_dota - Topic",
            126,
        ),
    ]

    deduped = dedupe_tracks("kme dota звание", tracks)
    assert len(deduped) == 2
    assert sum("Звание" in track.title for track in deduped) == 1
    assert deduped[-1].id == "3"


def test_dedupe_tracks_matches_artist_in_title() -> None:
    tracks = [
        MusicTrack("1", "https://e/1", "kme dota - Звание", "kme_dota", 118),
        MusicTrack("2", "https://e/2", "Звание", "kme_dota - Topic", 118),
    ]

    assert len(dedupe_tracks("kme dota звание", tracks)) == 1


def test_dedupe_tracks_keeps_different_durations() -> None:
    tracks = [
        MusicTrack("1", "https://e/1", "Song", "Artist A", 100),
        MusicTrack("2", "https://e/2", "Song", "Artist B", 200),
    ]

    assert len(dedupe_tracks("song", tracks)) == 2


async def test_select_local_fallback() -> None:
    config = MusicConfig(llm_rerank=False)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    tracks = [
        MusicTrack("1", "https://e/1", "Совсем другое", "Кто-то", 100),
        MusicTrack("2", "https://e/2", "Нужный трек", "Нужный исполнитель", 120),
    ]

    selected = await service.select("нужный трек", tracks)
    assert [track.id for track in selected] == ["2"]


def test_parse_search_results() -> None:
    config = MusicConfig(search_count=3)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    raw = json.dumps(
        {
            "_type": "playlist",
            "entries": [
                {
                    "id": "abc",
                    "webpage_url": "https://www.youtube.com/watch?v=abc",
                    "title": "One",
                    "artist": "Artist",
                    "duration": 100,
                },
                {
                    "id": "def",
                    "title": "Two",
                    "uploader": "Uploader",
                    "duration": 200,
                },
            ],
        }
    )

    tracks = service._parse_search(raw, "one")
    assert [track.id for track in tracks] == ["abc", "def"]
    assert tracks[0].url == "https://www.youtube.com/watch?v=abc"
    assert tracks[1].url == "https://www.youtube.com/watch?v=def"

    with pytest.raises(MusicNotFound):
        service._parse_search('{"_type":"playlist","entries":[]}', "nothing")


def test_parse_llm_selection_filters_confidence_and_unknown_ids() -> None:
    config = MusicConfig(best_only=False, max_tracks=3, min_confidence=0.55)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    candidates = [
        MusicTrack("1", "https://e/1", "One", "A", 100),
        MusicTrack("2", "https://e/2", "Two", "B", 100),
    ]
    raw = json.dumps(
        {
            "matches": [
                {"id": "1", "confidence": 0.91},
                {"id": "2", "confidence": 0.2},
                {"id": "unknown", "confidence": 0.99},
            ]
        }
    )

    selected = service._parse_llm_selection(raw, candidates)
    assert selected is not None
    assert [track.id for track in selected] == ["1"]
    assert service._parse_llm_selection("not json", candidates) is None


def test_pick_audio_file(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "source.webm").write_bytes(b"x")
    (work / "track.mp3").write_bytes(b"y" * 10)
    (work / "track.part").write_bytes(b"z")

    picked = MusicService._pick_audio_file(work, "mp3")
    assert picked is not None
    assert picked.name == "track.mp3"


async def test_select_uses_llm_ranking() -> None:
    config = MusicConfig(best_only=False, llm_rerank=True, min_confidence=0.5, max_tracks=2)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    tracks = [
        MusicTrack("1", "https://e/1", "Первый", "A", 100),
        MusicTrack("2", "https://e/2", "Второй", "B", 100),
        MusicTrack("3", "https://e/3", "Третий", "C", 100),
    ]

    class FakeRankLLM:
        async def complete_raw(self, messages, **kwargs):
            return json.dumps(
                {
                    "matches": [
                        {"id": "2", "confidence": 0.95},
                        {"id": "3", "confidence": 0.80},
                    ],
                    "reason": "test",
                }
            )

    selected = await service.select("запрос", tracks, FakeRankLLM())  # type: ignore[arg-type]
    assert [track.id for track in selected] == ["2", "3"]


async def test_select_best_only_returns_highest_llm_confidence() -> None:
    config = MusicConfig(best_only=True, llm_rerank=True, min_confidence=0.5, max_tracks=3)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    tracks = [
        MusicTrack("1", "https://e/1", "Первый", "A", 100),
        MusicTrack("2", "https://e/2", "Второй", "B", 100),
        MusicTrack("3", "https://e/3", "Третий", "C", 100),
    ]

    class FakeRankLLM:
        async def complete_raw(self, messages, **kwargs):
            return json.dumps(
                {
                    "matches": [
                        {"id": "2", "confidence": 0.80},
                        {"id": "1", "confidence": 0.95},
                        {"id": "3", "confidence": 0.70},
                    ],
                    "reason": "test",
                }
            )

    selected = await service.select("запрос", tracks, FakeRankLLM())  # type: ignore[arg-type]
    assert [track.id for track in selected] == ["1", "2", "3"]


async def test_select_falls_back_to_local_on_bad_llm_json() -> None:
    config = MusicConfig(llm_rerank=True, min_local_score=0.0, max_tracks=2)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    tracks = [MusicTrack("1", "https://e/1", "Нужный трек", "A", 100)]

    class BrokenLLM:
        async def complete_raw(self, messages, **kwargs):
            return "not json"

    selected = await service.select("нужный трек", tracks, BrokenLLM())  # type: ignore[arg-type]
    assert [track.id for track in selected] == ["1"]


async def test_select_valid_empty_llm_response_stays_empty() -> None:
    config = MusicConfig(llm_rerank=True, min_local_score=0.0)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    tracks = [MusicTrack("1", "https://e/1", "Нужный трек", "A", 100)]

    class EmptyLLM:
        async def complete_raw(self, messages, **kwargs):
            return json.dumps({"matches": [], "reason": "no match"})

    selected = await service.select("нужный трек", tracks, EmptyLLM())  # type: ignore[arg-type]
    assert selected == []


def test_classify_download_failure() -> None:
    bot_check = (
        "[youtube] [jsc:deno] Solving JS challenges using deno\n"
        "ERROR: [youtube] abc: Sign in to confirm you’re not a bot. "
        "Use --cookies-from-browser or --cookies for the authentication."
    )
    assert isinstance(classify_download_failure(bot_check, 50), MusicYouTubeBlocked)

    forbidden = "ERROR: unable to download video data: HTTP Error 403: Forbidden"
    assert isinstance(classify_download_failure(forbidden, 50), MusicDownloadForbidden)

    rate_limited = "ERROR: HTTP Error 429: Too Many Requests"
    assert isinstance(classify_download_failure(rate_limited, 50), MusicRateLimited)

    unavailable = "ERROR: [youtube] abc: Video unavailable"
    assert isinstance(classify_download_failure(unavailable, 50), MusicTrackUnavailable)

    generic = "ERROR: something went wrong"
    error = classify_download_failure(generic, 50)
    assert type(error) is MusicDownloadError


async def test_download_retries_transient_error() -> None:
    config = MusicConfig(download_attempts=3, download_retry_delay_sec=0)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    track = MusicTrack("1", "https://e/1", "Кошка", "Изделие 104", 184)
    calls = 0
    audio = DownloadedAudio(Path("track.mp3"), track.title, track.channel, track.duration)

    async def fake_download_once(requested: MusicTrack) -> DownloadedAudio:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise MusicYouTubeBlocked()
        return audio

    service._download_once = fake_download_once  # type: ignore[method-assign]

    result = await service.download(track)
    assert result is audio
    assert calls == 3


async def test_download_does_not_retry_unavailable_track() -> None:
    config = MusicConfig(download_attempts=3, download_retry_delay_sec=0)
    service = MusicService(config, load_config(PROJECT_ROOT / "config.example.yaml").media)
    track = MusicTrack("1", "https://e/1", "Кошка", "Изделие 104", 184)
    calls = 0

    async def fake_download_once(requested: MusicTrack) -> DownloadedAudio:
        nonlocal calls
        calls += 1
        raise MusicTrackUnavailable()

    service._download_once = fake_download_once  # type: ignore[method-assign]

    with pytest.raises(MusicTrackUnavailable):
        await service.download(track)
    assert calls == 1


async def test_music_handler_sends_audio_and_schedules_deletion(
    tmp_path: Path,
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.database.context_keep)
    audio_path = tmp_path / "work" / "track.mp3"
    audio_path.parent.mkdir()
    audio_path.write_bytes(b"audio")
    tracks = [
        MusicTrack("1", "https://e/1", "Первый", "Артист", 100),
        MusicTrack("2", "https://e/2", "Второй", "Артист", 110),
    ]
    music = FakeMusicService(tracks, audio_path)
    message = FakeMessage()

    await _handle_music(
        message,
        request=MusicRequest("найди трек", "запрос"),
        music_service=music,  # type: ignore[arg-type]
        llm_service=None,  # type: ignore[arg-type]
        context_service=context,
        db=database,
        app_config=config,
    )

    assert len(message.audios) == 1
    assert message.audios[0]["title"] == "Первый"
    assert all(sent.deleted for sent in message.replies)
    assert len(music.cleaned) == 1
    assert (100, "typing") in message.bot.actions
    assert (100, "upload_voice") in message.bot.actions

    due = await database.get_due_deletions(now=time.time() + 700)
    assert len(due) == 1


async def test_music_handler_shows_download_error(
    tmp_path: Path,
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.database.context_keep)
    message = FakeMessage()

    class FailingService(FakeMusicService):
        async def download(self, track: MusicTrack) -> DownloadedAudio:
            raise MusicDownloadError()

    failing = FailingService(
        [MusicTrack("1", "https://e/1", "Трек", "Артист", 100)],
        tmp_path / "x.mp3",
    )

    await _handle_music(
        message,
        request=MusicRequest("найди трек", "запрос"),
        music_service=failing,  # type: ignore[arg-type]
        llm_service=None,  # type: ignore[arg-type]
        context_service=context,
        db=database,
        app_config=config,
    )

    assert message.audios == []
    assert message.replies[0].edits
    assert "Нашёл, но скачать не смог" in message.replies[0].edits[-1]


@pytest.mark.parametrize(
    ("error_cls", "expected"),
    [
        (MusicYouTubeBlocked, "не бот"),
        (MusicDownloadForbidden, "403"),
        (MusicRateLimited, "429"),
        (MusicTrackUnavailable, "недоступен"),
    ],
)
async def test_music_handler_shows_specific_download_error(
    tmp_path: Path,
    database: Database,
    error_cls: type[MusicDownloadError],
    expected: str,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.database.context_keep)
    message = FakeMessage()

    class FailingService(FakeMusicService):
        async def download(self, track: MusicTrack) -> DownloadedAudio:
            raise error_cls()

    failing = FailingService(
        [MusicTrack("1", "https://e/1", "Трек", "Артист", 100)],
        tmp_path / "x.mp3",
    )

    await _handle_music(
        message,
        request=MusicRequest("найди трек", "запрос"),
        music_service=failing,  # type: ignore[arg-type]
        llm_service=None,  # type: ignore[arg-type]
        context_service=context,
        db=database,
        app_config=config,
    )

    assert message.audios == []
    assert expected in message.replies[0].edits[-1]


async def test_music_handler_falls_back_to_next_candidate(
    tmp_path: Path,
    database: Database,
) -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.database.context_keep)
    audio_path = tmp_path / "work" / "track.mp3"
    audio_path.parent.mkdir()
    audio_path.write_bytes(b"audio")
    tracks = [
        MusicTrack("1", "https://e/1", "Первый", "Артист", 100),
        MusicTrack("2", "https://e/2", "Второй", "Артист", 110),
    ]

    class FallbackService(FakeMusicService):
        async def download(self, track: MusicTrack) -> DownloadedAudio:
            if track.id == "1":
                raise MusicDownloadForbidden()
            return await super().download(track)

    music = FallbackService(tracks, audio_path)
    message = FakeMessage()

    await _handle_music(
        message,
        request=MusicRequest("найди трек", "запрос"),
        music_service=music,  # type: ignore[arg-type]
        llm_service=None,  # type: ignore[arg-type]
        context_service=context,
        db=database,
        app_config=config,
    )

    assert [audio["title"] for audio in message.audios] == ["Второй"]
    assert message.replies[0].deleted
    assert len(music.cleaned) == 1


async def test_music_handler_shows_send_error(
    tmp_path: Path,
    database: Database,
) -> None:
    from aiogram.exceptions import TelegramBadRequest

    config = load_config(PROJECT_ROOT / "config.example.yaml")
    context = ContextService(database, config.llm, config.database.context_keep)
    audio_path = tmp_path / "work" / "track.mp3"
    audio_path.parent.mkdir()
    audio_path.write_bytes(b"audio")

    class FailingSendMessage(FakeMessage):
        async def reply_audio(self, file, **kwargs):
            raise TelegramBadRequest(None, "network error")  # type: ignore[arg-type]

    music = FakeMusicService(
        [MusicTrack("1", "https://e/1", "Трек", "Артист", 100)],
        audio_path,
    )
    message = FailingSendMessage()

    await _handle_music(
        message,
        request=MusicRequest("найди трек", "запрос"),
        music_service=music,  # type: ignore[arg-type]
        llm_service=None,  # type: ignore[arg-type]
        context_service=context,
        db=database,
        app_config=config,
    )

    assert "не смог отправить в Telegram" in message.replies[0].edits[-1]
    assert len(music.cleaned) == 1
