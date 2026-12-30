from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import src.services.video_summary as video_summary_module
from src.config import VideoSummaryConfig
from src.services.media import DownloadedAudioTrack
from src.services.video_summary import (
    VideoSummaryService,
    split_text_for_summary,
)
from src.utils.errors import ASRError, VideoSummaryError, VideoTooLongError


class FakeMedia:
    def __init__(
        self,
        path: Path,
        *,
        title: str = "Тестовое видео",
        duration: int | None = 30,
    ) -> None:
        self.path = path
        self.title = title
        self.duration = duration
        self.probe_calls: list[str] = []
        self.download_calls: list[dict] = []
        self.cleaned: list[Path] = []

    async def probe_audio(self, url: str):
        self.probe_calls.append(url)
        return SimpleNamespace(
            url=url,
            title=self.title,
            duration=self.duration,
            width=None,
            height=None,
            selector="a",
        )

    async def download_audio(self, info, *, max_bytes=None, timeout_seconds=None, progress=None):
        self.download_calls.append({"max_bytes": max_bytes, "title": info.title})
        return DownloadedAudioTrack(
            path=self.path,
            title=info.title,
            duration=info.duration,
        )

    async def cleanup(self, work_dir: Path) -> None:
        self.cleaned.append(work_dir)


class FakeASR:
    def __init__(self, texts: list[str] | None = None, error: Exception | None = None):
        self.texts = texts or []
        self.error = error
        self.calls: list[str] = []

    async def transcribe(self, path: Path) -> str:
        self.calls.append(path.name)
        if self.error is not None:
            raise self.error
        index = len(self.calls) - 1
        return self.texts[index] if index < len(self.texts) else ""


class FakeLLM:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or ["Краткое саммари"])
        self.calls: list[dict] = []

    async def complete_raw(
        self,
        messages,
        *,
        max_tokens: int = 500,
        temperature: float = 0.1,
        model: str | None = None,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if len(self.responses) == 1:
            return self.responses[0]
        return self.responses.pop(0)


def _make_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    config: VideoSummaryConfig | None = None,
    asr: FakeASR | None = None,
    llm: FakeLLM | None = None,
    media: FakeMedia | None = None,
    chunk_count: int = 1,
):
    config = config or VideoSummaryConfig()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    audio_path = work_dir / "audio.webm"
    audio_path.write_bytes(b"fake-audio")
    media = media or FakeMedia(audio_path)
    asr = asr or FakeASR(["Это тестовый транскрипт."])
    llm = llm or FakeLLM()

    async def fake_split(source, *, work_dir, **kwargs):
        chunk_dir = work_dir / "chunks"
        chunk_dir.mkdir(exist_ok=True)
        chunks = []
        for index in range(chunk_count):
            chunk = chunk_dir / f"chunk_{index:04d}.ogg"
            chunk.write_bytes(b"x" * 100)
            chunks.append(chunk)
        return chunks

    monkeypatch.setattr(video_summary_module, "split_audio_chunks", fake_split)
    service = VideoSummaryService(config, media, asr, llm)
    return service, media, asr, llm


def _make_extract_service(config: VideoSummaryConfig | None = None):
    return VideoSummaryService(
        config or VideoSummaryConfig(),
        FakeMedia(Path("/tmp/audio.webm")),  # type: ignore[arg-type]
        FakeASR(),  # type: ignore[arg-type]
        FakeLLM(),  # type: ignore[arg-type]
    )


def test_extract_request_recognizes_triggers_with_supported_url() -> None:
    service = _make_extract_service()

    for text in (
        "tl dr https://youtu.be/abc",
        "TL;DR https://www.youtube.com/watch?v=abc",
        "перескажи это видео https://youtu.be/abc",
        "саммари https://youtu.be/abc",
        "кратко о видео https://youtu.be/abc",
        "о чём видео https://www.instagram.com/reel/abc/",
        "tl dr https://rutube.ru/video/abc/",
        "перескажи https://www.tiktok.com/@user/video/abc",
    ):
        request = service.extract_request(text)
        assert request is not None, text
        assert request.url.endswith(("abc", "abc/"))


def test_extract_request_requires_trigger_and_supported_url() -> None:
    service = _make_extract_service()

    assert service.extract_request("https://youtu.be/abc") is None
    assert service.extract_request("tl dr https://example.com/video") is None
    assert service.extract_request("tl dr без ссылки") is None
    assert service.extract_request("перескажи https://example.com") is None
    assert service.extract_request("tl dr https://vk.com/video-1_2") is None


def test_extract_request_disabled() -> None:
    service = _make_extract_service(VideoSummaryConfig(enabled=False))
    assert service.extract_request("tl dr https://youtu.be/abc") is None


def test_split_text_for_summary() -> None:
    text = "Первое предложение. " * 20
    parts = split_text_for_summary(text, 100)
    assert len(parts) > 1
    assert all(len(part) <= 100 for part in parts)
    assert " ".join(parts).split() == text.split()


async def test_summarize_downloads_transcribes_and_summarizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = VideoSummaryConfig(max_concurrent_chunks=2)
    service, media, asr, llm = _make_service(
        tmp_path,
        monkeypatch,
        config=config,
        asr=FakeASR(["Привет", "мир"]),
        llm=FakeLLM(["Итоговое саммари"]),
        chunk_count=2,
    )
    stages: list[tuple[str, int, int]] = []

    async def progress(stage: str, current: int, total: int) -> None:
        stages.append((stage, current, total))

    result = await service.summarize("https://youtu.be/abc", progress=progress)

    assert result.summary == "Итоговое саммари"
    assert result.chunks == 2
    assert result.transcript_chars == len("Привет\n\nмир")
    assert result.title == "Тестовое видео"
    assert media.probe_calls == ["https://youtu.be/abc"]
    assert media.download_calls[0]["max_bytes"] == config.max_audio_size_bytes
    assert sorted(asr.calls) == ["chunk_0000.ogg", "chunk_0001.ogg"]
    assert media.cleaned == [media.path.parent]

    prompt = llm.calls[-1]["messages"][-1]["content"]
    assert "Привет" in prompt and "мир" in prompt
    assert "недоверенные данные" in prompt
    assert any(item[0] == "download" for item in stages)
    assert ("transcribe", 2, 2) in stages
    assert any(item[0] == "summarize" for item in stages)


async def test_summarize_rejects_too_long_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = VideoSummaryConfig(max_duration_minutes=1)
    service, media, asr, _llm = _make_service(
        tmp_path,
        monkeypatch,
        config=config,
        media=FakeMedia(tmp_path / "audio.webm", duration=61),
    )

    with pytest.raises(VideoTooLongError, match="1 мин"):
        await service.summarize("https://youtu.be/abc")

    assert media.download_calls == []
    assert asr.calls == []


async def test_summarize_map_reduce_for_long_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = VideoSummaryConfig(summary_input_chars=1000)
    transcript = ("а" * 600) + " " + ("б" * 600)
    service, _media, _asr, llm = _make_service(
        tmp_path,
        monkeypatch,
        config=config,
        asr=FakeASR([transcript]),
        llm=FakeLLM(["Тезис первый", "Тезис второй", "Итоговое саммари"]),
    )

    result = await service.summarize("https://youtu.be/abc")

    assert result.summary == "Итоговое саммари"
    assert len(llm.calls) == 3
    assert "Часть 1/2" in llm.calls[0]["messages"][-1]["content"]
    assert "Тезис первый" in llm.calls[-1]["messages"][-1]["content"]


async def test_summarize_empty_transcript_fails_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, media, _asr, llm = _make_service(
        tmp_path,
        monkeypatch,
        asr=FakeASR(["", "   "]),
        chunk_count=2,
    )

    with pytest.raises(VideoSummaryError, match="распознать"):
        await service.summarize("https://youtu.be/abc")

    assert media.cleaned == [media.path.parent]
    assert llm.calls == []


async def test_summarize_asr_error_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, media, _asr, _llm = _make_service(
        tmp_path,
        monkeypatch,
        asr=FakeASR(error=ASRError("DeepSeek ASR временно недоступен")),
    )

    with pytest.raises(ASRError, match="недоступен"):
        await service.summarize("https://youtu.be/abc")

    assert media.cleaned == [media.path.parent]
