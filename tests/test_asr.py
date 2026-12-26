from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from src.config import VideoSummaryConfig
from src.services.asr import ASRService
from src.utils.errors import ASRError, ASRTimeoutError


def _config(**updates) -> VideoSummaryConfig:
    return VideoSummaryConfig(**updates)


async def test_transcribe_posts_multipart_to_asr_endpoint(tmp_path: Path) -> None:
    audio = tmp_path / "chunk_0000.ogg"
    audio.write_bytes(b"OggS-fake-audio")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"] = request.method
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        seen["content_type"] = request.headers.get("content-type")
        seen["body"] = request.content
        return httpx.Response(200, json={"text": " Привет, мир ", "duration_ms": 1000})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ASRService(
        _config(),
        base_url="https://api.deepseek.com",
        api_key="secret-key",
        client=client,
    )
    try:
        text = await service.transcribe(audio)
    finally:
        await client.aclose()

    assert text == "Привет, мир"
    assert seen["method"] == "POST"
    assert seen["path"] == "/v1/tools/asr"
    assert seen["auth"] == "Bearer secret-key"
    assert str(seen["content_type"]).startswith("multipart/form-data")
    assert b'name="file"' in seen["body"]
    assert b"OggS-fake-audio" in seen["body"]


async def test_base_url_with_v1_does_not_duplicate_prefix(tmp_path: Path) -> None:
    audio = tmp_path / "chunk.ogg"
    audio.write_bytes(b"data")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        return httpx.Response(200, json={"text": "ok"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ASRService(
        _config(),
        base_url="https://api.deepseek.com/v1/",
        api_key="key",
        client=client,
    )
    try:
        assert await service.transcribe(audio) == "ok"
    finally:
        await client.aclose()

    assert seen["path"] == "/v1/tools/asr"


async def test_transcribe_retries_transient_errors(tmp_path: Path) -> None:
    audio = tmp_path / "chunk.ogg"
    audio.write_bytes(b"data")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"text": "готово"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ASRService(
        _config(asr_retry_attempts=3, asr_retry_delay_sec=0),
        base_url="https://api.deepseek.com",
        api_key="key",
        client=client,
    )
    try:
        assert await service.transcribe(audio) == "готово"
    finally:
        await client.aclose()

    assert calls == 2


async def test_transcribe_fails_after_retry_limit(tmp_path: Path) -> None:
    audio = tmp_path / "chunk.ogg"
    audio.write_bytes(b"data")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, text="rate limited")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ASRService(
        _config(asr_retry_attempts=2, asr_retry_delay_sec=0),
        base_url="https://api.deepseek.com",
        api_key="key",
        client=client,
    )
    try:
        with pytest.raises(ASRError, match="перегружен"):
            await service.transcribe(audio)
    finally:
        await client.aclose()

    assert calls == 2


async def test_transcribe_bad_request_is_not_retried(tmp_path: Path) -> None:
    audio = tmp_path / "chunk.ogg"
    audio.write_bytes(b"data")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="bad audio")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ASRService(
        _config(asr_retry_attempts=3, asr_retry_delay_sec=0),
        base_url="https://api.deepseek.com",
        api_key="key",
        client=client,
    )
    try:
        with pytest.raises(ASRError, match="не принял"):
            await service.transcribe(audio)
    finally:
        await client.aclose()

    assert calls == 1


async def test_transcribe_timeout_maps_to_timeout_error(tmp_path: Path) -> None:
    audio = tmp_path / "chunk.ogg"
    audio.write_bytes(b"data")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = ASRService(
        _config(asr_retry_attempts=1, asr_retry_delay_sec=0, asr_timeout_seconds=1),
        base_url="https://api.deepseek.com",
        api_key="key",
        client=client,
    )
    try:
        with pytest.raises(ASRTimeoutError):
            await service.transcribe(audio)
    finally:
        await client.aclose()
