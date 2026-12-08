from __future__ import annotations

import base64
import json

import httpx
import pytest

from src.config import VisionConfig
from src.services.vision import VisionService, detect_image_mime
from src.utils.errors import VisionError


def test_detect_image_mime_by_signature() -> None:
    assert detect_image_mime(b"\xff\xd8\xff\xe0data") == "image/jpeg"
    assert detect_image_mime(b"\x89PNG\r\n\x1a\ndata") == "image/png"
    assert detect_image_mime(b"GIF89adata") == "image/gif"
    assert detect_image_mime(b"RIFF\x00\x00\x00\x00WEBPdata") == "image/webp"
    assert detect_image_mime(b"unknown") == "image/webp"


async def test_describe_sends_base64_image_and_prompt() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen["path"] = request.url.path
        seen["payload"] = payload
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "  Кот в шапке.  "}}]},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = VisionService(
        VisionConfig(prompt="Опиши стикер", model="deepseek-flash", detail="low"),
        "key",
        "https://api.deepseek.com",
        client=client,
    )
    image = b"RIFF\x00\x00\x00\x00WEBPdata"
    try:
        description = await service.describe(image, mime_type="image/webp")
    finally:
        await client.aclose()

    assert description == "Кот в шапке."
    assert seen["path"] == "/chat/completions"
    payload = seen["payload"]
    assert isinstance(payload, dict)
    assert payload["model"] == "deepseek-flash"
    assert payload["max_tokens"] == 120
    assert payload["thinking"] == {"type": "disabled"}
    content = payload["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Опиши стикер"}
    image_url = content[1]["image_url"]
    assert image_url["detail"] == "low"
    encoded = image_url["url"].removeprefix("data:image/webp;base64,")
    assert base64.b64decode(encoded) == image


async def test_describe_maps_rate_limit_to_vision_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = VisionService(VisionConfig(), "key", "https://api.deepseek.com", client=client)
    try:
        with pytest.raises(VisionError, match="перегружен"):
            await service.describe(b"image")
    finally:
        await client.aclose()


async def test_describe_rejects_empty_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = VisionService(VisionConfig(), "key", "https://api.deepseek.com", client=client)
    try:
        with pytest.raises(VisionError, match="пустой"):
            await service.describe(b"image")
    finally:
        await client.aclose()


async def test_describe_rejects_too_large_image() -> None:
    service = VisionService(
        VisionConfig(max_file_size_kb=1),
        "key",
        "https://api.deepseek.com",
    )
    with pytest.raises(VisionError, match="больше"):
        await service.describe(b"x" * (1024 + 1))
