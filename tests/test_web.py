from __future__ import annotations

import httpx
import pytest

from src.config import WebConfig
from src.services import web as web_module
from src.services.web import (
    WebService,
    extract_first_url,
    extract_urls,
    is_http_url,
)
from src.utils.errors import WebError


def _html_page() -> str:
    paragraphs = (
        "Put Out The Sun — необычный симулятор с элементами incremental-игры, "
        "в котором команда четырёхруких пришельцев пытается потушить Солнце. "
        "Игроки добывают лёд, прокладывают конвейеры и создают системы подачи воды. "
        "Поддерживается кооператив до шести игроков, есть одиночный режим. "
        "Дата выхода — 2 декабря 2026 года, платформа Steam, русский язык."
    )
    return (
        "<html><head><title>Put Out The Sun — обзор</title></head>"
        "<body><article><h1>Put Out The Sun</h1>"
        f"<p>{paragraphs}</p>"
        "<p>Системные требования: Windows 10, Intel Core i5, 8 GB RAM.</p>"
        "</article></body></html>"
    )


async def test_extract_urls() -> None:
    text = "Смотри https://example.com/page, и ещё http://test.local/a."
    assert extract_first_url(text) == "https://example.com/page"
    assert extract_urls(text) == ["https://example.com/page", "http://test.local/a"]
    assert is_http_url("https://example.com")
    assert not is_http_url("ftp://example.com")
    assert extract_first_url("без ссылки") is None


async def test_fetch_extracts_article(monkeypatch) -> None:
    async def fake_resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", fake_resolve)
    html = _html_page()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            content=html.encode("utf-8"),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = WebService(WebConfig(), client=client)
    try:
        page = await service.fetch("https://example.com/article")
    finally:
        await client.aclose()

    assert "Put Out The Sun" in page.title
    assert "симулятор" in page.text
    assert "Steam" in page.text
    assert not page.truncated


async def test_private_ip_is_blocked(monkeypatch) -> None:
    async def fake_resolve(host: str, port: int) -> list[str]:
        return ["127.0.0.1"]

    monkeypatch.setattr(web_module, "_resolve_host", fake_resolve)
    service = WebService(WebConfig())

    with pytest.raises(WebError, match="недопустимый адрес"):
        await service.fetch("http://localhost/secret")


async def test_redirect_to_private_ip_is_blocked(monkeypatch) -> None:
    async def fake_resolve(host: str, port: int) -> list[str]:
        return ["127.0.0.1"] if host == "internal.test" else ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", fake_resolve)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            302,
            headers={"location": "http://internal.test/secret"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = WebService(WebConfig(), client=client)
    try:
        with pytest.raises(WebError, match="недопустимый адрес"):
            await service.fetch("https://example.com/redirect")
    finally:
        await client.aclose()

    assert calls == 1


async def test_max_bytes(monkeypatch) -> None:
    async def fake_resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", fake_resolve)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            content=b"x" * 100,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = WebService(WebConfig(max_bytes=10), client=client)
    try:
        with pytest.raises(WebError, match="слишком большая"):
            await service.fetch("https://example.com/file")
    finally:
        await client.aclose()


async def test_non_html_content_type_is_rejected(monkeypatch) -> None:
    async def fake_resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", fake_resolve)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=b"%PDF",
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = WebService(WebConfig(), client=client)
    try:
        with pytest.raises(WebError, match="не на веб-страницу"):
            await service.fetch("https://example.com/file.pdf")
    finally:
        await client.aclose()


async def test_plain_text_page(monkeypatch) -> None:
    async def fake_resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(web_module, "_resolve_host", fake_resolve)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8"},
            content="Заголовок\nТекст статьи".encode(),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = WebService(WebConfig(), client=client)
    try:
        page = await service.fetch("https://example.com/plain.txt")
    finally:
        await client.aclose()

    assert page.text == "Заголовок\nТекст статьи"
    assert page.title == "example.com"
