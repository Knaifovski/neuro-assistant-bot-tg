from __future__ import annotations

import json

import httpx
import pytest

from src.config import LLMConfig
from src.services.llm import LLMService, extract_split_marker, truncate_text
from src.utils.errors import LLMError, LLMTimeoutError


async def test_short_answer_is_truncated_and_uses_short_token_limit() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen["max_tokens"] = payload["max_tokens"]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "a" * 1000}}]},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        answer = await service.complete([{"role": "user", "content": "hi"}])
    finally:
        await client.aclose()

    assert seen["max_tokens"] == 450
    assert len(answer) == 600
    assert answer.endswith("…")


async def test_detailed_answer_uses_detailed_limits() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen["max_tokens"] = payload["max_tokens"]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "b" * 2000}}]},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        answer = await service.complete([{"role": "user", "content": "hi"}], detailed=True)
    finally:
        await client.aclose()

    assert seen["max_tokens"] == 900
    assert len(answer) == 1000


async def test_complete_with_reaction_extracts_marker_before_truncation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "a" * 700 + "\n[[react:🤣]]"}}
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        reply = await service.complete_with_reaction(
            [{"role": "user", "content": "hi"}]
        )
    finally:
        await client.aclose()

    assert reply.reaction == "🤣"
    assert len(reply.text) == 600
    assert "[[" not in reply.text


async def test_complete_with_reaction_drops_invalid_emoji_marker() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Ответ.\n[[react:😂]]"}}]},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        reply = await service.complete_with_reaction(
            [{"role": "user", "content": "hi"}]
        )
    finally:
        await client.aclose()

    assert reply.text == "Ответ."
    assert reply.reaction is None


async def test_complete_with_reaction_rejects_marker_only_answer() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "[[react:🔥]]"}}]},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        with pytest.raises(LLMError, match="пустой"):
            await service.complete_with_reaction(
                [{"role": "user", "content": "hi"}]
            )
    finally:
        await client.aclose()


async def test_complete_with_reaction_extracts_split_and_reaction_markers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                "Да, я додик.\n[[split]]\nА ты лох ебаный.\n[[react:🤣]]"
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        reply = await service.complete_with_reaction(
            [{"role": "user", "content": "ты додик"}]
        )
    finally:
        await client.aclose()

    assert reply.text == "Да, я додик."
    assert reply.followup == "А ты лох ебаный."
    assert reply.reaction == "🤣"


async def test_complete_short_splits_reply_and_truncates_parts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "a" * 700 + "\n[[split]]\n" + "b" * 700}}
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        reply = await service.complete_short(
            [{"role": "user", "content": "ты додик"}]
        )
    finally:
        await client.aclose()

    assert len(reply.text) == 600
    assert reply.followup is not None
    assert len(reply.followup) == 600
    assert "[[" not in reply.text
    assert "[[" not in reply.followup


def test_extract_split_marker() -> None:
    assert extract_split_marker("Да, я додик.\n[[split]]\nА ты лох ебаный.") == (
        "Да, я додик.",
        "А ты лох ебаный.",
    )
    assert extract_split_marker("Обычный ответ.") == ("Обычный ответ.", None)
    assert extract_split_marker("Раз [[ SPLIT ]] два") == ("Раз", "два")
    assert extract_split_marker("Текст\n[[split]]") == ("Текст", None)
    assert extract_split_marker("[[split]]\nПанч") == ("Панч", None)
    assert extract_split_marker("[[split]]") == ("", None)
    assert extract_split_marker("Раз [[split]] два [[split]] три") == (
        "Раз два три",
        None,
    )


async def test_complete_raw_does_not_truncate() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen["max_tokens"] = payload["max_tokens"]
        seen["temperature"] = payload["temperature"]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "x" * 900}}]},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        answer = await service.complete_raw(
            [{"role": "user", "content": "hi"}],
            max_tokens=500,
            temperature=0.1,
        )
    finally:
        await client.aclose()

    assert seen["max_tokens"] == 500
    assert seen["temperature"] == 0.1
    assert len(answer) == 900


async def test_http_error_maps_to_user_reason() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        with pytest.raises(LLMError, match="перегружен"):
            await service.complete([{"role": "user", "content": "hi"}])
    finally:
        await client.aclose()


async def test_timeout_maps_to_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(timeout_seconds=1), "key", client=client)
    try:
        with pytest.raises(LLMTimeoutError):
            await service.complete([{"role": "user", "content": "hi"}])
    finally:
        await client.aclose()


async def test_ping() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/models"
        return httpx.Response(200, json={"data": []})

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        assert await service.ping()
    finally:
        await client.aclose()


def test_truncate_text() -> None:
    assert truncate_text("short", 10) == "short"
    assert truncate_text("a" * 20, 10) == "aaaaaaaaa…"
    assert len(truncate_text("a" * 20, 1)) == 1


def test_truncate_text_prefers_sentence_boundary() -> None:
    text = "Первое предложение. Второе предложение, которое уже не влезает целиком."
    truncated = truncate_text(text, 35)

    assert len(truncated) <= 40
    assert truncated.endswith("…")
    assert "Первое предложение" in truncated
    assert "не влезает" not in truncated


def test_truncate_text_prefers_word_boundary() -> None:
    truncated = truncate_text("слово " * 30, 40)

    assert len(truncated) <= 40
    assert truncated.endswith("…")
    assert not truncated.endswith(" сло…")


async def test_complete_short_extracts_meme_marker() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Смешно.\n[[meme: кот в огне]]"}}
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        reply = await service.complete_short([{"role": "user", "content": "hi"}])
    finally:
        await client.aclose()

    assert reply.text == "Смешно."
    assert reply.meme == "кот в огне"
    assert reply.reaction is None
    assert "[[" not in reply.text


async def test_complete_short_extracts_meme_reaction_and_split_together() -> None:
    content = (
        "Первая часть [[react:🤣]]\n"
        "[[split]]\n"
        "Вторая часть\n"
        "[[meme: два кота делят еду]]"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        reply = await service.complete_short([{"role": "user", "content": "hi"}])
    finally:
        await client.aclose()

    assert reply.text == "Первая часть"
    assert reply.reaction == "🤣"
    assert reply.followup == "Вторая часть"
    assert reply.meme == "два кота делят еду"


async def test_complete_short_drops_multiple_meme_markers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Ответ.\n[[meme: a]]\n[[meme: b]]"
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        reply = await service.complete_short([{"role": "user", "content": "hi"}])
    finally:
        await client.aclose()

    assert reply.text == "Ответ."
    assert reply.meme is None


async def test_complete_short_rejects_meme_marker_only_answer() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "[[meme: кот в огне]]"}}
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="https://api.deepseek.com",
    )
    service = LLMService(LLMConfig(), "key", client=client)
    try:
        with pytest.raises(LLMError):
            await service.complete_short([{"role": "user", "content": "hi"}])
    finally:
        await client.aclose()
