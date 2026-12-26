from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from src.config import LLMConfig
from src.services.memes import extract_meme_marker
from src.services.reactions import extract_reaction_marker
from src.utils.errors import LLMError, LLMTimeoutError
from src.utils.text import truncate_text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMReply:
    text: str
    reaction: str | None = None
    followup: str | None = None
    meme: str | None = None


_SPLIT_MARKER_RE = re.compile(r"\[\[\s*split\s*\]\]", re.IGNORECASE)


def extract_split_marker(text: str) -> tuple[str, str | None]:
    """Делит короткий ответ на две реплики по маркеру [[split]].

    Возвращает первую часть и вторую (или None). Маркеры вырезаются в любом случае:
    если маркер не один или одна из частей пустая, остаётся одно сообщение.
    """

    raw = text or ""
    matches = list(_SPLIT_MARKER_RE.finditer(raw))
    if not matches:
        return raw.strip(), None
    if len(matches) == 1:
        first = raw[: matches[0].start()].strip()
        second = raw[matches[0].end() :].strip()
        if first and second:
            return first, second
        return first or second, None
    cleaned = _SPLIT_MARKER_RE.sub("", raw)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), None


class LLMService:
    """Клиент OpenAI-совместимого API DeepSeek."""

    def __init__(
        self,
        config: LLMConfig,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._api_key = api_key
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._config.base_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(self._config.timeout_seconds, connect=10.0),
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def ping(self) -> bool:
        """Дешёвая проверка доступности API для /health."""

        try:
            response = await asyncio.wait_for(
                self._get_client().get("/models", timeout=min(5.0, self._config.timeout_seconds)),
                timeout=min(5.5, self._config.timeout_seconds + 0.5),
            )
            return response.status_code == 200
        except Exception:
            logger.debug("llm_ping_failed", exc_info=True)
            return False

    async def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await asyncio.wait_for(
                self._get_client().post("/chat/completions", json=payload),
                timeout=self._config.timeout_seconds,
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LLMTimeoutError(
                f"LLM не ответил за {self._config.timeout_seconds:g} сек"
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("llm_transport_error", exc_info=True)
            raise LLMError("не удалось связаться с LLM") from exc

        if response.status_code != 200:
            body_preview = response.text[:500] if response.text else ""
            logger.warning(
                "llm_http_error",
                extra={"status": response.status_code, "body": body_preview},
            )
            if response.status_code in {401, 403}:
                raise LLMError("ошибка авторизации LLM")
            if response.status_code == 429:
                raise LLMError("LLM перегружен, попробуйте позже")
            raise LLMError(f"ошибка LLM (HTTP {response.status_code})")

        try:
            data = response.json()
        except ValueError as exc:
            logger.warning("llm_invalid_json", extra={"body": response.text[:500]})
            raise LLMError("некорректный ответ LLM") from exc

        if not isinstance(data, dict):
            raise LLMError("некорректный ответ LLM")
        return data

    async def _complete_content(
        self,
        messages: list[dict[str, str]],
        *,
        detailed: bool,
    ) -> tuple[str, int, int]:
        max_tokens = (
            self._config.max_output_tokens_detailed
            if detailed
            else self._config.max_output_tokens_short
        )
        char_limit = (
            self._config.detailed_char_limit if detailed else self._config.short_char_limit
        )
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        data = await self._post_chat(payload)
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            logger.warning("llm_invalid_response", extra={"body": str(data)[:500]})
            raise LLMError("некорректный ответ LLM") from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM вернул пустой ответ")

        if finish_reason == "length":
            logger.warning(
                "llm_response_hit_token_limit",
                extra={"detailed": detailed, "max_tokens": max_tokens},
            )
        return content, char_limit, max_tokens

    def _finalize_answer(
        self,
        content: str,
        *,
        char_limit: int,
        max_tokens: int,
        detailed: bool,
        has_reaction: bool | None = None,
    ) -> str:
        answer = truncate_text(content, char_limit)
        if len(content.strip()) > char_limit:
            logger.info(
                "llm_answer_char_truncated",
                extra={
                    "detailed": detailed,
                    "original_chars": len(content.strip()),
                    "limit": char_limit,
                },
            )
        extra: dict[str, Any] = {
            "detailed": detailed,
            "chars": len(answer),
            "max_tokens": max_tokens,
        }
        if has_reaction is not None:
            extra["has_reaction"] = has_reaction
        logger.debug("llm_completed", extra=extra)
        return answer

    async def complete(self, messages: list[dict[str, str]], *, detailed: bool = False) -> str:
        content, char_limit, max_tokens = await self._complete_content(
            messages,
            detailed=detailed,
        )
        return self._finalize_answer(
            content,
            char_limit=char_limit,
            max_tokens=max_tokens,
            detailed=detailed,
        )

    def _parse_short_reply(
        self,
        content: str,
        *,
        char_limit: int,
        max_tokens: int,
        detailed: bool,
    ) -> LLMReply:
        clean_text, reaction = extract_reaction_marker(content)
        clean_text, meme = extract_meme_marker(clean_text)
        first, followup = extract_split_marker(clean_text)
        if not first and followup:
            first, followup = followup, None
        if not first:
            raise LLMError("LLM вернул пустой ответ")
        answer = self._finalize_answer(
            first,
            char_limit=char_limit,
            max_tokens=max_tokens,
            detailed=detailed,
            has_reaction=reaction is not None,
        )
        followup_answer: str | None = None
        if followup:
            followup_answer = self._finalize_answer(
                followup,
                char_limit=char_limit,
                max_tokens=max_tokens,
                detailed=detailed,
            )
        return LLMReply(
            text=answer,
            reaction=reaction,
            followup=followup_answer,
            meme=meme,
        )

    async def complete_short(self, messages: list[dict[str, str]]) -> LLMReply:
        """Короткий ответ диалога с разбором маркеров [[react:...]] и [[split]]."""

        content, char_limit, max_tokens = await self._complete_content(
            messages,
            detailed=False,
        )
        return self._parse_short_reply(
            content,
            char_limit=char_limit,
            max_tokens=max_tokens,
            detailed=False,
        )

    async def complete_with_reaction(
        self,
        messages: list[dict[str, str]],
        *,
        detailed: bool = False,
    ) -> LLMReply:
        content, char_limit, max_tokens = await self._complete_content(
            messages,
            detailed=detailed,
        )
        return self._parse_short_reply(
            content,
            char_limit=char_limit,
            max_tokens=max_tokens,
            detailed=detailed,
        )

    async def complete_raw(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 500,
        temperature: float = 0.1,
        model: str | None = None,
        thinking_disabled: bool = False,
    ) -> str:
        """Ответ без обрезки — для служебных JSON-запросов (ранжирование)."""

        payload: dict[str, Any] = {
            "model": model or self._config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if thinking_disabled:
            payload["thinking"] = {"type": "disabled"}
        data = await self._post_chat(payload)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            logger.warning("llm_invalid_response", extra={"body": str(data)[:500]})
            raise LLMError("некорректный ответ LLM") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM вернул пустой ответ")
        return content.strip()
