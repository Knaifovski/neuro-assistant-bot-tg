from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any

import httpx

from src.config import VisionConfig
from src.utils.errors import VisionError
from src.utils.text import truncate_text

logger = logging.getLogger(__name__)


def detect_image_mime(image: bytes, default: str = "image/webp") -> str:
    """Определяет формат изображения по сигнатуре файла."""

    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image.startswith(b"GIF87a") or image.startswith(b"GIF89a"):
        return "image/gif"
    if len(image) >= 12 and image[:4] == b"RIFF" and image[8:12] == b"WEBP":
        return "image/webp"
    return default


class VisionService:
    """Клиент DeepSeek Vision для описания изображений."""

    def __init__(
        self,
        config: VisionConfig,
        api_key: str,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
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

    async def describe(self, image: bytes, *, mime_type: str = "image/webp") -> str:
        if not image:
            raise VisionError("пустой файл изображения")
        if len(image) > self._config.max_file_size_bytes:
            raise VisionError(
                f"изображение больше {self._config.max_file_size_kb} КБ"
            )

        normalized_mime = (mime_type or "image/webp").strip().lower()
        if not normalized_mime.startswith("image/"):
            normalized_mime = "image/webp"
        normalized_mime = detect_image_mime(image, normalized_mime)
        encoded = base64.b64encode(image).decode("ascii")
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._config.prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{normalized_mime};base64,{encoded}",
                                "detail": self._config.detail,
                            },
                        },
                    ],
                }
            ],
            "temperature": 0.1,
            "max_tokens": self._config.max_output_tokens,
            "stream": False,
            # deepseek-flash включает reasoning по умолчанию. Для короткого описания
            # картинки он только съедает max_tokens и иногда оставляет content пустым.
            "thinking": {"type": "disabled"},
        }

        try:
            response = await asyncio.wait_for(
                self._get_client().post("/chat/completions", json=payload),
                timeout=self._config.timeout_seconds,
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise VisionError(
                f"Vision не ответил за {self._config.timeout_seconds:g} сек"
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("vision_transport_error", exc_info=True)
            raise VisionError("не удалось связаться с Vision") from exc

        if response.status_code != 200:
            body_preview = response.text[:500] if response.text else ""
            logger.warning(
                "vision_http_error",
                extra={"status": response.status_code, "body": body_preview},
            )
            if response.status_code in {401, 403}:
                raise VisionError("ошибка авторизации Vision")
            if response.status_code == 429:
                raise VisionError("Vision перегружен, попробуйте позже")
            raise VisionError(f"ошибка Vision (HTTP {response.status_code})")

        try:
            data = response.json()
        except ValueError as exc:
            logger.warning("vision_invalid_json", extra={"body": response.text[:500]})
            raise VisionError("некорректный ответ Vision") from exc

        if not isinstance(data, dict):
            raise VisionError("некорректный ответ Vision")

        try:
            content = data["choices"][0]["message"]["content"]
            finish_reason = data["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            logger.warning("vision_invalid_response", extra={"body": str(data)[:500]})
            raise VisionError("некорректный ответ Vision") from exc

        if not isinstance(content, str) or not content.strip():
            logger.warning(
                "vision_empty_response",
                extra={"finish_reason": finish_reason, "body": str(data)[:500]},
            )
            raise VisionError("Vision вернул пустой ответ")

        description = truncate_text(content.strip(), self._config.max_description_chars)
        logger.debug(
            "vision_completed",
            extra={
                "model": self._config.model,
                "image_bytes": len(image),
                "chars": len(description),
            },
        )
        return description
