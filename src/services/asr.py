from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import httpx

from src.config import VideoSummaryConfig
from src.utils.errors import ASRError, ASRTimeoutError

logger = logging.getLogger(__name__)

_RETRYABLE_STATUSES = {408, 429, 503, 504}


class _TransientASRError(ASRError):
    def __init__(self, reason: str, *, timeout: bool = False) -> None:
        super().__init__(reason)
        self.is_timeout = timeout


class ASRService:
    """Клиент DeepSeek Speech to Text: POST /v1/tools/asr."""

    def __init__(
        self,
        config: VideoSummaryConfig,
        *,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._api_key = api_key
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            self._endpoint = f"{base}/tools/asr"
        else:
            self._endpoint = f"{base}/v1/tools/asr"
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._config.asr_timeout_seconds, connect=10.0),
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def transcribe(self, path: Path) -> str:
        attempts = max(1, self._config.asr_retry_attempts)
        for attempt in range(1, attempts + 1):
            try:
                return await self._transcribe_once(path)
            except _TransientASRError as exc:
                if attempt >= attempts:
                    if exc.is_timeout:
                        raise ASRTimeoutError(exc.user_reason) from exc
                    raise ASRError(exc.user_reason) from exc
                delay = self._config.asr_retry_delay_sec * attempt
                logger.info(
                    "asr_retrying",
                    extra={
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "delay_sec": delay,
                        "reason": exc.user_reason,
                    },
                )
                if delay > 0:
                    await asyncio.sleep(delay)
        raise ASRError()

    async def _transcribe_once(self, path: Path) -> str:
        timeout = self._config.asr_timeout_seconds
        try:
            with path.open("rb") as file_handle:
                response = await asyncio.wait_for(
                    self._get_client().post(
                        self._endpoint,
                        files={"file": (path.name, file_handle, "audio/ogg")},
                        headers={"Authorization": f"Bearer {self._api_key}"},
                        timeout=timeout,
                    ),
                    timeout=timeout + 5.0,
                )
        except (TimeoutError, httpx.TimeoutException) as exc:
            logger.warning("asr_timeout", extra={"file": path.name})
            raise _TransientASRError(
                f"DeepSeek ASR не ответил за {timeout:g} сек",
                timeout=True,
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("asr_transport_error", exc_info=True)
            raise _TransientASRError("не удалось связаться с DeepSeek ASR") from exc
        except OSError as exc:
            logger.warning("asr_file_read_failed", extra={"file": path.name})
            raise ASRError("не удалось прочитать аудиофрагмент") from exc

        if response.status_code != 200:
            body_preview = response.text[:500] if response.text else ""
            logger.warning(
                "asr_http_error",
                extra={"status": response.status_code, "body": body_preview},
            )
            if response.status_code in {401, 403}:
                raise ASRError("ошибка авторизации DeepSeek ASR")
            if response.status_code == 413:
                raise ASRError("аудиофрагмент больше 8 МБ")
            if response.status_code == 400:
                raise ASRError("DeepSeek ASR не принял аудио")
            if response.status_code in _RETRYABLE_STATUSES:
                if response.status_code == 429:
                    reason = "DeepSeek ASR перегружен, попробуйте позже"
                elif response.status_code == 504:
                    reason = "DeepSeek ASR не успел распознать аудио"
                else:
                    reason = "DeepSeek ASR временно недоступен"
                raise _TransientASRError(
                    reason,
                    timeout=response.status_code == 504,
                )
            raise ASRError(f"ошибка DeepSeek ASR (HTTP {response.status_code})")

        try:
            data = response.json()
        except ValueError as exc:
            logger.warning(
                "asr_invalid_json",
                extra={"body": response.text[:300] if response.text else ""},
            )
            raise ASRError("некорректный ответ DeepSeek ASR") from exc

        text = data.get("text") if isinstance(data, dict) else None
        if not isinstance(text, str):
            logger.warning("asr_invalid_response", extra={"body": str(data)[:300]})
            raise ASRError("некорректный ответ DeepSeek ASR")
        return text.strip()
