from __future__ import annotations

import asyncio
import html as html_module
import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from charset_normalizer import from_bytes

from src.config import WebConfig
from src.utils.errors import WebError
from src.utils.text import truncate_text

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?)]}>»\"'"
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_ALLOWED_CONTENT_TYPES = {
    "text/html",
    "application/xhtml+xml",
    "text/plain",
}


def is_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname)


def extract_urls(text: str) -> list[str]:
    result: list[str] = []
    for match in _URL_RE.finditer(text or ""):
        raw = match.group(0).rstrip(_TRAILING_PUNCT)
        if is_http_url(raw) and raw not in result:
            result.append(raw)
    return result


def extract_first_url(text: str) -> str | None:
    urls = extract_urls(text)
    return urls[0] if urls else None


def _is_public_ip(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return False
    return address.is_global and not (
        address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    )


async def _resolve_host(host: str, port: int) -> list[str]:
    infos = await asyncio.to_thread(
        socket.getaddrinfo,
        host,
        port,
        type=socket.SOCK_STREAM,
    )
    return sorted({info[4][0] for info in infos})


@dataclass(frozen=True)
class WebPage:
    url: str
    final_url: str
    title: str
    text: str
    truncated: bool = False


class WebService:
    """Загружает веб-страницу и извлекает основной текст для LLM."""

    def __init__(
        self,
        config: WebConfig,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._config.timeout_seconds, connect=10.0),
                headers={
                    "User-Agent": self._config.user_agent,
                    "Accept": (
                        "text/html,application/xhtml+xml,text/plain;q=0.9,"
                        "*/*;q=0.1"
                    ),
                    "Accept-Language": "ru,en;q=0.8",
                },
                follow_redirects=False,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def fetch(self, url: str) -> WebPage:
        try:
            return await asyncio.wait_for(
                self._fetch(url),
                timeout=self._config.timeout_seconds,
            )
        except TimeoutError as exc:
            raise WebError("сайт не ответил вовремя") from exc

    async def _fetch(self, url: str) -> WebPage:
        current_url = url
        client = self._get_client()

        for _ in range(self._config.max_redirects + 1):
            await self._ensure_public_url(current_url)
            try:
                async with client.stream(
                    "GET",
                    current_url,
                    headers={"User-Agent": self._config.user_agent},
                    follow_redirects=False,
                ) as response:
                    if response.status_code in _REDIRECT_STATUSES:
                        location = response.headers.get("location")
                        if not location:
                            raise WebError("сайт вернул редирект без адреса")
                        current_url = urljoin(current_url, location)
                        continue

                    if response.status_code != 200:
                        raise WebError(f"сайт вернул HTTP {response.status_code}")

                    content_type = (
                        response.headers.get("content-type", "")
                        .split(";", 1)[0]
                        .strip()
                        .lower()
                    )
                    if content_type not in _ALLOWED_CONTENT_TYPES:
                        raise WebError("ссылка ведёт не на веб-страницу")

                    raw = await self._read_limited(response)
                    charset = response.charset_encoding
                    if not charset:
                        best = from_bytes(raw).best()
                        charset = best.encoding if best is not None else "utf-8"
                    text = raw.decode(charset or "utf-8", errors="replace")
                    return await self._build_page(
                        url=url,
                        final_url=str(response.url),
                        content_type=content_type,
                        decoded=text,
                    )
            except httpx.TimeoutException as exc:
                raise WebError("сайт не ответил вовремя") from exc
            except httpx.HTTPError as exc:
                logger.warning("web_transport_error", extra={"url": url}, exc_info=True)
                raise WebError("не удалось подключиться к сайту") from exc

        raise WebError("слишком много редиректов")

    async def _read_limited(self, response: httpx.Response) -> bytes:
        content_length = response.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self._config.max_bytes:
                    raise WebError("страница слишком большая")
            except ValueError:
                pass

        chunks: list[bytes] = []
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > self._config.max_bytes:
                raise WebError("страница слишком большая")
            chunks.append(chunk)
        return b"".join(chunks)

    async def _build_page(
        self,
        *,
        url: str,
        final_url: str,
        content_type: str,
        decoded: str,
    ) -> WebPage:
        if content_type == "text/plain":
            text = decoded.strip()
            title = urlparse(final_url).hostname or ""
            truncated = len(text) > self._config.max_chars
            text = truncate_text(text, self._config.max_chars)
        else:
            text, title = await asyncio.to_thread(
                self._extract_html,
                decoded,
                final_url,
            )
            if len(text) < self._config.min_text_chars:
                raise WebError("не удалось извлечь текст страницы")
            truncated = len(text) > self._config.max_chars
            text = truncate_text(text, self._config.max_chars)

        if not text:
            raise WebError("не удалось извлечь текст страницы")

        return WebPage(
            url=url,
            final_url=final_url,
            title=(title or urlparse(final_url).hostname or "")[:300],
            text=text,
            truncated=truncated,
        )

    @staticmethod
    def _extract_html(html: str, final_url: str) -> tuple[str, str]:
        try:
            text = trafilatura.extract(
                html,
                url=final_url,
                include_comments=False,
                include_tables=True,
                favor_recall=True,
            )
        except Exception:
            logger.debug("web_trafilatura_extract_failed", exc_info=True)
            text = None

        if not text:
            try:
                text = trafilatura.html2txt(html) or ""
            except Exception:
                logger.debug("web_html2txt_failed", exc_info=True)
                text = ""

        title = ""
        try:
            metadata = trafilatura.extract_metadata(html, default_url=final_url)
            if metadata is not None and metadata.title:
                title = str(metadata.title).strip()
        except Exception:
            logger.debug("web_metadata_extract_failed", exc_info=True)

        if not title:
            match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
            if match:
                title = html_module.unescape(re.sub(r"\s+", " ", match.group(1))).strip()

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text, title

    async def _ensure_public_url(self, url: str) -> None:
        try:
            parsed = urlparse(url)
        except ValueError as exc:
            raise WebError("недопустимый адрес") from exc

        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise WebError("недопустимый адрес")
        if parsed.username or parsed.password:
            raise WebError("недопустимый адрес")

        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as exc:
            raise WebError("недопустимый порт") from exc
        if port not in {80, 443}:
            raise WebError("недопустимый порт")

        host = parsed.hostname.lower()
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            raise WebError("недопустимый адрес")

        try:
            addresses = await _resolve_host(host, port)
        except OSError as exc:
            raise WebError("не удалось разрешить адрес") from exc

        if not addresses or any(not _is_public_ip(address) for address in addresses):
            raise WebError("недопустимый адрес")
