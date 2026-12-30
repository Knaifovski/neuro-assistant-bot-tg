from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.config import MediaConfig
from src.utils.errors import (
    MediaError,
    MediaTimeoutError,
    MediaTooLargeError,
)

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_PROGRESS_RE = re.compile(
    r"(?:PROGRESS\s*[: ]\s*|\[download\]\s+)(\d+(?:\.\d+)?)%",
    re.IGNORECASE,
)
_TRAILING_PUNCT = ".,;:!?)]}>»\"'"
_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}
_AUDIO_EXTENSIONS = {".webm", ".m4a", ".mp3", ".opus", ".ogg", ".aac", ".wav", ".mp4"}
_IGNORED_EXTENSIONS = {".part", ".ytdl", ".temp", ".json", ".jpg", ".jpeg", ".webp", ".png", ".txt"}
_AUDIO_ESTIMATE_BYTES = 5 * 1024 * 1024

_YOUTUBE_DOMAINS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
_INSTAGRAM_DOMAINS = ("instagram.com", "instagr.am")
_RUTUBE_DOMAINS = ("rutube.ru",)
_TIKTOK_DOMAINS = ("tiktok.com",)
_FALLBACK_VIDEO_DOMAINS = (*_RUTUBE_DOMAINS, *_TIKTOK_DOMAINS)
_SUPPORTED_VIDEO_DOMAINS = (
    *_YOUTUBE_DOMAINS,
    *_INSTAGRAM_DOMAINS,
    *_FALLBACK_VIDEO_DOMAINS,
)


def _host_matches(host: str, domain: str) -> bool:
    host = (host or "").lower().rstrip(".")
    return host == domain or host.endswith(f".{domain}")


def _url_matches_domains(url: str, domains: Sequence[str]) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.hostname or ""
    return any(_host_matches(host, domain) for domain in domains)


def is_supported_url(url: str) -> bool:
    return _url_matches_domains(url, _SUPPORTED_VIDEO_DOMAINS)


def is_fallback_video_url(url: str) -> bool:
    """Rutube/TikTok: пробуем видео, при неудаче ссылка читается как веб-страница."""

    return _url_matches_domains(url, _FALLBACK_VIDEO_DOMAINS)


def extract_supported_url(text: str) -> str | None:
    for match in _URL_RE.finditer(text or ""):
        raw = match.group(0).rstrip(_TRAILING_PUNCT)
        if is_supported_url(raw):
            return raw
    return None


def _format_size(fmt: dict[str, Any]) -> int | None:
    for key in ("filesize", "filesize_approx"):
        value = fmt.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return None


def _tbr(fmt: dict[str, Any]) -> float:
    for key in ("tbr", "abr", "vbr"):
        value = fmt.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _height(fmt: dict[str, Any]) -> int:
    value = fmt.get("height")
    return int(value) if isinstance(value, (int, float)) else 0


def _width(fmt: dict[str, Any]) -> int:
    value = fmt.get("width")
    return int(value) if isinstance(value, (int, float)) else 0


def _is_video(fmt: dict[str, Any]) -> bool:
    vcodec = fmt.get("vcodec")
    if vcodec == "none":
        return False
    if vcodec not in (None, ""):
        return True
    # У части extractor'ов vcodec отсутствует, но height/width указывают на видео.
    return _height(fmt) > 0


def _is_audio_only(fmt: dict[str, Any]) -> bool:
    if _is_video(fmt):
        return False
    acodec = fmt.get("acodec")
    return acodec not in (None, "", "none") or str(fmt.get("ext", "")).lower() in {
        "m4a",
        "mp3",
        "opus",
        "ogg",
        "webm",
    }


def _fits_max_dimension(fmt: dict[str, Any], max_height: int) -> bool:
    height = _height(fmt)
    width = _width(fmt)
    if height <= 0:
        return False
    # Для вертикальных видео (Shorts/Reels) Telegram и YouTube задают height
    # как длинную сторону, поэтому 720p может иметь height=1280, width=720.
    return height <= max_height or (0 < width <= max_height)


def _is_combined(fmt: dict[str, Any]) -> bool:
    return _is_video(fmt) and fmt.get("acodec") not in (None, "", "none")


def _normalize_language(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    code = value.strip().lower().replace("_", "-")
    return code.split("-", 1)[0] if code else ""


def _format_note(fmt: dict[str, Any]) -> str:
    value = fmt.get("format_note")
    return str(value).lower() if isinstance(value, str) else ""


def _language_preference(fmt: dict[str, Any]) -> float | None:
    value = fmt.get("language_preference")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _is_descriptive_audio(fmt: dict[str, Any]) -> bool:
    preference = _language_preference(fmt)
    if preference is not None and preference <= -10:
        return True
    if "descriptive" in _format_note(fmt):
        return True
    language = fmt.get("language")
    return isinstance(language, str) and language.strip().lower().endswith("-desc")


def _is_original_audio(fmt: dict[str, Any], info: dict[str, Any]) -> bool:
    preference = _language_preference(fmt)
    if preference is not None and preference >= 10:
        return True
    if "original" in _format_note(fmt):
        return True
    if preference is not None:
        return False
    video_language = _normalize_language(info.get("language"))
    audio_language = _normalize_language(fmt.get("language"))
    return bool(video_language) and video_language == audio_language


def _preferred_language_index(
    fmt: dict[str, Any], preferred_languages: Sequence[str]
) -> int | None:
    audio_language = _normalize_language(fmt.get("language"))
    if not audio_language:
        return None
    for index, preferred in enumerate(preferred_languages):
        if audio_language == _normalize_language(preferred):
            return index
    return None


def _audio_language_rank(
    fmt: dict[str, Any],
    info: dict[str, Any],
    preferred_languages: Sequence[str],
) -> tuple[int, int]:
    """Приоритет дорожки: original > preferred > default > others > descriptive."""
    if _is_descriptive_audio(fmt):
        return (0, 0)
    if _is_original_audio(fmt, info):
        return (4, 0)
    preferred_index = _preferred_language_index(fmt, preferred_languages)
    if preferred_index is not None:
        return (3, -preferred_index)
    preference = _language_preference(fmt)
    if (preference is not None and preference >= 5) or "(default)" in _format_note(fmt):
        return (2, 0)
    return (1, int(preference) if preference is not None else -1)


def _best_audio(
    formats: list[dict[str, Any]],
    info: dict[str, Any],
    preferred_languages: Sequence[str],
) -> dict[str, Any] | None:
    audios = [fmt for fmt in formats if _is_audio_only(fmt)]
    if not audios:
        return None

    def score(
        fmt: dict[str, Any],
    ) -> tuple[tuple[int, int], int, float, int]:
        ext = str(fmt.get("ext", "")).lower()
        return (
            _audio_language_rank(fmt, info, preferred_languages),
            1 if ext in {"m4a", "mp4"} else 0,
            _tbr(fmt),
            _format_size(fmt) or 0,
        )

    return max(audios, key=score)


def _fallback_selector(max_height: int) -> str:
    return (
        f"bv*[height<={max_height}]+ba/"
        f"b[height<={max_height}]/"
        "b"
    )


@dataclass(frozen=True)
class FormatSelection:
    selector: str
    video: dict[str, Any] | None
    audio: dict[str, Any] | None
    estimated_size: int | None


def select_audio_selector(
    info: dict[str, Any],
    *,
    preferred_audio_languages: Sequence[str] = ("ru",),
) -> str:
    """Селектор только аудиодорожки с тем же приоритетом языков, что и у видео."""

    raw_formats = info.get("formats") or []
    formats = [
        fmt
        for fmt in raw_formats
        if isinstance(fmt, dict) and fmt.get("url")
    ]
    if not formats and info.get("url"):
        formats = [info]
    audio = _best_audio(formats, info, preferred_audio_languages)
    if audio is not None:
        format_id = str(audio.get("format_id") or "")
        if format_id:
            return format_id
    return "bestaudio/best"


def select_format(
    info: dict[str, Any],
    *,
    max_height: int,
    max_bytes: int,
    preferred_audio_languages: Sequence[str] = ("ru",),
) -> FormatSelection:
    """Подбирает формат до скачивания, чтобы отсечь заведомо большие видео."""

    raw_formats = info.get("formats") or []
    formats = [
        fmt
        for fmt in raw_formats
        if isinstance(fmt, dict) and fmt.get("url")
    ]
    if not formats and info.get("url"):
        formats = [info]

    videos = [
        fmt
        for fmt in formats
        if _is_video(fmt) and _fits_max_dimension(fmt, max_height)
    ]
    if not videos:
        # Нет пригодных метаданных — пробуем универсальный селектор,
        # фактический размер проверит --max-filesize и пост-проверка.
        return FormatSelection(_fallback_selector(max_height), None, None, None)

    audio = _best_audio(formats, info, preferred_audio_languages)
    audio_size = _format_size(audio) if audio is not None else 0
    if audio is not None and audio_size is None:
        audio_size = _AUDIO_ESTIMATE_BYTES
    audio_rank = (
        _audio_language_rank(audio, info, preferred_audio_languages)
        if audio is not None
        else (1, -1)
    )

    candidates: list[tuple[dict[str, Any], int | None, bool, tuple[int, int]]] = []
    for fmt in videos:
        combined = _is_combined(fmt)
        video_size = _format_size(fmt)
        if combined:
            total = video_size
            rank = _audio_language_rank(fmt, info, preferred_audio_languages)
        elif audio is None:
            continue
        elif video_size is not None:
            total = video_size + audio_size
            rank = audio_rank
        else:
            total = None
            rank = audio_rank
        candidates.append((fmt, total, combined, rank))

    if not candidates:
        return FormatSelection(_fallback_selector(max_height), None, None, None)

    known = [item for item in candidates if item[1] is not None]
    fitting = [item for item in known if item[1] is not None and item[1] <= max_bytes]

    if fitting:
        chosen = max(
            fitting,
            key=lambda item: (item[3], _height(item[0]), _tbr(item[0])),
        )
    else:
        unknown = [item for item in candidates if item[1] is None]
        if unknown:
            chosen = max(
                unknown,
                key=lambda item: (item[3], _height(item[0]), _tbr(item[0])),
            )
        else:
            raise MediaTooLargeError(
                f"видео больше {max_bytes // (1024 * 1024)} МБ"
            )

    video_fmt, estimated_size, combined, _ = chosen
    format_id = str(video_fmt.get("format_id") or "")
    if not format_id:
        return FormatSelection(_fallback_selector(max_height), video_fmt, audio, estimated_size)

    if combined:
        selector = format_id
        selected_audio = None
    else:
        audio_id = str(audio.get("format_id") or "") if audio is not None else ""
        if not audio_id:
            return FormatSelection(_fallback_selector(max_height), video_fmt, audio, estimated_size)
        selector = f"{format_id}+{audio_id}"
        selected_audio = audio

    return FormatSelection(selector, video_fmt, selected_audio, estimated_size)


@dataclass(frozen=True)
class MediaInfo:
    url: str
    title: str
    duration: int | None
    width: int | None
    height: int | None
    selector: str


@dataclass(frozen=True)
class DownloadedMedia:
    path: Path
    title: str
    duration: int | None
    width: int | None
    height: int | None

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size


@dataclass(frozen=True)
class DownloadedAudioTrack:
    path: Path
    title: str
    duration: int | None

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size


ProgressCallback = Callable[[float], Awaitable[None]]


class MediaService:
    """yt-dlp через subprocess: жёсткий таймаут, kill, прогресс и cleanup."""

    def __init__(self, config: MediaConfig) -> None:
        self._config = config
        self._version: str | None = None
        self._cookies_warned = False

    @property
    def temp_dir(self) -> Path:
        return self._config.temp_dir

    def _base_command(self) -> list[str]:
        command = [
            self._config.ytdlp_path,
            "--no-warnings",
            "--no-playlist",
            "--socket-timeout",
            "30",
            "--retries",
            "3",
            "--fragment-retries",
            "3",
        ]
        if self._config.cookies_file:
            cookies_path = Path(self._config.cookies_file)
            if cookies_path.is_file():
                command.extend(["--cookies", str(cookies_path)])
            elif not self._cookies_warned:
                logger.warning(
                    "cookies_file_missing",
                    extra={"path": str(cookies_path)},
                )
                self._cookies_warned = True
        if self._config.js_runtimes.strip():
            command.extend(["--js-runtimes", self._config.js_runtimes.strip()])
        command.extend(self._config.extra_args)
        return command

    async def version(self) -> str:
        if self._version is not None:
            return self._version
        try:
            process = await asyncio.create_subprocess_exec(
                self._config.ytdlp_path,
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                output, _ = await asyncio.wait_for(process.communicate(), timeout=10.0)
            except TimeoutError:
                process.kill()
                await process.wait()
                raise
            except BaseException:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
                raise
            if process.returncode == 0:
                text = output.decode("utf-8", errors="replace").strip()
                self._version = text.splitlines()[0] if text else "неизвестно"
            else:
                self._version = "недоступен"
        except Exception:
            logger.warning("ytdlp_version_check_failed", exc_info=True)
            self._version = "недоступен"
        return self._version

    async def cleanup_temp_dir(self) -> None:
        self._config.temp_dir.mkdir(parents=True, exist_ok=True)
        removed = 0
        for item in self._config.temp_dir.iterdir():
            try:
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
                removed += 1
            except OSError:
                logger.warning("temp_cleanup_failed", extra={"path": str(item)}, exc_info=True)
        if removed:
            logger.info("temp_cleanup_done", extra={"removed": removed})

    async def _run_capture(self, command: list[str], *, timeout: float) -> str:
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            logger.error("ytdlp_not_found", extra={"path": self._config.ytdlp_path})
            raise MediaError("yt-dlp не установлен") from exc

        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise MediaTimeoutError("не удалось получить информацию о видео вовремя") from exc
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise

        if process.returncode != 0:
            error_text = stderr.decode("utf-8", errors="replace").strip()
            logger.warning(
                "ytdlp_probe_failed",
                extra={
                    "returncode": process.returncode,
                    "stderr": error_text[-1500:],
                    "url_args": command[-1],
                },
            )
            raise MediaError("не удалось получить информацию о видео")

        return stdout.decode("utf-8", errors="replace")

    @staticmethod
    def _parse_probe_output(raw: str) -> dict[str, Any]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # На случай предупреждений/мусора перед JSON.
            data = None
            for line in reversed(raw.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
            if data is None:
                raise MediaError("не удалось разобрать ответ yt-dlp")

        if not isinstance(data, dict):
            raise MediaError("не удалось разобрать ответ yt-dlp")

        if data.get("_type") in {"playlist", "multi_video"}:
            entries = data.get("entries") or []
            first = next((entry for entry in entries if isinstance(entry, dict)), None)
            if first is None:
                raise MediaError("плейлист не содержит видео")
            data = first

        return data

    async def _probe_raw(self, url: str) -> dict[str, Any]:
        command = self._base_command() + [
            "--dump-single-json",
            "--skip-download",
            url,
        ]
        raw = await self._run_capture(command, timeout=self._config.probe_timeout_seconds)
        info = self._parse_probe_output(raw)
        if info.get("is_live"):
            raise MediaError("прямые трансляции не поддерживаются")
        return info

    @staticmethod
    def _metadata(info: dict[str, Any]) -> tuple[str, int | None]:
        title_raw = info.get("title") or info.get("description") or "Видео"
        title = " ".join(str(title_raw).split()) or "Видео"
        duration_raw = info.get("duration")
        duration = int(duration_raw) if isinstance(duration_raw, (int, float)) else None
        return title, duration

    async def probe(self, url: str) -> MediaInfo:
        info = await self._probe_raw(url)

        selection = select_format(
            info,
            max_height=self._config.max_height,
            max_bytes=self._config.max_file_size_bytes,
            preferred_audio_languages=self._config.preferred_audio_languages,
        )

        title, duration = self._metadata(info)

        selected = selection.video or info
        width = _width(selected) or _width(info) or None
        height = _height(selected) or _height(info) or None

        logger.info(
            "media_probe_ok",
            extra={
                "duration": duration,
                "width": width,
                "height": height,
                "selector": selection.selector,
                "estimated_size": selection.estimated_size,
            },
        )

        return MediaInfo(
            url=url,
            title=title,
            duration=duration,
            width=width,
            height=height,
            selector=selection.selector,
        )

    async def probe_audio(self, url: str) -> MediaInfo:
        info = await self._probe_raw(url)
        title, duration = self._metadata(info)
        selector = select_audio_selector(
            info,
            preferred_audio_languages=self._config.preferred_audio_languages,
        )
        logger.info(
            "media_probe_audio_ok",
            extra={
                "duration": duration,
                "selector": selector,
            },
        )
        return MediaInfo(
            url=url,
            title=title,
            duration=duration,
            width=None,
            height=None,
            selector=selector,
        )

    async def download(
        self,
        info: MediaInfo,
        *,
        progress: ProgressCallback | None = None,
    ) -> DownloadedMedia:
        temp_dir = self._config.temp_dir
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            free_bytes = shutil.disk_usage(temp_dir).free
        except OSError:
            free_bytes = 0
        if free_bytes and free_bytes < self._config.max_file_size_bytes + 128 * 1024 * 1024:
            raise MediaError("недостаточно свободного места на диске")

        work_dir = temp_dir / uuid.uuid4().hex
        work_dir.mkdir(parents=True, exist_ok=True)
        output_template = str(work_dir / "%(id)s.%(ext)s")

        command = self._base_command() + [
            "--newline",
            "--progress",
            "--progress-template",
            "download:PROGRESS:%(progress._percent_str)s",
            "--merge-output-format",
            "mp4",
            "--max-filesize",
            str(self._config.max_file_size_bytes),
            "-f",
            info.selector,
            "-o",
            output_template,
            info.url,
        ]

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except FileNotFoundError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            logger.error("ytdlp_not_found", extra={"path": self._config.ytdlp_path})
            raise MediaError("yt-dlp не установлен") from exc

        output_tail: list[str] = []

        async def pump() -> None:
            assert process.stdout is not None
            while True:
                raw_line = await process.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                output_tail.append(line)
                if len(output_tail) > 40:
                    output_tail.pop(0)
                match = _PROGRESS_RE.search(line)
                if match and progress is not None:
                    try:
                        await progress(min(100.0, float(match.group(1))))
                    except Exception:
                        logger.debug("media_progress_callback_failed", exc_info=True)
            await process.wait()

        try:
            try:
                await asyncio.wait_for(pump(), timeout=self._config.timeout_seconds)
            except TimeoutError as exc:
                process.kill()
                await process.wait()
                raise MediaTimeoutError(
                    f"скачивание видео превысило {self._config.timeout_seconds:g} сек"
                ) from exc
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            shutil.rmtree(work_dir, ignore_errors=True)
            raise

        if process.returncode != 0:
            tail = "\n".join(output_tail[-20:])
            logger.warning(
                "ytdlp_download_failed",
                extra={"returncode": process.returncode, "output": tail[-2000:]},
            )
            shutil.rmtree(work_dir, ignore_errors=True)
            lowered = tail.lower()
            if "max-filesize" in lowered or "larger than" in lowered or "too large" in lowered:
                raise MediaTooLargeError(
                    f"видео больше {self._config.max_file_size_mb} МБ"
                )
            raise MediaError("не удалось скачать видео")

        downloaded_path = self._pick_downloaded_file(work_dir)
        if downloaded_path is None:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise MediaError("yt-dlp не создал видеофайл")

        actual_size = downloaded_path.stat().st_size
        if actual_size > self._config.max_file_size_bytes:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise MediaTooLargeError(
                f"видео больше {self._config.max_file_size_mb} МБ"
            )

        logger.info(
            "media_download_ok",
            extra={"size_bytes": actual_size, "file": downloaded_path.name},
        )

        return DownloadedMedia(
            path=downloaded_path,
            title=info.title,
            duration=info.duration,
            width=info.width,
            height=info.height,
        )

    @staticmethod
    def _pick_downloaded_file(work_dir: Path) -> Path | None:
        files = [
            item
            for item in work_dir.rglob("*")
            if item.is_file()
            and item.suffix.lower() not in _IGNORED_EXTENSIONS
            and not item.name.endswith((".part", ".ytdl", ".temp"))
        ]
        if not files:
            return None

        video_files = [item for item in files if item.suffix.lower() in _VIDEO_EXTENSIONS]
        candidates = video_files or files
        return max(candidates, key=lambda item: item.stat().st_size)

    @staticmethod
    def _pick_audio_download_file(work_dir: Path) -> Path | None:
        files = [
            item
            for item in work_dir.rglob("*")
            if item.is_file()
            and item.suffix.lower() not in _IGNORED_EXTENSIONS
            and not item.name.endswith((".part", ".ytdl", ".temp"))
        ]
        if not files:
            return None
        audio_files = [item for item in files if item.suffix.lower() in _AUDIO_EXTENSIONS]
        candidates = audio_files or files
        return max(candidates, key=lambda item: item.stat().st_size)

    async def download_audio(
        self,
        info: MediaInfo,
        *,
        max_bytes: int | None = None,
        timeout_seconds: float | None = None,
        progress: ProgressCallback | None = None,
    ) -> DownloadedAudioTrack:
        """Скачивает только аудиодорожку (без видео) для распознавания речи."""

        limit_bytes = max_bytes or self._config.max_file_size_bytes
        timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else self._config.timeout_seconds
        )
        temp_dir = self._config.temp_dir
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            free_bytes = shutil.disk_usage(temp_dir).free
        except OSError:
            free_bytes = 0
        if free_bytes and free_bytes < limit_bytes + 128 * 1024 * 1024:
            raise MediaError("недостаточно свободного места на диске")

        work_dir = temp_dir / uuid.uuid4().hex
        work_dir.mkdir(parents=True, exist_ok=True)
        output_template = str(work_dir / "%(id)s.%(ext)s")

        command = self._base_command() + [
            "--newline",
            "--progress",
            "--progress-template",
            "download:PROGRESS:%(progress._percent_str)s",
            "--max-filesize",
            str(limit_bytes),
            "-f",
            info.selector or "bestaudio/best",
            "-o",
            output_template,
            info.url,
        ]

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except FileNotFoundError as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            logger.error("ytdlp_not_found", extra={"path": self._config.ytdlp_path})
            raise MediaError("yt-dlp не установлен") from exc

        output_tail: list[str] = []

        async def pump() -> None:
            assert process.stdout is not None
            while True:
                raw_line = await process.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                output_tail.append(line)
                if len(output_tail) > 40:
                    output_tail.pop(0)
                match = _PROGRESS_RE.search(line)
                if match and progress is not None:
                    try:
                        await progress(min(100.0, float(match.group(1))))
                    except Exception:
                        logger.debug("media_progress_callback_failed", exc_info=True)
            await process.wait()

        try:
            try:
                await asyncio.wait_for(pump(), timeout=timeout)
            except TimeoutError as exc:
                process.kill()
                await process.wait()
                raise MediaTimeoutError(
                    f"скачивание аудио превысило {timeout:g} сек"
                ) from exc
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            shutil.rmtree(work_dir, ignore_errors=True)
            raise

        if process.returncode != 0:
            tail = "\n".join(output_tail[-20:])
            logger.warning(
                "ytdlp_audio_download_failed",
                extra={"returncode": process.returncode, "output": tail[-2000:]},
            )
            shutil.rmtree(work_dir, ignore_errors=True)
            lowered = tail.lower()
            if "max-filesize" in lowered or "larger than" in lowered or "too large" in lowered:
                raise MediaTooLargeError(
                    f"аудио больше {limit_bytes // (1024 * 1024)} МБ"
                )
            raise MediaError("не удалось скачать аудио")

        downloaded_path = self._pick_audio_download_file(work_dir)
        if downloaded_path is None:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise MediaError("yt-dlp не создал аудиофайл")

        actual_size = downloaded_path.stat().st_size
        if actual_size > limit_bytes:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise MediaTooLargeError(
                f"аудио больше {limit_bytes // (1024 * 1024)} МБ"
            )

        logger.info(
            "media_audio_download_ok",
            extra={"size_bytes": actual_size, "file": downloaded_path.name},
        )
        return DownloadedAudioTrack(
            path=downloaded_path,
            title=info.title,
            duration=info.duration,
        )

    async def cleanup(self, work_dir: Path) -> None:
        try:
            resolved = work_dir.resolve()
            temp_resolved = self._config.temp_dir.resolve()
            if resolved == temp_resolved or temp_resolved not in resolved.parents:
                logger.warning("media_cleanup_refused", extra={"path": str(work_dir)})
                return
        except OSError:
            return
        await asyncio.to_thread(shutil.rmtree, work_dir, True)
