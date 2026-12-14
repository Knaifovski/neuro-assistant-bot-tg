from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from pathlib import Path

from src.utils.errors import VisionError

logger = logging.getLogger(__name__)

_MAX_FRAME_SIDE = 512


async def extract_first_frame(
    data: bytes,
    *,
    temp_dir: Path,
    timeout_seconds: float,
    ffmpeg_path: str = "ffmpeg",
) -> bytes:
    """Извлекает первый кадр из видео/GIF через ffmpeg.

    Исходник пишется во временный подкаталог ``temp_dir`` и удаляется в любом
    случае. Кадр возвращается как PNG из stdout, без промежуточного файла.
    """

    if not data:
        raise VisionError("пустой файл для извлечения кадра")

    temp_dir.mkdir(parents=True, exist_ok=True)
    work_dir = temp_dir / f"frame-{uuid.uuid4().hex}"
    source_path = work_dir / "source.bin"

    try:
        work_dir.mkdir(parents=True, exist_ok=False)
        await asyncio.to_thread(source_path.write_bytes, data)

        command = [
            ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(source_path),
            "-frames:v",
            "1",
            "-vf",
            (
                f"scale={_MAX_FRAME_SIDE}:{_MAX_FRAME_SIDE}:"
                "force_original_aspect_ratio=decrease"
            ),
            "-an",
            "-sn",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ]

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            logger.error("ffmpeg_not_found", extra={"path": ffmpeg_path})
            raise VisionError("ffmpeg не установлен") from exc

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=timeout_seconds,
            )
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise VisionError(
                f"не удалось получить кадр за {timeout_seconds:g} сек"
            ) from exc
        except BaseException:
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise

        if process.returncode != 0:
            error_text = stderr.decode("utf-8", errors="replace").strip()
            logger.warning(
                "ffmpeg_frame_failed",
                extra={"returncode": process.returncode, "stderr": error_text[-1500:]},
            )
            raise VisionError("не удалось получить кадр")

        if not stdout:
            logger.warning("ffmpeg_frame_empty")
            raise VisionError("ffmpeg вернул пустой кадр")

        logger.debug("ffmpeg_frame_ok", extra={"frame_bytes": len(stdout)})
        return stdout
    finally:
        await asyncio.to_thread(shutil.rmtree, work_dir, True)
