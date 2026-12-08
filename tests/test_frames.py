from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.services.frames import extract_first_frame
from src.utils.errors import VisionError


class FakeProcess:
    def __init__(
        self,
        *,
        stdout: bytes = b"\x89PNG\r\n\x1a\nframe",
        stderr: bytes = b"",
        returncode: int = 0,
        delay: float = 0.0,
    ) -> None:
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.delay = delay
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.stdout, self.stderr

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return self.returncode


def _patch_exec(monkeypatch, process: FakeProcess, *, error: Exception | None = None):
    calls: dict[str, object] = {}

    async def fake_exec(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        if error is not None:
            raise error
        return process

    monkeypatch.setattr(
        "src.services.frames.asyncio.create_subprocess_exec",
        fake_exec,
    )
    return calls


async def test_extract_first_frame_runs_ffmpeg_and_cleans_temp(
    monkeypatch,
    tmp_path: Path,
) -> None:
    process = FakeProcess()
    calls = _patch_exec(monkeypatch, process)

    frame = await extract_first_frame(
        b"video-data",
        temp_dir=tmp_path,
        timeout_seconds=5,
    )

    assert frame == b"\x89PNG\r\n\x1a\nframe"
    args = calls["args"]
    assert isinstance(args, tuple)
    assert args[0] == "ffmpeg"
    assert "-frames:v" in args
    assert args[args.index("-frames:v") + 1] == "1"
    assert args[-1] == "pipe:1"
    assert list(tmp_path.iterdir()) == []


async def test_extract_first_frame_reports_ffmpeg_error(
    monkeypatch,
    tmp_path: Path,
) -> None:
    process = FakeProcess(returncode=1, stderr=b"bad stream")
    _patch_exec(monkeypatch, process)

    with pytest.raises(VisionError, match="кадр"):
        await extract_first_frame(
            b"video-data",
            temp_dir=tmp_path,
            timeout_seconds=5,
        )

    assert list(tmp_path.iterdir()) == []


async def test_extract_first_frame_reports_timeout(
    monkeypatch,
    tmp_path: Path,
) -> None:
    process = FakeProcess(delay=1.0)
    _patch_exec(monkeypatch, process)

    with pytest.raises(VisionError, match="сек"):
        await extract_first_frame(
            b"video-data",
            temp_dir=tmp_path,
            timeout_seconds=0.01,
        )

    assert process.killed
    assert list(tmp_path.iterdir()) == []


async def test_extract_first_frame_reports_missing_ffmpeg(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _patch_exec(monkeypatch, FakeProcess(), error=FileNotFoundError())

    with pytest.raises(VisionError, match="ffmpeg"):
        await extract_first_frame(
            b"video-data",
            temp_dir=tmp_path,
            timeout_seconds=5,
        )

    assert list(tmp_path.iterdir()) == []


async def test_extract_first_frame_rejects_empty_frame(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _patch_exec(monkeypatch, FakeProcess(stdout=b""))

    with pytest.raises(VisionError, match="пустой кадр"):
        await extract_first_frame(
            b"video-data",
            temp_dir=tmp_path,
            timeout_seconds=5,
        )


async def test_extract_first_frame_rejects_empty_source(
    tmp_path: Path,
) -> None:
    with pytest.raises(VisionError, match="пустой файл"):
        await extract_first_frame(
            b"",
            temp_dir=tmp_path,
            timeout_seconds=5,
        )
