from __future__ import annotations

import pytest

from src.services.media import (
    MediaService,
    extract_supported_url,
    is_fallback_video_url,
    is_supported_url,
    select_audio_selector,
    select_format,
)
from src.utils.errors import MediaError, MediaTooLargeError

MB = 1024 * 1024


def test_supported_urls() -> None:
    assert is_supported_url("https://youtu.be/dQw4w9WgXcQ")
    assert is_supported_url("https://www.youtube.com/watch?v=abc")
    assert is_supported_url("https://m.youtube.com/shorts/abc")
    assert is_supported_url("https://www.instagram.com/reel/abc/")
    assert is_supported_url("https://instagram.com/p/abc/")
    assert is_supported_url("https://rutube.ru/video/abc/")
    assert is_supported_url("https://m.rutube.ru/video/abc/")
    assert is_supported_url("https://www.tiktok.com/@user/video/123")
    assert is_supported_url("https://vm.tiktok.com/ZMabc/")
    assert is_supported_url("https://vt.tiktok.com/abc/")

    assert not is_supported_url("https://example.com/video")
    assert not is_supported_url("https://vk.com/video-1_2")
    assert not is_supported_url("https://vkvideo.ru/video-1_2")
    assert not is_supported_url("https://vk.ru/video-1_2")
    assert not is_supported_url("ftp://youtube.com/video")
    assert not is_supported_url("not a url")


def test_fallback_video_urls() -> None:
    assert is_fallback_video_url("https://rutube.ru/video/abc/")
    assert is_fallback_video_url("https://vm.tiktok.com/ZMabc/")
    assert not is_fallback_video_url("https://youtu.be/abc")
    assert not is_fallback_video_url("https://www.instagram.com/reel/abc/")
    assert not is_fallback_video_url("https://example.com/video")


def test_extract_supported_url_strips_trailing_punctuation() -> None:
    text = "Смотри: https://youtu.be/abc?t=1, потом скажи."
    assert extract_supported_url(text) == "https://youtu.be/abc?t=1"

    text = "https://example.com https://www.instagram.com/reel/xyz/)"
    assert extract_supported_url(text) == "https://www.instagram.com/reel/xyz/"

    text = "Клип: https://rutube.ru/video/abc/."
    assert extract_supported_url(text) == "https://rutube.ru/video/abc/"

    assert extract_supported_url("https://example.com/video") is None
    assert extract_supported_url("https://vk.com/video-1_2") is None


def test_select_format_prefers_highest_fitting_video() -> None:
    info = {
        "formats": [
            {"format_id": "a", "url": "u", "vcodec": "none", "acodec": "aac", "abr": 128, "filesize": 5 * MB},
            {"format_id": "v720", "url": "u", "vcodec": "h264", "acodec": "none", "height": 720, "tbr": 1000, "filesize": 40 * MB},
            {"format_id": "v480", "url": "u", "vcodec": "h264", "acodec": "none", "height": 480, "tbr": 500, "filesize": 15 * MB},
            {"format_id": "c360", "url": "u", "vcodec": "h264", "acodec": "aac", "height": 360, "tbr": 400, "filesize": 20 * MB},
        ]
    }
    max_bytes = 50 * MB

    selection = select_format(info, max_height=720, max_bytes=max_bytes)
    assert selection.selector == "v720+a"
    assert selection.video is not None
    assert selection.video["format_id"] == "v720"
    assert selection.estimated_size == 45 * MB


def test_select_format_falls_back_to_smaller_video() -> None:
    info = {
        "formats": [
            {"format_id": "a", "url": "u", "vcodec": "none", "acodec": "aac", "filesize": 5 * MB},
            {"format_id": "v720", "url": "u", "vcodec": "h264", "acodec": "none", "height": 720, "filesize": 60 * MB},
            {"format_id": "v480", "url": "u", "vcodec": "h264", "acodec": "none", "height": 480, "filesize": 20 * MB},
        ]
    }

    selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert selection.selector == "v480+a"


def test_select_format_rejects_when_everything_is_too_large() -> None:
    info = {
        "formats": [
            {"format_id": "a", "url": "u", "vcodec": "none", "acodec": "aac", "filesize": 5 * MB},
            {"format_id": "v720", "url": "u", "vcodec": "h264", "acodec": "none", "height": 720, "filesize": 60 * MB},
            {"format_id": "v480", "url": "u", "vcodec": "h264", "acodec": "none", "height": 480, "filesize": 55 * MB},
        ]
    }

    with pytest.raises(MediaTooLargeError, match="50 МБ"):
        select_format(info, max_height=720, max_bytes=50 * MB)


def test_select_format_combined_video() -> None:
    info = {
        "formats": [
            {"format_id": "c360", "url": "u", "vcodec": "h264", "acodec": "aac", "height": 360, "filesize": 20 * MB},
        ]
    }
    selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert selection.selector == "c360"
    assert selection.audio is None


def test_select_format_supports_vertical_video() -> None:
    info = {
        "formats": [
            {"format_id": "a", "url": "u", "vcodec": "none", "acodec": "aac", "filesize": 5 * MB},
            {
                "format_id": "v720",
                "url": "u",
                "vcodec": "h264",
                "acodec": "none",
                "width": 720,
                "height": 1280,
                "filesize": 30 * MB,
            },
        ]
    }
    selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert selection.selector == "v720+a"


def test_select_format_uses_fallback_for_unknown_metadata() -> None:
    info = {"formats": []}
    selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert "height<=720" in selection.selector
    assert selection.estimated_size is None


def test_select_format_prefers_original_audio_over_dub() -> None:
    info = {
        "language": "ru",
        "formats": [
            {"format_id": "v720", "url": "u", "vcodec": "h264", "acodec": "none", "height": 720, "filesize": 40 * MB},
            {
                "format_id": "a_en",
                "url": "u",
                "vcodec": "none",
                "acodec": "aac",
                "ext": "m4a",
                "abr": 192,
                "filesize": 6 * MB,
                "language": "en",
                "language_preference": -1,
                "format_note": "English (auto-dubbed)",
            },
            {
                "format_id": "a_ru",
                "url": "u",
                "vcodec": "none",
                "acodec": "opus",
                "ext": "webm",
                "abr": 96,
                "filesize": 4 * MB,
                "language": "ru",
                "language_preference": 10,
                "format_note": "Russian (original)",
            },
        ],
    }

    selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert selection.selector == "v720+a_ru"
    assert selection.audio is not None
    assert selection.audio["format_id"] == "a_ru"


def test_select_format_detects_original_by_video_language_without_preference() -> None:
    info = {
        "language": "ru",
        "formats": [
            {"format_id": "v360", "url": "u", "vcodec": "h264", "acodec": "none", "height": 360, "filesize": 10 * MB},
            {
                "format_id": "a_en",
                "url": "u",
                "vcodec": "none",
                "acodec": "aac",
                "ext": "m4a",
                "abr": 192,
                "language": "en",
            },
            {
                "format_id": "a_ru",
                "url": "u",
                "vcodec": "none",
                "acodec": "opus",
                "ext": "webm",
                "abr": 96,
                "language": "ru-RU",
            },
        ],
    }

    selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert selection.selector == "v360+a_ru"


def test_select_format_prefers_configured_language_after_original() -> None:
    formats = [
        {"format_id": "v360", "url": "u", "vcodec": "h264", "acodec": "none", "height": 360, "filesize": 10 * MB},
        {
            "format_id": "a_en",
            "url": "u",
            "vcodec": "none",
            "acodec": "aac",
            "ext": "m4a",
            "abr": 192,
            "language": "en",
            "language_preference": 5,
        },
        {
            "format_id": "a_ru",
            "url": "u",
            "vcodec": "none",
            "acodec": "opus",
            "ext": "webm",
            "abr": 96,
            "language": "ru",
            "language_preference": -1,
        },
        {
            "format_id": "a_fr",
            "url": "u",
            "vcodec": "none",
            "acodec": "opus",
            "ext": "webm",
            "abr": 96,
            "language": "fr",
            "language_preference": -1,
        },
    ]
    info = {"formats": formats}

    default_selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert default_selection.selector == "v360+a_ru"

    french_selection = select_format(
        info,
        max_height=720,
        max_bytes=50 * MB,
        preferred_audio_languages=["fr"],
    )
    assert french_selection.selector == "v360+a_fr"

    no_preference_selection = select_format(
        info,
        max_height=720,
        max_bytes=50 * MB,
        preferred_audio_languages=[],
    )
    assert no_preference_selection.selector == "v360+a_en"


def test_select_format_ranks_descriptive_audio_last() -> None:
    info = {
        "formats": [
            {"format_id": "v360", "url": "u", "vcodec": "h264", "acodec": "none", "height": 360, "filesize": 10 * MB},
            {
                "format_id": "a_ru_desc",
                "url": "u",
                "vcodec": "none",
                "acodec": "opus",
                "ext": "webm",
                "language": "ru-desc",
                "language_preference": -10,
                "format_note": "Russian descriptive",
            },
            {
                "format_id": "a_en",
                "url": "u",
                "vcodec": "none",
                "acodec": "aac",
                "ext": "m4a",
                "language": "en",
                "language_preference": -1,
            },
        ],
    }

    selection = select_format(
        info,
        max_height=720,
        max_bytes=50 * MB,
        preferred_audio_languages=["ru"],
    )
    assert selection.selector == "v360+a_en"


def test_select_format_avoids_combined_dub_when_original_audio_exists() -> None:
    info = {
        "language": "ru",
        "formats": [
            {
                "format_id": "c360",
                "url": "u",
                "vcodec": "h264",
                "acodec": "aac",
                "height": 360,
                "filesize": 20 * MB,
                "language": "en",
                "language_preference": -1,
            },
            {"format_id": "v360", "url": "u", "vcodec": "h264", "acodec": "none", "height": 360, "filesize": 10 * MB},
            {
                "format_id": "a_ru",
                "url": "u",
                "vcodec": "none",
                "acodec": "opus",
                "ext": "webm",
                "language": "ru",
                "language_preference": 10,
            },
            {
                "format_id": "a_en",
                "url": "u",
                "vcodec": "none",
                "acodec": "aac",
                "ext": "m4a",
                "language": "en",
                "language_preference": -1,
            },
        ],
    }

    selection = select_format(info, max_height=720, max_bytes=50 * MB)
    assert selection.selector == "v360+a_ru"


def test_select_audio_selector_uses_audio_language_priority() -> None:
    info = {
        "language": "ru",
        "formats": [
            {"format_id": "v360", "url": "u", "vcodec": "h264", "acodec": "none", "height": 360},
            {
                "format_id": "a_en",
                "url": "u",
                "vcodec": "none",
                "acodec": "aac",
                "ext": "m4a",
                "abr": 192,
                "language": "en",
                "language_preference": -1,
            },
            {
                "format_id": "a_ru",
                "url": "u",
                "vcodec": "none",
                "acodec": "opus",
                "ext": "webm",
                "abr": 96,
                "language": "ru",
                "language_preference": 10,
            },
        ],
    }

    assert select_audio_selector(info) == "a_ru"
    assert select_audio_selector({"formats": []}) == "bestaudio/best"


def test_parse_probe_output_playlist_and_invalid() -> None:
    raw = '{"_type":"playlist","entries":[{"id":"1","title":"first"}]}'
    parsed = MediaService._parse_probe_output(raw)
    assert parsed["title"] == "first"

    with pytest.raises(MediaError):
        MediaService._parse_probe_output("not json")
