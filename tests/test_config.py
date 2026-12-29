from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_config
from src.utils.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_example_config() -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")

    # Smoke-тест: пример конфига валиден и сохраняет базовые инварианты.
    # Конкретные значения не проверяем, чтобы правки настроек не ломали тест.
    assert config.llm.model
    assert config.llm.short_char_limit <= config.llm.detailed_char_limit
    assert config.media.max_file_size_bytes == config.media.max_file_size_mb * 1024 * 1024
    assert config.vision.model
    assert config.vision.max_file_size_bytes == config.vision.max_file_size_kb * 1024
    assert (
        config.vision.max_frame_source_bytes
        == config.vision.max_frame_source_kb * 1024
    )
    assert config.web.enabled
    assert config.video_summary.enabled
    assert config.video_summary.trigger_phrases
    assert config.video_summary.max_duration_minutes == 120
    assert config.video_summary.max_audio_size_mb == 300
    assert config.video_summary.chunk_seconds <= 115
    assert config.video_summary.max_audio_size_bytes == (
        config.video_summary.max_audio_size_mb * 1024 * 1024
    )
    assert config.music.enabled
    assert config.music.trigger_phrases
    assert config.context.buffer_size > 0
    assert config.context.pinned_last_n <= config.context.buffer_size
    assert config.context.chat_history_mode == "always"
    assert config.context.hot_window_minutes == 10
    assert config.context.hot_max_messages == 30
    assert config.context.hot_max_chars == 6000
    assert config.context.chat_history_triggers
    assert config.context.include_last_bot_message_in_history is True
    assert config.digest.enabled
    assert config.digest.trigger_phrases
    assert config.digest.period_patterns
    assert config.digest.min_messages_for_summary <= config.context.buffer_size
    assert config.intent_router.enabled
    assert config.intent_router.guard_patterns
    assert config.intent_router.prefilter_phrases
    assert config.rate_limit.requests_per_minute > 0
    assert config.detailed_callback_ttl_seconds > 0
    assert config.llm.respond_to_name is True
    assert config.reactions.enabled is False
    assert config.reactions.chat_ids == []
    assert config.reactions.cooldown_seconds == 300
    assert config.memes.enabled is True
    assert config.memes.chat_ids == []
    assert config.memes.font_path == ""
    assert config.memes.max_output_tokens == 500


def test_memes_defaults_enabled(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("llm:\n  model: deepseek-chat\n", encoding="utf-8")

    config = load_config(path)

    assert config.memes.enabled is True
    assert config.memes.chat_ids == []
    assert config.memes.max_output_tokens == 500


def test_memes_reject_small_max_output_tokens(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("memes:\n  max_output_tokens: 10\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="max_output_tokens"):
        load_config(path)


def test_reactions_defaults_disabled(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("llm:\n  model: deepseek-chat\n", encoding="utf-8")

    config = load_config(path)

    assert config.reactions.enabled is False
    assert config.reactions.chat_ids == []
    assert config.reactions.cooldown_seconds == 300


def test_reactions_reject_negative_cooldown(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "reactions:\n  enabled: true\n  cooldown_seconds: -1\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="cooldown_seconds"):
        load_config(path)


def test_respond_to_name_defaults_to_true(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("llm:\n  model: deepseek-chat\n", encoding="utf-8")

    config = load_config(path)

    assert config.llm.respond_to_name is True
    assert config.llm.assistant_trigger_names == (
        config.llm.assistant_name,
        *config.llm.assistant_aliases,
    )

    disabled = config.llm.model_copy(update={"respond_to_name": False})
    assert disabled.assistant_trigger_names == ()


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Скопируйте config.example.yaml"):
        load_config(tmp_path / "missing.yaml")


def test_invalid_config_reports_field(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("llm:\n  max_output_tokens_short: 0\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="max_output_tokens_short"):
        load_config(path)


def test_unknown_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("unknown: true\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="unknown"):
        load_config(path)


def test_removed_music_auto_delete_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("music:\n  delete_sent_after_sec: 600\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="delete_sent_after_sec"):
        load_config(path)


def test_pinned_last_n_cannot_exceed_buffer_size(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "context:\n  buffer_size: 5\n  pinned_last_n: 6\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="pinned_last_n"):
        load_config(path)


def test_invalid_period_pattern_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "digest:\n"
        "  period_patterns:\n"
        "    - pattern: '['\n"
        "      kind: hours\n"
        "      hours: 1\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="period_patterns"):
        load_config(path)


def test_preferred_audio_languages_default_and_normalized(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    config = load_config(path)
    assert config.media.preferred_audio_languages == ["ru"]

    path.write_text(
        "media:\n  preferred_audio_languages: [' RU ', 'en_US']\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.media.preferred_audio_languages == ["ru", "en-us"]


def test_empty_preferred_audio_language_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "media:\n  preferred_audio_languages: ['ru', '  ']\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="preferred_audio_languages"):
        load_config(path)


@pytest.mark.parametrize("temp_dir", [".", "..", "data", "logs"])
def test_unsafe_temp_dir_is_rejected(tmp_path: Path, temp_dir: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        f"media:\n  temp_dir: '{temp_dir}'\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="temp_dir"):
        load_config(path)


def test_memory_and_privacy_config_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    config = load_config(path)

    assert config.memory.enabled is True
    assert config.memory.scope == "per_chat_user"
    assert config.memory.max_chars == 2000
    assert config.memory.auto_update_messages == 10
    assert config.memory.digest_updates == "requester"
    assert config.memory.redact_secrets is True
    assert config.memory.show_in_groups == "brief"
    assert config.memory.public_max_chars == 300
    assert config.memory.ttl_days == 0
    assert config.privacy.enabled is True
    assert config.privacy.default_count == 20
    assert config.privacy.max_count == 300
    assert config.privacy.wipe_memory is True


def test_privacy_default_count_cannot_exceed_max(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "privacy:\n  default_count: 500\n  max_count: 300\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="default_count"):
        load_config(path)


def test_memory_scope_is_validated(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("memory:\n  scope: global\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="scope"):
        load_config(path)


def test_memory_max_chars_is_validated(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("memory:\n  max_chars: 50\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="max_chars"):
        load_config(path)
