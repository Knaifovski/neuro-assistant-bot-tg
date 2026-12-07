from __future__ import annotations

from pathlib import Path

import pytest

from src.config import load_config
from src.utils.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_example_config() -> None:
    config = load_config(PROJECT_ROOT / "config.example.yaml")

    assert config.llm.model == "deepseek-chat"
    assert config.llm.max_output_tokens_short == 450
    assert config.llm.max_output_tokens_detailed == 900
    assert config.llm.short_char_limit == 600
    assert config.llm.detailed_char_limit == 1000
    assert config.llm.history_messages == 5
    assert config.llm.assistant_name == "Сашка"
    assert "Сандалик" in config.llm.assistant_aliases
    assert "свой человек" in config.llm.persona_prompt
    assert "даркнет" in config.llm.persona_prompt
    assert config.llm.detailed_suffix.strip()

    assert config.media.max_file_size_mb == 50
    assert config.media.max_file_size_bytes == 50 * 1024 * 1024
    assert config.media.timeout_seconds == 300

    assert config.web.enabled
    assert config.web.max_chars == 12000
    assert config.web.max_bytes == 2 * 1024 * 1024

    assert config.music.enabled
    assert "найди трек" in config.music.trigger_phrases
    assert "кинь тречок" in config.music.trigger_phrases
    assert "найди музон" in config.music.trigger_phrases
    assert config.music.search_count == 8
    assert config.music.max_tracks == 3
    assert config.music.delete_sent_after_sec == 600

    assert config.rate_limit.requests_per_minute == 10
    assert config.logging.max_bytes == 10 * 1024 * 1024
    assert config.logging.backup_count == 5
    assert config.detailed_callback_ttl_seconds == 600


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
