from __future__ import annotations

import json

import pytest

from src.config import MemesConfig
from src.services.memes import (
    MemeCurve,
    MemeScene,
    MemeService,
    build_scene_messages,
    extract_meme_marker,
    is_meme_request,
    parse_meme_scene,
    render_meme,
    resolve_font_path,
)
from src.utils.errors import MemeError
from src.utils.texts import MEME_SCENE_PROMPT

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _font_available() -> bool:
    try:
        resolve_font_path()
    except MemeError:
        return False
    return True


requires_font = pytest.mark.skipif(
    not _font_available(),
    reason="нет системного шрифта с кириллицей",
)


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict] = []

    async def complete_raw(self, messages, **kwargs) -> str:
        self.calls.append({"messages": messages, **kwargs})
        return self.response


def test_extract_meme_marker_returns_idea_and_cleans_text() -> None:
    clean, idea = extract_meme_marker("Ответ смешной.\n[[meme:  кот   в огне ]]")

    assert clean == "Ответ смешной."
    assert idea == "кот в огне"


def test_extract_meme_marker_multiple_or_empty_gives_none() -> None:
    clean, idea = extract_meme_marker("Ответ. [[meme: a]] [[meme: b]]")
    assert clean == "Ответ."
    assert idea is None

    clean, idea = extract_meme_marker("Ответ.\n[[meme:   ]]")
    assert clean == "Ответ."
    assert idea is None

    assert extract_meme_marker("Без маркера") == ("Без маркера", None)


@pytest.mark.parametrize(
    "text",
    [
        "скинь мем",
        "Скинь-ка мемас",
        "покажи мне мем",
        "давай мем",
        "можешь скинуть мем?",
        "хочу мемчик",
        "нарисуй смешной мем",
        "пришли мемы",
        "закинь мем",
        "дай мем",
        "можешь мем пожалуйста",
    ],
)
def test_is_meme_request_detects_explicit_phrases(text: str) -> None:
    assert is_meme_request(text)


@pytest.mark.parametrize(
    "text",
    [
        "мем",
        "мемас",
        "я видел мем вчера",
        "расскажи про мемы",
        "что такое мем",
        "мемный день",
        "не хочу мем",
        "не скинь мем",
        "не надо мем",
        "это не смешной мем",
    ],
)
def test_is_meme_request_ignores_other_text(text: str) -> None:
    assert not is_meme_request(text)


def test_parse_meme_scene_accepts_fenced_json_with_prose() -> None:
    raw = (
        "Вот сцена:\n```json\n"
        '{"kind":"poster","headline":"ПОНЕДЕЛЬНИК","subtitle":"начался во вторник"}\n'
        "```"
    )

    scene = parse_meme_scene(raw)

    assert scene.kind == "poster"
    assert scene.headline == "ПОНЕДЕЛЬНИК"


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "chart"},
        {"kind": "chart", "curves": [{"points": [[0, 0.5]]}]},
        {"kind": "chart", "curves": [{"points": [[0, 0.5], [1, 2]]}]},
        {"kind": "chart", "curves": [{"points": [[0, 0.5], [1, 0.5, 0.2]]}]},
        {"kind": "flowchart", "steps": ["один шаг"]},
        {"kind": "flowchart", "steps": ["a", "b", "c", "d", "e", "f", "g"]},
        {"kind": "poster", "subtitle": "без заголовка"},
        {"kind": "dialogue", "lines": ["одна реплика"]},
        {"kind": "dialogue", "lines": ["a", "b", "c", "d", "e"]},
        {"kind": "unknown"},
    ],
)
def test_parse_meme_scene_rejects_invalid_payloads(payload: dict) -> None:
    with pytest.raises(MemeError):
        parse_meme_scene(json.dumps(payload, ensure_ascii=False))


def test_parse_meme_scene_rejects_non_json() -> None:
    with pytest.raises(MemeError):
        parse_meme_scene("просто текст без json")


def test_parse_meme_scene_trims_empty_steps_and_lines() -> None:
    scene = parse_meme_scene(
        json.dumps(
            {"kind": "flowchart", "steps": [" первый ", "", "второй"]},
            ensure_ascii=False,
        )
    )
    assert scene.steps == ["первый", "второй"]

    scene = parse_meme_scene(
        json.dumps(
            {"kind": "dialogue", "lines": [" раз ", " два ", ""]},
            ensure_ascii=False,
        )
    )
    assert scene.lines == ["раз", "два"]


def _scene_variants() -> list[MemeScene]:
    return [
        MemeScene(
            kind="chart",
            title="как я собирался поработать вечером",
            caption="— я же говорил, что успею",
            x_label="время суток",
            y_label="продуктивность",
            curves=[
                MemeCurve(
                    label="планы",
                    points=[[0, 0.15], [0.3, 0.75], [0.6, 0.6], [0.85, 0.9], [1, 0.65]],
                ),
                MemeCurve(label="реальность", points=[[0, 0.03], [1, 0.04]]),
            ],
        ),
        MemeScene(
            kind="flowchart",
            title="как прошёл мой вечер",
            caption="— снова",
            steps=[
                "открыл ноутбук поработать",
                "проверил телеграм",
                "прошло 2 часа",
                "открыл ноутбук поработать",
            ],
            loop=True,
        ),
        MemeScene(
            kind="poster",
            headline="ПОНЕДЕЛЬНИК",
            subtitle="начался во вторник",
            footer="и закончился в пятницу в 00:01",
        ),
        MemeScene(
            kind="dialogue",
            title="утро понедельника",
            lines=[
                "я встану в 6 и пойду в зал",
                "ага, конечно",
                "будильник на 6:00",
                "*нажал «ещё 10 минут»*",
            ],
            caption="классика",
        ),
    ]


@requires_font
@pytest.mark.parametrize("scene", _scene_variants(), ids=lambda scene: scene.kind)
def test_render_meme_returns_png(scene: MemeScene) -> None:
    data = render_meme(scene)

    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > 3000


@requires_font
def test_render_meme_chart_without_labels_still_works() -> None:
    scene = MemeScene(
        kind="chart",
        curves=[MemeCurve(points=[[0, 0], [0.5, 1], [1, 0]])],
    )
    data = render_meme(scene)
    assert data.startswith(PNG_SIGNATURE)


async def test_meme_service_generate_uses_llm_and_returns_result() -> None:
    response = json.dumps(
        {
            "kind": "poster",
            "headline": "ПОНЕДЕЛЬНИК",
            "subtitle": "начался во вторник",
        },
        ensure_ascii=False,
    )
    llm = FakeLLM(response)
    service = MemeService(MemesConfig(enabled=True), llm)  # type: ignore[arg-type]

    result = await service.generate(
        idea="тяжёлый понедельник",
        context="Пользователь: ненавижу понедельники",
    )

    assert result.kind == "poster"
    assert result.title == "ПОНЕДЕЛЬНИК"
    assert result.png.startswith(PNG_SIGNATURE)
    call = llm.calls[0]
    assert call["max_tokens"] == 500
    assert call["temperature"] == 0.9
    assert call["thinking_disabled"] is True
    assert call["messages"][0]["content"] == MEME_SCENE_PROMPT
    assert "тяжёлый понедельник" in call["messages"][1]["content"]
    assert "ненавижу понедельники" in call["messages"][1]["content"]


async def test_meme_service_generate_raises_on_bad_json() -> None:
    service = MemeService(
        MemesConfig(enabled=True),
        FakeLLM("не json"),  # type: ignore[arg-type]
    )
    with pytest.raises(MemeError):
        await service.generate(idea="что угодно")


async def test_meme_service_without_llm_raises() -> None:
    service = MemeService(MemesConfig(enabled=True))
    with pytest.raises(MemeError):
        await service.generate(idea="что угодно")


def test_build_scene_messages_preserves_context_lines_and_limit() -> None:
    context = (
        "Последние сообщения чата:\n"
        "Пользователь: первая тема\n"
        "Пользователь: вторая тема\n\n"
        + "х" * 2000
    )
    messages = build_scene_messages(idea="кот в огне", context=context)

    user_content = messages[1]["content"]
    assert "Пользователь: первая тема\nПользователь: вторая тема" in user_content
    assert len(user_content) < 1700


def test_meme_service_whitelist_and_enabled() -> None:
    disabled = MemeService(MemesConfig(enabled=False))
    assert not disabled.enabled
    assert not disabled.allows_chat(100)

    all_chats = MemeService(MemesConfig(enabled=True))
    assert all_chats.allows_chat(100)
    assert all_chats.allows_chat(-1)

    whitelisted = MemeService(MemesConfig(enabled=True, chat_ids=[100]))
    assert whitelisted.allows_chat(100)
    assert not whitelisted.allows_chat(200)
