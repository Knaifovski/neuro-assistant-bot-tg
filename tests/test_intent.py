from __future__ import annotations

import asyncio
import json

from src.config import IntentRouterConfig
from src.services.intent import IntentRouter


class FakeLLM:
    def __init__(self, answer: str = "", *, delay: float = 0.0) -> None:
        self.answer = answer
        self.delay = delay
        self.calls: list[tuple[list[dict[str, str]], dict[str, object]]] = []

    async def complete_raw(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.answer


def make_router(llm: FakeLLM, **overrides) -> IntentRouter:
    return IntentRouter(llm, IntentRouterConfig(**overrides))  # type: ignore[arg-type]


def test_guard_and_prefilter_are_case_insensitive() -> None:
    router = make_router(FakeLLM())

    assert router.is_guarded("Что такое дайджест?") is True
    assert router.is_guarded("НЕ НАДО сводку") is True
    assert router.is_guarded("саммари этого сообщения") is True
    assert router.is_guarded("сводка погоды") is True
    assert router.is_guarded("дайджест новостей") is True
    assert router.is_guarded("обычный вопрос") is False

    assert router.matches_prefilter("Что тут было?") is True
    assert router.matches_prefilter("О ЧЁМ ГОВОРИЛИ") is True
    assert router.matches_prefilter("а за вчера?") is True
    assert router.matches_prefilter("что нового?") is False


async def test_classify_valid_json_and_model_override() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intent": "digest_period",
                "confidence": 0.91,
                "period_kind": "hours",
                "period_hours": 2,
                "reason": "период",
            }
        )
    )
    router = make_router(llm, model="router-model", min_confidence=0.7)

    decision = await router.classify("сводка за 2 часа")
    assert decision is not None
    assert decision.intent == "digest_period"
    assert decision.period_kind == "hours"
    assert decision.period_hours == 2
    assert llm.calls[0][1]["model"] == "router-model"
    assert llm.calls[0][1]["temperature"] == 0.0


async def test_classify_accepts_json_code_fence() -> None:
    llm = FakeLLM(
        "```json\n"
        + json.dumps({"intent": "digest_auto", "confidence": 0.9})
        + "\n```"
    )
    router = make_router(llm)

    decision = await router.classify("что тут было")
    assert decision is not None
    assert decision.intent == "digest_auto"


async def test_low_confidence_returns_none() -> None:
    llm = FakeLLM(json.dumps({"intent": "digest_auto", "confidence": 0.4}))
    router = make_router(llm, min_confidence=0.75)

    assert await router.classify("что тут было") is None


async def test_invalid_json_returns_none() -> None:
    router = make_router(FakeLLM("не json"))

    assert await router.classify("что тут было") is None


async def test_timeout_returns_none() -> None:
    router = make_router(
        FakeLLM(
            json.dumps({"intent": "digest_auto", "confidence": 0.9}),
            delay=0.2,
        ),
        timeout_seconds=0.01,
    )

    assert await router.classify("что тут было") is None


async def test_count_without_digit_downgrades_to_auto() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intent": "digest_count",
                "confidence": 0.9,
                "count": 100,
            }
        )
    )
    router = make_router(llm)

    decision = await router.classify("сделай выжимку")
    assert decision is not None
    assert decision.intent == "digest_auto"
    assert decision.count is None


async def test_count_must_appear_in_text() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intent": "digest_count",
                "confidence": 0.9,
                "count": 100,
            }
        )
    )
    router = make_router(llm)

    decision = await router.classify("а по 50?")
    assert decision is not None
    assert decision.intent == "digest_auto"
    assert decision.count is None


async def test_period_without_signal_downgrades_to_auto() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intent": "digest_period",
                "confidence": 0.9,
                "period_kind": "hours",
                "period_hours": 2,
            }
        )
    )
    router = make_router(llm)

    decision = await router.classify("сделай выжимку")
    assert decision is not None
    assert decision.intent == "digest_auto"
    assert decision.period_hours is None


async def test_period_hours_without_kind_becomes_hours() -> None:
    llm = FakeLLM(
        json.dumps(
            {
                "intent": "digest_period",
                "confidence": 0.9,
                "period_hours": 3,
            }
        )
    )
    router = make_router(llm)

    decision = await router.classify("сводка за 3 часа")
    assert decision is not None
    assert decision.intent == "digest_period"
    assert decision.period_kind == "hours"
    assert decision.period_hours == 3


async def test_prompt_contains_only_current_message_and_reply() -> None:
    llm = FakeLLM(json.dumps({"intent": "digest_auto", "confidence": 0.9}))
    router = make_router(llm)

    decision = await router.classify(
        "а за вчера?",
        replied_text="сводка за час",
    )

    assert decision is not None
    user_content = llm.calls[0][0][1]["content"]
    assert "Текущее сообщение:\nа за вчера?" in user_content
    assert "Ответ на сообщение:\nсводка за час" in user_content
    assert "Последние сообщения" not in user_content


async def test_router_disabled_returns_none_and_no_call() -> None:
    llm = FakeLLM(json.dumps({"intent": "digest_auto", "confidence": 1.0}))
    router = make_router(llm, enabled=False)

    assert await router.classify("что тут было") is None
    assert llm.calls == []
    assert router.matches_prefilter("что тут было") is False
