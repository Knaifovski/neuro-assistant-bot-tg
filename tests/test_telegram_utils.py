from __future__ import annotations

import asyncio
from types import SimpleNamespace

from src.utils.telegram import (
    BotIdentity,
    chat_action,
    is_addressed_to_bot,
    is_command,
    is_detailed_request,
    is_help_request,
    message_has_media,
    message_text,
    replied_text,
    typing_indicator,
    unsupported_media_kind,
)

IDENTITY = BotIdentity(id=42, username="MyBot")


def make_message(**overrides):
    data = {
        "chat": SimpleNamespace(id=1, type="group"),
        "from_user": SimpleNamespace(id=7, is_bot=False),
        "message_id": 1,
        "text": "",
        "caption": None,
        "entities": None,
        "caption_entities": None,
        "reply_to_message": None,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def test_private_chat_is_always_addressed() -> None:
    message = make_message(chat=SimpleNamespace(id=1, type="private"), text="hi")
    assert is_addressed_to_bot(message, IDENTITY)


def test_mention_is_case_insensitive() -> None:
    text = "@mybot привет"
    entity = SimpleNamespace(type="mention", offset=0, length=len("@mybot"))
    message = make_message(text=text, entities=[entity])
    assert is_addressed_to_bot(message, IDENTITY)


def test_mention_offset_in_utf16() -> None:
    text = "😀 @mybot привет"
    entity = SimpleNamespace(type="mention", offset=3, length=len("@mybot"))
    message = make_message(text=text, entities=[entity])
    assert is_addressed_to_bot(message, IDENTITY)


def test_text_mention_and_reply_to_bot() -> None:
    text = "привет"
    entity = SimpleNamespace(
        type="text_mention",
        offset=0,
        length=len(text),
        user=SimpleNamespace(id=42),
    )
    message = make_message(text=text, entities=[entity])
    assert is_addressed_to_bot(message, IDENTITY)

    reply = SimpleNamespace(from_user=SimpleNamespace(id=42), text="bot message")
    message = make_message(text="ответ", reply_to_message=reply)
    assert is_addressed_to_bot(message, IDENTITY)


def test_plain_group_message_is_not_addressed() -> None:
    message = make_message(text="просто сообщение")
    assert not is_addressed_to_bot(message, IDENTITY)


def test_command_and_detailed_detection() -> None:
    assert is_command(make_message(text="/health"))
    assert not is_command(make_message(text="привет /health"))

    assert is_detailed_request("Расскажи подробнее")
    assert is_detailed_request("нужно детально")
    assert is_detailed_request("разверни мысль")
    assert is_detailed_request("разжуй")
    assert is_detailed_request("объясни по шагам")
    assert not is_detailed_request("неподробный текст")
    assert not is_detailed_request("обычный вопрос")


def test_help_detection() -> None:
    assert is_help_request("Что ты умеешь?")
    assert is_help_request("что умеешь")
    assert is_help_request("какие команды?")
    assert is_help_request("какие есть команды")
    assert is_help_request("помощь")
    assert is_help_request("хелп")
    assert is_help_request("как пользоваться?")
    assert is_help_request("что ты можешь")
    assert is_help_request("помощь по боту")
    assert not is_help_request("помоги с задачкой")
    assert not is_help_request("нужна помощь с кодом")
    assert not is_help_request("обычный вопрос")


def test_message_and_replied_text() -> None:
    reply = SimpleNamespace(text="  цитата  ", caption=None)
    message = make_message(text="  вопрос  ", reply_to_message=reply)
    assert message_text(message) == "вопрос"
    assert replied_text(message) == "цитата"

    assert replied_text(make_message()) is None


def test_media_detection() -> None:
    assert not message_has_media(make_message())
    assert unsupported_media_kind(make_message()) is None

    static_sticker = SimpleNamespace(is_animated=False, is_video=False)
    message = make_message(sticker=static_sticker)
    assert message_has_media(message)
    assert unsupported_media_kind(message) is None

    animated_sticker = SimpleNamespace(is_animated=True, is_video=False)
    assert unsupported_media_kind(make_message(sticker=animated_sticker)) == "анимированный стикер"

    video_sticker = SimpleNamespace(is_animated=False, is_video=True)
    assert unsupported_media_kind(make_message(sticker=video_sticker)) == "видео-стикер"

    assert unsupported_media_kind(make_message(animation=object())) == "GIF"
    assert unsupported_media_kind(make_message(video=object())) == "видео"
    assert unsupported_media_kind(make_message(video_note=object())) == "видео-кружок"
    assert (
        unsupported_media_kind(
            make_message(document=SimpleNamespace(mime_type="video/mp4"))
        )
        == "видео или GIF"
    )


class FakeActionBot:
    def __init__(self) -> None:
        self.actions: list[tuple[int, str]] = []

    async def send_chat_action(self, chat_id: int, action: str) -> None:
        self.actions.append((chat_id, action))


async def test_chat_action_sends_immediately_and_stops() -> None:
    bot = FakeActionBot()

    async with chat_action(bot, 77, "upload_video"):
        assert bot.actions == [(77, "upload_video")]

    assert bot.actions == [(77, "upload_video")]

    async with typing_indicator(bot, 5):
        assert bot.actions[-1] == (5, "typing")


async def test_chat_action_refreshes_while_running() -> None:
    bot = FakeActionBot()

    async with chat_action(bot, 77, "typing", interval=0.01):
        await asyncio.sleep(0.05)

    assert len(bot.actions) >= 2
    assert all(action == (77, "typing") for action in bot.actions)

    sent = len(bot.actions)
    await asyncio.sleep(0.03)
    assert len(bot.actions) == sent
