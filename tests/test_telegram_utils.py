from __future__ import annotations

from types import SimpleNamespace

from src.utils.telegram import (
    BotIdentity,
    is_addressed_to_bot,
    is_command,
    is_detailed_request,
    message_text,
    replied_text,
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
    assert not is_detailed_request("неподробный текст")
    assert not is_detailed_request("обычный вопрос")


def test_message_and_replied_text() -> None:
    reply = SimpleNamespace(text="  цитата  ", caption=None)
    message = make_message(text="  вопрос  ", reply_to_message=reply)
    assert message_text(message) == "вопрос"
    assert replied_text(message) == "цитата"

    assert replied_text(make_message()) is None
