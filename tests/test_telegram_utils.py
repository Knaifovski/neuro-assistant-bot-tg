from __future__ import annotations

import asyncio
from types import SimpleNamespace

from src.utils.telegram import (
    BotIdentity,
    chat_action,
    detect_vision_media,
    is_addressed_to_bot,
    is_command,
    is_detailed_request,
    is_help_request,
    mentions_assistant_name,
    message_author_name,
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


def test_assistant_name_and_alias_trigger_in_group() -> None:
    names = ("Сашка", "Санёк")
    for text in ("Сашка, привет", "привет, санёк!", "САШКА глянь"):
        message = make_message(text=text)
        assert is_addressed_to_bot(message, IDENTITY, assistant_names=names)


def test_assistant_name_is_ignored_without_names() -> None:
    message = make_message(text="Сашка, привет")
    assert not is_addressed_to_bot(message, IDENTITY)


def test_assistant_name_matches_yo_and_e() -> None:
    assert mentions_assistant_name("Санечек, привет", ("Санёчек",))
    assert mentions_assistant_name("Санёчек, привет", ("Санечек",))
    assert mentions_assistant_name("санечка, привет", ("Санечка",))
    assert mentions_assistant_name("САНЁК, привет", ("Санёк",))
    assert not mentions_assistant_name("Санечек", ())


def test_assistant_name_requires_whole_word() -> None:
    assert not mentions_assistant_name("сашкааа привет", ("Сашка",))
    assert not mentions_assistant_name("предсашка", ("Сашка",))
    assert not mentions_assistant_name("@сашка", ("Сашка",))
    assert not mentions_assistant_name("сашка@mail.ru", ("Сашка",))
    assert not mentions_assistant_name("https://sashka.example", ("Sashka",))
    assert not mentions_assistant_name("просто сообщение", ("Сашка", "Саня"))


def test_assistant_name_works_for_caption() -> None:
    message = make_message(text="", caption="Сашка, глянь фото")
    assert is_addressed_to_bot(message, IDENTITY, assistant_names=("Сашка",))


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


def test_message_author_name_is_unique() -> None:
    message = make_message(
        from_user=SimpleNamespace(
            id=7,
            is_bot=False,
            full_name="Иван Петров",
            username="ivan",
        )
    )
    assert message_author_name(message) == "Иван Петров (@ivan)"

    message = make_message(
        from_user=SimpleNamespace(id=7, is_bot=False, full_name="Иван Петров")
    )
    assert message_author_name(message) == "Иван Петров"

    message = make_message(
        from_user=SimpleNamespace(id=7, is_bot=False, username="ivan")
    )
    assert message_author_name(message) == "@ivan"

    message = make_message(from_user=SimpleNamespace(id=7, is_bot=False))
    assert message_author_name(message) == "7"


def test_message_and_replied_text() -> None:
    reply = SimpleNamespace(text="  цитата  ", caption=None)
    message = make_message(text="  вопрос  ", reply_to_message=reply)
    assert message_text(message) == "вопрос"
    assert replied_text(message) == "цитата"

    assert replied_text(make_message()) is None


def test_media_detection() -> None:
    assert not message_has_media(make_message())
    assert unsupported_media_kind(make_message()) is None
    assert detect_vision_media(make_message()) is None

    static_sticker = SimpleNamespace(
        file_id="static",
        file_size=128,
        is_animated=False,
        is_video=False,
        emoji="😺",
    )
    message = make_message(sticker=static_sticker)
    assert message_has_media(message)
    assert unsupported_media_kind(message) is None
    static_media = detect_vision_media(message)
    assert static_media is not None
    assert static_media.kind == "стикер"
    assert static_media.file_id == "static"
    assert static_media.is_static
    assert static_media.emoji == "😺"

    thumbnail = SimpleNamespace(file_id="thumb", file_size=64)
    animated_sticker = SimpleNamespace(
        file_id="animated",
        file_size=256,
        is_animated=True,
        is_video=False,
        emoji="😂",
        thumbnail=thumbnail,
    )
    message = make_message(sticker=animated_sticker)
    assert unsupported_media_kind(message) is None
    animated_media = detect_vision_media(message)
    assert animated_media is not None
    assert animated_media.kind == "анимированный стикер"
    assert animated_media.thumbnail_id == "thumb"
    assert not animated_media.can_extract_frame

    video_sticker = SimpleNamespace(
        file_id="video-sticker",
        file_size=512,
        is_animated=False,
        is_video=True,
        emoji=None,
        thumbnail=thumbnail,
    )
    video_media = detect_vision_media(make_message(sticker=video_sticker))
    assert video_media is not None
    assert video_media.kind == "видео-стикер"
    assert video_media.can_extract_frame

    animation = SimpleNamespace(
        file_id="animation",
        file_size=1024,
        thumbnail=thumbnail,
    )
    message = make_message(animation=animation)
    assert unsupported_media_kind(message) is None
    animation_media = detect_vision_media(message)
    assert animation_media is not None
    assert animation_media.kind == "гифка"
    assert animation_media.kind_accusative == "гифку"
    assert animation_media.is_gif
    assert animation_media.can_extract_frame

    gif_document = SimpleNamespace(
        file_id="gif-doc",
        file_size=2048,
        mime_type="image/gif",
        thumbnail=thumbnail,
    )
    message = make_message(document=gif_document)
    assert unsupported_media_kind(message) is None
    document_media = detect_vision_media(message)
    assert document_media is not None
    assert document_media.kind == "гифка"
    assert document_media.file_id == "gif-doc"

    photo_small = SimpleNamespace(
        file_id="photo-small",
        file_size=100,
        width=320,
        height=240,
    )
    photo_large = SimpleNamespace(
        file_id="photo-large",
        file_size=2_000,
        width=1280,
        height=960,
    )
    message = make_message(photo=[photo_small, photo_large])
    assert message_has_media(message)
    assert unsupported_media_kind(message) is None
    photo_media = detect_vision_media(message)
    assert photo_media is not None
    assert photo_media.kind == "фото"
    assert photo_media.file_id == "photo-large"
    assert photo_media.is_static
    assert photo_media.store_in_history

    limited_media = detect_vision_media(message, max_file_size_bytes=1024)
    assert limited_media is not None
    assert limited_media.file_id == "photo-small"

    too_large_media = detect_vision_media(message, max_file_size_bytes=10)
    assert too_large_media is not None
    assert too_large_media.file_id == "photo-small"

    image_document = SimpleNamespace(
        file_id="image-doc",
        file_size=2048,
        mime_type="image/jpeg",
    )
    message = make_message(document=image_document)
    assert message_has_media(message)
    assert unsupported_media_kind(message) is None
    image_media = detect_vision_media(message)
    assert image_media is not None
    assert image_media.kind == "картинка"
    assert image_media.file_id == "image-doc"
    assert image_media.is_static
    assert image_media.store_in_history

    assert detect_vision_media(make_message(photo=[])) is None
    assert unsupported_media_kind(make_message(video=object())) == "видео"
    assert unsupported_media_kind(make_message(video_note=object())) == "видео-кружок"
    assert (
        unsupported_media_kind(
            make_message(document=SimpleNamespace(mime_type="video/mp4"))
        )
        == "видео"
    )
    assert detect_vision_media(make_message(video=object())) is None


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
