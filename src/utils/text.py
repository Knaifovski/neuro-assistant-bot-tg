from __future__ import annotations

import re

# Последний знак конца предложения с возможными закрывающими кавычками/скобками.
_SENTENCE_END_RE = re.compile(r"[.!?…](?:[\"'»”’)]*)")


def _with_ellipsis(body: str, limit: int) -> str:
    body = (body or "").rstrip()
    if len(body) >= limit:
        body = body[: limit - 1].rstrip()
    body = body.rstrip(".!?…").rstrip()
    return f"{body}…"


def truncate_text(text: str, limit: int) -> str:
    """Обрезает текст, стараясь не рвать слово и, по возможности, предложение."""

    text = (text or "").strip()
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]

    window = text[:limit]
    min_useful = max(1, limit // 2)

    # 1) Последнее законченное предложение.
    sentence_matches = list(_SENTENCE_END_RE.finditer(window))
    if sentence_matches:
        end = sentence_matches[-1].end()
        if end >= min_useful:
            return _with_ellipsis(window[:end], limit)

    # 2) Последний абзац/перенос строки.
    newline = window.rfind("\n")
    if newline >= min_useful:
        return _with_ellipsis(window[:newline], limit)

    # 3) Последнее слово.
    space = window.rfind(" ")
    if space >= min_useful:
        return _with_ellipsis(window[:space], limit)

    # 4) Совсем нет пробелов/пунктуации.
    return _with_ellipsis(window, limit)
