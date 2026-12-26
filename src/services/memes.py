from __future__ import annotations

import json
import logging
import math
import random
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from src.config import MemesConfig
from src.utils.errors import MemeError
from src.utils.texts import MEME_SCENE_PROMPT

if TYPE_CHECKING:
    from src.services.llm import LLMService

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - Pillow есть в requirements.txt
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_MEME_MARKER_RE = re.compile(
    r"\[\[\s*meme\s*:\s*([^\[\]]+?)\s*\]\]",
    re.IGNORECASE,
)

_MEME_WORD = r"мем(?:ас|ес|ик|чик|ы|ов|а|у|ом|ами)?"
_MEME_FILLER = (
    r"(?:мне\s+|нам\s+|ещё\s+|еще\s+|какой-нибудь\s+|какой\s+нибудь\s+|"
    r"что-нибудь\s+|что\s+нибудь\s+|свежий\s+|новый\s+|смешной\s+|"
    r"прикольный\s+|очередной\s+)*"
)
_MEME_REQUEST_RE = re.compile(
    r"(?<!\w)(?:скинь|скинуть|кинь|кинуть|пришли|прислать|покажи|показать|"
    r"сгенерируй|сгенерировать|нарисуй|нарисовать|сделай|сделать|закинь|подкинь|"
    r"закинуть|подкинуть|давай|дай|дать|хочу|можешь)(?:-ка)?"
    r"(?:\s+(?:мне\s+)?(?:скинуть|кинуть|прислать|показать|сгенерировать|"
    r"нарисовать|сделать|дать))?"
    r"[\s,:-]+" + _MEME_FILLER + _MEME_WORD + r"(?!\w)",
    re.IGNORECASE,
)
_NEGATED_MEME_REQUEST_RE = re.compile(r"(?:^|[^\w])не\s+$", re.IGNORECASE)


def extract_meme_marker(text: str) -> tuple[str, str | None]:
    """Вырезает служебный маркер [[meme: идея]] из ответа LLM.

    Идея возвращается, только если маркер один и непустой. Маркеры вырезаются
    в любом случае, чтобы служебная разметка не попала в чат.
    """

    raw = text or ""
    matches = list(_MEME_MARKER_RE.finditer(raw))
    idea: str | None = None
    if len(matches) == 1:
        candidate = " ".join(matches[0].group(1).split()).strip()
        if candidate:
            idea = candidate[:160]
    clean = _MEME_MARKER_RE.sub("", raw)
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    clean = re.sub(r"[ \t]+\n", "\n", clean)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    return clean.strip(), idea


def is_meme_request(text: str) -> bool:
    """True, если пользователь явно просит скинуть мем."""

    raw = text or ""
    for match in _MEME_REQUEST_RE.finditer(raw):
        prefix = raw[max(0, match.start() - 4) : match.start()]
        if _NEGATED_MEME_REQUEST_RE.search(prefix):
            continue
        return True
    return False


class MemeCurve(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = Field(default="", max_length=40)
    points: list[list[float]] = Field(min_length=2, max_length=16)

    @field_validator("points")
    @classmethod
    def _validate_points(cls, value: list[list[float]]) -> list[list[float]]:
        for point in value:
            if len(point) != 2:
                raise ValueError("точка должна быть парой координат [x, y]")
            x, y = point
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("координаты точки должны быть в диапазоне 0..1")
        return value


class MemeScene(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: Literal["chart", "flowchart", "poster", "dialogue"]
    title: str = Field(default="", max_length=100)
    caption: str = Field(default="", max_length=160)
    x_label: str = Field(default="", max_length=50)
    y_label: str = Field(default="", max_length=50)
    curves: list[MemeCurve] = Field(default_factory=list, max_length=3)
    steps: list[str] = Field(default_factory=list, max_length=6)
    loop: bool = False
    headline: str = Field(default="", max_length=80)
    subtitle: str = Field(default="", max_length=160)
    footer: str = Field(default="", max_length=160)
    lines: list[str] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def _check_kind(self) -> MemeScene:
        if self.kind == "chart" and not self.curves:
            raise ValueError("chart требует хотя бы одну кривую")
        if self.kind == "flowchart":
            steps = [step.strip() for step in self.steps if step.strip()]
            if not 2 <= len(steps) <= 6:
                raise ValueError("flowchart требует от 2 до 6 шагов")
            if any(len(step) > 60 for step in steps):
                raise ValueError("шаг flowchart слишком длинный")
            self.steps = steps
        if self.kind == "poster" and not self.headline.strip():
            raise ValueError("poster требует headline")
        if self.kind == "dialogue":
            lines = [line.strip() for line in self.lines if line.strip()]
            if not 2 <= len(lines) <= 4:
                raise ValueError("dialogue требует от 2 до 4 реплик")
            if any(len(line) > 80 for line in lines):
                raise ValueError("реплика dialogue слишком длинная")
            self.lines = lines
        return self


def parse_meme_scene(raw: str) -> MemeScene:
    """Разбирает JSON-сцену мема из ответа LLM."""

    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise MemeError("LLM не вернул JSON мема")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise MemeError("некорректный JSON мема") from exc
    if not isinstance(data, dict):
        raise MemeError("JSON мема должен быть объектом")
    try:
        return MemeScene.model_validate(data)
    except ValidationError as exc:
        raise MemeError("сцена мема не прошла проверку") from exc


@dataclass(frozen=True)
class MemeResult:
    png: bytes
    kind: str
    title: str


def build_scene_messages(*, idea: str, context: str = "") -> list[dict[str, str]]:
    user_content = f"Идея мема: {idea.strip()}"
    context_lines = [
        line.strip() for line in (context or "").splitlines() if line.strip()
    ]
    context_clean = "\n".join(context_lines)[:1500]
    if context_clean:
        user_content += f"\nКонтекст:\n{context_clean}"
    return [
        {"role": "system", "content": MEME_SCENE_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _scene_title(scene: MemeScene, fallback_idea: str) -> str:
    for candidate in (
        scene.title,
        scene.headline,
        scene.steps[0] if scene.steps else "",
        scene.lines[0] if scene.lines else "",
    ):
        cleaned = " ".join(candidate.split()).strip()
        if cleaned:
            return cleaned[:80]
    return " ".join(fallback_idea.split()).strip()[:80] or "мем"


class MemeService:
    """Рисованные мемы: LLM придумывает сцену, Pillow рисует PNG."""

    def __init__(self, config: MemesConfig, llm: LLMService | None = None) -> None:
        self._config = config
        self._llm = llm

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def allows_chat(self, chat_id: int) -> bool:
        if not self._config.enabled:
            return False
        if not self._config.chat_ids:
            return True
        return chat_id in self._config.chat_ids

    async def generate(self, *, idea: str, context: str = "") -> MemeResult:
        if self._llm is None:
            raise MemeError("LLM для мемов не настроен")
        messages = build_scene_messages(idea=idea, context=context)
        raw = await self._llm.complete_raw(
            messages,
            max_tokens=self._config.max_output_tokens,
            temperature=0.9,
            thinking_disabled=True,
        )
        scene = parse_meme_scene(raw)
        png = render_meme(scene, font_path=self._config.font_path or None)
        return MemeResult(png=png, kind=scene.kind, title=_scene_title(scene, idea))


# ---------------------------------------------------------------------------
# Рендеринг (Pillow)
# ---------------------------------------------------------------------------

_CANVAS = 1080
_PAPER = (255, 255, 255)
_INK = (26, 26, 26)
_WHITE = (255, 255, 255)
_POSTER_BG = (13, 13, 13)
_PALETTE = ((26, 26, 26), (190, 55, 55), (46, 88, 170))

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
)


def resolve_font_path(configured: str | None = None) -> str:
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    candidates.extend(_FONT_CANDIDATES)
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise MemeError("не найден шрифт с кириллицей")


def _require_pillow() -> None:
    if Image is None or ImageDraw is None or ImageFont is None:
        raise MemeError("Pillow не установлен")


def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError as exc:
        raise MemeError("не удалось загрузить шрифт") from exc


def _text_width(draw: Any, text: str, font: Any) -> float:
    return draw.textlength(text, font=font)


def _wrap_text(draw: Any, text: str, font: Any, max_width: float) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _fit_font(
    draw: Any,
    path: str,
    text: str,
    max_width: float,
    *,
    max_size: int,
    min_size: int = 18,
    max_lines: int = 1,
) -> tuple[Any, list[str]]:
    for size in range(max_size, min_size - 1, -2):
        font = _load_font(path, size)
        if max_lines == 1:
            if _text_width(draw, text, font) <= max_width:
                return font, [text]
            continue
        lines = _wrap_text(draw, text, font, max_width)
        if len(lines) <= max_lines and all(
            _text_width(draw, line, font) <= max_width for line in lines
        ):
            return font, lines
    font = _load_font(path, min_size)
    lines = _wrap_text(draw, text, font, max_width)
    if max_lines == 1:
        lines = lines[:1]
    return font, lines[:max_lines]


def _draw_lines(
    draw: Any,
    lines: list[str],
    font: Any,
    *,
    center_x: float,
    top: float,
    fill: tuple[int, int, int] = _INK,
    spacing: float = 1.25,
) -> float:
    y = top
    for line in lines:
        draw.text((center_x, y), line, font=font, fill=fill, anchor="ma")
        y += font.size * spacing
    return y


def _draw_header(
    draw: Any,
    path: str,
    scene: MemeScene,
    *,
    fill: tuple[int, int, int] = _INK,
    top: float = 44,
    max_width: float = 940,
) -> float:
    title = scene.title.strip()
    if not title:
        return top
    font, lines = _fit_font(
        draw,
        path,
        title,
        max_width,
        max_size=48,
        min_size=26,
        max_lines=2,
    )
    return _draw_lines(draw, lines, font, center_x=_CANVAS / 2, top=top, fill=fill)


def _draw_caption(
    draw: Any,
    path: str,
    caption: str,
    *,
    fill: tuple[int, int, int] = _INK,
    bottom: float = 1040,
    max_width: float = 940,
) -> None:
    text = caption.strip()
    if not text:
        return
    font, lines = _fit_font(
        draw,
        path,
        text,
        max_width,
        max_size=32,
        min_size=20,
        max_lines=2,
    )
    line_h = font.size * 1.25
    top = bottom - line_h * len(lines)
    _draw_lines(draw, lines, font, center_x=_CANVAS / 2, top=top, fill=fill)


def _scene_rng(scene: MemeScene) -> random.Random:
    seed_text = f"{scene.kind}:{scene.title}:{scene.caption}:{scene.headline}"
    return random.Random(sum(ord(char) for char in seed_text))


def _wobble(
    draw: Any,
    points: list[tuple[float, float]],
    *,
    width: int,
    fill: tuple[int, int, int],
    rng: random.Random,
    amp: float = 1.8,
) -> None:
    if len(points) < 2:
        return
    result: list[tuple[float, float]] = [points[0]]
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length == 0:
            continue
        steps = max(1, int(length / 70))
        nx, ny = -dy / length, dx / length
        for index in range(1, steps + 1):
            t = index / steps
            x = x1 + dx * t
            y = y1 + dy * t
            if index != steps:
                jitter = rng.uniform(-amp, amp)
                x += nx * jitter
                y += ny * jitter
            result.append((x, y))
    draw.line(result, fill=fill, width=width, joint="curve")


def _arrow_head(
    draw: Any,
    tip: tuple[float, float],
    prev: tuple[float, float],
    *,
    size: float = 18,
    width: int = 4,
    fill: tuple[int, int, int] = _INK,
) -> None:
    dx, dy = tip[0] - prev[0], tip[1] - prev[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    left = (tip[0] - ux * size + px * size * 0.6, tip[1] - uy * size + py * size * 0.6)
    right = (tip[0] - ux * size - px * size * 0.6, tip[1] - uy * size - py * size * 0.6)
    draw.line([left, tip, right], fill=fill, width=width, joint="curve")


def _draw_arrow(
    draw: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    rng: random.Random,
    width: int = 4,
    fill: tuple[int, int, int] = _INK,
) -> None:
    _wobble(draw, [start, end], width=width, fill=fill, rng=rng, amp=1.2)
    _arrow_head(draw, end, start, width=width, fill=fill)


def _smooth(points: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    for _ in range(iterations):
        if len(points) < 3:
            break
        result: list[tuple[float, float]] = [points[0]]
        for p0, p1 in zip(points, points[1:]):
            result.append((p0[0] * 0.75 + p1[0] * 0.25, p0[1] * 0.75 + p1[1] * 0.25))
            result.append((p0[0] * 0.25 + p1[0] * 0.75, p0[1] * 0.25 + p1[1] * 0.75))
        result.append(points[-1])
        points = result
    return points


def _paste_rotated_text(
    canvas: Any,
    text: str,
    font: Any,
    *,
    x_center: int,
    y_center: int,
    fill: tuple[int, int, int],
) -> None:
    probe = Image.new("RGBA", (10, 10))
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    layer = Image.new("RGBA", (width + 8, height + 8), (255, 255, 255, 0))
    layer_draw = ImageDraw.Draw(layer)
    layer_draw.text((4 - bbox[0], 4 - bbox[1]), text, font=font, fill=(*fill, 255))
    rotated = layer.rotate(90, expand=True)
    canvas.paste(
        rotated,
        (x_center - rotated.width // 2, y_center - rotated.height // 2),
        rotated,
    )


def _encode(canvas: Any) -> bytes:
    buffer = BytesIO()
    canvas.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _render_chart(scene: MemeScene, path: str) -> Any:
    canvas = Image.new("RGB", (_CANVAS, _CANVAS), _PAPER)
    draw = ImageDraw.Draw(canvas)
    rng = _scene_rng(scene)
    header_bottom = _draw_header(draw, path, scene)

    plot_left, plot_right = 140, 1000
    plot_top = max(200, header_bottom + 70)
    plot_bottom = 830
    _wobble(
        draw,
        [(plot_left, plot_bottom), (plot_right, plot_bottom)],
        width=4,
        fill=_INK,
        rng=rng,
    )
    _wobble(
        draw,
        [(plot_left, plot_bottom), (plot_left, plot_top)],
        width=4,
        fill=_INK,
        rng=rng,
    )

    for index, curve in enumerate(scene.curves):
        color = _PALETTE[index % len(_PALETTE)]
        points = [
            (
                plot_left + x * (plot_right - plot_left),
                plot_bottom - y * (plot_bottom - plot_top),
            )
            for x, y in curve.points
        ]
        smoothened = _smooth(points)
        _wobble(draw, smoothened, width=5, fill=color, rng=rng, amp=1.2)
        label = curve.label.strip()
        if label:
            label_font = _load_font(path, 26)
            lx, ly = smoothened[-1]
            text_width = _text_width(draw, label, label_font)
            if lx + text_width + 10 > plot_right:
                tx = lx - text_width - 10
            else:
                tx = lx + 10
            ty = max(plot_top, min(plot_bottom - 34, ly - 36))
            bbox = draw.textbbox((tx, ty), label, font=label_font)
            draw.rectangle(
                (bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2),
                fill=_PAPER,
            )
            draw.text((tx, ty), label, font=label_font, fill=color)

    if scene.x_label.strip():
        font = _load_font(path, 28)
        draw.text((_CANVAS / 2, 862), scene.x_label.strip(), font=font, fill=_INK, anchor="ma")
    if scene.y_label.strip():
        font = _load_font(path, 28)
        _paste_rotated_text(
            canvas,
            scene.y_label.strip(),
            font,
            x_center=56,
            y_center=(plot_top + plot_bottom) // 2,
            fill=_INK,
        )
    _draw_caption(draw, path, scene.caption)
    return canvas


def _render_flowchart(scene: MemeScene, path: str) -> Any:
    canvas = Image.new("RGB", (_CANVAS, _CANVAS), _PAPER)
    draw = ImageDraw.Draw(canvas)
    rng = _scene_rng(scene)
    header_bottom = _draw_header(draw, path, scene)

    steps = scene.steps
    count = len(steps)
    area_top = max(170, header_bottom + 40)
    area_bottom = 900
    gap = 44 if count <= 4 else 30
    box_height = min(110, max(56, (area_bottom - area_top - gap * (count - 1)) // count))
    total = count * box_height + gap * (count - 1)
    y = area_top + max(0, (area_bottom - area_top - total) // 2)

    if scene.loop:
        box_left, box_right = 130, 700
    else:
        box_left, box_right = 220, 860
    box_width = box_right - box_left
    center_x = (box_left + box_right) / 2

    boxes: list[tuple[float, float]] = []
    for step in steps:
        draw.rounded_rectangle(
            (box_left, y, box_right, y + box_height),
            radius=18,
            outline=_INK,
            width=4,
            fill=_PAPER,
        )
        font, lines = _fit_font(
            draw,
            path,
            step,
            box_width - 60,
            max_size=min(34, box_height - 24),
            min_size=18,
            max_lines=2,
        )
        line_h = font.size * 1.2
        text_top = y + (box_height - line_h * len(lines)) / 2
        _draw_lines(draw, lines, font, center_x=center_x, top=text_top)
        boxes.append((y, y + box_height))
        y += box_height + gap

    for index in range(count - 1):
        start_y = boxes[index][1]
        end_y = boxes[index + 1][0]
        _draw_arrow(draw, (center_x, start_y), (center_x, end_y), rng=rng)

    if scene.loop and count >= 2:
        first_center = (boxes[0][0] + boxes[0][1]) / 2
        last_center = (boxes[-1][0] + boxes[-1][1]) / 2
        loop_x = 860.0
        path_points = [
            (box_right, last_center),
            (loop_x, last_center),
            (loop_x, first_center),
            (box_right, first_center),
        ]
        _wobble(draw, path_points, width=4, fill=_INK, rng=rng, amp=1.2)
        _arrow_head(draw, (box_right, first_center), (loop_x, first_center))

    _draw_caption(draw, path, scene.caption)
    return canvas


def _render_poster(scene: MemeScene, path: str) -> Any:
    canvas = Image.new("RGB", (_CANVAS, _CANVAS), _POSTER_BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((48, 48, _CANVAS - 48, _CANVAS - 48), outline=_WHITE, width=8)

    max_width = 820
    headline = scene.headline.strip().upper()
    font, lines = _fit_font(
        draw,
        path,
        headline,
        max_width,
        max_size=140,
        min_size=48,
        max_lines=2,
    )
    line_h = font.size * 1.2
    top = 300 - (line_h * len(lines)) / 2
    headline_bottom = _draw_lines(
        draw,
        lines,
        font,
        center_x=_CANVAS / 2,
        top=top,
        fill=_WHITE,
        spacing=1.2,
    )

    subtitle = scene.subtitle.strip()
    subtitle_bottom = headline_bottom
    if subtitle:
        sub_font, sub_lines = _fit_font(
            draw,
            path,
            subtitle,
            max_width,
            max_size=52,
            min_size=28,
            max_lines=3,
        )
        subtitle_bottom = _draw_lines(
            draw,
            sub_lines,
            sub_font,
            center_x=_CANVAS / 2,
            top=headline_bottom + 70,
            fill=_WHITE,
        )

    footer = scene.footer.strip() or scene.caption.strip()
    if footer:
        if subtitle_bottom < 640:
            draw.line((340, 700, 740, 700), fill=_WHITE, width=4)
        _draw_caption(draw, path, footer, fill=_WHITE, bottom=930, max_width=max_width)
    return canvas


def _draw_figure(draw: Any, center_x: float) -> None:
    head_top, head_bottom = 690, 778
    draw.ellipse((center_x - 44, head_top, center_x + 44, head_bottom), outline=_INK, width=4)
    draw.line((center_x, head_bottom, center_x, 866), fill=_INK, width=4)
    draw.line((center_x, 804, center_x - 54, 844), fill=_INK, width=4)
    draw.line((center_x, 804, center_x + 54, 844), fill=_INK, width=4)
    draw.line((center_x, 866, center_x - 40, 946), fill=_INK, width=4)
    draw.line((center_x, 866, center_x + 40, 946), fill=_INK, width=4)


def _render_dialogue(scene: MemeScene, path: str) -> Any:
    canvas = Image.new("RGB", (_CANVAS, _CANVAS), _PAPER)
    draw = ImageDraw.Draw(canvas)
    header_bottom = _draw_header(draw, path, scene)

    left_speaker = 250
    right_speaker = 830
    _draw_figure(draw, left_speaker)
    _draw_figure(draw, right_speaker)

    lines = scene.lines
    area_top = max(140, header_bottom + 30)
    area_bottom = 640
    bubble_width = 420
    gap = 18

    chosen: tuple[Any, list[list[str]], int] | None = None
    for size in range(34, 19, -2):
        font = _load_font(path, size)
        wrapped = [_wrap_text(draw, line, font, bubble_width - 56) for line in lines]
        line_h = int(size * 1.25)
        heights = [len(item) * line_h + 32 for item in wrapped]
        total = sum(heights) + gap * (len(lines) - 1)
        if total <= area_bottom - area_top:
            chosen = (font, wrapped, line_h)
            break
    if chosen is None:
        font = _load_font(path, 20)
        wrapped = [_wrap_text(draw, line, font, bubble_width - 56) for line in lines]
        line_h = int(20 * 1.25)
        heights = [len(item) * line_h + 32 for item in wrapped]
        chosen = (font, wrapped, line_h)
    else:
        heights = [len(item) * chosen[2] + 32 for item in chosen[1]]
    font, wrapped, line_h = chosen

    y = area_top
    for index, (text_lines, height) in enumerate(zip(wrapped, heights)):
        is_left = index % 2 == 0
        if is_left:
            x0, x1 = 60, 60 + bubble_width
        else:
            x0, x1 = _CANVAS - 60 - bubble_width, _CANVAS - 60
        draw.rounded_rectangle((x0, y, x1, y + height), radius=22, outline=_INK, width=4, fill=_PAPER)
        # Хвостик пузыря в сторону говорящего.
        tip_x = x0 + 70 if is_left else x1 - 70
        tail_base_left = tip_x - 18
        tail_base_right = tip_x + 18
        draw.line(
            [(tail_base_left, y + height), (tip_x, y + height + 24), (tail_base_right, y + height)],
            fill=_INK,
            width=4,
        )
        text_y = y + 16
        for line in text_lines:
            draw.text((x0 + 28, text_y), line, font=font, fill=_INK, anchor="la")
            text_y += line_h
        y += height + gap

    _draw_caption(draw, path, scene.caption)
    return canvas


_RENDERERS = {
    "chart": _render_chart,
    "flowchart": _render_flowchart,
    "poster": _render_poster,
    "dialogue": _render_dialogue,
}


def render_meme(scene: MemeScene, *, font_path: str | None = None) -> bytes:
    """Рисует сцену мема и возвращает PNG-байты."""

    _require_pillow()
    path = resolve_font_path(font_path)
    renderer = _RENDERERS[scene.kind]
    canvas = renderer(scene, path)
    return _encode(canvas)
