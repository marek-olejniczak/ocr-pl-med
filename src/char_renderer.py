"""Per-character text renderer with character-level transforms.

Renders each character as an individual image, applies per-character
distortions (rotation, scaling, stroke variation), then composites
them onto a single canvas with baseline wander and spacing jitter.
"""

import math
import random
from typing import Callable, Optional

from PIL import Image, ImageDraw, ImageFont

from transforms import (
    AugmentConfig,
    char_rotate,
    char_scale,
    char_stroke_variation,
    WordStyle,
)

# Below this font size, stroke dilation (MaxFilter) fuses adjacent strokes
# of narrow handwriting fonts into unreadable blobs — skip thickening there
THICKEN_MIN_FONT_SIZE = 24

# A glyph hook returns this for a character that an earlier glyph already
# drew (the inner letters of a ligature): nothing is pasted, the pen stays.
SKIP = "skip"


def _render_single_char(
    char: str, font: ImageFont.FreeTypeFont
) -> tuple[Image.Image, int]:
    """Render a single character on a transparent RGBA canvas.

    Args:
        char: Single character string.
        font: Loaded PIL font.

    Returns:
        Tuple of (RGBA image with transform margin, font advance width).
        The advance width is used for spacing instead of the image width,
        so characters are placed at natural font-defined distances.
    """
    # Measure character size
    tmp = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp)
    bbox = tmp_draw.textbbox((0, 0), char, font=font)

    # Font advance width — the distance the cursor should move
    advance_w = int(font.getlength(char))

    # bbox = (left, top, right, bottom) — can have negative offsets
    char_w = bbox[2] - bbox[0]
    char_h = bbox[3] - bbox[1]

    # Add margin for transforms (rotation/scaling may expand the character)
    margin = max(4, int(max(char_w, char_h) * 0.2))
    canvas_w = char_w + 2 * margin
    canvas_h = char_h + 2 * margin

    if canvas_w < 1 or canvas_h < 1:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0)), advance_w

    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Position the character so its content starts at (margin, margin)
    x_offset = margin - bbox[0]
    y_offset = margin - bbox[1]
    draw.text((x_offset, y_offset), char, fill=(0, 0, 0, 255), font=font)
    # Row of the writing line inside this image (default anchor: y is the
    # ascender line). Only read when the caller asks for a common baseline.
    img.info["baseline"] = y_offset + font.getmetrics()[0]
    # Column of the pen position (the glyph's origin) inside this image.
    img.info["origin"] = x_offset

    return img, advance_w


def _baseline_offset(index: int, total: int, amplitude: float) -> int:
    """Calculate vertical baseline offset for a character position.

    Uses a combination of a slow sine wave and small random jitter
    to simulate natural handwriting baseline wander.

    Args:
        index: Character index in the string.
        total: Total number of characters.
        amplitude: Maximum vertical offset in pixels.

    Returns:
        Vertical offset in pixels.
    """
    if total <= 1 or amplitude == 0:
        return 0

    # Low-frequency wave
    phase = random.uniform(0, 2 * math.pi)  # phase is per-string, seeded outside ideally
    wave = math.sin(phase + (index / max(total - 1, 1)) * math.pi * 2) * amplitude

    # Small random jitter
    jitter = random.uniform(-amplitude * 0.3, amplitude * 0.3)

    return int(wave + jitter)


def render_text_per_char(
    text: str,
    font_path: str,
    font_size: Optional[int] = None,
    padding: int = 15,
    config: Optional[AugmentConfig] = None,
    word_style: Optional[WordStyle] = None,
    glyph_hook: Optional[Callable] = None,
    kern_hook: Optional[Callable[[int], float]] = None,
    baseline: bool = False,
) -> tuple[Image.Image, list[int]]:
    """Render text character-by-character with per-character transforms.

    Each character is rendered individually, optionally distorted,
    then composited with baseline wander and spacing jitter.

    Args:
        text: Text string to render.
        font_path: Path to a .ttf font file.
        font_size: Font size in pixels. Random 32-72 if None.
        padding: Padding around the text in pixels.
        config: Augmentation configuration. Uses defaults if None.
        word_style: Optional pre-existing WordStyle to reuse across calls.
            When provided, all renders share the same base rotation/scale/thicken
            decision (e.g. for filling a whole form with one handwriter's style).
        glyph_hook: Optional f(index, char, font) -> (RGBA image, advance),
            None or SKIP; replaces the plain glyph of that character
            (line_glyphs.py). SKIP draws nothing: the character is part of a
            ligature drawn at an earlier index.
        kern_hook: Optional f(index) -> extra pixels before that character
            (negative pulls it onto the previous one).
        baseline: Put every glyph where the font puts it: standing on one
            writing line (descenders below, commas on it) and starting at
            the pen position. Off, each glyph is centred on the line height
            and on its advance width, which is how every dataset up to
            generator v3 was drawn; a glyph whose ink is not centred in its
            advance (a stray speck far to one side is enough) then lands
            on its neighbour.

    Returns:
        Tuple of (image, bbox) where bbox is [x_min, y_min, x_max, y_max].
    """
    if font_size is None:
        font_size = random.randint(32, 72)

    if config is None:
        config = AugmentConfig()

    try:
        font = ImageFont.truetype(font_path, font_size)
    except (OSError, IOError):
        font = ImageFont.load_default()

    char_cfg = config.char
    line_cfg = config.line

    # Use provided word style, or pick a fresh one for this render
    if word_style is None:
        word_style = WordStyle.random(char_cfg) if char_cfg.enabled else None

    # Stroke dilation only helps at larger sizes. At small font sizes the
    # MaxFilter fuses adjacent strokes of narrow fonts (JustAnotherHand etc.)
    # into an unreadable smudge, so we skip it below this threshold.
    do_thicken = (
        word_style is not None
        and word_style.do_thicken
        and font_size >= THICKEN_MIN_FONT_SIZE
    )

    # Horizontal looseness: Google handwriting fonts are very condensed
    # compared to real pen writing — widen glyphs and add letter spacing
    x_stretch = word_style.x_stretch if word_style is not None else 1.0
    tracking_px = (word_style.tracking_ratio * font_size) if word_style is not None else 0.0

    # Render each character individually
    char_entries: list[tuple[Image.Image, int]] = []  # (image, advance_width)
    # Per entry: rows from the image top down to the writing line (None when
    # unknown), and whether the entry is a skipped ligature member.
    above: list[Optional[float]] = []
    origins: list[Optional[float]] = []  # columns from the image left to the pen position
    skipped: list[bool] = []
    for index, char in enumerate(text):
        if char == " ":
            # For spaces, use font's space advance width
            space_w = max(1, int(font.getlength(" ")))
            space_img = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
            char_entries.append((space_img, space_w))
            above.append(None)
            origins.append(None)
            skipped.append(False)
            continue

        hooked = glyph_hook(index, char, font) if glyph_hook is not None else None
        if hooked is SKIP:
            # Draw the numbers this character would have used, so the rest of
            # the line does not depend on whether a ligature was taken.
            if char_cfg.enabled and word_style is not None:
                word_style.char_rotation()
                word_style.char_scale()
            char_entries.append((Image.new("RGBA", (1, 1), (0, 0, 0, 0)), 0))
            above.append(None)
            origins.append(None)
            skipped.append(True)
            continue
        char_img, advance_w = hooked if hooked is not None else _render_single_char(char, font)
        # Writing line as an offset from the image centre: rotation (about the
        # centre, expanding) keeps it, scaling scales it.
        base_row = char_img.info.get("baseline")
        base_off = None if base_row is None else base_row - char_img.height / 2
        origin_col = char_img.info.get("origin")
        origin_off = None if origin_col is None else origin_col - char_img.width / 2

        # Apply character-level transforms with word-consistent style
        if char_cfg.enabled and word_style is not None:
            char_img = char_rotate(char_img, word_style.char_rotation())
            h_before = char_img.height
            char_img = char_scale(char_img, word_style.char_scale())
            if base_off is not None:
                base_off *= char_img.height / max(1, h_before)
            if origin_off is not None:
                origin_off *= char_img.height / max(1, h_before)
            if do_thicken:
                char_img = char_stroke_variation(char_img, word_style.thicken_kernel)
        above.append(None if base_off is None else char_img.height / 2 + base_off)
        skipped.append(False)
        origins.append(origin_off)  # completed below, once the glyph is stretched

        # Widen the glyph itself (condensed font -> natural pen width)
        if x_stretch != 1.0 and char_img.width > 1:
            char_img = char_img.resize(
                (max(1, int(char_img.width * x_stretch)), char_img.height),
                Image.BICUBIC,
            )

        if origins[-1] is not None:
            origins[-1] = char_img.width / 2 + origins[-1] * x_stretch
        char_entries.append((char_img, advance_w))

    if not char_entries:
        img = Image.new("RGB", (2 * padding, 2 * padding), "white")
        return img, [padding, padding, padding, padding]

    # Calculate total canvas size using font advance widths (not image widths),
    # accounting for glyph stretch and letter tracking
    total_advance = sum(int(adv * x_stretch) for _, adv in char_entries)
    total_advance += int(tracking_px * (len(char_entries) - sum(skipped)))
    max_height = max(ci.height for ci, _ in char_entries)
    # Common writing line: the tallest reach above it and the deepest below.
    line_above = line_height = 0
    if baseline:
        tops = [a if a is not None else float(ci.height)
                for (ci, _), a in zip(char_entries, above)]
        line_above = int(math.ceil(max(tops)))
        line_below = int(math.ceil(max(ci.height - t for (ci, _), t in zip(char_entries, tops))))
        line_height = line_above + max(0, line_below)

    # Pick a linear baseline drift for this render: the whole line gradually
    # climbs or falls (very characteristic of handwriting on unruled fields)
    if line_cfg.enabled and line_cfg.baseline_drift_max_px > 0:
        drift_total = random.uniform(
            -line_cfg.baseline_drift_max_px, line_cfg.baseline_drift_max_px
        )
    else:
        drift_total = 0.0

    # Add extra space for spacing jitter, baseline wander and drift
    jitter_budget = int(abs(line_cfg.spacing_jitter_px) * len(char_entries)) if line_cfg.enabled else 0
    wander_budget = int(line_cfg.baseline_wander_amplitude * 3) if line_cfg.enabled else 0
    drift_budget = int(abs(drift_total)) + 1 if drift_total else 0

    canvas_w = total_advance + jitter_budget + 2 * padding + max_height  # extra for overhang
    canvas_h = ((line_height if baseline else max_height)
                + wander_budget + 2 * drift_budget + 2 * padding)

    canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 255))

    # Composite characters using font advance widths for cursor movement
    x_cursor = padding
    text_min_x = canvas_w
    text_min_y = canvas_h
    text_max_x = 0
    text_max_y = 0

    n_chars = len(char_entries)
    for i, (char_img, advance_w) in enumerate(char_entries):
        # Baseline wander
        if line_cfg.enabled and line_cfg.baseline_wander_amplitude > 0:
            y_offset = _baseline_offset(i, n_chars, line_cfg.baseline_wander_amplitude)
        else:
            y_offset = 0

        if skipped[i]:
            # Part of a ligature already on the canvas; the jitter is still
            # drawn so the following letters land where they would anyway.
            if line_cfg.enabled and line_cfg.spacing_jitter_px > 0:
                random.uniform(-line_cfg.spacing_jitter_px, line_cfg.spacing_jitter_px)
            continue

        if kern_hook is not None and i > 0:
            x_cursor += int(kern_hook(i))

        # Linear drift: 0 at the first character, full drift at the last
        if drift_total:
            y_offset += int(drift_total * i / max(n_chars - 1, 1))

        if baseline:
            # Stand the glyph on the writing line + wander + drift
            top = above[i] if above[i] is not None else float(char_img.height)
            y_pos = (
                padding + int(round(line_above - top))
                + wander_budget // 2 + drift_budget + y_offset
            )
        else:
            # Vertical centering + wander + drift
            y_pos = (
                padding + (max_height - char_img.height) // 2
                + wander_budget // 2 + drift_budget + y_offset
            )

        eff_advance = int(advance_w * x_stretch)

        if baseline and origins[i] is not None:
            # The glyph starts at the pen position, as the font intends
            x_pos = x_cursor - int(round(origins[i]))
        else:
            # Center the character image on the advance position
            x_pos = x_cursor - (char_img.width - eff_advance) // 2

        # Ensure within bounds
        y_pos = max(0, min(y_pos, canvas_h - char_img.height))
        x_pos = max(0, min(x_pos, canvas_w - char_img.width))

        # Paste with alpha compositing
        canvas.paste(char_img, (x_pos, y_pos), char_img)

        # Track bounding box
        content_bbox = char_img.getbbox()
        if content_bbox is not None:
            text_min_x = min(text_min_x, x_pos)
            text_min_y = min(text_min_y, y_pos)
            text_max_x = max(text_max_x, x_pos + char_img.width)
            text_max_y = max(text_max_y, y_pos + char_img.height)

        # Advance cursor: stretched advance width + letter tracking + jitter
        x_cursor += eff_advance + int(tracking_px)
        if line_cfg.enabled and line_cfg.spacing_jitter_px > 0:
            jitter = random.uniform(-line_cfg.spacing_jitter_px, line_cfg.spacing_jitter_px)
            x_cursor += int(jitter)

    # If no character produced any ink (e.g. tiny canvas, missing glyphs),
    # fall back to a minimal blank image instead of crashing on an inverted crop
    if text_max_x <= 0 or text_max_y <= 0 or text_min_x >= canvas_w or text_min_y >= canvas_h:
        blank = Image.new("RGB", (2 * padding, 2 * padding), (255, 255, 255))
        return blank, [padding, padding, padding, padding]

    # Crop canvas to content + padding
    content_right = min(text_max_x + padding, canvas_w)
    content_bottom = min(text_max_y + padding, canvas_h)
    content_left = max(text_min_x - padding, 0)
    content_top = max(text_min_y - padding, 0)

    # Final guard against inverted bounds (shouldn't happen after the check above
    # but keeps the function bulletproof for edge cases)
    if content_right <= content_left or content_bottom <= content_top:
        blank = Image.new("RGB", (2 * padding, 2 * padding), (255, 255, 255))
        return blank, [padding, padding, padding, padding]

    canvas = canvas.crop((content_left, content_top, content_right, content_bottom))

    # Update bbox relative to cropped image
    final_bbox = [
        text_min_x - content_left,
        text_min_y - content_top,
        text_max_x - content_left,
        text_max_y - content_top,
    ]

    # Convert to RGB
    result = Image.new("RGB", canvas.size, (255, 255, 255))
    result.paste(canvas, (0, 0), canvas)

    return result, final_bbox
