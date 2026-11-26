"""Generate standalone handwritten line images for OCR training.

The line-detection model hands the OCR model cropped text lines, so this
script produces exactly that: one short image per line plus the transcription
that was written into it.

Lines are rendered from scratch rather than cropped out of generated forms,
which gives unlimited volume and full control over content — at the cost of
having to recreate the conditions a real crop arrives in. Three things do
that work here:

    paper background — the tone and grain of a scanned sheet, sometimes with
        the dotted or ruled fill-in line the writing sat on
    imperfect framing — a detector's box is never pixel-tight, so margins are
        random and occasionally clip a few pixels of ink
    scan profiles — the same clean colour / grayscale / photocopy simulation
        the full-page generator applies

Content, fonts, handwriting style and sanitization are shared with the form
filler, so the OCR model sees the same medical vocabulary and the same hands.

Usage:
    python src/generate_ocr_lines.py --output-dir output/ocr_lines --count 50000
"""

import argparse
import copy
import json
import random
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset_card import build_card, write_card, update_registry
from field_content import generate_field_content
from fill_form import (
    EXCLUDED_FONTS,
    FORM_FONT_SIZE_RANGE,
    INK_BLACK,
    INK_BLUE,
    PEN_FADE_PROB,
    _make_ink_mask,
    apply_pen_fade,
    apply_scan_augmentation,
)
from line_effects import (
    ELASTIC_PROB,
    GRID_PAPER_PROB,
    IMAGE_FAMILIES,
    MORPHOLOGY_PROB,
    NEIGHBOUR_GLYPH_PROB,
    PHONE_PHOTO_PROB,
    apply_elastic,
    apply_morphology,
    draw_grid_paper,
    finish_capture,
    intrude_neighbour_glyphs,
)
import line_glyphs
from line_glyphs import (
    GLYPH_FAMILIES,
    V4_FAMILIES,
    family_rng,
    make_glyph_hook,
    plan_diacritics,
    plan_joins,
    plan_ligatures,
    plan_variants,
)
import ocr_content
from ocr_content import CONTENT_FAMILIES, LinePools, generate_line_content
from renderer import find_fonts
from transforms import AugmentConfig, WordStyle
from vocabulary import Vocabulary

# Every switchable behaviour, by name. `--disable` takes any subset; the
# ablation study turns them off one at a time.
ALL_FAMILIES = CONTENT_FAMILIES + IMAGE_FAMILIES + GLYPH_FAMILIES + V4_FAMILIES
# The generator v2 families. The robustness and validation sets were built
# from these and stay reproducible by passing them as `enabled`.
V2_FAMILIES = CONTENT_FAMILIES + IMAGE_FAMILIES

# Width the line is asked to fill, in pixels. Spans a short date to a full
# diagnosis running the width of a form field.
TARGET_WIDTH_RANGE = (120, 1400)
# Content kinds and how often each is drawn: letters dominate real fill-ins.
CONTENT_KINDS = [("t", 0.70), ("n", 0.22), ("mix", 0.08)]
# Paper tone the line was written on
PAPER_BASE = (252, 250, 247)
# Margin around the ink, as a fraction of text height. The detector's box is
# never tight, so this is deliberately wide and occasionally negative.
MARGIN_FRAC_RANGE = (-0.08, 0.55)
# Probability the crop shows the fill-in rule the text was written on
RULE_PROB = 0.35
# Probability a neighbouring line bleeds into the top or bottom edge
NEIGHBOUR_BLEED_PROB = 0.18


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render standalone handwritten line images for OCR training."
    )
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--count", type=int, default=50000,
                        help="Number of line images to render (default: 50000).")
    parser.add_argument("--font-dir", type=str, default="resources/fonts")
    parser.add_argument("--extra-font-dir", type=str, default=None,
                        help="A second font directory mixed into the set (generator v5: the "
                             "Google fonts next to the handwriting fonts). Fonts whose file "
                             "name is also in --font-dir are left out. Needs balanced_fonts.")
    parser.add_argument("--extra-font-share", type=float, default=0.20,
                        help="Share of lines written with the --extra-font-dir fonts "
                             "(default: 0.20).")
    parser.add_argument("--resource-dir", type=str, default="resources")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-frac", type=float, default=0.05,
                        help="Fraction held out for validation (default: 0.05).")
    parser.add_argument("--no-scan", action="store_true",
                        help="Skip scan simulation (clean renders).")
    parser.add_argument(
        "--disable", type=str, default="",
        help="Comma-separated augmentation families to switch off. One of: "
             + ", ".join(ALL_FAMILIES) + ". 'all' disables every family "
             "(the pre-phase-1 renderer).",
    )
    parser.add_argument(
        "--line-seeds", action="store_true",
        help="Reseed the generators before every line from (seed, line). A "
             "line then never shifts the random stream of the next one, so "
             "sets that differ in one family share everything else line for "
             "line (generator v3 ablation). Off reproduces the older sets.",
    )
    parser.add_argument(
        "--start-index", type=int, default=0,
        help="First line number (image name). With --line-seeds a set can be "
             "rendered in pieces by parallel runs and joined; the lines come "
             "out the same as in one run.",
    )
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--note", type=str, default="")
    parser.add_argument(
        "--registry",
        type=str,
        default=None,
        help="Registry file to update (default: docs/datasets.md in the repo). "
             "Pass 'none' to skip the registry — use this for throwaway runs, "
             "which should not append rows to the repo's registry.",
    )
    return parser.parse_args()


def balanced_font(fonts: list[str], seed: int, index: int) -> str:
    """The font of line `index` when every font gets the same share.

    Lines are taken in blocks of len(fonts); inside a block each font is used
    once, in an order shuffled from (seed, block). The choice depends only on
    the line number, so a set rendered in parallel pieces comes out the same.
    """
    ordered = sorted(fonts)
    block, slot = divmod(index, len(ordered))
    order = random.Random(zlib.crc32(f"{seed}|fonts|{block}".encode())).sample(
        range(len(ordered)), len(ordered))
    return ordered[order[slot]]


MIX_BLOCK = 100


def mixed_font(fonts: list[str], extra: list[str], share: float, seed: int, index: int) -> str:
    """The font of line `index` when `share` of the lines go to a second pool.

    Lines are taken in blocks of 100; round(share * 100) of them, at places
    shuffled from (seed, block), are written with the `extra` fonts and the
    rest with `fonts`. Inside each pool every font gets the same share
    (balanced_font over that pool's own running count). Like balanced_font,
    the choice depends only on the line number.
    """
    n_extra = int(round(share * MIX_BLOCK))
    block, slot = divmod(index, MIX_BLOCK)
    order = random.Random(zlib.crc32(f"{seed}|mix|{block}".encode())).sample(
        range(MIX_BLOCK), MIX_BLOCK)
    place = order[slot]
    if place < n_extra:
        return balanced_font(extra, seed, block * n_extra + place)
    return balanced_font(fonts, seed, block * (MIX_BLOCK - n_extra) + place - n_extra)


def line_seed(seed: int, index: int, attempt: int) -> int:
    """The seed of one line under --line-seeds."""
    return zlib.crc32(f"{seed}|{index}|{attempt}".encode())


def seed_line(seed: int, index: int, attempt: int) -> int:
    """Reseed `random` and numpy for one line; returns the seed used."""
    s = line_seed(seed, index, attempt)
    random.seed(s)
    np.random.seed(s)
    return s


def resolve_families(disable: str) -> set[str]:
    """Turn the --disable string into the set of ENABLED families."""
    wanted = {f.strip() for f in disable.split(",") if f.strip()}
    if "all" in wanted:
        return set()
    unknown = wanted - set(ALL_FAMILIES)
    if unknown:
        raise SystemExit(f"unknown families in --disable: {sorted(unknown)}; "
                         f"choose from {list(ALL_FAMILIES)}")
    return set(ALL_FAMILIES) - wanted


def build_line_config() -> AugmentConfig:
    """Same handwriting jitter the form filler uses, so the hands match."""
    config = AugmentConfig()
    config.char.rotation_max_deg = 2.5
    config.char.scale_min = 0.95
    config.char.scale_max = 1.05
    config.line.baseline_wander_amplitude = 1.5
    config.line.spacing_jitter_px = 0.8
    config.line.baseline_drift_max_px = 4.0
    config.paper.enabled = False
    config.scan.enabled = False
    return config


def pick_content_kind() -> str:
    kinds, weights = zip(*CONTENT_KINDS)
    return random.choices(kinds, weights=weights, k=1)[0]


def make_measure(font_path: str, font_size: int, style: WordStyle):
    """Width estimator matching what the renderer will actually draw."""
    try:
        font = ImageFont.truetype(font_path, font_size)
    except (OSError, IOError):
        font = ImageFont.load_default()
    tracking = style.tracking_ratio * font_size
    return lambda t: font.getlength(t) * style.x_stretch + tracking * len(t)


def paper_canvas(width: int, height: int) -> Image.Image:
    """A slice of scanned paper: warm-white with a little grain."""
    tone = tuple(
        max(0, min(255, c + random.randint(-4, 3))) for c in PAPER_BASE
    )
    canvas = Image.new("RGB", (width, height), tone)
    grain = np.random.normal(0, 1.6, (height, width, 1)).astype(np.float32)
    arr = np.clip(np.array(canvas, dtype=np.float32) + grain, 0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def draw_rule(canvas: Image.Image, baseline_y: int, ink: tuple[int, int, int]) -> str:
    """Draw the fill-in line the text was written on. Returns its kind."""
    draw = ImageDraw.Draw(canvas)
    faded = tuple(min(255, c + random.randint(60, 110)) for c in ink)
    y = min(canvas.height - 1, baseline_y)
    if random.random() < 0.6:
        step = random.randint(5, 9)
        for x in range(random.randint(0, step), canvas.width, step):
            draw.point((x, y), fill=faded)
        return "dotted"
    draw.line([(0, y), (canvas.width, y)], fill=faded, width=1)
    return "solid"


def bleed_neighbour(canvas: Image.Image, ink: tuple[int, int, int]) -> None:
    """Clip a sliver of the line above or below into the frame.

    A tight crop around one line often catches the descenders of the line
    above or the ascenders of the one below; the OCR model has to learn to
    ignore ink that is cut off by the frame edge.
    """
    draw = ImageDraw.Draw(canvas)
    from_top = random.random() < 0.5
    faded = tuple(min(255, c + random.randint(20, 60)) for c in ink)
    for _ in range(random.randint(2, 6)):
        x = random.uniform(0, canvas.width)
        length = random.uniform(4, 18)
        if from_top:
            y0, y1 = -random.uniform(2, 6), random.uniform(1, 4)
        else:
            y0 = canvas.height - random.uniform(1, 4)
            y1 = canvas.height + random.uniform(2, 6)
        draw.line([(x, y0), (x + random.uniform(-3, 3), y1)],
                  fill=faded, width=random.randint(1, 2))


def prepare_line(
    vocab: Vocabulary,
    fonts: list[str],
    config: AugmentConfig,
    pools: LinePools | None,
    enabled: set[str],
    font: str | None = None,
) -> dict | None:
    """Pick the hand, ink and words for one line and render the ink.

    `font` fixes the font (balanced_fonts); otherwise one is drawn at random.

    Everything up to, but not including, the paper: the result can be laid
    onto any number of canvases. The robustness set uses that to show one
    line under many conditions; render_line lays it down once.
    Returns None when no text fits.
    """
    font_path = font or random.choice(fonts)
    font_size = random.randint(*FORM_FONT_SIZE_RANGE)
    nominal_size = font_size
    if "body_size" in enabled:
        lo, hi = line_glyphs.BODY_SIZE_LIMITS
        font_size = max(lo, min(hi, round(
            font_size * line_glyphs.REF_BODY / line_glyphs.body_height(font_path))))
    style = WordStyle.random(config.char)
    style.do_thicken = False
    if "natural_spacing" in enabled:
        # A share of the small letters' height, stored as a share of the size.
        style.tracking_ratio = (random.uniform(*line_glyphs.NATURAL_TRACKING_BODY_RANGE)
                                * line_glyphs.body_height(font_path) / 100.0)
        style.x_stretch = random.uniform(*line_glyphs.NATURAL_STRETCH_RANGE)

    base_ink = random.choice([INK_BLACK, INK_BLUE])
    ink = tuple(max(0, min(255, c + random.randint(-8, 8))) for c in base_ink)

    target_width = random.randint(*TARGET_WIDTH_RANGE)
    measure = make_measure(font_path, font_size, style)
    content: dict = {}
    text, kind = generate_line_content(
        pools, vocab, measure, target_width, font_path, enabled, info=content
    )
    if not text:
        return None

    # Generator v3 glyph families. Each draws from its own generator keyed by
    # the line, so the global stream (and with it everything else about the
    # line) is the same whichever of them are on.
    key = f"{text}|{Path(font_path).name}|{font_size}|{target_width}"
    render_style, kern = style, None
    glyphs: dict = {"joins": None, "variants": None, "diacritics": None,
                    "ligatures": None, "angles": None, "baseline": "baseline" in enabled}
    if "cursive_joins" in enabled:
        record: dict = {}
        plan = plan_joins(text, font_size, family_rng("cursive_joins", key), record)
        if plan is not None:
            render_style = copy.copy(style)
            render_style.tracking_ratio, render_style.x_stretch, kern = plan
            glyphs["joins"] = record
    variants: dict = {}
    if "glyph_variants" in enabled:
        record = {}
        variants = plan_variants(text, font_path, fonts, family_rng("glyph_variants", key), record)
        glyphs["variants"] = record or None
    diacritics: dict = {}
    if "diacritic_placement" in enabled:
        ops: list = []
        diacritics = plan_diacritics(text, family_rng("diacritic_placement", key), ops)
        glyphs["diacritics"] = ops or None
    # Generator v4. A ligature is one shape written in one go: a mark on a
    # letter inside it stays where the writer put it.
    ligatures: dict = {}
    if "ligatures" in enabled:
        joined: list = []
        ligatures = plan_ligatures(text, font_path, family_rng("ligatures", key), joined)
        glyphs["ligatures"] = joined or None
        covered = {j for start, (n, _) in ligatures.items() for j in range(start, start + n)}
        if covered & set(diacritics):
            diacritics = {i: op for i, op in diacritics.items() if i not in covered}
            glyphs["diacritics"] = [o for o in glyphs["diacritics"] if o["index"] not in covered] or None
    angle_rng = family_rng("drawn_angles", key) if "drawn_angles" in enabled else None
    angles: list = []

    from char_renderer import render_text_per_char

    text_img, _ = render_text_per_char(
        text, font_path, font_size, padding=2, config=config, word_style=render_style,
        glyph_hook=make_glyph_hook(font_path, font_size, variants, diacritics,
                                   ligatures, angle_rng, angles),
        kern_hook=kern,
        baseline="baseline" in enabled,
    )
    glyphs["angles"] = angles or None
    pen_fade = random.random() < PEN_FADE_PROB
    if pen_fade:
        text_img = apply_pen_fade(text_img)

    mask = _make_ink_mask(text_img)
    ink_box = mask.getbbox()
    if ink_box is None:
        return None
    text_img = text_img.crop(ink_box)
    mask = mask.crop(ink_box)

    # Framing: a detector's box is never tight, and sometimes it clips.
    margins = [
        int(text_img.height * random.uniform(*MARGIN_FRAC_RANGE)) for _ in range(4)
    ]
    left, top, right, bottom = margins
    return {
        "font_path": font_path, "font_size": font_size, "nominal_size": nominal_size,
        "style": style, "ink": ink,
        "text": text, "kind": kind, "content": content, "pen_fade": pen_fade,
        "text_img": text_img, "mask": mask, "margins": margins,
        "left": left, "top": top,
        "width": max(8, text_img.width + left + right),
        "height": max(8, text_img.height + top + bottom),
        "baseline": top + text_img.height + max(1, int(text_img.height * 0.10)),
        "target_width": target_width,
        "glyphs": glyphs,
    }


def paste_ink(canvas: Image.Image, base: dict) -> None:
    """Write the prepared line's ink onto a canvas."""
    ink_layer = Image.new("RGB", base["text_img"].size, base["ink"])
    canvas.paste(ink_layer, (base["left"], base["top"]), base["mask"])


def line_meta(base: dict) -> dict:
    """The per-line fields that do not depend on the effects applied."""
    style = base["style"]
    return {
        "font": Path(base["font_path"]).name,
        "font_size": base["font_size"],
        "kind": base["kind"],
        "content": base["content"],
        "ink": list(base["ink"]),
        "pen_fade": base["pen_fade"],
        "margins": base["margins"],
        "target_width": base["target_width"],
        "style": {
            "rotation": round(style.base_rotation, 3),
            "scale": round(style.base_scale, 3),
            "x_stretch": round(style.x_stretch, 3),
            "tracking": round(style.tracking_ratio, 4),
        },
        "joins_params": base["glyphs"]["joins"],
        "variant_params": base["glyphs"]["variants"],
        "diacritic_params": base["glyphs"]["diacritics"],
        "ligature_params": base["glyphs"]["ligatures"],
        "angle_params": base["glyphs"]["angles"],
        "baseline": base["glyphs"]["baseline"],
    }


def render_line(
    vocab: Vocabulary,
    fonts: list[str],
    config: AugmentConfig,
    apply_scan: bool,
    pools: LinePools | None = None,
    enabled: set[str] | None = None,
    line_seed: int | None = None,
    font: str | None = None,
) -> tuple[Image.Image, str, dict]:
    """Render one handwritten line on paper. Returns (image, text, metadata).

    `enabled` names the augmentation families in play (see ALL_FAMILIES);
    None means all of them. With every family off this is the pre-phase-1
    renderer: form-style content, plain paper, scanner profiles only.

    Metadata records every setting each effect used (the *_params fields), so
    a dataset can be analysed per augmentation and per strength. The short
    fields (rule, neighbours, morphology, elastic, scan_profile) keep their
    earlier format for code that already reads them.
    """
    if enabled is None:
        enabled = set(ALL_FAMILIES)

    def stage(name: str) -> None:
        # Under --line-seeds every stage starts from its own seed: how many
        # numbers one stage draws (more grid lines on a wider line) never
        # changes what the next stage picks.
        if line_seed is not None:
            seed_stage = zlib.crc32(f"{line_seed}|{name}".encode())
            random.seed(seed_stage)
            np.random.seed(seed_stage)

    base = prepare_line(vocab, fonts, config, pools, enabled, font=font)
    if base is None:
        return None, "", {}
    stage("paper")
    ink, height, baseline = base["ink"], base["height"], base["baseline"]

    canvas = paper_canvas(base["width"], height)
    rule = None
    grid_params = None
    if "grid_paper" in enabled and random.random() < GRID_PAPER_PROB:
        grid_params = {}
        rule = draw_grid_paper(canvas, base["text_img"].height, baseline, record=grid_params)
    elif random.random() < RULE_PROB and 0 < baseline < height:
        rule = draw_rule(canvas, baseline, ink)

    neighbours: list[str] = []
    neighbour_params: list[dict] = []
    stage("neighbours")
    if "neighbour_glyphs" in enabled:
        if random.random() < NEIGHBOUR_GLYPH_PROB:
            word_source = pools.word if pools else (lambda: random.choice(["kość", "staw", "mięsień"]))
            neighbours = intrude_neighbour_glyphs(
                canvas, ink, base["font_path"], base["font_size"], config, base["style"],
                word_source, record=neighbour_params, depth_size=base["nominal_size"])
    elif random.random() < NEIGHBOUR_BLEED_PROB:
        bleed_neighbour(canvas, ink)
        neighbours = ["strokes"]

    paste_ink(canvas, base)

    morphology = None
    morphology_params = None
    stage("morphology")
    if "morphology" in enabled and random.random() < MORPHOLOGY_PROB:
        morphology_params = {}
        canvas, morphology = apply_morphology(canvas, record=morphology_params)
    elastic = None
    elastic_params = None
    stage("elastic")
    if "elastic" in enabled and random.random() < ELASTIC_PROB:
        elastic_params = {}
        canvas, elastic = apply_elastic(canvas, record=elastic_params)

    stage("capture")
    canvas, scan_meta = finish_capture(canvas, enabled, apply_scan)

    meta = line_meta(base)
    meta.update({
        "rule": rule,
        "neighbours": neighbours,
        "morphology": morphology,
        "elastic": elastic,
        "size": list(canvas.size),
        "scan_profile": scan_meta["profile"] if scan_meta else None,
        "grid_params": grid_params,
        "neighbour_params": neighbour_params,
        "morphology_params": morphology_params,
        "elastic_params": elastic_params,
        "scan": scan_meta,
    })
    return canvas, base["text"], meta


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print("Loading vocabulary...")
    vocab = Vocabulary(args.resource_dir)
    fonts = [f for f in find_fonts(args.font_dir) if Path(f).name not in EXCLUDED_FONTS]
    if not fonts:
        print(f"ERROR: no usable fonts in {args.font_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"  {len(fonts)} fonts available")
    extra_fonts: list[str] = []
    if args.extra_font_dir:
        own = {Path(f).name for f in fonts}
        extra_fonts = [f for f in find_fonts(args.extra_font_dir)
                       if Path(f).name not in EXCLUDED_FONTS and Path(f).name not in own]
        if not extra_fonts:
            sys.exit(f"ERROR: no usable fonts in {args.extra_font_dir}")
        if not 0 < args.extra_font_share < 1:
            sys.exit("--extra-font-share must be between 0 and 1")
        print(f"  {len(extra_fonts)} extra fonts, {args.extra_font_share:.0%} of the lines")

    enabled = resolve_families(args.disable)
    pools = LinePools(args.resource_dir) if "anatomy_vocab" in enabled else None
    disabled = sorted(set(ALL_FAMILIES) - enabled)

    config = build_line_config()
    apply_scan = not args.no_scan
    print(f"Rendering {args.count} lines (scan simulation: "
          f"{'ON' if apply_scan else 'OFF'}; disabled families: "
          f"{', '.join(disabled) if disabled else 'none'})")

    fonts_used: set[str] = set()
    profiles: dict[str, int] = {}
    kinds: dict[str, int] = {}
    skipped = 0
    index = 0
    n_val = 0

    # Labels are written as each line is rendered, not collected in memory and
    # dumped at the end: a run of this length WILL sometimes be interrupted,
    # and images without transcriptions are worthless for OCR training. The
    # label files are the source of truth — a killed run leaves a consistent
    # dataset covering however many lines it managed to finish.
    handles = {
        "all": open(output_dir / "labels.txt", "w", encoding="utf-8"),
        "train": open(output_dir / "labels_train.txt", "w", encoding="utf-8"),
        "val": open(output_dir / "labels_val.txt", "w", encoding="utf-8"),
        "jsonl": open(output_dir / "labels.jsonl", "w", encoding="utf-8"),
    }
    line_seeds = args.line_seeds
    if line_seeds and args.seed is None:
        sys.exit("--line-seeds needs --seed")
    balanced = "balanced_fonts" in enabled
    if balanced and args.seed is None:
        sys.exit("balanced_fonts needs --seed (or --disable balanced_fonts)")
    if extra_fonts and not balanced:
        sys.exit("--extra-font-dir needs balanced_fonts")
    if args.start_index and not line_seeds:
        sys.exit("--start-index needs --line-seeds (otherwise pieces repeat lines)")
    index = args.start_index
    end = args.start_index + args.count
    attempt = 0
    try:
        while index < end:
            if line_seeds:
                s = seed_line(args.seed, index, attempt)
                # Drawn apart from the line, whose draws depend on the families.
                is_val = random.Random(s ^ 0x5EED).random() < args.val_frac
            if extra_fonts:
                font = mixed_font(fonts, extra_fonts, args.extra_font_share, args.seed, index)
            else:
                font = balanced_font(fonts, args.seed, index) if balanced else None
            image, text, meta = render_line(
                vocab, fonts, config, apply_scan, pools=pools, enabled=enabled,
                line_seed=s if line_seeds else None, font=font)
            if image is None:
                attempt += 1
                skipped += 1
                if skipped > args.count:
                    print("ERROR: content generation kept coming back empty",
                          file=sys.stderr)
                    sys.exit(1)
                continue

            name = f"{index:07d}.jpg"
            image.save(images_dir / name, quality=93)
            if not line_seeds:
                is_val = random.random() < args.val_frac
            split = "val" if is_val else "train"
            attempt = 0
            path = f"images/{name}"

            handles["all"].write(f"{path}\t{text}\n")
            handles[split].write(f"{path}\t{text}\n")
            handles["jsonl"].write(json.dumps(
                {"file_name": path, "text": text, "split": split, **meta},
                ensure_ascii=False) + "\n")

            fonts_used.add(meta["font"])
            kinds[meta["kind"]] = kinds.get(meta["kind"], 0) + 1
            if meta["scan_profile"]:
                profiles[meta["scan_profile"]] = (
                    profiles.get(meta["scan_profile"], 0) + 1
                )
            n_val += int(split == "val")

            index += 1
            # Flush often so a killed run's four label files stay in step with
            # each other; flush() only reaches the OS buffer, so it is cheap.
            if index % 200 == 0:
                for handle in handles.values():
                    handle.flush()
            if index % 1000 == 0 or index == 1:
                print(f"  [{index}] {name}  {text[:48]!r}")
    finally:
        for handle in handles.values():
            handle.close()

    n_lines = index - args.start_index
    repo_root = Path(__file__).resolve().parent.parent
    card = build_card(
        name=args.dataset_name or output_dir.name,
        command="python " + " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:]),
        seed=args.seed,
        repo_root=repo_root,
        counts={"lines": n_lines, "train": n_lines - n_val, "val": n_val},
        sources={"synthetic": n_lines},
        fonts=sorted(fonts_used),
        observed={"scan_profiles": profiles, "content_kinds": kinds,
                  "empty_content_retries": skipped},
        note=args.note or "standalone OCR line renderer",
    )
    # Page-level artifacts do not apply to single-line renders.
    card["augmentations"] = {
        k: v for k, v in card["augmentations"].items()
        if not k.startswith(("stamp_", "stroke_", "highlight_", "partial_",
                             "multiline_", "line_pitch"))
    }
    card["augmentations"]["target_width_range"] = list(TARGET_WIDTH_RANGE)
    card["augmentations"]["margin_frac_range"] = list(MARGIN_FRAC_RANGE)
    card["augmentations"]["rule_prob"] = RULE_PROB
    card["augmentations"]["neighbour_bleed_prob"] = NEIGHBOUR_BLEED_PROB
    card["augmentations"]["content_kinds"] = [list(k) for k in CONTENT_KINDS]
    card["augmentations"]["families_enabled"] = sorted(enabled)
    card["augmentations"]["line_seeds"] = line_seeds
    card["augmentations"]["families_disabled"] = disabled
    card["augmentations"]["neighbour_glyph_prob"] = NEIGHBOUR_GLYPH_PROB
    card["augmentations"]["grid_paper_prob"] = GRID_PAPER_PROB
    card["augmentations"]["morphology_prob"] = MORPHOLOGY_PROB
    card["augmentations"]["elastic_prob"] = ELASTIC_PROB
    card["augmentations"]["phone_photo_prob"] = PHONE_PHOTO_PROB
    card["augmentations"]["join_prob"] = line_glyphs.JOIN_PROB
    card["augmentations"]["variant_prob"] = line_glyphs.VARIANT_PROB
    card["augmentations"]["diacritic_prob"] = line_glyphs.DIACRITIC_PROB
    card["augmentations"]["ligature_prob"] = line_glyphs.LIGATURE_PROB
    card["augmentations"]["balanced_fonts"] = balanced
    if extra_fonts:
        card["augmentations"]["extra_font_dir"] = args.extra_font_dir
        card["augmentations"]["extra_font_share"] = args.extra_font_share
        card["augmentations"]["extra_fonts"] = sorted(Path(f).name for f in extra_fonts)
    if "body_size" in enabled:
        card["augmentations"]["ref_body_percent"] = line_glyphs.REF_BODY
    if "natural_spacing" in enabled:
        card["augmentations"]["tracking_body_range"] = list(line_glyphs.NATURAL_TRACKING_BODY_RANGE)
        card["augmentations"]["x_stretch_range"] = list(line_glyphs.NATURAL_STRETCH_RANGE)
    if "fewer_short_words" in enabled:
        card["augmentations"]["short_word_share"] = ocr_content.SHORT_WORD_SHARE_V4
    if "plain_arrows" in enabled:
        card["augmentations"]["arrows"] = ocr_content.ARROWS_V4
    card_path = write_card(output_dir, card)
    if args.registry != "none":
        registry_path = (
            Path(args.registry) if args.registry
            else repo_root / "docs" / "datasets.md"
        )
        update_registry(registry_path, card)

    print(f"\nDone. {n_lines} lines in {output_dir}/")
    print(f"  images/           --> {n_lines} JPGs")
    print(f"  labels.txt        --> path<TAB>text (all)")
    print(f"  labels_train.txt  --> {n_lines - n_val} lines")
    print(f"  labels_val.txt    --> {n_val} lines")
    print(f"  labels.jsonl      --> per-line metadata (HuggingFace style)")
    print(f"  dataset_card.json --> {card_path}")


if __name__ == "__main__":
    main()
