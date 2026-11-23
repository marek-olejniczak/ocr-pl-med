"""Build resources/fonts_v4: the handwriting fonts of generator v4, repaired.

The v4 pool is only fonts made from real handwriting (no Google Fonts). The
exports are used as they are, except for two repairs done here so the
generator needs no special cases:

    missing glyphs   a few fonts lack one or two characters. Each is put
                     together from the same writer's own strokes, so no other
                     hand leaks in:
                         ż, Ż   the font's z / Z with its full stop as the dot,
                                placed where the accent of ź / Ź sits
                         :      two full stops
                         ;      a full stop over the comma
                         ,      the lower stroke of the font's ";"
                         -      one bar of the font's "="
    glyph widths     a speck of scan dirt far to the right of a letter makes
                     the export give the glyph a width of several letters, and
                     a gap opens inside the word. The width is set back to the
                     letter's own; the speck itself stays.
    template dirt    (--clean NAME ...) scans of the template left cell
                     borders in some fonts: long thin lines above, below or
                     through the glyph cell. Strokes that are detached from
                     the letter and lie outside where that letter can have
                     ink are removed. Dirt that touches the letter is part of
                     its outline and stays.

Usage:
    python scripts/build_v4_fonts.py --new DIR_WITH_UNZIPPED_FONTS \
        [--clean Jakub_1 Tomek_2] [--out resources/fonts_v4]

Fonts already in resources/fonts (Marek_*, Pokladowski_1) are taken from
there, so v4 draws them exactly as the earlier datasets did.
"""

import argparse
import json
import shutil
import statistics
from pathlib import Path

from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

REPO = Path(__file__).resolve().parent.parent
SMALL = "acemnorsuvwxz"
DESCENDERS = set("gjpqyąęĄĘ,;()/Qf[]{}$")
MARKED_SMALL = set("ćńóśźżij")
MARKED_CAPS = set("ĆŃÓŚŹŻ")
LINE_GLYPHS = set("-=_+~")


def contours(font: TTFont, name: str) -> list[dict]:
    """The glyph's closed contours: recorded pen calls and bounding box."""
    pen = RecordingPen()
    font.getGlyphSet()[name].draw(pen)
    out, cur = [], []
    for op, args in pen.value:
        cur.append((op, args))
        if op in ("closePath", "endPath"):
            pts = [p for _, a in cur for p in a if p is not None]
            if pts:
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                out.append({"ops": cur, "box": (min(xs), min(ys), max(xs), max(ys))})
            cur = []
    return out


def union(boxes) -> tuple:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def centre(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def set_glyph(font: TTFont, char: str, default_name: str, parts: list, advance: int) -> None:
    """Write a glyph for `char` from [(contour, dx, dy)] and map it."""
    cmap = font.getBestCmap()
    name = cmap.get(ord(char), default_name)
    # Some exports point two characters (ż and Ż) at one empty glyph; each
    # needs its own.
    if sum(1 for g in cmap.values() if g == name) > 1:
        name = default_name
        while name in font.getGlyphOrder():
            name += ".v4"
    pen = TTGlyphPen(None)
    for contour, dx, dy in parts:
        moved = TransformPen(pen, (1, 0, 0, 1, dx, dy))
        for op, args in contour["ops"]:
            getattr(moved, op)(*args)
    glyph = pen.glyph()
    glyf = font["glyf"]
    if name not in font.getGlyphOrder():
        font.setGlyphOrder(font.getGlyphOrder() + [name])
    glyf[name] = glyph
    glyph.recalcBounds(glyf)
    font["hmtx"][name] = (int(advance), int(getattr(glyph, "xMin", 0)))
    for table in font["cmap"].tables:
        if table.isUnicode():
            table.cmap[ord(char)] = name


def has_ink(font: TTFont, char: str) -> bool:
    name = font.getBestCmap().get(ord(char))
    return bool(name) and bool(contours(font, name))


def metrics(font: TTFont) -> dict:
    """Where this hand writes, in font units."""
    cmap = font.getBestCmap()

    def boxes(chars):
        # The biggest contour is the letter; anything else may be dirt.
        out = []
        for ch in chars:
            cons = contours(font, cmap[ord(ch)]) if ord(ch) in cmap else []
            if cons:
                out.append(max((c["box"] for c in cons),
                               key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
        return out

    small = boxes(SMALL)
    feet = statistics.median(b[1] for b in small)
    body = statistics.median(b[3] - b[1] for b in small)
    caps = boxes("ABDEHKLMNR")
    desc = boxes("gjpqy")
    return {
        "feet": feet, "body": body,
        "cap_top": statistics.median(b[3] for b in caps) if caps else feet + 1.6 * body,
        "desc": statistics.median(b[1] for b in desc) if desc else feet - 0.6 * body,
    }


def fill_missing(font: TTFont) -> list[str]:
    """Add the characters this font lacks. Returns what was built."""
    cmap = font.getBestCmap()
    m = metrics(font)
    adv = lambda ch: font["hmtx"][cmap[ord(ch)]][0]
    cs = lambda ch: contours(font, cmap[ord(ch)])
    built = []
    missing = {ch for ch in "żŻ,:;-" if not has_ink(font, ch)}

    for target, base, accented, name in (("ż", "z", "ź", "zdotaccent"), ("Ż", "Z", "Ź", "Zdotaccent")):
        if target not in missing or not (has_ink(font, base) and has_ink(font, ".")):
            continue
        body_box = union(c["box"] for c in cs(base))
        dot = cs(".")
        dot_box = union(c["box"] for c in dot)
        # The accent of ź: what lies above the letter body. Its height is
        # where this writer puts a mark over z.
        marks = [c["box"] for c in cs(accented) if c["box"][1] > body_box[3] - 0.1 * m["body"]] \
            if has_ink(font, accented) else []
        mark_y = centre(union(marks))[1] if marks else body_box[3] + 0.35 * m["body"]
        cx, cy = centre(dot_box)
        dx = centre(body_box)[0] + 0.05 * (body_box[2] - body_box[0]) - cx
        parts = [(c, 0, 0) for c in cs(base)] + [(c, dx, mark_y - cy) for c in dot]
        set_glyph(font, target, name, parts, adv(base))
        built.append(target)

    if "," in missing and has_ink(font, ";"):
        # The two biggest strokes of ";" are its dot and its comma.
        parts = sorted(cs(";"), key=lambda c: (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]),
                       reverse=True)[:2]
        if len(parts) == 2:
            comma = min(parts, key=lambda c: centre(c["box"])[1])
            set_glyph(font, ",", "comma", [(comma, 0, 0)], adv(";"))
            built.append(",")
    if ":" in missing and has_ink(font, "."):
        dot = cs(".")
        up = 0.6 * m["body"]
        set_glyph(font, ":", "colon", [(c, 0, 0) for c in dot] + [(c, 0, up) for c in dot], adv("."))
        built.append(":")
    if ";" in missing and "," not in missing and has_ink(font, "."):
        dot, comma = cs("."), cs(",")
        dx = centre(union(c["box"] for c in comma))[0] - centre(union(c["box"] for c in dot))[0]
        set_glyph(font, ";", "semicolon",
                  [(c, 0, 0) for c in comma] + [(c, dx, 0.6 * m["body"]) for c in dot], adv(","))
        built.append(";")
    if "-" in missing and has_ink(font, "="):
        bars = sorted(cs("="), key=lambda c: c["box"][2] - c["box"][0], reverse=True)
        bar = bars[0]
        dy = m["feet"] + 0.45 * m["body"] - centre(bar["box"])[1]
        set_glyph(font, "-", "hyphen", [(bar, 0, dy)], adv("="))
        built.append("-")
    return built


def fix_advances(font: TTFont) -> list[str]:
    """Stop a stray speck from pushing the next letter away.

    The export sets a glyph's width from all its ink. A speck of scan dirt
    far to the right of the letter makes the glyph several letters wide, and
    a gap opens inside the word after it. The speck stays (the model should
    learn to ignore dirt); the width goes back to the letter's own.
    """
    m = metrics(font)
    body = m["body"]
    by_glyph: dict[str, str] = {}
    for code, name in sorted(font.getBestCmap().items()):
        by_glyph.setdefault(name, chr(code))
    bearings = []
    for name in by_glyph:
        cons = contours(font, name)
        if cons:
            bearings.append(font["hmtx"][name][0] - union(c["box"] for c in cons)[2])
    bearing = statistics.median(bearings) if bearings else 0.03 * font["head"].unitsPerEm
    fixed = []
    for name in font.getGlyphOrder():
        cons = contours(font, name) if name in font["glyf"].keys() else []
        if len(cons) < 2:
            continue
        cons.sort(key=lambda c: c["box"][0])
        right = cons[0]["box"][2]
        for c in cons[1:]:
            if c["box"][0] - right > 0.6 * body:
                rest = [d for d in cons if d["box"][0] >= c["box"][0]]
                specks = all(max(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]) < 0.3 * body
                             for d in rest)
                advance, lsb = font["hmtx"][name]
                if specks and advance - right > 0.6 * body:
                    font["hmtx"][name] = (int(round(right + bearing)), lsb)
                    fixed.append(by_glyph.get(name, name))
                break
            right = max(right, c["box"][2])
    return fixed


def clean(font: TTFont) -> dict[str, int]:
    """Remove detached template lines. Returns glyph -> contours removed."""
    m = metrics(font)
    body, feet = m["body"], m["feet"]
    full = m["cap_top"] - m["desc"]
    by_glyph: dict[str, str] = {}
    for code, name in sorted(font.getBestCmap().items()):
        by_glyph.setdefault(name, chr(code))
    removed = {}
    for name in font.getGlyphOrder():
        cons = contours(font, name) if name in font["glyf"].keys() else []
        if len(cons) < 2:
            continue  # a single outline is the letter itself, dirt or not
        ch = by_glyph.get(name, "")  # ligatures and unmapped glyphs: ""
        if ch in LINE_GLYPHS:
            continue
        # How high and how low this character can have ink.
        if ch and ch in SMALL:
            top = feet + 1.45 * body
        elif ch in MARKED_CAPS:
            top = m["cap_top"] + 0.75 * body
        elif ch in MARKED_SMALL or not ch:
            top = m["cap_top"] + 0.35 * body
        else:
            top = m["cap_top"] + 0.18 * body
        low = m["desc"] - 0.15 * body if (ch in DESCENDERS or not ch) else feet - 0.28 * body
        keep = []
        for c in cons:
            x0, y0, x1, y1 = c["box"]
            w, h = x1 - x0, y1 - y0
            outside = y0 > top or y1 < low
            flat = h <= 0.16 * body and w >= 0.8 * body
            # A flat line at or under the feet, or up at the cell's top edge.
            ruled = flat and (centre(c["box"])[1] < feet + 0.10 * body
                              or centre(c["box"])[1] > top - 0.10 * body)
            # A thin line taller than any letter: the cell's side border.
            border = w <= 0.16 * body and h >= 1.05 * full
            # A speck, on a character that has no small marks of its own.
            speck = (max(w, h) < 0.10 * body and (ch.isalnum() or not ch)
                     and ch not in MARKED_SMALL and ch not in MARKED_CAPS and ch not in "ąęĄĘ")
            if outside or ruled or border or speck:
                continue
            keep.append(c)
        if keep and len(keep) < len(cons):
            cmap_char = ch
            pen = TTGlyphPen(None)
            for c in keep:
                for op, args in c["ops"]:
                    getattr(pen, op)(*args)
            glyph = pen.glyph()
            font["glyf"][name] = glyph
            glyph.recalcBounds(font["glyf"])
            font["hmtx"][name] = (font["hmtx"][name][0], int(getattr(glyph, "xMin", 0)))
            removed[cmap_char or name] = len(cons) - len(keep)
    return removed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--new", required=True, help="Directory with the unzipped new fonts")
    ap.add_argument("--out", default=str(REPO / "resources" / "fonts_v4"))
    ap.add_argument("--clean", nargs="*", default=[], help="Font names to clean of template lines")
    ap.add_argument("--skip", nargs="*", default=[], help="Font names to leave out")
    args = ap.parse_args()

    sources: dict[str, Path] = {}
    for p in sorted(Path(args.new).glob("**/*-Regular.ttf")):
        sources[p.name[:-len("-Regular.ttf")]] = p
    for p in sorted((REPO / "resources" / "fonts").glob("*/*-Regular.ttf")):
        name = p.name[:-len("-Regular.ttf")]
        if name in sources:  # already used by earlier datasets: keep that file
            sources[name] = p
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    report = {}
    for name, src in sorted(sources.items()):
        if name in args.skip:
            continue
        dst = out / name / f"{name}-Regular.ttf"
        dst.parent.mkdir(parents=True)
        font = TTFont(str(src))
        removed = clean(font) if name in args.clean else {}
        built = fill_missing(font)
        widths = fix_advances(font)
        if built or removed or widths:
            font.save(str(dst))
            report[name] = {"built": built, "cleaned": removed, "widths": widths}
            print(f"{name}: built {built or '-'}; removed {sum(removed.values())} "
                  f"stray strokes in {len(removed)} glyphs; widths fixed: {len(widths)}")
        else:
            shutil.copyfile(src, dst)
    (out / "repairs.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(list(out.glob('*/*.ttf')))} fonts in {out}")


if __name__ == "__main__":
    main()
