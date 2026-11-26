"""Generator v4: common baseline, ligatures from the fonts, drawn "<" and ">"."""

import random
from pathlib import Path

import numpy as np
import pytest

import generate_ocr_lines as gol
import line_glyphs as LG
import ocr_content
from char_renderer import SKIP, render_text_per_char
from transforms import AugmentConfig
from vocabulary import Vocabulary

REPO = Path(__file__).resolve().parent.parent
RES = str(REPO / "resources")
MAREK = str(REPO / "resources" / "fonts" / "Marek_1" / "Marek_1-Regular.ttf")


def plain_config() -> AugmentConfig:
    """No per-character jitter, so positions can be compared exactly."""
    config = AugmentConfig()
    config.char.enabled = False
    config.line.enabled = False
    return config


def ink_rows(img, x0, x1):
    dark = np.asarray(img.convert("L"))[:, x0:x1] < 128
    rows = np.nonzero(dark.any(axis=1))[0]
    return int(rows.min()), int(rows.max())


def glyph_runs(img):
    """Column ranges of the separate glyphs of a widely spaced line."""
    cols = np.nonzero((np.asarray(img.convert("L")) < 128).any(axis=0))[0]
    runs, start, prev = [], cols[0], cols[0]
    for c in cols[1:]:
        if c - prev > 3:
            runs.append((start, prev + 1))
            start = c
        prev = c
    runs.append((start, prev + 1))
    return runs


def test_v4_families_are_switchable():
    assert set(LG.V4_FAMILIES) <= set(gol.ALL_FAMILIES)
    assert not set(LG.V4_FAMILIES) & set(gol.V2_FAMILIES)


def test_baseline_puts_marks_and_descenders_where_the_font_does():
    text = "l . g"
    centred, _ = render_text_per_char(text, MAREK, 64, config=plain_config())
    standing, _ = render_text_per_char(text, MAREK, 64, config=plain_config(), baseline=True)

    (l0, l1), (d0, d1), (g0, g1) = [ink_rows(centred, *r) for r in glyph_runs(centred)]
    # Centred: the full stop floats mid-height and "g" barely passes the "l".
    assert d1 < l1 - 5
    (l0, l1), (d0, d1), (g0, g1) = [ink_rows(standing, *r) for r in glyph_runs(standing)]
    # Standing: the full stop is at the foot of the "l", "g" goes well below.
    assert abs(d1 - l1) <= 3
    assert g1 > l1 + 8


def test_font_ligatures_are_found():
    ligs = LG.font_ligatures(MAREK)
    assert {"cz", "rz", "ci", "nie", "tabl"} <= set(ligs)
    path, codes = LG.ligature_font(MAREK)
    assert Path(path).exists()
    assert LG.has_glyph(path, codes["tabl"])


def test_plan_takes_the_longest_ligature(monkeypatch):
    monkeypatch.setattr(LG, "LIGATURE_PROB", 1.0)
    record = []
    plan = LG.plan_ligatures("3 tabletki dziennie", MAREK, random.Random(0), record)
    letters = {r["index"]: r["letters"] for r in record}
    assert letters[2] == "tabl"          # not "ta"
    assert letters[11] == "dzi"          # not "dz"
    assert plan[2][0] == 4
    assert all(r["joined"] for r in record)


def test_ligature_share_follows_the_probability():
    rng = random.Random(1)
    record = []
    for _ in range(300):
        LG.plan_ligatures("nie czy rzeka", MAREK, rng, record)
    share = sum(r["joined"] for r in record) / len(record)
    assert abs(share - LG.LIGATURE_PROB) < 0.05


def test_ligature_is_drawn_as_one_narrower_shape(monkeypatch):
    monkeypatch.setattr(LG, "LIGATURE_PROB", 1.0)
    text = "cz"
    apart, _ = render_text_per_char(text, MAREK, 64, config=plain_config(), baseline=True)
    plan = LG.plan_ligatures(text, MAREK, random.Random(0))
    hook = LG.make_glyph_hook(MAREK, 64, {}, {}, plan)
    assert hook(1, "z", None) is SKIP
    joined, _ = render_text_per_char(text, MAREK, 64, config=plain_config(),
                                     glyph_hook=hook, baseline=True)
    assert len(glyph_runs(joined)) == 1
    assert not np.array_equal(np.asarray(apart), np.asarray(joined))


@pytest.mark.parametrize("char", ["<", ">"])
def test_drawn_angle_has_the_fonts_pen_and_size(char):
    assert not LG.has_glyph(MAREK, ">")
    img, advance = LG.draw_angle(char, MAREK, 64, random.Random(3))
    alpha = np.asarray(img)[..., 3] > 128
    ys, xs = np.nonzero(alpha)
    body = LG.body_height(MAREK) * 64 / 100
    assert 0.5 * body <= ys.max() - ys.min() + 1 <= 1.3 * body
    assert advance > xs.max() - xs.min()
    # The tip is where the ink is narrowest: right for ">", left for "<".
    cols = np.nonzero(alpha.any(axis=0))[0]
    left = np.ptp(np.nonzero(alpha[:, cols[0] + 1])[0])
    right = np.ptp(np.nonzero(alpha[:, cols[-1] - 1])[0])
    assert (right < left) if char == ">" else (left < right)


def test_drawn_angles_vary():
    rng = random.Random(5)
    shapes = {np.asarray(LG.draw_angle(">", MAREK, 64, rng)[0]).tobytes() for _ in range(5)}
    assert len(shapes) == 5


def test_arrows_survive_in_fonts_without_gt():
    pools = ocr_content.LinePools(RES)
    vocab = Vocabulary(RES)
    measure = gol.make_measure(MAREK, 40, gol.WordStyle.random(gol.build_line_config().char))
    random.seed(4)
    kinds_on, kinds_off, texts = set(), set(), []
    for _ in range(150):
        text, kind = ocr_content.generate_line_content(
            pools, vocab, measure, 900, MAREK, set(gol.ALL_FAMILIES))
        kinds_on.add(kind)
        if kind == "arrow":
            texts.append(text)
        kinds_off.add(ocr_content.generate_line_content(
            pools, vocab, measure, 900, MAREK, set(gol.ALL_FAMILIES) - {"drawn_angles"})[1])
    assert "arrow" in kinds_on and "arrow" not in kinds_off
    assert all(">" in t for t in texts)


def test_v4_line_records_what_it_did():
    vocab, pools = Vocabulary(RES), ocr_content.LinePools(RES)
    config = gol.build_line_config()
    seen = {"ligature_params": 0, "angle_params": 0}
    for i in range(60):
        s = gol.seed_line(7, i, 0)
        img, text, meta = gol.render_line(vocab, [MAREK], config, True, pools=pools,
                                          enabled=set(gol.ALL_FAMILIES), line_seed=s)
        if img is None:
            continue
        assert meta["baseline"] is True
        for key in seen:
            seen[key] += meta[key] is not None
        for lig in meta["ligature_params"] or []:
            assert text[lig["index"]:lig["index"] + len(lig["letters"])] == lig["letters"]
    assert seen["ligature_params"] > 20
    assert seen["angle_params"] > 0


def test_mixed_font_gives_the_extra_pool_its_share_and_balances_both():
    from collections import Counter
    from generate_ocr_lines import mixed_font

    main = [f"hand_{i}.ttf" for i in range(50)]
    extra = [f"google_{i}.ttf" for i in range(26)]
    picks = [mixed_font(main, extra, 0.20, 7, i) for i in range(13_000)]
    counts = Counter(picks)
    assert sum(v for k, v in counts.items() if k in extra) == 2600
    assert {counts[f] for f in main} == {208}
    assert {counts[f] for f in extra} == {100}
    # depends on the line number only, so parallel pieces agree
    assert picks[5000:5100] == [mixed_font(main, extra, 0.20, 7, i) for i in range(5000, 5100)]
    assert picks != [mixed_font(main, extra, 0.20, 8, i) for i in range(13_000)]
