"""CER on the real test set v2, split the way its manifest asks for.

test/real/v2 has no dev/test split: every page is a test page. Results are
reported for notes and patient cards separately (`kind`), and for the notes
that were already in v1 (`in_v1=1`) next to the new ones.

    python src/real_v2_report.py --manifest <v2>/manifest.csv --reference v3 \\
        v3=wyniki/X/surya_lora_v3_200k/real_v2/raw_predictions.csv \\
        v4=wyniki/X/surya_lora_v4_200k/real_v2/raw_predictions.csv \\
        --output docs/wyniki_v4_real_v2.md
"""

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_report as AR  # noqa: E402

GROUPS = [
    ("notatki, wszystkie", lambda p: p["kind"] == "notes"),
    ("notatki, strony z v1 (`in_v1=1`)", lambda p: p["kind"] == "notes" and p["in_v1"] == "1"),
    ("notatki, nowe (`in_v1=0`)", lambda p: p["kind"] == "notes" and p["in_v1"] == "0"),
    ("karty pacjenta", lambda p: p["kind"] == "card"),
    ("cały zbiór", lambda p: True),
]


def load(path: Path, pages: dict) -> dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gt, pred = AR.normalize(r["ground_truth"]), AR.normalize(r["prediction"])
            page = pages[r["file_name"].rsplit("_l", 1)[0]]
            rows[r["file_name"]] = {"page": page, "len": len(gt), "dist": AR.levenshtein(gt, pred),
                                    "exact": gt == pred}
    return rows


def interval(values: list[float]) -> tuple[float, float]:
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/raw_predictions.csv")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        pages = {r["page_id"]: r for r in csv.DictReader(f)}
    runs = {}
    for item in args.runs:
        name, path = item.split("=", 1)
        runs[name] = load(Path(path), pages)
    names = list(runs)
    files = sorted(runs[names[0]])
    for name in names:
        if sorted(runs[name]) != files:
            sys.exit(f"{name}: inne linie niz {names[0]}")
    ref = args.reference

    out = []
    for title, keep in GROUPS:
        part = [f for f in files if keep(runs[ref][f]["page"])]
        if not part:
            continue
        n_pages = len({runs[ref][f]["page"]["page_id"] for f in part})
        out += [f"## {title}: {len(part)} linii, {n_pages} stron", "",
                f"| model | CER | 95% CI | zmiana wzgl. {ref} | 95% CI zmiany | lepiej / gorzej | linie bez błędu |",
                "|---|---:|---|---:|---|---|---:|"]
        rng = random.Random(0)
        picks = [[rng.randrange(len(part)) for _ in part] for _ in range(args.bootstrap)]
        base = [runs[ref][f] for f in part]
        for name in names:
            rows = [runs[name][f] for f in part]
            cer = AR.cer(rows)
            lo, hi = interval([AR.cer([rows[i] for i in p]) for p in picks])
            exact = sum(r["exact"] for r in rows) / len(rows)
            if name == ref:
                change = ci = sides = "–"
            else:
                diffs = [AR.cer([rows[i] for i in p]) - AR.cer([base[i] for i in p]) for p in picks]
                dlo, dhi = interval(diffs)
                star = " *" if dlo > 0 or dhi < 0 else ""
                change = f"{100 * (cer - AR.cer(base)):+.2f} pkt{star}"
                ci = f"{100 * dlo:+.2f} .. {100 * dhi:+.2f}"
                better = sum(r["dist"] < b["dist"] for r, b in zip(rows, base))
                worse = sum(r["dist"] > b["dist"] for r, b in zip(rows, base))
                sides = f"{better} / {worse}"
            out.append(f"| {name} | {100 * cer:.2f}% | {100 * lo:.2f}% .. {100 * hi:.2f}% | {change} | {ci} "
                       f"| {sides} | {100 * exact:.1f}% |")
        out.append("")
    text = "\n".join(out)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
