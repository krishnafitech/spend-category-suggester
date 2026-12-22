"""Train, apply and evaluate a spend category model on CSV files."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .model import NaiveBayes, evaluate


def read_rows(path: str, need: list[str]) -> tuple[list[str], list[dict]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = list(reader.fieldnames or [])
        missing = [c for c in need if c not in cols]
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        return cols, list(reader)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="spendcat", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train on a labelled CSV and save the model JSON")
    t.add_argument("labelled")
    t.add_argument("--model", default="out/model.json")
    t.add_argument("--alpha", type=float, default=1.0, help="Laplace smoothing")
    s = sub.add_parser("suggest", help="add suggested categories to a CSV")
    s.add_argument("input")
    s.add_argument("--model", default="out/model.json")
    s.add_argument("--threshold", type=float, default=0.6, help="flag rows below this confidence")
    s.add_argument("--out", default="out")
    e = sub.add_parser("evaluate", help="accuracy on a seeded holdout split")
    e.add_argument("labelled")
    e.add_argument("--test-share", type=float, default=0.25)
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--alpha", type=float, default=1.0)
    a = p.parse_args(argv)

    try:
        if a.cmd == "train":
            _, rows = read_rows(a.labelled, ["description", "category"])
            m = NaiveBayes(a.alpha).fit([r["description"] for r in rows], [r["category"].strip() for r in rows])
            m.save(a.model)
            print(f"trained on {len(rows)} rows, {len(m.classes)} categories, {len(m.vocab)} words -> {a.model}")
            return 0
        if a.cmd == "evaluate":
            _, rows = read_rows(a.labelled, ["description", "category"])
            acc, n_train, n_test, misses = evaluate([r["description"] for r in rows],
                                                    [r["category"].strip() for r in rows],
                                                    a.test_share, a.seed, a.alpha)
            for text, label, guess in misses:
                print(f"miss: '{text}' is {label}, model said {guess}")
            print(f"accuracy {acc:.1%} on {n_test} held-out rows (trained on {n_train}, seed {a.seed})")
            return 0
        cols, rows = read_rows(a.input, ["description"])
        m = NaiveBayes.load(a.model)
    except (OSError, ValueError, KeyError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = ["suggested_category", "confidence", "second_category", "second_confidence", "low_confidence"]
    flagged = 0
    with open(out / "suggestions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + extra)
        w.writeheader()
        for r in rows:
            probs = m.predict_proba(r["description"])
            first = probs[0]
            second = probs[1] if len(probs) > 1 else ("", 0.0)
            low = first[1] < a.threshold
            flagged += low
            w.writerow({**r, "suggested_category": first[0], "confidence": f"{first[1]:.3f}",
                        "second_category": second[0], "second_confidence": f"{second[1]:.3f}",
                        "low_confidence": "yes" if low else "no"})
    print(f"{len(rows)} rows, {flagged} below confidence {a.threshold} -> {out / 'suggestions.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
