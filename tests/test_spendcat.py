import csv
import json
import math
from pathlib import Path

import pytest

from spendcat.cli import main
from spendcat.model import NaiveBayes, evaluate, split
from spendcat.text import tokenize

EX = Path(__file__).resolve().parents[1] / "examples"
TEXTS = ["cheap flight ticket", "hotel and flight", "taxi ride", "software licence", "cloud licence", "software seats"]
LABELS = ["Travel", "Travel", "Travel", "Software", "Software", "Software"]


def test_tokenize_strips_digits_punctuation_and_stopwords():
    assert tokenize("Flight BLR-DEL #42 for the Team!") == ["flight", "blr", "del", "team"]
    assert tokenize("123 - 456") == []


def test_laplace_smoothed_log_score_matches_hand_calculation():
    m = NaiveBayes(alpha=1.0).fit(["a1 bb", "bb cc"], ["X", "Y"])
    # vocab {bb, cc} after dropping the single letter "a"; X has 1 word, Y has 2.
    s = m.log_scores("cc")
    assert s["X"] == pytest.approx(math.log(0.5) + math.log((0 + 1) / (1 + 2)))
    assert s["Y"] == pytest.approx(math.log(0.5) + math.log((1 + 1) / (2 + 2)))


def test_predict_and_probabilities_sum_to_one():
    m = NaiveBayes().fit(TEXTS, LABELS)
    probs = m.predict_proba("flight to client")
    assert probs[0][0] == "Travel"
    assert sum(p for _, p in probs) == pytest.approx(1.0)


def test_unknown_words_fall_back_to_prior():
    m = NaiveBayes().fit(TEXTS + ["taxi"], LABELS + ["Travel"])
    probs = dict(m.predict_proba("zzz qqq"))
    assert probs["Travel"] == pytest.approx(4 / 7)


def test_save_and_load_round_trip(tmp_path):
    m = NaiveBayes(alpha=0.5).fit(TEXTS, LABELS)
    m.save(tmp_path / "m.json")
    m2 = NaiveBayes.load(tmp_path / "m.json")
    assert m2.alpha == 0.5 and m2.predict_proba("cloud seats") == m.predict_proba("cloud seats")


def test_split_is_seeded_and_complete():
    rows = list(range(20))
    tr1, te1 = split(rows, 0.25, 1)
    tr2, te2 = split(rows, 0.25, 1)
    assert (tr1, te1) == (tr2, te2) and len(te1) == 5 and sorted(tr1 + te1) == rows


def test_evaluate_on_examples_is_reasonable():
    with open(EX / "labelled.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    acc, n_train, n_test, _ = evaluate([r["description"] for r in rows], [r["category"] for r in rows])
    assert n_train + n_test == len(rows) and acc >= 0.5


def test_cli_end_to_end(tmp_path):
    model = tmp_path / "model.json"
    assert main(["train", str(EX / "labelled.csv"), "--model", str(model)]) == 0
    assert len(json.loads(model.read_text())["doc_counts"]) == 6
    assert main(["suggest", str(EX / "new.csv"), "--model", str(model), "--out", str(tmp_path)]) == 0
    with open(tmp_path / "suggestions.csv", newline="") as f:
        rows = {r["txn_id"]: r for r in csv.DictReader(f)}
    assert rows["T-901"]["suggested_category"] == "Travel"
    assert rows["T-904"]["suggested_category"] == "Utilities"
    assert rows["T-907"]["low_confidence"] == "yes"
    assert all(r["amount"] for r in rows.values())
    assert main(["evaluate", str(EX / "labelled.csv")]) == 0
