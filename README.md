# spend-category-suggester

Suggests a spend category for each transaction description, with a confidence score and a second choice, and flags rows the model is unsure about.

The model is a multinomial naive Bayes classifier written from scratch in plain Python, so the whole method can be read in one short file (`src/spendcat/model.py`). It does not connect to any system. It reads CSV files you prepare, for example from a purchasing or card export, and writes CSV and JSON files.

## How it works

- Each description is lower-cased, digits and punctuation are removed, and a short list of stopwords (and, for, the and similar) is dropped
- `train` counts words per category and saves the counts to a model JSON file
- `suggest` scores each category as the log of its share of training rows plus the log of each word's smoothed share within that category (Laplace smoothing, alpha 1 by default). Words never seen in training are skipped. Scores are turned into probabilities that sum to 1.
- Rows whose top probability is below 0.6 are flagged for review
- `evaluate` shuffles the labelled rows with a fixed seed, holds out 25 percent, trains on the rest, and reports accuracy and each miss

## Install

```
pip install -e .
```

## Use

```
spendcat train examples/labelled.csv --model out/model.json
spendcat suggest examples/new.csv --model out/model.json --out out --threshold 0.6
spendcat evaluate examples/labelled.csv --test-share 0.25 --seed 42
```

`suggest` writes `out/suggestions.csv`: all input columns plus `suggested_category, confidence, second_category, second_confidence, low_confidence`.

## Input files

Labelled CSV columns: `description, category`

New CSV: must have a `description` column. Other columns are kept as they are.

The files in `examples/` are invented sample data. With only 60 labelled rows the holdout accuracy is about 60 percent; more labelled rows give better results.

## Tests

```
pip install pytest
pytest -q
```

## Limits

- Naive Bayes treats words as independent and ignores word order, amounts and vendors.
- A description made only of unseen words gets the category that is most common in training, with low confidence.
- Accuracy depends on how many labelled rows each category has and how consistent the labels are.
- Suggestions need a human check before they are posted anywhere.

## License

Copyright (c) 2026 krishnafitech. All rights reserved.

You may read this code and run it for your own learning and evaluation. You may not redistribute it, sell it or reuse it in other software without written permission. See [LICENSE](LICENSE).
