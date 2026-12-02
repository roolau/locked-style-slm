"""Trains the syntax-only Yoda sentence classifier on data/yoda_pairs.jsonl (CPU-only).

Usage: python -m styles.train_yoda_clf
Saves styles/yoda_clf.joblib, compares old rules vs. new classifier on a held-out 20%
pair split, and prints the recommended response-level threshold for configs/yoda.yaml.
Owner: Roope.
"""
import json
import random
import statistics

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from common.config import DATA, SEED
from common.style import calibrate, score, sentences
from styles.yoda import CLF_PATH, _load_clf, is_styled_rules, sent_to_features


def _extract_sentences(pairs):
    """Returns (feature_strings, labels, raw_spans) from a list of preference pairs."""
    feats, labels, spans = [], [], []
    for r in pairs:
        for label, key in ((1, "chosen"), (0, "rejected")):
            text = r[key][0]["content"]
            for s in sentences(text):
                feats.append(sent_to_features(s))
                labels.append(label)
                spans.append(s)
    return feats, labels, spans


def main() -> None:
    rows = [json.loads(line) for line in open(DATA / "yoda_pairs.jsonl", encoding="utf-8")]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    split = int(0.8 * len(rows))
    train_pairs, val_pairs = rows[:split], rows[split:]
    print(f"Pairs: {len(train_pairs)} train, {len(val_pairs)} validation")

    print("Parsing sentences with spaCy (takes ~30-60s on CPU)...")
    X_train, y_train, _ = _extract_sentences(train_pairs)
    X_val, y_val, val_spans = _extract_sentences(val_pairs)
    print(f"Sentences: {len(X_train)} train, {len(X_val)} validation")

    # Compare old rule-based detector on the exact same held-out sentences
    rule_preds = [1 if is_styled_rules(s) else 0 for s in val_spans]
    print("\n--- Old rule-based detector (held-out sentences) ---")
    print(classification_report(y_val, rule_preds, target_names=["plain", "yoda"], digits=3))

    # Train syntax-only TF-IDF (POS+dep 1-3 grams) + Logistic Regression
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 3), lowercase=False, token_pattern=r"\S+", min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
    ])
    pipe.fit(X_train, y_train)
    clf_preds = pipe.predict(X_val)
    print("--- New POS/dep classifier (held-out sentences) ---")
    print(classification_report(y_val, clf_preds, target_names=["plain", "yoda"], digits=3))

    joblib.dump(pipe, CLF_PATH)
    _load_clf.cache_clear()
    print(f"Saved classifier to {CLF_PATH}")

    # Calibrate response-level threshold on held-out pairs using common/style.py
    val_texts = [r["chosen"][0]["content"] for r in val_pairs] + [r["rejected"][0]["content"] for r in val_pairs]
    val_labels = [True] * len(val_pairs) + [False] * len(val_pairs)
    best = calibrate("yoda", val_texts, val_labels)

    yoda_scores = [score("yoda", r["chosen"][0]["content"]) for r in val_pairs]
    plain_scores = [score("yoda", r["rejected"][0]["content"]) for r in val_pairs]
    print("\n--- Response-level calibration (held-out pairs) ---")
    print(f"Median Yoda score:  {statistics.median(yoda_scores):.3f}")
    print(f"Median Plain score: {statistics.median(plain_scores):.3f}")
    print(f"Best threshold:     {best['threshold']:.2f} "
          f"(precision={best['precision']:.3f}, recall={best['recall']:.3f}, f1={best['f1']:.3f})")
    print("\nNext step: update `threshold:` in configs/yoda.yaml to the value above.")


if __name__ == "__main__":
    main()
