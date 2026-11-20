"""Validates the Yoda detector on the yoda_sentences dataset and suggests a threshold.

Usage: python -m styles.validate_yoda
The 720 normal sentences are negatives and their Yoda translations are positives.
Put the printed threshold into configs/yoda.yaml. Owner: Roope.
"""
from datasets import load_dataset

from common.style import calibrate, rules, sentences

data = load_dataset("dvgodoy/yoda_sentences", split="train")
texts = list(data["translation"]) + list(data["sentence"])
labels = [True] * len(data) + [False] * len(data)

result = calibrate("yoda", texts, labels)
print("best threshold:", result)

# Show a few misses so the rules can be improved
misses = [(t, l) for t, l in zip(texts, labels)
          if any(rules("yoda").is_styled(s) for s in sentences(t)) != l]
print(f"\n{len(misses)} sentence-level disagreements; first 15:")
for text, label in misses[:15]:
    print(("MISSED YODA   " if label else "FALSE ALARM   ") + text)
