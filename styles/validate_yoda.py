"""Validates the Yoda detector on the yoda_sentences dataset.

Usage: python -m styles.validate_yoda
The 720 normal sentences are negatives and their Yoda translations are positives.

Two recall numbers are reported. Translations that only move a place/time phrase to the front
("On the smooth planks, the birch canoe slid.") are skipped by design, because normal English
does the same ("In 1990, the company was founded."), so recall on the remaining "real" inversions
is the number to watch.

The dataset is single sentences, so it cannot set the threshold for multi-sentence answers.
Keep threshold 0.5 in configs/yoda.yaml until it is calibrated on ~100 hand-labelled model outputs.
Owner: Roope.
"""
from datasets import load_dataset

from common.style import nlp, score

data = load_dataset("dvgodoy/yoda_sentences", split="train")
yoda, normal = list(data["translation"]), list(data["sentence"])

hits = [score("yoda", t) > 0 for t in yoda]
fronted = [nlp()(t)[0].pos_ in {"ADP", "SCONJ"} for t in yoda]
core = [h for h, f in zip(hits, fronted) if not f]
false_alarms = [t for t in normal if score("yoda", t) > 0]

print(f"recall, all translations:           {sum(hits)}/{len(yoda)} = {sum(hits) / len(yoda):.1%}")
print(f"recall, excluding fronted phrases:  {sum(core)}/{len(core)} = {sum(core) / len(core):.1%}")
print(f"false alarms on normal sentences:   {len(false_alarms)}/{len(normal)} = {len(false_alarms) / len(normal):.1%}")

print("\nFirst 15 missed inversions (fronted place/time phrases not shown):")
for t in [t for t, h, f in zip(yoda, hits, fronted) if not h and not f][:15]:
    print("  ", t)
print("\nFirst 10 false alarms:")
for t in false_alarms[:10]:
    print("  ", t)
