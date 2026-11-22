"""Shared scoring: cleaning, sentence splitting, score, threshold, calibration. Owner: Nino."""
import importlib
import re
from functools import lru_cache

import spacy

from common.config import style_config

# Removed before scoring: code blocks, inline code, LaTeX ($..$, $$..$$, \[..\], \(..\))
_CODE = re.compile(r"```.*?```|`[^`]*`|\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)", re.S)
_LIST_MARKER = re.compile(r"^\s*(?:#+|\d+[.)]|[-*•])\s+", re.M)    # headings and list bullets
_NUMERIC = re.compile(r"^[\d\s.,+\-*/=()%^x]+$")                    # sentences that are only math


@lru_cache
def nlp():
    return spacy.load("en_core_web_sm")


def sentences(text: str):
    """Shared cleaning and sentence splitting. Returns spaCy sentence spans.

    Only real clauses are scored: fragments without a verb (list items, headings, labels such as
    "Radiant" or "**Explanation**") are dropped, so formatting does not count against a style.
    """
    text = _CODE.sub(" ", text)
    text = _LIST_MARKER.sub("", text).replace("**", "").replace("__", "")
    text = re.sub(r"[;:]|\n+", ". ", text)      # ";", ":" and line breaks end a sentence
    text = re.sub(r"\.(\s*\.)+", ".", text)     # ". ." left over from the line above
    doc = nlp()(re.sub(r"\s+", " ", text).strip())
    return [s for s in doc.sents
            if len([t for t in s if not (t.is_punct or t.is_space)]) > 2
            and not _NUMERIC.match(s.text.strip())
            and (any(t.pos_ in {"VERB", "AUX"} for t in s) or any(t.text == "," for t in s))]


def rules(style: str):
    return importlib.import_module(f"styles.{style}")


def score(style: str, text: str) -> float:
    """Share of sentences in style, 0..1."""
    sents = sentences(text)
    return sum(rules(style).is_styled(s) for s in sents) / len(sents) if sents else 0.0


def broken(style: str, text: str) -> bool:
    return score(style, text) < style_config(style)["threshold"]


def calibrate(style: str, texts: list[str], labels: list[bool]) -> dict:
    """Same procedure for both styles: the threshold with the best F1 on a labelled set."""
    scores = [score(style, t) for t in texts]
    best = {"f1": -1}
    for th in [i / 20 for i in range(1, 20)]:
        pred = [s >= th for s in scores]
        tp = sum(p and l for p, l in zip(pred, labels))
        fp = sum(p and not l for p, l in zip(pred, labels))
        fn = sum(l and not p for p, l in zip(pred, labels))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best["f1"]:
            best = {"threshold": th, "precision": prec, "recall": rec, "f1": f1}
    return best
