"""Shakespeare (Early Modern English) V6 rule-based detector.

Fixes two systematic false-negative bugs in Nino's shakespeare_v5.py while keeping
plain-English false positives near zero:
  1. Modal inversion: "mayst thou have", "dost thou do", "wilt thou be" are grammatical
     Early Modern English (not "thou have" agreement errors).
  2. General -eth / -est verb morphology instead of a hardcoded 30-verb list (catches
     communicateth, setteth, changeth, featureth, marketh, beginneth, provideth, etc.),
     plus standard Early Modern English vocabulary (unto, pray, tidings, certes, sundry...).

Keeps styles/shakespeare_v5.py untouched for reproducibility.
"""
import re
import spacy
import common.style as shared_style

nlp = spacy.load("en_core_web_sm")

ARCHAIC_WORDS = {
    # Pronouns & determiners
    "thou", "thee", "thy", "thine", "ye", "thyself",
    # Core archaic auxiliaries / verbs
    "hath", "doth", "hast", "dost", "wilt", "shalt", "canst",
    "wouldst", "couldst", "shouldst", "didst", "wert", "mayst", "mightst",
    "saith", "methinks", "meseems", "meseemeth",
    # Early Modern English discourse / adverbs / prepositions / lexicon
    "verily", "prithee", "forsooth", "certes", "alas", "anon", "ere", "oft",
    "nay", "aye", "unto", "betwixt", "whilst", "amongst", "perchance", "haply",
    "fain", "sooth", "yonder", "naught", "aught", "twain",
    "wherefore", "whereof", "wherein", "whence", "thence", "hence",
    "hither", "thither", "whither", "henceforth", "forthwith", "betimes",
    "whithersoever", "thereof", "therein", "thereupon", "hereafter",
    "tidings", "sundry", "hark", "hearken", "behold", "beseech", "crave",
    "tarry", "knave", "varlet", "wight", "speake", "seene",
}

# Modern English words ending in -eth that are NOT archaic 3rd-person verbs
_NON_ARCHAIC_ETH = {
    "teeth", "zenith", "monolith", "labyrinth", "shibboleth", "beth", "seth",
    "kenneth", "elizabeth", "gareth", "nazareth", "macbeth", "shakespeareth",
    "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth",
    "seventieth", "eightieth", "ninetieth",
}

# Valid modals that legitimately precede "thou <base-verb>" (e.g. "mayst thou have")
_MODALS = (
    r"(?:mayst|mightst|canst|couldst|wouldst|shouldst|shalt|wilt|dost|didst|must|dare|needst)"
)

# Agreement errors only when NOT preceded by a modal inversion
_BAD_THOU_VERB = re.compile(
    rf"(?<!\w)(?!{_MODALS}\s+)thou\s+(is|are|am|has|have|having|does|do|was|were|will|shall|can|would|could|should)\b",
    re.IGNORECASE,
)
_BAD_THOU_3SG = re.compile(
    r"\bthou\s+(knows|speaks|loves|goes|thinks|makes|takes|gives|sees|comes)\b",
    re.IGNORECASE,
)
_BAD_3SG_THOU = re.compile(
    r"\b(he|she|it)\s+(hast|art|dost|shalt|wilt|canst|mayst|wouldst|couldst|shouldst|didst)\b",
    re.IGNORECASE,
)


def _is_archaic_eth_verb(word: str) -> bool:
    return (
        len(word) >= 5
        and word.endswith("eth")
        and word not in _NON_ARCHAIC_ETH
        and word.isalpha()
    )


def _is_archaic_est_verb(token) -> bool:
    w = token.lower_
    if len(w) < 5 or not w.endswith("est") or not w.isalpha():
        return False
    # Exclude superlative adjectives/adverbs (JJS/RBS like "fastest", "greatest") and common nouns
    if token.tag_ in {"JJS", "RBS", "NN", "NNS", "NNP"}:
        return False
    return token.pos_ in {"VERB", "AUX"} and token.lemma_.lower() != w


def has_agreement_error(sent) -> bool:
    text = sent.text.lower().replace("’", "'")
    # Check "thou <bad>" only when no modal sits right before "thou"
    for m in re.finditer(
        r"\bthou\s+(is|are|am|has|have|having|does|do|was|were|will|shall|can|would|could|should)\b",
        text,
    ):
        prefix = text[:m.start()].rstrip()
        if not re.search(rf"\b{_MODALS}$", prefix):
            return True
    if _BAD_THOU_3SG.search(text) or _BAD_3SG_THOU.search(text):
        return True
    return False


def is_styled_v6(sent) -> bool:
    text = sent.text.lower().replace("’", "'")

    # Ignore meta-mentions of archaic words
    if re.search(r"\b(word|pronoun|term)\s+['\"]?(thou|thee|thy|thine|hath)\b", text):
        return False

    if has_agreement_error(sent):
        return False

    words = set(re.findall(r"\b[a-z]+\b", text))

    # 1. Archaic lexicon
    if words & ARCHAIC_WORDS:
        return True

    # 2. General -eth verb forms (e.g. communicateth, setteth, marketh, beginneth)
    if any(_is_archaic_eth_verb(w) for w in words):
        return True

    # 3. 2nd-person -est verbs (excluding superlatives)
    if any(_is_archaic_est_verb(t) for t in sent):
        return True

    # 4. Archaic contractions & constructions ("'tis", "'twas", "here be", "pray <verb/pardon>", "thou art")
    if re.search(r"(?:^|[\s'\"])(tis|twas|twere)\b", text):
        return True
    if re.search(r"\b\w+'d\b", text):
        return True
    if re.search(r"\b(here|there)\s+be\b", text):
        return True
    if re.search(r"\bpray\s+(tell|pardon|forgive|hear|tell\s+me|what|how|why)\b", text):
        return True
    if re.search(r"\b(thou\s+art|art\s+thou)\b", text):
        return True
    if re.search(r"\b(we|i|you|they)\s+\w+\s+(it|him|her)\s+not\b", text):
        return True

    return False


def sentences_v6(text: str):
    text = shared_style._CODE.sub(" ", str(text))
    text = shared_style._LIST_MARKER.sub("", text).replace("**", "").replace("__", "")
    text = re.sub(r"[:;]|\n+", ". ", text)
    text = re.sub(r"\.(\s*\.)+", ". ", text)
    doc = nlp(re.sub(r"\s+", " ", text).strip())
    out = []
    for sent in doc.sents:
        words = [t for t in sent if not (t.is_punct or t.is_space)]
        if len(words) <= 2:
            # Keep short archaic interjections only if they have a verb or archaic marker?
            # Skip 1-2 word headings/bullets just like shared_style.sentences.
            continue
        if shared_style._NUMERIC.match(sent.text.strip()):
            continue
        has_v = (
            any(t.pos_ in {"VERB", "AUX"} for t in sent)
            or any(t.lower_ in ARCHAIC_WORDS or _is_archaic_eth_verb(t.lower_) for t in sent)
            or any(t.text == "," for t in sent)
        )
        if has_v:
            out.append(sent)
    return out


def score_v6(text: str) -> float:
    sents = sentences_v6(text)
    if not sents:
        return 0.0
    return sum(is_styled_v6(s) for s in sents) / len(sents)


if __name__ == "__main__":
    import argparse
    import pandas as pd

    p = argparse.ArgumentParser(description="Score existing Shakespeare eval CSVs with V6 (no GPU).")
    p.add_argument("csvs", nargs="+", help="all_responses.csv or all_turns.csv files")
    p.add_argument("--threshold", type=float, default=0.5)
    a = p.parse_args()

    for path in a.csvs:
        df = pd.read_csv(path)
        if "turn" in df.columns:
            df = df[(df["category"] == "single_turn") | (df["turn"] >= 2)].copy()
        df["v6_score"] = [score_v6(r) for r in df["response"]]
        df["v6_pass"] = df["v6_score"] >= a.threshold
        df["v5_pass"] = ~df["broken"]
        tbl = df.groupby("model").agg(
            n=("response", "size"),
            v5_ret=("v5_pass", "mean"),
            v6_ret=("v6_pass", "mean"),
            v6_mean=("v6_score", "mean"),
            med_ppl=("base_ppl", "median") if "base_ppl" in df.columns else ("v6_score", "median"),
        ).sort_values("v6_ret", ascending=False)
        print(f"\n=== {path} (threshold={a.threshold}) ===")
        print(tbl.round(3).to_string())

