"""Yoda detector: syntax-only classifier with rule-based fallback. Owner: Roope.

Only decides whether ONE sentence is in Yoda word order. Cleaning, sentence splitting,
scoring and the threshold live in common/style.py and configs/yoda.yaml.

When styles/yoda_clf.joblib exists (trained via `python -m styles.train_yoda_clf`),
is_styled() uses a logistic regression classifier over POS+dependency n-grams so it
catches Yoda inversions without commas while ignoring topic vocabulary. If the file
is missing, it falls back to the original spaCy dependency rules below.
"""
from functools import lru_cache
from pathlib import Path

SUBJECTS = {"nsubj", "nsubjpass", "expl"}
CORE_COMPLEMENTS = {"dobj", "attr", "acomp", "xcomp", "oprd"}   # not ccomp: "\"I'm tired,\" she said."
FINITE_VERB_TAGS = {"VBD", "VBZ", "VBP", "MD"}
TAIL_AUX_LEMMAS = {"be", "do", "have", "will", "can", "must", "shall", "may"}
NOUN_STARTS = {"DET", "NOUN", "PROPN", "PRON", "ADJ", "NUM"}
INTERJECTIONS = {"yes", "no", "yeah", "sure", "okay", "ok", "well", "oh", "indeed", "please",
                 "of"}   # "of" catches "Of course, it is."
# Verbs inside these clause types belong to a fronted or tail phrase, not the main clause
SUBORDINATE = {"relcl", "acl", "advcl", "ccomp", "xcomp", "pcomp", "amod", "csubj"}
WH_WORDS = {"what", "which", "who", "whom", "how", "where", "when", "why", "whatever"}
# Verbs that rarely take an object: "Most of the time, the system works." is normal English.
INTRANSITIVE = {"work", "arrive", "rise", "fall", "come", "go", "happen", "occur", "run", "stand",
                "sit", "sleep", "wait", "live", "die", "grow", "change", "end", "begin", "start",
                "continue", "remain", "stay", "appear", "exist", "matter", "vary", "improve", "fail"}

# Added: path to the trained POS/dependency n-gram classifier
CLF_PATH = Path(__file__).resolve().with_name("yoda_clf.joblib")


def _unquoted(tokens):
    """Drops quoted text: 'the sentence "I am here" is' should be judged without "I am here"."""
    out, inside = [], False
    for t in tokens:
        if t.text in {'"', "\u201c", "\u201d", "''", "``"}:
            inside = not inside
            continue
        if not inside:
            out.append(t)
    return out


def _subordinate(t):
    """True if the token sits inside a subordinate clause (relative clause, adverbial clause, ...)."""
    return t.dep_ in SUBORDINATE or any(a.dep_ in SUBORDINATE for a in t.ancestors)


def _words(span):
    return [t for t in span if not (t.is_punct or t.is_space)]


def is_styled_rules(sent) -> bool:
    """Original rule-based detector (kept as a feature and as a fallback before training)."""
    words = _words(sent)
    if words and (words[-1].lower_ in {"not", "n't"} or words[-1].dep_ == "prt"):
        words = words[:-1]                       # "..., this is not." / "..., we print out." -> check the verb
    if len(words) < 3:
        return False
    root = sent.root
    subjects = [t for t in root.children if t.dep_ in SUBJECTS]

    # Rule 1: a core complement of the main verb comes before its subject ("Strong, you are.")
    complements = [t for t in root.children if t.dep_ in CORE_COMPLEMENTS]
    if subjects and complements and min(c.i for c in complements) < subjects[0].i:
        return True

    # Rule 2: Yoda's tail, "<fronted part>, <noun phrase> <auxiliary>."
    last = words[-1]
    commas = [t.i for t in sent if t.text == ","]
    if commas:
        first = [t for t in words if t.i < commas[-1]]
        if (not first
                or (len(first) <= 2 and (first[0].pos_ == "INTJ" or first[0].lower_ in INTERJECTIONS))):
            commas = []
        lone_adverb = len(first) == 1 and first[0].pos_ == "ADV"
    if commas and (last.pos_ == "AUX" or last.tag_ == "MD" or last.lemma_ in TAIL_AUX_LEMMAS):
        tail = _unquoted([t for t in words if t.i > commas[-1]][:-1])
        if ((3 if lone_adverb else 1) <= len(tail) <= 25
                and (tail[0].pos_ in NOUN_STARTS or tail[0].tag_ == "VBN")
                and tail[0].lower_ not in WH_WORDS
                and any(t.pos_ in {"NOUN", "PROPN", "PRON"} for t in tail)
                and not any(t.i == sent.root.i and t.i != last.i for t in tail)
                and not any(t.pos_ in {"VERB", "AUX"} and not _subordinate(t)
                            and t.dep_ not in {"aux", "auxpass", "neg"}
                            and t.tag_ not in {"VBN", "VBG"} for t in tail)
                and not any(t.lower_ in WH_WORDS for t in tail)):
            return True

    # Rule 3: "<fronted phrase>, <noun phrase> <verb>."
    if commas:
        before = [t for t in words if t.i < commas[-1]]
        after = [t for t in words if t.i > commas[-1]]
        final = words[-1]
        final_is_verb = final.pos_ == "VERB" or (
            final.tag_ == "NNS" and not any(t.pos_ in {"VERB", "AUX"} for t in after[:-1]))
        starts_with_quote = sent[0].text in {'"', "\u201c", "''", "``"}
        if (final_is_verb and final.lemma_ not in INTRANSITIVE and not starts_with_quote
                and (len(before) >= 2 or before[0].pos_ in {"NOUN", "PROPN"})
                and 2 <= len(after) <= 10
                and before[0].pos_ not in {"ADP", "SCONJ"}
                and sent.root.i > commas[-1]
                and not any(t.ent_type_ in {"DATE", "TIME"} for t in before)
                and after[0].pos_ in NOUN_STARTS
                and any(t.pos_ in {"NOUN", "PROPN", "PRON"} for t in after[:-1])):
            return True

    # Rule 4: copula with its complement moved in front of the subject ("Easy it is, ...")
    if (root.lemma_ == "be" and subjects and subjects[0].i > words[0].i
            and not any(t.text == "," and t.i < subjects[0].i for t in sent)
            and words[0].pos_ in {"ADJ", "ADV", "NOUN"} and words[0].lower_ != "there"
            and not any(c.dep_ in {"attr", "acomp"} and c.i > root.i for c in root.children)):
        return True

    # Rule 5: clause-final "<pronoun> <verb/aux>" inversion without a comma
    # e.g. "... individuals to help users it allows." / "... guide users it enables."
    if (len(words) >= 5
            and words[-1].pos_ in {"VERB", "AUX"}
            and words[-2].pos_ == "PRON"
            and words[-2].lower_ in {"it", "you", "we", "they", "he", "she", "i", "this", "that"}
            and words[-1].lemma_ not in INTRANSITIVE):
        return True

    return False


# Added: syntax-only feature string (zero content words) shared by training and inference
def sent_to_features(sent) -> str:
    """Encodes a spaCy sentence as POS/dependency tokens + structural end-of-clause markers."""
    toks = ["BOS"]
    words = []
    for t in sent:
        if t.is_space:
            continue
        if t.text == ",":
            toks.append("COMMA")
        elif not t.is_punct:
            toks.append(f"{t.tag_}_{t.dep_}")
            words.append(t)
    toks.append("EOS")
    if words:
        last = words[-1]
        toks.append(f"ENDPOS_{last.pos_}")
        toks.append(f"ENDTAG_{last.tag_}")
        toks.append(f"ENDDEP_{last.dep_}")
        if len(words) >= 2:
            toks.append(f"END2_{words[-2].pos_}_{last.pos_}")
    if is_styled_rules(sent):
        toks.append("RULE_HIT")
    return " ".join(toks)


@lru_cache
def _load_clf():
    if not CLF_PATH.exists():
        print(f"[yoda] WARNING: {CLF_PATH} not found; using rule-based fallback.", flush=True)
        return None
    try:
        import joblib
        clf = joblib.load(CLF_PATH)
        print(f"[yoda] Loaded classifier from {CLF_PATH}", flush=True)
        return clf
    except Exception as e:
        print(f"[yoda] WARNING: failed to load {CLF_PATH} ({e}); using rule-based fallback.", flush=True)
        return None


def is_styled(sent) -> bool:
    """sent: one spaCy sentence span. True if the sentence is in Yoda word order."""
    clf = _load_clf()
    if clf is None:
        return is_styled_rules(sent)
    return bool(clf.predict([sent_to_features(sent)])[0])
