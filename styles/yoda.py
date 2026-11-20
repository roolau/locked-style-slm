"""Yoda detector rules. Owner: Roope.

Only decides whether ONE sentence is in Yoda word order. Cleaning, sentence splitting,
scoring and the threshold live in common/style.py and configs/yoda.yaml.
This is a tested starting point: run `python -m styles.validate_yoda` on the full dataset and refine.

Yoda moves the object or description to the front and leaves the subject and verb at the end:
"Strong, you are." / "Fine punch, the juice of lemons makes." / "Easy it is, to tell."
Normal English can also front a time or place phrase ("In 1990, the company was founded."),
so a fronted prepositional or subordinate clause alone never counts.
"""
SUBJECTS = {"nsubj", "nsubjpass", "expl"}
CORE_COMPLEMENTS = {"dobj", "attr", "acomp", "xcomp", "ccomp", "oprd"}
FINITE_VERB_TAGS = {"VBD", "VBZ", "VBP", "MD"}


def _words(span):
    return [t for t in span if not (t.is_punct or t.is_space)]


def is_styled(sent) -> bool:
    """sent: one spaCy sentence span. True if the sentence is in Yoda word order."""
    words = _words(sent)
    if len(words) < 3:
        return False
    root = sent.root
    subjects = [t for t in root.children if t.dep_ in SUBJECTS]

    # Rule 1: a core complement of the main verb comes before its subject ("Strong, you are.")
    complements = [t for t in root.children if t.dep_ in CORE_COMPLEMENTS]
    if subjects and complements and min(c.i for c in complements) < subjects[0].i:
        return True

    # Rule 2: the sentence ends in an auxiliary ("..., you must." / "..., a chicken leg is.")
    if words[-1].pos_ == "AUX":
        return True

    # Rule 3: "<fronted phrase>, <subject> <verb>." where the fronted phrase has no verb of its own
    # and is not a time/place phrase or subordinate clause ("Fine punch, the juice of lemons makes.")
    commas = [t.i for t in sent if t.text == ","]
    if commas and words[-1].pos_ == "VERB":
        before = [t for t in words if t.i < commas[-1]]
        after = [t for t in words if t.i > commas[-1]]
        if (len(before) >= 2
                and before[0].pos_ not in {"ADP", "SCONJ"}
                and not any(t.tag_ in FINITE_VERB_TAGS for t in before)
                and any(t.dep_ in SUBJECTS for t in after)):
            return True

    # Rule 4: copula with its complement moved in front of the subject ("Easy it is, ...")
    if (root.lemma_ == "be" and subjects and subjects[0].i > words[0].i
            and words[0].pos_ in {"ADJ", "ADV", "NOUN"} and words[0].lower_ != "there"
            and not any(c.dep_ in {"attr", "acomp"} and c.i > root.i for c in root.children)):
        return True

    return False
