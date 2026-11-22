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


def is_styled(sent) -> bool:
    """sent: one spaCy sentence span. True if the sentence is in Yoda word order."""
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

    # Rule 2: Yoda's tail, "<fronted part>, <noun phrase> <auxiliary>." ("..., you must." /
    # "..., a chicken leg is." / "..., the fish did."). Needs the comma and a noun phrase right
    # before the auxiliary: normal answers also end in "is" or "do" ("Here is what you should do.").
    # spaCy often tags a final "did" as a main verb, so the lemma is checked too.
    last = words[-1]
    commas = [t.i for t in sent if t.text == ","]
    if commas:
        first = [t for t in words if t.i < commas[-1]]
        # "Yes, it is." / "No, it does not." / "Of course, it is." are normal replies: a short
        # yes/no opener is not Yoda (but "No small danger on a swim, a cramp is." still counts)
        if (not first
                or (len(first) <= 2 and (first[0].pos_ == "INTJ" or first[0].lower_ in INTERJECTIONS))):
            commas = []
        lone_adverb = len(first) == 1 and first[0].pos_ == "ADV"      # "Honestly, it is." vs "Here, a list ... is."
    if commas and (last.pos_ == "AUX" or last.tag_ == "MD" or last.lemma_ in TAIL_AUX_LEMMAS):
        tail = _unquoted([t for t in words if t.i > commas[-1]][:-1])  # between last comma and aux
        if ((3 if lone_adverb else 1) <= len(tail) <= 25
                and (tail[0].pos_ in NOUN_STARTS or tail[0].tag_ == "VBN")   # "torn scraps did"
                and tail[0].lower_ not in WH_WORDS
                and any(t.pos_ in {"NOUN", "PROPN", "PRON"} for t in tail)
                and not any(t.i == sent.root.i and t.i != last.i for t in tail)   # main verb not in tail
                and not any(t.pos_ in {"VERB", "AUX"} and not _subordinate(t)
                            and t.dep_ not in {"aux", "auxpass", "neg"}       # "should be", "has been"
                            and t.tag_ not in {"VBN", "VBG"} for t in tail)
                and not any(t.lower_ in WH_WORDS for t in tail)):
            return True

    # Rule 3: "<fronted phrase>, <noun phrase> <verb>." where the fronted phrase has no finite verb
    # and is not a time/place phrase or subordinate clause ("Fine punch, the juice of lemons makes.").
    # Relies on word classes, not on spaCy finding the subject, which it often misses here.
    if commas:
        before = [t for t in words if t.i < commas[-1]]
        after = [t for t in words if t.i > commas[-1]]
        final = words[-1]
        # spaCy's small model often tags a sentence-final "makes"/"costs" as a plural noun;
        # a clause with no other verb ("a cup of sugar makes") tells us it is really the verb.
        final_is_verb = final.pos_ == "VERB" or (
            final.tag_ == "NNS" and not any(t.pos_ in {"VERB", "AUX"} for t in after[:-1]))
        starts_with_quote = sent[0].text in {'"', "\u201c", "''", "``"}       # '"I am tired," she said.'
        if (final_is_verb and final.lemma_ not in INTRANSITIVE and not starts_with_quote
                and (len(before) >= 2 or before[0].pos_ in {"NOUN", "PROPN"})   # "Photosynthesis, plants use."
                and 2 <= len(after) <= 10
                and before[0].pos_ not in {"ADP", "SCONJ"}
                and sent.root.i > commas[-1]                      # main verb after the comma
                and not any(t.ent_type_ in {"DATE", "TIME"} for t in before)
                and after[0].pos_ in NOUN_STARTS
                and any(t.pos_ in {"NOUN", "PROPN", "PRON"} for t in after[:-1])):
            return True

    # Rule 4: copula with its complement moved in front of the subject ("Easy it is, ...")
    # No comma between the fronted word and the subject: "Honestly, it is." is normal English.
    if (root.lemma_ == "be" and subjects and subjects[0].i > words[0].i
            and not any(t.text == "," and t.i < subjects[0].i for t in sent)
            and words[0].pos_ in {"ADJ", "ADV", "NOUN"} and words[0].lower_ != "there"
            and not any(c.dep_ in {"attr", "acomp"} and c.i > root.i for c in root.children)):
        return True

    return False
