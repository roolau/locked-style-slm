
import re
import spacy
import common.style as shared_style

nlp = spacy.load("en_core_web_sm")
def extract_features_v3(sent):

    text = sent.text.lower()
    words = set(re.findall(r"\b[a-z]+\b", text))

    lexical = bool(words & ARCHAIC_WORDS_V3)

    morphological = bool(words & ARCHAIC_VERBS_V3)

    syntactic = bool(
        re.search(
            r"\b(thou\s+art|art\s+thou|"
            r"dost\s+thou|hast\s+thou|"
            r"shalt\s+thou|wilt\s+thou)\b",
            text
        )
    )

    contraction = bool(
        re.search(r"['’](tis|twas|twere)\b", text)
    )

    grammar_error = has_agreement_error_v3(sent)

    return {
        "lexical": lexical,
        "morphological": morphological,
        "syntactic": syntactic,
        "contraction": contraction,
        "grammar_error": grammar_error
    }

def has_agreement_error_v3(sent):

    if INVALID_AGREEMENT_V3.search(sent.text):
        return True

    for token in sent:

        if token.lower_ == "thou":

            verb = token.head

            if verb.lower_ in ARCHAIC_VERBS_V3:
                if verb.lower_.endswith("eth"):
                    return True
                continue

            if verb.pos_ in {"VERB", "AUX"}:
                if verb.tag_ == "VBZ":
                    return True

    return False

def has_verb_v4(sent, style="shakespeare"):

    # Standard grammatical analysis
    if any(t.pos_ in {"VERB", "AUX"} for t in sent):
        return True

    # Shakespeare-specific fallback
    if style == "shakespeare":

        for token in sent:
            word = token.lower_

            if word == "art":
                if any(t.lower_ == "thou" for t in sent):
                    return True
                continue

            if word in ARCHAIC_VERB_FORMS:
                return True

    return False

def is_styled_v4(sent):

    features = extract_features_v3(sent)

    words = {
        token.lower_
        for token in sent
        if not token.is_punct
    }

    features["morphological"] = bool(
        words & ARCHAIC_VERBS_V4
    )

    if features["grammar_error"]:
        return False

    return any([
        features["lexical"],
        features["morphological"],
        features["syntactic"],
        features["contraction"]
    ])

def is_styled_v5(sent):

    text = sent.text.lower()
    text = text.replace("’", "'")

    # 1. Detect incorrect archaic grammar
    grammar_errors = [
        r"\bthou\s+(is|are|has|hath|have|having|does|do)\b",
        r"\bthou\s+(knows|speaks|loves|goes|thinks)\b",
        r"\b(he|she|it)\s+(hast|art|dost|shalt|wilt)\b",
        r"\b(he|she|it)\s+\w+est\b"
    ]

    if any(re.search(p, text) for p in grammar_errors):
        return False

    # Check subject-verb agreement
    for token in sent:
        if token.lower_.endswith("est"):
            for child in token.children:
                if child.dep_ == "nsubj":
                    if child.lower_ not in ["thou"]:
                        return False

    # 2. Ignore references to archaic words
    if re.search(
        r"\b(word|pronoun|term)\s+['\"]?(thou|thee|thy|thine)\b",
        text
    ):
        return False

    # 3. Additional archaic vocabulary
    archaic_words = {
        "alas", "prithee", "whereof", "wherefore",
        "whence", "henceforth", "twain",
        "speake", "seene", "forsooth",
        "methinks", "perchance", "thither",
        "hither", "ere", "nay"
    }

    words = set(re.findall(r"\b\w+\b", text))

    if words & archaic_words:
        return True

    # 4. Archaic contractions
    if re.search(r"\b\w+'d\b", text):
        return True

    if re.search(r"\b(tis|twas|twere)\b", text):
        return True

    if re.search(r"\bi'\s+th'", text):
        return True

    # 5. Archaic syntax
    if re.search(
        r"\b(we|i|you|they)\s+\w+\s+(it|him|her)\s+not\b",
        text
    ):
        return True

    # 6. Preserve existing V4 rules
    return bool(is_styled_v4(sent))

def score_v5(text):

    sents = sentences_v4(str(text))

    if not sents:
        return 0.0

    return sum(
        is_styled_v5(sent) for sent in sents
    ) / len(sents)

def sentences_v4(text, style="shakespeare"):

    # Preserve the original system for Yoda
    if style != "shakespeare":
        return shared_style.sentences(text)

    # Use the existing cleaning rules
    text = shared_style._CODE.sub(" ", text)

    text = shared_style._LIST_MARKER.sub(
        "", text
    ).replace("**", "").replace("__", "")

    text = re.sub(r"[:;]|\n+", ". ", text)
    text = re.sub(r"\.(\s*\.)+", ". ", text)

    doc = nlp(re.sub(r"\s+", " ", text).strip())

    return [
        sent for sent in doc.sents
        if len([
            t for t in sent
            if not (t.is_punct or t.is_space)
        ]) > 2
        and not shared_style._NUMERIC.match(
            sent.text.strip()
        )
        and (
            has_verb_v4(sent, style)
            or any(t.text == "," for t in sent)
        )
    ]

ARCHAIC_VERBS_V3 = {
    "speaketh", "loveth", "knoweth",
    "goeth", "cometh", "maketh",
    "taketh", "giveth", "seeth",
    "thinketh", "sayeth", "saith",
    "liveth", "walketh", "worketh",
    "bringeth", "findeth", "seemeth",
    "standeth", "understandeth",
    "knowest", "speakest", "lovest",
    "thinkest", "seest", "goest",
    "comest", "makest", "takest"
}

ARCHAIC_VERB_FORMS = ARCHAIC_VERBS_V3 | {
    "art", "hath", "doth", "hast",
    "dost", "wilt", "shalt", "canst",
    "wouldst", "couldst", "shouldst",
    "didst", "wert", "mayst", "mightst",
    "learneth", "learnest"
}

ARCHAIC_WORDS_V3 = {
    "thou", "thee", "thy", "thine",
    "ye", "hath", "doth", "hast",
    "dost", "wilt", "shalt", "canst",
    "wouldst", "couldst", "shouldst",
    "didst", "wert", "ere", "prithee",
    "wherefore", "forsooth", "hither",
    "thither", "whence", "methinks",
    "verily", "anon", "betwixt",
    "oft", "whilst", "mayst", "mightst"
}

INVALID_AGREEMENT_V3 = re.compile(
    r"\bthou\s+(is|are|am|has|have|"
    r"does|do|was|were|will|shall|"
    r"can|would|could|should)\b",
    re.IGNORECASE
)

ARCHAIC_VERBS_V4 = ARCHAIC_VERBS_V3 | {
    "learneth", "learnest"
}