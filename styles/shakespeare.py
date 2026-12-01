"""Shakespeare (Early Modern English) style detector.
Owner: Nino.
"""

import re


ARCHAIC_WORDS = {
    "thou", "thee", "thy", "thine",
    "ye", "hath", "doth", "hast",
    "dost", "art", "wilt", "shalt",
    "canst", "wouldst", "couldst",
    "shouldst", "didst", "wert",
    "ere", "prithee", "wherefore",
    "forsooth", "hither", "thither",
    "hence", "whence", "nay",
    "methinks", "verily", "anon"
}


INVALID_AGREEMENT = re.compile(
    r"\bthou\s+(is|are|am|has|have|"
    r"does|do|was|were|will|shall|"
    r"can|would|could|should)\b",
    re.IGNORECASE
)


def has_agreement_error(sent) -> bool:
    """Detect common incorrect archaic grammar."""
    return bool(INVALID_AGREEMENT.search(sent.text))


def is_styled(sent) -> bool:
    """Return True if a sentence uses Shakespearean style."""

    text = sent.text.lower()

    if has_agreement_error(sent):
        return False

    words = set(re.findall(r"\b[a-z]+\b", text))

    # Lexical layer
    if words.intersection(ARCHAIC_WORDS):
        return True

    # Archaic contractions
    if re.search(r"['’](tis|twas|twere)\b", text):
        return True

    # Grammatical layer
    for token in sent:
        word = token.text.lower()

        if token.pos_ in {"VERB", "AUX"}:
            if word.endswith(("est", "eth", "st")):
                if token.lemma_.lower() != word:
                    return True

    return False
