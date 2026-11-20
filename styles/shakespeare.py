"""Shakespeare (Early Modern English) detector rules. Owner: Nino.

Only decides whether ONE sentence is in style. Cleaning, sentence splitting,
scoring and the threshold live in common/style.py and configs/shakespeare.yaml.

Planned rules (see the design doc, component 2):
  - lexical layer: thou, thee, thy, thine, hath, doth, art, ere, 'tis, prithee, ...
  - agreement layer: "thou" takes -st/-est or art/hast/wilt/shalt/canst/dost;
    third-person verbs may take -eth
  - agreement errors ("thou is", "thou has") are counted separately as the fake Shakespeare rate
"""


def is_styled(sent) -> bool:
    """sent: one spaCy sentence span. True if the sentence is in Early Modern English style."""
    raise NotImplementedError("Nino: implement the Shakespeare rules here")
