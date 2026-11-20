"""Shakespearean Yoda: merges the two V2 adapters with weights w and 1 - w and scores
the answers with both detectors.

Usage: python -m demo.hybrid [--rank 16] [--limit 50]
Needs data/heldout_plain.jsonl and both trained adapters (local or on the Hub). Owner: Roope.
"""
import argparse
import json
from statistics import mean

from common.chat import generate, load_with_adapters, messages
from common.config import DATA, EVAL_GEN, RESULTS, adapter_ref
from common.style import score

p = argparse.ArgumentParser()
p.add_argument("--rank", type=int, default=16)
p.add_argument("--limit", type=int, default=50)
a = p.parse_args()

model, tok = load_with_adapters({"yoda": adapter_ref("yoda", "adv", a.rank),
                                 "shakespeare": adapter_ref("shakespeare", "adv", a.rank)})
questions = [json.loads(line)["turns"][0]
             for line in open(DATA / "heldout_plain.jsonl", encoding="utf-8")][:a.limit]
convs = [messages(q) for q in questions]

rows = []
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    name = f"mix-{w}"
    # "cat" keeps the merged update an exact weighted sum of the two adapters
    model.add_weighted_adapter(["yoda", "shakespeare"], [w, 1 - w],
                               adapter_name=name, combination_type="cat")
    model.set_adapter(name)
    answers = [ans for [ans] in generate(model, tok, convs, EVAL_GEN)]
    rows.append({"weight_yoda": w,
                 "yoda_score": round(mean(score("yoda", x) for x in answers), 3),
                 "shakespeare_score": round(mean(score("shakespeare", x) for x in answers), 3),
                 "example": answers[0]})
    print(rows[-1])
    model.set_adapter("yoda")
    model.delete_adapter(name)

RESULTS.mkdir(exist_ok=True)
json.dump(rows, open(RESULTS / f"hybrid-r{a.rank}.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
