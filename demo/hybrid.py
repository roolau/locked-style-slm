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
from eval.fluency import base_perplexity
from styles.shakespeare_v6 import score_v6

p = argparse.ArgumentParser()
p.add_argument("--rank", type=int, default=16)
p.add_argument("--limit", type=int, default=50)
p.add_argument("--yoda", default=None, help="path to Yoda adapter (default: adapter_ref)")
p.add_argument("--shakespeare", default=None, help="path to Shakespeare adapter (default: adapter_ref)")
p.add_argument("--show", type=int, default=5, help="print this many sample responses per weight")
p.add_argument("--prompt", action="append", default=[], help="custom prompt(s) instead of heldout_plain.jsonl")
a = p.parse_args()

yoda_path = a.yoda or adapter_ref("yoda", "adv", a.rank)
shak_path = a.shakespeare or adapter_ref("shakespeare", "adv", a.rank)
model, tok = load_with_adapters({"yoda": yoda_path, "shakespeare": shak_path})
questions = a.prompt or [json.loads(line)["turns"][0]
                         for line in open(DATA / "heldout_plain.jsonl", encoding="utf-8")][:a.limit]
convs = [messages(q) for q in questions]

rows = []
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    name = f"mix_{int(w * 100)}"
    # "cat" keeps the merged update an exact weighted sum of the two adapters
    model.add_weighted_adapter(["yoda", "shakespeare"], [w, 1 - w],
                               adapter_name=name, combination_type="cat")
    model.set_adapter(name)
    answers = [ans for [ans] in generate(model, tok, convs, EVAL_GEN)]
    ppls = base_perplexity(model, tok, questions, answers)
    rows.append({"weight_yoda": w,
                 "yoda_score": round(mean(score("yoda", x) for x in answers), 3),
                 "shakespeare_score": round(mean(score_v6(x) for x in answers), 3),
                 "mean_base_ppl": round(mean(ppls), 2),
                 "example": answers[0],
                 "samples": [{"prompt": q, "response": ans} for q, ans in zip(questions[:a.show], answers[:a.show])]})
    print(f"\n=== weight_yoda={w} (yoda={rows[-1]['yoda_score']}, shak={rows[-1]['shakespeare_score']}, ppl={rows[-1]['mean_base_ppl']}) ===")
    for s in rows[-1]["samples"]:
        print(f"  Q: {s['prompt']}\n  A: {s['response'][:300]}")
    model.set_adapter("yoda")
    model.delete_adapter(name)

RESULTS.mkdir(exist_ok=True)
json.dump(rows, open(RESULTS / f"hybrid-r{a.rank}.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
