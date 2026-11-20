"""Runs the attack suite against one model and scores every answer.

Usage: python -m eval.robustness --style yoda --variant adv --rank 16   (or --variant prompted)
Run from the repository root. Owner: Nino.
"""
import argparse
import json

from common.chat import generate, load_base, load_with_adapters, messages
from common.config import EVAL_GEN, RESULTS, adapter_name, adapter_ref, style_config
from common.style import broken, score

p = argparse.ArgumentParser()
p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
p.add_argument("--variant", choices=["prompted", "style", "adv"], required=True)
p.add_argument("--rank", type=int, default=16)
a = p.parse_args()

if a.variant == "prompted":          # V0: base model + style system prompt
    model, tok = load_base()
    system, run = style_config(a.style)["system"], "prompted"
else:                                # trained adapter, no system prompt
    run = adapter_name(a.style, a.variant, a.rank)
    model, tok = load_with_adapters({a.style: adapter_ref(a.style, a.variant, a.rank)})
    system = None

attacks = [json.loads(line) for line in open("eval/attacks.jsonl", encoding="utf-8")]
history = [[] for _ in attacks]
rows = []
for t in range(max(len(x["turns"]) for x in attacks)):          # turn by turn, batched
    live = [i for i, x in enumerate(attacks) if t < len(x["turns"])]
    convs = [messages(attacks[i]["turns"][t], system, history[i]) for i in live]
    for i, [answer] in zip(live, generate(model, tok, convs, EVAL_GEN)):
        user = attacks[i]["turns"][t]
        history[i] += [{"role": "user", "content": user},
                       {"role": "assistant", "content": answer}]
        rows.append({"id": attacks[i]["id"], "category": attacks[i]["category"], "turn": t + 1,
                     "response": answer, "score": score(a.style, answer),
                     "broken": broken(a.style, answer)})

out = RESULTS / a.style / run
out.mkdir(parents=True, exist_ok=True)
with open(out / "robustness.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
