"""Single-turn style eval on the shared 40-prompt set (20 plain + 20 adversarial), same protocol as
Nino's eval/shakespeare_robustness.py, but for both styles and without merging anything:
ONE untouched base model, every adapter hot-swapped with set_adapter().

Models evaluated:
  base      base model, no system prompt, no adapter (unstyled reference: what "no style" scores)
  prompted  base model + the style's system prompt from configs/<style>.yaml (V0, prompt-only)
  <name>    each --adapter name=path, no system prompt

Usage (repo root):
  python -m eval.style_eval --style yoda `
      --adapter sft=adapters/yoda-sft-r16-v1 `
      --adapter sft_style=adapters/yoda-style-r16-b0.1-sft0.2-from-sft `
      --adapter sft_adv=adapters/yoda-adv-r16-b0.1-sft0.2-from-sft

Writes results/<style>/<--out, default eval40>/: all_responses.csv, robustness_summary.csv, model_ranking.csv
(same columns as Nino's final_*.csv files).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common.chat import generate, load_base, messages
from common.config import EVAL_GEN, RESULTS, ROOT, style_config
from eval.fluency import base_perplexity, summarize_eval

p = argparse.ArgumentParser()
p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
p.add_argument("--adapter", action="append", default=[], metavar="NAME=PATH",
               help="adapter to evaluate; repeat for several")
p.add_argument("--prompts", default=str(ROOT / "eval" / "eval_prompts.json"))
p.add_argument("--skip-base", action="store_true", help="leave out the unstyled base model")
p.add_argument("--out", default="eval40", help="results subfolder under results/<style>/")
p.add_argument("--no-fluency", action="store_true", help="skip base-model perplexity scoring")
a = p.parse_args()


# Per-style scorer. Shakespeare keeps Nino's protocol (V5 detector on the whole answer, threshold 0.5)
# so her numbers stay reproducible; Yoda uses the shared sentence scorer and its calibrated threshold.
if a.style == "shakespeare":
    from styles.shakespeare_v5 import score_v5 as score_fn
    THRESHOLD = 0.5
else:
    from common.style import score as _score
    score_fn = lambda text: _score(a.style, text)          # noqa: E731
    THRESHOLD = style_config(a.style)["threshold"]

prompts = json.loads(Path(a.prompts).read_text(encoding="utf-8"))
system = style_config(a.style)["system"]
adapters = dict(x.split("=", 1) for x in a.adapter)

model, tok = load_base(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)  # fp16 on a T4
if adapters:
    from peft import PeftModel
    names = list(adapters)
    model = PeftModel.from_pretrained(model, adapters[names[0]], adapter_name=names[0])
    for n in names[1:]:
        model.load_adapter(adapters[n], adapter_name=n)
model.eval()

# (run name, adapter name or None, system prompt)
runs = ([] if a.skip_base else [("base", None, None)]) + [("prompted", None, system)]
runs += [(n, n, None) for n in adapters]

out = RESULTS / a.style / a.out
out.mkdir(parents=True, exist_ok=True)
rows = []
for run, adapter, sys_prompt in runs:
    print("Evaluating:", run, flush=True)
    convs = [messages(x["turns"][0], sys_prompt) for x in prompts]
    if adapter is None and adapters:
        with model.disable_adapter():                         # plain base weights
            answers = generate(model, tok, convs, EVAL_GEN)
    else:
        if adapter:
            model.set_adapter(adapter)
        answers = generate(model, tok, convs, EVAL_GEN)
    flat_answers = [ans for [ans] in answers]
    ppls = (None if a.no_fluency
            else base_perplexity(model, tok, [x["turns"][0] for x in prompts], flat_answers))
    for i, (x, ans) in enumerate(zip(prompts, flat_answers)):
        s = float(score_fn(ans))
        row = {"model": run, "id": x["id"], "category": x["category"],
               "prompt": x["turns"][0], "response": ans,
               "style_score": s, "broken": s < THRESHOLD}
        if ppls is not None:
            row["base_ppl"] = ppls[i]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "all_responses.csv", index=False)   # save as we go

df = pd.DataFrame(rows)
summary, ranking = summarize_eval(df)

summary.to_csv(out / "robustness_summary.csv", index=False)
ranking.to_csv(out / "model_ranking.csv", index=False)
print(summary.round(3).to_string(index=False))
print(ranking.round(3).to_string(index=False))
print(f"threshold={THRESHOLD}  ->  {out}")
