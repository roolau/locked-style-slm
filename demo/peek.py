"""Prints answers from an adapter next to the base model, for reading by eye.

Usage: python -m demo.peek --adapter adapters/yoda-style-r16-pilot [--n 8]
Owner: Roope.
"""
import argparse
import json
import random

import torch

from peft import PeftModel

from common.chat import generate, load_base, messages
from common.config import DATA, EVAL_GEN, SEED

p = argparse.ArgumentParser()
p.add_argument("--adapter", required=True)
p.add_argument("--n", type=int, default=8)
a = p.parse_args()

rows = [json.loads(l) for l in open(DATA / "heldout_plain.jsonl", encoding="utf-8")]
random.seed(SEED)
prompts = [r["turns"][0] for r in random.sample(rows, a.n)]
convs = [messages(u) for u in prompts]

base, tok = load_base(torch.bfloat16)
model = PeftModel.from_pretrained(base, a.adapter).eval()
styled = generate(model, tok, convs, EVAL_GEN)
with model.disable_adapter():        # same weights, adapter off = the base model
    plain = generate(model, tok, convs, EVAL_GEN)

for u, b, s in zip(prompts, plain, styled):
    print(f"\n=== {u}\n--- base:    {b[0][:300]}\n--- adapter: {s[0][:300]}")
