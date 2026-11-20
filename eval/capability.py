"""Runs GSM8K and MMLU with lm-evaluation-harness on one model. Works on Windows and Linux.

Usage: python -m eval.capability --style yoda --variant adv --rank 16   (or --variant prompted)
Owner: Nino.
"""
import argparse
import subprocess

from common.config import BASE_MODEL, RESULTS, SEED, adapter_name, adapter_ref, style_config

TASKS = {"gsm8k": 250, "mmlu": 20}          # mmlu: 20 questions per subject (~1,100 in total)

p = argparse.ArgumentParser()
p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
p.add_argument("--variant", choices=["prompted", "style", "adv"], required=True)
p.add_argument("--rank", type=int, default=16)
a = p.parse_args()

model_args = f"pretrained={BASE_MODEL},dtype=bfloat16"
extra = []
if a.variant == "prompted":                  # V0: base model + style system prompt
    run = "prompted"
    extra = ["--system_instruction", style_config(a.style)["system"]]
else:                                        # trained adapter, local folder or Hub ID
    run = adapter_name(a.style, a.variant, a.rank)
    model_args += f",peft={adapter_ref(a.style, a.variant, a.rank)}"

for task, limit in TASKS.items():
    cmd = ["lm_eval", "--model", "hf", "--model_args", model_args,
           "--tasks", task, "--limit", str(limit),
           "--apply_chat_template", "--fewshot_as_multiturn",
           "--batch_size", "8", "--seed", str(SEED),
           "--output_path", str(RESULTS / a.style / run / "capability"), *extra]
    print(" ".join(cmd[:12]), "...")
    subprocess.run(cmd, check=True)
