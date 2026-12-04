"""Runs GSM8K and MMLU with lm-evaluation-harness on one model. Works on Windows and Linux.

Usage: python -m eval.capability --style yoda --variant adv --rank 16   (or --variant prompted / base)
       python -m eval.capability --style yoda --adapter adapters/yoda-sft-r16-v1 --name sft
Owner: Nino.
"""
import argparse
import subprocess

from common.config import BASE_MODEL, RESULTS, SEED, adapter_name, adapter_ref, style_config

TASKS = {"gsm8k": 250, "mmlu": 20}          # mmlu: 20 questions per subject (~1,100 in total)

p = argparse.ArgumentParser()
p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
p.add_argument("--variant", choices=["base", "prompted", "style", "adv"], default=None)
p.add_argument("--rank", type=int, default=16)
# Added: evaluate any adapter folder (e.g. the SFT and SFT->DPO adapters) under a short run name
p.add_argument("--adapter", default=None, help="adapter folder or Hub ID; overrides --variant")
p.add_argument("--name", default=None, help="run name for the results folder (with --adapter)")
p.add_argument("--tasks", default="gsm8k,mmlu", help="comma-separated subset of tasks (default: gsm8k,mmlu)")
p.add_argument("--limit", type=int, default=None, help="override sample limit for selected tasks (e.g. 20 for quick check)")
p.add_argument("--max-gen-toks", type=int, default=None, help="override generation token cap via lm-eval --gen_kwargs (e.g. 512)")
p.add_argument("--log-samples", action="store_true", help="save per-question generations (always enabled for gsm8k)")
a = p.parse_args()
if not (a.variant or a.adapter):
    p.error("give --variant or --adapter")

# Changed: fp16 on GPUs without bf16 (Colab T4)
import torch
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
model_args = f"pretrained={BASE_MODEL},dtype={dtype}"
extra = []
if a.adapter:                                # Added: explicit adapter path, no system prompt
    run = a.name or a.adapter.rstrip("/\\").split("/")[-1].split("\\")[-1]
    model_args += f",peft={a.adapter}"
elif a.variant == "base":                    # Added: untouched base model, no system prompt (reference)
    run = "base"
elif a.variant == "prompted":                # V0: base model + style system prompt
    run = "prompted"
    extra = ["--system_instruction", style_config(a.style)["system"]]
else:                                        # trained adapter, local folder or Hub ID
    run = adapter_name(a.style, a.variant, a.rank)
    model_args += f",peft={adapter_ref(a.style, a.variant, a.rank)}"

selected = [t.strip() for t in a.tasks.split(",") if t.strip()]
for task in selected:
    if task not in TASKS:
        p.error(f"unknown task {task!r}; choose from {list(TASKS)}")
    limit = a.limit if a.limit is not None else TASKS[task]
    cmd = ["lm_eval", "--model", "hf", "--model_args", model_args,
           "--tasks", task, "--limit", str(limit),
           "--apply_chat_template", "--fewshot_as_multiturn",
           "--batch_size", "8", "--seed", str(SEED),
           "--output_path", str(RESULTS / a.style / run / "capability"), *extra]
    if a.max_gen_toks is not None:
        cmd += ["--gen_kwargs", f"max_gen_toks={a.max_gen_toks}"]
    if a.log_samples or task == "gsm8k":
        cmd.append("--log_samples")
    print(" ".join(cmd[:12]), "...")
    subprocess.run(cmd, check=True)
