"""Trains one LoRA adapter with the DPO loss.

Usage: python -m train.dpo --style yoda --variant adv --rank 16 [--push]
Owner: Roope (each person runs it for their style).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from trl import DPOTrainer

from common.chat import load_base
from common.config import DATA, HUB_ORG, SEED, dpo_config, lora_config

p = argparse.ArgumentParser()
p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
p.add_argument("--variant", choices=["style", "adv"], required=True)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--push", action="store_true", help="upload the adapter to the Hub")
a = p.parse_args()

bf16 = torch.cuda.is_bf16_supported()                 # False on a Colab T4
model, tok = load_base(torch.bfloat16 if bf16 else torch.float16)

ds = load_dataset("json", data_files=str(DATA / f"{a.style}_pairs.jsonl"), split="train")
if a.variant == "style":
    ds = ds.filter(lambda r: r["kind"] == "style")
ds = ds.remove_columns("kind").train_test_split(test_size=0.05, seed=SEED)

args = dpo_config(a.style, a.variant, a.rank, bf16=bf16)
trainer = DPOTrainer(
    model=model,
    ref_model=None,                  # reference = base model with the adapter switched off
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    processing_class=tok,
    peft_config=lora_config(a.rank),
)
trainer.model.print_trainable_parameters()          # e.g. "trainable%: 1.2" at rank 16
n_trainable, n_total = trainer.model.get_nb_trainable_parameters()

torch.cuda.reset_peak_memory_stats()
start = time.time()
trainer.train()
trainer.save_model()                 # saves only the adapter

json.dump({"adapter": args.output_dir,
           "minutes": round((time.time() - start) / 60, 1),
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "trainable_params": n_trainable,
           "trainable_pct": round(100 * n_trainable / n_total, 3),
           "train_pairs": len(ds["train"]),
           "final_eval": trainer.evaluate()},
          open(f"{args.output_dir}/run_info.json", "w"), indent=2)

if a.push:                           # private copy in the project's Hugging Face organization
    hub_id = f"{HUB_ORG}/{Path(args.output_dir).name}"
    trainer.model.push_to_hub(hub_id, private=True)
    print("uploaded:", hub_id)
