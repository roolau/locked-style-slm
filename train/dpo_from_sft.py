"""SFT-initialized DPO training for style alignment.

Usage:
python -m train.dpo_from_sft --style shakespeare --variant style --rank 16 --loss sigmoid --lr 5e-5 --beta 0.1 --epochs 2 --init-adapter adapters/shakespeare-sft-r16-v1

For adversarial training, use --variant adv.

The base model is never merged. The SFT adapter is loaded twice on the same base:
"default" (trained by DPO) and "reference" (frozen KL anchor). "reference" is deleted
before saving, so the output is ONE rank-r LoRA that hot-swaps onto the plain base model.

Based on the shared DPO training implementation.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from datasets import load_dataset
from trl import DPOTrainer

from common.chat import load_base
from common.config import DATA, HUB_ORG, SEED, dpo_config, lora_config

p = argparse.ArgumentParser()
p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
p.add_argument("--variant", choices=["style", "adv"], required=True)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--push", action="store_true", help="upload the adapter to the Hub")
p.add_argument("--lr", type=float, default=None, help="override the learning rate in common/config.py")
p.add_argument("--beta", type=float, default=None,
               help="override beta (KL leash to the base model); smaller = the model may move further")
p.add_argument("--loss", default="sigmoid",
               help="TRL loss_type: sigmoid = standard DPO; apo_zero = anchored DPO that must raise the chosen likelihood")
# Added: auxiliary SFT weight (TRL 1.14 replacement for deprecated rpo_alpha) and optional epoch override
p.add_argument("--sft-weight", type=float, default=0.0,
               help="add an SFT NLL anchor on chosen answers with this weight (e.g. 0.1 or 0.5)")
p.add_argument("--epochs", type=float, default=None, help="override num_train_epochs in common/config.py")
p.add_argument("--pilot", type=int, default=0, help="train on only this many pairs, 1 epoch, to check the run learns")
p.add_argument("--init-adapter", required=True)
a = p.parse_args()

bf16 = torch.cuda.is_bf16_supported()                 # False on a Colab T4
model, tok = load_base(torch.bfloat16 if bf16 else torch.float16)

ds = load_dataset("json", data_files=str(DATA / f"{a.style}_pairs.jsonl"), split="train")
if a.variant == "style":
    ds = ds.filter(lambda r: r["kind"] == "style")
ds = ds.remove_columns("kind").train_test_split(test_size=0.05, seed=SEED)

# Added: combine preference loss + SFT loss when --sft-weight > 0 (TRL >= 0.29 multi-loss API)
if a.sft_weight > 0:
    over = {"loss_type": [a.loss, "sft"], "loss_weights": [1.0, a.sft_weight]}
else:
    over = {"loss_type": a.loss}     # loss and learning-rate sweeps without editing the shared config
if a.lr:
    over["learning_rate"] = a.lr
if a.beta:
    over["beta"] = a.beta
if a.epochs:
    over["num_train_epochs"] = a.epochs
if a.pilot:
    over.update(num_train_epochs=a.epochs or 1, eval_steps=5, logging_steps=2)
args = dpo_config(a.style, a.variant, a.rank, bf16=bf16, **over)
if a.loss != "sigmoid":
    args.output_dir += f"-{a.loss}"
if a.beta:
    args.output_dir += f"-b{a.beta:g}"
if a.sft_weight > 0:
    args.output_dir += f"-sft{a.sft_weight:g}"
if a.pilot:                          # small trial run: subset, 1 epoch, frequent eval, separate folder
    ds["train"] = ds["train"].shuffle(seed=SEED).select(range(min(a.pilot, len(ds["train"]))))
    ds["test"] = ds["test"].select(range(min(40, len(ds["test"]))))
    args.output_dir += f"-pilot-lr{args.learning_rate:g}"
args.output_dir += "-from-sft"

# Load SFT adapter unmerged: "default" is trained by DPO, "reference" stays frozen as the KL anchor.
model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True, adapter_name="default")
model.load_adapter(a.init_adapter, adapter_name="reference")
args.model_adapter_name = "default"
args.ref_adapter_name = "reference"

trainer = DPOTrainer(
    model=model,
    ref_model=None,                  # uses the frozen "reference" adapter on the same base model
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["test"],
    processing_class=tok,
    peft_config=None,                # model is already a PeftModel
)
trainer.model.print_trainable_parameters()
n_trainable, n_total = trainer.model.get_nb_trainable_parameters()

torch.cuda.reset_peak_memory_stats()
start = time.time()
trainer.train()

# Run final eval BEFORE removing the reference adapter (DPO eval needs it)
final_eval = trainer.evaluate()

# Drop the frozen reference copy so only the single trained LoRA is saved at the folder root
trainer.model.set_adapter("default")
trainer.model.delete_adapter("reference")
trainer.model.save_pretrained(args.output_dir)
tok.save_pretrained(args.output_dir)

json.dump({"adapter": args.output_dir,
           "minutes": round((time.time() - start) / 60, 1),
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
           "trainable_params": n_trainable,
           "trainable_pct": round(100 * n_trainable / n_total, 3),
           "train_pairs": len(ds["train"]),
           "final_eval": final_eval},
          open(f"{args.output_dir}/run_info.json", "w"), indent=2)

if a.push:                           # private copy in the project's Hugging Face organization
    hub_id = f"{HUB_ORG}/{Path(args.output_dir).name}"
    trainer.model.push_to_hub(hub_id, private=True)
    print("uploaded:", hub_id)
