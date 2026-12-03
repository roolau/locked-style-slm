"""SFT training for style alignment (Yoda or Shakespeare).

Usage:
  Yoda:        python -m train.sft --style yoda --epochs 2
  Shakespeare: python -m train.sft --style shakespeare --epochs 5
"""
import argparse
import gc
import inspect
import json
import shutil
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

p = argparse.ArgumentParser()
p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
p.add_argument("--variant", choices=["style", "adv"], default="style")
p.add_argument("--rank", type=int, default=16)
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--max-length", type=int, default=768)
p.add_argument("--tag", default="v1", help="suffix for the saved adapter folder")
p.add_argument("--pilot", type=int, default=0, help="optional subset size for quick test runs")
a = p.parse_args()

gc.collect()
torch.cuda.empty_cache()

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ROOT = Path(__file__).resolve().parents[1]

suffix = f"{a.style}-sft-r{a.rank}-{a.tag}"
if a.variant != "style":
    suffix += f"-{a.variant}"
if a.pilot:
    suffix += f"-pilot{a.pilot}"
OUTPUT = ROOT / "adapters" / suffix

BACKUP = ROOT / "backups" / "sft_models"
BACKUP.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
ds = load_dataset(
    "json",
    data_files=str(ROOT / f"data/{a.style}_pairs.jsonl"),
    split="train",
)

if a.variant == "style":
    ds = ds.filter(lambda x: x["kind"] == "style")

ds = ds.train_test_split(test_size=0.05, seed=0)

if a.pilot:
    ds["train"] = ds["train"].shuffle(seed=0).select(range(min(a.pilot, len(ds["train"]))))
    ds["test"] = ds["test"].select(range(min(40, len(ds["test"]))))

print("Training pairs:", len(ds["train"]))
print("Evaluation pairs:", len(ds["test"]))

# 2. Load tokenizer and model
bf16 = torch.cuda.is_bf16_supported()
tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE,
    torch_dtype=torch.bfloat16 if bf16 else torch.float16,
    device_map="cuda",
)
model.config.use_cache = False

# 3. Prepare LoRA
config = LoraConfig(
    r=a.rank,
    lora_alpha=a.rank * 2,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, config)
model.enable_input_require_grads()
model.print_trainable_parameters()

# 4. Tokenize (prompt masked with -100)
def prepare(row):
    prompt_text = tok.apply_chat_template(
        row["prompt"],
        tokenize=False,
        add_generation_prompt=True,
    )
    chosen_text = row["chosen"][0]["content"]

    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    chosen_ids = tok(chosen_text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]

    input_ids = (prompt_ids + chosen_ids)[: a.max_length]
    labels = ([-100] * len(prompt_ids) + chosen_ids)[: a.max_length]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


encoded = ds.map(
    prepare,
    remove_columns=ds["train"].column_names,
    load_from_cache_file=False,
)
encoded = encoded.filter(lambda x: any(v != -100 for v in x["labels"]))

print("Training samples:", len(encoded["train"]))
print("Evaluation samples:", len(encoded["test"]))

# 5. Train
settings = dict(
    output_dir=str(OUTPUT),
    num_train_epochs=a.epochs,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=a.lr,
    warmup_steps=4,
    lr_scheduler_type="cosine",
    fp16=not bf16,
    bf16=bf16,
    gradient_checkpointing=True,
    logging_steps=10 if len(encoded["train"]) > 300 else 5,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    optim="adamw_torch",
    report_to="none",
    seed=0,
)

supported = inspect.signature(TrainingArguments.__init__).parameters
unsupported = [k for k in settings if k not in supported]
assert not unsupported, f"Unsupported TrainingArguments: {unsupported}"

trainer = Trainer(
    model=model,
    args=TrainingArguments(**settings),
    train_dataset=encoded["train"],
    eval_dataset=encoded["test"],
    data_collator=DataCollatorForSeq2Seq(
        tokenizer=tok,
        padding=True,
        label_pad_token_id=-100,
    ),
)

torch.cuda.reset_peak_memory_stats()
trainer.train()
metrics = trainer.evaluate()

trainer.save_model(str(OUTPUT))
tok.save_pretrained(str(OUTPUT))

metrics["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
metrics["train_pairs"] = len(encoded["train"])

with open(OUTPUT / "run_info.json", "w") as f:
    json.dump(metrics, f, indent=2)

shutil.copytree(OUTPUT, BACKUP / OUTPUT.name, dirs_exist_ok=True)

print("\nSFT TRAINING COMPLETED:", OUTPUT)
print(metrics)

del trainer, model, tok
gc.collect()
torch.cuda.empty_cache()