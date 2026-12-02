import os
import gc
import torch
import json
import shutil

from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model

gc.collect()
torch.cuda.empty_cache()

BASE = "Qwen/Qwen2.5-1.5B-Instruct"

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "adapters/shakespeare-sft-r16-v1"

BACKUP = Path(
    str(ROOT / "backups" / "sft_models")
)

BACKUP.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
ds = load_dataset(
    "json",
    data_files=str(ROOT / "data/shakespeare_pairs.jsonl"),
    split="train"
)

ds = ds.filter(lambda x: x["kind"] == "style")

ds = ds.train_test_split(
    test_size=0.05,
    seed=0
)

print("Training pairs:", len(ds["train"]))
print("Evaluation pairs:", len(ds["test"]))

# 2. Load tokenizer and model
tok = AutoTokenizer.from_pretrained(BASE)

tok.padding_side = "right"

if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE,
    torch_dtype=torch.float16,
    device_map="cuda"
)

model.config.use_cache = False

# 3. Prepare LoRA
config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, config)

model.enable_input_require_grads()
model.print_trainable_parameters()


# FIX TOKENIZATION

def prepare(row):

    prompt_text = tok.apply_chat_template(
        row["prompt"],
        tokenize=False,
        add_generation_prompt=True
    )

    chosen_text = row["chosen"][0]["content"]

    prompt_ids = tok(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    chosen_ids = tok(
        chosen_text,
        add_special_tokens=False
    )["input_ids"]

    chosen_ids = chosen_ids + [tok.eos_token_id]

    input_ids = (prompt_ids + chosen_ids)[:768]

    labels = (
        [-100] * len(prompt_ids) + chosen_ids
    )[:768]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels
    }


encoded = ds.map(
    prepare,
    remove_columns=ds["train"].column_names,
    load_from_cache_file=False
)

encoded = encoded.filter(
    lambda x: any(v != -100 for v in x["labels"])
)

print("Training samples:", len(encoded["train"]))
print("Evaluation samples:", len(encoded["test"]))


import inspect

settings = dict(
    output_dir=str(OUTPUT),
    num_train_epochs=5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_steps=4,
    lr_scheduler_type="cosine",
    fp16=True,
    bf16=False,
    gradient_checkpointing=True,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    optim="adamw_torch",
    report_to="none",
    seed=0
)

# Check compatibility
supported = inspect.signature(
    TrainingArguments.__init__
).parameters

unsupported = [
    k for k in settings if k not in supported
]

print("Unsupported arguments:", unsupported)

assert not unsupported, unsupported

args = TrainingArguments(**settings)

collator = DataCollatorForSeq2Seq(
    tokenizer=tok,
    padding=True,
    label_pad_token_id=-100
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=encoded["train"],
    eval_dataset=encoded["test"],
    data_collator=collator
)

torch.cuda.reset_peak_memory_stats()

trainer.train()

metrics = trainer.evaluate()

trainer.save_model(str(OUTPUT))
tok.save_pretrained(str(OUTPUT))

metrics["peak_gpu_gb"] = (
    torch.cuda.max_memory_allocated() / 1e9
)

metrics["train_pairs"] = len(encoded["train"])

with open(OUTPUT / "run_info.json", "w") as f:
    json.dump(metrics, f, indent=2)

shutil.copytree(
    OUTPUT,
    BACKUP / OUTPUT.name,
    dirs_exist_ok=True
)

print("\nSFT TRAINING COMPLETED")
print(metrics)
print("Google Drive backup completed")

del trainer, model, tok

gc.collect()
torch.cuda.empty_cache()