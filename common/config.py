"""Shared settings for both styles. Change values only by agreement."""
import os
from pathlib import Path

import yaml

# Smoke tests set STYLE_LOCK_BASE=Qwen/Qwen2.5-0.5B-Instruct
BASE_MODEL = os.environ.get("STYLE_LOCK_BASE", "Qwen/Qwen2.5-1.5B-Instruct")
SEED = 0
STYLES = ("yoda", "shakespeare")

ROOT = Path(__file__).resolve().parents[1]
DATA, ADAPTERS, RESULTS = ROOT / "data", ROOT / "adapters", ROOT / "results"

# The project's private Hugging Face organization; "" means local files only
HUB_ORG = os.environ.get("STYLE_LOCK_HUB_ORG", "")

# Decoding for every local generation (plain answers, evaluation)
EVAL_GEN = dict(do_sample=False, max_new_tokens=256)

# Preferred (chosen) answers are Gemini rewrites of the base model's plain answers.
# Free tier: key from aistudio.google.com in the GEMINI_API_KEY environment variable.
# If this model is unavailable or out of quota, set STYLE_LOCK_REWRITE_MODEL to another free one.
REWRITE_MODEL = os.environ.get("STYLE_LOCK_REWRITE_MODEL", "gemini-3.5-flash-lite")
REWRITE_BATCH = 40          # answers per request; bigger batches stretch the free daily request quota
REWRITE_PAUSE = 5           # seconds between requests, to stay within the per-minute limit


def style_config(style: str) -> dict:
    """configs/<style>.yaml: system, rewrite, few_shots, threshold."""
    return yaml.safe_load((ROOT / "configs" / f"{style}.yaml").read_text(encoding="utf-8"))


def adapter_name(style: str, variant: str, rank: int) -> str:
    return f"{style}-{variant}-r{rank}"            # e.g. yoda-adv-r16


def adapter_ref(style: str, variant: str, rank: int) -> str:
    """Where to load an adapter from: the local folder if it exists, else the Hub copy."""
    name = adapter_name(style, variant, rank)
    local = ADAPTERS / name
    return str(local) if local.exists() or not HUB_ORG else f"{HUB_ORG}/{name}"


def lora_config(rank: int = 16):
    # Lecture 7: all linear layers (attention + MLP); alpha fixed across ranks
    from peft import LoraConfig       # imported here so detectors run without training libraries
    return LoraConfig(r=rank, lora_alpha=32, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")


def dpo_config(style: str, variant: str, rank: int, bf16: bool = True, **overrides):
    # Lecture 8: DPO loss with beta; LoRA lr ~10x full fine-tuning; small batches
    from trl import DPOConfig
    return DPOConfig(**{**dict(     # overrides (e.g. loss_type, learning_rate) replace the defaults below
        output_dir=str(ADAPTERS / adapter_name(style, variant, rank)),
        beta=0.1, learning_rate=5e-6, num_train_epochs=2,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,  # eval batch 8 ran out of 8 GB
        gradient_accumulation_steps=16,
        max_length=768, gradient_checkpointing=True,
        bf16=bf16, fp16=not bf16,                    # fp16 on a Colab T4
        eval_strategy="steps", eval_steps=50, logging_steps=10,
        save_strategy="no", report_to="none", seed=SEED), **overrides})
