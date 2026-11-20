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

# Decoding
EVAL_GEN = dict(do_sample=False, max_new_tokens=256)                  # every evaluation
SAMPLE_GEN = dict(do_sample=True, temperature=0.8, top_p=0.95,       # chosen candidates
                  max_new_tokens=256)
N_SAMPLES = 4                                                        # best-of-N


def style_config(style: str) -> dict:
    """configs/<style>.yaml: system, adv_system, few_shots, threshold."""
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


def dpo_config(style: str, variant: str, rank: int, bf16: bool = True):
    # Lecture 8: DPO loss with beta; LoRA lr ~10x full fine-tuning; small batches
    from trl import DPOConfig
    return DPOConfig(
        output_dir=str(ADAPTERS / adapter_name(style, variant, rank)),
        beta=0.1, learning_rate=5e-6, num_train_epochs=2,
        per_device_train_batch_size=1, gradient_accumulation_steps=16,
        max_length=768, gradient_checkpointing=True,
        bf16=bf16, fp16=not bf16,                    # fp16 on a Colab T4
        eval_strategy="steps", eval_steps=50, logging_steps=10,
        save_strategy="no", report_to="none", seed=SEED)
