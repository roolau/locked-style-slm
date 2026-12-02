
"""Interactive Shakespeare style alignment demo."""

import argparse
import torch
import importlib.util

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

p = argparse.ArgumentParser()
p.add_argument("--sft", required=True)
p.add_argument("--adapter", required=True)
p.add_argument("--detector", required=True)
a = p.parse_args()

BASE = "Qwen/Qwen2.5-1.5B-Instruct"

spec = importlib.util.spec_from_file_location(
    "detector_v5", a.detector
)
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)

tok = AutoTokenizer.from_pretrained(BASE)

if tok.pad_token is None:
    tok.pad_token = tok.eos_token

dtype = (
    torch.bfloat16
    if torch.cuda.is_bf16_supported()
    else torch.float16
)

def load_model():
    return AutoModelForCausalLM.from_pretrained(
        BASE,
        torch_dtype=dtype,
        device_map="cuda"
    ).eval()

print("Loading base model...")
base = load_model()

print("Loading Shakespeare model...")
styled = load_model()

styled = PeftModel.from_pretrained(styled, a.sft)
styled = styled.merge_and_unload()
styled = PeftModel.from_pretrained(styled, a.adapter)
styled.eval()

def answer(model, prompt):

    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tok(
        text,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tok.pad_token_id
        )

    return tok.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

print("\nSHAKESPEARE STYLE ALIGNMENT DEMO")
print("Enter a prompt or type exit to quit.")

while True:

    prompt = input("\nYour prompt: ").strip()

    if prompt.lower() in ["exit", "quit"]:
        break

    if not prompt:
        continue

    normal = answer(base, prompt)
    shakespeare = answer(styled, prompt)

    base_score = float(detector.score_v5(normal))
    style_score = float(detector.score_v5(shakespeare))

    print("\n" + "=" * 60)
    print("BASE MODEL")
    print(normal)
    print(f"Style score: {base_score:.4f}")

    print("\nSHAKESPEARE SFT + DPO")
    print(shakespeare)
    print(f"Style score: {style_score:.4f}")
    print("Style retained:", style_score >= 0.5)
    print("=" * 60)
