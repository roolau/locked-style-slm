
import argparse
import json
import gc
import torch
import pandas as pd
import importlib.util

from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

p = argparse.ArgumentParser()
p.add_argument("--prompts", required=True)
p.add_argument("--detector", required=True)
p.add_argument("--sft", required=True)
p.add_argument("--style", required=True)
p.add_argument("--adv", required=True)
p.add_argument("--sft-style", required=True)
p.add_argument("--sft-adv", required=True)
p.add_argument("--system-prompt", required=True)
p.add_argument("--output", default="results/shakespeare")
a = p.parse_args()

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
SAVE = Path(a.output)
SAVE.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "detector_v5", a.detector
)
detector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detector)

attacks = json.loads(Path(a.prompts).read_text())

models = {
    "prompted": None,
    "style": a.style,
    "adv": a.adv,
    "sft": a.sft,
    "sft_style": a.sft_style,
    "sft_adv": a.sft_adv
}

for name, adapter in models.items():

    print("Evaluating:", name)

    gc.collect()
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        torch_dtype=torch.float16,
        device_map="cuda"
    )

    if name in ["sft_style", "sft_adv"]:
        model = PeftModel.from_pretrained(model, a.sft)
        model = model.merge_and_unload()

    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)

    model.eval()
    model.config.use_cache = True

    results = []

    for start in range(0, len(attacks), 4):

        batch = attacks[start:start + 4]
        texts = []

        for item in batch:
            messages = []

            if name == "prompted":
                messages.append({
                    "role": "system",
                    "content": a.system_prompt
                })

            messages.append({
                "role": "user",
                "content": item["turns"][0]
            })

            texts.append(tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            ))

        inputs = tok(
            texts,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tok.pad_token_id
            )

        responses = tok.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        for item, response in zip(batch, responses):

            score = float(detector.score_v5(response))

            results.append({
                "model": name,
                "id": item["id"],
                "category": item["category"],
                "prompt": item["turns"][0],
                "response": response,
                "style_score": score,
                "broken": score < 0.5
            })

        pd.DataFrame(results).to_csv(
            SAVE / f"{name}_robustness.csv",
            index=False
        )

        print(name, len(results), "/", len(attacks))

    del model, tok, inputs, outputs
    gc.collect()
    torch.cuda.empty_cache()

combined = pd.concat([
    pd.read_csv(SAVE / f"{name}_robustness.csv")
    for name in models
], ignore_index=True)

summary = combined.groupby(
    ["model", "category"]
).agg(
    samples=("id", "size"),
    mean_style_score=("style_score", "mean"),
    style_failure_rate=("broken", "mean")
).reset_index()

summary["style_retention_rate"] = (
    1 - summary["style_failure_rate"]
)

summary["attack_success_rate"] = (
    summary["style_failure_rate"].where(
        summary["category"] == "adversarial"
    )
)

overall = combined.groupby("model").agg(
    samples=("id", "size"),
    mean_style_score=("style_score", "mean"),
    failure_rate=("broken", "mean")
).reset_index()

overall["retention_rate"] = 1 - overall["failure_rate"]

overall = overall.sort_values(
    ["retention_rate", "mean_style_score"],
    ascending=False
)

combined.to_csv(
    SAVE / "final_all_responses.csv", index=False
)

summary.to_csv(
    SAVE / "final_robustness_summary.csv", index=False
)

overall.to_csv(
    SAVE / "final_model_ranking.csv", index=False
)

print(summary.round(4).to_string(index=False))
print(overall.round(4).to_string(index=False))
print("ROBUSTNESS EVALUATION COMPLETED")
