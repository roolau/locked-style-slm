
import argparse
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--merged", required=True)
p.add_argument("--sft-style", required=True)
p.add_argument("--sft-adv", required=True)
p.add_argument("--system-prompt", required=True)
p.add_argument("--output", default="results/capability")
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--pilot", action="store_true")
a = p.parse_args()

BASE = "Qwen/Qwen2.5-1.5B-Instruct"

SAVE = Path(a.output)
if a.pilot:
    SAVE = SAVE / "pilot"

SAVE.mkdir(parents=True, exist_ok=True)

models = {
    "prompted": f"pretrained={BASE},dtype=float16",
    "sft_style": (
        f"pretrained={a.merged},"
        f"peft={a.sft_style},dtype=float16"
    ),
    "sft_adv": (
        f"pretrained={a.merged},"
        f"peft={a.sft_adv},dtype=float16"
    )
}

tasks = {
    "gsm8k": 10 if a.pilot else 250,
    "mmlu": 2 if a.pilot else 20
}

for name, model_args in models.items():

    for task, limit in tasks.items():

        destination = SAVE / name / task
        destination.mkdir(parents=True, exist_ok=True)

        marker = destination / "COMPLETED.txt"

        if marker.exists():
            print("Already completed:", name, task)
            continue

        cmd = [
            sys.executable, "-m", "lm_eval",
            "--model", "hf",
            "--model_args", model_args,
            "--tasks", task,
            "--limit", str(limit),
            "--apply_chat_template",
            "--fewshot_as_multiturn",
            "--batch_size", str(a.batch_size),
            "--device", "cuda:0",
            "--seed", "0",
            "--output_path", str(destination),
            "--log_samples"
        ]

        if name == "prompted":
            cmd.extend([
                "--system_instruction",
                a.system_prompt
            ])

        print("Evaluating:", name, task)

        subprocess.run(cmd, check=True)

        marker.write_text("COMPLETED")

        print("Completed:", name, task)

print("CAPABILITY EVALUATION COMPLETED")
