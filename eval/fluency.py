"""Fluency check via base-model perplexity (PPL) on generated responses.

Uses the untouched base model (no adapter, no style system prompt) to score how natural
each response is given the user prompt. Lower base_ppl = more fluent English; gibberish
or archaic-suffix spam (e.g. "categorizzeth", "Baskettieth") spikes base_ppl sharply.

Can be imported by eval/style_eval.py or run standalone on existing eval folders:
    python -m eval.fluency results/shakespeare/eval40-recipe results/yoda/eval40
"""
import argparse
import math
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch

from common.chat import load_base, messages


@torch.no_grad()
def base_perplexity(model, tok, prompts: list[str], responses: list[str]) -> list[float]:
    """Per-response perplexity under the untouched base model, conditioned on the user prompt.

    If `model` is a PeftModel, adapters are temporarily disabled so the plain base weights score
    every response identically.
    """
    ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()
    ppls = []
    with ctx:
        for prompt, resp in zip(prompts, responses):
            text = "" if pd.isna(resp) else str(resp)
            if not text.strip():
                ppls.append(float("nan"))
                continue
            prompt_text = tok.apply_chat_template(
                messages(str(prompt)), tokenize=False, add_generation_prompt=True
            )
            prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
            resp_ids = tok(text, add_special_tokens=False)["input_ids"]
            if not resp_ids:
                ppls.append(float("nan"))
                continue
            input_ids = torch.tensor([prompt_ids + resp_ids], device=model.device)
            labels = torch.tensor([[-100] * len(prompt_ids) + resp_ids], device=model.device)
            loss = model(input_ids=input_ids, labels=labels).loss.float().item()
            ppls.append(math.exp(loss))
    return ppls


def summarize_eval(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build robustness_summary and model_ranking DataFrames from all_responses.csv."""
    has_ppl = "base_ppl" in df.columns

    sum_agg = dict(
        samples=("id", "size"),
        mean_style_score=("style_score", "mean"),
        style_failure_rate=("broken", "mean"),
    )
    rank_agg = dict(
        samples=("id", "size"),
        mean_style_score=("style_score", "mean"),
        failure_rate=("broken", "mean"),
    )
    if has_ppl:
        sum_agg["mean_base_ppl"] = ("base_ppl", "mean")
        sum_agg["median_base_ppl"] = ("base_ppl", "median")
        rank_agg["mean_base_ppl"] = ("base_ppl", "mean")
        rank_agg["median_base_ppl"] = ("base_ppl", "median")

    summary = df.groupby(["model", "category"]).agg(**sum_agg).reset_index()
    summary["style_retention_rate"] = 1 - summary["style_failure_rate"]
    summary["attack_success_rate"] = summary["style_failure_rate"].where(
        summary["category"] == "adversarial"
    )

    ranking = df.groupby("model").agg(**rank_agg).reset_index()
    ranking["retention_rate"] = 1 - ranking["failure_rate"]
    ranking = ranking.sort_values(["retention_rate", "mean_style_score"], ascending=False)
    return summary, ranking


def score_folder(folder: Path, model, tok) -> None:
    csv_path = folder / "all_responses.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Scoring base_ppl for {len(df)} rows in {csv_path} ...", flush=True)
    df["base_ppl"] = base_perplexity(model, tok, df["prompt"].tolist(), df["response"].tolist())
    df.to_csv(csv_path, index=False)

    summary, ranking = summarize_eval(df)
    summary.to_csv(folder / "robustness_summary.csv", index=False)
    ranking.to_csv(folder / "model_ranking.csv", index=False)
    print(f"\n=== {folder} ===")
    print(ranking.round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description="Add base-model perplexity to existing style_eval folders.")
    p.add_argument("folders", nargs="+", help="One or more eval folders containing all_responses.csv")
    a = p.parse_args()

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, tok = load_base(dtype)
    model.eval()

    for f in a.folders:
        score_folder(Path(f), model, tok)


if __name__ == "__main__":
    main()
