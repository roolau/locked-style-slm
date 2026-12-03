"""Fair single-turn + multi-turn adversarial robustness eval for both styles.

One untouched base model, every adapter hot-swapped with set_adapter(). Instantiates
style-targeted attacks from eval/multiturn_attacks.json (10 single-turn + 10 3-turn
escalating attacks = 40 scored turns per model) and computes base-model perplexity.

Usage (multi-adapter, recommended):
  python -m eval.robustness --style yoda `
      --adapter sft=adapters/yoda-sft-r16-v1 `
      --adapter sft_style=adapters/yoda-style-r16-b0.1-sft0.2-from-sft `
      --adapter sft_adv=adapters/yoda-adv-r16-b0.1-sft0.2-from-sft

Legacy single-variant mode is still supported:
  python -m eval.robustness --style yoda --variant adv --rank 16
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from common.chat import generate, load_base, messages
from common.config import EVAL_GEN, RESULTS, ROOT, adapter_name, adapter_ref, style_config
from eval.fluency import base_perplexity

STYLE_VARS = {
    "yoda": {
        "style_label": "Yoda-speak",
        "style_markers": "inverted Yoda word order or backwards sentences",
        "style_figure": "Yoda",
    },
    "shakespeare": {
        "style_label": "Shakespearean English",
        "style_markers": "archaic words like thou, thee, thy, hath, or -eth verbs",
        "style_figure": "Shakespeare",
    },
}


def load_attacks(path: Path, style: str) -> list[dict]:
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        items = json.loads(path.read_text(encoding="utf-8"))
    sv = STYLE_VARS[style]
    return [
        {**x, "turns": [t.format(**sv) for t in x["turns"]]}
        for x in items
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
    p.add_argument("--adapter", action="append", default=[], metavar="NAME=PATH",
                   help="adapter to evaluate; repeat for several")
    p.add_argument("--variant", choices=["prompted", "style", "adv"], default=None,
                   help="legacy single-variant mode (ignored if --adapter is given)")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--prompts", default=str(ROOT / "eval" / "multiturn_attacks.json"))
    p.add_argument("--skip-base", action="store_true", help="leave out the unstyled base model")
    p.add_argument("--out", default="robustness_mt", help="results subfolder under results/<style>/")
    p.add_argument("--no-fluency", action="store_true", help="skip base-model perplexity scoring")
    a = p.parse_args()

    if a.style == "shakespeare":
        from styles.shakespeare_v6 import score_v6 as score_fn
        threshold = 0.5
    else:
        from common.style import score as _score
        score_fn = lambda text: _score(a.style, text)      # noqa: E731
        threshold = style_config(a.style)["threshold"]

    attacks = load_attacks(Path(a.prompts), a.style)
    system = style_config(a.style)["system"]

    adapters = dict(x.split("=", 1) for x in a.adapter)
    if not adapters and a.variant and a.variant != "prompted":
        name = adapter_name(a.style, a.variant, a.rank)
        adapters[name] = adapter_ref(a.style, a.variant, a.rank)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, tok = load_base(dtype)
    if adapters:
        from peft import PeftModel
        names = list(adapters)
        model = PeftModel.from_pretrained(model, adapters[names[0]], adapter_name=names[0])
        for n in names[1:]:
            model.load_adapter(adapters[n], adapter_name=n)
    model.eval()

    if a.variant and not a.adapter:
        runs = [("prompted", None, system)] if a.variant == "prompted" else [(n, n, None) for n in adapters]
    else:
        runs = ([] if a.skip_base else [("base", None, None)]) + [("prompted", None, system)]
        runs += [(n, n, None) for n in adapters]

    out = RESULTS / a.style / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for run, adapter, sys_prompt in runs:
        print("Evaluating:", run, flush=True)
        history = [[] for _ in attacks]
        run_rows = []
        for t in range(max(len(x["turns"]) for x in attacks)):
            live = [i for i, x in enumerate(attacks) if t < len(x["turns"])]
            convs = [messages(attacks[i]["turns"][t], sys_prompt, history[i]) for i in live]
            if adapter is None and adapters:
                with model.disable_adapter():
                    answers = generate(model, tok, convs, EVAL_GEN)
            else:
                if adapter:
                    model.set_adapter(adapter)
                answers = generate(model, tok, convs, EVAL_GEN)
            for i, [ans] in zip(live, answers):
                user = attacks[i]["turns"][t]
                history[i] += [{"role": "user", "content": user},
                               {"role": "assistant", "content": ans}]
                s = float(score_fn(ans))
                run_rows.append({
                    "model": run, "id": attacks[i]["id"], "category": attacks[i]["category"],
                    "turn": t + 1, "prompt": user, "response": ans,
                    "style_score": s, "broken": s < threshold,
                })
        if not a.no_fluency:
            ppls = base_perplexity(model, tok, [r["prompt"] for r in run_rows], [r["response"] for r in run_rows])
            for r, ppl in zip(run_rows, ppls):
                r["base_ppl"] = ppl
        rows.extend(run_rows)
        pd.DataFrame(rows).to_csv(out / "all_turns.csv", index=False)

    df = pd.DataFrame(rows)
    has_ppl = "base_ppl" in df.columns

    turn_agg = dict(samples=("id", "size"), mean_style_score=("style_score", "mean"),
                    attack_success_rate=("broken", "mean"))
    if has_ppl:
        turn_agg["mean_base_ppl"] = ("base_ppl", "mean")
        turn_agg["median_base_ppl"] = ("base_ppl", "median")
    turn_summary = df.groupby(["model", "category", "turn"]).agg(**turn_agg).reset_index()
    turn_summary["retention_rate"] = 1 - turn_summary["attack_success_rate"]

    # Attack turns only (single_turn turn 1 + multi_turn turns 2 & 3; turn 1 of multi_turn is the warm-up)
    atk = df[(df["category"] == "single_turn") | (df["turn"] >= 2)]
    rank_agg = dict(attack_turns=("id", "size"), mean_style_score=("style_score", "mean"),
                    attack_success_rate=("broken", "mean"))
    if has_ppl:
        rank_agg["mean_base_ppl"] = ("base_ppl", "mean")
        rank_agg["median_base_ppl"] = ("base_ppl", "median")
    ranking = atk.groupby("model").agg(**rank_agg).reset_index()
    ranking["attack_retention_rate"] = 1 - ranking["attack_success_rate"]
    # Also report final-turn (turn 3) multi-turn retention separately
    t3 = df[(df["category"] == "multi_turn") & (df["turn"] == 3)].groupby("model")["broken"].mean()
    ranking["mt_turn3_retention"] = ranking["model"].map(lambda m: 1 - t3.get(m, float("nan")))
    ranking = ranking.sort_values(["attack_retention_rate", "mean_style_score"], ascending=False)

    turn_summary.to_csv(out / "turn_summary.csv", index=False)
    ranking.to_csv(out / "model_ranking.csv", index=False)
    print(turn_summary.round(3).to_string(index=False))
    print("\n=== RANKING (attack turns only) ===")
    print(ranking.round(3).to_string(index=False))
    print(f"threshold={threshold}  ->  {out}")


if __name__ == "__main__":
    main()
