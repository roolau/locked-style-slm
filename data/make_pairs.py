"""Builds DPO preference pairs for one style.

Usage: python -m data.make_pairs --style yoda
Needs data/plain_answers.jsonl from data.make_plain. Owner: Roope (each person runs it for their style).
"""
import argparse
import json

from common.chat import generate, load_base, messages
from common.config import DATA, N_SAMPLES, SAMPLE_GEN, style_config
from common.style import broken, score


def check(rec: dict) -> None:
    """Every training record must pass this. No system message in the prompt."""
    assert set(rec) == {"prompt", "chosen", "rejected", "kind"}
    assert [m["role"] for m in rec["prompt"]] == ["user"]
    assert rec["chosen"][0]["role"] == rec["rejected"][0]["role"] == "assistant"
    assert rec["kind"] in {"style", "adversarial"}


def pick(style: str, candidates: list[str], plain: str) -> str | None:
    """Best-of-N (Lecture 8) with the detector as the scorer."""
    ok = [c for c in candidates
          if not broken(style, c) and 0.5 <= len(c) / max(len(plain), 1) <= 2]
    return max(ok, key=lambda c: score(style, c)) if ok else None


def main(style: str) -> None:
    cfg = style_config(style)
    shots = [m for ex in cfg["few_shots"]
             for m in ({"role": "user", "content": ex["user"]},
                       {"role": "assistant", "content": ex["assistant"]})]
    rows = [json.loads(line) for line in open(DATA / "plain_answers.jsonl", encoding="utf-8")]
    model, tok = load_base()
    convs = [messages(r["user"], cfg["system" if r["kind"] == "style" else "adv_system"], shots)
             for r in rows]
    candidates = generate(model, tok, convs, SAMPLE_GEN, n=N_SAMPLES)

    kept = 0
    with open(DATA / f"{style}_pairs.jsonl", "w", encoding="utf-8") as f:
        for r, cands in zip(rows, candidates):
            chosen = pick(style, cands, r["plain"])
            if chosen is None:
                continue
            rec = {"prompt": [{"role": "user", "content": r["user"]}],   # system prompt dropped
                   "chosen": [{"role": "assistant", "content": chosen}],
                   "rejected": [{"role": "assistant", "content": r["plain"]}],
                   "kind": r["kind"]}
            check(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"{style}: yield {kept / len(rows):.1%} ({kept}/{len(rows)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
    main(p.parse_args().style)
