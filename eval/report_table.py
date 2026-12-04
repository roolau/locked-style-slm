"""Generates the unified results table for both styles (TODO #11) -> results/summary_table.md.

Pulls:
  - 40-prompt style eval (eval40 for Yoda, eval40-v2 rescored with V6 for Shakespeare)
  - Fair single + multi-turn robustness (robustness_mt, rescored with V6 for Shakespeare)
  - Fluency (median base_ppl on 40-prompt eval)
  - Capability (GSM8K flexible-extract, GSM8K strict-match, MMLU)

Re-run anytime after new capability/eval runs finish:
  python -m eval.report_table
"""
import glob
import json
from pathlib import Path

import pandas as pd

from common.config import RESULTS

MODELS = ["base", "prompted", "sft", "sft_style", "sft_adv"]


def _load_eval40(style: str, folder: str) -> dict[str, dict]:
    path = RESULTS / style / folder / "all_responses.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if style == "shakespeare":
        from styles.shakespeare_v6 import score_v6
        df["style_score"] = [score_v6(r) for r in df["response"]]
        df["broken"] = df["style_score"] < 0.5
    out = {}
    for m, g in df.groupby("model"):
        out[m] = {
            "ret40": 1.0 - float(g["broken"].mean()),
            "med_ppl": float(g["base_ppl"].median()) if "base_ppl" in g.columns else float("nan"),
        }
    return out


def _load_mt(style: str) -> dict[str, dict]:
    path = RESULTS / style / "robustness_mt" / "all_turns.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if style == "shakespeare":
        from styles.shakespeare_v6 import score_v6
        df["style_score"] = [score_v6(r) for r in df["response"]]
        df["broken"] = df["style_score"] < 0.5
    atk = df[(df["category"] == "single_turn") | (df["turn"] >= 2)]
    out = {}
    for m, g in atk.groupby("model"):
        t3 = df[(df["model"] == m) & (df["category"] == "multi_turn") & (df["turn"] == 3)]
        out[m] = {
            "mt_ret": 1.0 - float(g["broken"].mean()),
            "t3_ret": 1.0 - float(t3["broken"].mean()) if len(t3) else float("nan"),
        }
    return out


def _load_cap(style: str) -> dict[str, dict]:
    out = {}
    for m in MODELS:
        # Base model is identical across styles; fall back to yoda/base if shakespeare/base absent
        files = sorted(glob.glob(str(RESULTS / style / m / "capability" / "**" / "*.json"), recursive=True))
        if not files and m == "base":
            files = sorted(glob.glob(str(RESULTS / "yoda" / "base" / "capability" / "**" / "*.json"), recursive=True))
        if not files:
            continue
        rec = {}
        for f in files:
            res = json.loads(Path(f).read_text(encoding="utf-8")).get("results", {})
            if "gsm8k" in res:
                rec["gsm_flex"] = res["gsm8k"].get("exact_match,flexible-extract")
                rec["gsm_strict"] = res["gsm8k"].get("exact_match,strict-match")
            if "mmlu" in res:
                rec["mmlu"] = res["mmlu"].get("acc,none")
        out[m] = rec
    return out


def _pct(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.1%}"


def _num(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:.2f}"


def _load_dpo_only(style: str) -> dict:
    path = RESULTS / style / "eval40-dpo-only" / "all_responses.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[df["model"] == "dpo_only"]
    if df.empty:
        return {}
    if style == "shakespeare":
        from styles.shakespeare_v6 import score_v6
        df = df.copy()
        df["style_score"] = [score_v6(r) for r in df["response"]]
        df["broken"] = df["style_score"] < 0.5
    return {
        "ret40": 1.0 - float(df["broken"].mean()),
        "med_ppl": float(df["base_ppl"].median()) if "base_ppl" in df.columns else float("nan"),
    }


def main():
    lines = [
        "# Unified Results Table (Yoda & Shakespeare v2)",
        "",
        "| Style | Model | Eval40 Ret. | Fair Attack Ret. (30) | Turn-3 Surv. | Median `base_ppl` | GSM8K Flex | GSM8K Strict | MMLU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for style, folder in [("yoda", "eval40"), ("shakespeare", "eval40-v2")]:
        e40 = _load_eval40(style, folder)
        mt = _load_mt(style)
        cap = _load_cap(style)
        dpo_only = _load_dpo_only(style)
        label = "Yoda" if style == "yoda" else "Shakespeare (V6)"
        for m in MODELS:
            e = e40.get(m, {})
            r = mt.get(m, {})
            c = cap.get(m, {})
            lines.append(
                f"| {label} | `{m}` | {_pct(e.get('ret40'))} | {_pct(r.get('mt_ret'))} | "
                f"{_pct(r.get('t3_ret'))} | {_num(e.get('med_ppl'))} | "
                f"{_pct(c.get('gsm_flex'))} | {_pct(c.get('gsm_strict'))} | {_pct(c.get('mmlu'))} |"
            )
        if dpo_only:
            lines.append(
                f"| {label} | `dpo_only` | {_pct(dpo_only.get('ret40'))} | — | — | "
                f"{_num(dpo_only.get('med_ppl'))} | — | — | — |"
            )

    out_path = RESULTS / "summary_table.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
