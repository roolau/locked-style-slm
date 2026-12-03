"""Create and score 50-sample human audit sheets for detector validation (TODO #7).

Export 50 stratified generations per style (10 each from base, prompted, sft, sft_style, sft_adv)
to results/<style>/audit_50.csv, then compute precision/recall/F1 & optimal threshold after
filling the `human_in_style` column (1/0 or true/false).

Usage:
  python -m eval.detector_audit export
  python -m eval.detector_audit score results/yoda/audit_50.csv results/shakespeare/audit_50.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from common.config import RESULTS, SEED, style_config


def export_audit(style: str, src_folder: str, n_per_model: int = 10) -> Path:
    src = RESULTS / style / src_folder / "all_responses.csv"
    df = pd.read_csv(src)
    parts = []
    for m in ["base", "prompted", "sft", "sft_style", "sft_adv"]:
        sub = df[df["model"] == m]
        if len(sub):
            parts.append(sub.sample(n=min(n_per_model, len(sub)), random_state=SEED))
    out_df = pd.concat(parts, ignore_index=True)

    if style == "shakespeare":
        from styles.shakespeare_v5 import score_v5
        from styles.shakespeare_v6 import score_v6

        out_df["v5_score"] = [round(float(score_v5(r)), 3) for r in out_df["response"]]
        out_df["detector_score"] = [round(float(score_v6(r)), 3) for r in out_df["response"]]
        th = 0.5
    else:
        out_df["detector_score"] = out_df["style_score"].round(3)
        th = style_config(style)["threshold"]

    out_df["detector_pass"] = out_df["detector_score"] >= th
    out_df["human_in_style"] = ""

    cols = ["model", "category", "id", "detector_score", "detector_pass"]
    if "v5_score" in out_df.columns:
        cols.append("v5_score")
    if "base_ppl" in out_df.columns:
        out_df["base_ppl"] = out_df["base_ppl"].round(2)
        cols.append("base_ppl")
    cols += ["human_in_style", "prompt", "response"]

    out_path = RESULTS / style / "audit_50.csv"
    out_df[cols].to_csv(out_path, index=False)
    print(f"Exported {len(out_df)} rows -> {out_path}")
    return out_path


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "y"}:
        return True
    if s in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Unrecognized human_in_style value: {val!r}")


def score_audit(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    df = df[df["human_in_style"].notna() & (df["human_in_style"].astype(str).str.strip() != "")]
    if df.empty:
        print(f"{csv_path}: no rows labelled yet (fill human_in_style with 1/0).")
        return

    y_true = [_parse_bool(v) for v in df["human_in_style"]]
    scores = df["detector_score"].astype(float).tolist()
    preds = df["detector_pass"].astype(bool).tolist()

    def metrics(p_list):
        tp = sum(p and y for p, y in zip(p_list, y_true))
        fp = sum(p and not y for p, y in zip(p_list, y_true))
        fn = sum(y and not p for p, y in zip(p_list, y_true))
        tn = sum(not p and not y for p, y in zip(p_list, y_true))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        acc = (tp + tn) / len(y_true)
        return prec, rec, f1, acc, tp, fp, fn, tn

    prec, rec, f1, acc, tp, fp, fn, tn = metrics(preds)
    print(f"\n=== {csv_path} (n={len(y_true)}, pos={sum(y_true)}) ===")
    print(f"Current threshold: acc={acc:.1%} prec={prec:.1%} rec={rec:.1%} F1={f1:.3f} (TP={tp} FP={fp} FN={fn} TN={tn})")

    best = (-1.0, 0.5, 0.0, 0.0)
    for th in [i / 20 for i in range(1, 20)]:
        p2 = [s >= th for s in scores]
        pr, rc, f, _a, *_ = metrics(p2)
        if f > best[0]:
            best = (f, th, pr, rc)
    print(f"Best F1 threshold: {best[1]:.2f} -> F1={best[0]:.3f} (prec={best[2]:.1%}, rec={best[3]:.1%})")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export")
    sc = sub.add_parser("score")
    sc.add_argument("csvs", nargs="+")
    a = p.parse_args()

    if a.cmd == "export":
        export_audit("yoda", "eval40")
        export_audit("shakespeare", "eval40-v2")
    else:
        for c in a.csvs:
            score_audit(Path(c))


if __name__ == "__main__":
    main()
