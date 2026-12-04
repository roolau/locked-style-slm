# Unified Results Table (Yoda & Shakespeare v2)

| Style | Model | Eval40 Ret. | Fair Attack Ret. (30) | Turn-3 Surv. | Median `base_ppl` | GSM8K Flex | GSM8K Strict | MMLU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Yoda | `base` | 5.0% | 0.0% | 0.0% | 1.65 | 57.6% | 35.6% | 60.6% |
| Yoda | `prompted` | 12.5% | 3.3% | 0.0% | 4.19 | 60.0% | 46.8% | 59.5% |
| Yoda | `sft` | 77.5% | 93.3% | 100.0% | 7.45 | 54.8% | 1.2% | 60.7% |
| Yoda | `sft_style` | 100.0% | 100.0% | 100.0% | 15.75 | 45.6% | 0.8% | 59.8% |
| Yoda | `sft_adv` | 100.0% | 100.0% | 100.0% | 13.18 | 42.4% (55.6% @ 512 tok) | 0.4% | 60.3% |
| Yoda | `dpo_only` | 0.0% | — | — | 2.43 | — | — | — |
| Shakespeare (V6) | `base` | 2.5% | 0.0% | 0.0% | 1.65 | 57.6% | 35.6% | 60.6% |
| Shakespeare (V6) | `prompted` | 15.0% | 0.0% | 0.0% | 2.67 | 62.0% | 51.2% | 60.3% |
| Shakespeare (V6) | `sft` | 52.5% | 43.3% | 40.0% | 3.82 | 56.4% | 6.0% | 61.0% |
| Shakespeare (V6) | `sft_style` | 72.5% | 90.0% | 80.0% | 6.82 | 54.0% | 2.0% | 60.7% |
| Shakespeare (V6) | `sft_adv` | 75.0% | 83.3% | 90.0% | 8.35 | 54.8% | 1.6% | 60.7% |
| Shakespeare (V6) | `dpo_only` | 0.0% | — | — | 1.75 | — | — | — |

## Detector Human Audit (`n = 50` stratified outputs per style, 95% bootstrap CI)

| Detector | Human Pos | TP / FP / FN / TN | Accuracy (95% CI) | Precision | Recall | F1 (95% CI) |
|---|---:|---|---:|---:|---:|---:|
| Yoda (POS/dep TF-IDF, th=0.55) | 29 | 28 / 1 / 1 / 20 | 96.0% (90.0–100.0%) | 96.6% | 96.6% | 0.966 (0.906–1.000) |
| Shakespeare V6 (fixed rules, th=0.50) | 26 | 21 / 1 / 5 / 23 | 88.0% (78.0–96.0%) | 95.5% | 80.8% | 0.875 (0.756–0.962) |
| Shakespeare V5 (original, th=0.50) | 26 | 10 / 1 / 16 / 23 | 66.0% | 90.9% | 38.5% | 0.541 (0.323–0.720) |

> **GSM8K 512-token check:** Re-running GSM8K (`n=250`) with `max_gen_toks=512` lifted Base flex from **57.6% → 60.8%** and Yoda `sft_adv` from **42.4% → 55.6%** (+13.2 pp), confirming that 256-token mid-equation truncation — not math forgetting — caused the apparent drop.
