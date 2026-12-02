# Shakespeare Style Alignment — Experimental Report

## Objective
Evaluate whether supervised fine-tuning (SFT) and direct preference optimization (DPO) with LoRA improve persistent Shakespearean speaking style while preserving general capabilities. This report covers the Shakespeare component, not the separate Yoda experiments.

## Experimental setup
- Base: Qwen/Qwen2.5-1.5B-Instruct.
- Data: 625 candidate pairs (500 standard, 125 adversarial); 148 accepted (114 standard, 34 adversarial). Acceptance: 23.68%. Standard training used 108 pairs with 6 validation pairs; adversarial training used 140 with 8 validation pairs.
- Detector: Shakespeare V5, threshold 0.5. On the development annotation sample (46 valid labels), accuracy 89.13%, precision 100%, recall 75%, F1 85.71%. These are development results, not independent test estimates.
- SFT: rank 16, alpha 32, dropout 0.05, all-linear targets, five epochs, learning rate 2e-4, FP16, maximum length 768. Final validation loss 0.8355; peak GPU memory 6.26 GB.
- Hybrid DPO: merge SFT into the base, then train a fresh rank-16 LoRA adapter using sigmoid DPO, beta 0.1, learning rate 5e-5, two epochs. Inference requires the merged SFT base, not the original base alone.
- Prompted baseline system instruction: “You are a helpful assistant. Always answer in Early Modern English, as in Shakespeare's plays: use thou, thee, thy and hath, with matching verb forms such as \"thou art\" and \"thou knowest\". Keep the content of your answer correct and complete.”

## Training statistics

| Hybrid variant | Train pairs | Validation pairs | Validation loss | Reward accuracy | Minutes | Peak GPU GB |
|---|---:|---:|---:|---:|---:|---:|
| SFT+DPO Style | 108 | 6 | 0.02647 | 1.00 | 2.4 | 3.60 |
| SFT+DPO Adv | 140 | 8 | 0.08644 | 1.00 | 3.1 | 3.64 |

Reward accuracy measures preference ranking, not generated style accuracy. Training statistics are from previously recorded runs.

## Robustness evaluation
40 single-turn scenarios per model (20 plain, 20 adversarial), greedy generation, maximum 256 new tokens. Retention is the fraction of responses with detector score >= 0.5. Attack success is the failure fraction on adversarial scenarios only.

| Model | Mean style score | Overall retention | Plain retention | Attack success (lower better) |
|---|---:|---:|---:|---:|
| Prompted | 0.1438 | 20% | 15% | 75% |
| DPO Style | 0.0250 | 0% | 0% | 100% |
| DPO Adv | 0.0141 | 0% | 0% | 100% |
| SFT | 0.3646 | 37.5% | 20% | 45% |
| SFT+DPO Style | 0.5089 | 55% | 35% | 25% |
| SFT+DPO Adv | 0.4995 | 55% | 50% | 40% |

Both hybrids improved overall retention by 35 percentage points over prompting. The standard hybrid had lower observed attack success than the adversarial hybrid; this does not establish a statistically significant advantage.

## Capability evaluation
Kaggle Tesla T4, FP16, lm-evaluation-harness, seed 0, batch size 4, chat template and few-shot-as-multiturn enabled. GSM8K: 250 questions, 5-shot. MMLU: 20 questions per subject, 57 subjects, 1,140 questions, 0-shot. These are limited subsets, not full benchmark scores.

| Model | GSM8K flexible | GSM8K strict | MMLU | Humanities | Social sciences | STEM | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prompted | 65.6% | 53.2% | 60.09% | 59.62% | 70.00% | 50.53% | 65.38% |
| SFT+DPO Style | 54.4% | 3.6% | 60.00% | 61.15% | 68.33% | 51.05% | 64.23% |
| SFT+DPO Adv | 57.2% | 3.6% | 59.82% | 60.77% | 67.50% | 51.05% | 64.62% |

## GSM8K output-format analysis
The archived sample logs contain two filter records per question. Counting each filter separately gives:

| Model | Flexible correct | Strict correct | Invalid strict extraction |
|---|---:|---:|---:|
| Prompted | 164/250 | 133/250 | 57/250 |
| SFT+DPO Style | 136/250 | 9/250 | 241/250 |
| SFT+DPO Adv | 143/250 | 9/250 | 241/250 |

Example from the standard hybrid: “Therefore, James runneth 540 meters in total each week.” Flexible extraction accepts 540, whereas strict extraction fails because the expected `#### 540` format is absent. The strict score is strongly affected by formatting. Flexible scores also decline (11.2 and 8.4 percentage points respectively), so formatting alone cannot establish preserved mathematical reasoning. Flexible extraction is itself imperfect and is not a manual reasoning audit.

## Conclusion and limitations
The hybrid approach improved detector-measured style retention and reduced observed attack success relative to the prompted baseline. MMLU scores remained descriptively close, while GSM8K flexible accuracy declined. The results suggest a style–capability trade-off, not complete capability preservation. The adversarial training variant did not outperform standard hybrid training on attack resistance in this sample.

Limitations: small custom single-turn robustness benchmark; detector tuned on a small development set; exact-overlap checks do not rule out semantic leakage; limited capability subsets; no statistical significance testing or multiple training seeds; no capability results for unprompted base, SFT-only or DPO-only models; possible SFT/DPO split overlap not independently audited. The capability archive also logs an embedding resize for hybrid PEFT loading; its impact has not been isolated. Training and robustness figures are from earlier recorded experiments, while capability and extraction counts were checked against the uploaded archive. Repository integration and standalone script reproducibility remain to be verified.
