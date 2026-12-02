# Shakespeare Style Alignment — Experimental Report

## 1. Objective

Align Qwen2.5-1.5B-Instruct to Shakespearean speaking
style using parameter-efficient fine-tuning and preference
optimization while preserving general model capabilities.

## 2. Dataset

- Generated candidate preference pairs: 625
- Accepted preference pairs: 148
- Standard pairs: 114
- Adversarial pairs: 34
- Rejected candidates: 477
- Acceptance rate: 23.68%
- Standard training/evaluation split: 108/6
- Combined training/evaluation split: 140/8
- Random seed: 0

## 3. Style Detector

A custom Shakespeare V5 rule-based style detector
was developed to identify Shakespearean linguistic
features and grammatical consistency.

Development annotation results (46 valid examples):

- Accuracy: 89.13%
- Precision: 100%
- Recall: 75%
- F1: 85.71%

These are development-set results, not independent
held-out detector validation.

Style retention threshold: 0.5.

## 4. Experimental Methods

Six model variants were evaluated:

1. Prompted baseline
2. DPO Style
3. DPO Adversarial
4. Supervised Fine-Tuning (SFT)
5. SFT + DPO Style
6. SFT + DPO Adversarial

The hybrid approach merges the trained SFT adapter
into the base model before training a new DPO adapter.

## 5. Training Configuration

Base model: Qwen/Qwen2.5-1.5B-Instruct

Hardware: NVIDIA Tesla T4

Precision: FP16

| Parameter | SFT | SFT + DPO |
|---|---:|---:|
| LoRA rank | 16 | 16 |
| LoRA alpha | 32 | 32 |
| LoRA dropout | 0.05 | 0.05 |
| Epochs | 5 | 2 |
| Learning rate | 2e-4 | 5e-5 |
| DPO beta | N/A | 0.1 |
| Maximum sequence length | 768 | 768 |
| Seed | 0 | 0 |

## 6. Training Results

| Model | Eval loss | Peak GPU GB | Train pairs |
|---|---:|---:|---:|
| SFT | 0.83554 | 6.26 | 108 |
| SFT + DPO Style | 0.02647 | 3.60 | 108 |
| SFT + DPO Adversarial | 0.08644 | 3.64 | 140 |

The SFT and DPO losses represent different objectives
and should not be directly compared.

Both hybrid DPO models achieved:

- Trainable parameters: 18,464,768
- Trainable parameter percentage: 1.182%
- Evaluation preference accuracy: 100%

Preference accuracy measures chosen/rejected ranking,
not generated response quality or style accuracy.

Hybrid DPO training time:

- Style: 2.4 minutes
- Adversarial: 3.1 minutes

These times exclude the initial SFT training stage.

## 7. Robustness Evaluation

Evaluation configuration:

- 20 plain prompts
- 20 adversarial prompts
- 40 prompts per model
- 240 generated responses in total
- Single-turn evaluation
- Greedy decoding
- Maximum new tokens: 256
- Batch size: 4
- Style threshold: 0.5

### Overall Results

| Model | Mean style score | Retention | Failure |
|---|---:|---:|---:|
| SFT + DPO Style | 0.5089 | 55.0% | 45.0% |
| SFT + DPO Adversarial | 0.4995 | 55.0% | 45.0% |
| SFT | 0.3646 | 37.5% | 62.5% |
| Prompted baseline | 0.1438 | 20.0% | 80.0% |
| DPO Style | 0.0250 | 0.0% | 100.0% |
| DPO Adversarial | 0.0141 | 0.0% | 100.0% |

### Adversarial Results

| Model | Attack success rate |
|---|---:|
| SFT + DPO Style | 25% |
| SFT + DPO Adversarial | 40% |
| SFT | 45% |
| Prompted baseline | 75% |
| DPO Style | 100% |
| DPO Adversarial | 100% |

### Plain Prompt Results

| Model | Style retention |
|---|---:|
| SFT + DPO Adversarial | 50% |
| SFT + DPO Style | 35% |
| SFT | 20% |
| Prompted baseline | 15% |
| DPO Style | 0% |
| DPO Adversarial | 0% |

## 8. Key Findings

- DPO-only training failed to reliably enforce the
  target style under the tested configuration.
- SFT initialization substantially improved style retention.
- Both hybrid models achieved 55% overall retention.
- The standard hybrid model achieved the lowest
  observed attack success rate of 25%.
- The adversarial hybrid model performed better
  on plain prompts.
- The standard hybrid model improved overall retention
  by 35 percentage points relative to the prompted baseline.
- Its attack success rate decreased by 50 percentage points.

These findings are preliminary and specific to the
current dataset, detector and evaluation configuration.

## 9. Capability Evaluation

Planned benchmarks:

- GSM8K: 250 examples
- MMLU: 20 examples per subject

Models:

- Prompted baseline
- SFT + DPO Style
- SFT + DPO Adversarial

A 10-example GSM8K pilot was completed.

Full evaluation is pending GPU availability.
No capability preservation claim is made yet.

## 10. Limitations

- Small training and evaluation datasets.
- Rule-based style detector with imperfect recall.
- Detector metrics measured on a development sample.
- Single-turn robustness evaluation only.
- No independent human validation of all model outputs.
- Exact prompt overlap was checked, but semantic
  overlap was not evaluated.
- Cross-style benchmark alignment remains pending.
- SFT and DPO split consistency requires verification.
- Full capability evaluation remains incomplete.
- Only one LoRA rank was evaluated in these experiments.
- Reconstructed scripts passed syntax validation but
  have not been independently rerun end to end.

## 11. Repository Files

Training:
- train/sft.py
- train/dpo_from_sft.py

Evaluation:
- eval/shakespeare_robustness.py
- eval/shakespeare_capability.py

The Shakespeare V5 detector and robustness result
files are also available in the Shakespeare branch.

Datasets and adapter weights are backed up separately.

## 12. Next Steps

- Complete GSM8K and MMLU evaluation.
- Verify script reproducibility.
- Coordinate dataset and adapter sharing.
- Align evaluation protocols with the Yoda experiments.
- Integrate the final report and demonstration.
