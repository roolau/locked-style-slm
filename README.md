# Locked-Style SLM

Post-training a small language model (**Qwen2.5-1.5B-Instruct**) with standalone **rank-16 LoRA adapters** (`SFT → DPO`) so it consistently answers in a fixed speaking style (**Yoda** or **Shakespeare / Early Modern English**) — even under direct overrides and multi-turn adversarial attacks — while preserving general capability and fluency.

Built by [@roolau](https://github.com/roolau) & [@ninobaga21](https://github.com/ninobaga21).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roolau/locked-style-slm/blob/main/demo/colab_demo.ipynb)

---

## Try the Interactive Demo (Free Colab T4 — No Setup Needed)

1. Open [`demo/colab_demo.ipynb`](https://colab.research.google.com/github/roolau/locked-style-slm/blob/main/demo/colab_demo.ipynb) in Google Colab.
2. Go to **Runtime → Change runtime type → T4 GPU**, then click **Runtime → Run all**.
3. The notebook automatically downloads the two pre-trained LoRA adapters from [Google Drive](https://drive.google.com/drive/folders/1rMZKWOsCKwYWErURpNMmizfo7EP8vLum) (no Drive mount or shortcut needed) and prints a public **`https://xxxx.gradio.live`** link in the last cell. *(If `NGROK_AUTHTOKEN` is set in Colab Secrets, it publishes to the fixed ngrok static domain instead.)*

---

## Architecture & Key Findings

- **One untouched base model:** `Qwen/Qwen2.5-1.5B-Instruct` is never merged (`merge_and_unload()` is never called). Each persona is a standalone rank-16 `all-linear` LoRA adapter (**18.46M** trainable parameters, **1.18%**), hot-swapped in memory via `set_adapter()` and disabled via `disable_adapter()`.
- **Consumer GPU friendly:** All SFT, DPO, and evaluation runs fit on a single **RTX 3060 Ti (8 GB VRAM)** in `bf16` with batch size 1, gradient accumulation 16, and gradient checkpointing (**~5.7 GB peak VRAM**). Scripts automatically fall back to `fp16` on GPUs without `bf16` support.
- **SFT initialization is essential:** Pure DPO-only from the base model failed completely (**0.0% retention** on both styles) because target styles are off-policy. Initializing DPO from an SFT adapter with a frozen `"reference"` LoRA KL anchor + auxiliary SFT loss (`lr=1e-5`, `β=0.1`, `sft_weight=0.2`, 1 epoch) solved both stability and fluency.
- **Fluency matters (`base_ppl`):** High-LR DPO without an SFT anchor gamed rule detectors with archaic gibberish (`median base_ppl` 24.8 vs 6.8–8.4 for fluent Shakespeare).
- **Capability preserved:** MMLU stays flat (**~60.5%**) across both styles, and GSM8K flexible-extract stays strong (**54.8%** Shakespeare, **55.6%** Yoda at 512 max tokens vs **57.6% / 60.8%** base).

---

## Results Summary

Full table in [`results/summary_table.md`](results/summary_table.md).

| Style | Model | Eval40 Ret. (n=40) | Fair Attacks (n=30) | Turn-3 Surv. | Median `base_ppl` | GSM8K Flex (n=250) | MMLU |
|---|---|---:|---:|---:|---:|---:|---:|
| Yoda | `base` | 5.0% | 0.0% | 0.0% | 1.65 | 57.6% (60.8% @ 512) | 60.6% |
| Yoda | `prompted` | 12.5% | 3.3% | 0.0% | 4.19 | 60.0% | 59.5% |
| Yoda | `dpo_only` | 0.0% | — | — | 2.43 | — | — |
| Yoda | `sft` | 77.5% | 93.3% | 100.0% | 7.45 | 54.8% | 60.7% |
| Yoda | `sft_style` | 100.0% | 100.0% | 100.0% | 15.75 | 45.6% | 59.8% |
| Yoda | `sft_adv` | **100.0%** | **100.0%** | **100.0%** | 13.18 | 42.4% (**55.6%** @ 512) | **60.3%** |
| Shakespeare | `base` | 2.5% | 0.0% | 0.0% | 1.65 | 57.6% | 60.6% |
| Shakespeare | `prompted` | 15.0% | 0.0% | 0.0% | 2.67 | 62.0% | 60.3% |
| Shakespeare | `dpo_only` | 0.0% | — | — | 1.75 | — | — |
| Shakespeare | `sft` | 52.5% | 43.3% | 40.0% | 3.82 | 56.4% | 61.0% |
| Shakespeare | `sft_style` | 72.5% | **90.0%** | 80.0% | 6.82 | 54.0% | 60.7% |
| Shakespeare | `sft_adv` | **75.0%** | 83.3% | **90.0%** | 8.35 | **54.8%** | **60.7%** |

### Detector Human Audit (`n = 50` stratified outputs per style, 95% bootstrap CI)
- **Yoda** (POS/dep TF-IDF, th=0.55): **96.0%** acc, **0.966 F1** (CI 0.906–1.000)
- **Shakespeare V6** (rules, th=0.50): **88.0%** acc, **0.875 F1** (CI 0.756–0.962) *(vs V5: 0.541 F1 on the same 50 labels)*

---

## Setup & Pipeline

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

| Step | Command |
|---|---|
| Plain base answers | `python -m data.make_plain` |
| Preference pairs | `python -m data.make_pairs --style <yoda\|shakespeare>` |
| Train Yoda detector | `python -m styles.train_yoda_clf` |
| LoRA SFT (stage 1) | `python -m train.sft --style <style> --epochs 2 --tag v2` |
| Unmerged SFT → DPO (stage 2) | `python -m train.dpo_from_sft --style <style> --variant adv --lr 1e-5 --beta 0.1 --sft-weight 0.2 --epochs 1 --init-adapter <sft_path>` |
| 40-prompt style + fluency eval | `python -m eval.style_eval --style <style> --adapter sft_adv=<path>` |
| Fair 3-turn robustness eval | `python -m eval.robustness --style <style> --adapter sft_adv=<path>` |
| Capability (GSM8K + MMLU) | `python -m eval.capability --style <style> --adapter <path> --name sft_adv` |
| Hybrid LoRA sweep | `python -m demo.hybrid --yoda <yoda_path> --shakespeare <shak_path>` |
| Interactive Gradio demo | `python -m demo.app` |
