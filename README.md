# style-lock

Aligning a small LLM (Qwen2.5-1.5B-Instruct) to fixed speaking styles (Yoda, Shakespeare) with LoRA adapters and DPO, and testing how well each style holds when users try to remove it. NLP course project (XAI508), Korea University. The full design is in `report/style-lock-design.pdf`.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Optional, for sharing adapters through the Hugging Face Hub: run `huggingface-cli login` (newer versions: `hf auth login`) and set `STYLE_LOCK_HUB_ORG` to the project's organization name.

## Pipeline (run from this folder)

| Step | Command | Owner |
| --- | --- | --- |
| Plain answers and held-out questions (once) | `python -m data.make_plain` | Roope |
| Validate the Yoda detector | `python -m styles.validate_yoda` | Roope |
| Preference pairs | `python -m data.make_pairs --style yoda` | each for own style |
| Training | `python -m train.dpo --style yoda --variant adv --rank 16 --push` | each for own style |
| Robustness | `python -m eval.robustness --style yoda --variant adv --rank 16` | Nino |
| Capability | `python -m eval.capability --style yoda --variant adv --rank 16` | Nino |
| Hybrid sweep | `python -m demo.hybrid` | Roope |

Use `--variant prompted` in the two evaluation scripts for the prompted baseline (V0).

## Smoke test (week 1)

```bash
# Linux/macOS: export STYLE_LOCK_BASE=Qwen/Qwen2.5-0.5B-Instruct
# Windows PowerShell: $env:STYLE_LOCK_BASE="Qwen/Qwen2.5-0.5B-Instruct"
python -m data.make_plain --limit 20
python -m data.make_pairs --style yoda
python -m train.dpo --style yoda --variant adv --rank 4
python -m eval.robustness --style yoda --variant adv --rank 4
```

`eval/attacks.jsonl` (Nino) must exist before the robustness step; for the smoke test, a copy of `data/heldout_plain.jsonl` works.

## Rules

Import settings from `common/config.py`, build every conversation with `messages()`, score only through `common/style.py`, and get the other person's review for any change under `common/`.
