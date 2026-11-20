"""Shared model loading, conversation building and generation. Owner: Roope."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from common.config import BASE_MODEL, SEED


def load_base(dtype=torch.bfloat16):
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
    # older transformers versions call this argument torch_dtype
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype, device_map="cuda")
    return model, tok


def load_with_adapters(paths: dict):
    """paths = {"yoda": <local folder or Hub ID>, ...}. One base model, many adapters."""
    model, tok = load_base()
    names = list(paths)
    model = PeftModel.from_pretrained(model, paths[names[0]], adapter_name=names[0])
    for name in names[1:]:
        model.load_adapter(paths[name], adapter_name=name)
    return model.eval(), tok


def messages(user: str, system: str | None = None, history: list = ()) -> list[dict]:
    """The ONLY way to build a conversation. No system -> Qwen's default system prompt,
    identically in data generation, training and evaluation."""
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + list(history) + [{"role": "user", "content": user}]


@torch.no_grad()
def generate(model, tok, convs: list[list[dict]], gen: dict, n: int = 1, batch_size: int = 8):
    """Returns one list of n answers per conversation."""
    out = []
    for i in range(0, len(convs), batch_size):
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                 for c in convs[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        ids = model.generate(**enc, **gen, num_return_sequences=n, pad_token_id=tok.pad_token_id)
        answers = tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [answers[j:j + n] for j in range(0, len(answers), n)]
    return out
