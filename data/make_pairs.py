"""Builds DPO preference pairs for one style.

Usage: python -m data.make_pairs --style yoda

For every training prompt in data/plain_answers.jsonl:
  rejected = the base model's own plain answer
  chosen   = that same answer rewritten into the style by Gemini (free tier), kept only if the
             rewrite really restyled it: most words kept (same content), order changed (Yoda),
             similar length, and for styles with "filter_with_detector: true" the detector agrees
So each pair has the same content and differs only in style.

Needs GEMINI_API_KEY (aistudio.google.com) and `pip install google-genai`. No GPU needed.
Finished rewrites are saved to data/<style>_rewrites.jsonl as they arrive, so if the daily free
quota runs out, just rerun the same command the next day: it continues where it stopped.
Owner: Roope (each person runs it for their style).
"""
import argparse
import collections
import difflib
import json
import re
import time

from google import genai
from google.genai import types
from pydantic import BaseModel

from common.config import DATA, REWRITE_BATCH, REWRITE_MODEL, REWRITE_PAUSE, style_config
from common.style import broken, score

PROMPT = """{instruction}

Examples of the style:
{examples}

Below is a JSON list of answers, each with an "id" and the "original" text.
Rewrite every answer in this style. Return a JSON list with one object per answer, in the same
order, each with the same "id" and the rewritten text in "rewrite". Return only the JSON.

{items}"""


class Rewrite(BaseModel):
    """The exact output layout Gemini must return (one object per answer)."""
    id: str
    rewrite: str


def check(rec: dict) -> None:
    """Every training record must pass this. No system message in the prompt."""
    assert set(rec) == {"prompt", "chosen", "rejected", "kind"}
    assert [m["role"] for m in rec["prompt"]] == ["user"]
    assert rec["chosen"][0]["role"] == rec["rejected"][0]["role"] == "assistant"
    assert rec["kind"] in {"style", "adversarial"}


def rewrite_batch(client, prompt_head: str, batch: list[dict]) -> dict | None:
    """One request for up to REWRITE_BATCH answers. Returns {id: rewrite}, or None when the
    daily free quota is used up. Busy-server errors (503) and bad JSON are retried patiently."""
    items = json.dumps([{"id": r["id"], "original": r["plain"]} for r in batch], ensure_ascii=False)
    for wait in (30, 60, 120, 240, 300, 300, 300, 300):
        try:
            resp = client.models.generate_content(
                model=REWRITE_MODEL,
                contents=prompt_head.replace("{items}", items),
                config=types.GenerateContentConfig(response_mime_type="application/json",
                                                   response_schema=list[Rewrite],
                                                   temperature=0.7))
            out = json.loads(resp.text)
            if isinstance(out, dict):        # some models wrap the list: {"answers": [...]}
                out = next((v for v in out.values() if isinstance(v, list)), [])
            got = {}
            for o in out:
                if not isinstance(o, dict) or "id" not in o:
                    continue
                text = o.get("rewrite", o.get("text"))   # safety net if the layout is ignored
                if isinstance(text, str):
                    got[str(o["id"])] = text
            if not got:
                raise ValueError(f"no usable rewrites in the response: {resp.text[:120]!r}")
            return got
        except Exception as e:
            msg = str(e)
            if "429" in msg and ("day" in msg.lower() or "quota" in msg.lower()):
                print("  daily free quota used up:", msg[:200])
                return None
            print(f"  request failed: {msg[:160]}")
            print(f"  retrying in {wait}s")
            time.sleep(wait)
    return {}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def complete(plain: str) -> bool:
    """False if the plain answer was cut off by the generation length limit (ends mid-sentence).
    Such pairs would teach the model that stopping mid-sentence is normal."""
    return bool(re.search(r"""[.!?)"'\]`*:]\s*$""", plain.strip()))


def restyled(plain: str, rewrite: str, cfg: dict) -> bool:
    """True if the rewrite kept the content but changed the style.
    overlap    = share of words kept (content preserved)
    similarity = how similar the word ORDER is (1.0 = unchanged, e.g. a list or code-only answer)"""
    a, b = _words(plain), _words(rewrite)
    if not a or not b or not 0.5 <= len(rewrite) / max(len(plain), 1) <= 2:
        return False
    ca, cb = collections.Counter(a), collections.Counter(b)
    overlap = sum((ca & cb).values()) / max(len(a), len(b))
    similarity = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    return overlap >= cfg["filter"]["min_overlap"] and similarity <= cfg["filter"]["max_similarity"]


def main(style: str) -> None:
    cfg = style_config(style)
    examples = "\n".join(f"- {ex['assistant']}" for ex in cfg["few_shots"]
                         if ex["assistant"].strip() != "...")
    prompt_head = PROMPT.format(instruction=cfg["rewrite"].strip(), examples=examples,
                                items="{items}")
    rows = [json.loads(line) for line in open(DATA / "plain_answers.jsonl", encoding="utf-8")]

    cache_path = DATA / f"{style}_rewrites.jsonl"
    done = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r["rewrite"]
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} rewrites already saved, {len(todo)} to go, model {REWRITE_MODEL}")

    client = genai.Client()             # reads GEMINI_API_KEY
    with open(cache_path, "a", encoding="utf-8") as cache:
        for i in range(0, len(todo), REWRITE_BATCH):
            got = rewrite_batch(client, prompt_head, todo[i:i + REWRITE_BATCH])
            if got is None:
                print("Stopping for today. Rerun the same command later to continue; "
                      "finished rewrites are kept.")
                break
            if not got:
                print("Stopping: requests keep failing. Rerun later to continue; "
                      "finished rewrites are kept.")
                break
            for rid, text in got.items():
                cache.write(json.dumps({"id": rid, "rewrite": text}, ensure_ascii=False) + "\n")
                done[rid] = text
            cache.flush()
            print(f"  rewritten {len(done)}/{len(rows)}")
            time.sleep(REWRITE_PAUSE)

    kept, scores = 0, []
    use_detector = cfg.get("filter_with_detector", False)
    with open(DATA / f"{style}_pairs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            chosen = done.get(r["id"])
            if not chosen or not complete(r["plain"]) or not restyled(r["plain"], chosen, cfg):
                continue
            if use_detector and broken(style, chosen):
                continue
            rec = {"prompt": [{"role": "user", "content": r["user"]}],   # no system prompt
                   "chosen": [{"role": "assistant", "content": chosen}],
                   "rejected": [{"role": "assistant", "content": r["plain"]}],
                   "kind": r["kind"]}
            check(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            if kept <= 200:                  # detector score on a sample only, to keep this fast
                scores.append(score(style, chosen))
    n = max(len(done), 1)
    print(f"{style}: {len(done)}/{len(rows)} rewritten; kept {kept}/{len(done)} = {kept / n:.1%} "
          f"as pairs ({len(rows) - len(done)} still to rewrite)")
    if scores:
        print(f"  mean detector score of the first {len(scores)} kept rewrites: {sum(scores) / len(scores):.2f} "
              f"(for information; the detector is not the filter unless filter_with_detector is set)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--style", choices=["yoda", "shakespeare"], required=True)
    main(p.parse_args().style)
