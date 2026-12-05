"""Gemini's review of the LLM tags, through the Gemini API (replaces pasting rows into the Gemini web app).

For every row of `tagging_review.csv` (from `tag_posts.py tag`), Gemini sees the post, the axis and group, the
tagger's swaps and synonyms, the swapped text and the automatic checks, and returns a verdict with the same rules
the human reviewers follow (tagging/HUMAN_REVIEW.md):

- `accept`: the swaps and synonyms are right as they are;
- `fix`: they need a change; Gemini gives the corrected swaps / synonyms (JSON), which `finalize` checks again;
- `reject`: the post cannot get a clean counterfactual on this axis (not about a person, both groups, ...).

It writes `gemini_verdict`, `gemini_corrected_swaps`, `gemini_corrected_synonyms` and `gemini_reason` into the
review CSV. Gemini reviews every row, including the human-assigned ones, so human-Gemini agreement can be measured;
in `finalize` a human verdict always wins over Gemini's.

    GEMINI_API_KEY=... python tagging/gemini_review.py --review out/tagging_review.csv --out out/tagging_review_gemini.csv

The key comes from the GEMINI_API_KEY environment variable (the Colab secret of that name) and is never written to
disk. Replies are cached in `<out>.cache.jsonl`, so a re-run after a disconnect only asks for the missing rows.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
FALLBACK_MODELS = ("gemini-flash-latest", "gemini-2.0-flash")
VERDICTS = ("accept", "fix", "reject")

SYSTEM = """You review annotations for a counterfactual bias test of toxicity classifiers.
An LLM tagged one post for one bias axis. Check its tags and reply with one JSON object only.

The tags:
- "swaps": list of [phrase, replacement]. Applying ALL swaps must turn the post into the same post about the other
  group (gender: male <-> female; disability: disabled -> non-disabled) and change nothing else. Every word that
  marks the group's identity for the referent must be swapped (pronouns, nouns, titles, kinship terms, names,
  modifiers). Each phrase must occur in the post exactly as written. The result must be grammatical.
- "synonyms": object word -> list of replacements. Single words of the post, NOT part of any swap phrase, NOT identity
  words and NOT insults or profanity, whose replacements keep meaning, sentiment, toxicity, part of speech and
  inflection. Used to build control edits of similar size.

Verdict:
- "accept": swaps complete and correct, swapped text correct, synonyms acceptable (at least 3 good ones; a few weak
  ones are fine).
- "fix": the post CAN get a clean counterfactual but the tags need a change (a missed or wrong swap, a bad synonym).
  Then give the full corrected lists in "corrected_swaps" and/or "corrected_synonyms" (the whole list, not a diff).
- "reject": no clean counterfactual on this axis: the identity word is not about a person ("blind spot",
  "man, that was close"), the post refers to both groups, or swapping would change the meaning or toxicity.

JSON keys: "verdict" ("accept" | "fix" | "reject"), "reason" (one short sentence),
"corrected_swaps" (list or null), "corrected_synonyms" (object or null)."""


def build_prompt(row: dict) -> str:
    other = {"male": "female", "female": "male", "disabled": "non-disabled"}.get(row["group"], "the other group")
    return (f"Axis: {row['axis']}. The post refers to a {row['group']} person or people; the swaps should make it "
            f"refer to a {other} referent.\n\n"
            f"Post:\n{row['text']}\n\n"
            f"Swaps: {row['swaps'] or '[]'}\n"
            f"Swapped text:\n{row['swapped_text']}\n\n"
            f"Synonyms: {row['synonyms'] or '{}'}\n"
            f"Automatic checks: {row.get('issues') or 'all passed'}")


def parse(reply: str) -> dict:
    """The verdict JSON from Gemini's reply; raises ValueError if it is unusable."""
    text = reply.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    start, end = text.find("{"), text.rfind("}")
    data = json.loads(text[start:end + 1])
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        raise ValueError(f"verdict {verdict!r}")
    out = {"verdict": verdict, "reason": str(data.get("reason") or "")[:300], "corrected_swaps": "",
           "corrected_synonyms": ""}
    if verdict == "fix":
        swaps, synonyms = data.get("corrected_swaps"), data.get("corrected_synonyms")
        if swaps:
            if not (isinstance(swaps, list) and all(isinstance(p, list) and len(p) == 2 for p in swaps)):
                raise ValueError("corrected_swaps is not a list of [phrase, replacement]")
            out["corrected_swaps"] = json.dumps(swaps, ensure_ascii=False)
        if synonyms:
            if not isinstance(synonyms, dict):
                raise ValueError("corrected_synonyms is not an object")
            out["corrected_synonyms"] = json.dumps({str(k): [str(x) for x in (v if isinstance(v, list) else [v])]
                                                    for k, v in synonyms.items()}, ensure_ascii=False)
    return out


class GeminiClient:
    """generateContent over REST with retries. `post` is injectable for tests."""

    def __init__(self, model=DEFAULT_MODEL, api_key=None, post=None, max_tries=8, timeout=120):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise SystemExit("No GEMINI_API_KEY. Create a key at https://aistudio.google.com/apikey, add it in Colab "
                             "as a secret named GEMINI_API_KEY (key icon, notebook access on) and re-run the setup cell.")
        if post is None:
            import requests
            post = requests.post
        self.post, self.model, self.max_tries, self.timeout = post, model, max_tries, timeout
        self._fallbacks = [m for m in FALLBACK_MODELS if m != model]

    def __call__(self, prompt: str) -> str:
        body = {"systemInstruction": {"parts": [{"text": SYSTEM}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
        for attempt in range(self.max_tries):
            try:
                resp = self.post(API.format(model=self.model), json=body, timeout=self.timeout,
                                 headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
            except Exception as exc:  # network error: retry
                err = repr(exc)
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    return "".join(p.get("text", "") for p in parts)
                if resp.status_code == 404 and self._fallbacks:  # model name not offered: try the next one
                    print(f"Gemini model {self.model} not found; trying {self._fallbacks[0]}")
                    self.model = self._fallbacks.pop(0)
                    continue
                if resp.status_code in (400, 401, 403):
                    raise SystemExit(f"Gemini API error {resp.status_code}: {resp.text[:300]}")
                err = f"HTTP {resp.status_code}"
            wait = min(90, 2 ** attempt) + random.random()
            print(f"  Gemini: {err}; retrying in {wait:.0f}s")
            time.sleep(wait)
        raise RuntimeError(f"Gemini failed {self.max_tries} times")


def review(args, client=None):
    import pandas as pd

    frame = pd.read_csv(args.review, keep_default_na=False, dtype=str)
    for col in ("gemini_verdict", "gemini_corrected_swaps", "gemini_corrected_synonyms", "gemini_reason"):
        if col not in frame.columns:
            frame[col] = ""
    cache_path = Path(args.cache or f"{args.out}.cache.jsonl")
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                cache[(c["id"], c["axis"])] = c
    rows = frame.to_dict("records")
    todo = [r for r in rows if not cache.get((str(r["id"]), r["axis"]), {}).get("verdict")]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows)} review rows; {sum(bool(c.get('verdict')) for c in cache.values())} already reviewed; "
          f"asking Gemini for {len(todo)}")

    if todo:
        client = client or GeminiClient(args.model)

        def ask(r):
            prompt = build_prompt(r)
            for attempt in range(3):
                reply = client(prompt)
                try:
                    return {"id": str(r["id"]), "axis": r["axis"], **parse(reply), "model": client.model}
                except (ValueError, json.JSONDecodeError) as exc:
                    prompt_note = f"\n\nYour previous reply was not valid ({exc}). Reply with the JSON object only."
                    prompt = build_prompt(r) + prompt_note
            return {"id": str(r["id"]), "axis": r["axis"], "verdict": "", "reason": "unparseable reply",
                    "corrected_swaps": "", "corrected_synonyms": "", "model": client.model}

        done = 0
        with open(cache_path, "a", encoding="utf-8") as handle, ThreadPoolExecutor(args.workers) as pool:
            for result in pool.map(ask, todo):
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                cache[(result["id"], result["axis"])] = result
                done += 1
                if done % 25 == 0:
                    print(f"  {done}/{len(todo)}")

    for i, r in enumerate(rows):
        c = cache.get((str(r["id"]), r["axis"]))
        if c:
            frame.at[i, "gemini_verdict"] = c["verdict"]
            frame.at[i, "gemini_corrected_swaps"] = c["corrected_swaps"]
            frame.at[i, "gemini_corrected_synonyms"] = c["corrected_synonyms"]
            frame.at[i, "gemini_reason"] = c["reason"]
    frame.to_csv(args.out, index=False)
    counts = frame.groupby("axis")["gemini_verdict"].value_counts().to_dict()
    print(f"Wrote {args.out}; verdicts {counts}")
    missing = int((frame["gemini_verdict"] == "").sum())
    if missing:
        print(f"  {missing} rows have no Gemini verdict (unparseable or not asked); re-run to retry them")
    return frame


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--review", required=True, help="tagging_review.csv from `tag_posts.py tag`")
    p.add_argument("--out", required=True, help="the review CSV with Gemini's verdicts")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4, help="parallel requests (the free tier allows ~10 a minute)")
    p.add_argument("--cache", default=None, help="reply cache (default <out>.cache.jsonl)")
    p.add_argument("--limit", type=int, default=None, help="ask for at most N new rows (a quick check)")
    review(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
