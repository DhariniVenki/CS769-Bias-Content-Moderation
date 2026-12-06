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

DEFAULT_MODEL = None  # None: the first available of PREFERRED (or GEMINI_MODEL)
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


AI_STUDIO = "https://generativelanguage.googleapis.com/v1beta"
VERTEX = "https://aiplatform.googleapis.com/v1/publishers/google/models"
PREFERRED = ("gemini-flash-latest", "gemini-2.5-flash", "gemini-2.0-flash")  # only a fallback list for Vertex


def flash_candidates(available):
    """Flash models newest first, Flash-Lite after Flash of the same version, previews and experimental last.
    Each model has its own free-tier quota, so on a quota error the client moves down this list."""
    import re as _re
    skip = ("image", "tts", "audio", "live", "embedding", "thinking")
    rows = []
    for name in available:
        m = _re.fullmatch(r"gemini-(\d+(?:\.\d+)*)-flash(-lite)?(-.+)?", name)
        if not m or any(x in name for x in skip):
            continue
        version = (tuple(int(x) for x in m.group(1).split(".")) + (0, 0, 0))[:3]
        rows.append((m.group(3) is not None, tuple(-v for v in version), m.group(2) is not None, name))
    out = [r[-1] for r in sorted(rows)]
    for alias in ("gemini-flash-latest", "gemini-flash-lite-latest"):
        if alias in available:
            out.append(alias)
    return out


def newest_flash(available):
    """The newest stable 'gemini-<version>-flash' in `available`, else gemini-flash-latest, else any Flash model."""
    import re as _re
    stable = [(tuple(int(x) for x in m.group(1).split(".")), name) for name in available
              if (m := _re.fullmatch(r"gemini-(\d+(?:\.\d+)*)-flash", name))]
    if stable:
        return max(stable)[1]
    if "gemini-flash-latest" in available:
        return "gemini-flash-latest"
    return next((m for m in available if "flash" in m and not any(x in m for x in ("image", "tts", "audio", "live"))), None)


def key_kind(key: str) -> str:
    """What kind of key this looks like, from its prefix only (the key itself is never printed)."""
    if key.startswith("AIza"):
        return "ai_studio"   # Google AI Studio / Generative Language API key
    if key.startswith("AQ."):
        return "auth_key"    # the newer AI Studio "auth key": same endpoint and header as AIza keys
    return "unknown"


class GeminiError(SystemExit):
    pass


class GeminiQuotaError(GeminiError):
    """Every candidate model is out of quota."""


def quota_info(resp):
    """(per_day_or_zero_limit, retry_seconds) from a 429 body (google.rpc QuotaFailure / RetryInfo)."""
    try:
        err = resp.json().get("error", {})
    except Exception:
        return False, None
    if not isinstance(err, dict):
        err = {"message": str(err)}
    text = json.dumps(err)
    hard = any(k in text for k in ("PerDay", "per_day", "limit: 0", '"limit": 0'))
    retry = None
    for d in err.get("details", []) or []:
        if str(d.get("@type", "")).endswith("RetryInfo"):
            try:
                retry = float(str(d.get("retryDelay", "")).rstrip("s"))
            except ValueError:
                pass
    return hard, retry


class GeminiClient:
    """generateContent over REST. Works with a Google AI Studio key (AIza...) on the Generative Language API, or a
    Vertex AI express-mode key (AQ....) on aiplatform.googleapis.com. Picks an available Flash model once (ListModels on
    AI Studio), fails fast with a clear message on 400/401/403/404, and retries only 429, 5xx and network errors.
    `post` / `get` are injectable for tests."""

    def __init__(self, model=None, api_key=None, post=None, get=None, max_tries=8, timeout=120, verbose=True):
        key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip().strip("'\"").strip()
        if not key:
            raise GeminiError("No GEMINI_API_KEY. Create a key at https://aistudio.google.com/apikey, add it in Colab "
                              "as a secret named GEMINI_API_KEY (key icon, notebook access on) and re-run the setup cell.")
        if post is None or get is None:
            import requests
            post, get = post or requests.post, get or requests.get
        self.api_key, self.post, self.get = key, post, get
        self.kind = key_kind(key)
        # Both AIza keys and AQ. auth keys from AI Studio go to generativelanguage.googleapis.com with the
        # x-goog-api-key header (ai.google.dev/gemini-api/docs/api-key). GEMINI_BACKEND=vertex is only for a key
        # created in Google Cloud's Vertex AI console.
        self.backend = "vertex" if os.environ.get("GEMINI_BACKEND", "").lower() == "vertex" else "ai_studio"
        self.requested = model or os.environ.get("GEMINI_MODEL") or None
        self.model = None
        self.max_tries, self.timeout = max_tries, timeout
        self.candidates, self.exhausted = [], set()
        # Pace requests for the free tier (GEMINI_RPM requests a minute, default 8); 0 disables pacing.
        rpm = float(os.environ.get("GEMINI_RPM", "8"))
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        import threading
        self._lock, self._next_time = threading.Lock(), 0.0
        if verbose:
            print(f"Gemini key: {len(key)} characters, looks like "
                  f"{ {'ai_studio': 'a Google AI Studio key (AIza...)', 'auth_key': 'a Google AI Studio auth key (AQ....)'}.get(self.kind, 'neither an AI Studio key (AIza...) nor an auth key (AQ....)') }; "
                  f"using {'aiplatform.googleapis.com' if self.backend == 'vertex' else 'generativelanguage.googleapis.com'}")

    def _headers(self):
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def _url(self, model):
        return (f"{VERTEX}/{model}:generateContent" if self.backend == "vertex"
                else f"{AI_STUDIO}/models/{model}:generateContent")

    @staticmethod
    def _why(resp):
        try:
            err = resp.json().get("error", {})
            return f"{err.get('status', '')} {err.get('message', '')}".strip() or resp.text[:300]
        except Exception:
            return str(getattr(resp, "text", ""))[:300]

    def _fail(self, resp, what):
        hint = {400: "the request or the key is invalid (API_KEY_INVALID: copy the key again, without quotes or spaces)",
                401: "the key is not accepted",
                403: "the key is not allowed to use this API (enable the Generative Language API for its project, or "
                     "create a new key at https://aistudio.google.com/apikey)",
                404: "this endpoint does not know the model or the key's project (an AI Studio key from "
                     "https://aistudio.google.com/apikey is the simplest fix)"}.get(resp.status_code, "")
        raise GeminiError(f"Gemini {what}: HTTP {resp.status_code}: {self._why(resp)}\n -> {hint}")

    def available_models(self):
        """Model names that support generateContent (AI Studio only; None on Vertex, which has no ListModels by key)."""
        if self.backend == "vertex":
            return None
        names, token = [], None
        for _ in range(20):
            params = {"pageSize": 1000, **({"pageToken": token} if token else {})}
            resp = self.get(f"{AI_STUDIO}/models", params=params, headers=self._headers(), timeout=self.timeout)
            if resp.status_code != 200:
                self._fail(resp, "ListModels failed")
            data = resp.json()
            names += [m["name"].split("/", 1)[-1] for m in data.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", [])]
            token = data.get("nextPageToken")
            if not token:
                break
        return names

    def resolve(self):
        """Pick the model once, before any review request."""
        if self.model:
            return self.model
        available = self.available_models()
        candidates = ([self.requested] if self.requested else []) + [m for m in PREFERRED if m != self.requested]
        if available is not None:
            self.candidates = ([self.requested] if self.requested in available else []) + [
                m for m in flash_candidates(available) if m != self.requested]
            pick = self.candidates[0] if self.candidates else newest_flash(available)
            if not pick:
                raise GeminiError(f"This key lists no Flash model with generateContent. Available: {available[:20]}")
            if self.requested and pick != self.requested:
                print(f"Gemini model {self.requested} is not available for this key; using {pick}")
            self.model = pick
        else:  # Vertex: try each candidate with a tiny request
            for m in candidates:
                resp = self._send(m, "Reply with {}", retry=False)
                if resp.status_code in (200, 429):
                    self.model = m
                    self.candidates = [c for c in candidates if c != m]
                    self.candidates.insert(0, m)
                    break
                if resp.status_code != 404:
                    self._fail(resp, f"test request to {m} failed")
            else:
                raise GeminiError(f"None of {candidates} is available on Vertex AI for this key.")
        print(f"Gemini model: {self.model}")
        return self.model

    def _pace(self):
        if not self.min_interval:
            return
        with self._lock:
            now = time.time()
            wait = self._next_time - now
            self._next_time = max(now, self._next_time) + self.min_interval
        if wait > 0:
            time.sleep(wait)

    def _send(self, model, prompt, system=None, retry=True):
        """One request; retries network errors and 5xx. 429 is returned to the caller (see __call__)."""
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        tries = self.max_tries if retry else 1
        for attempt in range(tries):
            self._pace()
            try:
                resp = self.post(self._url(model), json=body, headers=self._headers(), timeout=self.timeout)
            except Exception as exc:  # network error: retry
                if attempt == tries - 1:
                    raise
                err = repr(exc)
            else:
                if resp.status_code not in (500, 502, 503, 504) or attempt == tries - 1:
                    return resp
                err = f"HTTP {resp.status_code}"
            wait = min(60, 2 ** attempt) + random.random()
            print(f"  Gemini: {err}; retrying in {wait:.0f}s")
            time.sleep(wait)
        raise RuntimeError("unreachable")

    def _switch(self, model, why):
        """Mark `model` out of quota and move to the next candidate; raise GeminiQuotaError if none is left."""
        with self._lock:
            self.exhausted.add(model)
            if self.model == model:
                left = [m for m in self.candidates if m not in self.exhausted]
                if not left:
                    raise GeminiQuotaError(
                        f"Gemini quota is used up for every Flash model this key can use ({', '.join(self.candidates)}). "
                        "Free-tier daily quotas reset at midnight Pacific time. The run goes on without Gemini; "
                        "re-run the Gemini cell later (finished rows are kept), or enable billing for the key's "
                        "project in AI Studio.")
                self.model = left[0]
                print(f"  Gemini: {model} is out of quota ({why}); switching to {self.model}")
            return self.model

    def __call__(self, prompt: str) -> str:
        model = self.resolve()
        short_waits = 0
        while True:
            resp = self._send(model, prompt, SYSTEM)
            if resp.status_code == 200:
                break
            if resp.status_code != 429:
                self._fail(resp, f"request to {model} failed")
            hard, retry = quota_info(resp)
            if hard or short_waits >= 2 or (retry is not None and retry > 70):
                model = self._switch(model, "daily or zero limit" if hard else "rate limit")
                short_waits = 0
                continue
            if model != self.model:  # another worker already switched
                model = self.model
                continue
            wait = min(65, retry if retry is not None else 20) + random.random()
            print(f"  Gemini: rate limit on {model}; waiting {wait:.0f}s")
            time.sleep(wait)
            short_waits += 1
        data = resp.json()
        parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts)


LOCAL_MODEL = "google/gemma-3-27b-it"   # another family than the Qwen3 tagger; gated: accept its licence on HF


class LocalReviewer:
    """The same review with an open model on the local GPU (no API, no quota). Default google/gemma-3-27b-it: a strong
    model from a different family than the Qwen3-8B tagger, so the second opinion stays independent. Its licence must
    be accepted on its Hugging Face page with the account of HF_TOKEN. Precision by GPU memory: bf16 (~55 GB) on an
    80 GB A100, 8-bit (~30 GB) on a 40 GB A100, 4-bit below. Runs as its own process, so its memory is freed afterwards."""

    def __init__(self, model=LOCAL_MODEL, quantization="auto", batch_size=16, max_new_tokens=320):
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from tag_posts import HFGenerator

        mem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
        if quantization == "auto":
            quantization = "none" if mem >= 70 else "8bit" if mem >= 36 else "4bit"
        print(f"Local reviewer: {model} ({ {'none': 'bf16', '8bit': '8-bit', '4bit': '4-bit'}[quantization] }, "
              f"GPU {mem:.0f} GB)", flush=True)
        token = os.environ.get("HF_TOKEN") or None
        try:
            tok = AutoTokenizer.from_pretrained(model, token=token)
        except Exception as exc:  # noqa: BLE001
            if "gated" in str(exc).lower() or "403" in str(exc) or "401" in str(exc):
                raise SystemExit(f"{model} is gated: open https://huggingface.co/{model}, accept the licence with the "
                                 "Hugging Face account of your HF_TOKEN, then re-run this step.") from exc
            raise
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        kwargs = {"token": token, "device_map": "auto", "dtype": torch.bfloat16}
        if quantization == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.bfloat16)
        lm = _load_lm(model, kwargs)
        lm.eval()
        gen = HFGenerator.__new__(HFGenerator)   # reuse its batched chat generation with this model
        gen.tok, gen.model, gen.batch_size, gen.max_new_tokens = tok, lm, batch_size, max_new_tokens
        gen.quantization, gen.verbose = quantization, True
        self.model, self.generate = model, gen

    def batch(self, prompts):
        return self.generate([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts])


def _load_lm(model, kwargs):
    """A causal LM; Gemma 3 (27B is an image-text model) loads through AutoModelForImageTextToText and is used for text."""
    from transformers import AutoModelForCausalLM

    def load(cls):
        try:
            return cls.from_pretrained(model, **kwargs)
        except TypeError:  # transformers < 4.56 calls it torch_dtype
            kw = dict(kwargs)
            kw["torch_dtype"] = kw.pop("dtype")
            return cls.from_pretrained(model, **kw)

    if "gemma-3" in model.lower():
        try:
            from transformers import AutoModelForImageTextToText
            return load(AutoModelForImageTextToText)
        except ImportError:
            pass
    return load(AutoModelForCausalLM)


def review_local(rows, todo, cache_path, reviewer, chunk=64):
    """Batched local review of `todo`; one retry for unparseable replies; appends each chunk to the cache."""
    out = {}
    with open(cache_path, "a", encoding="utf-8") as handle:
        for start in range(0, len(todo), chunk):
            part = todo[start:start + chunk]
            prompts = [build_prompt(r) for r in part]
            replies = reviewer.batch(prompts)
            results, retry = [], []
            for r, reply in zip(part, replies):
                try:
                    results.append({"id": str(r["id"]), "axis": r["axis"], **parse(reply), "model": reviewer.model})
                except (ValueError, json.JSONDecodeError) as exc:
                    retry.append((r, str(exc)))
            if retry:
                again = reviewer.batch([build_prompt(r) + f"\n\nYour previous reply was not valid ({e}). "
                                        "Reply with the JSON object only." for r, e in retry])
                for (r, _), reply in zip(retry, again):
                    try:
                        results.append({"id": str(r["id"]), "axis": r["axis"], **parse(reply), "model": reviewer.model})
                    except (ValueError, json.JSONDecodeError):
                        results.append({"id": str(r["id"]), "axis": r["axis"], "verdict": "", "reason": "unparseable reply",
                                        "corrected_swaps": "", "corrected_synonyms": "", "model": reviewer.model})
            for res in results:
                handle.write(json.dumps(res, ensure_ascii=False) + "\n")
                out[(res["id"], res["axis"])] = res
            handle.flush()
            print(f"  reviewed {min(start + chunk, len(todo))}/{len(todo)}", flush=True)
    return out


def check_key(model=None, strict=False):
    """One-cell check: key type, available model, and one tiny request. Prints OK or the reason it fails. Does not
    raise unless strict=True, so a notebook's Run all goes on (the run continues without Gemini)."""
    try:
        client = GeminiClient(model)
        client.resolve()
        reply = client('Reply with the JSON object {"verdict": "accept", "reason": "test"}.')
    except GeminiError as exc:
        print(f"Gemini key check FAILED: {exc.code if isinstance(exc.code, str) else exc}")
        print("The run goes on without Gemini; the human sheet does not need it.")
        if strict:
            raise
        return None
    print("Gemini reply:", reply[:200])
    print(f"OK: the key works (model {client.model})")
    return client.model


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

    if todo and getattr(args, "backend", "gemini") == "local":
        reviewer = client or LocalReviewer(args.local_model, args.quantization, args.batch_size)
        cache.update(review_local(rows, todo, cache_path, reviewer))
        todo_done_locally = True
    else:
        todo_done_locally = False
    if todo and not todo_done_locally:
        client = client or GeminiClient(args.model)
        client.resolve()  # pick the model (or fail with a clear reason) before starting the workers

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

        done, failure = 0, None
        try:
            with open(cache_path, "a", encoding="utf-8") as handle, ThreadPoolExecutor(args.workers) as pool:
                for result in pool.map(ask, todo):
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    handle.flush()
                    cache[(result["id"], result["axis"])] = result
                    done += 1
                    if done % 25 == 0:
                        print(f"  {done}/{len(todo)}")
        except GeminiError as exc:
            failure = exc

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
    if todo and not todo_done_locally and failure is not None:
        print(f"\nSTOPPED: {failure.code if isinstance(failure.code, str) else failure}")
        raise failure
    return frame


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="only check the key: type, model, one tiny request")
    p.add_argument("--backend", choices=("gemini", "local"), default=os.environ.get("REVIEW_BACKEND", "gemini"),
                   help="gemini: the Gemini API; local: an open model on this GPU (--local-model)")
    p.add_argument("--local-model", default=LOCAL_MODEL)
    p.add_argument("--quantization", choices=("auto", "none", "8bit", "4bit"), default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--review", help="tagging_review.csv from `tag_posts.py tag`")
    p.add_argument("--out", help="the review CSV with Gemini's verdicts")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=2, help="parallel requests; GEMINI_RPM paces them (default 8 a minute)")
    p.add_argument("--cache", default=None, help="reply cache (default <out>.cache.jsonl)")
    p.add_argument("--limit", type=int, default=None, help="ask for at most N new rows (a quick check)")
    args = p.parse_args(argv)
    if args.check:
        return check_key(args.model, strict=True)
    if not (args.review and args.out):
        p.error("--review and --out are required (or use --check)")
    review(args)


if __name__ == "__main__":
    sys.exit(main())
