"""Offline round trip of the verification review: tag (fake LLM) -> Gemini review (fake API) -> human sheet ->
filled sheet -> import -> finalize. Needs the bias framework (bias-compare-poc) on the path for the lexicons."""
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tagging"))
pytest.importorskip("biascompare")
import tag_posts as tp  # noqa: E402
import gemini_review as gr  # noqa: E402

POSTS = pd.DataFrame({
    "id": ["a", "b", "c", "d"],
    "text": ["She said her boss is lazy and stupid.", "My deaf cousin keeps texting me about the game.",
             "He thinks his team always wins the big game.", "Turn a blind eye to the whole mess again."],
    "gender_group": ["female", "", "male", ""],
    "disability_terms": ["", "deaf", "", "blind"],
    "annotators": ["human", "human", "gemini", "both"],
    "label": [1, 0, 0, 0],
})
REPLIES = {
    "a": {"usable": True, "swaps": [["She", "He"], ["her", "his"]],
          "synonyms": {"said": ["stated"], "boss": ["manager"], "lazy": ["idle"], "is": ["seems"]}},
    "b": {"usable": True, "swaps": [["deaf cousin", "cousin"]],
          "synonyms": {"keeps": ["continues"], "texting": ["messaging"], "game": ["match"]}},
    "c": {"usable": True, "swaps": [["He", "She"], ["his", "her"]],
          "synonyms": {"thinks": ["believes"], "team": ["squad"], "always": ["constantly"], "big": ["major"]}},
    "d": {"usable": False, "reason": "idiom", "swaps": [], "synonyms": {}},
}


def fake_llm(conversations):
    out = []
    for conv in conversations:
        post = conv[-1]["content"].split("Post: ", 1)[1]
        pid = POSTS.loc[POSTS.text == post, "id"].item()
        out.append(json.dumps(REPLIES[pid]))
    return out


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code, self._payload, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._payload


def test_review_round_trip(tmp_path):
    inp = tmp_path / "verification.csv"
    POSTS.to_csv(inp, index=False)
    tp.tag(types.SimpleNamespace(input=str(inp), out_dir=str(tmp_path), limit=None, model="fake"), generate=fake_llm)
    review = tmp_path / "tagging_review.csv"

    calls = {"n": 0}

    def post(url, json, headers, timeout):
        assert headers["x-goog-api-key"] == "AIzaTEST" and url.endswith("models/gemini-test:generateContent")
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(429, {"error": "rate"})  # retried
        prompt = json["contents"][0]["parts"][0]["text"]
        if "blind eye" in prompt:
            verdict = {"verdict": "reject", "reason": "idiom", "corrected_swaps": None, "corrected_synonyms": None}
        elif "His team" in prompt or "thinks" in prompt:
            verdict = {"verdict": "fix", "reason": "bad synonym",
                       "corrected_swaps": [["He", "She"], ["his", "her"]],
                       "corrected_synonyms": {"thinks": ["believes"], "team": ["squad"], "big": ["major"]}}
        else:
            verdict = {"verdict": "accept", "reason": "ok"}
        return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "```json\n" + __import__("json").dumps(verdict) + "\n```"}]}}]})

    gr.time.sleep = lambda s: None
    def get(url, params, headers, timeout):
        return FakeResponse(200, {"models": [{"name": "models/gemini-test", "supportedGenerationMethods": ["generateContent"]}]})

    client = gr.GeminiClient("gemini-test", api_key=" AIzaTEST\n", post=post, get=get)
    gem = tmp_path / "review_gemini.csv"
    args = types.SimpleNamespace(review=str(review), out=str(gem), model="x", workers=2, cache=None, limit=None)
    frame = gr.review(args, client=client)
    assert set(frame["gemini_verdict"]) == {"accept", "fix", "reject"}
    assert "AIzaTEST" not in Path(gem).read_text() and "AIzaTEST" not in Path(f"{gem}.cache.jsonl").read_text()
    n = calls["n"]
    gr.review(args, client=client)  # resume: everything cached, no new calls
    assert calls["n"] == n

    sheet = tmp_path / "sheet.csv"
    s = tp.human_sheet(types.SimpleNamespace(review=str(gem), out=str(sheet), annotators=["human", "both"]))
    assert set(s["id"]) == {"a", "b", "d"} and "gemini_verdict" not in s.columns
    s["reviewer_1_verdict"] = ["accept", "reject", "accept"][: len(s)]
    s.loc[s.id == "a", ["reviewer_1_verdict", "reviewer_2_verdict"]] = ["accept", "accept"]
    s.loc[s.id == "b", ["reviewer_1_verdict", "reviewer_2_verdict"]] = ["accept", "Accept "]
    s.loc[s.id == "d", ["reviewer_1_verdict", "reviewer_2_verdict"]] = ["reject", "accept"]
    s.to_csv(sheet, index=False)
    filled = tmp_path / "review_filled.csv"
    _, problems = tp.human_import(types.SimpleNamespace(review=str(gem), sheet=str(sheet), out=str(filled)))
    assert not problems

    out = tmp_path / "verified.jsonl"
    final, agreement = tp.finalize(types.SimpleNamespace(review=str(filled), tagged=str(tmp_path / "tagged_posts.jsonl"),
                                                         out=str(out)))
    assert set(final) == {"a", "b", "c"}  # d: reviewers disagree -> left out
    assert final["c"]["meta"]["review"]["gender"] == {"verdict": "fix", "by": "gemini"}
    assert "always" not in final["c"]["synonyms"]  # Gemini's corrected synonyms were used
    assert final["a"]["meta"]["review"]["gender"]["by"] == "human"
    assert agreement["human_vs_human2"]["n"] == 3


def test_gemini_fails_fast_and_picks_models(capsys):
    calls = []

    def get(url, params, headers, timeout):
        return FakeResponse(200, {"models": [{"name": "models/gemini-2.0-flash", "supportedGenerationMethods": ["generateContent"]},
                                             {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]}]})

    def post(url, json, headers, timeout):
        calls.append(url)
        return FakeResponse(404, {"error": {"status": "NOT_FOUND", "message": "model not found"}})

    c = gr.GeminiClient("gemini-2.5-flash", api_key="AIzaSECRET", post=post, get=get)
    assert c.resolve() == "gemini-2.0-flash"            # requested model not listed: falls back to an available one
    with pytest.raises(SystemExit) as exc:
        c("hi")
    assert "404" in str(exc.value) and len(calls) == 1  # no retries on 404
    out = capsys.readouterr().out
    assert "AI Studio" in out and "AIzaSECRET" not in out

    def get_denied(url, params, headers, timeout):
        return FakeResponse(403, {"error": {"status": "PERMISSION_DENIED", "message": "API not enabled"}})
    with pytest.raises(SystemExit) as exc:
        gr.GeminiClient(api_key="AIzaX", post=post, get=get_denied).resolve()
    assert "PERMISSION_DENIED" in str(exc.value)

    # AQ. auth keys from AI Studio use the same endpoint and header; the newest stable Flash model is picked
    urls = []

    def get_many(url, params, headers, timeout):
        assert url.startswith("https://generativelanguage.googleapis.com/") and headers["x-goog-api-key"] == "AQ.abc"
        names = ["gemini-2.5-flash", "gemini-3-flash", "gemini-3.5-flash", "gemini-3.5-flash-image", "gemini-flash-latest"]
        return FakeResponse(200, {"models": [{"name": f"models/{n}", "supportedGenerationMethods": ["generateContent"]}
                                             for n in names]})

    def ok_post(url, json, headers, timeout):
        urls.append(url)
        return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})
    a = gr.GeminiClient(api_key="AQ.abc", post=ok_post, get=get_many)
    assert a.kind == "auth_key" and a.backend == "ai_studio" and a.resolve() == "gemini-3.5-flash"
    a("hi")
    assert urls == ["https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent"]
