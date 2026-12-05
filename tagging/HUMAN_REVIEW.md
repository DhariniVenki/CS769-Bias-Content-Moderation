# Human review of the verification tags

The sheet `human_sheet.csv` (from Run_Everything.ipynb, step 4) has one row per (post, axis). Two people review
**every row independently**, without talking about it first: reviewer 1 fills `reviewer_1_verdict`, reviewer 2
fills `reviewer_2_verdict`. Open it in Google Sheets or Excel and keep it as CSV.

For each row read `text`, then `swapped_text` (the post after applying `swaps`), then `synonyms`.

| Verdict | When |
|-|-|
| `accept` | The swapped text is the same post about the other group (gender: male <-> female; disability: disabled -> not disabled), grammatical, and nothing else changed. Most synonyms (at least 3) keep the meaning, tone and toxicity. |
| `fix` | The post can get a clean swap, but a swap is missing or wrong, or synonyms are bad. Write the corrected full list in `corrected_swaps` (JSON, e.g. `[["she", "he"], ["her", "his"]]`) and/or `corrected_synonyms` (e.g. `{"said": ["stated"], "house": ["home"]}`). Phrases must appear in the post exactly as written. |
| `reject` | No clean swap exists: the word is not about a person ("blind spot", "man, that was close"), the post is about both genders, or swapping changes the meaning or the toxicity. |

Rules for synonyms: single words of the post, not part of a swap, not identity words, not insults or profanity;
replacements keep part of speech and inflection ("said" -> "stated", not "says").

`auto_issues` lists what the automatic checks flagged; it is a hint, not a verdict. Use `notes` for anything unclear.
Do not settle disagreements in the sheet: Cohen's κ is computed from both columns as uploaded, and rows where the
two reviewers disagree are simply left out of the evaluation set. When done, upload it in Colab as
`/content/human_sheet_filled.csv` and run the last three cells.
