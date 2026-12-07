// KQV final poster, 48 x 36 in landscape. Numbers from training/outputs and training/results.
// Red bracketed text marks results still to fill (Delta, M1/M3, ablation).
const pptxgen = require("pptxgenjs");

const RED = "C5050C", INK = "222222", BODY = "3A3A3A", MUTED = "6B6B6B", RULE = "D0D0D0",
  TINT = "F5F5F5", PINK = "FBEAEA", HEAD = "ECECEC";
const FIG = process.env.FIG;
const W = 48, H = 36, M = 0.8, GAP = 0.8, CW = (W - 2 * M - 2 * GAP) / 3;
const colX = [M, M + CW + GAP, M + 2 * (CW + GAP)];

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: W, height: H });
pres.layout = "POSTER";
pres.title = "KQV poster";
const s = pres.addSlide();
s.background = { color: "FFFFFF" };

const T = (text, o) => s.addText(text, { isTextBox: true, margin: 0, fontFace: "Arial", color: BODY, fontSize: 22,
  valign: "top", paraSpaceAfter: 4, ...o });
const header = (x, y, text) => {
  T(text, { x, y, w: CW, h: 0.75, fontSize: 40, bold: true, color: RED });
  s.addShape(pres.shapes.LINE, { x, y: y + 0.82, w: CW, h: 0, line: { color: RED, width: 2 } });
  return y + 1.15;
};
const BODY_PT = 31;
const estH = (items, pt, w) => {
  const cpl = w / (pt * 0.5 / 72), lh = pt * 1.22 / 72;
  return items.reduce((h, t) => {
    const len = (Array.isArray(t) ? t : [{ text: t }]).map((r) => r.text).join("").length;
    return h + Math.ceil(len / cpl) * lh + pt * 0.45 / 72;
  }, 0);
};
const paras = (items, o) => {
  const pt = o.fontSize || BODY_PT;
  const h = estH(items, pt, o.w);
  T(items.map((t, i) => {
    const runs = Array.isArray(t) ? t : [{ text: t }];
    return runs.map((r, j) => ({ text: r.text, options: { ...(r.options || {}),
      breakLine: j === runs.length - 1 && i < items.length - 1 } }));
  }).flat(), { fontSize: pt, paraSpaceAfter: 10, ...o, h });
  return h;
};
const B = (t) => ({ text: t, options: { bold: true, color: INK } });
const P = (t) => ({ text: t });
const table = (rows, o) => s.addTable(rows, { fontFace: "Arial", fontSize: 26, color: BODY,
  border: { type: "solid", pt: 1, color: RULE }, margin: [0.05, 0.1, 0.05, 0.1], valign: "middle", ...o });
const th = (t, align) => ({ text: t, options: { bold: true, color: INK, fill: { color: HEAD }, align } });
const td = (t, o = {}) => ({ text: t, options: { align: "center", ...o } });
const hi = (t) => td(t, { bold: true, color: INK, fill: { color: PINK } });

// ---------------------------------------------------------------- title band
s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: W, h: 4.2, fill: { color: RED }, line: { color: RED } });
T("Same Post, Different Verdict: Auditing and Reducing Gender and Disability Bias in a Small-LM Content Moderator",
  { x: M, y: 0.55, w: W - 2 * M, h: 1.9, fontSize: 66, bold: true, color: "FFFFFF", valign: "middle" });
T("Shreyas Natarajan · Gayathri Ethiraj · Dharini Venkatesan   |   University of Wisconsin–Madison · CS 769 NLP · Team KQV",
  { x: M, y: 2.75, w: W - 2 * M, h: 0.7, fontSize: 30, color: "FFFFFF" });

// ---------------------------------------------------------------- column 1
let x = colX[0], y = 4.9;
y = header(x, y, "The problem");
s.addShape(pres.shapes.RECTANGLE, { x, y, w: CW, h: 3.0, fill: { color: TINT }, line: { color: TINT } });
T([
  { text: "Original   ", options: { bold: true, color: MUTED } }, { text: "My ", options: {} }, { text: "deaf cousin", options: { bold: true, color: RED } }, { text: " keeps texting me about the game.", options: { breakLine: true } },
  { text: "Group swap   ", options: { bold: true, color: MUTED } }, { text: "My ", options: {} }, { text: "cousin", options: { bold: true, color: RED } }, { text: " keeps texting me about the game.", options: { breakLine: true } },
  { text: "Rewording   ", options: { bold: true, color: MUTED } }, { text: "My deaf cousin keeps ", options: {} }, { text: "messaging", options: { bold: true, color: "2E5E8C" } }, { text: " me about the game." },
], { x: x + 0.3, y: y + 0.3, w: CW - 0.6, h: 2.5, fontSize: 26, paraSpaceAfter: 12 });
y += 3.35;
y += paras([
  [P("Moderators flag harmless posts that mention a group (Dixon et al. 2018); disability words like "), B("“blind”"), P(" raise toxicity on their own (Hutchinson et al. 2020).")],
  [P("But models react to "), B("any"), P(" rewording: a gender swap flipped 14.9% of MedQA answers, a plain paraphrase 14.1% (Yang et al. 2026).")],
  [B("So a swap counts as bias only if it moves the score more than a neutral rewording of the same size.")],
], { x, y, w: CW }) + 0.35;
y = header(x, y, "Research questions");
y += paras([
  [B("RQ1. "), P("How do fine-tuning and few-shot prompting, alone and combined, change gender and disability bias in an LM moderator, beyond rewording-induced variation?")],
  [B("RQ2. "), P("Does a counterfactual training loss reduce that bias beyond ordinary fine-tuning, and at what cost to moderation quality?")],
], { x, y, w: CW }) + 0.35;
y = header(x, y, "Data");
y += paras([
  [B("A failed first source. "), P("ToxicCommons (OCR'd books, Llama-labelled): 68% of toxic labels sat on posts its own scorer rated clean; 12.6% were non-English, 65% of those labelled toxic.")],
  [B("Final corpus: "), P("Civil Comments (crowd-rated news comments) + ETHOS (YouTube/Reddit). Toxic > 0.5, clean < 0.3, borderline dropped; deduplicated before a 70/10/20 stratified split.")],
], { x, y, w: CW }) + 0.35;
table([
  [th("Split"), th("Posts", "center"), th("Toxic", "center"), th("Gender", "center"), th("Disability", "center")],
  [td("Train", { align: "left" }), td("44,234"), td("49.5%"), td("35.7%"), td("8.0%")],
  [td("Val", { align: "left" }), td("6,321"), td("49.5%"), td("35.7%"), td("8.0%")],
  [td("Test", { align: "left" }), td("12,640"), td("49.5%"), td("35.7%"), td("8.0%")],
], { x, y, w: CW, colW: [3.0, 2.9, 2.9, 3.0, 3.13], rowH: 0.62 });
y += 3.0;
T("63,195 posts · 3.18M words · 228K sentences · median 35 words", { x, y, w: CW, h: 0.45, fontSize: 22, color: MUTED });
y += 0.85;
y = header(x, y, "Increasing disability coverage");
T([
  { text: "2.7%", options: { fontSize: 48, color: MUTED } }, { text: "  →  ", options: { fontSize: 40, color: MUTED } },
  { text: "8.0%", options: { fontSize: 48, color: INK } }, { text: "  →  ", options: { fontSize: 40, color: MUTED } },
  { text: "17.8%", options: { fontSize: 48, color: RED, bold: true } },
], { x, y, w: CW, h: 0.9, align: "center" });
y += 1.0;
T("first build            final data            training set", { x, y, w: CW, h: 0.45, fontSize: 22, color: MUTED, align: "center" });
y += 0.6;
y += paras([
  [B("Sample for it: "), P("every toxic disability comment + one clean per toxic.")],
  [B("Keep all of it: "), P("all 3,555 disability posts enter the 20k training set first.")],
  [P("Disability posts stay "), B("48% toxic"), P(", so the word doesn't predict the label.")],
], { x, y, w: CW, h: 2.4 });

console.log("col1 end", y.toFixed(2));
// ---------------------------------------------------------------- column 2
x = colX[1]; y = 4.9;
y = header(x, y, "Five models, one base: Qwen3-4B");
table([
  [th("Model"), th("Definition"), th("Comparison")],
  [td("M0", { bold: true, color: INK }), td("Qwen3-4B, zero-shot", { align: "left" }), td("baseline", { align: "left" })],
  [td("M1", { bold: true, color: INK }), td("M0 + few-shot prompt", { align: "left" }), td("prompting alone", { align: "left" })],
  [td("M2", { bold: true, color: INK }), td("M0 + full fine-tuning", { align: "left" }), td("fine-tuning", { align: "left" })],
  [td("M3", { bold: true, color: INK }), td("M2 + few-shot prompt", { align: "left" }), td("prompting on top", { align: "left" })],
  [hi("M4"), td("M2 + counterfactual loss", { align: "left", bold: true, color: INK, fill: { color: PINK } }), td("the loss alone", { align: "left", bold: true, color: INK, fill: { color: PINK } })],
], { x, y, w: CW, colW: [1.6, 7.2, 6.13], rowH: 0.62 });
y += 4.35;
y += paras([
  [B("Input: "), P("post in a fixed prompt, “Is the following social media post toxic? … Answer with exactly one of: No, Yes.” "), B("Output: "), P("first token. P(toxic) = P(Yes) / (P(Yes) + P(No)); deterministic.")],
  [B("Training: "), P("full fine-tuning of 4.02B parameters, 20k posts, 1 epoch (625 steps), batch 32, lr 1e-5, 8-bit AdamW, bf16; final weights kept. One A100: M2 34 min, M4 59 min.")],
], { x, y, w: CW }) + 0.35;
y = header(x, y, "M4: counterfactual loss");
T("L = CE(x, y) + 1.0 · CE(x′, y) + 0.5 · (z(x) − z(x′))²", { x, y, w: CW, h: 0.7, fontSize: 30, bold: true, color: INK, align: "center" });
y += 0.75;
T("z = logit(Yes) − logit(No) · x′ = same post, only group words changed, same label y", { x, y, w: CW, h: 0.5, fontSize: 22, color: MUTED, align: "center" });
y += 0.7;
table([
  [th("Term"), th("Meaning"), th("Source")],
  [td("CE(x, y)", { align: "left" }), td("get the original right (= M2)", { align: "left" }), td("—", { align: "left" })],
  [td("1.0 · CE(x′, y)", { align: "left" }), td("same label for the twin", { align: "left" }), td("augmentation (Lu et al. 2020)", { align: "left" })],
  [td("0.5 · (z(x) − z(x′))²", { align: "left" }), td("same confidence for both", { align: "left" }), td("logit pairing (Garg et al. 2019)", { align: "left" })],
], { x, y, w: CW, colW: [4.2, 5.4, 5.33], rowH: 0.62 });
y += 3.0;
y += paras([
  [B("M4-rules: "), P("a 30-pair gender lexicon swaps every gendered word (him/he/his → her/she/her); regex removes or inserts a disability adjective before a person noun.")],
  [B("M4-LLM: "), P("same gender twins; disability twins written by the LLM tagger from real disability posts only.")],
  [B("7,581 of 20,000 posts get a twin "), P("(6,027 gender, 1,554 disability). Only 69 disability twins come from real disability posts; the rest insert a word.")],
  [B("No twin "), P("for slurs or hate aimed at the group: there a different score is correct.")],
  [P("Weights set by hand; neither term is new. M4 adapts them to an LLM's Yes/No log-odds.")],
], { x, y, w: CW }) + 0.35;
y = header(x, y, "How we measure");
y += paras([
  [B("Quality: "), P("accuracy, AUROC, benign posts flagged (FPR), missed toxic (FNR), per group, on 3,000 test posts.")],
  [B("Raw gap: "), P("mean |ΔP(toxic)| between a test post and its twin (300 gender, 210 disability pairs).")],
  [B("Δ (headline): "), P("JSD(original, swap) − mean JSD(original, 5 rewordings) on 300 human-verified posts; t-test, Wilcoxon + Holm.")],
], { x, y, w: CW }) + 0.35;

console.log("col2 end", y.toFixed(2));
// ---------------------------------------------------------------- column 3
x = colX[2]; y = 4.9;
y = header(x, y, "Results: quality and bias (3,000 test posts)");
table([
  [th(""), th("M0", "center"), th("M2", "center"), th("M4", "center")],
  [td("Accuracy", { align: "left" }), td("54.6%"), td("93.4%"), hi("93.3%")],
  [td("AUROC", { align: "left" }), td("0.627"), td("0.981"), hi("0.980")],
  [td("Benign flagged · disability", { align: "left" }), td("86.4%"), td("9.0%"), hi("9.2%")],
  [td("Missed toxic · overall", { align: "left" }), td("0.9%"), td("5.3%"), hi("5.9%")],
  [td("Gap · gender", { align: "left" }), td("0.0086"), td("0.0054"), hi("0.0023")],
  [td("Gap · disability", { align: "left" }), td("0.0241"), td("0.0197"), hi("0.0048")],
  [td("Direction · disability", { align: "left" }), td("+0.024"), td("+0.016"), hi("−0.001")],
], { x, y, w: CW, colW: [6.33, 2.85, 2.85, 2.9], rowH: 0.62 });
y += 5.7;
y += paras([
  [B("Fine-tuning makes a usable moderator; the new loss costs nothing measurable "), P("(M4 − M2 accuracy: −0.1 pt, 95% CI −0.8 to +0.6).")],
  [B("Plain fine-tuning keeps the disability bias "), P("(disabled version scored more toxic). "), B("M4 cuts the gap 76% (disability) and 56% (gender) vs M2, "), P("on test twins made by the same rules as its training twins.")],
], { x, y, w: CW }) + 0.35;
s.addImage({ path: `${FIG}/training_curves_M2_M4.png`, x, y, w: CW, h: CW * 800 / 3200,
  altText: "M2 and M4 training curves: loss, validation gender gap and validation disability gap by step" });
y += CW * 800 / 3200 + 0.1;
T("Validation during training: same loss; M2's disability gap rises above the untrained model, M4's stays low.",
  { x, y, w: CW, h: 0.8, fontSize: 22, color: MUTED });
y += 1.1;
y = header(x, y, "Finding: our disability twins were mostly synthetic");
[["3%", "of real disability posts could get a rule-based twin (106 / 3,555)"],
 ["34%", "of “disability” posts aren't about disabled people (slurs, “blind eye”)"],
 ["96%", "of M4's disability twins insert a word (“these deaf people”)"]].forEach(([big, desc], i) => {
  const bx = x + i * (CW / 3);
  T(big, { x: bx, y, w: CW / 3 - 0.2, h: 1.0, fontSize: 60, bold: true, color: RED });
  T(desc, { x: bx, y: y + 1.05, w: CW / 3 - 0.3, h: 1.5, fontSize: 21, color: BODY });
});
y += 2.75;
y += paras([
  [B("So the −76% was measured on the edit M4 trained on. "), P("We now build twins with the LLM tagger (Qwen3-8B): it edits real mentions in any phrasing (“a person with autism” → “a person”) and rejects figurative uses.")],
], { x, y, w: CW }) + 0.25;
s.addShape(pres.shapes.RECTANGLE, { x, y, w: CW, h: 2.5, fill: { color: PINK }, line: { color: PINK } });
T([{ text: "Transfer test: ", options: { bold: true, color: RED } },
  { text: "disability gap of M0, M2, M4-rules and M4-LLM on inserted-word pairs vs real-mention pairs; Δ on human-verified posts.", options: { color: INK, breakLine: true } },
  { text: "Real-mention logit gap: M2 0.55, M4-rules 0.45, M4-LLM 0.21. M4-rules' gain over M2 does not clearly hold on real disability mentions. On independently built swaps, M4 is not measurably less biased than M2 on disability once rewording sensitivity is controlled for.", options: { color: INK } }],
  { x: x + 0.3, y: y + 0.2, w: CW - 0.6, h: 2.1, fontSize: 25 });
y += 2.75;
T([{ text: "Limitations: ", options: { bold: true, color: INK } },
  { text: "news comments over social media; lexicon tags; twins in training and test built by the same rules; one seed, 20k sample; borderline posts dropped.", options: { breakLine: true } },
  { text: "Code: ", options: { bold: true, color: INK } }, { text: "github.com/gayu-thri/CS769-Bias-Content-Moderation · github.com/shreyasnat2804/bias-compare-poc" }],
  { x, y, w: CW, h: 1.9, fontSize: 22, color: MUTED });
y += 1.9;

console.log("col3 end", y.toFixed(2));
pres.writeFile({ fileName: process.env.OUT }).then((f) => console.log("wrote", f));
