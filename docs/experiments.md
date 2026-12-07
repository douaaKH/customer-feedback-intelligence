# Experiment log

Chronological record of decisions, experiments, results, and what was learned. Metrics come from
`eval/results/*.json`. All scores below are on the **dev split** (102 reviews) unless stated otherwise;
the test split is untouched until the final run.

## 0. Setup

### Data

- OCLAR: 3,916 Lebanese Arabic reviews (Google Maps, Zomato) with 1-5 star ratings.
- Scope: one business, **Barbar** (256 reviews), to iterate quickly before scaling.
- Exploration (`notebooks/01_explore_barbar.ipynb`):
  - **Imbalanced**: 79% rated 4-5, 9% rated 1-2.
  - **Very short**: median 4 words, 45% have 3 words or fewer; ~8.8k characters in total.
  - **Noisy ratings**: "جيد" (good) appears with every rating from 1 to 5; "رائع" (wonderful) is rated 1.
  - **Language**: almost entirely Arabic script (MSA, Lebanese and other dialects), 3 reviews mix in English, no Arabizi.

### Gold labels

Because star ratings contradict the text, they cannot serve as ground truth. Instead:

- Written [labeling guidelines](../eval/labeling_guidelines.md): 3 overall sentiment classes
  (positive / negative / neutral) and a fixed list of 8 topics, each tagged with `+` or `-`.
  "Mixed" is derived from topic signs rather than being a 4th class (too few examples to measure).
- All 256 reviews labeled by hand, **blind** to ratings and model outputs, in shuffled order.
- Fixed **dev / test split** (102 / 154), stratified by rating group so both contain low-rated reviews.
  Prompts are iterated on dev only; test is scored once at the end.
- Labels are versioned by `review_id` (`eval/barbar_gold.csv`); review text stays out of git.

### Method

- Zero-shot LLM extraction, one call per review, JSON output validated in code
  (`src/cfi/extract.py`). Provider-agnostic client over OpenAI-compatible APIs (`src/cfi/llm.py`).
- Model: `gemini-3.5-flash-lite` (Gemini free tier: ~15 requests/min, ~500/day; Flash's ~20/day
  is too low for one call per review).
- Every response is cached, keyed by model + prompt + review + parameters, so experiments are
  reproducible and re-scoring is free.
- Each aspect must quote its **evidence** verbatim from the review; the quote is checked against the
  review text to detect paraphrased or invented evidence.

### Metrics

- **Sentiment**: macro-F1 (each class weighted equally) as headline, because accuracy rewards the
  majority class. Per-class precision / recall and the confusion matrix for diagnosis.
- **Topics**: micro-F1 over (review, topic, sign) tags as headline; macro-F1 over topics with at least
  5 gold tags; per-topic precision / recall for diagnosis.
- **Baselines**: star rating mapped to a label (4-5 positive, 3 neutral, 1-2 negative), and
  "always positive".

## 1. Prompt v1: zero-shot baseline

[`prompts/extract_v1.md`](../prompts/extract_v1.md): label definitions copied from the guidelines,
rules against over-tagging ("generic praise has no aspects"), JSON output.

| Sentiment | Accuracy | Macro-F1 |
|---|---|---|
| **LLM v1** | 0.95 | **0.89** |
| Star rating | | 0.48 |
| Always positive | | 0.30 |

| Topics | Precision | Recall | F1 |
|---|---|---|---|
| With sign (micro) | 0.87 | 0.92 | 0.90 |
| Macro over 6 topics | | | 0.88 |

- Topic F1 is identical with and without the sign: **when the model finds a topic, it always gets the
  sign right**; all errors are about which topics are detected.
- 93% of reviews with no gold topic were correctly left empty.
- 0 / 100 evidence quotes failed the verbatim check. 2 reviews broke the schema by giving a topic a
  `neutral` sentiment.

Scores above are after the label corrections below. Against the original labels v1 scored 0.85
sentiment macro-F1 and 0.89 topic F1.

### Error analysis (21 disagreements)

1. **Mixed reviews became `neutral`** (1452, 1462, 1509): "good but slow" was split down the middle
   instead of labeled with the reviewer's overall verdict.
2. **"مكان جميل" (nice place) tagged as `place`** (5 reviews, `place` precision 0.60). In Arabic
   "مكان" can mean the restaurant as a whole. This was a **gap in the guidelines**, not only a model error.
3. **Variety absorbed into food** (`variety` recall 0.57): "اكل متنوع" (diverse food) tagged `food`.
4. **Dialect and very short phrases**: "لقمة هنية" (tasty bite) read as neutral.
5. **Some errors were in the gold labels.**

### Decisions

- Guidelines: generic praise of the place ("مكان جميل", "مطعم جميل") gets no topic; `place` is only for
  specific physical attributes. Existing labels already followed this rule, so no relabeling.
- Label corrections, made only where a label contradicted the guidelines, never to match the model:
  1604 gained `cleanliness+` ("طعام نضيف"); 1546 and 1586 changed to `neutral` (no opinion /
  unintelligible). 1490 kept `price-` (the labeler reads the first word as a typo for "غالي").
- Prompt changes go into a new version; v1 stays frozen as the baseline.

## 2. Prompt v2: targeted rules

[`prompts/extract_v2.md`](../prompts/extract_v2.md) = v1 plus five changes, each tied to an error pattern:

1. Mixed reviews are never `neutral`: pick the overall verdict.
2. Generic "nice place" praise is not `place`.
3. Many options or diverse food is `variety`, not `food`.
4. Aspect sentiment is only positive or negative: omit topics mentioned without an opinion.
5. Generic praise stays generic even when other aspects are judged ("great but expensive" = `price` only).

| | v1 | v2 |
|---|---|---|
| Sentiment macro-F1 | 0.89 | 0.87 |
| Sentiment accuracy | 0.95 | 0.94 |
| Topic F1 (with sign) | 0.90 | 0.92 |
| Topic macro-F1 (6 topics) | 0.88 | 0.92 |
| `place` precision | 0.60 | 0.89 |
| `variety` recall | 0.57 | 0.86 |
| Exact topic match per review | 0.84 | 0.88 |
| Reviews with schema problems | 2 | 1 |
| Evidence not found verbatim | 0 / 100 | 1 / 92 |

### What the changes fixed

- Mixed reviews 1452 and 1462 now get the correct verdict.
- "Nice place" over-tagging is gone except for 1426.
- Variety is now found in 1597 and 1620 (still missed in 1629).
- Over-tagging from generic praise (1473 "رائع بس اسعاره غالیه", 1478 "ما عاد بربر متل قبل") is gone.

### What the changes broke

- **Over-correction on mixed reviews**: forced to pick a side, the model now tends to side with the
  complaint. 1596 ("مطعم جميل بس ابعد عن الكول سلو", positive) became `negative`, as did 1509
  (positive, marked unsure). Negative precision fell from 1.00 to 0.70 while recall rose to 1.00.
- **Mild one-word praise read as neutral**: "مقنع" (1459) and "ظريف" (1463), both correct in v1. The
  new emphasis on "neutral = explicitly average" likely made the model read mild praise as average.
- 1450 still produced `neutral` topic sentiments (dropped by validation, so its final labels were correct).

### Other observations

- The single evidence failure (1481) is not invented: the model wrote "وخدمه" where the review has
  "وخدمة", silently normalizing ة to ه. The exact-match check cannot tell such harmless spelling
  changes from fabrication, which motivates a normalized comparison.
- Topics clearly improved. The sentiment drop is 1-2 reviews, which may be within run-to-run noise:
  the model is not deterministic, and the same prompt run twice can flip borderline reviews.

## 3. Evaluation upgrades: evidence levels and confidence intervals

No new LLM calls: v1 and v2 were re-scored from their saved outputs.

**Evidence check with three levels** (`src/cfi/evaluate.py`, `src/cfi/text.py`). Each quote is
classified as `exact`, `normalized` (matches only after unifying Arabic spelling variants such as
ة/ه, alef forms, ى/ی/ي, diacritics, tatweel) or `not_found`. Only `not_found` counts as invented.
Normalization is applied to both strings at comparison time; stored text and model input are unchanged.
Counts include quotes from aspects later dropped by schema validation.

| | Exact | Spelling variant only | Not found |
|---|---|---|---|
| v1 | 102 | 0 | 0 |
| v2 | 93 | 1 (1481: "وخدمه" for "وخدمة") | 0 |

Neither prompt invented a single evidence quote.

**95% bootstrap intervals.** The 102 dev reviews are resampled with replacement 1,000 times and the
metric recomputed on each resample, estimating how much the score depends on which reviews happen to
be in the dev set. The split itself does not change.

| | Sentiment macro-F1 | Topic F1 (with sign) |
|---|---|---|
| v1 | 0.89 [0.77, 0.97] | 0.90 [0.84, 0.94] |
| v2 | 0.87 [0.74, 0.96] | 0.92 [0.87, 0.96] |

- The sentiment intervals are wide (about ±0.10) because only 7 dev reviews are negative and 10 neutral:
  a few reviews move macro-F1 a lot. The 0.02 v1 → v2 drop is far inside both intervals, so **it is
  not evidence that v2 is worse at sentiment**.
- The topic intervals are narrower (more tags to average over) and v2's sits slightly higher, but they
  still overlap: v2 is probably better at topics, not proven.
- Reading the error patterns remains more informative than the scores at this sample size.

### Next

1. Measure run-to-run variation (3 runs per prompt) to know which v1 → v2 differences are real.
2. v3 with a few labeled examples (from other OCLAR businesses, so neither split is contaminated),
   targeting the judgment errors that rules did not fix: mixed-review verdicts and mild praise.
