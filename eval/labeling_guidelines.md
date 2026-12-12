# Labeling guidelines: sentiment and topics

These rules define the gold labels used to evaluate the LLM extraction. The same definitions
will be given to the model, so any change here must be reflected in the prompt.

## General rules

- Label the text as written. Ignore the star rating (it is hidden on purpose) and do not
  guess what the reviewer "probably meant" beyond the words.
- Label blind: never look at model outputs before finishing your labels.
- Interpret sarcasm and dialect by intended meaning (e.g. "لازم تبيع عشيرتك حتى تاكل" = very expensive).
- If you hesitate, pick the best label and mark `unsure`. Hard cases are useful for error analysis.

## 1. Overall sentiment

One label per review: `positive`, `negative`, or `neutral`. Label polarity, not intensity.

| Label | Definition | Examples |
|---|---|---|
| `positive` | Overall approval, even mild or short | "جيد"<br>"رائع"<br>"لقمة هنية"<br>"يبدو جيدا" |
| `negative` | Overall disapproval, even mild | "غالي واكله عادي"<br>"مكان مزدحم وصغير"<br>"خراة" |
| `neutral` | No opinion about the business, or explicitly average with no praise or criticism | prayer text (1436), "وسط"<br>"عادي" |

Mixed reviews: label the reviewer's overall verdict, usually stated in the conclusion or
dominating the text (1651: complains about crowding but "من الذ المطاعم" = `positive`).
Praise followed by a complaint (joined by "بس" or "لكن") is `positive`, even when the complaint is
strong, unless the reviewer states an overall negative verdict (won't return, not recommended, or the
complaint is the conclusion). Example: 1462, good but slow, is `positive`.
The mix itself is captured by topic labels below.

## 2. Topics with sentiment

Tag every topic the reviewer expresses an opinion about, each with `+` (positive) or `-` (negative).

| Topic | Covers | Examples |
|---|---|---|
| `food` | Taste, quality, freshness, portions, healthiness, specific dishes | "الشاورمات غير صحيه"<br>"منووشة مميزة" |
| `price` | Cost, value for money | "غالي جدا"<br>"أرخص سعر في بيروت" |
| `service` | Staff attitude, politeness, hospitality, order accuracy | "المعامله سيئه"<br>"الخدمة أكثر من رائعة" |
| `speed` | Waiting time, delays, fast or slow service | "الطلبات تتاخر كثيرا" |
| `place` | Specific physical attributes: seating, space, crowding, noise, ambiance, decor, view, location | "صجة وعجقة"<br>"المكان ليس واسع" |
| `cleanliness` | Hygiene of food, place, or staff | "من انضف المحلات" |
| `variety` | Range of menu options | "كل انواع الاكل متوفرة" |
| `other` | A specific aspect not listed above (delivery, parking, hours...) | |

Rules:

- No topic for generic praise or criticism: "رائع" or "مطعم ممتاز" or "سيء جدا" get an empty topic field.
  `other` is only for a *specific* aspect missing from the list.
- Phrases such as "مكان جميل" or "مكان حلو" or "مطعم جميل" praise the restaurant as a whole: they are generic
  (no topic), even though they contain "مكان". Use `place` only when a specific physical attribute is
  judged ("المكان ضيق" or "جلسة حلوة" or "ديكور جميل").
- The word "طيب" means tasty: it is `food+` even when it stands alone or describes the restaurant
  ("طيب" alone, "طيب وممتاز" or "مطعم طيب"), unlike generic praise such as "رائع" or "ممتاز" or
  "مطعم ممتاز".
- An aspect judged as only average ("الاكل عادي" or "مش واو") gets no topic, since topics are only `+` or `-`.
  It can still make the overall sentiment neutral or negative. Exception: acceptable or reasonable
  prices ("اسعار مقبولة" or "اسعار معقولة") mean affordable and are `price+`.
- No topic for factual mentions without opinion ("له أكثر من فرع").
- Time-related complaints are `speed`, not `service`.
- The same topic can appear with both signs (1652: food praised overall, kebab seasoning criticized = `food+;food-`).
- A topic can disagree with overall sentiment (1651: `positive` overall with `place-`).
- `other` takes a sign like any topic (`other+` / `other-`). Write the actual aspect in
  `notes` (e.g. "delivery") so recurring ones can become new topics.
- An aspect can map to a listed topic plus `other`: "ديلفري سريع ومرتب" = `speed+;other+` (notes: delivery).

## Format in the labeling sheet

| Column | Values |
|---|---|
| `sentiment` | `positive`, `negative`, `neutral` |
| `topics` | `;`-separated `topic+` / `topic-`, e.g. `food+;price-`. Empty if none |
| `unsure` | `1` if hesitant, else empty |
| `notes` | Optional free text |
