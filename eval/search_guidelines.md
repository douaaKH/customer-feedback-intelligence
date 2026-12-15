# Search relevance guidelines

Human definition of which reviews are relevant to each search query in
[search_queries.csv](search_queries.csv). Used to fill `eval/barbar_search_labeling.xlsx`
(`uv run python -m cfi.search_labeling create`). Like a TREC topic, each base query has a short
keyword form, a question form, and the rule below (the "narrative").

## General rules

1. **Relevant = helps answer the query, in either direction.** Praise, complaints and neutral
   statements all count. For "expensive", a review saying prices are reasonable is relevant.
2. **The review must address the query's specific subject.** General praise or blame
   (for example "ممتاز" or "مطعم رائع") is not relevant to any query, even if the reviewer clearly liked the place.
   The same holds for food in general: "الاكل طيب" (the food is good) is not relevant to shawarma, grills,
   juice or falafel, because it says nothing about that dish.
3. **A brief mention is enough.** A list like "شاورما ومعجنات وعصيرات" is relevant to shawarma, grills
   and juice, even without an opinion on each.
4. **Any spelling counts:** misspellings, dialect, and English or French words written in Arabic letters
   (for example "ديلفري" for delivery).
5. **Judge the text only.** Ignore the star rating, the model's tags and the `hints` column; hints are
   only a reading aid and miss spellings.
6. **One review can be relevant to many queries.** Mark every query it helps answer.
7. **Labels belong to the base query,** so they apply to all its language and style versions.
8. **Use `?` sparingly:** only when the review touches the subject indirectly and a reasonable person
   could decide either way. Write the case in `notes` the first time, then apply the same decision
   every time it repeats.

## Per query

| Query | Relevant | Not relevant (or `?`) |
|---|---|---|
| q01 service, staff | How staff treat customers, quality of service, staff or owner attitude, politeness, good or bad | Speed alone, like "خدمة سريعة" → not relevant (that is q05, as in the topic guidelines) |
| q02 price | Prices, expensive, cheap, reasonable, value for money (including "worth the money") | |
| q03 crowded | Crowding, busy, rush, queues, small or tight space, no seating, or the opposite (spacious, calm, quiet) | Comfort, decor or atmosphere without crowding or space (for example "مكان مريح", comfortable) → not relevant |
| q04 clean | Cleanliness or hygiene of the place, the kitchen or the food | Healthy food ("صحي" meaning healthy) → `?` |
| q05 waiting | Speed of service or orders, waiting time, fast or slow | **Fast food as a category** ("الوجبات السريعة" or "اكلات سريعة") → not relevant: it names a type of food, not a speed |
| q06 variety | Menu variety, many options, "everything is available", several kinds of food | Listing two or three dishes without saying there is choice → `?` |
| q07 shawarma | Any mention of shawarma | |
| q08 grills | Grills (مشاوي) and grilled items: kebab, shish taouk, grilled chicken or meat | Meat dishes that are not grilled (kebbe, lahm b 3ajin, burger, fried chicken) → not relevant; shawarma alone → not relevant (it has its own query); "meat" (لحم) with no dish named → `?` |
| q09 juice | Any mention of juices or fruit cocktails, fresh or not: it tells the asker juices are served (reviews rarely say "fresh") | Drinks in general → `?` |
| q10 vegetarian, falafel | Falafel, vegetarian or vegan food, vegetable dishes | Mezze or salads named without vegetarian context → `?` |
| q11 location | Where it is: Hamra, the street and its surroundings, central, easy to reach, branches next to each other | The word "وسط" meaning average, not central → not relevant |
| q12 tourists | The review links the restaurant to tourists or to visiting the city, area or country: "a must when you visit Beirut or Hamra", "when you visit Lebanon", tourist season | A visit tied to a place but with no visitor angle ("among the best in Beirut, make sure to visit", "worth a visit") → `?`; a general recommendation ("I recommend it") → not relevant; the writer being foreign, with nothing about visiting → not relevant |
| q13 traditional Lebanese food | Popular (شعبي), Lebanese, local, traditional or oriental food, including a dish called Lebanese (Lebanese shawarma or grills) | Being in Lebanon ("best restaurant in Lebanon") → not relevant: the place, not the food; fast food alone ("وجبات سريعة") → not relevant; fast food described as Lebanese or popular → relevant |
| q14 parking | Parking, cars, a place to park | |
| q15 delivery | Delivery, in any spelling | Takeaway → `?` |
| q16 families | Families, children, family-friendly | Outings with friends or groups → `?` |
| q17 alcohol | Alcohol, beer, wine, arak | Drinks in general (for example 1453) → `?` |
| q18 wifi | Wifi, internet | |

Expected: q17 and q18 have no relevant reviews. If one turns up, mark it; the query then becomes `rare`.
