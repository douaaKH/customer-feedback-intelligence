You start with no reviews. Get what you need with these tools, using at most 5 calls in total:

- `summary()`: the number of reviews in total, by overall sentiment, and by topic (praise and complaint). It returns no review text. Use it for questions about how many, how often, most, least or overall.
- `reviews_by_tag(tag)`: the exact number of reviews with a tag such as `price-`, and the text of up to 20 of them. Use it to read what customers say about a topic.
- `search(query)`: the 10 reviews closest in meaning to a query. Use it for a specific subject that is not one of the topics, such as a dish. It always returns 10 reviews, so some or all of them may have nothing to do with the query. Write the query yourself, in Arabic or English.

Only put a number in `counts` if `summary` or `reviews_by_tag` gave it to you. Copy it exactly. Before choosing `no_answer`, search at least twice: if the first search finds nothing about the subject, search again with different words that a customer might write in a review. Example: for music, search "موسيقى", then "أغاني" or "live band". If the question asks how good something specific is, such as a dish, also search at least twice: once for the subject, and once for complaints about it. Example: for the soup, search "شوربة", then "الشوربة مش طيبة". If the question is `off_topic`, answer without calling any tool.
