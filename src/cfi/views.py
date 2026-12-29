"""Shapes data for the HTML pages: highlighted text pieces, chart bar widths, percentages.

store.py says what is true about the data; this module only decides how to show it. Everything here is
plain Python, so the pages need no JavaScript and the logic can be tested without a browser.
"""

from cfi.labeling import SENTIMENTS


def segments(text: str, aspects: list[dict]) -> list[dict]:
    """Cut a review into pieces, each marked as praise, complaint or plain text, for highlighting.

    Returns [{"text": ..., "sentiment": "positive" | "negative" | "mixed" | None}, ...]; joined back
    together, the pieces are exactly the original text. A character covered by both a positive and a
    negative quote is "mixed". Aspects without a span (evidence not found verbatim) are ignored.
    """
    marks: list[str | None] = [None] * len(text)
    for aspect in aspects:
        if not aspect.get("span"):
            continue
        start, end = aspect["span"]
        for i in range(start, min(end, len(text))):
            marks[i] = aspect["sentiment"] if marks[i] in (None, aspect["sentiment"]) else "mixed"

    pieces: list[dict] = []
    for char, mark in zip(text, marks):
        if pieces and pieces[-1]["sentiment"] == mark:
            pieces[-1]["text"] += char
        else:
            pieces.append({"text": char, "sentiment": mark})
    return pieces


def chart_rows(topics: dict[str, dict]) -> list[dict]:
    """Rows for the praise / complaint bar chart, most-mentioned topic first.

    Bar widths are percentages of the largest single count, so the longest bar fills its side.
    Topics never mentioned are left out.
    """
    rows = [
        {"topic": topic, "positive": c["positive"], "negative": c["negative"],
         "total": c["positive"] + c["negative"]}
        for topic, c in topics.items()
        if c["positive"] + c["negative"] > 0
    ]
    rows.sort(key=lambda row: -row["total"])
    peak = max((max(row["positive"], row["negative"]) for row in rows), default=0) or 1
    for row in rows:
        row["positive_width"] = round(100 * row["positive"] / peak)
        row["negative_width"] = round(100 * row["negative"] / peak)
    return rows


def tag_diff(predicted: list[str], gold: list[str]) -> list[dict]:
    """Model tags vs gold tags, each marked "both", "model_only" (extra) or "label_only" (missed).

    Sorted by topic so the same tag lines up when the model and the label give it opposite signs.
    """
    tags = sorted(set(predicted) | set(gold), key=lambda tag: (tag[:-1], tag[-1]))
    return [
        {"tag": tag,
         "status": "both" if tag in predicted and tag in gold else "model_only" if tag in predicted else "label_only"}
        for tag in tags
    ]


def percent(part: int, total: int) -> int:
    return round(100 * part / total) if total else 0


def count_links(counts: dict[str, int]) -> list[dict]:
    """The counts behind a claim, in words, each linking to exactly the reviews it counts.

    {"service-": 8} → [{"label": "8 complaining about service", "href": "/reviews?topic=service&polarity=negative"}]
    """
    links = []
    for key, n in counts.items():
        if key == "total":
            label, href = f"{n} reviews in total", "/reviews"
        elif key in SENTIMENTS:
            label, href = f"{n} {key} reviews", f"/reviews?sentiment={key}"
        elif key.endswith("+"):
            label, href = f"{n} praising {key[:-1]}", f"/reviews?topic={key[:-1]}&polarity=positive"
        elif key.endswith("-"):
            label, href = f"{n} complaining about {key[:-1]}", f"/reviews?topic={key[:-1]}&polarity=negative"
        else:
            label, href = f"{n} about {key}", f"/reviews?topic={key}"
        links.append({"label": label, "href": href})
    return links
