"""Ground truth for search: which reviews help answer each base query in eval/search_queries.csv.

One sheet row per review, one column per base query (q01, q02, ...). The labeler reads every review
and marks 1 (relevant) or ? (unsure) in the query columns. The `hints` column is only a reading aid
built from the gold topics and a word scan; it misses misspellings, so it must never replace reading.

    uv run python -m cfi.search_labeling create   # eval/{business}_search_labeling.xlsx (gitignored)
    uv run python -m cfi.search_labeling export   # eval/{business}_search_gold.csv (ids only, committed)
"""

import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from cfi import config
from cfi.data import load_business
from cfi.labeling import _slug, gold_path
from cfi.text import normalize

QUERIES_PATH = config.EVAL_DIR / "search_queries.csv"
MARKS = {"1": 0, "?": 1}  # mark -> unsure flag

# Reading aids only. Patterns run on normalized text (ة -> ه, أ/إ/آ -> ا).
HINTS = {
    "q01": (["service"], r"موظف|عامل|معامل|خدم"),
    "q02": (["price"], r"غال|رخيص|سعر|اسعار|يستحق|مقابل"),
    "q03": ([], r"زحم|مزدحم|مكتظ|عجق|ضيق"),
    "q04": (["cleanliness"], r"نظيف|نضيف|نظاف|وسخ"),
    "q05": (["speed"], r"سريع|بطي|تاخ|انتظار"),
    "q06": (["variety"], r"تنوع|متنوع|انواع|خيارات|تشكيل|اصناف"),
    "q07": ([], r"شاورم|شورم"),
    "q08": ([], r"مشاوي|مشوي|لحم|كباب|فروج|دجاج"),
    "q09": ([], r"عصير"),
    "q10": ([], r"فلافل|نباتي"),
    "q11": ([], r"الحمرا|شارع|موقع|وسط"),
    "q12": ([], r"سياح|زيار|زائر|اجانب"),
    "q13": ([], r"شعبي|لبنان|محلي"),
    "q14": ([], r"موقف|باركينغ|سيار"),
    "q15": ([], r"توصيل|دي?لي?فري"),
    "q16": ([], r"عائل|عيل|ولاد|اطفال"),
    "q17": ([], r"كحول|\bبير[ها]\b|نبيذ|مشروب"),
    "q18": ([], r"واي ?فاي|wifi|انترنت"),
}


def sheet_path(business: str = config.BUSINESS) -> Path:
    return config.EVAL_DIR / f"{_slug(business)}_search_labeling.xlsx"


def search_gold_path(business: str = config.BUSINESS) -> Path:
    return config.EVAL_DIR / f"{_slug(business)}_search_gold.csv"


def load_queries() -> pd.DataFrame:
    return pd.read_csv(QUERIES_PATH, encoding="utf-8")


def base_ids(queries: pd.DataFrame) -> list[str]:
    return sorted(queries["base_id"].unique())


def hints(text: str, topics: str, ids: list[str]) -> str:
    """Base queries a review might be relevant to, from gold topics (either sign) and a word scan."""
    norm = normalize(text).lower()
    gold_topics = {tag[:-1] for tag in topics.split(";") if tag}
    found = []
    for base_id in ids:
        hint_topics, pattern = HINTS.get(base_id, ([], None))
        if gold_topics.intersection(hint_topics) or (pattern and re.search(pattern, norm)):
            found.append(base_id)
    return " ".join(found)


def create_sheet(business: str = config.BUSINESS) -> Path:
    path = sheet_path(business)
    if path.exists():
        raise FileExistsError(f"{path} already exists and may contain labels; delete it manually to regenerate")

    queries = load_queries()
    ids = base_ids(queries)
    reviews = load_business(business)[["review_id", "review"]]
    gold = pd.read_csv(gold_path(business), encoding="utf-8-sig", dtype=str).fillna("")
    topics = dict(zip(gold["review_id"].astype(int), gold["topics"]))

    sheet = reviews.sort_values("review_id").reset_index(drop=True)
    sheet["hints"] = [hints(t, topics.get(i, ""), ids) for i, t in zip(sheet["review_id"], sheet["review"])]
    for base_id in ids:
        sheet[base_id] = ""
    sheet["notes"] = ""

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet.to_excel(writer, index=False, sheet_name="relevance")
        ws = writer.sheets["relevance"]
        last_row = len(sheet) + 1

        widths = [10, 70, 16] + [5] * len(ids) + [30]
        for i, width in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = width
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for cell in ws["B"][1:]:
            cell.alignment = Alignment(wrap_text=True, horizontal="right", vertical="top", readingOrder=2)
        ws.freeze_panes = "D2"

        english = queries[queries["language"] == "en"].set_index(["base_id", "style"])["query"]
        for offset, base_id in enumerate(ids):
            header = ws.cell(row=1, column=4 + offset)
            header.comment = Comment(
                f"{english.get((base_id, 'keyword'), '')}\n{english.get((base_id, 'question'), '')}", "cfi"
            )
        first, last = get_column_letter(4), get_column_letter(3 + len(ids))
        marks = DataValidation(type="list", formula1=f'"{",".join(MARKS)}"', allow_blank=True)
        ws.add_data_validation(marks)
        marks.add(f"{first}2:{last}{last_row}")

        guide = queries[queries["language"] == "en"].pivot(index="base_id", columns="style", values="query")
        guide = guide.join(queries.groupby("base_id")[["split", "type"]].first())
        guide.reset_index()[["base_id", "split", "type", "keyword", "question"]].to_excel(
            writer, index=False, sheet_name="queries"
        )
        writer.sheets["queries"].column_dimensions["E"].width = 45

    return path


def validate(labels: pd.DataFrame, ids: list[str]) -> list[str]:
    problems = []
    missing = [b for b in ids if b not in labels.columns]
    if missing:
        problems.append(f"missing query columns: {missing}")
    for base_id in [b for b in ids if b in labels.columns]:
        for review_id, mark in zip(labels["review_id"], labels[base_id]):
            if mark and mark not in MARKS:
                problems.append(f"review_id {review_id}, {base_id}: mark must be 1, ? or empty, got {mark!r}")
    return problems


def to_pairs(labels: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Long format: one row per (base query, relevant review), keyed by ids only."""
    rows = [
        {"base_id": base_id, "review_id": int(review_id), "unsure": MARKS[mark]}
        for base_id in ids
        for review_id, mark in zip(labels["review_id"], labels[base_id])
        if mark
    ]
    return pd.DataFrame(rows, columns=["base_id", "review_id", "unsure"]).sort_values(["base_id", "review_id"])


def export_gold(business: str = config.BUSINESS) -> Path:
    ids = base_ids(load_queries())
    labels = pd.read_excel(sheet_path(business), sheet_name="relevance", dtype=str).fillna("")
    for base_id in [b for b in ids if b in labels.columns]:
        labels[base_id] = labels[base_id].str.strip().replace("1.0", "1")

    problems = validate(labels, ids)
    if problems:
        raise ValueError("Fix these in the labeling sheet:\n" + "\n".join(problems))

    pairs = to_pairs(labels, ids)
    path = search_gold_path(business)
    pairs.to_csv(path, index=False)
    counts = pairs.groupby("base_id").size().reindex(ids, fill_value=0)
    print("relevant reviews per query:", ", ".join(f"{b} {n}" for b, n in counts.items()))
    return path


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "create":
        print(f"Created {create_sheet()}")
    elif command == "export":
        print(f"Exported {export_gold()}")
    else:
        sys.exit("usage: python -m cfi.search_labeling [create|export]")
