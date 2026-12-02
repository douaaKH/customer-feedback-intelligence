import re
import sys
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

from cfi import config
from cfi.data import load_business

SEED = 42
DEV_FRACTION = 0.4
SENTIMENTS = ["positive", "negative", "neutral"]
TOPICS = ["food", "price", "service", "speed", "place", "cleanliness", "variety", "other"]
TOPIC_TAG = re.compile(rf"^({'|'.join(TOPICS)})[+-]$")
LABEL_COLUMNS = ["sentiment", "topics", "unsure", "notes"]


def _slug(business: str) -> str:
    return business.lower().replace(" ", "_")


def sheet_path(business: str = config.BUSINESS) -> Path:
    return config.EVAL_DIR / f"{_slug(business)}_labeling.xlsx"


def gold_path(business: str = config.BUSINESS) -> Path:
    return config.EVAL_DIR / f"{_slug(business)}_gold.csv"


def assign_split(df: pd.DataFrame) -> pd.Series:
    """Dev/test split stratified by rating group, so both splits contain low-rated reviews."""
    rating_group = pd.cut(df["rating"], bins=[0, 2, 3, 5], labels=["low", "mid", "high"])
    dev_index = (
        df.groupby(rating_group, observed=True)
        .sample(frac=DEV_FRACTION, random_state=SEED)
        .index
    )
    return pd.Series("test", index=df.index).mask(df.index.isin(dev_index), "dev")


def create_sheet(business: str = config.BUSINESS) -> Path:
    path = sheet_path(business)
    if path.exists():
        raise FileExistsError(f"{path} already exists and may contain labels; delete it manually to regenerate")

    df = load_business(business)
    df["split"] = assign_split(df)
    # Shuffled, dev first; the rating is deliberately left out to avoid anchoring the labeler.
    sheet = (
        df.sample(frac=1, random_state=SEED)
        .sort_values("split", kind="stable")
        [["review_id", "split", "review"]]
        .assign(sentiment="", topics="", unsure="", notes="")
    )

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet.to_excel(writer, index=False, sheet_name="labels")
        ws = writer.sheets["labels"]
        last_row = len(sheet) + 1

        for col, width in zip("ABCDEFG", [10, 6, 80, 12, 25, 8, 30]):
            ws.column_dimensions[col].width = width
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for cell in ws["C"][1:]:
            cell.alignment = Alignment(wrap_text=True, horizontal="right", vertical="top", readingOrder=2)
        ws.freeze_panes = "D2"

        sentiment_dv = DataValidation(type="list", formula1=f'"{",".join(SENTIMENTS)}"', allow_blank=True)
        ws.add_data_validation(sentiment_dv)
        sentiment_dv.add(f"D2:D{last_row}")

    return path


def validate(labels: pd.DataFrame) -> list[str]:
    """Check labels against the guidelines. Dev rows must be labeled; test rows may still be empty."""
    problems = []
    for row in labels.itertuples():
        where = f"review_id {row.review_id} ({row.split})"
        if row.sentiment and row.sentiment not in SENTIMENTS:
            problems.append(f"{where}: invalid sentiment {row.sentiment!r}")
        if not row.sentiment and (row.split == "dev" or row.topics):
            problems.append(f"{where}: missing sentiment")
        for tag in filter(None, row.topics.split(";")):
            if not TOPIC_TAG.match(tag):
                problems.append(f"{where}: invalid topic tag {tag!r}")
        if row.unsure not in ("", "1"):
            problems.append(f"{where}: unsure must be 1 or empty, got {row.unsure!r}")
    return problems


def export_gold(business: str = config.BUSINESS) -> Path:
    """Write labels without review text to a versioned CSV, keyed by review_id."""
    labels = pd.read_excel(sheet_path(business), dtype={c: str for c in LABEL_COLUMNS})
    labels = labels.drop(columns="review")
    labels[LABEL_COLUMNS] = labels[LABEL_COLUMNS].fillna("").apply(lambda s: s.str.strip())
    labels["sentiment"] = labels["sentiment"].str.lower()
    labels["topics"] = labels["topics"].str.lower().str.replace(" ", "")
    labels["unsure"] = labels["unsure"].replace("1.0", "1")

    problems = validate(labels)
    if problems:
        raise ValueError("Fix these in the labeling sheet:\n" + "\n".join(problems))

    path = gold_path(business)
    labels.sort_values("review_id").to_csv(path, index=False, encoding="utf-8-sig")
    return path


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "create":
        print(f"Created {create_sheet()}")
    elif command == "export":
        print(f"Exported {export_gold()}")
    else:
        sys.exit("usage: python -m cfi.labeling [create|export]")
