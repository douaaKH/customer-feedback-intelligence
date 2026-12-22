"""Blind grading of question answering systems: an Excel sheet to fill in, then grades per system.

The sheet has one row per claim, next to the reviews it cites. Answers to the same question are together,
in random order and without the system's name; which system wrote what is in a separate key file. The two
grades go on the first row of each answer (yellow cells):

    correct     correct / partly / wrong, compared with key_facts
    faithful    yes / no, is every claim supported by the reviews or counts it cites?

Only answerable questions are graded. If a system refused one or its reply was broken, there is nothing to
read, so it is graded `wrong` automatically and stays out of the sheet.

    uv run python -m cfi.qa_grading create --prompt qa_v1 [--split dev|test] [--systems full rag tools]
    uv run python -m cfi.qa_grading export --prompt qa_v1 [--split dev|test]
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from cfi import config
from cfi.data import load_business
from cfi.labeling import SEED, _slug
from cfi.qa import SYSTEMS, run_path
from cfi.qa_eval import gold_counts, load_gold, load_questions

CORRECT = ["correct", "partly", "wrong"]
FAITHFUL = ["yes", "no"]
WIDTHS = {"answer_id": 9, "question": 28, "key_facts": 45, "claim": 45, "counts": 24, "cited_reviews": 70,
          "correct": 11, "faithful": 9, "notes": 30}
GRADE_FILL = PatternFill("solid", fgColor="FFF2CC")


def _file_stem(prompt: str, split: str) -> str:
    return f"{_slug(config.BUSINESS)}_qa_{split}_{prompt}"


def sheet_path(prompt: str, split: str) -> Path:
    return config.EVAL_DIR / f"{_file_stem(prompt, split)}_labeling.xlsx"  # this ending is gitignored


def key_path(prompt: str, split: str) -> Path:
    return config.PROCESSED_DIR / f"{_file_stem(prompt, split)}_grading_key.csv"


def grades_path(prompt: str, split: str) -> Path:
    return config.EVAL_DIR / f"{_file_stem(prompt, split)}_grades.csv"


def cited_text(review_ids: list[int], seen_ids: list[int], texts: dict[int, str]) -> str:
    """The cited reviews, one per paragraph, with a warning on ids the model was never given."""
    lines = []
    for i in review_ids:
        warning = "" if i in seen_ids else "NOT GIVEN TO THE MODEL: "
        lines.append(f"[{i}] {warning}{texts.get(i, 'no such review')}")
    return "\n\n".join(lines)


def build_sheet(runs: dict[str, list[dict]], questions: pd.DataFrame, texts: dict[int, str],
                counts: dict[str, int], seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(sheet, key). The sheet never names a system; the key has one row per answer, graded or not."""
    rng = random.Random(seed)
    records = {system: {r["qa_id"]: r for r in run} for system, run in runs.items()}
    rows, key = [], []
    for q in questions[questions["expected_status"] == "answered"].itertuples():
        systems = list(runs)
        rng.shuffle(systems)
        for system in systems:
            record = records[system][q.qa_id]
            graded = record["status"] == "answered" and bool(record["claims"])
            answer_id = 1 + sum(k["answer_id"] is not None for k in key) if graded else None
            key.append({"answer_id": answer_id, "qa_id": q.qa_id, "system": system})
            if not graded:
                continue
            for n, claim in enumerate(record["claims"], 1):
                first = n == 1
                rows.append({
                    "answer_id": answer_id,
                    "question": q.question if first else "",
                    "key_facts": q.key_facts if first else "",
                    "claim": f"{n}. {claim['text']}",
                    "counts": "\n".join(f"{k}: {v} (your labels: {counts[k]})" for k, v in claim["counts"].items()),
                    "cited_reviews": cited_text(claim["review_ids"], record["seen_ids"], texts),
                    "correct": "", "faithful": "", "notes": "",
                })
    return (pd.DataFrame(rows, columns=list(WIDTHS)),
            pd.DataFrame(key, columns=["answer_id", "qa_id", "system"]).astype({"answer_id": "Int64"}))


def write_sheet(sheet: pd.DataFrame, path: Path) -> None:
    columns = list(sheet.columns)
    letter = {name: chr(ord("A") + i) for i, name in enumerate(columns)}
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet.to_excel(writer, index=False, sheet_name="grading")
        ws = writer.sheets["grading"]
        for name, width in WIDTHS.items():
            ws.column_dimensions[letter[name]].width = width
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = "B2"

        for i, row in enumerate(sheet.itertuples(), start=2):
            for name in columns:
                rtl = name == "cited_reviews"
                ws[f"{letter[name]}{i}"].alignment = Alignment(
                    wrap_text=True, vertical="top", horizontal="right" if rtl else None, readingOrder=2 if rtl else 0
                )
            # Excel does not fit row heights to wrapped text by itself in a generated file.
            lines = max(sum(1 + len(part) // WIDTHS[name] for part in str(getattr(row, name)).split("\n"))
                        for name in ("question", "key_facts", "claim", "counts", "cited_reviews"))
            ws.row_dimensions[i].height = min(15 * lines + 5, 409)
            if row.question:  # first claim of an answer: the grades go here
                for name in ("correct", "faithful"):
                    ws[f"{letter[name]}{i}"].fill = GRADE_FILL

        for name, options in (("correct", CORRECT), ("faithful", FAITHFUL)):
            choice = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True)
            ws.add_data_validation(choice)
            choice.add(f"{letter[name]}2:{letter[name]}{len(sheet) + 1}")


def collect_grades(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Grades per question and system, once every answer in the sheet is graded."""
    grades, problems = {}, []
    for answer_id, rows in sheet.groupby("answer_id"):
        grade = {}
        for name, options in (("correct", CORRECT), ("faithful", FAITHFUL)):
            values = {v.strip().lower() for v in rows[name]} - {""}
            if len(values) != 1 or not values <= set(options):
                problems.append(f"answer {answer_id}: `{name}` must be one of {options}, got {sorted(values)}")
            else:
                grade[name] = values.pop()
        grades[int(answer_id)] = grade
    missing = set(key["answer_id"].dropna().astype(int)) - set(grades)
    if missing:
        problems.append(f"answers missing from the sheet: {sorted(missing)}")
    if problems:
        raise ValueError("Fix these in the grading sheet:\n" + "\n".join(problems))

    rows = []
    for k in key.itertuples():
        # Refused or broken answers were never in the sheet.
        grade = {"correct": "wrong", "faithful": ""} if pd.isna(k.answer_id) else grades[int(k.answer_id)]
        rows.append({"qa_id": k.qa_id, "system": k.system, **grade})
    return pd.DataFrame(rows).sort_values(["qa_id", "system"]).reset_index(drop=True)


def create(prompt: str, split: str, systems: list[str], model: str) -> Path:
    path = sheet_path(prompt, split)
    if path.exists():
        raise FileExistsError(f"{path} already exists and may contain grades; delete it manually to regenerate")
    runs = {s: json.loads(run_path(s, prompt, model, split).read_text(encoding="utf-8")) for s in systems}
    reviews = load_business()
    texts = dict(zip(reviews["review_id"], reviews["review"]))
    sheet, key = build_sheet(runs, load_questions(split), texts, gold_counts(load_gold()))
    write_sheet(sheet, path)
    key.to_csv(key_path(prompt, split), index=False)
    print(f"{key['answer_id'].notna().sum()} answers to grade, {key['answer_id'].isna().sum()} refused or broken")
    return path


def export(prompt: str, split: str) -> Path:
    sheet = pd.read_excel(sheet_path(prompt, split), dtype=str, keep_default_na=False)
    grades = collect_grades(sheet, pd.read_csv(key_path(prompt, split)))
    path = grades_path(prompt, split)
    grades.to_csv(path, index=False)
    for system, rows in grades.groupby("system"):
        counts = rows["correct"].value_counts()
        print(f"{system:<7}" + ", ".join(f"{counts.get(c, 0)} {c}" for c in CORRECT)
              + f"; faithful {(rows['faithful'] == 'yes').sum()} of {(rows['faithful'] != '').sum()}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind grading sheet for question answering")
    parser.add_argument("command", choices=["create", "export"])
    parser.add_argument("--prompt", default="qa_v1")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    parser.add_argument("--model", default=config.LLM_MODEL)
    args = parser.parse_args()
    if args.command == "create":
        print(f"Created {create(args.prompt, args.split, args.systems, args.model)}")
    else:
        print(f"Exported {export(args.prompt, args.split)}")


if __name__ == "__main__":
    main()
