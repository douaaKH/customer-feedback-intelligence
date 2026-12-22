"""Question answering: reading the reply, the automatic checks and the grading sheet. No API calls.

The last tests read the real question file and gold labels, which are in git (no review text).
"""

import pandas as pd
import pytest

from cfi.qa import count_reviews, parse_answer
from cfi.qa_eval import evaluate_run, load_gold, load_questions, relevant_ids
from cfi.qa_grading import build_sheet, collect_grades, write_sheet
from cfi.search_eval import load_relevant


def claim(text="Crowded.", review_ids=(), counts=None):
    return {"text": text, "review_ids": list(review_ids), "counts": counts or {}}


# --- reading the reply ---

def test_parse_answer_accepts_a_valid_reply():
    out = parse_answer({"status": "answered", "claims": [claim(review_ids=[1, 2], counts={"place-": 21})]})
    assert out == {"status": "answered", "problems": [],
                   "claims": [{"text": "Crowded.", "review_ids": [1, 2], "counts": {"place-": 21}}]}


def test_parse_answer_one_kind_of_evidence_is_enough():
    out = parse_answer({"status": "answered", "claims": [{"text": "A", "review_ids": [1]},
                                                        {"text": "B", "counts": {"negative": 26}}]})
    assert out["problems"] == []


def test_parse_answer_records_a_claim_without_evidence_but_keeps_it():
    out = parse_answer({"status": "answered", "claims": [claim()]})
    assert len(out["claims"]) == 1
    assert out["problems"] == ["claim 1: no review_ids and no counts"]


def test_parse_answer_drops_invalid_evidence():
    out = parse_answer({"status": "answered", "claims": [
        claim(review_ids=[1, 1, "2", "x", True], counts={"parking-": 3, "food+": "many", "food-": 8})]})
    assert out["claims"][0]["review_ids"] == [1, 2]
    assert out["claims"][0]["counts"] == {"food-": 8}
    assert len(out["problems"]) == 5  # "2" is text (still used); "x", True, parking- and "many" are dropped


def test_parse_answer_enforces_the_limits():
    out = parse_answer({"status": "answered", "claims": [claim(review_ids=range(1, 8))] * 6})
    assert len(out["claims"]) == 5
    assert out["claims"][0]["review_ids"] == [1, 2, 3, 4, 5]


def test_parse_answer_refusal_has_no_claims():
    assert parse_answer({"status": "no_answer", "claims": []})["problems"] == []
    out = parse_answer({"status": "off_topic", "claims": [claim(review_ids=[1])]})
    assert out["claims"] == [] and out["problems"] == ["off_topic with claims"]


@pytest.mark.parametrize("output", ["text", None, [], {}, {"status": "maybe"}, {"status": "answered", "claims": "x"}])
def test_parse_answer_never_raises(output):
    assert parse_answer(output)["problems"]


def test_count_reviews_counts_each_review_once_per_key():
    counts = count_reviews([("positive", ["food+", "price+", "price-"]), ("negative", ["price-"])])
    assert (counts["total"], counts["negative"]) == (2, 1)
    assert (counts["price+"], counts["price-"], counts["price"]) == (1, 2, 2)
    assert counts["speed+"] == 0


# --- automatic checks, on 4 reviews and 3 questions ---

GOLD = pd.DataFrame([
    {"review_id": 1, "sentiment": "positive", "tags": {"food+"}},
    {"review_id": 2, "sentiment": "negative", "tags": {"food-", "price-"}},
    {"review_id": 3, "sentiment": "positive", "tags": {"food+", "price+"}},
    {"review_id": 4, "sentiment": "neutral", "tags": set()},
])
SEARCH = {"q15": {4}}


def questions():
    base = {"split": "dev", "language": "en", "key_facts": "facts"}
    return pd.DataFrame([
        {"qa_id": "qa01", "type": "aspect", "question": "How is the food?", "expected_status": "answered",
         "gold_source": "tag:food", **base},
        {"qa_id": "qa02", "type": "specific", "question": "Do they deliver?", "expected_status": "answered",
         "gold_source": "search:q15", **base},
        {"qa_id": "qa03", "type": "no_answer", "question": "Is there wifi?", "expected_status": "no_answer",
         "gold_source": "none", **base},
    ])


def record(qa_id, status, claims=(), seen=(), **extra):
    return {"qa_id": qa_id, "status": status, "claims": list(claims), "problems": [], "seen_ids": list(seen),
            "tool_counts": None, "tool_calls": [], "latency_s": 1.0, "input_tokens": 100, "output_tokens": 10,
            **extra}


@pytest.mark.parametrize("source, expected", [
    ("counts;tag:food", {1, 2, 3}), ("tag:food-", {2}), ("counts;tag:-", {2}), ("tag:+", {1, 3}),
    ("counts;sentiment:negative", {2}), ("tag:price;search:q15", {2, 3, 4}), ("counts;all", {1, 2, 3, 4}),
    ("none", set()), ("search:q17", set()),
])
def test_relevant_ids(source, expected):
    assert relevant_ids(source, GOLD, SEARCH) == expected


def test_relevant_ids_rejects_a_typo():
    with pytest.raises(ValueError):
        relevant_ids("tags:food", GOLD, SEARCH)


def test_checks_without_a_counts_tool():
    result = evaluate_run([
        # Read 1 and 4; cites 1 (relevant), 4 (not relevant) and 3 (never given). Says 5 food+, gold has 2.
        record("qa01", "answered", [claim(review_ids=[1, 4, 3], counts={"food+": 5})], seen=[1, 4]),
        record("qa02", "no_answer", seen=[1, 2]),  # wrong refusal: review 4 answers it
        record("qa03", "no_answer", seen=[1, 2]),
    ], questions(), GOLD, SEARCH)
    food, delivery, _ = result["per_question"]
    assert food["invalid_ids"] == [3]
    assert food["citation_precision"] == pytest.approx(2 / 3)
    assert food["recall"] == pytest.approx(1 / 3)  # got review 1 of the relevant 1, 2, 3
    assert food["best_recall"] == pytest.approx(2 / 3)  # with 2 reviews read
    assert food["count_errors"] == [{"key": "food+", "stated": 5, "gold": 2}]
    assert delivery["recall"] == 0 and delivery["best_recall"] == 1  # the search missed it

    overall = result["overall"]
    assert overall["status_ok"] == [2, 3]
    assert overall["correct_refusals"] == [1, 1]
    assert overall["wrong_refusals"] == [1, 2]
    assert overall["valid_citations"] == [2, 3]
    assert overall["counts_match_tool"] is None
    assert overall["counts_match_gold"] == [0, 1]


def test_counts_are_compared_with_the_tool_and_with_gold():
    # The tool counts predicted labels (3), the gold labels say 2: right about its tool, off from gold.
    # "price-" was never returned by a tool, so the model made it up even though it matches gold.
    records = [record("qa01", "answered", [claim(counts={"food+": 3, "price-": 1})], tool_counts={"food+": 3}),
               record("qa02", "answered", [claim(review_ids=[4])], seen=[4]), record("qa03", "no_answer")]
    result = evaluate_run(records, questions(), GOLD, SEARCH)
    assert result["per_question"][0]["counts_not_from_tool"] == ["price-=1"]
    assert result["overall"]["counts_match_tool"] == [1, 2]
    assert result["overall"]["counts_match_gold"] == [1, 2]


def test_unfinished_run_is_rejected():
    with pytest.raises(ValueError, match="qa02"):
        evaluate_run([record("qa01", "answered"), record("qa03", "no_answer")], questions(), GOLD, SEARCH)


# --- grading sheet ---

def make_sheet():
    good = [claim("Mostly good.", [1, 3], {"food+": 2}), claim("One complaint.", [2])]
    runs = {
        "full": [record("qa01", "answered", good, [1, 2, 3, 4]), record("qa02", "answered", [claim(review_ids=[4])], [4])],
        "rag": [record("qa01", "answered", [claim("Good.", [1, 9])], [1]), record("qa02", "no_answer")],
    }
    return build_sheet(runs, questions(), {1: "طيب", 2: "بارد", 3: "لذيذ", 4: "ديلفري سريع"}, count_reviews(
        zip(GOLD["sentiment"], GOLD["tags"])))


def test_sheet_hides_the_system_and_leaves_out_refusals():
    sheet, key = make_sheet()
    assert not sheet.astype(str).apply(lambda col: col.str.contains(r"\b(?:full|rag|tools)\b")).any().any()
    assert sorted(sheet["answer_id"].unique()) == [1, 2, 3]
    assert len(sheet) == 4  # one row per claim
    assert key[key["answer_id"].isna()][["qa_id", "system"]].values.tolist() == [["qa02", "rag"]]
    assert sheet["cited_reviews"].str.contains(r"\[9\] NOT GIVEN TO THE MODEL: no such review").sum() == 1
    assert "food+: 2 (your labels: 2)" in sheet["counts"].tolist()


def test_grades_survive_excel_and_go_back_to_their_system(tmp_path):
    sheet, key = make_sheet()
    first = sheet["question"] != ""
    sheet.loc[first, "correct"] = "correct"
    sheet.loc[first, "faithful"] = "yes"
    full_id = key[(key["qa_id"] == "qa01") & (key["system"] == "full")]["answer_id"].item()
    sheet.loc[first & (sheet["answer_id"] == full_id), "correct"] = "partly"

    write_sheet(sheet, tmp_path / "sheet.xlsx")
    key.to_csv(tmp_path / "key.csv", index=False)
    grades = collect_grades(pd.read_excel(tmp_path / "sheet.xlsx", dtype=str, keep_default_na=False),
                            pd.read_csv(tmp_path / "key.csv"))
    assert grades.values.tolist() == [
        ["qa01", "full", "partly", "yes"], ["qa01", "rag", "correct", "yes"],
        ["qa02", "full", "correct", "yes"], ["qa02", "rag", "wrong", ""],  # refused: wrong automatically
    ]


def test_missing_or_misspelled_grades_are_reported():
    sheet, key = make_sheet()
    sheet.loc[sheet["question"] != "", "correct"] = "good"
    with pytest.raises(ValueError, match="answer 1: `correct`"):
        collect_grades(sheet, key)


# --- the real question file ---

def test_every_answerable_question_has_relevant_reviews():
    gold, search = load_gold("Barbar"), load_relevant("Barbar")
    n = {q.qa_id: len(relevant_ids(q.gold_source, gold, search)) for q in load_questions().itertuples()}
    expected = load_questions().set_index("qa_id")["expected_status"]
    assert all((n[i] > 0) == (expected[i] == "answered") for i in n)
    assert (n["qa06"], n["qa12"], n["qa13"], n["qa23"]) == (26, 115, 8, 1)  # numbers quoted in the docs


def test_question_set_is_balanced():
    questions = load_questions()
    assert questions["qa_id"].is_unique
    assert questions.groupby("split").size().to_dict() == {"dev": 20, "test": 20}
    assert (questions["key_facts"] != "")[questions["expected_status"] == "answered"].all()
