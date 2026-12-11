"""Run-to-run variation: score repeated runs of the same prompt/model and find reviews whose output flips.

Bootstrap intervals (in `evaluate`) measure sampling noise: which reviews are in the dev set.
This measures model noise: the same reviews, the same prompt, sampled again. A prompt-to-prompt
difference smaller than the run-to-run spread, or driven by reviews that flip anyway, is not evidence.
"""
import argparse
import json

import pandas as pd

from cfi import config
from cfi.evaluate import RESULTS_DIR, evaluate, load_comparison, tag_set
from cfi.extract import run_name

METRICS = {
    "sentiment_macro_f1": lambda r: r["sentiment"]["llm"]["macro_f1"],
    "sentiment_accuracy": lambda r: r["sentiment"]["llm"]["accuracy"],
    "topic_f1": lambda r: r["topics"]["with_polarity"]["f1"],
    "topic_macro_f1": lambda r: r["topics"]["macro_f1"],
    "topic_exact_match": lambda r: r["topics"]["exact_match"],
}


def tags(s: str) -> str:
    """Canonical (sorted) tag string, so 'food+;price-' and 'price-;food+' count as the same output."""
    return ";".join(sorted(tag_set(s)))


def always_wrong(wide: pd.DataFrame, correct_runs_col: str) -> list[int]:
    return [int(i) for i in wide.loc[wide[correct_runs_col] == 0, "review_id"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure run-to-run variation of one prompt/model")
    parser.add_argument("--prompt", default="extract_v2")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    runs = range(1, args.runs + 1)

    frames = {r: load_comparison(args.prompt, args.model, args.split, r) for r in runs}
    scores = {r: evaluate(df) for r, df in frames.items()}

    print(f"=== {args.prompt} / {args.model} / {args.split}: {args.runs} runs ===")
    print(f"{'metric':<20}" + "".join(f"run{r:<5}" for r in runs) + "  mean   range")
    summary = {}
    for name, get in METRICS.items():
        values = [get(scores[r]) for r in runs]
        summary[name] = {"runs": values, "mean": sum(values) / len(values), "range": max(values) - min(values)}
        print(f"{name:<20}" + "".join(f"{v:<8.3f}" for v in values)
              + f"  {summary[name]['mean']:.3f}  {summary[name]['range']:.3f}")

    # One row per review: gold, then each run's prediction.
    first = frames[1]
    wide = first[["review_id", "review", "sentiment_gold", "topics_gold", "unsure"]].copy()
    wide["topics_gold"] = wide["topics_gold"].map(tags)
    for r, df in frames.items():
        pred = df.set_index("review_id")
        wide[f"sentiment_run{r}"] = wide["review_id"].map(pred["sentiment_pred"])
        wide[f"topics_run{r}"] = wide["review_id"].map(pred["topics_pred"].map(tags))
    s_cols = [f"sentiment_run{r}" for r in runs]
    t_cols = [f"topics_run{r}" for r in runs]
    wide["sentiment_flips"] = wide[s_cols].nunique(axis=1) > 1
    wide["topics_flip"] = wide[t_cols].nunique(axis=1) > 1
    # How many runs got the review right: 0 = consistently wrong, all = consistently right.
    wide["sentiment_correct_runs"] = (wide[s_cols].values == wide[["sentiment_gold"]].values).sum(axis=1)
    wide["topics_correct_runs"] = (wide[t_cols].values == wide[["topics_gold"]].values).sum(axis=1)

    n = len(wide)
    agreement = {
        "sentiment_all_runs_agree": float(1 - wide["sentiment_flips"].mean()),
        "topics_all_runs_agree": float(1 - wide["topics_flip"].mean()),
        "sentiment_always_right": int((wide["sentiment_correct_runs"] == args.runs).sum()),
        "sentiment_always_wrong": int((wide["sentiment_correct_runs"] == 0).sum()),
        "topics_always_right": int((wide["topics_correct_runs"] == args.runs).sum()),
        "topics_always_wrong": int((wide["topics_correct_runs"] == 0).sum()),
    }
    print(f"\nreviews where all runs agree: sentiment {agreement['sentiment_all_runs_agree']:.2f}, "
          f"topics {agreement['topics_all_runs_agree']:.2f} (n={n})")
    print(f"sentiment: {agreement['sentiment_always_right']} always right, "
          f"{agreement['sentiment_always_wrong']} always wrong, "
          f"{int(wide['sentiment_flips'].sum())} flip")
    print(f"topics:    {agreement['topics_always_right']} always right, "
          f"{agreement['topics_always_wrong']} always wrong, {int(wide['topics_flip'].sum())} flip")

    print("\nAlways wrong (stable errors, the targets for the next prompt):")
    print(f"  sentiment: {always_wrong(wide, 'sentiment_correct_runs')}")
    print(f"  topics:    {always_wrong(wide, 'topics_correct_runs')}")

    flips = wide[wide["sentiment_flips"] | wide["topics_flip"]]
    print("\nReviews that flip:")
    for row in flips.itertuples():
        s = " / ".join(getattr(row, c) for c in s_cols)
        t = " / ".join(getattr(row, c) or "-" for c in t_cols)
        print(f"  {row.review_id} gold {row.sentiment_gold} [{row.topics_gold or '-'}]  "
              f"runs: {s}  [{t}]  {row.review[:60]!r}")

    base = run_name(args.prompt, args.model, args.split)
    flips_path = config.PROCESSED_DIR / f"{base}_flips.csv"
    flips.to_csv(flips_path, index=False, encoding="utf-8-sig")
    result = {
        "runs": args.runs,
        "n": n,
        "metrics": summary,
        "agreement": agreement,
        "sentiment_flip_ids": flips.loc[flips["sentiment_flips"], "review_id"].tolist(),
        "topic_flip_ids": flips.loc[flips["topics_flip"], "review_id"].tolist(),
        "sentiment_always_wrong_ids": always_wrong(wide, "sentiment_correct_runs"),
        "topic_always_wrong_ids": always_wrong(wide, "topics_correct_runs"),
    }
    out = RESULTS_DIR / f"{base}_variation.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved {out}\nSaved {len(flips)} flipping reviews (with text) to {flips_path}")


if __name__ == "__main__":
    main()
