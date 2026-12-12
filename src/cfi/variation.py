"""Run-to-run variation: score repeated runs of the same prompt/model and find reviews whose output flips.

Bootstrap intervals (in `evaluate`) measure sampling noise: which reviews are in the dev set.
This measures model noise: the same reviews, the same prompt, sampled again. A prompt-to-prompt
difference smaller than the run-to-run spread, or driven by reviews that flip anyway, is not evidence.

With `--compare PROMPT` and/or `--compare-model MODEL`, also compares against a baseline (another prompt,
another model, or both) review by review: a review counts as fixed only if it is wrong in every baseline
run and right in every new run (and broken the other way round).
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


def run_table(prompt: str, model: str, split: str, n_runs: int) -> tuple[pd.DataFrame, dict]:
    """Per-review table (gold, each run's prediction, flips, correct-run counts) and per-metric summary."""
    runs = range(1, n_runs + 1)
    frames = {r: load_comparison(prompt, model, split, r) for r in runs}
    scores = {r: evaluate(df) for r, df in frames.items()}

    summary = {}
    for name, get in METRICS.items():
        values = [get(scores[r]) for r in runs]
        summary[name] = {"runs": values, "mean": sum(values) / len(values), "range": max(values) - min(values)}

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
    return wide, summary


def compare(new: pd.DataFrame, new_summary: dict, base: pd.DataFrame, base_summary: dict,
            n_runs: int, new_name: str, base_name: str) -> tuple[dict, pd.DataFrame]:
    """Review-by-review comparison of two prompts, each sampled `n_runs` times."""
    print(f"\n=== {new_name} vs {base_name} ({n_runs} runs each) ===")
    w = max(16, len(base_name) + 2, len(new_name) + 2)
    print(f"{'metric':<20}{base_name:<{w}}{new_name:<{w}}delta   (mean ±half range; |delta| <= larger range = noise)")
    metrics = {}
    for name in METRICS:
        b, n = base_summary[name], new_summary[name]
        delta = n["mean"] - b["mean"]
        noise = max(b["range"], n["range"])
        metrics[name] = {"base_mean": b["mean"], "new_mean": n["mean"], "delta": delta,
                         "max_range": noise, "beyond_noise": abs(delta) > noise}
        base_cell = f"{b['mean']:.3f} ±{b['range'] / 2:.3f}"
        new_cell = f"{n['mean']:.3f} ±{n['range'] / 2:.3f}"
        print(f"{name:<20}{base_cell:<{w}}{new_cell:<{w}}{delta:+.3f}  {'beyond noise' if abs(delta) > noise else 'within noise'}")

    both = base.merge(new, on=["review_id", "review", "sentiment_gold", "topics_gold", "unsure"],
                      suffixes=("_base", "_new"))
    result = {"metrics": metrics}
    changed = []
    for task, label in [("sentiment", "sentiment_correct_runs"), ("topics", "topics_correct_runs")]:
        b, n = both[f"{label}_base"], both[f"{label}_new"]
        groups = {
            "fixed": (b == 0) & (n == n_runs),       # always wrong -> always right
            "broken": (b == n_runs) & (n == 0),      # always right -> always wrong
            "better": (n > b) & ~((b == 0) & (n == n_runs)),
            "worse": (n < b) & ~((b == n_runs) & (n == 0)),
        }
        result[task] = {k: [int(i) for i in both.loc[m, "review_id"]] for k, m in groups.items()}
        print(f"\n{task}: " + ", ".join(f"{len(v)} {k}" for k, v in result[task].items())
              + f"  (out of {len(both)})")
        cols = [c for c in base.columns if c.startswith(f"{task}_run")]
        for k, m in groups.items():
            for row in both[m].itertuples():
                b_pred = " / ".join(getattr(row, f"{c}_base") or "-" for c in cols)
                n_pred = " / ".join(getattr(row, f"{c}_new") or "-" for c in cols)
                gold = getattr(row, f"{task}_gold") or "-"
                print(f"  {k:<7}{row.review_id}  gold {gold}  {base_name}: {b_pred}  {new_name}: {n_pred}  "
                      f"{row.review[:50]!r}")
                changed.append({"task": task, "change": k, "review_id": row.review_id, "review": row.review,
                                "gold": gold, "base_runs": b_pred, "new_runs": n_pred, "unsure": row.unsure})
    return result, pd.DataFrame(changed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure run-to-run variation of one prompt/model")
    parser.add_argument("--prompt", default="extract_v2")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--compare", metavar="BASELINE_PROMPT",
                        help="compare review by review against this prompt (default: same prompt)")
    parser.add_argument("--compare-model", metavar="BASELINE_MODEL",
                        help="compare review by review against this model (default: same model)")
    args = parser.parse_args()
    runs = range(1, args.runs + 1)
    s_cols = [f"sentiment_run{r}" for r in runs]
    t_cols = [f"topics_run{r}" for r in runs]

    wide, summary = run_table(args.prompt, args.model, args.split, args.runs)

    print(f"=== {args.prompt} / {args.model} / {args.split}: {args.runs} runs ===")
    print(f"{'metric':<20}" + "".join(f"run{r:<5}" for r in runs) + "  mean   range")
    for name, m in summary.items():
        print(f"{name:<20}" + "".join(f"{v:<8.3f}" for v in m["runs"]) + f"  {m['mean']:.3f}  {m['range']:.3f}")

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

    if args.compare or args.compare_model:
        base_prompt = args.compare or args.prompt
        base_model = args.compare_model or args.model
        base_wide, base_summary = run_table(base_prompt, base_model, args.split, args.runs)
        # Label each side by what differs: prompt names, model names, or both.
        def label(prompt: str, model: str) -> str:
            parts = ([prompt] if base_prompt != args.prompt else []) + ([model] if base_model != args.model else [])
            return "/".join(parts)
        new_label, base_label = label(args.prompt, args.model), label(base_prompt, base_model)
        result, changed = compare(wide, summary, base_wide, base_summary, args.runs, new_label, base_label)
        result = {"new": {"prompt": args.prompt, "model": args.model},
                  "baseline": {"prompt": base_prompt, "model": base_model}, "runs": args.runs, "n": n, **result}
        model_slug = base_model.replace("/", "_").replace(":", "_")
        suffix = (base_prompt if base_model == args.model
                  else model_slug if base_prompt == args.prompt
                  else f"{base_prompt}_{model_slug}")
        name = f"{base}_vs_{suffix}"
        out = RESULTS_DIR / f"{name}.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        changed_path = config.PROCESSED_DIR / f"{name}_changes.csv"
        changed.to_csv(changed_path, index=False, encoding="utf-8-sig")
        print(f"\nSaved {out}\nSaved {len(changed)} changed reviews (with text) to {changed_path}")


if __name__ == "__main__":
    main()
