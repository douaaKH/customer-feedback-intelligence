"""Tokens, latency and estimated cost per review for one extraction run.

Prices are arguments, not constants: they change, and a local model has no per-token price.
Reviews whose cache entry predates usage recording have no token counts and are left out.
"""
import argparse

import pandas as pd

from cfi import config
from cfi.extract import output_path

COLUMNS = ["input_tokens", "output_tokens", "reasoning_tokens", "latency_s"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Token usage, latency and cost estimate of an extraction run")
    parser.add_argument("--prompt", default="extract_v4")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--input-price", type=float, help="USD per 1M input tokens")
    parser.add_argument("--output-price", type=float, help="USD per 1M output tokens (reasoning included)")
    args = parser.parse_args()

    df = pd.read_csv(output_path(args.prompt, args.model, args.split, args.run))
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"No usage columns {missing}: this run was extracted before usage was recorded.")
    measured = df.dropna(subset=["input_tokens", "output_tokens"])
    print(f"=== {args.prompt} / {args.model} / {args.split} / run {args.run} ===")
    print(f"reviews with recorded usage: {len(measured)} of {len(df)}")
    if measured.empty:
        return

    print(f"{'per review':<18}{'mean':>10}{'median':>10}{'max':>10}")
    for col in COLUMNS:
        values = measured[col].dropna()
        if not values.empty:
            print(f"{col:<18}{values.mean():>10.1f}{values.median():>10.1f}{values.max():>10.1f}")

    if args.input_price is not None and args.output_price is not None:
        per_review = (measured["input_tokens"].mean() * args.input_price
                      + measured["output_tokens"].mean() * args.output_price) / 1e6
        print(f"\nestimated cost: ${per_review * 1000:.4f} per 1,000 reviews "
              f"(${args.input_price}/1M input, ${args.output_price}/1M output)")


if __name__ == "__main__":
    main()
