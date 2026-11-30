from pathlib import Path

import pandas as pd

from cfi import config


def load_raw() -> pd.DataFrame:
    """Load the full OCLAR corpus with light cleaning (no linguistic normalization).

    `review_id` is the row position in the raw file, so it stays stable across
    business subsets and can be used to cite reviews as evidence.
    """
    df = pd.read_csv(config.RAW_REVIEWS_CSV, encoding="utf-8-sig")
    df.insert(0, "review_id", df.index)
    df["pagename"] = df["pagename"].str.strip()
    df["review"] = df["review"].str.strip()
    return df


def business_path(business: str) -> Path:
    return config.INTERIM_DIR / f"{business.lower().replace(' ', '_')}.csv"


def prepare_business(business: str = config.BUSINESS) -> Path:
    df = load_raw()
    subset = df[df["pagename"] == business]
    if subset.empty:
        raise ValueError(f"No reviews found for business {business!r}")

    path = business_path(business)
    path.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_business(business: str = config.BUSINESS) -> pd.DataFrame:
    return pd.read_csv(business_path(business), encoding="utf-8-sig")


if __name__ == "__main__":
    out = prepare_business()
    print(f"Wrote {len(load_business())} reviews for {config.BUSINESS!r} to {out}")
