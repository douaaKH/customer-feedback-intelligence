import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = ROOT / "eval"
PROMPTS_DIR = ROOT / "prompts"

RAW_REVIEWS_CSV = RAW_DIR / "OCLAR - Opinion Corpus for Lebanese Arabic Reviews.csv"

BUSINESS = os.getenv("CFI_BUSINESS", "Barbar")
