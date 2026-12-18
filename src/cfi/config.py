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

# Any OpenAI-compatible endpoint (Gemini, Groq, OpenRouter, Ollama, ...)
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_RPM = float(os.getenv("LLM_RPM") or 0)  # client-side throttle; 0 disables it
# Only sent if set; not all providers accept it. "off" disables it (a shell can't override .env with "").
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT")
if LLM_REASONING_EFFORT == "off":
    LLM_REASONING_EFFORT = None

# Embedding models for search (cfi.embed). Gemini reuses the LLM key unless GEMINI_API_KEY is set.
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or LLM_API_KEY
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
