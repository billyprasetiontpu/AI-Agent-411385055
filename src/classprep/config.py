"""Configuration. Everything is read from environment variables (no keys in code)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DB_PATH = Path(os.environ.get("CLASSPREP_DB", ROOT / "data" / "classprep.db"))
WORDLIST_PATH = Path(os.environ.get("CLASSPREP_WORDLIST", ROOT / "data" / "tocfl_sample_words.csv"))
SEED_PATH = ROOT / "data" / "seed_classes.json"
OUTPUT_DIR = Path(os.environ.get("CLASSPREP_OUTPUT", ROOT / "output"))

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b")

MAX_STEPS = int(os.environ.get("CLASSPREP_MAX_STEPS", "8"))  # max LLM reasoning steps per request
LEVEL_ORDER = {"A1": 1, "A2": 2, "B1": 3}
