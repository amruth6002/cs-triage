"""
Configuration — loads Azure OpenAI credentials from .env and exposes constants.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

# ── Azure OpenAI ─────────────────────────────────────────────────────────────
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
AZURE_OPENAI_API_VERSION = os.getenv(
    "AZURE_OPENAI_API_VERSION", "2024-12-01-preview"
)

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR = _PROJECT_ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
EMAILS_FILE = DATA_DIR / "test_emails" / "emails.json"
EVALS_DIR = _PROJECT_ROOT / "evals"

# ── RAG settings ─────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_COLLECTION = "mumzworld_policies"
RAG_TOP_K = 3

# ── Model behaviour ─────────────────────────────────────────────────────────
TEMPERATURE = 0.2           # Low temp → deterministic classification
MAX_TOKENS = 2048
