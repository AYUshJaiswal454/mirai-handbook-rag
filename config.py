"""Configuration and environment setup for Mirai Handbook RAG."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Keep HuggingFace tokenizers and Chroma telemetry quiet in terminal output.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY: str = (
    os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
).strip()
if not GEMINI_API_KEY:
    raise RuntimeError(
        "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env."
    )

GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip() or "gemini-flash-latest"
USE_VERTEXAI: bool = os.getenv("USE_VERTEXAI", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
EMBED_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

PDF_PATH: Path = BASE_DIR / "data" / "mirai_academic_and_hostel_handbook_50p.pdf"
CHROMA_DIR: str = "chroma_db"
COLLECTION: str = "mirai_handbook"

CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200
DENSE_K: int = 8
BM25_K: int = 8
FINAL_K: int = 5
TEMPERATURE: float = 0.0
