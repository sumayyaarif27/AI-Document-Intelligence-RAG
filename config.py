"""
Central configuration for the Document Intelligence System.
Every other file reads its settings from here.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Read the .env file and load its values into environment variables
load_dotenv()

# ---------- Folder paths ----------
BASE_DIR = Path(__file__).resolve().parent      # the project folder
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"               # uploaded PDFs go here
CHROMA_DIR = DATA_DIR / "chroma_db"             # vector database lives here

# ---------- API key (comes from .env, never written in code) ----------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---------- Model names ----------
EMBEDDING_MODEL = "gemini-embedding-001"   # turns text into vectors
LLM_MODEL = "gemini-3.1-flash-lite"             # writes the final answer

# ---------- PDF limits ----------
MAX_PDF_SIZE_MB = 50                       # reject PDFs larger than this

# ---------- Chunking ----------
CHUNK_SIZE = 1000                          # max characters per chunk
CHUNK_OVERLAP = 200                        # characters shared between neighbouring chunks

# ---------- Embedding / API retry settings ----------
EMBEDDING_BATCH_SIZE = 20                  # chunks sent to Gemini in one request
MAX_RETRIES = 4                            # how many times to retry a temporary failure
RETRY_BASE_DELAY = 2                       # seconds; doubles after every retry


def validate_config():
    """Stop early with a clear message if the API key is missing."""
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY not found. Check that your .env file exists "
            "and contains: GEMINI_API_KEY=your_key"
        )

# ---------- Retrieval ----------
TOP_K = 4                                 # chunks fetched per question
MIN_SIMILARITY = 0.60                     # below this score a chunk is treated as not relevant
