"""Central settings. Every path is built from the project folder, so the app
works no matter which folder the terminal is in."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Your own notes go here. This folder is ignored by git.
NOTES_DIR = Path(os.getenv("STUDY_NOTES_DIR", PROJECT_ROOT / "notes"))

# Demo notes that ship with the repo. Used when NOTES_DIR has no notes yet.
SAMPLE_NOTES_DIR = PROJECT_ROOT / "sample_notes"

DEFAULT_MODEL = os.getenv("STUDY_MODEL", "llama3.2:3b")
BENCHMARK_MODELS = ["llama3.2:3b", "qwen2.5:3b", "gemma2:2b"]

NOTE_EXTENSIONS = (".txt", ".md")
MAX_RETRIES = 3
SEED = 42
TOP_K = 3
MAX_CHUNK_CHARS = 800
MIN_QUIZ_CHUNK_CHARS = 150
