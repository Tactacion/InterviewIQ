"""Test setup for the InterviewIQ backend.

- backend/ goes on sys.path (``database.*`` and ``modules.*`` imports).
- Hugging Face is forced offline: ``evaluation_module`` loads the
  ``all-MiniLM-L6-v2`` sentence model at import time, and its tests are skipped
  if the model isn't already in the local cache.
- GEMINI_API_KEY is set to a dummy value so ``QuestionGenerator`` never uses its
  built-in fallback key. No test calls the Gemini API.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["GEMINI_API_KEY"] = "test-key-not-real"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
