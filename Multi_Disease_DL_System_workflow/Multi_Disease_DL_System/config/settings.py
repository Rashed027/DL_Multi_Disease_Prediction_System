from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = BASE_DIR / "artifacts"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
DEVICE = "cpu"
APP_TITLE = "AI Multi-Disease Prediction System"
DATA_DIR = BASE_DIR / "data"
