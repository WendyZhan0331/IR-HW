from pathlib import Path


OLLAMA_BASE_URL = "http://localhost:11434"
MODEL = "llama3.2"
PROMPT = "In one short sentence, explain what information retrieval is."
REQUEST_TIMEOUT_SECONDS = 180

WARC_PATH = Path(__file__).resolve().parents[1] / "data" / "06.warc"
INDEX_DIR = Path(__file__).resolve().parents[1] / "data"
DOCUMENT_OFFSETS_DB = Path(__file__).resolve().parents[1] / "data" / "document_offsets.sqlite3"
