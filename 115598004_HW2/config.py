from pathlib import Path


INDEX_DIR = Path(__file__).resolve().parents[1] / "IR_output" / "result"
QUERY = None  # Set a query string to run once; None starts interactive search.
TOP_K = 0  # 0 returns all results.

# Keep these options aligned with 115598004_HW1/config.py.
REMOVE_STOPWORDS = True
APPLY_STEMMING = True
