from pathlib import Path


INDEX_DIR = Path(__file__).resolve().parent / "result"
QUERY = None  # Set a query string to run once; None starts interactive search.
TOP_K = 0  # 0 returns all results.
