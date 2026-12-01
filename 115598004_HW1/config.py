from pathlib import Path


MODE = "build"  # "build" or "lookup"

INPUT_PATH = Path(__file__).resolve().parent / "06.warc"
OUTPUT_DIR = Path(__file__).resolve().parent / "result_stopwords_stemming"
LIMIT = 0
SEGMENT_SIZE = 100000
LOOKUP_TERM = None

REMOVE_STOPWORDS = True
APPLY_STEMMING = True
