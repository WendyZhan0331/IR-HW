"""Random-access document reader for the indexed ClueWeb09 WARC file."""

import re
import sqlite3
from pathlib import Path
from typing import TypedDict

from bs4 import BeautifulSoup

if __package__:
    from . import config
else:
    import config


DOC_ID_PATTERN = re.compile(r"\d{5}")


class Document(TypedDict):
    doc_id: str
    warc_id: str
    url: str
    text: str
    encoding: str
    encoding_fallback: bool


class DocumentReadError(RuntimeError):
    """Raised when an indexed document cannot be read or decoded."""


class DocumentNotFoundError(LookupError):
    """Raised when a document ID is absent from the index or WARC file."""


class EmptyDocumentError(DocumentReadError):
    """Raised when HTML extraction produces no readable text."""


def _read_warc_headers(stream):
    headers = {}
    while True:
        line = stream.readline()
        if not line:
            raise DocumentReadError("Unexpected end of file in WARC headers.")
        if not line.strip():
            return headers
        if b":" in line:
            name, value = line.split(b":", 1)
            headers[name.decode("latin-1").lower()] = value.strip().decode(
                "latin-1"
            )


def _source_signature(path, documents_path):
    warc_stat = path.stat()
    documents_stat = documents_path.stat()
    return (
        f"{warc_stat.st_size}:{warc_stat.st_mtime_ns}:"
        f"{documents_stat.st_size}:{documents_stat.st_mtime_ns}"
    )


def _load_indexed_documents(path):
    if not path.is_file():
        raise FileNotFoundError(f"Document list not found: {path}")

    documents = {}
    with path.open(encoding="utf-8-sig") as source:
        header = next(source, None)
        if header is None:
            raise DocumentReadError(f"Document list is empty: {path}")
        for line_number, line in enumerate(source, start=2):
            if not line.strip():
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) < 2:
                raise DocumentReadError(
                    f"Malformed document list row {line_number}: {path}"
                )
            doc_id = fields[0]
            if not DOC_ID_PATTERN.fullmatch(doc_id):
                raise DocumentReadError(
                    f"Invalid DocID at row {line_number}: {doc_id!r}"
                )
            documents[doc_id] = fields[1]
    return documents


class DocumentReader:
    """Build a reusable DocID-to-WARC-offset map and read documents on demand."""

    def __init__(
        self,
        warc_path=None,
        index_dir=None,
        offsets_db=None,
    ):
        self.warc_path = Path(warc_path or config.WARC_PATH)
        self.index_dir = Path(index_dir or config.INDEX_DIR)
        self.documents_path = self.index_dir / "documents.tsv"
        self.offsets_db = Path(offsets_db or config.DOCUMENT_OFFSETS_DB)

        if not self.warc_path.is_file():
            raise FileNotFoundError(f"WARC file not found: {self.warc_path}")
        if self.warc_path.suffix.lower() == ".gz":
            raise DocumentReadError(
                "Random access requires an uncompressed WARC file."
            )

        self.documents = _load_indexed_documents(self.documents_path)
        self.offsets_db.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.offsets_db)
        self._create_tables()
        self._ensure_offset_index()

    def _create_tables(self):
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS documents ("
            "doc_id TEXT PRIMARY KEY, record_offset INTEGER NOT NULL, "
            "content_offset INTEGER NOT NULL, content_length INTEGER NOT NULL, "
            "warc_id TEXT NOT NULL, url TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS metadata ("
            "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.db.commit()

    def _ensure_offset_index(self):
        signature = _source_signature(self.warc_path, self.documents_path)
        cached_signature = self.db.execute(
            "SELECT value FROM metadata WHERE key='source_signature'"
        ).fetchone()
        if cached_signature and cached_signature[0] == signature:
            return
        self._build_offset_index(signature)

    def _build_offset_index(self, signature):
        indexed_ids = set(self.documents)
        found_ids = set()
        file_size = self.warc_path.stat().st_size
        pending = []

        try:
            with self.db:
                self.db.execute("DELETE FROM documents")
                self.db.execute("DELETE FROM metadata")

                with self.warc_path.open("rb") as source:
                    while True:
                        record_offset = source.tell()
                        line = source.readline()
                        if not line:
                            break
                        if not line.startswith(b"WARC/"):
                            continue

                        headers = _read_warc_headers(source)
                        try:
                            content_length = int(
                                headers.get("content-length", "0")
                            )
                        except ValueError as error:
                            raise DocumentReadError(
                                f"Invalid WARC Content-Length at offset "
                                f"{record_offset}."
                            ) from error

                        content_offset = source.tell()
                        content_end = content_offset + content_length
                        if content_length < 0 or content_end > file_size:
                            raise DocumentReadError(
                                f"Truncated WARC record at offset "
                                f"{record_offset}."
                            )

                        warc_id = headers.get("warc-trec-id", "")
                        doc_id = warc_id[-5:] if warc_id else ""
                        if (
                            headers.get("warc-type", "").lower() == "response"
                            and doc_id in indexed_ids
                        ):
                            if doc_id in found_ids:
                                raise DocumentReadError(
                                    f"Multiple WARC records map to indexed "
                                    f"DocID {doc_id}."
                                )
                            found_ids.add(doc_id)
                            pending.append(
                                (
                                    doc_id,
                                    record_offset,
                                    content_offset,
                                    content_length,
                                    warc_id,
                                    headers.get("warc-target-uri", ""),
                                )
                            )
                            if len(pending) >= 1000:
                                self.db.executemany(
                                    "INSERT INTO documents VALUES "
                                    "(?, ?, ?, ?, ?, ?)",
                                    pending,
                                )
                                pending.clear()

                        source.seek(content_end)

                if pending:
                    self.db.executemany(
                        "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                        pending,
                    )

                self.db.execute(
                    "INSERT INTO metadata VALUES ('source_signature', ?)",
                    (signature,),
                )
        except OSError as error:
            raise DocumentReadError(
                f"Failed to build WARC offset index: {error}"
            ) from error

        missing_count = len(indexed_ids - found_ids)
        if missing_count:
            print(
                f"Warning: {missing_count} indexed DocID(s) were not found "
                "in the WARC file."
            )

    def _read_raw_record(self, doc_id):
        row = self.db.execute(
            "SELECT content_offset, content_length, warc_id, url "
            "FROM documents WHERE doc_id=?",
            (doc_id,),
        ).fetchone()
        if row is None:
            raise DocumentNotFoundError(
                f"DocID {doc_id} is not present in the WARC file."
            )

        content_offset, content_length, warc_id, url = row
        try:
            with self.warc_path.open("rb") as source:
                source.seek(content_offset)
                raw_content = source.read(content_length)
        except OSError as error:
            raise DocumentReadError(
                f"Failed to read DocID {doc_id}: {error}"
            ) from error

        if len(raw_content) != content_length:
            raise DocumentReadError(
                f"WARC content for DocID {doc_id} is truncated."
            )
        return raw_content, warc_id, url

    @staticmethod
    def _extract_text(raw_content, doc_id):
        header_end = re.search(rb"\r?\n\r?\n", raw_content)
        if header_end is None:
            raise DocumentReadError(
                f"HTTP headers are missing for DocID {doc_id}."
            )

        http_headers = raw_content[:header_end.start()].decode(
            "latin-1",
            errors="replace",
        )
        body = raw_content[header_end.end():]
        content_type = re.search(
            r"(?im)^content-type:\s*([^\r\n]+)",
            http_headers,
        )
        if not content_type or "html" not in content_type.group(1).lower():
            raise DocumentReadError(
                f"DocID {doc_id} is not an HTML response."
            )
        if re.search(
            r"(?im)^transfer-encoding:\s*chunked",
            http_headers,
        ):
            raise DocumentReadError(
                f"Chunked HTTP response is unsupported for DocID {doc_id}."
            )

        declared_encoding_match = re.search(
            r"(?i)charset\s*=\s*[\"']?([\w.\-]+)",
            content_type.group(1),
        )
        declared_encoding = (
            declared_encoding_match.group(1)
            if declared_encoding_match
            else None
        )
        if not declared_encoding:
            meta_encoding = re.search(
                rb"(?i)charset\s*=\s*[\"']?([a-z0-9._-]+)",
                body[:8192],
            )
            if meta_encoding:
                declared_encoding = meta_encoding.group(1).decode(
                    "ascii",
                    errors="ignore",
                )

        encoding = declared_encoding or "utf-8"
        encoding_fallback = False
        try:
            html = body.decode(encoding)
        except (LookupError, UnicodeDecodeError):
            html = body.decode("utf-8", errors="replace")
            encoding = "utf-8"
            encoding_fallback = True

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(("script", "style", "noscript", "template", "svg")):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
        if not text:
            raise EmptyDocumentError(
                f"DocID {doc_id} contains no readable text."
            )
        return text, encoding, encoding_fallback

    def get_document(self, doc_id):
        """Return cleaned HTML text and source metadata for an indexed DocID."""
        if not isinstance(doc_id, str) or not DOC_ID_PATTERN.fullmatch(doc_id):
            raise ValueError("doc_id must be a five-digit string")
        if doc_id not in self.documents:
            raise DocumentNotFoundError(
                f"DocID {doc_id} is not listed in documents.tsv."
            )

        raw_content, warc_id, url = self._read_raw_record(doc_id)
        text, encoding, encoding_fallback = self._extract_text(
            raw_content,
            doc_id,
        )
        return {
            "doc_id": doc_id,
            "warc_id": warc_id,
            "url": url,
            "text": text,
            "encoding": encoding,
            "encoding_fallback": encoding_fallback,
        }

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.close()


def get_document(doc_id):
    """Read one document using a short-lived reader."""
    with DocumentReader() as reader:
        return reader.get_document(doc_id)
