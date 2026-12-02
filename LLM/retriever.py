"""Retrieve ranked HW2 results together with relevant ClueWeb09 text."""

import importlib
from typing import TypedDict

if __package__:
    from .document_reader import (
        DocumentNotFoundError,
        DocumentReadError,
        DocumentReader,
    )
else:
    from document_reader import (
        DocumentNotFoundError,
        DocumentReadError,
        DocumentReader,
    )


search_module = importlib.import_module("115598004_HW2.search")
search_documents = search_module.search_documents


class RetrievedDocument(TypedDict):
    rank: int
    doc_id: str
    similarity_score: float
    document_content: str
    url: str


class DocumentRetrievalError(RuntimeError):
    """Raised when a search result cannot be turned into usable context."""


def _window_bounds(text, requested_start, max_chars):
    """Return a bounded range whose edges do not split whitespace-delimited tokens."""
    start = max(0, min(requested_start, len(text)))
    if start and not text[start - 1].isspace():
        while start < len(text) and not text[start].isspace():
            start += 1
    while start < len(text) and text[start].isspace():
        start += 1

    end = min(start + max_chars, len(text))
    if end < len(text) and end > start and not text[end].isspace():
        while end > start and not text[end - 1].isspace():
            end -= 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _excerpt(text, query, max_chars):
    if len(text) <= max_chars:
        return text

    marker = "..."
    core_budget = max_chars - 2 * len(marker)
    if core_budget < 1:
        core_budget = max_chars
        marker = ""

    query_terms = set(search_module.tokenize(query))
    token_matches = [
        (match.start(), match.end(), search_module.normalize_token(match.group()))
        for match in search_module.TOKEN.finditer(text)
    ]
    relevant = [
        (start, end)
        for start, end, term in token_matches
        if term in query_terms
    ]

    if relevant:
        candidates = []
        for match_start, _ in relevant:
            requested_start = match_start - core_budget // 3
            start, end = _window_bounds(text, requested_start, core_budget)
            contained = [
                term
                for token_start, _token_end, term in token_matches
                if start <= token_start < end and term in query_terms
            ]
            candidates.append(
                (len(set(contained)), len(contained), start, end)
            )
        _coverage, _count, start, end = max(
            candidates,
            key=lambda candidate: (
                candidate[0],
                candidate[1],
                -candidate[2],
            ),
        )
    else:
        start, end = _window_bounds(text, 0, core_budget)

    prefix = marker if start > 0 else ""
    suffix = marker if end < len(text) else ""
    available = max_chars - len(prefix) - len(suffix)
    if end - start > available:
        end = start + available
        while end > start and not text[end - 1].isspace():
            end -= 1
    excerpt = f"{prefix}{text[start:end].strip()}{suffix}"
    return excerpt


class Retriever:
    """Combine HW2 ranking with original document text from the WARC reader."""

    def __init__(self, max_chars=2000):
        self.max_chars = self._validate_max_chars(max_chars)

    @staticmethod
    def _validate_max_chars(max_chars):
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or max_chars < 1
        ):
            raise ValueError("max_chars must be a positive integer")
        return max_chars

    def retrieve(self, query, top_k=5, max_chars=None):
        """Return ranked results enriched with bounded, query-relevant text."""
        limit = (
            self.max_chars
            if max_chars is None
            else self._validate_max_chars(max_chars)
        )
        results = search_documents(query, top_k)
        if not results:
            return []

        retrieved = []
        with DocumentReader() as reader:
            for result in results:
                doc_id = result["doc_id"]
                try:
                    document = reader.get_document(doc_id)
                except (DocumentNotFoundError, DocumentReadError) as error:
                    raise DocumentRetrievalError(
                        f"Failed to read search result DocID {doc_id}: {error}"
                    ) from error

                text = document["text"]
                if not isinstance(text, str) or not text.strip():
                    raise DocumentRetrievalError(
                        f"Search result DocID {doc_id} has empty document content."
                    )

                retrieved.append(
                    {
                        "rank": result["rank"],
                        "doc_id": doc_id,
                        "similarity_score": result["similarity_score"],
                        "document_content": _excerpt(text, query, limit),
                        "url": document["url"],
                    }
                )
        return retrieved


def retrieve_documents(query, top_k=5, max_chars=2000):
    """Convenience function for a single retrieval request."""
    return Retriever(max_chars=max_chars).retrieve(query, top_k=top_k)
