import unittest
from unittest.mock import patch

from LLM import retriever


class RetrieverTests(unittest.TestCase):
    def test_long_content_uses_query_relevant_excerpt_and_keeps_special_token(self):
        text = (
            "An unrelated introduction with background details. " * 8
            + "Computer programming languages such as C++ are used here. "
            + "Additional unrelated material. " * 8
        )
        excerpt = retriever._excerpt(text, "computer C++", max_chars=120)

        self.assertLessEqual(len(excerpt), 120)
        self.assertIn("Computer", excerpt)
        self.assertIn("C++", excerpt)
        self.assertNotIn("unrelated introduction", excerpt)

    def test_returns_empty_list_when_search_finds_no_documents(self):
        with (
            patch.object(retriever, "search_documents", return_value=[]),
            patch.object(retriever, "DocumentReader") as reader_factory,
        ):
            self.assertEqual(retriever.Retriever().retrieve("no match"), [])
        reader_factory.assert_not_called()

    def test_reports_document_read_failure_with_doc_id(self):
        results = [
            {"doc_id": "12345", "rank": 1, "similarity_score": 0.5}
        ]
        with (
            patch.object(retriever, "search_documents", return_value=results),
            patch.object(retriever, "DocumentReader") as reader_factory,
        ):
            reader = reader_factory.return_value.__enter__.return_value
            reader.get_document.side_effect = retriever.DocumentNotFoundError(
                "missing"
            )
            with self.assertRaisesRegex(
                retriever.DocumentRetrievalError,
                "DocID 12345",
            ):
                retriever.Retriever().retrieve("query")

    def test_reports_empty_document_content(self):
        results = [
            {"doc_id": "12345", "rank": 1, "similarity_score": 0.5}
        ]
        with (
            patch.object(retriever, "search_documents", return_value=results),
            patch.object(retriever, "DocumentReader") as reader_factory,
        ):
            reader = reader_factory.return_value.__enter__.return_value
            reader.get_document.return_value = {"text": " \n ", "url": "test"}
            with self.assertRaisesRegex(
                retriever.DocumentRetrievalError,
                "empty document content",
            ):
                retriever.Retriever().retrieve("query")

    def test_rejects_invalid_content_limit(self):
        for value in (0, -1, True, 1.5, "100"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "max_chars"):
                    retriever.Retriever(max_chars=value)

    def test_retrieves_actual_clueweb_document_and_special_token(self):
        results = retriever.retrieve_documents(
            "comput A-Z",
            top_k=3,
            max_chars=180,
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["doc_id"], "07056")
        self.assertIn("A-Z", results[0]["document_content"])
        self.assertIn("comput", results[0]["document_content"].casefold())
        self.assertLessEqual(len(results[0]["document_content"]), 180)


def print_corpus_example():
    query = "comput A-Z"
    results = retriever.retrieve_documents(query, top_k=3, max_chars=180)
    print(f"\nQuery: {query}")
    for result in results:
        print(
            f"Rank: {result['rank']} | DocID: {result['doc_id']} | "
            f"Similarity Score: {result['similarity_score']:.12f}"
        )
        print(f"Document Content: {result['document_content']}\n")


if __name__ == "__main__":
    unittest.main(exit=False)
    print_corpus_example()
