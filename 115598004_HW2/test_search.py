import importlib
import unittest


search_module = importlib.import_module("115598004_HW2.search")


class SearchApiTests(unittest.TestCase):
    def test_wrapped_results_match_existing_engine(self):
        query = "comput"
        top_k = 5

        engine = search_module.SearchEngine(search_module.config.INDEX_DIR)
        try:
            original = engine.search(query, top_k)
        finally:
            engine.close()

        wrapped = search_module.search_documents(query, top_k)

        self.assertEqual(len(wrapped), len(original))
        for rank, ((doc_id, score), result) in enumerate(
            zip(original, wrapped),
            start=1,
        ):
            self.assertEqual(result["doc_id"], doc_id)
            self.assertEqual(result["rank"], rank)
            self.assertAlmostEqual(result["similarity_score"], score, places=12)

    def test_no_matching_documents_returns_empty_list(self):
        results = search_module.search_documents(
            "zzqvnonexistenttoken",
            top_k=5,
        )
        self.assertEqual(results, [])

    def test_blank_query_is_rejected(self):
        for query in ("", " \t\n "):
            with self.subTest(query=query):
                with self.assertRaisesRegex(ValueError, "query cannot be empty"):
                    search_module.search_documents(query)

    def test_invalid_top_k_is_rejected(self):
        for top_k in (0, -1, 1.5, True, "5", None):
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "top_k must be"):
                    search_module.search_documents("comput", top_k)

    def test_non_string_query_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "query must be a string"):
            search_module.search_documents(None)

    def test_numeric_and_hyphenated_tokens_are_preserved(self):
        self.assertEqual(
            search_module.tokenize("115598004 open-source"),
            ["115598004", "open-sourc"],
        )


if __name__ == "__main__":
    unittest.main()
