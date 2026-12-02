import importlib
import re
import sys
import unittest
from pathlib import Path


search_module = importlib.import_module("115598004_HW2.search")
reader_module = importlib.import_module("LLM.document_reader")
hw1_directory = Path(__file__).resolve().parents[1] / "115598004_HW1"
sys.path.insert(0, str(hw1_directory))
try:
    hw1_module = importlib.import_module("main")
finally:
    sys.path.remove(str(hw1_directory))
    sys.modules.pop("config", None)


class DocumentReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.query_results = search_module.search_documents("comput", top_k=3)
        cls.reader = reader_module.DocumentReader()

    @classmethod
    def tearDownClass(cls):
        cls.reader.close()

    def test_reads_documents_returned_by_hw2_search(self):
        self.assertEqual(
            [result["doc_id"] for result in self.query_results],
            ["10936", "10947", "07056"],
        )

        indexed_urls = {}
        with self.reader.documents_path.open(encoding="utf-8-sig") as source:
            next(source)
            for line in source:
                fields = line.rstrip("\r\n").split("\t")
                if fields[0] in {result["doc_id"] for result in self.query_results}:
                    indexed_urls[fields[0]] = fields[1]

        for result in self.query_results:
            with self.subTest(doc_id=result["doc_id"]):
                document = self.reader.get_document(result["doc_id"])
                self.assertEqual(
                    document["warc_id"][-5:],
                    document["doc_id"],
                )
                self.assertEqual(document["url"], indexed_urls[document["doc_id"]])
                self.assertTrue(document["text"].strip())
                self.assertNotRegex(
                    document["text"],
                    re.compile(r"<[^>]+>"),
                )
                self.assertIn("comput", search_module.tokenize(document["text"]))

    def test_text_matches_hw1_extraction_from_original_warc_records(self):
        for result in self.query_results:
            with self.subTest(doc_id=result["doc_id"]):
                document = self.reader.get_document(result["doc_id"])
                raw_content, warc_id, url = self.reader._read_raw_record(
                    result["doc_id"]
                )
                self.assertEqual(document["warc_id"], warc_id)
                self.assertEqual(document["url"], url)
                self.assertEqual(
                    document["text"],
                    hw1_module.extract_text(raw_content),
                )

    def test_missing_indexed_document_has_explicit_error(self):
        with self.assertRaises(reader_module.DocumentNotFoundError):
            self.reader.get_document("99999")

    def test_invalid_doc_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "five-digit string"):
            self.reader.get_document("../10936")

    def test_html_cleanup_preserves_numbers_and_special_tokens(self):
        content = (
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n\r\n"
            b"<html><head><title>Results 42</title></head>"
            b"<body><p>Document ID: 115598004 &amp; C++</p>"
            b"<script>hidden secret</script></body></html>"
        )
        text, encoding, fallback = self.reader._extract_text(content, "12345")
        self.assertIn("Results 42", text)
        self.assertIn("115598004", text)
        self.assertIn("C++", text)
        self.assertNotIn("hidden secret", text)
        self.assertEqual(encoding, "utf-8")
        self.assertFalse(fallback)

    def test_unknown_encoding_falls_back_to_utf8(self):
        content = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/html; charset=x-unknown-encoding\r\n\r\n"
            b"<p>Number 123 and token @ABC</p>"
        )
        text, encoding, fallback = self.reader._extract_text(content, "12345")
        self.assertIn("Number 123 and token @ABC", text)
        self.assertEqual(encoding, "utf-8")
        self.assertTrue(fallback)

    def test_invalid_utf8_falls_back_with_replacement(self):
        content = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/html; charset=utf-8\r\n\r\n"
            b"<p>Number 123 and token \xff</p>"
        )
        text, encoding, fallback = self.reader._extract_text(content, "12345")
        self.assertIn("Number 123 and token", text)
        self.assertIn("\ufffd", text)
        self.assertEqual(encoding, "utf-8")
        self.assertTrue(fallback)

    def test_empty_html_has_explicit_error(self):
        content = (
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n"
            b"<html><script>only hidden content</script></html>"
        )
        with self.assertRaises(reader_module.EmptyDocumentError):
            self.reader._extract_text(content, "12345")


if __name__ == "__main__":
    unittest.main()
