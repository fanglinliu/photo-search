import http.client
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from semantic_server import SearchHandler, create_server


class StubSearch:
    def __init__(self):
        self.calls = []

    def search(self, query, category):
        self.calls.append((query, category))
        if query == "trigger-error":
            raise RuntimeError("private model error")
        return ["dolomite-peaks", "kingfisher"]


class SemanticServerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.public = root / "public"
        self.public.mkdir()
        (self.public / "index.html").write_text("Photo Search", encoding="utf-8")
        (self.public / "app.mjs").write_text("export {};", encoding="utf-8")
        (self.public / "images").mkdir()
        (self.public / "images" / "photo.jpg").write_bytes(b"photo")
        (root / "outside.txt").write_text("private file", encoding="utf-8")
        (self.public / "linked.txt").symlink_to(root / "outside.txt")
        self.search = StubSearch()
        self.server = create_server(self.search, port=0, public_dir=self.public)
        self.addCleanup(self.server.server_close)
        self.host, self.port = self.server.server_address
        thread = threading.Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=2)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            with connection.getresponse() as response:
                return response.status, response.headers, response.read()
        finally:
            connection.close()

    def search_request(self, payload, headers=None, path="/api/search"):
        request_headers = {"Content-Type": "application/json", **(headers or {})}
        return self.request("POST", path, json.dumps(payload), request_headers)

    def test_search_returns_ordered_ids_and_trims_query(self):
        self.assertEqual(self.host, "127.0.0.1")
        status, headers, body = self.search_request(
            {"query": "  snow in the Alps\n", "category": "Nature"},
            {"Origin": f"http://{self.host}:{self.port}"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "application/json")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIsNone(headers["Access-Control-Allow-Origin"])
        self.assertEqual(json.loads(body), {"ids": ["dolomite-peaks", "kingfisher"]})
        self.assertEqual(self.search.calls, [("snow in the Alps", "Nature")])

    def test_rejects_invalid_json_fields_and_query_limits(self):
        invalid = [
            None,
            ["birds", "All"],
            {"query": "birds"},
            {"query": "birds", "category": "All", "extra": True},
            {"query": ["birds"], "category": "All"},
            {"query": "birds", "category": ["All"]},
            {"query": "birds", "category": "Unknown"},
            {"query": "   ", "category": "All"},
            {"query": "x" * 161, "category": "All"},
            {"query": "\ud800", "category": "All"},
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                self.assertEqual(self.search_request(payload)[0], 400)
        self.assertEqual(self.search.calls, [])
        self.assertEqual(self.search_request({"query": "é" * 160, "category": "All"})[0], 200)

    def test_rejects_malformed_or_unbounded_body(self):
        headers = {"Content-Type": "application/json"}
        for body in (b"{", b"\xff", b'{"query":"one","query":"two","category":"All"}'):
            with self.subTest(body=body):
                self.assertEqual(self.request("POST", "/api/search", body, headers)[0], 400)
        status, _, _ = self.request("POST", "/api/search", b"{}", {"Content-Type": "text/plain"})
        self.assertEqual(status, 415)
        for length in ("-1", "invalid", "0"):
            with self.subTest(length=length):
                status, _, _ = self.request(
                    "POST", "/api/search", b"", {**headers, "Content-Length": length}
                )
                self.assertEqual(status, 400)
        self.assertEqual(self.request("POST", "/api/search", b" " * 4097, headers)[0], 413)
        self.assertEqual(self.search.calls, [])

    def test_timeout_bounds_incomplete_request_body(self):
        headers = {"Content-Type": "application/json", "Content-Length": "10"}
        with patch.object(SearchHandler, "timeout", 0.15):
            status, _, body = self.request("POST", "/api/search", b"{", headers)
        self.assertEqual(status, 408)
        self.assertEqual(set(json.loads(body)), {"error"})
        self.assertEqual(self.search.calls, [])

    def test_rejects_cross_origin_requests_and_unknown_methods_or_routes(self):
        payload = {"query": "birds", "category": "All"}
        for headers in ({"Origin": "https://example.com"}, {"Host": f"example.com:{self.port}"}):
            with self.subTest(headers=headers):
                status, response_headers, _ = self.search_request(payload, headers)
                self.assertEqual(status, 403)
                self.assertIsNone(response_headers["Access-Control-Allow-Origin"])
        self.assertEqual(self.search_request(payload, path="/api/other")[0], 404)
        self.assertEqual(self.request("GET", "/api/search")[0], 404)
        self.assertEqual(self.request("OPTIONS", "/api/search")[0], 501)
        self.assertEqual(self.search.calls, [])

    def test_serves_static_files_and_blocks_paths_outside_public(self):
        status, headers, body = self.request("GET", "/")
        self.assertEqual((status, body), (200, b"Photo Search"))
        self.assertEqual(headers.get_content_type(), "text/html")
        status, headers, body = self.request("GET", "/app.mjs?v=1")
        self.assertEqual((status, body), (200, b"export {};"))
        self.assertIn(headers.get_content_type(), {"text/javascript", "application/javascript"})
        status, headers, body = self.request("HEAD", "/images/photo.jpg")
        self.assertEqual((status, headers["Content-Length"], body), (200, "5", b""))
        for path in ("/images/", "/%2e%2e/outside.txt", "/linked.txt", "/missing", "/%00"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)

    def test_errors_hide_details_and_requests_are_not_logged(self):
        output = io.StringIO()
        with redirect_stderr(output):
            status, _, body = self.search_request({"query": "trigger-error", "category": "All"})
            self.request("GET", "/missing?private-search-text")
        self.assertEqual(status, 500)
        self.assertEqual(set(json.loads(body)), {"error"})
        self.assertNotIn(b"private model error", body)
        self.assertNotIn("trigger-error", output.getvalue())
        self.assertNotIn("private-search-text", output.getvalue())


if __name__ == "__main__":
    unittest.main()
