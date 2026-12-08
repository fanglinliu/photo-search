import argparse
import json
import mimetypes
import os
import shutil
import stat
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic
from urllib.parse import unquote


HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PUBLIC_DIR = Path(__file__).resolve().parent / "public"
MAX_BODY_BYTES = 4096
MAX_QUERY_CHARS = 160
CATEGORIES = {"All", "Nature", "Wildlife", "Architecture", "Food", "Space"}


class SearchHandler(BaseHTTPRequestHandler):
    timeout = 5
    server_version = "PhotoSearch"
    sys_version = ""

    def __init__(self, *args, search, public_dir):
        self.search = search
        self.public_dir = public_dir
        super().__init__(*args)

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def parse_request(self):
        if not super().parse_request() or self.request_version == "HTTP/0.9":
            return False
        hosts = self.headers.get_all("Host", [])
        port = self.server.server_port
        suffix = "" if port == 80 else f":{port}"
        allowed_hosts = {f"{host}{suffix}" for host in (HOST, "localhost")}
        if len(hosts) != 1 or hosts[0].lower() not in allowed_hosts:
            self.send_error(HTTPStatus.FORBIDDEN)
            return False
        return True

    def log_message(self, *_args):
        pass

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_error(self, code, message=None, explain=None):
        self.send_json(code, {"error": HTTPStatus(code).phrase})

    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        raw_path = self.path.partition("?")[0]
        try:
            if not raw_path.startswith("/"):
                raise ValueError
            relative = unquote(raw_path, errors="strict").lstrip("/") or "index.html"
            path = (self.public_dir / relative).resolve(strict=True)
            if not path.is_relative_to(self.public_dir) or not path.is_file():
                raise ValueError
            file = path.open("rb")
        except (OSError, RuntimeError, ValueError):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        with file:
            file_stat = os.fstat(file.fileno())
            if not stat.S_ISREG(file_stat.st_mode):
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_stat.st_size))
            self.end_headers()
            if self.command == "GET":
                shutil.copyfileobj(file, self.wfile)

    do_HEAD = do_GET

    def do_POST(self):
        if self.path != "/api/search":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        origins = self.headers.get_all("Origin", [])
        if origins and origins != [f"http://{self.headers['Host'].lower()}"]:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        content_types = self.headers.get_all("Content-Type", [])
        if len(content_types) != 1 or self.headers.get_content_type() != "application/json":
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return

        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        raw_size = lengths[0]
        if not (raw_size.isascii() and raw_size.isdecimal()):
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        digits = raw_size.lstrip("0") or "0"
        if len(digits) > len(str(MAX_BODY_BYTES)):
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        size = int(digits)
        if size > MAX_BODY_BYTES:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return

        try:
            query, category = self.read_search(size)
        except TimeoutError:
            self.send_error(HTTPStatus.REQUEST_TIMEOUT)
            return
        except (ValueError, RecursionError):
            self.send_error(HTTPStatus.BAD_REQUEST)
            return

        try:
            ids = self.search.search(query, category)
        except Exception:
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.send_json(HTTPStatus.OK, {"ids": ids})

    def read_search(self, size):
        body = bytearray()
        deadline = monotonic() + self.timeout
        try:
            while len(body) < size:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(remaining)
                chunk = self.rfile.read1(size - len(body))
                if not chunk:
                    raise ValueError
                body.extend(chunk)
        finally:
            self.connection.settimeout(self.timeout)

        # Preserve duplicate keys so each required field must occur exactly once.
        pairs = json.loads(body.decode("utf-8"), object_pairs_hook=tuple)
        if not isinstance(pairs, tuple) or len(pairs) != 2:
            raise ValueError
        fields = dict(pairs)
        if fields.keys() != {"query", "category"}:
            raise ValueError
        query, category = fields["query"], fields["category"]
        if not isinstance(query, str) or not isinstance(category, str):
            raise ValueError
        query = query.strip()
        if not 0 < len(query) <= MAX_QUERY_CHARS or category not in CATEGORIES:
            raise ValueError
        query.encode("utf-8")
        return query, category


def create_server(search, port=DEFAULT_PORT, public_dir=PUBLIC_DIR):
    handler = partial(SearchHandler, search=search, public_dir=Path(public_dir).resolve())
    return ThreadingHTTPServer((HOST, port), handler)


def main():
    parser = argparse.ArgumentParser(description="Run the local photo search server.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    from semantic_search import SemanticSearch

    with create_server(SemanticSearch(), port=args.port) as server:
        print(f"Photo Search is running at http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
