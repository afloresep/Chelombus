"""One TMAP2 page for every published Enamine map."""

import argparse
import mimetypes
import re
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit

from chelombus._atlas.render import assets, shell

from .source import ARCHIVE, Library

HERE = Path(__file__).parent


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = unquote(urlsplit(self.path).path).removeprefix("/")
        lib = self.server.library
        try:
            if path in ("", "index.html"):
                return self.send(shell(), "text/html; charset=utf-8")
            if path in assets():
                file = assets()[path]
                return self.send(file.read_bytes(), mimetypes.guess_type(path)[0])
            if path in lib.files:
                return self.send(
                    lib.files[path],
                    "application/json"
                    if path.endswith(".json")
                    else "application/octet-stream",
                )
            match = re.fullmatch(r"cluster/(\d{1,6})", path)
            if not match or int(match[1]) not in lib.sizes:
                return self.send_error(404)
            payload, cache = lib.tile(int(match[1]))
            return self.send(payload, "application/octet-stream", cache)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except HTTPError as exc:
            self.send_error(
                404 if exc.code == 404 else 502, "Published map unavailable"
            )
        except (URLError, TimeoutError):
            self.send_error(503, "Could not reach the published dataset")
        except (ValueError, OSError, IndexError, KeyError, RuntimeError, TypeError):
            traceback.print_exc()
            self.send_error(502, "Cannot verify the source map")

    def send(self, payload, mime, cache=None):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        if cache:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("X-Atlas-Cache", cache)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/chelombus/published"
    )
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--port", type=int, default=8862)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.library = Library(args.cache, args.archive)
    shell()
    print(f"http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
