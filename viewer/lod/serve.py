"""Loopback HTTP server for the pilot. Only serve the UI and generated files."""

import argparse
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def do_GET(self):
        self.do_HEAD(send=True)

    def do_HEAD(self, send=False):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html", "/map.js"):
            file = Path(__file__).with_name(path[1:] or "index.html")
        elif re.fullmatch(
            r"/data/(map\.json|leaves\.bin|[lt]\d+(-\d+)?\.bin|[rl]\d+\.json\.gz)", path
        ):
            file = Path(self.directory) / path[6:]
        else:
            return self.send_error(404)
        if not file.is_file():
            return self.send_error(404)
        with file.open("rb") as src:
            self.send_response(200)
            self.send_header(
                "Content-Type", self.guess_type(str(file).removesuffix(".gz"))
            )
            if file.suffix == ".gz":
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(file.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if send:
                self.copyfile(src, self.wfile)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/tmp/chel-lod-data")
    parser.add_argument("--port", type=int, default=8865)
    args = parser.parse_args()
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), partial(Handler, directory=args.data)
    )
    print(f"http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
