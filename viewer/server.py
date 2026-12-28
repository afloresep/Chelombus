"""Local single-page chemical space explorer. Serve only the prepared dataset."""

import argparse
import gzip
import hashlib
import json
import mimetypes
import multiprocessing
import re
import sqlite3
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import duckdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from tmap.visualization.tmapviz import VENDOR_DIR

from .layouts import BUCKET_SIZE, PAGE_SIZE, layout, members

HERE = Path(__file__).resolve().parent
ASSETS = {"/": HERE / "static/index.html"}
for name in ["app.js", "style.css", "map.js", "filters.js"]:
    ASSETS["/" + name] = HERE / "static" / name
for name in ["regl.min.js", "regl-scatterplot.esm.js", "pub-sub-es.js"]:
    ASSETS["/vendor/" + name] = VENDOR_DIR / name
ASSETS["/drawer.js"] = HERE / "node_modules/smiles-drawer/dist/smiles-drawer.min.js"


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


def canonical_match(batch):
    """Compare the stored structures, including stereochemistry, on a text miss."""
    offset, rows, target = batch
    for i, (text,) in enumerate(rows):
        mol = Chem.MolFromSmiles(text)
        if mol is not None and Chem.MolToSmiles(mol) == target:
            return offset + i
    return None


class Library:
    def __init__(self, cache: Path):
        index = json.loads((cache / "index.json").read_text())
        self.root = Path(index["root"])
        self.sizes = {int(k): v for k, v in index["sizes"].items()}
        self.reps = index["representatives"]
        self.overview = (cache / "overview.bin.gz").read_bytes()
        with np.load(cache / "pq.npz") as model:
            self.words, self.centers = model["words"], model["centers"]
        self.pool = ProcessPoolExecutor(
            6, mp_context=multiprocessing.get_context("spawn")
        )
        self.version = (cache / "index.json").stat().st_mtime_ns
        self.project = lru_cache(maxsize=256)(self._project)
        self.cache = cache / "pages.sqlite"
        self.lock = threading.Lock()
        self.full_lock = threading.Lock()
        # OGDF is not thread-safe. A long full layout must not hold the
        # interactive layout lock, so give it a separate process.
        self.full_pool = ProcessPoolExecutor(
            1, mp_context=multiprocessing.get_context("spawn")
        )
        with sqlite3.connect(self.cache) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS pages"
                "(key TEXT PRIMARY KEY, accessed INTEGER, body BLOB)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS recent ON pages(accessed)")

    def _project(self, smiles):
        if not smiles or any(c.isspace() for c in smiles):
            raise ValueError("Enter a single SMILES string.")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(
                "Could not parse SMILES. Check the structure and try again."
            )
        # Same symmetric PQ distances as PQKMeans.predict, restricted to
        # populated centres. One query requires only m x k distance entries.
        vec = np.asarray(rdMolDescriptors.MQNs_(mol), np.float32)
        blocks = vec.reshape(len(self.words), 1, -1)
        code = np.square(self.words - blocks).sum(axis=2).argmin(axis=1)
        query = self.words[np.arange(len(code)), code]
        distances = np.square(self.words - query[:, None, :]).sum(axis=2)
        scores = np.zeros(len(self.centers), np.float32)
        for i, row in enumerate(distances):
            scores += row[self.centers[:, i]]
        idx = int(scores.argmin())
        cid = int(self.reps[idx]["cluster_id"])
        # Pipeline inputs may use aromatic or Kekulé canonical SMILES.
        # Retain stereochemistry and also try the original spelling. Use the same
        # order as members() so a hit can open the correct page directly.
        bucket = self.root / "clustered" / f"bucket={cid // BUCKET_SIZE}" / "*.parquet"
        with duckdb.connect(config={"threads": 2}) as db:
            match = db.execute(
                """
                SELECT pos FROM (
                  SELECT smiles, row_number() OVER (ORDER BY id, smiles) - 1 AS pos
                  FROM read_parquet(?) WHERE cluster_id = ?
                ) WHERE smiles IN (?, ?, ?) ORDER BY pos LIMIT 1
            """,
                [
                    str(bucket),
                    cid,
                    smiles,
                    Chem.MolToSmiles(mol),
                    Chem.MolToSmiles(mol, kekuleSmiles=True),
                ],
            ).fetchone()
            if match:
                return {"index": idx, "position": match[0]}
            # Canonicalizing just the query misses alternative ring orderings.
            # Only scan this one cluster and preserve the same order as members.
            rows = db.execute(
                """
                SELECT smiles FROM read_parquet(?) WHERE cluster_id = ?
                ORDER BY id, smiles
            """,
                [str(bucket), cid],
            ).fetchall()
        target = Chem.MolToSmiles(mol)
        batches = ((i, rows[i : i + 512], target) for i in range(0, len(rows), 512))
        matches = self.pool.map(canonical_match, batches)
        return {
            "index": idx,
            "position": next((i for i in matches if i is not None), None),
        }

    def page(self, cid, page, query=None, full=False):
        if page * PAGE_SIZE >= self.sizes.get(cid, 0) or page < 0:
            raise KeyError
        key = f"{self.version}/v2/{cid}/{page}"
        if full:
            key += "/all"
        if query:
            key += "/" + hashlib.sha256(query.encode()).hexdigest()
        # Serialize OGDF and coalesce duplicate misses. Hits bypass the lock.
        with sqlite3.connect(self.cache) as db:
            hit = db.execute("SELECT body FROM pages WHERE key=?", [key]).fetchone()
            if hit:
                db.execute(
                    "UPDATE pages SET accessed=? WHERE key=?", [time.time_ns(), key]
                )
                return hit[0], "hit"
        with self.full_lock if full else self.lock, sqlite3.connect(self.cache) as db:
            hit = db.execute("SELECT body FROM pages WHERE key=?", [key]).fetchone()
            if hit:
                return hit[0], "hit"
            total = self.sizes[cid]
            if query:
                from .neighbors import neighbors

                ids, smiles, scores = neighbors(self.root, cid, query, self.pool)
            else:
                ids, smiles, actual = members(
                    self.root, cid, page, size=total if full else PAGE_SIZE
                )
                if actual != total or len(ids) != (
                    total if full else min(PAGE_SIZE, total - page * PAGE_SIZE)
                ):
                    raise RuntimeError("Dataset changed. Rebuild the overview.")
            data = layout(ids, smiles, self.pool, self.full_pool if full else None)
            data.update(
                ids=ids, smiles=smiles, cid=cid, page=page, total=total, full=full
            )
            if query:
                data["props"]["Tanimoto"] = scores
            body = gzip.compress(encode(data), compresslevel=2)
            db.execute("INSERT INTO pages VALUES(?,?,?)", [key, time.time_ns(), body])
            db.execute(
                "DELETE FROM pages WHERE key IN "
                "(SELECT key FROM pages ORDER BY accessed DESC LIMIT -1 OFFSET 1024)"
            )
            return body, "miss"


class Handler(BaseHTTPRequestHandler):
    def send(
        self, body, mime="application/json", status=200, compressed=False, cache=None
    ):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header(
            "Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache"
        )
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        if cache:
            self.send_header("X-Layout-Cache", cache)
        self.end_headers()
        self.wfile.write(body)

    def dispatch(self):
        library = self.server.library
        path = self.path
        if self.command == "POST":
            match = re.fullmatch(r"/api/neighbors/(\d{1,8})", path)
            if path != "/api/search" and not match:
                raise KeyError
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 2048:
                raise ValueError("Enter a SMILES string up to 2,048 bytes.")
            smiles = self.rfile.read(size).decode().strip()
            if match:
                if not smiles or Chem.MolFromSmiles(smiles) is None:
                    raise ValueError("Invalid SMILES")
                body, cache = library.page(int(match[1]), 0, smiles)
                return self.send(body, compressed=True, cache=cache)
            return self.send(encode(library.project(smiles)))
        if path in ASSETS:
            file = ASSETS[path]
            return self.send(file.read_bytes(), mimetypes.guess_type(file)[0])
        if path == "/api/overview":
            return self.send(
                library.overview, "application/octet-stream", compressed=True
            )
        if match := re.fullmatch(r"/api/cluster/(\d{1,8})", path):
            body, cache = library.page(int(match[1]), 0, full=True)
            return self.send(body, compressed=True, cache=cache)
        if match := re.fullmatch(r"/api/rep/(\d{1,8})", path):
            return self.send(encode(library.reps[int(match[1])]))
        if match := re.fullmatch(r"/api/page/(\d{1,8})/(\d{1,8})", path):
            body, cache = library.page(int(match[1]), int(match[2]))
            return self.send(body, compressed=True, cache=cache)
        raise KeyError

    def do_GET(self):
        try:
            self.dispatch()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (KeyError, IndexError):
            self.send(encode({"error": "Map not found."}), status=404)
        except ValueError as exc:
            self.send(encode({"error": str(exc)}), status=400)
        except Exception:  # noqa: BLE001 - isolate the HTTP request and report a generic error
            traceback.print_exc()
            self.send(encode({"error": "Could not load this map."}), status=500)

    do_POST = do_GET


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--host", default="127.0.0.1")
    cli.add_argument("--port", type=int, default=8796)
    args = cli.parse_args()
    if not ASSETS["/drawer.js"].exists():
        cli.error("Run npm ci --prefix viewer first.")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.library = Library(args.cache)
    print(f"http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.library.pool.shutdown()
        server.library.full_pool.shutdown()
