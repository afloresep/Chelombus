"""Read published TMAP2 and Faerun data as inert arrays. Never run remote JS."""

import base64
import gzip
import json
import re
import struct
import sys
import tempfile
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from matplotlib import colormaps
from scipy.spatial import cKDTree

SITE = "https://chelombus.gdb.tools"
ARCHIVE = Path("/mnt/samsung_2tb/cluster_files_enamine/tmaps_2B")
PRIMARY = "enamine_representative_TMAP.html"
SERIES = [
    "HAC",
    "Number Aromatic Atoms",
    "NumHBA",
    "NumHBD",
    "Number of Rings",
    "MW",
    "clogP",
    "Fraction Csp3",
]
NAMES = [
    "Heavy Atom Count",
    "Aromatic atoms",
    "HBA",
    "HBD",
    "Number of Rings",
    "MW (approx.)",
    "LogP (approx.)",
    "Fraction CSP3 (approx.)",
]
# Each color in the published scatter trace represents one of 256 bins.
_RGB = np.rint(colormaps["rainbow"](np.arange(256))[:, :3] * 255).astype("u4")
_KEYS = _RGB @ np.array([65536, 256, 1], dtype="u4")
_ORDER = _KEYS.argsort()
_SORTED = _KEYS[_ORDER]


def download(path, limit):
    req = Request(SITE + path, headers={"Accept-Encoding": "gzip"})
    with urlopen(req, timeout=60) as response:
        data = response
        if response.headers.get("Content-Encoding") == "gzip":
            data = gzip.GzipFile(fileobj=response)
        body = data.read(limit + 1)
        if len(body) > limit:
            raise ValueError("Unexpected source size")
        return body


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def primary(cache):
    path = cache / PRIMARY
    if not path.exists():
        atomic(path, download("/maps/" + PRIMARY, 32 << 20))
    text = path.read_text()
    meta = json.loads(re.search(r"const metadata = (.*);", text)[1])
    files = {}
    for key in ("coords", "edge"):
        encoded = re.search(key + r'Raw = Uint8Array.from\(atob\("([^"]+)"', text)[1]
        files[key + ("s" if key == "edge" else "") + ".bin"] = base64.b64decode(encoded)
    for name in meta["columns"]:
        encoded = re.search('"' + re.escape(name) + '": "([^"]+)"', text)[1]
        files["col_" + name + ".bin"] = base64.b64decode(encoded)
    ids, counts = (
        json.loads(gzip.decompress(files["col_" + k + ".bin"]))
        for k in ("Cluster", "Cluster Size")
    )
    sizes = {}
    for k, count in zip(ids, counts, strict=True):
        if sizes.setdefault(int(k), int(count)) != int(count):
            raise ValueError("Conflicting sizes for a repeated cluster ID")
    xy = np.frombuffer(gzip.decompress(files["coords.bin"]), "<u2").reshape(-1, 2)
    if len(xy) != len(ids) or len(ids) != meta["nPoints"]:
        raise ValueError("Inconsistent representative map")
    # A square of side 0.64*d lies inside the nearest-neighbor disk of radius d/2.
    spacing = cKDTree(xy).query(xy, k=2)[0][:, 1]
    files["spacing.bin"] = (spacing * 1.28 / 65535).astype("<f4").tobytes()
    meta["card"]["links"] = [
        {"label": "Zoom into cluster", "url": "#cluster/{Cluster}"}
    ]
    meta["totalRows"] = sum(sizes.values())
    meta["uniqueClusters"] = len(sizes)
    meta["edgeStrokeStyle"] = "rgba(255,255,255,0.34)"
    files["metadata.json"] = json.dumps(meta).encode()
    return files, sizes


def numbers(line, key, dtype):
    prefix = key + b": ["
    if not line.startswith(prefix) or not line.endswith(b"],"):
        raise ValueError("Unexpected array in publication")
    return np.fromstring(line[len(prefix) : -2], dtype=dtype, sep=",")


def extract(html, js, cid, expected):
    meta = json.loads(re.search(rb"this.scatterMeta = (.*);", html)[1])[0]
    if not re.fullmatch(rf"tmap_(?:cluster_)?{cid}_TMAP", meta["name"]):
        raise ValueError("Wrong cluster in source")
    if [v.casefold() for v in meta["series_title"]] != [v.casefold() for v in SERIES]:
        raise ValueError("Unknown source properties")
    lines = js.splitlines()
    key = meta["name"].encode()
    if lines[1] != key + b": {":
        raise ValueError("Wrong geometry in source")
    tree = lines.index(key + b"_tree: {")
    points = [numbers(lines[i], axis, "<f4") for i, axis in [(2, b"x"), (3, b"y")]]
    # Faerun wrote literal backslashes (including directional SMILES bonds).
    line = lines[5]
    if not line.startswith(b"labels: ['") or not line.endswith(b"'],"):
        raise ValueError("Invalid SMILES array")
    labels = line[10:-3].split(b"','")
    if any(len(a) != expected for a in (*points, labels)):
        raise ValueError(f"Map contains {len(labels):,} labels, expected {expected:,}")
    if any(not s or b"'" in s or b"<" in s or b">" in s for s in labels):
        raise ValueError("Unexpected molecule label")
    pairs = [
        numbers(lines[tree + i], axis, "<f4") for i, axis in [(1, b"x"), (2, b"y")]
    ]
    if len(pairs[0]) != len(pairs[1]) or len(pairs[0]) % 2:
        raise ValueError("Incomplete edge data")

    # The tree has coordinates, not row references. Match the published
    # float pairs exactly. Coincident rows remain separate molecule points.
    def keys(arrays):
        xy = np.column_stack(arrays)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite position")
        return xy.view("<u8").ravel()

    vertices, endpoints = keys(points), keys(pairs)
    order = vertices.argsort()
    indices = order[np.searchsorted(vertices[order], endpoints)]
    if not np.array_equal(vertices[indices], endpoints):
        raise ValueError("Tree endpoint missing from published map")
    props = []
    for j, name in enumerate(NAMES):
        lo, hi = meta["min_c"][j], meta["max_c"][j]
        if hi == lo:
            props.append(bytes(expected))
            continue
        code = np.zeros(expected, dtype="u4")
        for channel, letter in enumerate(b"rgb"):
            component = numbers(lines[8 + j * 5 + channel], bytes([letter]), "u4")
            if len(component) != expected or np.max(component) > 255:
                raise ValueError("Invalid color array")
            code = code * 256 + component
        bins = np.searchsorted(_SORTED, code).clip(max=255)
        if not np.array_equal(_SORTED[bins], code):
            raise ValueError(f"Unknown {name} palette")
        props.append(_ORDER[bins].astype("u1").tobytes())
    header = json.dumps(
        {
            "cid": cid,
            "n": expected,
            "edges": len(indices) // 2,
            "names": NAMES,
            "low": meta["min_c"],
            "high": meta["max_c"],
        }
    ).encode()
    header += b" " * (-len(header) % 4)
    coords = np.column_stack(points)
    coords -= (coords.max(axis=0) + coords.min(axis=0)) / 2
    coords /= max(np.abs(coords).max(), 1e-12)
    return gzip.compress(
        b"".join(
            [
                struct.pack("<I", len(header)),
                header,
                coords.astype("<f4").tobytes(),
                indices.astype("<u4").tobytes(),
                *props,
                b"\n".join(labels),
            ]
        ),
        compresslevel=2,
        **({"mtime": 0} if sys.version_info >= (3, 8) else {}),
    )


def retrieve(cid, expected, archive, *, offline=False):
    filename = f"tmap_{cid}_TMAP.html"
    local = archive / filename
    limit = expected * 480 + (1 << 20)
    if offline or local.is_file():
        html = local.read_bytes()
    else:
        html = download("/tmaps/" + filename, limit)
    match = re.search(rf'src="(tmap_(?:cluster_)?{cid}_TMAP\.js)"'.encode(), html)
    if match:
        name = match[1].decode()
        if offline or (local.is_file() and (archive / name).is_file()):
            js = (archive / name).read_bytes()
        else:
            js = download("/tmaps/" + name, limit)
    else:
        # Some pages (including 8210) contain a full Faerun trace inline.
        start = html.find(b"const data = {")
        end = html.find(b"</script>", start)
        if start < 0 or end < 0:
            raise ValueError("No Faerun data in the published page")
        js = html[start:end]
    return extract(html, js, cid, expected)


class Library:
    def __init__(self, cache, archive=ARCHIVE):
        self.archive = archive
        cache.mkdir(parents=True, exist_ok=True)
        self.files, self.sizes = primary(cache)
        self.tiles = cache / "atlas-v1"
        self.tiles.mkdir(exist_ok=True)
        self.locks = [threading.Lock() for _ in range(64)]
        self.downloads = threading.Semaphore(2)
        self.eviction = threading.Lock()

    def tile(self, cid):
        size = self.sizes[cid]
        path = self.tiles / f"{cid}.gz"
        with self.locks[cid % len(self.locks)]:
            with self.eviction:
                if path.exists():
                    path.touch()
                    return path.read_bytes(), "hit"
            with self.downloads:
                payload = retrieve(cid, size, self.archive)
            with self.eviction:
                atomic(path, payload)
                files = sorted(
                    (p.stat().st_mtime_ns, p.stat().st_size, p)
                    for p in self.tiles.glob("*.gz")
                )
                total = sum(size for _, size, _ in files)
                for _, length, old in files:
                    if total <= 8 << 30:
                        break
                    old.unlink()
                    total -= length
            return payload, "miss"
