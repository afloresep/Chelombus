"""Convert the existing TMAP2 HTML exports to static geometry and label shards."""

import argparse
import base64
import gzip
import json
import re
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

LEVELS = [0, 2, 4, 6]
REP = 4095  # low 12 bits reserved for the row within a cluster


def read_map(path):
    html = path.read_text()
    meta = json.loads(re.search(r"const metadata = (.*);", html)[1])

    def blob(prefix):
        raw = re.search(prefix + r'"([^"]+)"', html)[1]
        return gzip.decompress(base64.b64decode(raw))

    assert meta["coordDtype"] == "uint16"
    xy = np.frombuffer(blob(r"coordsRaw = Uint8Array.from\(atob\("), "<u2")
    xy = xy.reshape(meta["nPoints"], 2).astype(float) / 65535
    xy[:, 1] = 1 - xy[:, 1]
    edges = np.frombuffer(blob(r"edgeRaw = Uint8Array.from\(atob\("), "<u4")
    edges = edges.reshape(2, meta["nEdges"]).T
    assert edges.max() < len(xy)
    ids = json.loads(blob('"ID": '))
    smiles = json.loads(blob('"SMILES": '))
    assert len(ids) == len(smiles) == len(xy)
    clusters = json.loads(blob('"Cluster": ')) if "Cluster" in meta["columns"] else None
    return xy, edges, list(zip(ids, smiles)), clusters


def tile(path, points, keys, lines):
    # Little endian. Interleave position and opaque uint32 key for GPU upload.
    records = np.empty(len(points), dtype=[("xy", "<f4", 2), ("key", "<u4")])
    records["xy"], records["key"] = points, keys
    with path.open("wb") as f:
        f.write(struct.pack("<II", len(points), len(lines)))
        records.tofile(f)
        lines.astype("<f4").tofile(f)


def labels(path, rows):
    data = json.dumps(rows, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(data, compresslevel=1, mtime=0))


def add_counts(manifest, site, index, leaves):
    if index is None:
        return
    source = json.loads(index.read_text())
    if (Path(source["root"]) / "site").resolve() != site.resolve():
        raise ValueError("Counts and map must belong to the same dataset")
    manifest["sizes"] = {str(cid): source["sizes"][str(cid)] for cid in leaves}


def build(site, out, counts_index=None):
    out.mkdir(parents=True, exist_ok=True)
    xy, edges, rows, clusters = read_map(site / "representatives_TMAP.html")
    ids = np.array(clusters, dtype=np.int64)
    assert len(set(ids)) == len(xy) and ids.min() >= 0 and ids.max() < 2**20
    by_id = {cid: i for i, cid in enumerate(ids)}
    rows = [rows[by_id[c]] if c in by_id else None for c in range(ids.max() + 1)]
    for start in range(0, len(rows), 256):
        labels(out / f"r{start // 256}.json.gz", rows[start : start + 256])

    # Each segment belongs to its first endpoint. Include the other endpoint
    # in the tile bounds to avoid dropping edges across cells.
    lines = xy[edges]
    margin = float(np.abs(lines[:, 0] - lines[:, 1]).max()) + 1e-6
    occupied = {}
    for z in LEVELS:
        size = 2**z
        cols, lines_y = np.minimum((xy * size).astype(int), size - 1).T
        cells = cols + size * lines_y
        owners = cells[edges[:, 0]]
        occupied[z] = {}
        for index in np.unique(cells).tolist():
            mask = cells == index
            owned = lines[owners == index]
            bounds = np.vstack((xy[mask], owned[:, 1]))
            # Round outwards in normalized uint16 space.
            occupied[z][index] = (
                np.concatenate(
                    (np.floor(bounds.min(0) * 65535), np.ceil(bounds.max(0) * 65535))
                )
                .astype(int)
                .tolist()
            )
            tile(out / f"t{z}-{index}.bin", xy[mask], ids[mask] * 4096 + REP, owned)

    paths = sorted(site.glob("cluster_*.html"), key=lambda p: int(p.stem.split("_")[1]))
    leaves = np.array([int(p.stem.split("_")[1]) for p in paths])
    centers = xy[[by_id[c] for c in leaves]]
    # Bound each square inside a disk smaller than half the nearest
    # available neighbour distance. No overlap between local maps.
    distances = cKDTree(centers).query(centers, k=2)[0][:, 1]
    sides = np.minimum(0.016, 0.66 * distances)
    assert np.all(sides > 0)
    index = np.column_stack([leaves, centers, sides]).astype("<f4")
    index.tofile(out / "leaves.bin")
    n = e = 0
    for path, (cid, x, y, side) in zip(paths, index):
        cid = int(cid)
        local, links, rows, _ = read_map(path)
        assert len(local) <= REP
        points = (local - 0.5) * side + [x, y]
        tile(
            out / f"l{cid}.bin",
            points,
            cid * 4096 + np.arange(len(local)),
            points[links],
        )
        labels(out / f"l{cid}.json.gz", rows)
        n += len(local)
        e += len(links)
    manifest = {
        "reps": len(xy),
        "edges": len(edges),
        "localPoints": n,
        "localEdges": e,
        "leaves": len(leaves),
        "levels": LEVELS,
        "margin": margin,
        "occupied": occupied,
    }
    add_counts(manifest, site, counts_index, leaves)
    (out / "map.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print({k: v for k, v in manifest.items() if k not in ("occupied", "sizes")})
    print(
        "Bytes",
        {
            ext: sum(p.stat().st_size for p in out.glob(ext))
            for ext in ("t*.bin", "l[0-9]*.bin", "*.gz", "map.json", "leaves.bin")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path, default="/mnt/10tb_hdd/enamine_1b/site")
    parser.add_argument("--out", type=Path, default="/tmp/chel-lod-data")
    parser.add_argument("--index", type=Path, help="Prepared viewer index.json with full counts")
    args = parser.parse_args()
    build(args.site, args.out, args.index)
