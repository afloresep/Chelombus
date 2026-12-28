"""Small density tiles for zooming over large clusters without loading their rows."""

import gzip
import json
import math
import struct
import tempfile
from pathlib import Path

MIN_ROWS = 500_000
SIDE = 512


def density(tile: Path, cid: int, count: int) -> bytes:
    """Read just the coordinates. Match the atlas canvas's pixel and alpha rules."""
    with gzip.open(tile) as f:
        length = struct.unpack("<I", f.read(4))[0]
        header = json.loads(f.read(length))
        if header["cid"] != cid or header["n"] != count:
            raise ValueError(f"Inconsistent tile for cluster {cid}")
        xy = f.read(count * 8)
    if len(xy) != count * 8:
        raise ValueError(f"Missing coordinates for cluster {cid}")
    pixels = bytearray(SIDE * SIDE)
    for x, y in struct.iter_unpack("<ff", xy):
        col = math.floor((x + 1) * 0.49 * SIDE + 4.5)
        row = math.floor((1 - y) * 0.49 * SIDE + 4.5)
        offset = row * SIDE + col
        # The viewer's opacity saturates at four molecules per pixel.
        if pixels[offset] < 4:
            pixels[offset] += 1
    return gzip.compress(pixels, mtime=0)


def previews(site: Path, sizes: dict) -> None:
    """Build missing previews alongside the immutable cluster binaries."""
    folder = site / "preview"
    for cid, count in sizes.items():
        if count < MIN_ROWS:
            continue
        dest = folder / f"{cid}.bin"
        tile = site / "cluster" / dest.name
        if dest.exists() and dest.stat().st_mtime_ns >= tile.stat().st_mtime_ns:
            continue
        folder.mkdir(exist_ok=True)
        data = density(tile, int(cid), count)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(data)
        temp = Path(f.name)
        temp.chmod(0o644)
        temp.replace(dest)


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    with gzip.open(root / "col_Cluster.bin") as ids:
        clusters = json.load(ids)
    with gzip.open(root / "col_Cluster Size.bin") as counts:
        previews(root, dict(zip(clusters, json.load(counts))))
