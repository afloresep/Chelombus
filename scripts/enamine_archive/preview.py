"""Export the existing Enamine overview for an unlisted /tmaps/<path>/ preview."""

import argparse
import json
from pathlib import Path

from chelombus._atlas.render import publish

from .source import _KEYS, NAMES, SERIES, primary


def preview(cache, out):
    cache.mkdir(parents=True, exist_ok=True)
    files, sizes = primary(cache)
    (cache / "sizes.json").write_text(json.dumps(sizes))
    meta = json.loads(files["metadata.json"])
    meta["archive"] = {"series": SERIES, "palette": _KEYS.tolist(), "names": NAMES}
    files["metadata.json"] = json.dumps(meta).encode()
    files["legacy.js"] = Path(__file__).with_name("legacy.js").read_bytes()
    out.mkdir(parents=True, exist_ok=True)
    publish(out, files, preview=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    preview(args.cache, args.output)
