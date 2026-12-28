"""Convert an existing Faerun archive to static tiles, without network access."""

import argparse
import json
import multiprocessing
from pathlib import Path

if __package__:
    from .source import atomic, retrieve
else:  # Standalone migration on a legacy server without TMAP2.
    from source import atomic, retrieve


def convert(args):
    cid, size, archive, dest = args
    path = dest / f"{cid}.bin"
    try:
        if not path.exists():
            data = retrieve(cid, size, archive, offline=True)
            atomic(path, data)
        path.chmod(0o644)
    except (ValueError, IndexError, OSError, KeyError, TypeError, RuntimeError) as exc:
        return f"{cid}: {exc}"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sizes", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    sizes = json.loads(args.sizes.read_text())
    args.dest.mkdir(parents=True, exist_ok=True)
    tasks = [(int(k), v, args.archive, args.dest) for k, v in sizes.items()]
    errors = 0
    with multiprocessing.Pool(args.jobs) as pool:
        for done, error in enumerate(pool.imap_unordered(convert, tasks), 1):
            if error:
                print(error, flush=True)
                errors += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} processed, {errors} failed", flush=True)
    raise SystemExit(int(errors != 0))
