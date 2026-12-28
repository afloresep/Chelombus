"""Measure cluster count aggregation for two real Parquet prefixes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np

from .layouts import PAGE_SIZE


def run(root):
    files = sorted(
        (root / "clustered").glob("bucket=*/*.parquet"),
        key=lambda path: (int(path.parent.name.split("=")[1]), path.name),
    )
    print("Parquet bytes", sum(f.stat().st_size for f in files))
    # No re-clustering. The 100M prefix may cut the last cluster.
    with duckdb.connect(config={"threads": 4}) as db:
        for clause in ["LIMIT 100000000", ""]:
            times = []
            for _ in range(5):
                start = perf_counter()
                rows = db.execute(
                    f"""
                    SELECT cluster_id, count(*) FROM (
                        SELECT cluster_id FROM read_parquet(?) {clause}
                    ) GROUP BY cluster_id
                """,
                    [[str(f) for f in files]],
                ).fetchall()
                times.append(perf_counter() - start)
            sizes = np.array([s for cid, s in rows])
            print(
                json.dumps(
                    {
                        "rows": int(sizes.sum()),
                        "clusters": len(rows),
                        "pages": int(np.ceil(sizes / PAGE_SIZE).sum()),
                        "seconds": times,
                        "size_percentiles": np.percentile(
                            sizes, [0, 50, 95, 99, 100]
                        ).tolist(),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
