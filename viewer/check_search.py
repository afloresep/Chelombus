"""Check 60 aromatic queries against the original Parquet rows on a running server."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import duckdb
import numpy as np
from rdkit import Chem


def check(cache, base):
    index = json.loads((cache / "index.json").read_text())
    root = Path(index["root"])
    order = [int(r["cluster_id"]) for r in index["representatives"]]
    elapsed = []
    with duckdb.connect(config={"threads": 4}) as db:
        for cid in random.Random(7).sample(order, 12):
            rows = db.execute(
                """
                SELECT id, smiles FROM read_parquet(?) WHERE cluster_id = ?
                ORDER BY id, smiles
            """,
                [str(root / "clustered" / f"bucket={cid // 100}" / "*.parquet"), cid],
            ).fetchall()
            # Use the same deterministic order as ORDER BY hash(id) LIMIT 5.
            sample = db.execute(
                """
                SELECT smiles FROM read_parquet(?) WHERE cluster_id = ?
                ORDER BY hash(id) LIMIT 5
            """,
                [str(root / "clustered" / f"bucket={cid // 100}" / "*.parquet"), cid],
            ).fetchall()
            for (text,) in sample:
                query = Chem.MolToSmiles(Chem.MolFromSmiles(text))
                start = perf_counter()
                with urlopen(
                    Request(base + "/api/search", data=query.encode()), timeout=120
                ) as res:
                    hit = json.load(res)
                elapsed.append((perf_counter() - start) * 1000)
                assert order[hit["index"]] == cid and hit["position"] is not None
                stored = rows[hit["position"]][1]
                assert Chem.MolToSmiles(Chem.MolFromSmiles(stored)) == query
    print(
        f"{len(elapsed)} verified rows. Median / p95 / max (ms)",
        np.percentile(elapsed, [50, 95, 100]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8796")
    args = parser.parse_args()
    check(args.cache, args.url)
