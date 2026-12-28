"""Build one compact overview and export the fitted PQ search index."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from tmap import TMAP
from tmap.utils import fingerprints_from_smiles, molecular_properties
from tmap.visualization.binary import quantize_coords

from .layouts import counts

PROPERTIES = {
    "Molecular weight": "mw",
    "LogP": "logp",
    "TPSA": "tpsa",
    "Number of rings": "n_rings",
    "HBA": "hba",
    "HBD": "hbd",
}


def prepare(root: Path, cache: Path, pq: Path | None = None):
    from .export_pq import export

    cache.mkdir(parents=True, exist_ok=True)
    with (root / "representatives.csv").open() as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["cluster_id"]))
    ids = [int(row["cluster_id"]) for row in rows]
    smiles = [row["smiles"] for row in rows]
    sizes = counts(root)
    if len(ids) != len(sizes) or set(ids) != sizes.keys():
        raise ValueError("Expected exactly one representative per populated cluster")
    # Only load a trusted pipeline checkpoint here. Serving needs no pickle or GPU.
    if pq is None:
        pq = cache / "centers.npz"
        export(root / "models/clusterer.joblib", pq)
    with np.load(pq) as model:
        if ids[0] < 0 or ids[-1] >= len(model["centers"]):
            raise ValueError("Cluster ID outside the fitted PQ model")
        np.savez(cache / "pq.npz", words=model["words"], centers=model["centers"][ids])
    print(f"{sum(sizes.values()):,} rows in {len(ids):,} clusters", flush=True)
    fp = fingerprints_from_smiles(smiles, fp_type="mqn")
    if len(fp) != len(rows):
        raise ValueError("Invalid representative SMILES")
    tree = TMAP(metric="euclidean", n_neighbors=21).fit(fp)
    points = tree.embedding_.astype(float)
    points -= (points.max(axis=0) + points.min(axis=0)) / 2
    points /= np.abs(points).max()
    props = molecular_properties(smiles, properties=list(PROPERTIES.values()))
    # Little-endian, each section aligned to four bytes. Keep IDs and SMILES
    # server-side until a representative is inspected.
    arrays = [
        np.asarray([len(ids), len(tree.tree_.edges)], dtype="<u4"),
        quantize_coords(points).astype("<u2"),
        tree.tree_.edges.astype("<u4"),
        np.array(ids, dtype="<u4"),
        np.array([sizes[c] for c in ids], dtype="<u4"),
        *(props[key].astype("<f4") for key in PROPERTIES.values()),
    ]
    with gzip.open(cache / "overview.bin.gz", "wb", compresslevel=5) as output:
        for array in arrays:
            output.write(array.tobytes())
    (cache / "index.json").write_text(
        json.dumps(
            {
                "root": str(root.resolve()),
                "sizes": sizes,
                "representatives": rows,
            }
        )
    )
    print(f"Ready in {cache}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--pq", type=Path, help="Raw centers from viewer.export_pq")
    args = cli.parse_args()
    prepare(args.root, args.cache, args.pq)
