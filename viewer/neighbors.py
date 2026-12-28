"""Exact Morgan similarity search across a whole Chelombus cluster."""

from concurrent.futures import ProcessPoolExecutor
from heapq import nsmallest
from itertools import chain, repeat
from pathlib import Path

import duckdb
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .layouts import BUCKET_SIZE, PAGE_SIZE

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_BATCH_SIZE = 512


def _fingerprint(smiles, label):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid SMILES for {label}")
    return _MORGAN.GetFingerprint(mol)


def _scores(query_fp, rows):
    fps = [_fingerprint(smi, mid) for mid, smi in rows]
    return DataStructs.BulkTanimotoSimilarity(query_fp, fps)


def neighbors(
    root: Path, cid: int, query: str, pool: ProcessPoolExecutor | None
) -> tuple[list[str], list[str], list[float]]:
    """Return up to 2,000 hits, including exact matches, in descending similarity."""
    if cid < 0:
        raise ValueError("Cluster ID must be nonnegative")
    query_fp = _fingerprint(query, "query")
    bucket = root / "clustered" / f"bucket={cid // BUCKET_SIZE}"
    if not bucket.is_dir():
        return [], [], []
    with duckdb.connect(config={"threads": 2}) as db:
        rows = db.execute(
            "SELECT id, smiles FROM read_parquet(?) WHERE cluster_id = ?",
            [str(bucket / "*.parquet"), cid],
        ).fetchall()

    batches = (rows[i : i + _BATCH_SIZE] for i in range(0, len(rows), _BATCH_SIZE))
    # Both maps preserve input order. Only scores travel back from workers.
    run = pool.map if pool is not None else map
    scores = chain.from_iterable(run(_scores, repeat(query_fp), batches))
    # Keep IDs unsigned and numeric until after the global tie-break.
    best = nsmallest(
        PAGE_SIZE,
        ((-score, mid, smi) for score, (mid, smi) in zip(scores, rows, strict=True)),
    )
    return (
        [str(mid) for _, mid, _ in best],
        [smi for _, _, smi in best],
        [-score for score, _, _ in best],
    )
