"""Read paged Chelombus clusters and compute their secondary maps."""

from pathlib import Path

import duckdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from tmap import TMAP

PAGE_SIZE = 2_000
BUCKET_SIZE = 100  # scripts/pipeline/03_group_by_cluster.py


def counts(root: Path) -> dict[int, int]:
    """Read only the cluster_id column across all stage 3 buckets."""
    pattern = root / "clustered" / "bucket=*" / "*.parquet"
    with duckdb.connect() as con:
        rows = con.execute(
            "SELECT cluster_id, count(*) FROM read_parquet(?) GROUP BY cluster_id",
            [str(pattern)],
        ).fetchall()
    return dict(rows)


def members(
    root: Path, cid: int, page: int, *, size: int = PAGE_SIZE
) -> tuple[list[str], list[str], int]:
    """Return one zero-based page and the full cluster size, even past the end."""
    if cid < 0 or page < 0:
        raise ValueError("Cluster ID and page must be nonnegative")
    bucket = root / "clustered" / f"bucket={cid // BUCKET_SIZE}"
    if not bucket.is_dir():
        return [], [], 0
    params = [str(bucket / "*.parquet"), cid]
    offset = page * size
    with duckdb.connect() as con:
        total = con.execute(
            "SELECT count(*) FROM read_parquet(?) WHERE cluster_id = ?", params
        ).fetchone()[0]
        if offset >= total:
            return [], [], total

        # Order as UBIGINT, then convert directly to text for JavaScript.
        rows = con.execute(
            """
            SELECT CAST(id AS VARCHAR) AS id_text, smiles
            FROM read_parquet(?) WHERE cluster_id = ?
            ORDER BY id, smiles LIMIT ? OFFSET ?
            """,
            [*params, size, offset],
        ).fetchall()
    return [row[0] for row in rows], [row[1] for row in rows], total


def discrete_properties(mol):
    """Same ring, acceptor and donor definitions as TMAP2 molecular_properties."""
    return {
        "Number of rings": mol.GetNumBonds()
        - mol.GetNumAtoms()
        + len(Chem.GetMolFrags(mol)),
        "HBA": rdMolDescriptors.CalcNumHBA(mol),
        "HBD": rdMolDescriptors.CalcNumHBD(mol),
    }


def _features(batch, *, mqn=False):
    ids, smiles = batch
    n = len(ids)
    # Share the RDKit parse between stage 6 fingerprints and colour layers.
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = np.empty((n, 42 if mqn else 2048), dtype=np.float32 if mqn else np.uint8)
    props = {
        key: []
        for key in ("Molecular weight", "LogP", "TPSA", "Number of rings", "HBA", "HBD")
    }
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            raise ValueError(f"Invalid SMILES for ID {ids[i]}")
        fps[i] = (
            rdMolDescriptors.MQNs_(mol) if mqn else generator.GetFingerprintAsNumPy(mol)
        )
        props["Molecular weight"].append(Descriptors.ExactMolWt(mol))
        props["LogP"].append(Descriptors.MolLogP(mol))
        props["TPSA"].append(rdMolDescriptors.CalcTPSA(mol))
        for key, value in discrete_properties(mol).items():
            props[key].append(value)

    return fps, props


def layout(
    ids: list[str], smiles: list[str], pool=None, tree_pool=None, *, params=None
) -> dict:
    """Build a Morgan/Jaccard TMAP, preserving input order and molecule IDs."""
    n = len(smiles)
    if len(ids) != n:
        raise ValueError("IDs and SMILES must have equal lengths")

    if pool and n >= 250:
        batches = [(ids[i : i + 125], smiles[i : i + 125]) for i in range(0, n, 125)]
        # Limit queued work so a full-cluster job can share RDKit workers
        # with subsequent requests for previews and search.
        parts = []
        for i in range(0, len(batches), 24):
            parts.extend(pool.map(_features, batches[i : i + 24]))
        fps = np.concatenate([part[0] for part in parts])
        props = {name: [v for _, p in parts for v in p[name]] for name in parts[0][1]}
    else:
        fps, props = _features((ids, smiles))

    if tree_pool:
        result = tree_pool.submit(_tree, fps, params).result()
    else:
        result = _tree(fps, params)
    return {**result, "props": props}


def _tree(fps, params=None):
    n = len(fps)
    if n < 3:
        x = [-0.5, 0.5] if n == 2 else [0.0] * n
        y = [0.0] * n
        edges = [[0, 1]] if n == 2 else []
    else:
        options = dict(
            params or {"metric": "jaccard", "n_neighbors": 20, "layout_iterations": 100}
        )
        options["n_neighbors"] = min(options["n_neighbors"], n - 1)
        model = TMAP(**options).fit(fps)
        edges = model.tree_.edges.tolist()
        x, y = model.embedding_.T.tolist()
        if n == 3:
            # OGDF places all three vertices at the same coordinates.
            x, y = [-0.5, 0.5, 0.0], [-0.4, -0.4, 0.4]
    return {"x": x, "y": y, "edges": edges}
