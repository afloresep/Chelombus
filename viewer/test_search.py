"""Search should recognize equivalent structures without merging stereoisomers."""

import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np

from .server import Library


class SearchTests(unittest.TestCase):
    def test_projection_checks_stored_stereochemistry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bucket = root / "clustered/bucket=0"
            bucket.mkdir(parents=True)
            with duckdb.connect() as db:
                db.execute(
                    """
                    COPY (SELECT 0 AS cluster_id, 1 AS id, 'O' AS smiles
                          UNION ALL SELECT 0, 2, 'C[C@H](C1=CSC=C1)N(C=O)C[C@@H]1COC[C@H]1C')
                    TO ? (FORMAT PARQUET)
                """,
                    [str(bucket / "data.parquet")],
                )
            (root / "index.json").write_text(
                json.dumps(
                    {
                        "root": tmp,
                        "sizes": {"0": 2},
                        "representatives": [{"cluster_id": "0"}],
                    }
                )
            )
            (root / "overview.bin.gz").touch()
            np.savez(
                root / "pq.npz",
                words=np.zeros((6, 1, 7)),
                centers=np.zeros((1, 6), dtype=np.uint8),
            )
            library = Library(root)
            self.addCleanup(library.pool.shutdown)
            self.addCleanup(library.full_pool.shutdown)
            query = "C[C@@H]1COC[C@H]1CN(C=O)[C@H](C)c1ccsc1"
            self.assertEqual(library.project(query), {"index": 0, "position": 1})
            self.assertIsNone(library.project(query.replace("@@", "@"))["position"])
