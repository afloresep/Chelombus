"""Run with python -m unittest viewer.test_neighbors."""

import tempfile
import unittest
from pathlib import Path

import duckdb

from viewer.neighbors import neighbors


class NeighborTests(unittest.TestCase):
    def test_global_top_hits_and_numeric_ties(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bucket = root / "clustered" / "bucket=1"
            bucket.mkdir(parents=True)
            largest = 2**64 - 1
            with duckdb.connect() as db:
                # The three best hits are beyond the first page in ID order.
                db.execute(
                    """
                    COPY (
                        SELECT i::UBIGINT AS id, 'N' AS smiles, 100 AS cluster_id
                        FROM range(1, 2001) r(i)
                        UNION ALL SELECT 2001::UBIGINT, 'CC', 100
                        UNION ALL SELECT 18446744073709551615::UBIGINT, 'OCC', 100
                        UNION ALL SELECT 18446744073709551615::UBIGINT, 'CCO', 100
                        UNION ALL SELECT 0::UBIGINT, 'CCO', 101
                    ) TO ? (FORMAT PARQUET)
                    """,
                    [str(bucket / "data.parquet")],
                )
            ids, smiles, scores = neighbors(root, 100, "CCO", None)
            self.assertEqual(ids[:3], [str(largest), str(largest), "2001"])
            self.assertEqual(ids[3:], list(map(str, range(1, 1998))))
            self.assertEqual(smiles, ["CCO", "OCC", "CC"] + ["N"] * 1997)
            self.assertEqual(scores, [1.0, 1.0, 1 / 7] + [0.0] * 1997)
