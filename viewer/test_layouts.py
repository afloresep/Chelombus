"""Run with python -m unittest viewer.test_layouts."""

import json
import tempfile
import unittest
from pathlib import Path

import duckdb

from viewer.layouts import counts, layout, members


class LayoutTests(unittest.TestCase):
    def test_pages_preserve_unsigned_ids_and_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bucket = root / "clustered" / "bucket=1"
            bucket.mkdir(parents=True)
            # Split equal IDs between files and across the page boundary.
            largest = 2**64 - 1
            with duckdb.connect() as con:
                con.execute(
                    """
                    COPY (
                        SELECT (18446744073709551615 - i)::UBIGINT AS id,
                               'C' AS smiles, 100 AS cluster_id
                        FROM range(2000) r(i)
                    ) TO ? (FORMAT PARQUET)
                    """,
                    [str(bucket / "a.parquet")],
                )
                con.execute(
                    """
                    COPY (
                        SELECT 18446744073709551615::UBIGINT AS id,
                               'N' AS smiles, 100 AS cluster_id
                        UNION ALL SELECT 1::UBIGINT, 'O', 101
                    ) TO ? (FORMAT PARQUET)
                    """,
                    [str(bucket / "b.parquet")],
                )
            self.assertEqual(counts(root), {100: 2001, 101: 1})
            expected = [str(i) for i in range(largest - 1999, largest + 1)]
            self.assertEqual(members(root, 100, 0), (expected, ["C"] * 2000, 2001))
            self.assertEqual(members(root, 100, 1), ([str(largest)], ["N"], 2001))
            self.assertEqual(members(root, 100, 2), ([], [], 2001))

    def test_small_pages_keep_all_points(self):
        for n in range(6):
            with self.subTest(n=n):
                smiles = ["C", "CC", "CCC", "CCCC", "CCO"][:n]
                result = layout(list(map(str, range(n))), smiles)
                json.dumps(result, allow_nan=False)
                self.assertEqual(len(set(zip(result["x"], result["y"]))), n)
                self.assertEqual(len(result["edges"]), max(0, n - 1))
                for name in ("Molecular weight", "LogP", "TPSA", "Number of rings", "HBA", "HBD"):
                    self.assertEqual(len(result["props"][name]), n)

    def test_invalid_row_is_not_dropped(self):
        with self.assertRaisesRegex(ValueError, "id2"):
            layout(["id1", "id2", "id3"], ["C", "", "N"])
