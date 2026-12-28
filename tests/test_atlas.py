"""Small offline checks of the Faerun reader and the installed TMAP2 hooks."""

import gzip
import json
import struct
import unittest

from chelombus._atlas.render import shell
from scripts.enamine_archive.source import SERIES, extract


class PublishedMaps(unittest.TestCase):
    def test_full_rows_and_directional_bonds(self):
        for name in ("tmap_4_TMAP", "tmap_cluster_4_TMAP"):
            meta = {
                "name": name,
                "series_title": SERIES,
                "min_c": [1] * 8,
                "max_c": [1] * 8,
            }
            html = ("this.scatterMeta = " + json.dumps([meta]) + ";").encode()
            lines = [
                "const data = {",
                name + ": {",
                "x: [0,1],",
                "y: [1,0],",
                "z: [0,0],",
                r"labels: ['F/C=C\F','CC'],",
                name + "_tree: {",
                "x: [1,0],",
                "y: [0,1],",
            ]
            data = "\n".join(lines).encode()
            raw = gzip.decompress(extract(html, data, 4, 2))
            offset = 4 + struct.unpack_from("<I", raw)[0]
            self.assertEqual(struct.unpack_from("<II", raw, offset + 16), (1, 0))
            self.assertEqual(raw[offset + 40 :], b"F/C=C\\F\nCC")
            with self.assertRaisesRegex(ValueError, "expected"):
                extract(html, data, 4, 30)
            with self.assertRaisesRegex(ValueError, "Wrong cluster"):
                extract(html, data, 5, 2)

    def test_native_tmap_template(self):
        page = shell()
        self.assertIn(b'id="tb-filter"', page)
        self.assertIn(b'id="jump"', page)
        self.assertNotIn(b'<script src="https:', page)


class StaticAtlas(unittest.TestCase):
    def test_unsorted_labels_and_resume(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import duckdb

        from chelombus._atlas.cli import build

        with TemporaryDirectory() as folder:
            root = Path(folder)
            labels, out = root / "labels", root / "atlas"
            labels.mkdir()
            with duckdb.connect() as db:
                db.sql("""SELECT * FROM (VALUES
                    (18446744073709551615::UBIGINT,'CCO',313),
                    (1,'CC',0),(2,'CO',313),(3,'C',313))
                    AS t(id,smiles,cluster_id)""").write_parquet(
                    str(labels / "a.parquet")
                )
            build(labels, out, jobs=1)
            meta = json.loads((out / "metadata.json").read_text())
            self.assertEqual((meta["totalRows"], meta["uniqueClusters"]), (4, 2))
            self.assertEqual(list(out.rglob("*.html")), [out / "index.html"])
            tile = out / "cluster/313.bin"
            content = gzip.decompress(tile.read_bytes())
            length = struct.unpack_from("<I", content)[0]
            header = json.loads(content[4 : 4 + length])
            offset = (
                4
                + length
                + header["n"] * (8 + 4 * len(header["names"]))
                + 8 * header["edges"]
            )
            self.assertEqual(
                json.loads(content[offset:]),
                [["CO", "C", "CCO"], ["2", "3", "18446744073709551615"]],
            )
            time = tile.stat().st_mtime_ns
            missing = out / "cluster/0.bin"
            missing.unlink()
            build(labels, out, jobs=1)
            self.assertEqual(time, tile.stat().st_mtime_ns)
            self.assertTrue(missing.exists())
            (labels / "a.parquet").touch()
            with self.assertRaisesRegex(ValueError, "Input changed"):
                build(labels, out, jobs=1)
