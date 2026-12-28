"""Behavior of the public, notebook and CLI entry points."""

import gzip
import json
import struct
from urllib.request import urlopen

import pandas as pd
import pytest
from tmap import TMAP

from chelombus import NestedTMAP
from chelombus._atlas.cli import main


def rows(path):
    raw = gzip.decompress(path.read_bytes())
    end = 4 + struct.unpack_from("<I", raw)[0]
    h = json.loads(raw[4:end])
    pos = end + h["n"] * (8 + 4 * len(h["names"])) + 8 * h["edges"]
    smiles, ids = json.loads(raw[pos:])
    return list(zip(ids, smiles, strict=True))


def test_dataframe_show_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr("chelombus._atlas.density.MIN_ROWS", 3)
    df = pd.DataFrame(
        {"smiles": ["CO", "C", "CO", "CCN"], "cluster_id": [10, 4, 10, 10]}
    )
    atlas = NestedTMAP().fit(df)
    assert (atlas.n_molecules_, atlas.n_clusters_) == (4, 2)
    page = atlas.write_static(tmp_path / "site")
    assert page.is_file()
    assert (
        json.loads((page.parent / "metadata.json").read_bytes())["previewMinRows"] == 3
    )
    pixels = gzip.decompress((page.parent / "preview/10.bin").read_bytes())
    assert len(pixels) == 512 * 512 and sum(pixels) == 3
    assert not (page.parent / "preview/4.bin").exists()
    assert rows(page.parent / "cluster/10.bin") == [
        ("0", "CO"),
        ("2", "CO"),
        ("3", "CCN"),
    ]
    url = atlas.show(open_browser=False)
    try:
        with urlopen(url + "metadata.json", timeout=5) as response:
            assert json.load(response)["totalRows"] == 4
    finally:
        atlas.close()
    assert page.exists()
    with pytest.raises(ValueError, match="other clusters"):
        NestedTMAP().fit(df.iloc[[0]]).write_static(page.parent)


def test_custom_estimators_and_checkpoint_identity(tmp_path):
    df = pd.DataFrame(
        {
            "SMI": ["C", "CO", "CC", "O", "N", "CCO", "CCC"],
            "group": [0, 1, 2, 3, 3, 3, 3],
            "code": ["a", "b", "c", "0007", "8", "9", "XYZ"],
        }
    )
    kwargs = {"smiles_col": "SMI", "cluster_col": "group", "id_col": "code"}
    primary = TMAP(metric="euclidean", n_neighbors=25)
    secondary = TMAP(metric="jaccard", n_neighbors=30)
    atlas = NestedTMAP(
        primary=primary, secondary=secondary, work_dir=tmp_path / "cache"
    )
    page = atlas.fit(df, **kwargs).write_static(tmp_path / "site")
    assert rows(page.parent / "cluster/3.bin")[0] == ("0007", "O")
    assert (primary.n_neighbors, secondary.n_neighbors) == (25, 30)
    with pytest.raises(ValueError, match="Input changed"):
        atlas.fit(df.iloc[:-1], **kwargs)
    assert not hasattr(atlas, "n_clusters_")
    secondary.n_neighbors = 5
    with pytest.raises(ValueError, match="different TMAP settings"):
        atlas.fit(df, **kwargs)


def test_cli_glob_without_ids(tmp_path, monkeypatch):
    import duckdb

    for i in range(2):
        frame = pd.DataFrame({"s": ["CC", "O"], "k": [0, 4]})
        with duckdb.connect() as con:
            con.from_df(frame).write_parquet(str(tmp_path / f"part{i}.parquet"))
    monkeypatch.setattr(
        "sys.argv",
        [
            "chelombus",
            "build-atlas",
            str(tmp_path / "*.parquet"),
            str(tmp_path / "site"),
            "--smiles-col",
            "s",
            "--cluster-col",
            "k",
            "--jobs",
            "2",
        ],
    )
    main()
    assert rows(tmp_path / "site/cluster/4.bin") == [("1", "O"), ("3", "O")]


def test_incomplete_assignments_cannot_discard_ids(tmp_path):
    import duckdb

    atlas = NestedTMAP(work_dir=tmp_path / "work")
    with duckdb.connect() as db:
        db.sql("SELECT 'CC' smiles, 1 cluster_id").write_parquet(
            str(tmp_path / "a.parquet")
        )
        db.sql("SELECT 'O' smiles, 2 cluster_id, 'KEEP' id").write_parquet(
            str(tmp_path / "b.parquet")
        )
    with pytest.raises(ValueError, match="Null assignment"):
        atlas.fit(tmp_path)
    atlas.fit(tmp_path / "b.parquet")
    assert atlas.n_molecules_ == 1
