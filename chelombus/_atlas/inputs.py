"""Normalize assigned molecules without loading a Parquet library into RAM."""

import glob
import json
import tempfile
from pathlib import Path

import duckdb
import pandas as pd
from joblib import hash as fingerprint

from .layouts import BUCKET_SIZE
from .render import write


def parquet_files(data):
    source = Path(data).expanduser()
    if source.is_dir():
        paths = source.glob("*.parquet")
    elif source.is_file():
        paths = [source]
    else:
        paths = (Path(name) for name in glob.iglob(str(source), recursive=True))
    inputs = sorted(p.resolve() for p in paths if p.is_file())
    if not inputs:
        raise FileNotFoundError(f"No Parquet files found for {data}")
    return inputs


def column(name):
    return '"' + name.replace('"', '""') + '"'


def group(data, work, memory, columns, models):
    smiles, cluster, mid = columns
    target = work / "clustered"
    with duckdb.connect() as db:
        db.execute("SET memory_limit = ?", [memory])
        db.execute("SET temp_directory = ?", [str(work / "spill")])
        db.execute("SET partitioned_write_max_open_files = 64")
        if isinstance(data, pd.DataFrame):
            if data.empty:
                raise ValueError("No molecules in the input")
            if not data.columns.is_unique:
                raise ValueError("Use unique DataFrame column names")
            db.register("labels", data)
            source = fingerprint(data)
        else:
            inputs = parquet_files(data)
            source = [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in inputs]
            db.read_parquet(
                [str(p) for p in inputs], hive_partitioning=False, union_by_name=True
            ).create_view("labels")
        fields = {row[0]: row[1] for row in db.sql("describe labels").fetchall()}
        if mid is None and "id" in fields and "id" not in (smiles, cluster):
            mid = "id"
        names = [smiles, cluster] + ([mid] if mid is not None else [])
        if len(set(names)) != len(names):
            raise ValueError("Use distinct columns for SMILES, cluster and ID")
        missing = [k for k in names if k not in fields]
        if missing:
            raise ValueError(
                f"Missing columns {missing}. Available columns: {list(fields)}"
            )
        if "INT" not in fields[cluster]:
            raise ValueError(f"Expected integer cluster IDs in {cluster!r}")
        if fields[smiles] != "VARCHAR":
            raise ValueError(f"Expected SMILES text in {smiles!r}")
        stamp = work / "inputs.json"
        spec = json.dumps(
            {
                "version": 1,
                "source": source,
                "columns": names,
                "models": fingerprint(models),
            },
            sort_keys=True,
        )
        if stamp.exists():
            if stamp.read_bytes() != spec.encode():
                raise ValueError(
                    "Input changed or different TMAP settings. Choose a fresh work_dir."
                )
            if target.exists():
                return
        elif any(work.iterdir()):
            raise ValueError(f"Choose an empty work_dir, found files in {work}")
        # The unfiltered, ordered scan assigns a running row number before
        # partitioning. DuckDB preserves the order of the sorted input paths.
        mid_expr = column(mid) if mid is not None else "row_number() OVER () - 1"
        db.sql(f"""SELECT {mid_expr} AS id, {column(smiles)} AS smiles,
                          {column(cluster)} AS cluster_id FROM labels""").create_view(
            "assigned"
        )
        if db.sql("""SELECT 1 FROM assigned WHERE cluster_id IS NULL OR
              cluster_id NOT BETWEEN 0 AND 4294967295 OR id IS NULL OR smiles IS NULL LIMIT 1""").fetchall():
            raise ValueError(
                "Null assignment or cluster ID outside the range 0 to 4294967295"
            )
        if not db.sql("SELECT 1 FROM assigned LIMIT 1").fetchall():
            raise ValueError("No molecules in the input")
        write(stamp, spec.encode())
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            dest = Path(tmp) / "buckets"
            db.sql(f"""SELECT id, smiles, cluster_id, cluster_id // {BUCKET_SIZE} AS bucket
                       FROM assigned ORDER BY cluster_id""").write_parquet(
                str(dest),
                partition_by=["bucket"],
                compression="zstd",
                row_group_size=100000,
            )
            dest.rename(target)
