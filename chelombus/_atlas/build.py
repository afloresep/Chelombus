"""Compute and checkpoint the two independent TMAP levels."""

import gzip
import json
import struct

import duckdb
import numpy as np
from joblib import Parallel, delayed, parallel_config
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.spatial import cKDTree
from tmap.visualization import TmapViz

from . import density
from .layouts import BUCKET_SIZE, _features, _tree, counts, layout, members
from .render import publish, write


def representative(root, cid):
    # Same first 500 members and MQN median rule as 04_pick_representatives.
    pattern = root / "clustered" / f"bucket={cid // BUCKET_SIZE}" / "*.parquet"
    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.execute(
            "SELECT CAST(id AS VARCHAR), smiles FROM read_parquet(?) WHERE cluster_id=? LIMIT 500",
            [str(pattern), cid],
        ).fetchall()
    fps = np.empty((len(rows), 42), dtype=np.float32)
    for i, (mid, smiles) in enumerate(rows):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            raise ValueError(f"Invalid SMILES for ID {mid} in cluster {cid}")
        fps[i] = rdMolDescriptors.MQNs_(mol)
    return rows[np.argmin(np.sum((fps - np.median(fps, axis=0)) ** 2, axis=1))]


def label(key):
    return {"Molecular weight": "Exact mass", "Number of rings": "Number of Rings"}.get(
        key, key
    )


def pack(cid, ids, smiles, data):
    xy = np.column_stack((data["x"], data["y"])).astype("<f4")
    xy -= (xy.max(axis=0) + xy.min(axis=0)) / 2
    xy /= max(np.abs(xy).max(), 1e-12)
    edges = np.asarray(data["edges"], dtype="<u4").reshape(-1, 2)
    props = data["props"]
    header = json.dumps(
        {
            "format": "f32",
            "cid": cid,
            "n": len(ids),
            "edges": len(edges),
            "names": [label(k) for k in props],
        }
    ).encode()
    header += b" " * (-len(header) % 4)
    content = b"".join(
        [
            struct.pack("<I", len(header)),
            header,
            xy.tobytes(),
            edges.tobytes(),
            *(np.asarray(col, dtype="<f4").tobytes() for col in props.values()),
            json.dumps([smiles, ids], separators=(",", ":")).encode(),
        ]
    )
    return gzip.compress(content, compresslevel=2, mtime=0)


def secondary(root, out, cid, count, params):
    ids, smiles = members(root, cid)
    if len(ids) != count:
        raise ValueError(f"Cluster {cid} changed during build")
    data = layout(ids, smiles, params=params)
    tile = pack(cid, ids, smiles, data)
    write(out / "cluster" / f"{cid}.bin", tile)
    return cid, len(tile)


def overview(directory, rows, sizes, params):
    ids, smiles = map(list, zip(*rows))
    clusters = sorted(sizes)
    n = len(clusters)
    viz = TmapViz()
    viz.title = "Chelombus"
    fp, props = _features((ids, smiles), mqn=True)
    tree = _tree(fp, params)
    viz.set_points(tree["x"], tree["y"])
    if tree["edges"]:
        viz.set_edges(*np.asarray(tree["edges"]).T)
    viz.add_label("Cluster", clusters)
    viz.add_label("Cluster Size", [sizes[k] for k in clusters])
    viz.add_label("ID", ids)
    viz.add_smiles(smiles)
    for name, values in props.items():
        discrete = name == "Number of rings"
        viz.add_color_layout(
            label(name),
            values,
            categorical=discrete,
            add_as_label=False,
            color="tab10" if discrete else "rainbow",
        )
    viz.add_color_layout(
        "Cluster Size (log10)",
        np.log10([sizes[k] for k in clusters]),
        add_as_label=False,
        color="rainbow",
    )
    viz.searchable = ["SMILES", "ID", "Cluster"]
    viz.configure_card(
        title_column="Cluster",
        fields=["ID", "Cluster Size", *[label(k) for k in props]],
        links=[{"label": "Zoom into cluster", "url": "#cluster/{Cluster}"}],
    )
    viz.write_static(directory)
    files = {p.name: p.read_bytes() for p in directory.glob("*.bin")}
    files.setdefault("edges.bin", gzip.compress(b""))
    xy = np.frombuffer(gzip.decompress(files["coords.bin"]), "<u2").reshape(-1, 2)
    spacing = cKDTree(xy).query(xy, k=2)[0][:, 1] if n > 1 else np.array([65535])
    files["spacing.bin"] = (spacing * 1.28 / 65535).astype("<f4").tobytes()
    meta = json.loads((directory / "metadata.json").read_text())
    meta.update(
        generator="chelombus.NestedTMAP",
        totalRows=sum(sizes.values()),
        uniqueClusters=n,
    )
    files["metadata.json"] = json.dumps(meta).encode()
    return files


def compute(work, primary, secondary_params, title, n_jobs, progress):
    sizes = counts(work)
    if not sizes:
        raise ValueError("No molecules in the input")
    total = sum(sizes.values())
    progress(f"{total:,} rows in {len(sizes):,} clusters")
    site = work / "site"
    (site / "cluster").mkdir(parents=True, exist_ok=True)
    reps = work / "reps.json"
    directory = work / "primary"
    complete = work / "tiles"
    complete.mkdir(exist_ok=True)
    # loky imports worker functions by name, including from an interactive kernel.
    # The serial path runs in the caller without touching its environment.
    with parallel_config(backend="loky", n_jobs=n_jobs, inner_max_num_threads=1):
        if not reps.exists():
            rows = []
            stream = Parallel(return_as="generator")(
                delayed(representative)(work, cid) for cid in sorted(sizes)
            )
            for row in stream:
                rows.append(row)
                if len(rows) % 500 == 0:
                    progress(f"{len(rows)}/{len(sizes)} representatives")
            write(reps, json.dumps(rows).encode())
        marker = directory / "ready"
        manifest = json.loads(marker.read_bytes()) if marker.exists() else {}
        if not manifest or any(
            not (directory / name).is_file()
            or (directory / name).stat().st_size != length
            for name, length in manifest.items()
        ):
            progress("Building representative TMAP")
            files = overview(directory, json.loads(reps.read_bytes()), sizes, primary)
            for key, value in files.items():
                write(directory / key, value)
            write(
                marker,
                json.dumps({key: len(value) for key, value in files.items()}).encode(),
            )
        todo = []
        for cid, count in sorted(sizes.items()):
            path = site / "cluster" / f"{cid}.bin"
            mark = complete / str(cid)
            if not (
                mark.exists()
                and path.exists()
                and str(path.stat().st_size) == mark.read_text()
            ):
                todo.append((cid, count))
        done = len(sizes) - len(todo)
        progress(f"{done}/{len(sizes)} complete, {len(todo)} remaining")
        stream = Parallel(return_as="generator_unordered", batch_size=1)(
            delayed(secondary)(work, site, cid, count, secondary_params)
            for cid, count in todo
        )
        for cid, length in stream:
            write(complete / str(cid), str(length).encode())
            done += 1
            if done <= 5 or done % 25 == 0 or done == len(sizes):
                progress(f"{done}/{len(sizes)} complete")
    density.previews(site, sizes)
    files = {p.name: p.read_bytes() for p in directory.glob("*.bin")}
    meta = json.loads((directory / "metadata.json").read_bytes())
    meta["previewMinRows"] = density.MIN_ROWS
    meta["library"] = title
    files["metadata.json"] = json.dumps(meta).encode()
    publish(site, files)
    return total, len(sizes)
