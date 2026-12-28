"""Stream SMILES into ECFP4 clusters and optionally build a nested map."""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chelombus import DataStreamer
from chelombus.utils.fingerprints import packed_ecfp4


def log(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def sample(args, pool, per_split):
    """Draw a uniform training sample and, for balancing, a disjoint calibration sample."""

    def chunks():
        return DataStreamer().parse_input(
            args.input, chunksize=args.chunksize, smiles_col=args.smiles_col
        )

    total = sum(map(len, chunks()))
    needed = (2 if args.balanced else 1) * per_split
    if total < needed:
        raise ValueError(f"Need {needed:,} rows for sampling, found {total:,}")
    # Independent inclusion, then a random permutation of the valid rows.
    # Leave some headroom for parse failures and binomial variation.
    rng = np.random.default_rng(args.seed)
    rate = min(1.0, (needed * 1.02 + 1000) / total)
    log(f"Sampling {needed:,} of {total:,} rows (balanced={args.balanced})")
    parts = []
    for chunk in chunks():
        chosen = np.flatnonzero(rng.random(len(chunk)) < rate)
        if len(chosen):
            _, packed = packed_ecfp4([chunk[i] for i in chosen], pool)
            parts.append(packed)
    n = sum(map(len, parts))
    if n < needed:
        raise ValueError(
            f"Only {n:,} valid sampled rows, need {needed:,}. Check input or reduce K."
        )
    # Scatter directly into the shuffled splits without another full-size copy.
    positions = rng.permutation(n)
    result = np.empty((needed, 256), np.uint8)
    start = 0
    for part in parts:
        dest = positions[start : start + len(part)]
        keep = dest < needed
        result[dest[keep]] = part[keep]
        start += len(part)
    calibration = result[per_split:] if args.balanced else None
    return result[:per_split], calibration


def fingerprint_batches(chunks, pool):
    """Prepare at most one batch ahead while the GPU scores the current one."""

    def prepare(chunk):
        valid, packed = packed_ecfp4([s for _, s in chunk], pool)
        return chunk, valid, packed

    with ThreadPoolExecutor(max_workers=1) as reader:
        batches = map(prepare, chunks)
        pending = reader.submit(next, batches, None)
        while (batch := pending.result()) is not None:
            pending = reader.submit(next, batches, None)
            yield batch


def assign(args, model, pool, tmp):
    from chelombus.clustering.spherical import Representatives

    reps = Representatives(model.k)
    chunks = DataStreamer().parse_input(
        args.input,
        chunksize=args.chunksize,
        smiles_col=args.smiles_col,
        id_col=args.id_col,
        with_ids=True,
    )
    out = tmp / "labels"
    out.mkdir()

    def predictions():
        dropped = start = 0
        for chunk, valid, packed in fingerprint_batches(chunks, pool):
            dropped += len(chunk) - len(valid)
            if not len(valid):
                continue
            ids, sims = model.predict(packed, return_similarity=True)
            reps.update(np.arange(start, start + len(ids)), ids, sims)
            yield chunk, valid, ids, start
            start += len(ids)
            log(f"Assigned {start:,} rows, dropped {dropped:,}")
        if not start:
            raise ValueError("No valid molecules to assign")

    if model.balanced:
        _assign_balanced(model, pool, tmp, predictions(), reps)
    else:
        # Write final labels straight away. Keep only the best member per
        # occupied centre, even when assigning a tiny library to a large model.
        members = {}
        for i, (chunk, valid, ids, start) in enumerate(predictions()):
            for cid in np.flatnonzero(reps.rows >= start):
                members[cid] = chunk[valid[reps.rows[cid] - start]]
            table = _molecules(chunk, valid).append_column("cluster_id", pa.array(ids))
            pq.write_table(table, out / f"chunk_{i:05d}.parquet", compression="zstd")
        with (tmp / "representatives.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "smiles", "cluster_id"])
            for cid in sorted(members):
                writer.writerow([*members[cid], cid])
        log(f"Occupied {len(members):,} of {model.k:,} centres")
    out.rename(args.output / "labels")
    (tmp / "representatives.csv").replace(args.output / "representatives.csv")


def _molecules(chunk, valid):
    return pa.table(
        {
            "id": [chunk[i][0] for i in valid],
            "smiles": [chunk[i][1] for i in valid],
        }
    )


def _assign_balanced(model, pool, tmp, batches, reps):
    """Stage molecules for the size repair pass before writing final labels."""
    offsets = [0]
    files = []
    with (tmp / "labels.i32").open("wb") as f:
        for chunk, valid, ids, start in batches:
            ids.tofile(f)
            offsets.append(start + len(ids))
            files.append(tmp / f"chunk_{len(files):05d}.parquet")
            pq.write_table(_molecules(chunk, valid), files[-1], compression="zstd")

    def fetch(rows):
        """Regenerate only the requested fingerprints from the staged SMILES."""
        cuts = np.searchsorted(rows, offsets)
        smiles = []
        for i in np.flatnonzero(np.diff(cuts)):
            col = pq.read_table(files[i], columns=["smiles"])["smiles"]
            local = rows[cuts[i] : cuts[i + 1]] - offsets[i]
            smiles.extend(col.take(local).to_pylist())
        _, data = packed_ecfp4(smiles, pool)
        if len(data) != len(rows):
            raise RuntimeError("Could not reproduce all selected fingerprints")
        return data

    labels = np.memmap(tmp / "labels.i32", dtype=np.int32, mode="r+")
    sizes, rows = model.repair(labels, fetch, reps)
    log(
        f"Certified {len(sizes):,} clusters, size range {sizes.min():,} to {sizes.max():,}"
    )
    out = tmp / "labels"
    with (tmp / "representatives.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "smiles", "cluster_id"])
        for i, path in enumerate(files):
            table = pq.read_table(path)
            start, end = offsets[i : i + 2]
            table = table.append_column("cluster_id", pa.array(labels[start:end]))
            for cid in np.flatnonzero((rows >= start) & (rows < end)):
                local = int(rows[cid] - start)
                writer.writerow(
                    [table["id"][local].as_py(), table["smiles"][local].as_py(), cid]
                )
            pq.write_table(table, out / path.name, compression="zstd")
            path.unlink()
    del labels


def add_arguments(p: argparse.ArgumentParser):
    p.add_argument("--input", required=True, help="SMILES file, directory or glob")
    p.add_argument("--output", type=Path, required=True, help="New run directory")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "-k", "--n-clusters", type=int, help="Train a new model and assign"
    )
    group.add_argument("--model", type=Path, help="Assign with an existing model")
    p.add_argument(
        "--balanced",
        action="store_true",
        help="Train with a second sample and constrain sizes to 0.5–1.5 times the mean",
    )
    p.add_argument(
        "--fit-rows", type=int, help="Rows per sample (default 200 per center)"
    )
    p.add_argument("--smiles-col", type=int, default=0)
    p.add_argument("--id-col", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunksize", type=int, default=500_000)
    p.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 1))
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    p.add_argument(
        "--atlas", action="store_true", help="Also export a nested map in OUTPUT/atlas"
    )
    p.add_argument("--jobs", type=int, default=2, help="Parallel atlas layout jobs")


def run(args):
    try:
        from chelombus import SphericalKMeans
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ValueError(
            "ECFP4 clustering requires PyTorch. Install chelombus[ecfp]."
        ) from error

    if args.n_clusters is not None and args.n_clusters <= 0:
        raise ValueError("--n-clusters must be positive")
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    if args.smiles_col < 0 or (args.id_col is not None and args.id_col < 0):
        raise ValueError("Column indices must be nonnegative")
    if args.atlas and any(
        (args.output / name).exists() for name in ("atlas", "atlas.work")
    ):
        raise ValueError("Use a fresh output directory for the new atlas")
    if not args.model and (args.output / "models/ecfp.npz").exists():
        raise ValueError(
            "Model already exists. Use --model to reuse it or choose a fresh output directory."
        )

    if args.chunksize < 1 or args.workers < 1:
        raise ValueError("--chunksize and --workers must be positive")
    if args.model and args.balanced:
        raise ValueError("--model restores its own balance mode. Omit --balanced.")
    if args.model and args.fit_rows is not None:
        raise ValueError("--fit-rows only applies when training with --n-clusters")
    if any((args.output / name).exists() for name in ("labels", "representatives.csv")):
        raise ValueError("Use a fresh output directory to avoid mixing assignments")
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        if args.model:
            model = SphericalKMeans.load(args.model, device=args.device)
        else:
            minimum = 200 * args.n_clusters
            n = minimum if args.fit_rows is None else args.fit_rows
            if n < minimum:
                raise ValueError(f"--fit-rows must be at least {minimum:,} per split")
            model = SphericalKMeans(
                args.n_clusters,
                balanced=args.balanced,
                seed=args.seed,
                device=args.device,
                verbose=True,
            )
            model.fit(*sample(args, pool, n))
            path = args.output / "models" / "ecfp.npz"
            path.parent.mkdir(exist_ok=True)
            model.save(path)
            log(f"Saved {path}")
        with TemporaryDirectory(dir=args.output) as tmp:
            assign(args, model, pool, Path(tmp))

    if args.atlas:
        from chelombus._atlas.cli import build

        build(args.output / "labels", args.output / "atlas", jobs=args.jobs)
