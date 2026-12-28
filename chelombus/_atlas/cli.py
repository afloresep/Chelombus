"""Command-line entry point for the public NestedTMAP API."""

import argparse
import os
from pathlib import Path

from ..nested import NestedTMAP, _validate_output


def build(source, out, *, jobs=2, title="Chemical space", memory="8GB", **columns):
    out = Path(out).resolve()
    _validate_output(out)
    atlas = NestedTMAP(
        n_jobs=jobs,
        title=title,
        work_dir=out.with_name(out.name + ".work"),
        memory_limit=memory,
        verbose=True,
    )
    page = atlas.fit(source, **columns).write_static(out)
    print(f"Ready: {page}", flush=True)


def main(argv=None):
    from ..clustering import ecfp

    cli = argparse.ArgumentParser(prog="chelombus")
    sub = cli.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("build-atlas", help="Build a static Nested TMAP2 website")
    cmd.add_argument("source", help="Parquet file, directory or quoted glob")
    cmd.add_argument("output", type=Path)
    cmd.add_argument("--smiles-col", default="smiles")
    cmd.add_argument("--cluster-col", default="cluster_id")
    cmd.add_argument(
        "--id-col", help="Defaults to id, or generates row numbers if absent"
    )
    cmd.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 4))
    cmd.add_argument("--title", default="Chemical space")
    cmd.add_argument(
        "--memory-limit", default="8GB", help="DuckDB memory budget for grouping"
    )
    cluster = sub.add_parser(
        "cluster-ecfp4", help=ecfp.__doc__, description=ecfp.__doc__
    )
    ecfp.add_arguments(cluster)
    args = cli.parse_args(argv)
    try:
        if args.command == "cluster-ecfp4":
            return ecfp.run(args)
        build(
            args.source,
            args.output,
            jobs=args.jobs,
            title=args.title,
            memory=args.memory_limit,
            smiles_col=args.smiles_col,
            cluster_col=args.cluster_col,
            id_col=args.id_col,
        )
    except (ValueError, FileNotFoundError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
