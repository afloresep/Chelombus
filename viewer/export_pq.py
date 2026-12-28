"""Export fitted codebooks in the compute environment, without a serving dependency on pqkmeans."""

import argparse
from pathlib import Path

import numpy as np


def export(checkpoint: Path, dest: Path):
    from chelombus.clustering.PyQKmeans import PQKMeans

    model = PQKMeans.load(checkpoint)
    np.savez(
        dest,
        words=model.encoder.codewords,
        centers=model.cluster_centers_.astype(model.encoder.codebook_dtype),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    export(args.checkpoint, args.dest)
