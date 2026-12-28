"""Public API for building and inspecting a complete nested TMAP."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import tempfile
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from pathlib import Path
from threading import Thread
from typing import Self

import pandas as pd
from tmap import TMAP

from ._atlas.build import compute
from ._atlas.inputs import group


def _parameters(model: TMAP, level: str) -> dict:
    if not isinstance(model, TMAP):
        raise TypeError(f"{level} must be a TMAP instance")
    if model.metric == "precomputed" or (
        level == "primary" and model.metric == "jaccard"
    ):
        raise ValueError(
            f"{model.metric} is incompatible with the {level} fingerprints"
        )
    if model.layout_config is not None:
        raise ValueError(
            "NestedTMAP requires serializable TMAP options. Use layout_iterations instead of layout_config."
        )
    # TMAP2 does not implement sklearn's get_params. Copy only constructor
    # options so an already fitted estimator is never mutated or pickled.
    return {name: getattr(model, name) for name in inspect.signature(TMAP).parameters}


def _validate_output(dest: Path):
    if dest.is_file():
        raise ValueError(f"Expected an output directory, got {dest}")
    for name in ("cluster", "preview"):
        if (dest / name).is_symlink():
            raise ValueError(f"The output {name} directory cannot be a symlink")
    if dest.exists() and any(dest.iterdir()):
        metadata = dest / "metadata.json"
        if (
            not metadata.is_file()
            or json.loads(metadata.read_bytes()).get("generator")
            != "chelombus.NestedTMAP"
        ):
            raise ValueError(f"Choose an empty output directory: {dest}")


class _PreviewHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass


class NestedTMAP:
    """Build a two-level chemical map from molecules with assigned clusters.

    Args:
        primary: TMAP configuration for MQN representatives. Defaults to
            Euclidean distance and 21 neighbors.
        secondary: TMAP configuration for Morgan fingerprints in each cluster.
            Defaults to Jaccard, 20 neighbors and 100 layout iterations.
        n_jobs: Number of parallel cluster jobs. One runs in the current process.
        work_dir: Dedicated checkpoint directory. Omit for temporary storage.
        title: Library name in the viewer.
        memory_limit: DuckDB grouping budget. This does not limit TMAP memory.
        verbose: Print progress during fitting.

    Examples:
        >>> atlas = NestedTMAP().fit("labels/*.parquet")  # doctest: +SKIP
        >>> page = atlas.write_static("atlas")  # doctest: +SKIP
    """

    def __init__(
        self,
        *,
        primary: TMAP | None = None,
        secondary: TMAP | None = None,
        n_jobs: int = 1,
        work_dir: str | Path | None = None,
        title: str = "Chemical space",
        memory_limit: str = "8GB",
        verbose: bool = False,
    ):
        if not isinstance(n_jobs, int) or n_jobs < 1:
            raise ValueError("n_jobs must be a positive integer")
        self.primary = (
            primary if primary is not None else TMAP(metric="euclidean", n_neighbors=21)
        )
        self.secondary = (
            secondary
            if secondary is not None
            else TMAP(metric="jaccard", n_neighbors=20, layout_iterations=100)
        )
        self.n_jobs = n_jobs
        self.title = title
        self.memory_limit = memory_limit
        self.verbose = verbose
        self.work_dir = (
            Path(work_dir).expanduser().resolve() if work_dir is not None else None
        )
        self._temp = None
        self._site = None
        self._server = None

    def _progress(self, message):
        if self.verbose:
            print(message, flush=True)

    def fit(
        self,
        data: pd.DataFrame | str | Path,
        *,
        smiles_col: str = "smiles",
        cluster_col: str = "cluster_id",
        id_col: str | None = None,
    ) -> Self:
        """Compute both levels and return this instance.

        Args:
            data: pandas DataFrame, Parquet file, directory of parts or glob.
            smiles_col: Column containing SMILES strings.
            cluster_col: Assigned integer cluster numbers from 0 to 4294967295.
            id_col: Molecule identifier column. By default use 'id' if present,
                otherwise generate zero-based IDs in input order.

        After fitting, n_molecules_ counts input rows and n_clusters_ counts
        populated clusters. Reuse work_dir with unchanged inputs to resume.
        """
        primary = _parameters(self.primary, "primary")
        secondary = _parameters(self.secondary, "secondary")
        self.close()
        if self.work_dir is None:
            self._temp = tempfile.TemporaryDirectory(prefix="chelombus-")
            work = Path(self._temp.name)
        else:
            work = self.work_dir
            work.mkdir(parents=True, exist_ok=True)
        self._progress("Grouping assignments")
        group(
            data,
            work,
            self.memory_limit,
            (smiles_col, cluster_col, id_col),
            (primary, secondary),
        )
        self.n_molecules_, self.n_clusters_ = compute(
            work, primary, secondary, self.title, self.n_jobs, self._progress
        )
        self._site = work / "site"
        return self

    def _fitted(self) -> Path:
        if self._site is None:
            raise RuntimeError("Call fit() before exporting or showing a map")
        return self._site

    def write_static(self, output_dir: str | Path) -> Path:
        """Export the website without rerunning layouts. Return the index.html path."""
        src = self._fitted()
        dest = Path(output_dir).expanduser().resolve()
        if src == dest:
            return dest / "index.html"
        if src in dest.parents or dest in src.parents:
            raise ValueError(
                "Choose an output directory separate from the working site"
            )
        _validate_output(dest)
        if dest.exists():
            # Never leave molecules from a previous export in a new site.
            previous = {p.name for p in (dest / "cluster").glob("*.bin")}
            current = {p.name for p in (src / "cluster").glob("*.bin")}
            if previous - current:
                raise ValueError(
                    "The output contains other clusters. Choose a fresh output directory."
                )
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "cluster").mkdir(exist_ok=True)
        # Large binary tiles are immutable and replaced atomically on rebuild.
        # Link on the same filesystem to avoid storing a second full library.
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            staging = Path(tmp)
            for tile in chain(
                (src / "cluster").glob("*.bin"), (src / "preview").glob("*.bin")
            ):
                target = dest / tile.parent.name / tile.name
                if tile.parent.name != "cluster":
                    target.parent.mkdir(exist_ok=True)
                if target.exists() and target.samefile(tile):
                    continue
                pending = staging / tile.name
                try:
                    os.link(tile, pending)
                except OSError:
                    shutil.copyfile(tile, pending)
                pending.replace(target)
            for file in sorted(src.iterdir(), key=lambda p: p.name == "index.html"):
                if file.is_file():
                    shutil.copyfile(file, staging / file.name)
                    (staging / file.name).replace(dest / file.name)
        return dest / "index.html"

    def show(self, *, height: int = 650, open_browser: bool = True):
        """Serve the fitted map on loopback until close().

        Return an embedded IFrame in a local notebook. Outside notebooks open
        a browser and return the URL. Use open_browser=False for the URL alone.
        """
        site = self._fitted()
        if self._server is None:
            self._server = ThreadingHTTPServer(
                ("127.0.0.1", 0), partial(_PreviewHandler, directory=str(site))
            )
            # A chained NestedTMAP().fit(df).show() has no other owner.
            self._server.temporary_site = self._temp
            Thread(target=self._server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{self._server.server_port}/"
        if open_browser:
            try:
                from IPython import get_ipython
                from IPython.display import IFrame
            except ImportError:
                pass
            else:
                if getattr(get_ipython(), "kernel", None) is not None:
                    return IFrame(url, width="100%", height=height)
            webbrowser.open(url)
        return url

    def close(self) -> None:
        """Stop the preview and release temporary files. Exports and persistent checkpoints remain."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        self._site = None
        self.__dict__.pop("n_molecules_", None)
        self.__dict__.pop("n_clusters_", None)
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None
