# Build a Nested TMAP2

Start here if each molecule already has a cluster. Chelombus keeps those assignments, builds a map of representatives and a complete map per cluster, and exports one website. The browser loads each cluster as you zoom.

If you have raw SMILES, the [optional ECFP4 pipeline](../scripts/pipeline/README.md#optional-ecfp4-clustering) in the development version can build the same site directly. For example, with at least 40,000 valid rows and the `ecfp` extra installed, run `chelombus cluster-ecfp4 --input molecules.smi --output run -k 100 --atlas`. Resume an interrupted map export with `chelombus build-atlas run/labels run/atlas`.

## Try it with 128 molecules

Install Chelombus and a Jupyter kernel with `pip install 'chelombus[notebook]'`. Use that environment as your Jupyter kernel. The [DataFrame tutorial](https://github.com/afloresep/Chelombus/blob/v0.3.0/examples/tutorial.ipynb) and [Parquet tutorial](https://github.com/afloresep/Chelombus/blob/v0.3.0/examples/enamine_1B_clustering.ipynb) use real assignments from the Enamine 1B run. Large training runs are opt-in.

```python
import pandas as pd
from chelombus import NestedTMAP

df = pd.read_csv("examples/assigned_molecules.csv", dtype={"id": "string"})
atlas = NestedTMAP().fit(df)
atlas.show()
```

Double-click a representative to open its cluster. Click a molecule to see the structure or drag across an Explore histogram to filter. Search and filters apply to the level in view. Zoom out to return to the representatives.

In a local notebook, `show()` embeds an interactive viewer. In an interactive Python shell it opens a browser. Keep Python running until you finish exploring. Call `atlas.close()` to stop the preview and release temporary storage. If your kernel runs on another machine, export the site and serve it where your browser can reach it.

## Use your own assignments

| Column | Required | Values |
| --- | --- | --- |
| `smiles` | Yes | One valid SMILES string per row |
| `cluster_id` | Yes | Integers from 0 to 4,294,967,295. Gaps are fine. |
| `id` | No | Molecule ID. Use strings for leading zeros or very large IDs. |

Without `id`, Chelombus assigns zero-based row numbers in input order. Parquet paths are sorted before reading. Use a persistent ID column if you reorder your data. Duplicate structures and duplicate IDs remain separate rows. All parts must have consistent columns. Null assignments, null IDs, invalid SMILES or negative labels stop the build. If your clustering method uses a negative noise label, decide how to handle those rows first.

For a DataFrame with different names, map them at the call site.

```python
atlas = NestedTMAP(title="Screening library").fit(
    compounds, smiles_col="structure", cluster_col="series", id_col="catalog_id"
)
```

For Parquet, pass a file, a directory of parts or a glob. Keep output and checkpoints outside the input glob.

```python
atlas = NestedTMAP(work_dir="run/work", n_jobs=4, verbose=True)
atlas.fit("labels/*.parquet")
print(atlas.n_molecules_, atlas.n_clusters_)
page = atlas.write_static("run/site")
```

The CLI uses the same Python implementation and up to four workers by default. The command below creates a sibling checkpoint directory called `site.work/`.

```bash
chelombus build-atlas 'labels/*.parquet' run/site --jobs 4
```

Use `--smiles-col`, `--cluster-col` and `--id-col` for custom names. Run `chelombus build-atlas --help` for all options.

## Publish or share

```python
page = atlas.write_static("website")
print(page)
```

Copy the whole `website/` directory to a static host. It contains one `index.html`, TMAP2 controls, overview data and one compressed binary per cluster. The files include structures and IDs. Keep private libraries on a private host.

For clusters with at least 500,000 rows, new builds also write a small density image in `preview/`. Zooming past these clusters loads only their previews. Entering a cluster loads every row for filtering, search and export. Existing sites without previews still work.

To test locally, run the following and open [the site](http://127.0.0.1:8863/).

```bash
python -m http.server 8863 --bind 127.0.0.1 --directory website
```

Use HTTP because the page fetches data on demand. Keep relative paths intact. Treat exported binary files as read-only. They may share disk storage with checkpoints through hard links. Use an empty destination for a different dataset. The browser needs WebGL2. No external services are required to load the map.

## Configure the two levels

The default overview uses MQN descriptors and Euclidean distance. Within each cluster the representative is the molecule closest to the coordinate-wise MQN median of up to the first 500 grouped rows. The secondary layout uses every member, with radius-2, 2,048-bit Morgan fingerprints and Jaccard distance. Each level has its own coordinate system. Distances between leaves of different clusters have no chemical interpretation.

Pass two [TMAP2](https://github.com/afloresep/tmap2) estimators to configure the layouts independently. Chelombus copies their settings and caps the neighbor count at the number of other points in each map.

```python
from tmap import TMAP

atlas = NestedTMAP(
    primary=TMAP(metric="euclidean", n_neighbors=15),
    secondary=TMAP(metric="jaccard", n_neighbors=12, layout_iterations=100),
    n_jobs=2,
).fit(df)
```

Default neighbor counts are 21 and 20 respectively. The secondary default uses 100 placement iterations. Changing estimators retains the descriptor families. Precomputed distances, Jaccard on the MQN overview and custom native `layout_config` objects are unsupported.

## Large builds

- Set `work_dir` on a disk with space for a grouped copy, DuckDB spill files and the output. The default uses temporary storage for the life of the fitted object.
- Repeat the same call to reuse completed stages and maps. Run one build at a time per directory. Changing column mappings, input or estimator settings requires a fresh directory. File checks use paths, sizes and modification times. DataFrames use a content fingerprint.
- `memory_limit="8GB"` controls DuckDB grouping. Each active worker also needs memory for a complete cluster, including its dense fingerprint matrix. Start with `n_jobs=1` and increase after checking the largest cluster.
- To assign clusters to raw SMILES first, see [Getting started](getting-started.md). For method signatures see the [API reference](api.md).
