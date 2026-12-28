# Chelombus chemical space explorer

For the published 9.55 billion row index and full nested zoom, use the [TMAP2 atlas](atlas/README.md). The instructions below cover a separate library and model.

One local app serves an overview and computes molecular TMAPs from the stage 3 Parquet files. The [original paper](https://doi.org/10.1021/acs.jcim.6c00420) describes a 9.6 billion molecule study. The measurements here use a separate Enamine REAL run containing **955,765,611 rows** in 49,862 populated clusters. Counts include duplicate rows. In the largest cluster, 90,630 rows correspond to 90,618 distinct ID and SMILES pairs.

## Run from this checkout

With the prepared Enamine cache on the workstation, run from the repository root.

```bash
TM="$HOME/miniforge3/envs/tmap2/bin/python"
"$TM" -m viewer.server "$HOME/.cache/chelombus/enamine"
```

Open <http://127.0.0.1:8796/>. This is a local development server. For remote use, forward the loopback port through an existing SSH connection. Only bind a different address with `--host` on a trusted network. There is no authentication or access control. Keep the library private.

To rebuild, use the output of [pipeline steps 1 to 4](../scripts/pipeline/README.md). This demo uses the default bucket size of 100, Enamine labels and a trained six-block MQN model. The compute Python needs Chelombus with pqkmeans. The viewer Python needs NumPy, RDKit, DuckDB and TMAP2 with OGDF, USearch and its visualization vendor files. We tested the local TMAP checkout at `c627768` with local changes, Python 3.12 and RDKit 2025.09.6. The nvmolkit environment lacked TMAP2 and DuckDB.

```bash
ROOT=/mnt/10tb_hdd/enamine_1b
CACHE="$HOME/.cache/chelombus/enamine"
mkdir -p "$CACHE"
npm ci --prefix viewer --ignore-scripts
"$PQ" -m viewer.export_pq "$ROOT/models/clusterer.joblib" "$CACHE/centers.npz"
"$TM" -m viewer.prepare "$ROOT" "$CACHE" --pq "$CACHE/centers.npz"
"$TM" -m viewer.server "$CACHE"
```

Set `PQ` to the compute Python. On this workstation the base environment has incompatible NumPy and Numba versions. To use its pqkmeans extension with the tmap2 interpreter, the following isolated setup has already been tested. Set these variables **before** the export above.

```bash
PQ="$TM"
export PYTHONPATH="$HOME/.cache/chelombus/deps"
mkdir -p "$PYTHONPATH"
ln -sfn "$HOME"/miniforge3/lib/python3.12/site-packages/{pqkmeans,_pqkmeans*.so} "$PYTHONPATH/"
```

Only export trusted joblib checkpoints. The server reads NumPy arrays with no pickle. Preparation stores the absolute library path and the representative order. Stop the server and rebuild after changing the input data. Old cached pages are excluded by the index timestamp. No original HTML is needed.

## Try the workflow

1. Search for `5564` or select a point. The global tree shows representatives in MQN space. A deep wheel zoom over a representative also opens its preview. Use pinch, drag or the controls on touchscreens.
2. **Preview** reads up to 2,000 rows ordered by ID and SMILES. Each preview has its own tree. The pages cover the cluster, but adjacent IDs have no structural meaning. **Map all** fits one Morgan TMAP to the entire cluster. [Open the largest cluster](http://127.0.0.1:8796/#cluster/5564/all). **Stop waiting** leaves the computation running for reuse. The breadcrumb returns to the global camera.
3. Open **Filters**. Drag over a histogram to set a range, or enter exact bounds. Click ring counts to include one or more categories. The blue bars track the intersection across properties. **Reset** clears one property. **Clear all** restores every row. Filter the full map by LogP with maximum 3. The download contains 56,681 tab-separated SMILES and ID rows. ID strings preserve all 64 bits of the input hash. These are not supplier catalog numbers. The panel shows the filter scope. Colors default to the representative distribution with clipping at the 2nd and 98th percentiles. **Scale to this map** increases local contrast.
4. Search for `CCSCCNC(=O)c1ccc(C2CCOC2)s1`. The app projects MQN through the fitted PQ codebooks and populated centers. It checks stored, aromatic and Kekulé spellings, then canonicalizes stored structures on a miss. Search preserves stereochemistry. A match opens its page and selects its row. A projection only indicates similar MQN properties. The structure shown is the representative.
5. **Find similar** ranks the entire chosen cluster by exact Tanimoto on the pipeline's 2,048-bit radius-2 Morgan fingerprints. The map contains the top 2,000 rows, including any self-match, with no minimum similarity. The highest ranked molecule may differ from the query. Scores and rank are shown in the card. Neither identity lookup nor neighbor ranking searches other clusters. A missing hit is inconclusive outside this cluster.

## Why use the in-place transition

TMAP2's standalone template builds one plot, camera, column set and card model for one dataset. Its fetch mode defers columns, but still loads the coordinates and builds the plot for the whole map. The worker decodes typed arrays without selecting a visible geographic subset. The viewer reuses TMAP2's estimator, quantization, packaged regl-scatterplot and SmilesDrawer version. The Explore panel adapts the histogram brushes and category bars from TMAP2's template for touch input and map changes. Rebuild older overviews to add ring counts, HBA and HBD. A small custom shell handles data swaps, search, scoped filters, cards and history. The app uses a single WebGL renderer, native HTTP gzip for typed overview arrays and compressed JSON for local maps. It fetches representative structures lazily. There are no third-party runtime requests.

The [continuous zoom pilot](lod/README.md) placed 1,200 existing secondary trees around their representatives. It loaded 2,399,416 local rows across those trees. At 60 frames per second, 54 of 240 frames lacked requested tiles during the first simulated WAN traversal. The apparent separation between trees is arbitrary. Their internal Morgan layouts and the global MQN tree have different coordinates and distance functions. A visible change of level keeps this distinction clear and lets every cluster open from Parquet. Both approaches remain available for comparison.

Full TMAPs and previews share six RDKit workers. A separate process runs full-tree construction so a cold layout can coexist with a new preview. The SQLite cache holds the latest 1,024 compressed results, with eviction by access time. File size varies with cluster size. Full clusters require memory proportional to their population. A public service would need concurrency limits, dataset access control, a byte budget and isolated jobs.

## Measurements

See [the benchmark notes](BENCHMARKS.md), [standalone TMAP2 data](baseline.json), [SPA data](results.json) and [continuous zoom data](lod/results.json).

```bash
"$TM" -m unittest viewer.test_layouts viewer.test_neighbors viewer.test_search
"$TM" -m viewer.scale "$ROOT"
"$TM" viewer/check_search.py "$CACHE"
# Use a Python with Playwright, psutil and NumPy, plus /usr/bin/chromium.
"$PW" viewer/capture.py /tmp/chelombus-screens
"$PW" viewer/baseline.py
"$PW" viewer/benchmark.py
```

The capture needs the running demo. The benchmarks start isolated local servers. The baseline uses the existing HTML and intercepts its two external libraries with the pinned local npm versions. The app benchmark takes a temporary snapshot of the code and input index with an empty SQLite cache.
