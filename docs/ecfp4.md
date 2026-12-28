# From SMILES to a nested map with ECFP4

Start here if your molecules have no cluster IDs. For existing assignments, go straight to [Nested TMAP2](nested-tmap.md). Chelombus 0.4.0 adds an optional CPU or CUDA pipeline. The original MQN and PQ workflow stays available.

## Try a small run

Use Python 3.11 or later and a plain text file called `molecules.smi` with one SMILES per line, no header and at least 1,200 valid molecules for this example. Use a new output directory. Download [1,200 distinct example SMILES](https://raw.githubusercontent.com/afloresep/Chelombus/v0.4.0/examples/molecules.smi) sampled from the Enamine REAL tutorial to run the commands unchanged.

```bash
python -m pip install -U 'chelombus[ecfp]'
chelombus cluster-ecfp4 --input molecules.smi --output run -k 3 --atlas
python -m http.server 8000 --bind 127.0.0.1 --directory run/atlas
```

Open [localhost:8000](http://localhost:8000). Zoom into a representative to load all members of its cluster. Drag across a histogram to filter the current map.

## Choose a cluster count

Use the library size divided by your target mean cluster size as a starting point. For 100 million molecules and a mean of 10,000 members, use the following command.

```bash
chelombus cluster-ecfp4 --input molecules.smi --output library -k 10000 --atlas
```

Training and calibration each need at least 200 valid sampled rows per centre. Allow at least 400 times K valid rows overall, with extra headroom for invalid SMILES. Set `--fit-rows` to increase each sample. For K = 100,000, allow about 22 GB of host memory for sampling alone.

- With ID first and SMILES second, add `--id-col 0 --smiles-col 1`. The input can also be a folder or quoted glob. Invalid SMILES and their corresponding IDs are skipped.
- Use `--device cpu` to force CPU or `--device gpu` to require CUDA. The default is automatic. Set `--workers` for fingerprint generation and `--jobs` for independent layout jobs.
- Omit `--atlas` for clustering only. If layout generation stops after assignment, resume with `chelombus build-atlas library/labels library/atlas`.
- Reuse a model in a fresh directory with `chelombus cluster-ecfp4 --input next.smi --model library/models/ecfp.npz --output next-run --atlas`. Assignment starts from scratch and balancing applies to the new dataset.

## What goes into the map?

Chelombus computes 2,048-bit binary Morgan fingerprints at radius 2. Spherical k-means uses cosine similarity and a learned penalty for crowded clusters. After assignment, the pipeline adjusts sizes to within 0.5 to 1.5 times the mean, rounded outwards. The Parquet files in `labels/` contain the final IDs, SMILES and cluster assignments.

The separate `representatives.csv` lists the member closest to each centre by cosine similarity. NestedTMAP takes the assignments from Parquet and selects its own representatives using MQN. Its overview uses MQN and each detailed layout uses Morgan fingerprints and Jaccard distance. The browser loads binary data for the cluster you enter. Publish the entire `atlas/` directory, including its single HTML page.
