# From SMILES to a nested map with ECFP4

Start here if your molecules have no cluster IDs. For existing assignments, go straight to [Nested TMAP2](nested-tmap.md). The ECFP4 pipeline runs on CPU or CUDA. By default it assigns each molecule to the centre with the highest cosine similarity. Use `--balanced` when you need predictable sizes for individual maps.

> Upgrading from 0.4.0? New fits in 0.5.0 use one training sample. Add `--balanced` to keep the earlier size constraints. Existing models keep their original mode.

## Try a small run

Use Python 3.11 or later and a plain text file called `molecules.smi` with one SMILES per line, no header and at least 600 valid molecules for this example (1,200 with balancing). Use a new output directory. Download [1,200 distinct example SMILES](https://raw.githubusercontent.com/afloresep/Chelombus/v0.5.0/examples/molecules.smi) sampled from the Enamine REAL tutorial to run the commands unchanged.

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

| Training mode | Minimum valid rows for K centres | K = 10,000 | Assignment |
| --- | ---: | ---: | --- |
| Default | 200 × K | 2 million | Nearest centre, one pass after fitting |
| `--balanced` | 400 × K | 4 million | Learned penalties, calibration and size repair |

The default can leave some centres empty. Each occupied cluster gets a representative. To limit the largest map, train in a fresh directory with the flag.

```bash
chelombus cluster-ecfp4 --input molecules.smi --output bounded -k 10000 --balanced --atlas
```

Balanced runs use a separate calibration sample. Final sizes fall between half and 1.5 times the mean, rounded outwards for large libraries. Repair may need to regenerate fingerprints for donor molecules.

Set `--fit-rows` to increase the number of rows per sample. For K = 100,000, one sample of 20M packed fingerprints occupies 5.12 GB. Sampling also allocates temporary arrays and indices. Allow extra input for invalid SMILES.

## Input, output and model reuse

- With ID first and SMILES second, add `--id-col 0 --smiles-col 1`. The input can also be a folder or quoted glob. Invalid SMILES and their corresponding IDs are skipped.
- Use `--device cpu` to force CPU or `--device gpu` to require CUDA. The default is automatic. Set `--workers` for fingerprint generation and `--jobs` for independent layout jobs.
- Omit `--atlas` for clustering only. If layout generation stops after assignment, resume with `chelombus build-atlas library/labels library/atlas`.
- Reuse a model in a fresh directory with `chelombus cluster-ecfp4 --input next.smi --model library/models/ecfp.npz --output next-run --atlas`. The saved model determines the assignment mode. Omit `--balanced` and `--fit-rows` when loading it. Models from 0.4.0 retain their size constraints, including models with all-zero prices.

## Python API

For precomputed fingerprints, pass a NumPy `uint8` array with 256 bytes per molecule in NumPy packbits order. The default fit takes one sample.

```python
from chelombus import SphericalKMeans

model = SphericalKMeans(k=10_000).fit(train)
labels = model.predict(fingerprints)
```

To enforce size bounds, fit on disjoint samples and repair the complete label vector once. For this in-memory example, `fingerprints` contains the full library.

```python
model = SphericalKMeans(k=10_000, balanced=True).fit(train, calibration)
labels = model.predict(fingerprints)
sizes, representatives = model.repair(labels, fingerprints.__getitem__)
```

The 0.4 call `SphericalKMeans(k).fit(train, calibration)` keeps its balanced behaviour. The CLI handles repair automatically in balanced mode.

## What goes into the map?

Chelombus computes 2,048-bit binary Morgan fingerprints at radius 2. The Parquet files in `labels/` contain the final IDs, SMILES and cluster assignments.

The separate `representatives.csv` lists the member closest to each centre by cosine similarity. NestedTMAP takes the assignments from Parquet and selects its own representatives using MQN. Its overview uses MQN and each detailed layout uses Morgan fingerprints and Jaccard distance. The browser loads binary data for the cluster you enter. Publish the entire `atlas/` directory, including its single HTML page.

## Choosing between the two modes

On 955,765,611 Enamine REAL rows, the default kept more of each query's closest neighbours in the same cluster. The balanced run limited the size of the largest download. With 100,000 centres, both runs populated all 100,000 clusters.

| Mode | Top 10 retained | Median size | 99th percentile | Largest cluster |
| --- | ---: | ---: | ---: | ---: |
| Nearest centre | 63.55% | 8,814 | 24,505 | 59,471 |
| Balanced | 61.64% | 9,441 | 14,217 | 14,337 |

Both models used the same 20 million training rows. The balanced model used another 20 million for calibration. For 3,000 random queries, we found the ten nearest neighbours by exact binary ECFP4 Tanimoto similarity across all 955,765,611 rows, excluding the query itself. We then measured the fraction assigned to the query's cluster. The paired difference was 1.91 percentage points (95% bootstrap interval over queries, 1.26 to 2.56). These results describe one library and one seed.

Only three of the 100,000 unconstrained clusters exceeded 50,000 members. We built the largest cluster as a complete secondary TMAP on the test workstation. Feature calculation, layout and binary export took 30.8 seconds. The compressed file was 2.50 MB and contained 59,471 distinct positions. This measures one cluster. Loading time in a browser depends on the network and device.

The benchmark replayed the balanced sampler to use identical training rows. The CLI draws one sample by default, so reusing a seed across the two modes can produce different training sets. The public 9.6 billion record map still uses its original assignments.

![Top-ten retention and cluster size in the 100M and 955.8M experiments](assets/ecfp4-benchmark.png)

The 100M experiment used the first 100 million records from an ordered collection and a separate set of 3,000 queries. With 10,000 centres, the new fit retained 68.11% of the ten closest neighbours and took 4 min 21 s. Balancing retained 65.43% and took 5 min 13 s. Both timings include fitting, assignment and tracking representatives on an RTX 4090 with fingerprints and training samples ready. The balanced time includes calibration and repair. These were single runs under different loads. The 955.8M runs used different fingerprint caching and output paths, so the figure omits a timing comparison at that scale.
