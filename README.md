# Chelombus

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI](https://img.shields.io/pypi/v/chelombus)](https://pypi.org/project/chelombus/)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

**Billion-scale molecular clustering and visualization on commodity hardware.**

Chelombus enables interactive exploration of ultra-large chemical datasets (up to billions of molecules) with ECFP4 or product quantization and nested TMAPs. Process the entire Enamine REAL database (9.6B molecules) on a single workstation.

**Live Demo**: [https://chelombus.gdb.tools](https://chelombus.gdb.tools)

## Build a Nested TMAP2

Already have clusters? All you need is a pandas DataFrame with `smiles` and `cluster_id` columns. Chelombus preserves your assignments and uses the `id` column if present. Install with `pip install chelombus` (Python 3.11 or later).

```python
from chelombus import NestedTMAP

atlas = NestedTMAP().fit(df)
atlas.write_static("website")
atlas.show()
```

In Jupyter, `show()` embeds an interactive map. Publish the entire `website/` folder on a static host. You get one HTML page, the original TMAP2 controls and a complete map for each populated cluster. No GPU, npm or fitted clustering model is required to visualize existing assignments.

| Start with | Open |
| --- | --- |
| An assigned DataFrame | [Run the notebook with 32 molecules](https://github.com/afloresep/Chelombus/blob/v0.5.0/examples/tutorial.ipynb) |
| Unordered Parquet files | [Run a small example and scale it up](https://github.com/afloresep/Chelombus/blob/v0.5.0/examples/enamine_1B_clustering.ipynb) |
| Custom columns, TMAP settings or checkpoints | [Nested TMAP2 guide](https://github.com/afloresep/Chelombus/blob/v0.5.0/docs/nested-tmap.md) |
| Raw SMILES without assignments | [Train, assign and build a site](https://github.com/afloresep/Chelombus/blob/v0.5.0/docs/ecfp4.md) |

For a directory of assigned Parquet files, run one command. Repeat it to resume a build.

```bash
chelombus build-atlas labels/ website/
```

### Start with raw SMILES

The ECFP4 pipeline fits spherical k-means on CPU or CUDA, assigns each molecule to its nearest centre and exports a website. Use one SMILES per line and a fresh output directory.

Chelombus 0.5.0 uses unconstrained cluster sizes by default. Install the ECFP4 extra and run the following commands with Python 3.11 or later.

```bash
python -m pip install -U 'chelombus[ecfp]'
chelombus cluster-ecfp4 --input molecules.smi --output run -k 10000 --atlas
```

For 10,000 centres, the default needs at least 2 million valid molecules. Add `--balanced` when training to keep sizes between 0.5 and 1.5 times the mean. This mode needs at least 4 million valid molecules, as in 0.4.0. Serve `run/atlas/` through a static web server or use the Parquet assignments in `run/labels/`. [Examples and model reuse](https://github.com/afloresep/Chelombus/blob/v0.5.0/docs/ecfp4.md).

## Installation

Install [Chelombus from PyPI](https://pypi.org/project/chelombus/). Nested maps require Chelombus 0.3.0 or later. To upgrade an existing installation, run `pip install -U chelombus`.

```bash
pip install chelombus                 # Build and export maps
pip install 'chelombus[notebook]'     # Add a Jupyter kernel
pip install 'chelombus[clustering]'   # Train PQ models
```

For existing PQ pipelines, install the `clustering` extra to keep `pqkmeans` available. The [installation guide](https://github.com/afloresep/Chelombus/blob/v0.5.0/docs/getting-started.md) covers GPU setup and single-map utilities.

## GPU Acceleration

Every step in the pipeline supports optional GPU acceleration via the `device` parameter: encoder training, PQ encoding, cluster training, and label assignment. When a CUDA GPU is available, `device='auto'` (the default) uses the GPU transparently; otherwise it falls back to CPU.

**Requirements**: `torch` and `triton` (on Linux, `pip install torch` installs both).

```python
encoder = PQEncoder(k=256, m=6, iterations=20)
encoder.fit(training_fps, device='auto')          # GPU KMeans fitting
pq_codes = encoder.transform(fingerprints)        # GPU batch assignment

clusterer = PQKMeans(encoder, k=100000)
clusterer.fit(pq_codes)                           # GPU Triton assign + CPU centroid update
labels = clusterer.predict(pq_codes)              # GPU Triton kernel

# Or force a specific device
labels_cpu = clusterer.predict(pq_codes, device='cpu')
labels_gpu = clusterer.predict(pq_codes, device='gpu')
```

**GPU benchmarks on 1B Enamine REAL molecules** (RTX 4070 Ti SUPER 16GB, K=100,000):

| Stage | Description | Time |
|:---|:---|---:|
| Encoder training | Train codebook on 50M MQN fingerprints | 1.8 min |
| PQ encoding | Encode 1B MQN fingerprints → 1B PQ codes (6-dim) | 3.7 min |
| Cluster training | Train PQKMeans on 1B PQ codes (5 iters, tol=0) | 2.3 hrs |
| Label assignment | Assign 1B PQ codes to 100K clusters | 26.2 min |
| **Total** | | **2.9 hrs** |

Cluster training with the default `tol=1e-3` converges earlier (changed centers dropped from 11.8% → 0.2% over 5 iterations), reducing training time further. Extrapolated to 10B molecules: ~1.2 days.

To reproduce (requires 1B MQN fingerprints as `.npy` chunks):
```bash
python scripts/benchmark_1B_pipeline.py --chunks /path/to/chunks --n 1000000000
```

The GPU implementation uses a custom Triton kernel for cluster assignment that tiles over centers with an online argmin, never materializing the N x K distance matrix. The kernel supports any number of subvectors M via compile-time unrolling (`tl.static_range`). VRAM usage is ~(M+4) bytes/point, so even an 8 GB GPU can process hundreds of millions of points per batch.

## Project Structure

```
chelombus/
├── chelombus/
│   ├── nested.py         # Public NestedTMAP API
│   ├── _atlas/           # Grouping, layouts and static viewer
│   ├── encoder/          # Product Quantization encoder
│   ├── clustering/       # PQk-means wrapper
│   ├── streamer/         # Memory-efficient data streaming
│   └── utils/            # Fingerprints, visualization, helpers
├── scripts/              # Pipeline scripts
│   └── pipeline/         # ← end-to-end example: SMILES → clusters → TMAP website
├── examples/             # Tutorial notebooks
└── tests/                # Unit tests
```

> **Want to run the whole thing end-to-end?** See **[`scripts/pipeline/`](https://github.com/afloresep/Chelombus/blob/v0.5.0/docs/ecfp4.md)**.
> It is a self-contained, numbered, copy-paste example that takes a plain SMILES
> file all the way to a browsable nested-TMAP website, with a one-command driver
> (`run_all.sh`) and a plain-English README.


## Choosing k (Number of Clusters)

The `scripts/select_k.py` script sweeps over k values on a subsample to help pick the right number of clusters. It supports **checkpointing**, if interrupted, rerun the same command and it resumes from where it left off.

```bash
python scripts/select_k.py \
    --pq-codes data/pq_codes.npy \
    --encoder models/encoder.joblib \
    --n-subsample 10000000 \
    --k-values 10000 25000 50000 100000 200000 \
    --iterations 10 \
    --output results/k_selection.csv \
    --plot results/k_selection.png
```

**Results on 100M Enamine REAL molecules** (RTX 4070 Ti SUPER 16GB, AMD Ryzen 7 64GB RAM):

| k | Avg Distance | Empty Clusters | Median Cluster Size | Fit Time (GPU) | Fit Time (CPU) |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 3.67 | 7.1% | 9,061 | 1.7 min | 1.3 h |
| 25,000 | 2.74 | 13.5% | 3,680 | 3.3 min | 3.1 h |
| 50,000 | 2.17 | 19.5% | 1,879 | 6.0 min | 6.2 h |
| 100,000 | 1.69 | 26.7% | 960 | 9.1 min | 12.6 h |
| 200,000 | 1.30 | 34.7% | 492 | 17.6 min | 26.4 h |

**Guidelines:**
- **k = 50,000** is a good default — under 20% empty clusters, median size ~1,900, and the avg distance improvement starts plateauing beyond this point.
- **k = 100,000** if you need tighter clusters and can tolerate ~27% empty clusters.
- Beyond 200K, over a third of clusters are empty — diminishing returns.

## Documentation

- **Full docs**: [https://chelombus.gdb.tools](https://chelombus.gdb.tools)
- **Tutorial**: See `examples/tutorial.ipynb` for a hands-on introduction
- **Large-scale example**: See `examples/enamine_1B_clustering.ipynb`
- **API Reference**: See `docs/api.md` or the hosted docs

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_encoder.py -v
```

## Citation

If you use Chelombus in your research, please cite:

```bibtex
@article{flores2026nested,
  title={Nested TMAPs to Visualize Billions of Molecules},
  author={Flores Sepulveda, Alejandro and Reymond, Jean-Louis},
  journal={Journal of Chemical Information and Modeling},
  volume={66},
  number={10},
  pages={5595--5601},
  year={2026},
  publisher={ACS Publications}
}
```

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Write tests for new functionality
4. Submit a pull request

## License

MIT License. See [LICENSE](https://github.com/afloresep/Chelombus/blob/v0.5.0/LICENSE) for details.

## Acknowledgments

- [PQk-means](https://github.com/DwangoMediaVillage/pqkmeans) by Matsui et al.
- [TMAP](https://github.com/reymond-group/tmap) by Probst & Reymond
- [RDKit](https://www.rdkit.org/) for cheminformatics functionality
- Swiss National Science Foundation (grant no. 200020_178998)
