# Getting started

## Installation

Use Python 3.11 or later. Install [Chelombus from PyPI](https://pypi.org/project/chelombus/). For an existing installation, run `pip install -U chelombus` to get the nested map API introduced in 0.3.0.

| Task | Install |
| --- | --- |
| Cluster raw SMILES with ECFP4 (0.5.0+) | `pip install -U 'chelombus[ecfp]'` |
| Map existing clusters | `pip install chelombus` |
| Run the example notebooks | `pip install 'chelombus[notebook]'` |
| Train PQ models too | `pip install 'chelombus[clustering,notebook]'` |

If you already have assigned rows, follow [Build a Nested TMAP2](nested-tmap.md). You can skip all training steps below.

## Cluster raw molecules

For ECFP4, follow [SMILES to a website](ecfp4.md). The instructions below cover the original MQN and PQ workflow.

The `clustering` extra provides `pqkmeans`, which requires a supported native build. The original clustering pipeline was tested on Linux x86_64. For the optional GPU path, install PyTorch and Triton for your CUDA environment.

The [tutorial notebook](https://github.com/afloresep/Chelombus/blob/v0.5.0/examples/tutorial.ipynb) demonstrates training on a small sample and keeping IDs aligned when parsing fails. To build a website after prediction, add the labels to the corresponding valid rows.

```python
from chelombus import NestedTMAP

assigned = valid_molecules.assign(cluster_id=labels)
atlas = NestedTMAP().fit(assigned)
atlas.write_static("website")
```

## GPU Acceleration

When PyTorch and Triton are installed with CUDA support, the entire PQ pipeline runs on GPU.

**GPU benchmarks on 10M Enamine MQN fingerprints** (RTX 4070 Ti SUPER 16GB, k=10,000):

| Stage | Time |
|:---|---:|
| `encoder.fit()` (10M, m=6, k=256) | 12.1s |
| `encoder.transform()` (10M) | 1.8s |
| `clusterer.fit()` (10M, k=10K, 5 iters) | 15.4s |
| `clusterer.predict()` (10M) | 2.1s |
| **Total** | **31.4s** |

At 1B scale with k=100K, the full pipeline completes in ~2.9 hours on the same GPU.

### Explicit device control

```python
# Force GPU
encoder.fit(X_train, device='gpu')

# Force CPU
encoder.fit(X_train, device='cpu')

# Auto-detect (default for fit; transform/predict auto-detect always)
encoder.fit(X_train, device='auto')
```

The GPU path uses VRAM-aware batching — it queries free GPU memory and sizes batches automatically so you don't need to worry about OOM errors.

## Optional standalone maps

The following utilities create individual maps. Use [NestedTMAP](nested-tmap.md) for a connected website.

### From Python

```python
from chelombus import sample_from_cluster
from chelombus.utils.visualization import create_tmap, representative_tmap

# Visualize molecules from a cluster
df = sample_from_cluster('results/', cluster_id=42, n=1000)
create_tmap(
    smiles=df['smiles'].tolist(),
    fingerprint='morgan',
    properties=['mw', 'logp', 'qed', 'n_rings'],
    tmap_name='cluster_42',
)

# Representative TMAP with cluster IDs
representative_tmap(
    smiles=rep_smiles,
    cluster_ids=rep_cluster_ids,
    fingerprint='mqn',
    tmap_name='representatives',
)
```

### From CLI

```bash
chelombus-tmap --smiles molecules.smi --fingerprint morgan --output my_tmap
chelombus-tmap --cluster-file representatives.csv --output rep_tmap
```

## Pipeline Scripts

For the full end-to-end pipeline (SMILES → clusters → nested TMAP website), see
**`scripts/pipeline/`** — a self-contained, numbered run-order with its own
README and a one-command driver (`run_all.sh`). Other useful scripts in
`scripts/`:

| Script | Description |
|---|---|
| `pipeline/02_assign_clusters.py` | Assign clusters to SMILES with trained models |
| `benchmark_1B_pipeline.py` | Full pipeline benchmark at billion scale |
| `benchmark_gpu_predict.py` | GPU vs CPU predict benchmarks |
| `k_selection_gpu.py` | GPU-accelerated k hyperparameter sweep |

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_encoder.py -v
```
