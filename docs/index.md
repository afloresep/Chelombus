# Chelombus

**Billion-scale molecular clustering and visualization on commodity hardware.**

Chelombus enables interactive exploration of ultra-large chemical datasets (up to billions of molecules) with ECFP4 or product quantization and nested TMAPs. Process the entire Enamine REAL database (9.6B molecules) on a single workstation.

**Live Demo**: [https://chelombus.gdb.tools](https://chelombus.gdb.tools)

## Install from PyPI

```bash
pip install chelombus
```

Use Python 3.11 or later. For installations older than 0.3.0, run `pip install -U chelombus`. You can also [try the tutorial in your browser](https://chelombus.gdb.tools/tutorial).

## Start with your data

If you already have one cluster ID per SMILES, [build a Nested TMAP2](nested-tmap.md). For raw SMILES, [cluster and map with ECFP4](ecfp4.md) or use the [original MQN and PQ pipeline](getting-started.md).

```python
from chelombus import NestedTMAP

atlas = NestedTMAP().fit(df)
atlas.show()
```

The same [API](api.md) accepts Parquet files and exports a single static website.
