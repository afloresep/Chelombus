# Nested TMAP2

Use the [public API and CLI guide](../../docs/nested-tmap.md) for new DataFrames and Parquet assignments. The package includes the native TMAP2 template for releases that lack `render_nested_html`. Browser dependencies and licenses live under `chelombus/_atlas/static/`. The scripts here import that same renderer for migration of published archives.

## Reuse the published Enamine REAL maps

This separate migration path preserves published coordinates. `python -m viewer.atlas.preview CACHE OUT` writes a noindex preview to serve one directory below the original Faerun files. `python -m viewer.atlas.convert SIZES.json ARCHIVE OUT/cluster` consumes a cluster ID to row count dictionary and local source files. During conversion a worker can read an original map from the parent directory when its binary returns 404. The normal Parquet build never uses this fallback. A noindex URL is accessible to anyone who knows it.


Run the published-map adapter from the repository root.

```bash
python -m viewer.atlas.server
```

Open the [overview](http://127.0.0.1:8862/), [an intermediate zoom](http://127.0.0.1:8862/#around/41539), [cluster 41539](http://127.0.0.1:8862/#cluster/41539) or [the largest cluster](http://127.0.0.1:8862/#cluster/9547). The server listens only on loopback. Use the wheel or pinch over a representative, double-click it, use its card, or enter the cluster number. Zoom out to return to the surrounding branches. Click the library name to go back. Search and filters apply to the current level. Search operates on published text and does not project queries through the separate 1B model.

## Data and limits

* The [published TMAP2 overview](https://chelombus.gdb.tools/maps/enamine_representative_TMAP.html) has 92,461 plotted representatives and 92,434 distinct cluster IDs. Preserve every position and edge. Repeated IDs share one download. Summing the source size once per ID gives 9,554,883,852 indexed rows. This counts entries, including possible duplicate structures.
* The server reads the local archive at `/mnt/samsung_2tb/cluster_files_enamine/tmaps_2B` when present. It contains 1,533 maps with 185,790,124 rows, including four large clusters whose HTML returned 404 in the public collection. Use `--archive DIR` to specify another copy. The remaining maps are fetched individually from [the published collection](https://chelombus.gdb.tools/tmaps/tmap_41539_TMAP.html). Internet access is needed on a cache miss outside the archive. The entire remote collection has not been downloaded or individually verified.
* Only arrays are read from the published pages. A parser handles inline Faerun data and both external script names, keeping literal SMILES backslashes. It validates IDs, counts, labels, palettes and tree endpoints. Coincident endpoints share the same coordinates but molecule rows stay distinct. A missing or inconsistent map produces a notice and leaves the current view usable. There is no sampling, re-clustering or re-layout.
* The local Faerun files store property colors, not raw floating-point descriptors. For integer fields the viewer rounds the published bin midpoint, using the original property definitions. MW, LogP and fraction CSP3 are explicitly approximate. In those panels filters operate on the centers of 256 color bins. Their uncertainty can reach half a bin width. The overview uses the original TMAP2 column data.
* At intermediate zoom, non-overlapping squares mask the global tree. A density preview accumulates every loaded point. Up to eight regions are shown and the nearest three are eligible for automatic loading. The active square is transformed to local coordinates in the existing TMAP2 plot while keeping the same screen position. Local trees are independent layouts. Cross-cluster distances between their leaves have no chemical meaning.
* Each compressed tile contains a length-prefixed JSON header, float32 coordinate pairs, uint32 edge pairs, eight uint8 color columns, then newline-separated SMILES. The server keeps an 8 GiB disk cache in `~/.cache/chelombus/published` and limits concurrent conversions to two. Use `--cache DIR` with a fresh directory for another source snapshot. The browser retains up to six decoded maps within a 650,000 row budget, allowing a single larger map. Opening a multimillion-row map requires substantial RAM.

## Browser verification

```bash
/tmp/syndream-tmap2-preview-env/bin/python viewer/atlas/check.py
```

The test requires Playwright and Chromium. It exercises the original canvas across level changes, different source formats, wheel and touch zoom, histogram brushing, molecular cards, text search, ring counts and the 2,577,108-row map. The phone viewport is emulated. Screenshots are written to `~/.cache/chelombus/screens/atlas`. Timings include the form submission and transition. Repeating the script uses the disk cache.
