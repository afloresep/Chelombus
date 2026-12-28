# Convert the published Enamine REAL maps

These tools reuse the coordinates, edges, representative SMILES and cluster assignments of the published Enamine archive. For new SMILES and cluster IDs, use [NestedTMAP](../../docs/nested-tmap.md) or `chelombus build-atlas labels/ website/`.

Run from the repository root with Chelombus installed. The first command reads `cache/enamine_representative_TMAP.html`, downloading the published overview if absent. It creates the row counts in `cache/sizes.json` and a static viewer in `website/`. The second command reads local Faerun HTML and JavaScript files from `archive/`. It skips existing tiles and exits with a nonzero status if a conversion fails.

```bash
python -m scripts.enamine_archive.preview cache website
python -m scripts.enamine_archive.convert cache/sizes.json archive website/cluster
python -m http.server 8862 --bind 127.0.0.1 --directory website
```

Open [the local site](http://127.0.0.1:8862/). While conversion is in progress, missing tiles can load from the original `tmap_<id>_TMAP.html` files if the viewer is hosted one directory below them. This preview has a noindex directive. Anyone with the URL can still open it.

After conversion, run `python chelombus/_atlas/density.py website` to create small previews for clusters with at least 500,000 rows. This reads the first part of each large binary without recomputing layouts. Publish the `preview/` directory alongside `cluster/`, set `previewMinRows` to `500000` in `metadata.json` and remove the `archive` fallback after verifying the full collection. Use the updated viewer HTML when upgrading an older site.

The published overview has 92,461 points and 92,434 unique cluster IDs. Repeated IDs share a tile. Summing one count per ID gives 9,554,883,852 rows, including possible duplicate structures. The original maps stored property colors. Filters for molecular weight, LogP and fraction CSP3 use approximate values reconstructed from the bin centers. Each cluster is an independent layout.

To check the complete archive in Chromium, install Playwright and run `python -m scripts.enamine_archive.check` with the local site running. The check uses desktop and emulated phone viewports and writes screenshots to `~/.cache/chelombus/screens/atlas`.
