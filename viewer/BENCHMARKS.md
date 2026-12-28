# Chemical viewer evaluation, 27 December 2026

## Decision

Use one TMAP2-based application and switch levels in place. Offer an immediate choice between an ID-ordered preview and a complete molecular tree. Keep the [continuous zoom experiment](lod/README.md) for testing spatial streaming. Its geometry was already computed and its local sample was much smaller. Its timings cannot be used to predict the cost of generating unseen trees.

### What ran

All browser tests used headless Chromium at 1280 × 800 on this workstation, with a Ryzen 7 8700F, 64 GiB installed memory and an RTX 4090. The browser reported the NVIDIA renderer. The test machine was shared with compute jobs. There was no controlled disk cache flush. The mobile captures are emulated at 390 × 844. There are no physical phone timings.

[Original TMAP2](baseline.json), ten fresh contexts per case. Its two external dependencies were intercepted with local copies. Readiness uses the original loading overlay, including its fixed delay. The 200k stress case lays out 100 existing trees in a grid and preserves their internal edges. It is a rendering stress test only.

| Standalone document | Ready p50 / p95 | Payload p50 | Renderer PSS p50 | Zoom FPS p50 |
| --- | ---: | ---: | ---: | ---: |
| 49,862 representatives | 1,526 / 2,242 ms | 4.24 MB | 147 MiB | 60 |
| 2,000 local rows | 676 / 872 ms | 971 kB | 85 MiB | 60 |
| 200,000 local rows | 2,450 / 2,891 ms | 8.37 MB | 192 MiB | 60 |

[Continuous zoom](lod/results.json) used 49,862 representatives plus 2,399,416 existing local points across 1,200 trees. Initial navigation took 178 / 511 ms p50 / p95. Moving the camera to a new tree took 79 / 95 ms locally and 148 / 165 ms with network emulation, excluding the optional animation. A repeat local move took 30 / 33 ms. Local travel downloaded 1.35 MB of geometry and missed tiles on 19 of 240 frames, versus 54 of 240 in the simulated network case. The browser process tree peaked at 936 MiB summed RSS, including shared pages. Server RSS peaked at 21 MiB. These RSS figures are not comparable to renderer PSS.

### On-demand application

[Browser benchmark](results.json). Twelve fresh contexts, clusters 0 to 11. The first request for each preview misses the layout cache, then the same request hits it. Median and nearest-rank p95 are reported, so the maximum is the p95 in these small samples. Previews are measured from a real click after representative selection to two animation callbacks after drawing. Navigation is measured from page start until ready. FPS describes callback cadence during wheel zoom, with GPU camera scale verified. PSS is sampled after drawing, excluding the browser GPU process. Server PSS includes workers. Payloads omit HTTP headers.

| Browser operation | p50 / p95 | Payload p50 | Renderer / server PSS p50 |
| --- | ---: | ---: | ---: |
| Global ready | 651 / 797 ms | 1.68 MB | 119 / 661 MiB |
| Uncached preview | 6,602 / 12,684 ms | 121 kB | 120 / 667 MiB |
| Cached preview | 86 / 127 ms | 121 kB | 136 / 667 MiB |
| Known representative search, HTTP and JSON only | 44 / 60 ms | | |

Global and cached preview zoom reached a median 60 FPS at 7.81×. The final uncached preview series varied from 1.08 to 12.68 seconds with concurrent CPU workloads. In a separate profile of four previews under load, tree construction alone took 2.05 to 10.53 seconds. The measured p50 is between two groups of timings. It does not describe a guaranteed interactive response.

| Complete cluster | Rows | Cold click to draw | Cached click to draw | Payload | Renderer / server PSS on hit | Zoom FPS on hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 27664 | 17,177 | 6.63 s | 112 ms | 1.05 MB | 151 / 947 MiB | 60 |
| 5564 | 90,630 | 92.02 s | 413 ms | 5.45 MB | 241 / 1,568 MiB | 60 |

Each complete cluster has one first request and one repeat in the final browser series. A separate earlier server-only measurement of 5564 was 43.56 s cold and 19.7 ms cached. The latter excludes browser parsing and rendering. Complete maps should be warmed before a live presentation. The local demo has 0, 27664 and 5564 in cache.

The [earlier 12-cluster run](preview-run.json) had 397 / 573 ms global readiness, 1,157 / 1,928 ms uncached preview, 70 / 80 ms cached preview and 36 / 49 ms for search on known representative text. It preceded isolation of full tree computation and the canonical fallback. Both runs are kept to show variation under changing machine load. A cached layout still travels over HTTP.

### Correctness and costs

- A separate check of 60 stored molecules from 12 seeded random clusters used RDKit aromatic canonical inputs. Text matching alone missed four. With canonical comparison of candidate rows, all 60 mapped to the expected cluster and returned an equivalent structure. A fresh pass took a median of 60 ms and up to 1.39 s under concurrent work. Repeat with `python viewer/check_search.py CACHE` against a running server. Another sample of 48 randomly rewritten SMILES from 12 clusters, including the two largest, also returned 48 matches. Unspecified stereochemistry does not match a specific stereoisomer. The service memoizes 256 queries. This check measures known members, not false positives for arbitrary external compounds.
- A full map of cluster 5564 yielded 90,630 rows and 90,629 edges. LogP at most 3 produced 56,681 visible rows and the same number of downloaded lines. A simultaneous cold preview took 1.76 s while a complete 17,177-row tree took 9.03 s at the HTTP layer. Stopping the wait cancels the browser request. The server continues the computation and serializes full maps, so another full map can queue behind it.
- The exact Morgan ranking stage alone took 0.29 s for 4,698 rows and 4.91 s for 90,630 rows with six warm workers, medians of three checks. Building and delivering a tree takes additional time. A nearest neighbor in another MQN cluster will be missed. No claim of whole-library similarity recall is supported.

## Scale and limits

[Scale check](scale.py) grouped the cluster column with four DuckDB threads five times per case. The first 100 million rows came from an ordered prefix of the real partitions. This cuts one cluster and is not a newly trained library. Median query time was 0.59 s for that prefix (5,260 clusters) and 2.43 s for 955,765,611 rows (49,862 clusters). The latter has median cluster size 17,177, p95 39,358 and maximum 90,630. There are 502,922 possible previews. No HTML is generated for these pages.

| Library rows | Existing Parquet density | Mean population at 50k clusters | Float32 XY alone |
| ---: | ---: | ---: | ---: |
| 100 million | 2.03 GB | 2,000 | 0.8 GB |
| 1 billion | 20.34 GB | 20,000 | 8 GB |
| 10 billion | 203.44 GB | 200,000 | 80 GB |

The table uses 19,444,494,940 measured bytes divided by 955,765,611 rows and assumes unchanged compression. XY excludes edges, labels, picking indices and copies. Even quantized XY at 10 billion points requires 40 GB. A single unpartitioned buffer is infeasible on this GPU. Streaming and level selection are mandatory at this scale.

A ten-billion-row deployment with 50k clusters would have a **mean** cluster over twice the largest verified here. At the present mean population, it would instead require approximately 522k representatives. Before claiming support, validate that overview or partition it, measure the actual cluster-size tail, split oversized groups into a third level, and test simultaneous cache misses on real storage. The pilot's 20-bit leaf keys and flat index cannot simply be extended to five million 2,000-row leaves. No ten-billion-row run, multi-user capacity test or comparison of structural recall against other products was performed.

## Explore panel interaction

On 28 December 2026, headless Chromium at 1280 × 800 opened the cached complete cluster 5564 (90,630 rows). With Filters open, a script set LogP Max to `2 + (i % 6) * 0.4`, dispatched a bubbling input event, then waited for two animation callbacks. Each iteration began at the next animation callback. The first four of 24 iterations warmed the page.

| 20 updates | Synchronous event p50 / p95 | Through two callbacks p50 / p95 |
| --- | --- | --- |
| Numeric panel, Set and sorted indices | 19.15 / 23.5 ms | 33.2 / 33.5 ms |
| Explore panel, byte mask and ordered indices | 10.0 / 12.5 ms | 33.3 / 33.5 ms |

This measures the work of the local SPA before and after the filter change. The animation callbacks do not measure display latency. The earlier payload and load measurements above predate the three additional property columns. The new prepared overview is 1,088,285 compressed bytes. The browser checks in [capture.py](capture.py) exercise mouse and touch brushes, combined ring and LogP selection and filtered export.
