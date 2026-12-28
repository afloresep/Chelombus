# API Reference

## Nested TMAP2

See the [worked examples](nested-tmap.md) for DataFrame and Parquet inputs.

::: chelombus.nested.NestedTMAP
    options:
      members: [fit, show, write_static, close]

## Balanced ECFP4 clustering

See the [command-line guide](ecfp4.md) for streaming assignment and map export.

::: chelombus.clustering.spherical.SphericalKMeans
    options:
      members: [fit, predict, save, load, repair]

## Core Classes

### DataStreamer

::: chelombus.streamer.data_streamer.DataStreamer

### FingerprintCalculator

::: chelombus.utils.fingerprints.FingerprintCalculator

### PQEncoder

::: chelombus.encoder.encoder.PQEncoder

### PQKMeans

::: chelombus.clustering.PyQKmeans.PQKMeans

## Standalone maps

::: chelombus.utils.visualization.create_tmap

::: chelombus.utils.visualization.representative_tmap

## Cluster I/O

::: chelombus.utils.cluster_io

## Helper Functions

::: chelombus.utils.helper_functions
