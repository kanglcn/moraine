# Design decisions

Architecture decision records (ADR): one file per decision that shapes how moraine is built or used,
with its reasons and what must not be done because of it. Agents and contributors read this index
before changing the design; a decision is changed by a new record, not by editing code against it.

## Index

| # | decision | status |
|---|---|---|
| [0001](0001-record-decisions.md) | Record design decisions as ADRs in docs/decisions | Accepted |
| [0002](0002-pytorch-for-deep-learning.md) | Deep learning inference uses PyTorch only | Accepted |
| [0003](0003-plain-python-no-nbdev.md) | Develop moraine as a plain Python package, not with nbdev | Accepted |
| [0004](0004-no-docs-website.md) | No documentation website for now | Superseded by 0037 |
| [0005](0005-cli-generated-from-docstrings.md) | The command line is generated from moraine.cli signatures and docstrings | Accepted |
| [0006](0006-toml-pipelines.md) | Processing chains are TOML pipelines that resume | Accepted |
| [0007](0007-visualization-through-pyramids.md) | Visualization and result statistics go through pyramids | Superseded by 0018 |
| [0008](0008-tool-independent-agent-docs.md) | Agent documentation is tool independent and tested | Accepted |
| [0009](0009-verified-examples.md) | Example pipelines are verified on real data | Superseded by 0038 |
| [0010](0010-versioned-contracts.md) | Formats others depend on are versioned contracts | Accepted |
| [0011](0011-architecture-map.md) | The module map and layer rules are tested | Accepted |
| [0012](0012-network-emcf-inversion.md) | Redundant networks, EMCF unwrapping and time series inversion | Accepted |
| [0013](0013-own-delaunay-and-mcf.md) | Own Delaunay triangulation and successive shortest path MCF | Accepted |
| [0014](0014-interactive-views-as-notebooks.md) | Interactive views are generated notebooks | Superseded by 0018 |
| [0015](0015-api-package.md) | The API layer is the package moraine.api, grouped by topic | Accepted |
| [0016](0016-tile-viewer-anywidget-leaflet.md) | Tile viewer with anywidget and Leaflet, tiles through the notebook channel | Superseded by 0018 |
| [0017](0017-polygons-as-geojson.md) | Polygons are GeoJSON files in longitude / latitude or radar grid coordinates | Accepted |
| [0018](0018-one-viewer.md) | One viewer: `moraine.cli.view` replaces the holoviews plots | Accepted |
| [0019](0019-chunks-space-blocks-one-image.md) | Data are chunked by blocks in space and one image per chunk | Accepted |
| [0020](0020-emcf-any-image-pair-network.md) | EMCF on any network of image pairs, in steps of their own units | Accepted |
| [0021](0021-closure-correction-by-regions.md) | Unwrapping errors are corrected by phase closure per region, as in MintPy | Accepted |
| [0022](0022-closure-correction-outputs-phase-time-series.md) | The phase closure correction outputs the phase time series; no least squares inversion | Accepted |
| [0023](0023-emi-adaptive-regularization.md) | EMI regularizes coherence matrices that are not positive definite, adaptively per point | Accepted |
| [0024](0024-weighted-ds-temporal-coherence.md) | Weighted DS temporal coherence with noise-free squared coherence weights | Accepted |
| [0025](0025-oversampling-from-speckle-correlation.md) | The oversampling of the SLCs is measured from the speckle correlation | Accepted |
| [0026](0026-emi-regularized-by-default.md) | EMI is regularized by default; DS are selected by temporal coherence | Accepted |
| [0027](0027-small-ds-quality-interface.md) | Weighted temporal coherence through `ds_temp_coh`; no EMI quality output; speckle correlation internal | Accepted |
| [0028](0028-ds-selection-by-connected-image-pairs.md) | DS are selected by the connectivity of the coherent image pairs, not by the number of effective pairs | Accepted |
| [0029](0029-numba-cache-by-source-hash.md) | Compiled numba functions are cached in a directory named after the hash of the sources | Accepted |
| [0030](0030-gpu-kernels-in-numba-cuda.md) | GPU kernels are written with numba.cuda (numba-cuda), not as cupy C++ kernels | Accepted |
| [0031](0031-gpu-emi-kernel.md) | The regularized EMI on the GPU is one numba.cuda thread block per point with its matrices in shared memory | Accepted |
| [0032](0032-window-arrays-whole-window-per-chunk.md) | Window arrays keep the whole window of a pixel in one chunk | Accepted |
| [0033](0033-executor-for-commands.md) | The commands run their work as tasks of an executor, not as dask array graphs | Accepted |
| [0034](0034-own-workers-no-dask.md) | The workers of the commands are moraine's own; dask is not a dependency | Accepted |
| [0035](0035-pyramid-levels-and-statistics.md) | Pyramid levels by decimation or by mean; statistics of the data computed when a pyramid is built | Superseded by 0049 |
| [0036](0036-3d-views-over-terrain.md) | 3D views over the terrain with deck.gl and public elevation tiles | Accepted |
| [0037](0037-manual-website-generated.md) | The manual is a website generated from the docstrings, the command registry and docs/ | Accepted |
| [0038](0038-sample-data-campi-flegrei.md) | The sample data set of the examples, guides and manual is Campi Flegrei | Accepted |
| [0039](0039-zarr-one-file-per-chunk-no-sharding.md) | Zarr arrays are written one file per chunk, without sharding | Accepted |
| [0040](0040-deformation-products.md) | Deformation products: displacement time series, DEM error and velocity | Superseded by 0048 |
| [0041](0041-api-grouped-by-stage.md) | The API is grouped by processing stage | Accepted |
| [0042](0042-formulas-in-the-manual-mathjax.md) | Formulas in the manual are LaTeX, typeset by MathJax | Accepted |
| [0043](0043-no-threaded-library-in-numba-parallel-kernels.md) | Numba parallel kernels call no threaded library (BLAS, LAPACK) | Accepted |
| [0044](0044-perpendicular-baselines-per-pixel-from-the-orbits.md) | Perpendicular baselines per pixel from the orbits | Accepted |
| [0045](0045-own-elementwise-expressions-no-numexpr.md) | Elementwise expressions are evaluated by moraine; numexpr and pandas are not dependencies | Accepted |
| [0046](0046-pyramid-processes-from-a-forkserver.md) | The pyramids render in processes started by a forkserver | Accepted |
| [0047](0047-image-pairs-sorted-reference-first.md) | Image pairs are sorted without duplicates, the reference index smaller than the secondary | Accepted |
| [0048](0048-dem-error-in-two-parts.md) | Deformation products, with the DEM error in two parts | Accepted |
| [0049](0049-pyramids-of-moraine-0-10-or-later-only.md) | Only complete pyramids of moraine 0.10.0 or later are read; their statistics are the stored ones | Accepted |
| [0050](0050-zarr-imported-with-cupy-hidden.md) | zarr is imported with cupy hidden | Accepted |
| [0051](0051-troposphere-from-era5-pressure-levels.md) | Tropospheric delay from ERA5 pressure levels, computed by moraine | Accepted |
| [0052](0052-argument-errors-are-usage-errors.md) | Errors in the arguments of a command are usage errors, raised as ArgumentError in any layer | Accepted |
| [0053](0053-troposphere-power-law-of-height.md) | The troposphere stratified with height, fitted to the displacement as a power law of the height | Accepted |
| [0054](0054-velocity-with-dates-excluded-by-the-user.md) | Velocity of points by least squares, with the dates to exclude given by the user | Accepted |
| [0055](0055-export-of-points-to-geopackage.md) | Export of points to GeoPackage, written without GDAL, with the field names of MintPy | Accepted |
| [0056](0056-solid-earth-tides-of-the-iers-conventions.md) | Solid earth tides of the IERS Conventions, own code, one time per image | Accepted |
| [0057](0057-ionosphere-from-global-ionosphere-maps.md) | Ionosphere from the global ionosphere maps of JPL, at the pierce point of every point | Accepted |
| [0058](0058-troposphere-from-gacos.md) | Troposphere from the zenith delay maps of GACOS, without the nodes of the sea | Accepted |
| [0059](0059-examples-of-one-topic.md) | The example of the products is split: one topic per file, every correction a file of its own | Accepted |
| [0060](0060-per-point-steps-on-cpu-and-gpu.md) | Steps that solve a small problem per point run on the CPU and on the GPU, from one function per point | Accepted |
| [0061](0061-load-isce2-stacks.md) | Every processor has its own loader that writes the same raw/ files; ISCE2 topsStack | Accepted |
| [0062](0062-flattening-from-the-orbits.md) | The phase of the flat earth and the topography is computed from the orbits by moraine | Accepted |
| [0063](0063-load-gmtsar-stacks.md) | Stacks of GMTSAR: one subswath of Sentinel-1, coordinates interpolated between the posts of its DEM | Accepted |
| [0064](0064-join-gmtsar-subswaths.md) | Neighbouring subswaths of GMTSAR are joined when they are loaded, with one seam for all images | Accepted |
| [0065](0065-gamma-look-vector-and-baselines-from-the-orbits.md) | The look vector and the scene centre baselines of GAMMA stacks are computed from the orbits | Accepted |
| [0066](0066-exact-delaunay-on-the-pixel-grid.md) | The Delaunay triangulation is exact on the grid of the pixels, with its spacings | Accepted |

## Writing a record

- File name `NNNN-short-title.md`, the next free number; add it to the index in the same change.
- Sections, in this order: the title line `# NNNN Title`, then `Status`, `Date`, `Context`, `Decision`,
  `Consequences`, `Do not`.
- Status is one of `Proposed`, `Accepted`, `Superseded by NNNN`, `Deprecated`.
- To change a decision, write a new record and mark the old one `Superseded by NNNN`; keep the old file.
- Keep records short: the reason and the rule matter, the history is in git.
- `tests/test_decisions.py` checks the index, the sections and the status of every record.
