# Tutorials

The notebooks of `nbs/Tutorials/CLI/CampiFlegrei/` in the repository: the same steps as the
[workflows](../workflows/index.md), written as Python calls of `moraine.cli` with interactive views (`mc.view`) of
every result, on the Campi Flegrei data set (Sentinel-1 descending track 22, 92 dates 2019-2021, the uplifting
caldera near Naples: urban, many PS and DS; how the data were prepared is in `data/CampiFlegrei/README.md`).

| notebook | what it does |
|---|---|
| [01 Load data](CampiFlegrei/01_load.md) | GAMMA results to zarr, coordinates, metadata |
| [02 PS processing](CampiFlegrei/02_ps.md) | amplitude dispersion, Noise2Fringe temporal coherence, PS candidates |
| [03 DS processing](CampiFlegrei/03_ds.md) | SHP, DS candidates, coherence matrices, phase linking, DS selection |
| [04 Pixel refinement](CampiFlegrei/04_refine.md) | merge PS and DS, Noise2Fringe Transformer, DEM error relative to the neighbourhood, temporal coherence |
| [05 Phase unwrapping](CampiFlegrei/05_unwrap.md) | EMCF unwrapping and phase closure correction |
| [06 Troposphere](CampiFlegrei/06_troposphere.md) | displacement the troposphere causes, from ERA5 (or GACOS) |
| [06 Solid earth tides](CampiFlegrei/06_tide.md) | optional: displacement the tides of the solid Earth cause |
| [06 Ionosphere](CampiFlegrei/06_ionosphere.md) | optional: displacement the ionosphere causes, from global ionosphere maps |
| [07 Displacement](CampiFlegrei/07_displacement.md) | line of sight displacement in millimeters, minus the corrections, relative to a reference area drawn on a map; optional: the stratified troposphere from the displacement itself |
| [08 DEM error](CampiFlegrei/08_dem_error.md) | spatially correlated DEM error, displacement without it |
| [09 Velocity](CampiFlegrei/09_velocity.md) | velocity and its standard deviation, residuals of the images, map in 3D over the terrain |
| [10 Export](CampiFlegrei/10_export.md) | GeoPackage of the points for GIS software |

!!! info "Text and code only"
    The notebooks are committed without outputs, so these pages show the text and the code but not the figures.
    Run a notebook in Jupyter or VS Code to see the interactive maps, or look at the figures of the real run in the
    [workflow guides](../workflows/index.md) and the [agent session](../agent/index.md). Each page links to its
    notebook on GitHub.

Run the notebooks in order; every notebook reads the results of the previous ones in its own folder.
