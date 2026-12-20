# Workflows

The processing chain of moraine as ten verified pipeline files, 01 to 10, and three optional corrections (decisions 0038,
0059): each one is run end to end on the sample data set before it changes, and the numbers and figures in its guide
come from that run (except `06_gacos`, whose maps every user has to request). The
sample data set is Campi Flegrei: Sentinel-1 descending track 22, 92 dates from 2019-01-02 to 2021-12-29, 981 x
4160 pixels at full resolution, the uplifting caldera west of Naples (`data/CampiFlegrei/README.md` in the
repository says how the GAMMA results were made). The `[vars]` defaults of the files are its values; for other
data give yours with `--var`. Values that `01_load` writes to `raw/meta.toml` (pixel spacings, radar wavelength)
are read from it. The files share one working directory and read each other's outputs, so run them in order:

```bash
moraine run examples/01_load.toml --workdir WORK --var gamma=/path/to/gamma --var reference=YYYYMMDD --var geo=YYYYMMDD
moraine run examples/02_ps.toml --workdir WORK --var shape=NLINES,WIDTH
moraine run examples/03_ds.toml --workdir WORK --var shape=NLINES,WIDTH
moraine run examples/04_refine.toml --workdir WORK
moraine run examples/05_unwrap.toml --workdir WORK --var shape=NLINES,WIDTH
moraine run examples/06_troposphere.toml --workdir WORK --var geoid=METERS
moraine run examples/07_displacement.toml --workdir WORK --var "ref_area=(lon > ...) & (lat > ...)"
moraine run examples/08_dem_error.toml --workdir WORK
moraine run examples/09_velocity.toml --workdir WORK
moraine run examples/10_export.toml --workdir WORK
```

| pipeline | guide | what it does | outputs |
|---|---|---|---|
| `examples/01_load.toml` | [01 Load GAMMA results](01_load.md) | GAMMA results to zarr, coordinates, web mercator | `WORK/raw/` |
| `examples/02_ps.toml` | [02 PS candidates](02_ps.md) | amplitude dispersion + Noise2Fringe temporal coherence | `WORK/ps/` |
| `examples/03_ds.toml` | [03 DS processing](03_ds.md) | SHP, DS candidates, coherence, phase linking, DS selection | `WORK/ds/` |
| `examples/04_refine.toml` | [04 Merge and refine](04_refine.md) | PS + DS, Noise2Fringe Transformer, temporal coherence with the DEM error relative to the neighbourhood | `WORK/pc/` |
| `examples/05_unwrap.toml` | [05 Phase unwrapping](05_unwrap.md) | EMCF on a network of image pairs, phase closure correction, phase of every image | `WORK/unw/` |
| `examples/06_troposphere.toml` | [06 Troposphere](06_troposphere.md) | displacement the troposphere causes, from ERA5 | `WORK/era5/`, `WORK/disp/` |
| `examples/07_displacement.toml` | [07 Displacement](07_displacement.md) | line of sight displacement in millimeters, minus the corrections, relative to a reference area | `WORK/disp/` |
| `examples/08_dem_error.toml` | [08 DEM error](08_dem_error.md) | DEM error of every point, displacement without it | `WORK/disp/` |
| `examples/09_velocity.toml` | [09 Velocity](09_velocity.md) | velocity of every point and its standard deviation | `WORK/disp/` |
| `examples/10_export.toml` | [10 Export](10_export.md) | the points in a GeoPackage file for GIS software | `WORK/disp/` |

Stacks of ISCE2 (topsStack) are loaded with `examples/01_load_isce2.toml` ([guide](01_load_isce2.md)), those of GMTSAR
with `examples/01_load_gmtsar.toml` ([guide](01_load_gmtsar.md)) instead of `01_load`; the other files stay the same.

Optional corrections, independent of each other; `07_displacement` subtracts them:

| pipeline | guide | what it does |
|---|---|---|
| `examples/06_gacos.toml` | [06 Troposphere from GACOS](06_gacos.md) | the troposphere from GACOS instead of ERA5, run instead of `06_troposphere` |
| `examples/06_tide.toml` | [06 Solid earth tides](06_tide.md) | the solid earth tides |
| `examples/06_ionosphere.toml` | [06 Ionosphere](06_ionosphere.md) | the ionosphere from global maps of JPL |

To change a parameter, copy the file into the working directory and edit the copy, or override a `[vars]` value
with `--var name=value`. A rerun skips the steps whose arguments and inputs did not change and reruns everything
downstream of a change; `moraine run FILE --dry-run` shows the plan, `moraine status FILE` the state. A failing
step prints its error and log; fix the cause and run the file again. The file format is the
[pipeline files contract](../contracts/pipeline-file.md); `moraine run FILE --json` prints one JSON object with the
plan, the step records and the summaries of the outputs ([JSON output](../contracts/json-output.md)).

Each guide lists the steps, the parameters to tune, the expected results on the sample data set with the figures
of that run, and what to do when they are off. The guides are the same files the [AI agents](../agent/index.md)
read; the [recorded session](../agent/index.md) ran the files 01-05 of 2026-10-08 on the sample data set (05 then
unwrapped the sequential interferograms with `mcf-pc`).
