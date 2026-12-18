# 10 Export to GIS software

Pipeline: `examples/10_export.toml`. Tutorial: `nbs/Tutorials/CLI/CampiFlegrei/06_products.ipynb`.
Needs [`09_velocity`](09_velocity.md). Decision 0055.

```bash
moraine run examples/10_export.toml --workdir WORK
```

`pc-export` writes points to a GeoPackage file (decision 0055), one SQLite file that QGIS opens by drag and drop
(or Layer > Add Layer > Add Vector Layer) and GDAL reads. The `export` step writes `disp/points.gpkg` with the layer
`points`: a point at the longitude and latitude of every point (WGS84, EPSG:4326) with the fields

| field | value | unit |
|---|---|---|
| `point` | index of the point in the arrays of the working directory, the `ref_point` of the maps | |
| `VEL` | velocity (`pc_velocity.zarr`), positive towards the satellite | mm per year |
| `V_STDEV` | its standard deviation (`pc_velocity_std.zarr`) | mm per year |
| `HEIGHT` | height of the DEM (`pc/pc_hgt.zarr`) | m |
| `COHERENCE` | temporal coherence of `04_refine` (`pc/pc_temp_coh.zarr`) | |
| `DEM_ERROR` | the whole DEM error (`pc_dem_error.zarr`) | m |
| `RMS` | residual RMS of the point (`pc_residual_rms.zarr`) | mm |
| `D20190102`, ... | the displacement without the DEM error at every date (`pc_disp_demcor.zarr`), D followed by YYYYMMDD | mm |

These are the field names of `save_qgis` of MintPy; according to its documentation, the QGIS plugin InSAR Explorer
takes the velocity from `VEL` and the time series from the `D` fields of a Shapefile or GeoPackage layer, and plots
the time series of a point clicked on the map. Missing values (nan) are NULL. The file has a spatial index, so that QGIS
draws hundreds of thousands of points without delay when zoomed in.

In a copy of the example, the fields are the extra keyword arguments of the step (`[step.kw]`): add any array of
one value per point (e.g. `SC_DEM_ERROR = "disp/pc_sc_dem_error.zarr"`), remove fields, or rename them; `ts` takes
another time series (e.g. `disp/pc_disp.zarr`, the displacement with the DEM error), and without `ts` and `dates` the
file has no time series. `mask` writes only the points of a bool mask, e.g. of an area drawn on a map
(`polygon-mask`), for a smaller file. On the command line:

```bash
moraine pc-export --out area.gpkg --lon pc/pc_lon.zarr --lat pc/pc_lat.zarr --mask area_mask.zarr \
    --kw VEL=disp/pc_velocity.zarr --kw V_STDEV=disp/pc_velocity_std.zarr
```

The file takes about 10 bytes per point and field: 330 MB for the sample data (336 830 points, 99 fields), 9.7 GB for
10 million points with the 92 dates and 6 fields.

## Expected results (sample data, Campi Flegrei, 336 830 points, 92 images)

| result | sample value | sane range |
|---|---|---|
| log of `export` | 336830 of 336830 points written to disp/points.gpkg (314.4 MiB) | every point; about 10 bytes per point and field |

Run time: 9.5 s. Large data (10 million points, the 92 dates and 6 fields): 306 s and 1.65 GB (SQLite writes from one
thread; a file of 9.7 GB).

## Checks

- `disp/points.gpkg` in QGIS: the points over the scene, `VEL` as in `disp/pc_velocity_pyramid`; with GDAL,
  `ogrinfo -so disp/points.gpkg points` gives the number of points, the extent and the fields.

## Problems

- `pc-export` fails with "is used twice" or "is also the field of the date": two fields with the same name (ignoring
  case); with "lon / lat must be in degrees": `lon` and `lat` are not the longitude and latitude (e.g. `pc/pc_e.zarr`,
  web mercator); with "not finite": a point without a position, select the points with `mask`.
