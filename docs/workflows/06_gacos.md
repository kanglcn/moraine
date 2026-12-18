# 06 Troposphere from GACOS (optional)

Pipeline: `examples/06_gacos.toml`, run instead of `examples/06_troposphere.toml`. Needs `04_refine` and the maps of
GACOS, which you request yourself.

```bash
moraine run examples/06_gacos.toml --workdir WORK --var gacos_dir=/path/to/gacos
```

GACOS (http://www.gacos.net, Yu et al., 2018) makes zenith total delay maps of about 90 m from the high resolution
model of ECMWF, GNSS where there is GNSS, and the heights of a DEM; `pc-tropo-gacos` (decision 0058) takes them
instead of ERA5. GACOS has no programming interface: request the maps on its web page, with

- the area: a rectangle around the points, a little larger (the longitude / latitude box of `raw/meta.toml` of
  `01_load`), the same for all dates;
- the time of the day in UTC: the time of the images (`times` of `raw/meta.toml`, e.g. 05:12 for the sample data);
- the dates (YYYYMMDD, at most 20 per request: 5 requests for the 92 images of the sample data);
- the output format "Binary grid".

GACOS sends a link by e-mail; put the files of all dates (`YYYYMMDD.ztd` and `YYYYMMDD.ztd.rsc`) into one directory and
give it as `gacos_dir` (`WORK/gacos/` by default).

## Steps

1. `pc-tropo-gacos`: the displacement the troposphere causes at every point in every image relative to the first
   image. The delay of a point is that of the four nodes around it, divided by the sine of the elevation of the look
   vector, in the same units and sign as with ERA5. Nodes of the sea are 0 in the files and left out: a point next to
   the coast takes the nodes of the land around it, and a point with only sea around it gets nan (the log says how many). The
   heights are those of the DEM of GACOS, not of the points; a point 20 m above it (a roof) errs by about 1 mm between
   two images.
2. `pc-pyramid` of the troposphere on the map.

Output: `WORK/disp/pc_tropo.zarr` (n_points, nimages) float32, the same as that of
[`06_troposphere`](06_troposphere.md), which it replaces: [07](07_displacement.md) subtracts it without a change. Run one
of the two, not both.

This file was not run on the sample data, whose maps have to be requested; `pc-tropo-gacos` was checked on the example
of GACOS (decision 0058).

## Problems

- `pc-tropo-gacos` fails with "no map of GACOS": the files of some dates are missing in `gacos_dir`; with "another
  grid": the requests were of different areas (request all dates over the same area); with "outside the GACOS maps":
  the area of the requests is too small.
