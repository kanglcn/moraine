# 01 Load ISCE2 stacks (instead of GAMMA)

Pipeline: `examples/01_load_isce2.toml`, run instead of `examples/01_load.toml` for Sentinel-1 stacks coregistered with
the stack processor of ISCE2, [topsStack](https://github.com/isce-framework/isce2/tree/main/contrib/stack/topsStack)
(decision 0061). It writes the same files as [01](01_load.md), so 02 to 10 run without a change.

```bash
pip install 'moraine[isce2]'        # rasterio, which reads the images; ISCE2 itself is not needed
moraine run examples/01_load_isce2.toml --workdir WORK --var stack_dir=/path/to/stack \
    --var lonlat_bbox=WEST,SOUTH,EAST,NORTH
moraine info WORK/raw/rslc.zarr     # its first two dimensions are the `shape` of 02, 03 and 05
```

## Input

The working directory of `stackSentinel.py` (`stack_dir`) after its last step. Make the stack with the workflow `slc`,
which writes the merged images to disk:

```bash
stackSentinel.py -s SLC_DIR -o ORBIT_DIR -a AUX_DIR -d DEM.wgs84 -b 'SOUTH NORTH WEST EAST' -m YYYYMMDD -W slc
# then every file of run_files/, in order
```

The other workflows (interferogram, correlation) leave the merged images virtual: they are read too, as long as the
files of the bursts exist. These parts of the directory are read:

```
stack/
├── reference/IW?.xml                                  grid, times and orbit of the reference date
├── secondarys/YYYYMMDD/IW?.xml                        times and orbits of the other dates
└── merged/
    ├── SLC/YYYYMMDD/YYYYMMDD.slc.full                 coregistered images, flattened by topsStack
    └── geom_reference/{lat,lon,hgt,los}.rdr.full      coordinates and look angles of every pixel
```

The reference date need not be given: it is the date that is not in `secondarys/`. The merged images have the size of
the bursts, a whole frame 13000 x 68000 pixels, so give the area to process as `lonlat_bbox`, [west, south, east,
north] in degrees. The metadata step finds the part of the images with this area, `window`, and the other steps load
only this part. Without `lonlat_bbox` (remove it from the step in a copy of the file) everything is loaded.

## Steps and outputs (WORK/raw/)

| step | command | output |
|---|---|---|
| metadata | load-isce2-metadata | `meta.toml`: the keys of [01](01_load.md), and `window`, [first line, number of lines, first sample, number of samples] of the part to load. `times` are those at which the satellite saw the scene centre; `lonlat_bbox` is the extent of the pixels of the window |
| rslc | load-isce2-rslc | `rslc.zarr` (nlines, width, nimages) complex64, flat earth and topography removed; nan where no burst has data |
| geometry | load-isce2-geometry | `lat.zarr`, `lon.zarr` float64 (degrees), `hgt.zarr` float32 (m above the ellipsoid), `theta.zarr`, `phi.zarr` float32 (elevation and orientation angle of the look vector, rad), `range.zarr` float32 (slant range, m), (nlines, width) |
| bperp | load-isce2-bperp | `bperp.zarr` (nlines, width, nimages) float32, m: perpendicular baseline of every image at every pixel, from the orbits |
| web_mercator | transform | `e.zarr`, `n.zarr` web mercator coordinates (EPSG:3857) |
| rslc_pyramid | ras-pyramid | `rslc_pyramid/` to check the interferograms |

## Expected results

The raw Sentinel-1 data of the sample scene, Campi Flegrei (92 dates, 2 bursts of IW1), were processed with topsStack of
ISCE2 2.6.5 (`-n 1 -b '40.78 40.88 14.04 14.22' -m 20200707 -C NESD -W slc`, the DEM of the GAMMA results; 171 GB) and
loaded with the `lonlat_bbox` of the file (2026-12-18, 15 s in all):

| result | value | sane range |
|---|---|---|
| `meta.toml` window | [819, 980, 12781, 4159] of images of 2850 x 22998 | a little larger than the area |
| `rslc.zarr` | complex64 (980, 4159, 92), chunks (1000, 1000, 1) | the number of dates in `merged/SLC` |
| `rslc_pyramid` amplitude | p01 4.7, p50 57, p99 410 | the digital numbers of the images, not calibrated as those of GAMMA; no later step depends on their scale |
| `rslc_pyramid` nan_fraction | 5e-6 | 0 unless the window reaches beyond the bursts |
| `meta.toml` azimuth_pixel_spacing | 13.947 m (GAMMA: 13.952 m) | Sentinel-1: 13.9 to 14.1 m |

The pipelines 02 to 10 ran on it without a change (only `shape=980,4159`) and gave the results of the GAMMA stack: at the
305 422 pixels that are refined points of both (352 197 with ISCE2, 336 830 with GAMMA) the velocities differ by
-0.04 mm per year in the median, with a spread of 0.12 mm per year (median absolute deviation, scaled); 1.1 % differ by
more than 1 mm per year, small groups of points with different unwrapping.

Two differences to the GAMMA results are expected:

- topsStack does not mask the water: the sea is noise, not nan. Few points pass the selections there; remove them with
  a polygon (`polygon-mask`) if they disturb.
- The coordinates are those of the orbits and the DEM, without the delay of the atmosphere: the measured range is about 3 m
  too long, so the points lie too far from the satellite, here 8 m on the ground (2 range pixels, to the west on this
  descending track, to the east on an ascending one). GAMMA removes this shift, which it finds between the image and an
  image simulated from the DEM. It matters when points are assigned to buildings or the points of an ascending and a
  descending track are combined. The displacements do not change: the heights taken from the shifted positions are wrong
  by the slope times the shift, a phase proportional to the perpendicular baseline, which the DEM error (04 and 08)
  takes up.

## Checks

- The log of the metadata step: the number of images, the reference date, the window.
- `raw/meta.toml`: `dates` lists all dates in order; `times` one time per date at about the same time of day;
  `perpendicular_baseline` within the orbit tube of the satellite (Sentinel-1: a few hundred m), 0 for the reference.
- `moraine quicklook raw/rslc_pyramid --show intf_seq --index I -o intf.png`: noisy phase with visible fringes or
  structure in coherent areas, as for [01](01_load.md).

## Problems

- "reading ISCE2 images needs rasterio": `pip install 'moraine[isce2]'`.
- "no images merged/SLC/YYYYMMDD": `stack_dir` is not the working directory of `stackSentinel.py`, or its last steps
  were not run.
- "the reference, must not be in secondarys": `secondarys/` was deleted or belongs to another run. It holds the orbits;
  only the files `IW?.xml` in it are needed.
- "the swaths of the reference give ...": `reference/` and the merged images belong to different runs.
- After dates were added to a stack (stack update), run the file with `--force`: the steps only see a change of
  `stack_dir` itself.
- Stacks of `stripmapStack` or `alosStack` are not supported.
