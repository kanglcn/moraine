# 01 Load GMTSAR stacks (instead of GAMMA)

Pipeline: `examples/01_load_gmtsar.toml`, run instead of `examples/01_load.toml` for Sentinel-1 stacks aligned with
[GMTSAR](https://github.com/gmtsar/gmtsar) (decision 0063). It writes the same files as [01](01_load.md), so 02 to 10 run
without a change. GMTSAR itself is not needed.

```bash
moraine run examples/01_load_gmtsar.toml --workdir WORK --var swath_dir=/path/to/F1 \
    --var lonlat_bbox=WEST,SOUTH,EAST,NORTH
moraine info WORK/raw/rslc.zarr     # its first two dimensions are the `shape` of 02, 03 and 05
```

## Input

The directory of one subswath, `F1`, `F2` or `F3` (`swath_dir`), with the aligned images and the radar coordinates of the
DEM; interferograms are not needed. GMTSAR makes them with

```bash
cd F1/raw                                              # *.xml, *.tiff, *.EOF, dem.grd, data.in (first line: the reference)
preproc_batch_tops_esd.csh data.in dem.grd 2 1         # or preproc_batch_tops.csh data.in dem.grd 2
cd ../topo                                             # dem.grd
cp ../raw/S1_YYYYMMDD_ALL_F1.PRM master.PRM            # the reference
ln -s ../raw/S1_YYYYMMDD_ALL_F1.LED .
gmt grd2xyz --FORMAT_FLOAT_OUT=%lf dem.grd -s | SAT_llt2rat master.PRM 1 -bod > trans.dat
```

The last step is the first part of `dem2topo_ra.csh`, which `intf_tops.csh` runs (`proc_stage = 1`): a directory with
interferograms has the file already. These parts of the directory are read:

```
F1/
├── raw/S1_YYYYMMDD_ALL_F1.{PRM,LED,SLC}       aligned images with their parameters and orbits, one per date
└── topo/
    ├── master.PRM                             parameters of the reference image
    └── trans.dat                              range, azimuth, height, longitude, latitude of the posts of the DEM
```

Images named `S1_YYYYMMDD_HHMMSS_F1` (`p2p_processing.csh`) are read too. The heights of `dem.grd` must be above the WGS84
ellipsoid, as GMTSAR asks, and the DEM must reach beyond the area to load: pixels that it does not cover are nan.

The images have the size of the subswath, so give the area to process as `lonlat_bbox`, [west, south, east, north] in
degrees. The metadata step finds the part of the images with this area, `window`, and the other steps load only this
part. Without `lonlat_bbox` (remove it from the step in a copy of the file) everything is loaded.

### An area in two or three subswaths

Give the directories of the neighbouring subswaths, with commas between them (a list in a pipeline file:
`swath_dir = ["/path/to/F1", "/path/to/F2"]`):

```bash
moraine run examples/01_load_gmtsar.toml --workdir WORK --var swath_dir=/path/to/F1,/path/to/F2 --var lonlat_bbox=...
```

They are joined to one stack (decision 0064). They must have the same dates and be aligned to the same reference date, each in
its own directory as above. Every pixel has the values of one subswath in all images; two subswaths meet in the centre of
their overlap. The subswaths start and end at different lines, so without `lonlat_bbox` some corners are nan.

## Steps and outputs (WORK/raw/)

| step | command | output |
|---|---|---|
| metadata | load-gmtsar-metadata | `meta.toml`: the keys of [01](01_load.md), and `window`, [first line, number of lines, first sample, number of samples] of the part to load. `times` are those at which the satellite saw the scene centre; `lonlat_bbox` is the extent of the pixels of the window |
| geometry | load-gmtsar-geometry | `lat.zarr`, `lon.zarr` float64 (degrees), `hgt.zarr` float32 (m above the ellipsoid), `theta.zarr`, `phi.zarr` float32 (elevation and orientation angle of the look vector, rad), `range.zarr` float32 (slant range, m), (nlines, width) |
| rslc | load-gmtsar-rslc | `rslc.zarr` (nlines, width, nimages) complex64, flat earth and topography removed; nan where the images have no data or the DEM has no height |
| bperp | load-gmtsar-bperp | `bperp.zarr` (nlines, width, nimages) float32, m: perpendicular baseline of every image at every pixel, from the orbits |
| web_mercator | transform | `e.zarr`, `n.zarr` web mercator coordinates (EPSG:3857) |
| rslc_pyramid | ras-pyramid | `rslc_pyramid/` to check the interferograms |

The rslc step can run on a GPU (`cuda = true`), which is not faster: most of its time is reading and writing.

## Expected results

The raw Sentinel-1 data of the sample scene, Campi Flegrei (92 dates, 2 bursts of IW1), were processed with
`preproc_batch_tops_esd.csh` as above (13 minutes with 24 dates at a time, 69 GB) and loaded with the `lonlat_bbox` of the
file (2026-12-19, 23 s in all):

| result | value | sane range |
|---|---|---|
| `meta.toml` window | [797, 980, 12781, 4159] | a little larger than the area |
| `rslc.zarr` | complex64 (980, 4159, 92), chunks (1000, 1000, 1) | the number of dates in `raw` |
| `rslc_pyramid` amplitude | p01 11, p50 141, p99 1027 | the numbers of the files of GMTSAR, not calibrated as those of GAMMA; no later step depends on their scale |
| `rslc_pyramid` nan_fraction | 0 | 0 unless the window reaches beyond the bursts or the DEM |
| samples that are 0 | 0.009 % | below 0.1 %: GMTSAR rounds to integers, dark samples become 0. They have no phase: the filters take them as noise, and a PS candidate with one is dropped in [04](04_refine.md) (9 points here) |

The pipelines 02 to 09 ran on it without a change (only `shape=980,4159`) and gave the results of the GAMMA stack: at the
287 759 pixels that are refined points of both (370 074 with GMTSAR, 336 830 with GAMMA) the velocities differ by
-0.03 mm per year in the median, with a spread of 0.11 mm per year (median absolute deviation, scaled); 0.9 % differ by
more than 1 mm per year, small groups of points with different unwrapping.

Two differences to the GAMMA results are expected, as for [ISCE2](01_load_isce2.md):

- GMTSAR does not mask the water: the sea is noise, not nan. Few points pass the selections there; remove them with a
  polygon (`polygon-mask`) if they disturb.
- The coordinates are those of the orbits and the DEM, without the delay of the atmosphere: the points lie too far from the
  satellite, here 8 m on the ground. It matters when points are assigned to buildings or the points of an ascending and a
  descending track are combined, not for the displacements.

Three subswaths in one stack, Ridgecrest (F1, F2 and F3, 2 dates, 13069 by 68232 pixels, 2026-12-20): at most 0.9 GB of
memory with 4 threads, 5.6 minutes for metadata, geometry, images and baselines; the phase steps by 0.003 and 0.002 rad at
the seams.

## Checks

- The log of the metadata step: the number of images, the reference date, the spacing of the DEM, the window.
- `raw/meta.toml`: `dates` lists all dates in order; `times` one time per date at about the same time of day;
  `perpendicular_baseline` within the orbit tube of the satellite (Sentinel-1: a few hundred m), 0 for the reference.
- With several subswaths, the log of the rslc step: the lines and samples of every subswath, and the step of the phase between
  neighbours for every date, about 0. Above 0.1 rad (0.44 mm) there is a warning with the dates: the displacements of the
  two subswaths are apart by this much on these dates, which is not corrected. A large error (the number after `+-`) means
  that the area around the seam has no coherence.
- `moraine quicklook raw/rslc_pyramid --show intf_seq --index I -o intf.png`: noisy phase with visible fringes or
  structure in coherent areas, as for [01](01_load.md).

## Problems

- "has no topo/master.PRM": `swath_dir` is not the directory of a subswath, such as `F1`, or the step in `topo` was not run.
- "has not 5 float64 values per post": `trans.dat` is not complete, `SAT_llt2rat` is still running or was stopped; or it
  was written without `-bod`.
- "for a part of the images (region_cut of GMTSAR)": make `topo/trans.dat` again from the uncut `master.PRM` with the
  commands above.
- "it is not aligned to it": an image in `raw` has not the size of the reference; align it again or move it away.
- "no pixel of the images is in the lonlat_bbox": the area is in another subswath, or the DEM does not cover it.
- "are not neighbouring subswaths": F1 and F3 need F2 between them; or the directories are of different scenes.
- "have other dates", "is aligned to": process the subswaths with the same list of dates and the same reference.
- "only Sentinel-1 (10) is supported": the images of other satellites follow other conventions in GMTSAR.
- After dates were added to `raw`, run the file with `--force`: the steps only see a change of `swath_dir` itself.
