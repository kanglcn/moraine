# 08 DEM error

Pipeline: `examples/08_dem_error.toml`. Tutorial: `nbs/Tutorials/CLI/CampiFlegrei/08_dem_error.ipynb`.
Needs [`07_displacement`](07_displacement.md). Decision 0048.

```bash
moraine run examples/08_dem_error.toml --workdir WORK
```

There is nothing to set: the dates of the images (`dates`) are read from `raw/meta.toml` of `01_load`.

## Steps

1. `pc-sc-dem-error`: the spatially correlated DEM error of every point, from the perpendicular baselines of the
   point (`pc/pc_bperp.zarr` of `04_refine`), and the displacement without it.
2. `math`: the DEM error relative to the neighbourhood of `04_refine` plus the spatially correlated one: the whole DEM
   error, the height of the scatterer above the DEM of the processing.
3. `pc-pyramid` of the whole DEM error on the map.

Outputs in `WORK/disp/`:

- `pc_sc_dem_error.zarr` (n_points,) float32: the spatially correlated DEM error in meters, positive above the DEM,
  relative to the reference area.
- `pc_dem_error.zarr` (n_points,) float32: the whole DEM error in meters, `pc/pc_su_dem_error.zarr` of `04_refine`
  plus `pc_sc_dem_error.zarr`.
- `pc_disp_demcor.zarr` (n_points, nimages) float32: `pc_disp.zarr` without the spatially correlated DEM error term,
  in millimeters (the part relative to the neighbourhood was removed before the unwrapping): the displacement
  without the DEM error.

## The two parts

A scatterer dh meters above the DEM of the processing (a roof on a terrain model, a wall above the ground) shifts the
displacement of image k by c_k dh, c_k = 1000 B_perp,k / (R cos(theta)) mm per meter (B_perp,k the perpendicular
baseline of the point, R its slant range, theta the elevation of its look vector): on the sample data about
0.2 mm per meter for 100 m of baseline. The DEM error is estimated in two parts (decision 0048). The part relative to
the neighbourhood in the filtered interferograms (a roof above the ground around it, `pc/pc_su_dem_error.zarr`)
was fitted in the temporal coherence of `04_refine` and removed from the phase before the unwrapping.
`pc-sc-dem-error` fits the rest, the spatially correlated part, from the differences of the displacement between
neighbouring dates, with a constant velocity besides: a deformation that changes slowly from one date to the next,
as the accelerating uplift of Pozzuoli, does not get into it (its smooth part, polynomials of degree 2 to 5, less
than 0.3 m). The dates come from `raw/meta.toml`; they must be those of the images, in order. The `math` step adds
the two parts; they agree with the DEM error estimated in one part from the displacement (correlation 0.998).

The part relative to the neighbourhood is about 0 on average everywhere (median 0.0 m, 1.0 m median absolute
deviation) and is the one to trust for single buildings; it is about 15 % smaller than the local DEM error where
many points lie on one building, and the rest is in the spatially correlated part. The spatially correlated part
is relative to the reference area (the reference subtracted the displacement of its points, their DEM error
included): 0.25 m there. Estimated from the odd and from the even dates of the sample data separately, its 1 km
means agree poorly: atmosphere that correlates by chance with the baselines of the images gives patterns of several
meters over kilometers (without the troposphere correction 0 m east, at the reference, to 11 m west and 16 m at
Pozzuoli). The correlation of the two halves is 0.42 with the troposphere from ERA5, 0.27 without it: the
turbulent atmosphere, which ERA5 does not resolve, is left in the DEM error. With the small baselines of Sentinel-1 the
correction of the DEM error changes the displacements by a few millimeters.

## After the corrections, not before

The baselines of the images vary like noise from date to date, and so does the atmosphere: part of the atmosphere looks
like a DEM error. On the sample data 1 mm of atmosphere that varies from image to image puts about 1.2 m into the DEM
error. Run this file after the corrections of 06 and the reference of 07: what the corrections removed cannot go into the
DEM error, and an atmosphere taken as DEM error first would be subtracted a second time with the corrections. Estimated
before the troposphere correction, the DEM error of the sample data differs by -3.3 to 7.0 m (1 % - 99 %) and the
displacement by up to 2 mm, for a troposphere that varies by only 2 mm over the 17 km of the scene; over a whole frame it
varies by centimeters (decision 0059).

## Expected results (sample data, Campi Flegrei, 336 830 points, 92 images)

| result | sample value | sane range |
|---|---|---|
| log of `sc_dem_error` | 92 images from 20190102 to 20211229 (1092 days); dh of 336 830 points (0 nan): percentiles 1, 50, 99 -6.80, 6.19, 17.79 m | all dates; no nan; meters to tens of meters |
| spatially correlated DEM error of the reference points | median 0.25 m, median absolute deviation 2.7 m | about 0 |
| `disp/pc_dem_error_pyramid` (the whole DEM error) | p01 -10.3, p50 6.2, p99 21.2, min -65, max 82 (m) | buildings and the large scale atmosphere |
| Pozzuoli without the DEM error | 0, 26, 73, 93, 143, 208, 255 mm: the median changes by at most 3.3 mm | a few mm |

Run time: `pc-sc-dem-error` 1.3 s, `math` 0.1 s, the pyramid 1.6 s. Large data (10 million points, 92 images, 4 threads):
`pc-sc-dem-error` 27 s and 3.4 GB (16 threads: 28 s, 9.4 GB; the reading and writing of the chunks limit it).

![DEM error](../assets/campi/08_dem_error.webp)

*The whole DEM error relative to the box east of the caldera, `disp/pc_dem_error_pyramid`: low in the east, rising to
10 - 20 m towards Pozzuoli and the west. These kilometer scale patterns are in the spatially correlated part and do not
repeat between the odd and the even dates (atmosphere through the baselines); the single buildings are in the part
relative to the neighbourhood of `04_refine`.*

## Checks

- `moraine quicklook disp/pc_dem_error_pyramid -o dh.png`: about 0 in the reference area on average; smooth patterns of
  several meters over kilometers are atmosphere; buildings stand out from their surroundings
  (`pc/pc_su_dem_error_pyramid` of `04_refine` shows them alone).

## Problems

- `pc-sc-dem-error` fails with "N dates for M images" or "must increase": the dates are not those of the images of
  the stack; with "bperp must have shape": `pc/pc_bperp.zarr` is not of these points (rerun `04_refine`);
  `pc/pc_bperp.zarr` missing: the working directory was made before the `bperp` step of `01_load`.
