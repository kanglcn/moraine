# 09 Velocity

Pipeline: `examples/09_velocity.toml`. Tutorial: `nbs/Tutorials/CLI/CampiFlegrei/06_products.ipynb`.
Needs [`08_dem_error`](08_dem_error.md). Decision 0054.

```bash
moraine run examples/09_velocity.toml --workdir WORK
```

`[vars] exclude` lists the dates to leave out of the fit, none by default (see
[Leaving dates out](#leaving-dates-out)); the dates of the images (`dates`) are read from `raw/meta.toml` of `01_load`.

## Steps

1. `pc-velocity`: fits a straight line in time to the displacement of every point without the DEM error, by least
   squares with equal weights (decision 0054): the velocity in millimeters per year, positive towards the satellite and
   relative to the reference area. Its standard deviation comes from the residuals of the point and assumes
   uncorrelated noise. The residual RMS of a point (`pc_residual_rms.zarr`) is the deformation that a line does not
   describe plus the noise; the residual RMS of an image over the points (`image_rms.zarr`, listed from the largest in
   the log of the step) shows the dates that fit worse than the others.
2. `pc-pyramid` of the velocity and of the residual RMS of the points on the map. The standard deviation of the velocity
   is the residual RMS times one factor for all points with a value at every date, so its map looks the same.

Outputs in `WORK/disp/`:

- `pc_velocity.zarr` (n_points,) float32: the line of sight velocity in millimeters per year, positive towards the
  satellite, relative to the reference area.
- `pc_velocity_std.zarr` (n_points,) float32: its standard deviation in millimeters per year, from the residuals.
- `pc_residual_rms.zarr` (n_points,) float32: the root mean square of the residuals of every point over the fitted
  dates, in millimeters: how far the displacement is from a straight line.
- `image_rms.zarr` (nimages,) float32: the root mean square of the residuals of every image over the points, in
  millimeters, the excluded dates included.

## Leaving dates out

No date is left out automatically, and the displacements keep all dates. To leave dates out of the velocity, look at
them first, then give them as `exclude`; a rerun computes only the velocity and its pyramids again.
`moraine quicklook disp/pc_disp_pyramid --show intf_seq --index I --clim -30,30` shows image I minus image I + 1 (the
images counted from 0): minus the change from date I to the next one. A bad image stands out in the two pictures I - 1
and I, with opposite signs.

```bash
moraine run examples/09_velocity.toml --workdir WORK --var exclude=20210912,20210714
```

In a copy of the example, `periods = [1]` in the `velocity` step adds an annual cosine and sine to the line (`[1, 0.5]`
also a semiannual term) and `coef = "disp/pc_velocity_coef.zarr"` keeps the coefficients (the constant in mm, the
velocity, then the cosine and sine amplitudes in mm). Over a deforming area the residual RMS of the images holds the
deformation that a line does not describe; `mask` (a bool mask of the points, e.g. `disp/pc_stable_mask.zarr` of
[07](07_displacement.md#the-troposphere-from-the-displacement-optional)) takes the image RMS over other points only.

## Expected results (sample data, Campi Flegrei, 336 830 points, 92 images)

| result | sample value | sane range |
|---|---|---|
| log of `velocity` | 92 fitted, 0 excluded; velocity of 336 830 points (0 nan): percentiles 1, 50, 99 -7.45, 1.60, 95.51 mm per year; standard deviation (median) 0.69 mm per year; residual RMS of the images median 4.86 mm, largest 20210912 16.73 mm (3.4 x the median), 20210714 13.36 mm (2.7 x) | no nan; images of more than 3 times the median: look at them (see [Leaving dates out](#leaving-dates-out)) |
| `disp/pc_velocity_pyramid` | p01 -7.4, p50 1.6, p99 95.5, min -30, max 123 (mm per year) | the uplift of Pozzuoli positive, about 0 in the reference area |
| velocity of the reference points / of Pozzuoli | median 0.03 / 85.7 mm per year | about 0 / tens of mm per year |
| `disp/pc_residual_rms_pyramid` | p01 1.9, p50 5.7, p99 11.0, max 18 (mm) | a few mm; larger where the deformation is not a line (Pozzuoli 9.9 mm) |

On the sample data (2026-11-16):

- The velocity is 0.0 mm per year in the reference area (median; median absolute deviation 0.8 mm per year) and
  0.0 mm per year on the points 8 km or more from Rione Terra (2.4 mm per year), up to 123 mm per year about 1.2 km
  east of Rione Terra; the 662 points of Pozzuoli rise by 85.7 mm per year (median).
- The uplift accelerates: the residual of Pozzuoli is +13, -13 and +13 mm in the first, the middle and the last image
  (median), and its residual RMS is 9.9 mm, against 2.5 mm in the reference area.
- The standard deviation is 0.69 mm per year (median), 0.30 in the reference area. There the velocities from the odd
  and from the even dates differ by 0.56 mm per year (robust standard deviation), as their standard deviations
  predict (0.60). At Pozzuoli they differ by 0.36 mm per year where the standard deviations predict 2.4: the
  residual holds the acceleration, the same in both halves, and the standard deviation is too large there. The means
  of that difference over cells of 1 km vary by 0.62 mm per year, where noise uncorrelated between the points would
  give 0.03: the atmosphere left is correlated over kilometers, so the velocities of areas some kilometers apart are
  uncertain by about 0.3 mm per year, which the standard deviation of a point does not include.
- The residual RMS of the images is 4.9 mm (median); the largest are 2021-09-12 (16.7 mm, 3.4 times the median) and
  2021-07-14 (13.4 mm, 2.7 times), also over the points 8 km or more from Rione Terra (14.2 and 13.1 mm, 4.4 and 4.0
  times their median of 3.3 mm). Their residuals are planes of about 1.5 mm per km from east to west (25 mm across
  the scene) left after ERA5, with 3 - 4 mm around the plane and no jumps of 27.7 mm: atmosphere (or ionosphere) of
  the day, not unwrapping errors. Excluded, they change the velocities by 0.10 mm per year (median; 0.38 at the
  99th percentile), Pozzuoli by 0.3 mm per year.
- An annual term (`periods = [1]`) is 1.3 mm (median amplitude) on the points 8 km or more from Rione Terra, 0.7 mm
  in the reference area; it changes the velocities by 0.37 mm per year (median).

Run time: `pc-velocity` 0.8 s, the two pyramids 1.0 and 1.2 s. Large data (10 million points, 92 images, 4 threads):
`pc-velocity` 12.6 s and 2.5 GB (with an annual and a semiannual term, the coefficients and a mask: 14.6 s; 16 threads:
10.7 s, 8.0 GB).

![Velocity](../assets/campi/06_velocity.webp)

*Line of sight velocity from 2019-01-02 to 2021-12-29 relative to the box east of the caldera,
`disp/pc_velocity_pyramid --clim -10,100`: the bell of the uplift of Pozzuoli, above 100 mm per year at its centre,
about 1 km east of Rione Terra; about 0 in the east and in the west.*

## Checks

- `moraine quicklook disp/pc_velocity_pyramid -o v.png`: about 0 in the reference area, the known motion with its
  sign; the log of `velocity`: the images with a residual RMS of more than about 3 times the median.

## Problems

- `pc-velocity` fails with "not among the dates of the images": a date of `exclude` is not one of `dates` (YYYYMMDD);
  with "dates to fit ... at least": too many dates are excluded for the coefficients; with "cannot be told apart": a
  period of `periods` is not in years (e.g. 365 for one year) or two periods are the same.
