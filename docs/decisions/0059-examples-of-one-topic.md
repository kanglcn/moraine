# 0059 The example of the products is split: one topic per file, every correction a file of its own

## Status

Accepted

## Date

2026-12-18

## Context

Example 06 (`06_products.toml`) had grown to 18 steps and its guide to 602 lines, with three kinds of choices of the user in
one file (the corrections, the reference area, the dates left out of the velocity) and eight pyramids. The optional
corrections (decisions 0053, 0056, 0057, 0058) were snippets of the guide to copy, each with a `math` step that subtracted
it from the result of the one before: no test read them, and every one added an array of the size of the displacement.

The corrections from models or external data need the coordinates, the look vector and the time of the images, not the
displacement: they do not depend on each other or on the unwrapping.

## Decision

- One topic per example file, in the order of decision 0048: `06_troposphere` (ERA5), `07_displacement` (`pc-disp`, the
  corrections, the spatial reference), `08_dem_error`, `09_velocity`, `10_export`. Each has its guide
  `docs/workflows/<name>.md`.
- Every optional correction from a model is a file of its own with the number of its stage: `06_gacos` (the same output
  as `06_troposphere`, run instead of it), `06_tide`, `06_ionosphere`. A file writes the displacement its source causes
  and subtracts nothing.
- `07_displacement` subtracts all corrections in one `math` step, `correct` (`disp - tropo` by default; the tides and the
  ionosphere are added in a copy). The power law of the height (decision 0053) is fitted to the corrected displacement and
  stays an optional snippet of the guide of 07.
- The DEM error stays after the corrections and the reference (decision 0048). The atmosphere and the baselines both
  vary from date to date like noise, so a part of the atmosphere is fitted as DEM error; estimated first, it would also
  be subtracted twice from the displacement, once as DEM error and once with the correction.
- A file draws a pyramid of what its guide looks at: the troposphere, the displacement, the whole DEM error, the velocity
  and the residual RMS. Not drawn any more: the spatially correlated DEM error (part of the whole one), the displacement
  without the DEM error (a few millimeters from the displacement with Sentinel-1) and the standard deviation of the
  velocity (the residual RMS times one factor for the points with a value at every date).

## Consequences

- The Campi Flegrei notebooks (`nbs/Tutorials/CLI/CampiFlegrei/`) are split the same way (2026-12-21): `06_troposphere`,
  `06_tide`, `06_ionosphere` and `07_displacement` to `10_export` instead of `06_products`; the power law is the optional
  end of `07_displacement`.
- Campi Flegrei (336 830 points, 92 images): the 13 arrays and the GeoPackage of the files 06 to 10 are identical to those
  of the old file; the tides and the ionosphere run, alone and subtracted in `correct`, and so does the power law.
  `06_gacos` was not run there: its maps have to be requested.
- The order of the DEM error on Campi Flegrei: estimated before the troposphere correction (after a reference) it differs
  by -3.3, 1.6 and 7.0 m (percentiles 1, 50, 99; the DEM error itself -6.8, 6.2 and 17.8 m), and the displacement by
  0.30 mm (standard deviation, 2.0 mm at most); before the reference too by -19.0, -14.4 and -8.8 m. 1 mm of white noise in
  the time series puts 1.2 m into it. The troposphere varies by only 2 mm over this scene of 17 km.
- A new reference area runs 07 to 10 again, other dates left out of the velocity 09 and 10.
- The state of a pipeline belongs to its file name: in a working directory of the old file the new files run all their
  steps once; the files of ERA5 are kept.

## Do not

- Do not add a step of another topic to an example file; make a file with a guide.
- Do not put the DEM error before the corrections.
