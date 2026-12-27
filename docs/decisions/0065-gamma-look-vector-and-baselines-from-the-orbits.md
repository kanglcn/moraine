# 0065 The look vector and the scene centre baselines of GAMMA stacks are computed from the orbits

## Status

Accepted

## Date

2026-12-26

## Context

Of the loaders of GAMMA results, `load-gamma-look-vector` ran GAMMA's `geocode` twice, to bring the look vector that
GAMMA's `look_vector` computes on the grid of the DEM (`lv_theta`, `lv_phi`) into radar geometry with the lookup table
(`lt_fine`), and `load-gamma-metadata` ran `base_calc` for the perpendicular baselines at the scene centre. Both have
what they need without GAMMA: the orbit of every image is in its par file (decisions 0044, 0062), the coordinates of
every pixel come from `load-gamma-lat-lon-hgt`, and `look_vector` and `bperp` of `moraine.api.utils_.orbit` compute the
two quantities from them for ISCE2 and GMTSAR (decisions 0061, 0063).

## Decision

- `load-gamma-look-vector` takes the par file of the reference image and the coordinate rasters, and computes the look
  vector of every pixel with `look_vector` from the orbit of the reference: the direction from the pixel to the
  satellite at its zero Doppler time. It no longer takes `lv_theta`, `lv_phi`, `lt_fine`, the DEM par file and a
  scratch directory. Chunks, GPU and workers as in `load-gamma-bperp`.
- `load-gamma-metadata` takes the coordinate rasters too. `perpendicular_baseline` is `bperp` of all images at the
  scene centre pixel: the pixel of the centre line with coordinates nearest to the centre sample, as for GMTSAR; there
  it is the value of `load-gamma-bperp`. The other keys are read from the par files as before.
- Both run after `load-gamma-lat-lon-hgt`, which is the only loader that still needs GAMMA (`mkgrid`, `pt2geo`). Of the
  geocoding files only `hgt` and `diff_par` are read.
- The tests compare the results with those of GAMMA (`geocode` of `lv_theta` / `lv_phi`, `base_calc`) when GAMMA is
  installed; they are skipped without it.

## Consequences

- The look vector is nan exactly where the coordinates are; that of `geocode` differed at 0.2 % of the pixels, at the
  edges of the lookup table. Elsewhere, on Campi Flegrei: elevation 0.0023 mrad apart in the median, 0.027 mrad at 99 %,
  0.10 mrad at most; orientation 0.0015, 0.0017 and 0.0094 mrad. On the ALOS-2 sample: elevation 0.12 mrad larger in
  the median (0.21 mrad at 99 %, 2.3 mrad at most), orientation 0.035, 0.040 and 0.39 mrad. The offset is that of the
  orbits: GAMMA's `lv_theta` / `lv_phi` of the sample are of the orbit of 20210802, the date of the geocoding, 97.6 m
  (B_perp) from that of the reference 20220620, 0.12 mrad at a range of 810 km. From the orbit of 20210802 the two
  differ by 0.0083 / 0.14 mrad (elevation, median / 99 %) and 0.0013 / 0.014 mrad (orientation); the rest is on steep
  slopes: 0.007 / 0.056 mrad (elevation) where neighbouring pixels differ by less than 2 m in height (half of the
  pixels), 0.12 / 0.96 mrad where they differ by more than 50 m (1.2 %), as `geocode` interpolates the angles between
  posts of the DEM of very different heights (0.7 mrad per km of height). The look vectors of the images of a stack
  differ by B_perp / R anyway (0.3 mrad on the sample); 0.12 mrad changes the mapping 1/sin(theta) of the troposphere
  by 1e-4 of the delay, almost the same over a scene.
- The height sensitivity of GAMMA's simulated phase (`phase_sim_orb`) is now given by `pc-sc-dem-error`'s factor
  1000 B_perp / (R cos(theta)) to 2.8e-4 at all sample pixels, which is the parallel baseline over the range (R is that
  of the reference); with the elevation of `geocode`, of the orbit of another date, it was 6e-5 in the median and
  1.3e-3 at most, its offset cancelling part of the range term.
- `perpendicular_baseline` of `meta.toml` changes by at most 5.6 mm on Campi Flegrei and 9.5 cm on the ALOS-2 sample
  (3 cm of `base_calc`'s model of the scene centre, 6 cm from the height of the centre pixel, 380 m), and equals
  `bperp.zarr` at the logged centre pixel; it is no longer an independent check of the baselines.
- Own pipeline files and scripts with the old arguments stop with an unknown argument; the `metadata` step needs the
  coordinate rasters.

## Do not

- Do not take the look vector of a pixel from another orbit than that of the reference image: the look vector of the
  co-registered stack is that of the geometry of the reference.
