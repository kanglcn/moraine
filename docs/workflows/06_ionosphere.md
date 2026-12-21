# 06 Ionosphere (optional)

Pipeline: `examples/06_ionosphere.toml`. Tutorial: `nbs/Tutorials/CLI/CampiFlegrei/06_ionosphere.ipynb`.
Needs `04_refine` and the network.

```bash
moraine run examples/06_ionosphere.toml --workdir WORK
```

The ionosphere advances the phase of the radar signal: the line of sight looks shorter by 40.31 STEC / f^2 (STEC the
electrons per square meter along it, f the radar frequency), 13.8 mm per TEC unit (1e16 electrons per square meter)
at the wavelength of Sentinel-1, about 240 mm at L band. `download-ionex` downloads the final global ionosphere maps
of JPL (the vertical TEC, 2.5 by 5 degrees, every 2 hours) from JPL's server, without an account: one file of about
110 kB per day of the images, from 2008-11-19 on, about six weeks after the day. `pc-iono-tec` (decision 0057) takes
the vertical TEC of the maps where the look vector of every point crosses their layer at 450 km (for Sentinel-1
about 280 km from the point, towards the satellite) at the time of every image, times the slant factor of the line
there, and gives the line of sight displacement relative to the reference image in millimeters, positive towards the
satellite (more electrons). The maps resolve hundreds of kilometers: the correction removes ramps over a scene, from
the gradient of the TEC and from the incidence angle, which changes the slant path across the swath, not smaller
structures. With Sentinel-1 it works on descending tracks and on ascending tracks at mid-latitudes, not at low
latitudes at dusk (strong ionosphere), nor at L band (Wang et al., 2026, IEEE TGRS). `ratio` takes a part of the TEC
only, the part below the satellite (1, all of it, by default; see decision 0057).

## Steps

1. `download-ionex`: the maps of the days of the images into `WORK/ionex/` (`ionex_dir`). Files already there are kept:
   working directories of a scene can share one directory, and on a node without the network the files
   (`JPLGddd0.yyI.gz`) can be copied there.
2. `pc-iono-tec`: `WORK/disp/pc_iono.zarr` (n_points, nimages) float32, in millimeters. Its log gives the vertical TEC at
   the scene (median, lowest and highest image) and the standard deviation of the ionosphere over the points in every
   image.

To subtract it, add it to the `correct` step of a copy of `examples/07_displacement.toml`:

```toml
operation = "disp - tropo - iono"
[step.kw]
disp = "disp/pc_disp_unref.zarr"
tropo = "disp/pc_tropo.zarr"
iono = "disp/pc_iono.zarr"
```

On the sample data (336 830 points, 17 by 14 km, 92 images at 05:12 UTC, relative to 2019-01-02; run time 7.0 s for the
download, 5.1 s for the ionosphere): the vertical TEC at the scene is 5.7 to 14.8 TEC units (median 9.1); the mean of the
ionosphere over the points is between -5.7 and +142 mm, removed by the spatial reference; the spread over the points
(p99 - p1) is 0.50 mm in the median image and 1.41 mm at most, as large as the error of the gradients of the maps
over 17 km: a scene this small gains nothing. Over an area of a Sentinel-1 frame (3 by 2 degrees, incidence 30 to 46
degrees, the same times) the spread is 12 mm in the median image and 42 mm at most.

## Problems

- `download-ionex` fails with "is not on the server of JPL": the maps of the last weeks are not out yet; with "from
  2008-11-19 on": the images are older than the maps on JPL's server. `pc-iono-tec` fails with "no IONEX file": the
  `ionex` step did not finish.
