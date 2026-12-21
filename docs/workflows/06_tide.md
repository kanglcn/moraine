# 06 Solid earth tides (optional)

Pipeline: `examples/06_tide.toml`. Tutorial: `nbs/Tutorials/CLI/CampiFlegrei/06_tide.ipynb`. Needs `04_refine`.

```bash
moraine run examples/06_tide.toml --workdir WORK
```

The Sun and the Moon deform the solid Earth, up to about 30 cm up and a few cm horizontally, twice a day.
`pc-solid-tide` (decision 0056) computes this displacement at every point at the time of every image (IERS
Conventions 2010) and projects it on the look vector: the line of sight displacement relative to the reference image
in millimeters, positive towards the satellite. Between two images it is nearly the same at all the points of a scene,
which the spatial reference removes; what is left grows with the size of the scene, of the order of 0.05 mm per km.

The only step, `tide`, writes `WORK/disp/pc_tide.zarr` (n_points, nimages) float32, in millimeters. To subtract it, add
it to the `correct` step of a copy of `examples/07_displacement.toml`:

```toml
operation = "disp - tropo - tide"
[step.kw]
disp = "disp/pc_disp_unref.zarr"
tropo = "disp/pc_tropo.zarr"
tide = "disp/pc_tide.zarr"
```

The log of `tide` gives the standard deviation of the tides over the points in every image.

On the sample data (336 830 points, about 17 by 14 km, 92 images, relative to 2019-01-02; run time 2.0 s): the mean of
the tides over the points is between -73 and +201 mm, removed by the spatial reference; the spread over the points (p99
minus p1) is 0.6 mm in the median image and 2.3 mm at most (standard deviation 0.16 and 0.67 mm). It grows with the size of
the scene: about ten times larger over a whole Sentinel-1 frame.
