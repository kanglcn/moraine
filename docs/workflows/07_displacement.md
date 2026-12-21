# 07 Displacement

Pipeline: `examples/07_displacement.toml`. Tutorial: `nbs/Tutorials/CLI/CampiFlegrei/07_displacement.ipynb`.
Needs `05_unwrap` and [`06_troposphere`](06_troposphere.md) (or [`06_gacos`](06_gacos.md)). The steps and conventions are
decision 0048.

```bash
moraine run examples/07_displacement.toml --workdir WORK --var "ref_area=(lon > ...) & (lat > ...)"
```

Set `[vars] ref_area` to a reference area of the data (an expression of `lon` and `lat` in the syntax of `math`, the
longitude and latitude of the points; see [The reference area](#the-reference-area)); the default is the one of the
sample data set (a box east of the caldera). The radar wavelength in meters (`wavelength`, 0.0554658 m for Sentinel-1) is
read from `raw/meta.toml` of `01_load`.

## Steps

1. `pc-disp`: line of sight displacement in millimeters from the unwrapped phase of every image (`unw/pc_ts.zarr`,
   relative to the first image), `1000 * wavelength / (4 pi)` per radian (4.41 mm for Sentinel-1), positive towards
   the satellite (a shorter range).
2. `math`: the corrections subtracted from the displacement, `disp - tropo`. Those of [06](06_troposphere.md) are all
   subtracted here, in one step: add the [tides](06_tide.md) or the [ionosphere](06_ionosphere.md) in a copy of the file,
   as its comments show. Without any correction, leave the step out and give `reference` the displacement of the first
   step (`pc = "disp/pc_disp_unref.zarr"`).
3. `math`: the reference points, a bool mask of the points inside `ref_area`. A polygon drawn on a map
   (`mc.view(..., polygons='reference.geojson')`, or written with `moraine.write_polygons`) works too:

   ```toml
   [[step]]
   name = "ref_mask"
   run = "polygon-mask"
   polygons = "reference.geojson"
   x = "pc/pc_lon.zarr"
   y = "pc/pc_lat.zarr"
   mask = "disp/pc_ref_mask.zarr"
   ```

4. `pc-reference`: from every image the median of the reference points is subtracted, so that it is 0 in every
   image; `method = "mean"` takes their mean, `ref_point` (instead of `ref_mask`) one point, e.g. the point of a
   double click on a map. The median is not moved by a few reference points with unwrapping errors.
5. `pc-pyramid` of the displacement on the map.

Outputs in `WORK/disp/`:

- `pc_disp_unref.zarr` (n_points, nimages) float32: the line of sight displacement in millimeters relative to the
  first image, positive towards the satellite.
- `pc_disp_cor.zarr` (n_points, nimages) float32: `pc_disp_unref.zarr` minus the corrections.
- `pc_ref_mask.zarr` (n_points,) bool: the reference points.
- `ref_value.zarr` (nimages,) float32: the value subtracted from every image, in millimeters.
- `pc_disp.zarr` (n_points, nimages) float32: the line of sight displacement in millimeters relative to the first
  image and to the reference area, after the corrections, positive towards the satellite. It is along the line of
  sight, not vertical: a vertical motion u gives about u cos(incidence) (incidence about 35 degrees on the sample data),
  plus a share of the horizontal motion.

## The reference area

The displacements are relative to the reference area, so its own motion is in every point. Take an area that is
stable (outside the deforming area), coherent (many refined points), not affected by strong local atmosphere, close
to the area of interest and at a similar height (MintPy's guidelines), and inside one region of the closure
correction (`unw/pc_region.zarr`): points of other regions can be off by whole cycles in some images, which the
loops do not detect. Check the regions of the reference points in python:

```python
import numpy as np, zarr
region = zarr.open('unw/pc_region.zarr', mode='r')[:]
ref = zarr.open('disp/pc_ref_mask.zarr', mode='r')[:]
np.unique(region[ref], return_counts=True)
```

The sample scene is small: every part of it is within about 10 km of Pozzuoli, so no area is far from the uplift.
The default box east of the caldera (Naples, 8-13 km from Pozzuoli) has 11 829 points, 99.7 % of them in the
region of Pozzuoli, and is flat inside (its points 9-10, 10-11 and 11-13 km from Pozzuoli differ by less than
1 mm in the last image). Areas in the north-west and the north of the scene move by 12-15 mm less than it over the
three years, and only 49 % (north-west) and 76 % (north) of their points are in that region; with them as reference
all displacements shift by that much. Which area is stable is not known from the data alone (GNSS stations would
tell).

## The troposphere from the displacement (optional)

ERA5 is a model; the stratification of the lower troposphere at the time of an image is in the displacement itself.
`pc-tropo-powerlaw` (decision 0053) fits it in every image: a constant and K (h0 - h)^alpha, a power law of the
height above the geoid (Bekaert et al., 2015; defaults alpha 1.6, h0 10 km; `alpha = 1` for a linear function of the
height), on the points of a mask, with one K per image for the whole scene. Deformation that varies with the height
among these points is taken for troposphere: the mask must hold points without such deformation, over the range of
heights and as much of the scene as possible. To use it, add these steps after `correct` in a copy of the file and give
`reference` the new displacement (`pc = "disp/pc_disp_cor2.zarr"`):

```toml
[[step]]
name = "stable_mask"              # points without deformation that varies with the height: 8 km from Rione Terra
run = "math"
output = "disp/pc_stable_mask.zarr"
operation = "((lon - 14.1203) * 84.3) ** 2 + ((lat - 40.8197) * 110.5) ** 2 > 64"
[step.kw]
lon = "pc/pc_lon.zarr"
lat = "pc/pc_lat.zarr"

[[step]]
name = "tropo_powerlaw"           # the stratified troposphere left after ERA5, fitted on the stable points
run = "pc-tropo-powerlaw"
disp = "disp/pc_disp_cor.zarr"
hgt = "pc/pc_hgt.zarr"
mask = "disp/pc_stable_mask.zarr"
geoid = 46.0                      # m, as in 06_troposphere.toml
out = "disp/pc_tropo_powerlaw.zarr"
k = "disp/powerlaw_k.zarr"

[[step]]
name = "correct_powerlaw"
run = "math"
output = "disp/pc_disp_cor2.zarr"
operation = "disp - tropo"
[step.kw]
disp = "disp/pc_disp_cor.zarr"
tropo = "disp/pc_tropo_powerlaw.zarr"
```

Instead of ERA5, leave `correct` out, give `disp = "disp/pc_disp_unref.zarr"` and subtract from it. A polygon drawn on
a map (`polygon-mask`) works as the mask too. The log of `tropo_powerlaw` gives the points of the fit and the slope of the
troposphere with height in every image.

On the sample data (2026-11-16; the mask of the points 8 km or more from Rione Terra, 66 265 points from 2 to 388 m),
with the 12 day differences of the displacement (mostly atmosphere) and the spatially correlated DEM error estimated
from the odd and from the even dates:

| correction | 12 day differences: std over the points (median of the pairs) | in / out of the mask | slope with height, RMS | pairs improved | Pozzuoli, last image | DEM error halves, 1 km correlation |
|---|---|---|---|---|---|---|
| none | 4.49 mm | 4.32 / 4.39 mm | 2.64 mm per 100 m | | 250.0 mm | 0.27 |
| ERA5 | 4.40 mm | 3.95 / 4.31 mm | 2.04 mm per 100 m | 60 % | 253.1 mm | 0.42 |
| power law (linear the same) | 4.17 mm | 3.31 / 4.19 mm | 0.93 mm per 100 m | 80 % | 260.6 mm | 0.28 |
| ERA5, then power law | 4.29 mm | 3.44 / 4.19 mm | 1.07 mm per 100 m | 65 % | 260.4 mm | 0.42 |
| power law without a mask | 4.09 mm | 3.47 / 4.10 mm | 0.00 mm per 100 m | 100 % | 245.4 mm | 0.30 |

- Fitted to the displacement, the stratification goes much further than with ERA5, also outside the mask: the slope
  of the troposphere with height relative to 2019-01-02 is 5.1 mm per 100 m in the median image (2.2 mm per 100 m are
  left after ERA5), while ERA5 gives 1.6.
- ERA5 removes what one K for the whole scene cannot, the horizontal part: only with ERA5 do the two halves of the DEM
  error agree better. ERA5 followed by the power law keeps both.
- With 400 m of relief the power law is a straight line: linear and power law give the same.
- The mask decides: with the points 6 km or more from Rione Terra (183 851) 89 % of the pairs improve, the slope RMS is
  0.56 mm per 100 m; with those 10 km or more (11 495 points, the east only) 64 % and 2.16 mm per 100 m.
- The mask of the table is not free of deformation: the slope left after ERA5 grows by 1.4 mm per 100 m every year
  (standard error 0.2), which a troposphere does not do. The low points in the west of the mask (median height 83 m) move
  by -3.8 mm per year, the high ones in the east (261 m) by +1.1, and the power law takes this difference for
  troposphere. Plot K against the dates (`powerlaw_k.zarr`) and look for a trend before using the result: it goes into
  the velocity.
- Without a mask the uplift of Pozzuoli, larger at the low coast, is taken for troposphere: the slope in the median
  image drops to 0.3 mm per 100 m, and the displacement of Pozzuoli moves the other way. The last image of Pozzuoli
  differs by 10 mm between the corrections with a mask and without a correction: an uncertainty of the troposphere
  that a GNSS station would settle.

## Expected results (sample data, Campi Flegrei, 336 830 points, 92 images)

| result | sample value | sane range |
|---|---|---|
| log of `ref_mask` | 11 829 reference points | thousands of points |
| log of `reference` | reference values min -48.1, median 71.2, max 226.7 (mm) | the level of every image, including the change of the delay over the whole scene |
| `disp/pc_disp_pyramid` | p01 -26.5, p50 2.2, p99 187.3, min -112, max 370 (mm); warning "constant values: image 0" | image 0 is 0 everywhere; the uplift of Pozzuoli positive, about 0 in the reference area |
| Pozzuoli (the 662 points within 500 m of Rione Terra, 40.8197 N 14.1203 E), median | 0, 28, 75, 92, 142, 207, 253 mm on 2019-01-02, 2019-07-01, 2019-12-28, 2020-06-25, 2020-12-22, 2021-06-20, 2021-12-29 | growing, towards the satellite |
| reference points in the last image | median 0, median absolute deviation 3.0 mm, 90 % within 8.3 mm | a few mm |

Run time: `pc-disp` 0.9 s, `math` 5.2 and 0.1 s, `pc-reference` 1.1 s, the pyramid 6.4 s. Large data (10 million points,
92 images, 4 threads): `pc-reference` 10.3 s and 0.9 GB, `pc-disp` 15.5 s and 0.97 GB.

![Displacement of the last image](../assets/campi/06_disp_91.webp)

*Line of sight displacement on 2021-12-29 relative to 2019-01-02 and to the box east of the caldera,
`disp/pc_disp_pyramid --index 91`: the uplift of Pozzuoli, up to 360 mm towards the satellite about 1 km east of
Rione Terra; the colours span the 1 % - 99 % range of all images, so the centre is saturated.*

## Checks

- `moraine info disp/pc_disp_pyramid`: only the warning for image 0; values within a few hundred millimeters.
- `moraine quicklook disp/pc_disp_pyramid --index I -o disp.png`: about 0 in the reference area, smooth; the
  sign of a known motion right (uplift: positive).
- `moraine view disp/pc_disp_pyramid --dates raw/meta.toml -o view.ipynb`: click points for their displacement
  time series.

## Problems

- `pc-reference` fails with "no value (all nan)": the reference points have no data in an image; take another
  area.
- `pc-disp` fails with "between 0 and 1": the wavelength is not in meters (e.g. 5.55 in centimeters).
- Jumps of about 27.7 mm (half a wavelength for Sentinel-1) between areas or dates are whole cycles of unwrapping
  errors: check the regions and the change fraction of `05_unwrap`.
