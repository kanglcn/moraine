# 06 Troposphere

Pipeline: `examples/06_troposphere.toml`. Tutorial: `nbs/Tutorials/CLI/CampiFlegrei/06_troposphere.ipynb`.
Needs `04_refine` and the network for ERA5. The displacement that the troposphere causes in every image, from ERA5
(decision 0051); [07](07_displacement.md) subtracts it. [GACOS](06_gacos.md) gives the same output instead; the
[solid earth tides](06_tide.md) and the [ionosphere](06_ionosphere.md) are further corrections, optional. None of these
files needs the unwrapped phase: they can run as soon as `04_refine` is done, in any order.

```bash
moraine run examples/06_troposphere.toml --workdir WORK
```

Set `[vars] geoid` to the height of the geoid above the WGS84 ellipsoid at the scene in meters, 0 if the heights of the
DEM are above the geoid (see [The heights](#the-heights)); 46 m for the sample data. The UTC times of the images
(`times`) and the longitude / latitude box of the DEM (`lonlat_bbox`) are read from `raw/meta.toml` of `01_load`.
`era5_dir` is the directory of the ERA5 files, `era5` in the working directory by default; working directories of the
same scene can share one, so that ERA5 is downloaded once.

## Steps

1. `download-era5`: the ERA5 pressure levels of the whole hours around the time of every image into `WORK/era5/`
   (`era5_dir`), one file per hour, from the NSF NCAR archive of ERA5 on AWS (no account) or, with
   `source = "cds"`, from the Copernicus Climate Data Store; files already there are kept, so a rerun continues an
   interrupted download.
2. `pc-tropo-era5`: the displacement the troposphere causes at every point in every image relative to the first
   image, from ERA5 at the height of the point.
3. `pc-pyramid` of the troposphere on the map.

Outputs:

- `WORK/era5/` (`era5_dir`): `era5_YYYYMMDD_HH.nc`, the geopotential, temperature and specific humidity of ERA5 on its
  37 pressure levels over the scene for the hour (UTC), two hours per image.
- `WORK/disp/pc_tropo.zarr` (n_points, nimages) float32: the line of sight displacement in millimeters that the
  troposphere causes, relative to the first image: minus the change of the tropospheric delay, positive where the delay
  is smaller than in the first image.

## What ERA5 corrects

The delay of the radar signal in the troposphere changes from image to image: by centimeters, partly with the
height of the ground (stratified: dry and moist air of different depth over the valleys and over the mountains),
partly in patterns of a few kilometers (turbulent). `pc-tropo-era5` takes the stratified part and the large scale
from ERA5, the hourly reanalysis of ECMWF on a 0.25 degree grid (about 25 km) with 37 pressure levels: the delay of
the air above every point in the two whole hours around the time of the image, interpolated to the time, divided by
the sine of the elevation of the look vector. ERA5 does not resolve the turbulent part; it stays in the displacement
(decision 0048, step 8, later).

`disp/pc_tropo.zarr` is mostly one value per image, the change of the delay of the whole troposphere above the
scene (in the sample data -72 mm in the median, down to -241 mm in summer, relative to 2019-01-02), which the
reference area removes with the unknown level of every image. What is left varies over the scene: on the sample data
1.9 mm (standard deviation over the points, median of the images), at most 7.9 mm (2020-08-12, see the figure),
with -1.6 to 6.2 mm per 100 m of height (5 % - 95 % of the images). On the 12 day differences of the displacement,
mostly atmosphere, the correction reduces the dependence on height (root mean square of the slopes 2.64 to 2.04 mm
per 100 m) but little else: the standard deviation over the points goes from 4.49 to 4.40 mm (median of the 91
pairs); it is smaller in 60 % of the pairs, and in the worst 10 % of the pairs the variance grows by more than half.
The points of the sample data cover 17 by 14 km, less than a cell of ERA5, with 450 m of relief, so the turbulent
atmosphere, which ERA5 does not resolve, dominates; scenes with more relief and larger extent gain more. The median
displacement of Pozzuoli changes by up to 17 mm.

## Downloading ERA5

`download-era5` takes ERA5 from one of two places (`source`):

- `ncar` (the default): the NSF NCAR archive of ERA5 on AWS (https://registry.opendata.aws/nsf-ncar-era5), without an
  account. It stores the fields of the whole earth by hour, so about 170 MB go over the network for every hour; on the
  sample data 31 GB for its 184 hours, in 10 to 15 minutes with the four worker processes of the command (36 to 54 MB
  per second; more workers, `n_workers`, help where the network is faster; a worker holds about 250 MB). It follows ERA5
  by about three months.
- `cds`: the Copernicus Climate Data Store, which sends the area only (52 kB per hour) but lets every hour wait in its
  queue: about a minute each, 55 minutes for the sample data. For a slow network, for the last months, or for the
  original source. It needs your own account, set up once:

  1. register at https://cds.climate.copernicus.eu;
  2. on the page of the dataset "ERA5 hourly data on pressure levels from 1940 to present", tab "Download", accept the
     licence (Terms of use) at the end;
  3. write the URL and the API key of your profile page into `~/.cdsapirc`, two lines (a key with a number and a colon
     in front, `12345:...`, and the URL `.../api/v2` are of the old Data Store and are refused):

     ```text
     url: https://cds.climate.copernicus.eu/api
     key: <your API key>
     ```

Both need the package h5py, the Climate Data Store also cdsapi: `pip install 'moraine[era5]'`. On a node without the
network, run the pipeline once where the network is, or copy the files into `WORK/era5/`: files that hold their hour
over the area are kept, and nothing is downloaded then.

The files of a scene are small (5.1 MB for the 184 hours of the sample data), while the NSF NCAR archive sends the
whole earth for every hour. To process a scene again in another working directory, give it the directory of the
files of the first one; the `era5` step then only checks them (less than a second on the sample data):

```bash
moraine run examples/06_troposphere.toml --workdir WORK2 --var era5_dir=/path/to/WORK/era5
```

Keep one directory per area: a file that does not hold its hour over the area of the scene is downloaded again and
replaced.

## The heights

The heights of the levels of ERA5 are above the geoid (mean sea level); `pc-tropo-era5` takes `hgt - geoid` as the
height of a point above the geoid. The heights of the DEM of the processing (`raw/hgt.zarr` of `01_load`, from GAMMA)
are above the WGS84 ellipsoid when the DEM was imported with the geoid (GAMMA `dem_import` with a geoid model), above
the geoid otherwise: the sea shows which, at about the height of the geoid (`moraine info raw/hgt.zarr`, the minimum
over the sea), or at 0. A wrong `geoid` shifts the delay of every point by about the same amount, which the reference
area removes; what is left grows with the relief: about 1.5 mm in an image for the 450 m of the sample data with a
geoid of 46 m left out, less than 1 mm between images, a few millimeters over 3 km of relief.

## Expected results (sample data, Campi Flegrei, 336 830 points, 92 images)

| result | sample value | sane range |
|---|---|---|
| log of `era5` | 92 images need 184 hours of ERA5, area (north, west, south, east) [41.25, 13.75, 40.5, 14.5] | two hours per image (one if an image is at a whole hour); the area around `lonlat_bbox` |
| log of `tropo` | ERA5 grid: 4 x 4 nodes, 37 levels; standard deviation of the troposphere over the points per image: median 1.9 mm, max 7.9 mm (image 49) | millimeters to a few centimeters; tens of centimeters: wrong heights or `geoid` |
| `disp/pc_tropo_pyramid` | p01 -221.7, p50 -72.4, p99 39.6, min -241, max 44 (mm); warning "constant values: image 0" | image 0 is 0; mostly one value per image (see [What ERA5 corrects](#what-era5-corrects)) |

Run time: `download-era5` from the NSF NCAR archive about 9.5 minutes for the 92 days (6.1 s per day with four worker
processes at about 55 MB per second; from the Climate Data Store, hour by hour, about 55 minutes); `pc-tropo-era5` 2.6
s, the pyramid 5.1 s.
Large data (10 million points, 92 images, 4 threads): `pc-tropo-era5` 28.8 s and 0.92 GB (184 hours of ERA5; 16 threads:
32.6 s, 2.35 GB).

![Troposphere of 2020-08-12](../assets/campi/06_tropo_49.webp)

*The displacement the troposphere causes on 2020-08-12 relative to 2019-01-02, `disp/pc_tropo_pyramid --index 49
--clim -185,-140`: -168 mm over the whole scene (more water vapour in August), 7.3 mm per 100 m less on the hills,
where there is less air above the points, and about 10 mm from west to east (height and a plane explain 99 % of
it).*

## Checks

- `moraine info disp/pc_tropo_pyramid`: only the warning for image 0; values within a few hundred millimeters.
- `moraine quicklook disp/pc_tropo_pyramid --index I -o tropo.png`: smooth, following the height of the ground.

## Problems

- `download-era5` fails with "is not in the NSF NCAR archive": the images are more recent than its copy of ERA5; set
  `source = "cds"` in the `era5` step. With `source = "cds"`: "no API key": `~/.cdsapirc` is missing; "API endpoint
  not found": `~/.cdsapirc` is of the old Data Store (see [Downloading ERA5](#downloading-era5)); an error about the
  licence: accept the licence of the dataset on its page. A connection error: the node has no network.
- `pc-tropo-era5` fails with "no ERA5 file": the `era5` step did not finish; with "outside the grid": the files are of
  another area (delete the files of `era5_dir`, or give another `era5_dir`, and run again).
- `pc-tropo-era5` fails with "geoid": the value is not in meters; with "elevation angle": `theta` is not the elevation
  of the look vector in radians.
