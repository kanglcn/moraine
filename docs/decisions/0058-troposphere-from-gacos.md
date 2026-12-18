# 0058 Troposphere from the zenith delay maps of GACOS, without the nodes of the sea

## Status

Accepted

## Date

2026-11-18

## Context

Step 3 of decision 0048: corrections of every image from models or external data; the troposphere from ERA5 is
decision 0051. GACOS (Generic Atmospheric Correction Online Service for InSAR, Yu et al., 2017, 2018) gives zenith
total delay maps on a grid of 1/1200 degree (about 90 m): the iterative tropospheric decomposition (ITD) of the delays
of the high resolution ECMWF model (0.125 degrees, every 6 hours) and of GNSS where there is GNSS, the stratified part
at the heights of a DEM of 90 m (SRTM, ASTER). It has no programming interface: the form of http://www.gacos.net
takes a rectangle of longitude and latitude, the time of the day in UTC, at most 20 dates and an e-mail address, and
sends a link to the maps, binary grids or GeoTIFF files (2026-11-18).

A binary grid is YYYYMMDD.ztd, 4 byte floats, little endian, rows from the north, with a header YYYYMMDD.ztd.rsc
(WIDTH, FILE_LENGTH, X_FIRST, Y_FIRST, X_STEP, Y_STEP). GACOS's ReadMe and its MATLAB reader put the node of row r and
column c at X_FIRST + c X_STEP, Y_FIRST + r Y_STEP; in their example this puts the first and the last node at
multiples of 0.01 degree (-2.58 and 1.56 E, WIDTH = 4969 = 4.14 x 1200 + 1), as expected of nodes. MintPy (`tropo_gacos`) takes X_FIRST as the corner of the first pixel, half
a node (45 m) off. In the example 7 % of the nodes are 0, the sea (the North Sea, the Wash, the Thames estuary), the
land 2.50 to 2.74 m; MintPy uses the 0 as delays (bilinear in geographic coordinates, the nearest node and 0 outside
the map in radar coordinates). The GeoTIFF of GACOS's GeoTIFF example declares its tie point as the corner of the
first pixel (PixelIsArea), and the two examples do not cover the same area at the same time, so they do not tell
which registration the GeoTIFF files have.

## Decision

- `pc-tropo-gacos` (API `pc_tropo_gacos`, `read_gacos`, module `tropo`): the zenith total delay of the map of the date
  of every image at every point, interpolated bilinearly over the four nodes around it, divided by sin(theta) (theta
  the elevation angle of the look vector, as `pc-tropo-era5` and GACOS's own code); tropo_k = -1000 (SD_k - SD_ref)
  in millimeters, positive towards the satellite, the convention of `pc-tropo-era5`; the corrected displacement is
  `disp - tropo`.
- The binary grids only, read with the registration of GACOS (the node at X_FIRST + c X_STEP); GeoTIFF later.
- Nodes without a value (0, the sea, or not finite) are left out of the bilinear interpolation and the weights of the
  others scaled to a sum of 1; a point whose four nodes have none is nan in that image (and in all images if in the
  map of the reference image), and the log gives their number.
- The heights are those of the DEM of GACOS, not those of the points: the delay falls by about 0.36 mm per meter of
  height, but its change between two images by about 0.05 mm per meter (mostly the wet delay): 1 mm for a point 20 m
  above the DEM of GACOS (a roof).
- The maps of all dates must be of one grid (requested over the same area); the files are found by the `dates` of the
  images (YYYYMMDD); a missing file, another grid or points outside the maps are errors (ValueError). The time of the
  day is the one of the request: the user requests the time of the images.
- A task holds a block of points with all images and reads from every map only the window around its points (memory
  mapped), one map at a time.
- An alternative to ERA5, optional: not in example 06 (split by decision 0059); the guide shows the step that replaces the
  steps `era5` and `tropo`.

## Consequences

- Validation: linear maps interpolated exactly, nodes without value, sign, reference image, errors (tests); on the
  example of GACOS (England, 2016-01-25 and 2016-02-06, 4969 x 2137 nodes) the maps read equal the files where they
  are positive, and at 1 million random points with values at all four nodes the displacement equals scipy's bilinear
  interpolation to 7.6e-6 mm. 2 % of these points are next to the sea (one to three nodes with a value): taking the 0
  of the sea as delays, as MintPy, changes their displacement by 33 mm in the median and 155 mm at most, for a change
  of 77 mm between the two dates; 6 % have no node with a value (nan).
- 10 million points (spatially ordered blocks) and 92 images in 20 s with the default four threads, peak 0.94 GB; the
  92 dates were links to the two maps of the example, so the maps came from the page cache: 92 different maps add the
  time to read them.
- The maps are requested by the user, 20 dates at a time, and arrive by e-mail; the sample data (92 images) needs 5
  requests. Not yet compared with ERA5 on the sample data.

## Do not

- Do not use the 0 of the sea as delays.
- Do not interpolate between maps of different grids: request all dates over the same area.
