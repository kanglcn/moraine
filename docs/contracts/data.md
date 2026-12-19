# Contract: data conventions

Shapes, orders and meanings of the arrays moraine functions and commands exchange. Changing them needs a
decision record, since every stored result depends on them.

## Rasters

- Shape `(nlines, width[, n])`: azimuth (lines) first, range second, stacks last.
- rslc stack: `(nlines, width, nimages)` complex64, images in date order.
- nan marks missing data.

## Loaded data

What every loader writes to `WORK/raw/` (decision 0061); the later steps read nothing else of the SAR processor. (nlines,
width) is the radar grid of the reference image; stacks have the images in date order.

| file | shape, dtype | one element |
|---|---|---|
| `rslc.zarr` | (nlines, width, nimages) complex64 | coregistered SLC without the phase of the flat earth and the topography: the interferogram of two images has neither; nan where there is no data |
| `lat.zarr`, `lon.zarr` | (nlines, width) float64 | latitude and longitude, degrees (WGS84) |
| `hgt.zarr` | (nlines, width) float32 | height above the WGS84 ellipsoid, m |
| `theta.zarr`, `phi.zarr` | (nlines, width) float32 | elevation angle above the horizontal and orientation angle counterclockwise from east of the vector from the pixel to the satellite, rad |
| `range.zarr` | (nlines, width) float32 | slant range, m |
| `bperp.zarr` | (nlines, width, nimages) float32 | perpendicular baseline relative to the reference image, m, positive upwards; 0 for the reference image |
| `e.zarr`, `n.zarr` | (nlines, width) float64 | web mercator coordinates, m (`transform`) |

`meta.toml`: `dates` (nimages strings YYYYMMDD), `times` (nimages UTC date-times, when the satellite saw the centre of
the scene), `radar_wavelength`, `range_pixel_spacing` (slant range) and `azimuth_pixel_spacing` (on the ground) in m,
`lonlat_bbox` (degrees) and `merca_bbox` (web mercator, m) around the data, [west, south, east, north], and
`perpendicular_baseline` (nimages values in m at the scene centre, relative to the reference image). A loader may add
keys of its own.

## Chunks

Decision 0019.

- Stacks are chunked in space by blocks and along the image (or image pair) axis with one image per
  chunk: point clouds `(n_points, nimages)` as `(points_block, 1)`, rasters `(nlines, width, nimages)` as
  `(lines_block, width_block, 1)`; the same for interferograms, coherence and unwrapped phase
  `(n_points, n_pairs)`.
- Arrays without an image axis are chunked in space only: `(points_block,)`, `(points_block, 2)` for
  `gix`, `(lines_block, width_block)`.
- Window arrays (the p values and SHP flags of the SHP test, `(nlines, width, az_win, r_win)`, and their
  point cloud form `(n_points, az_win, r_win)`) are chunked in space only, with the whole window of a pixel
  in one chunk: `(lines_block, width_block, az_win, r_win)`, `(points_block, az_win, r_win)` (decision 0032).
- A step per image (or image pair) then reads and writes whole chunks, and a step per block of points or
  pixels reads one chunk of every image, without rechunking. Temporary zarrs between the steps of a
  command follow the same layout.
- Commands expect this layout and report other chunks instead of rechunking them.
- Arrays are written without zarr shards, one file per chunk (decision 0039).

## Point clouds

- Arrays of shape `(n_points, ...)`, the first axis indexes the points.
- `gix`: grid index `(n_points, 2)` int32, (azimuth, range) of each point in its raster.
- `hix`: hilbert index `(n_points,)` int64 of the grid index, computed with the raster shape.
- Point clouds are kept in hilbert order (`pc-sort`), so points close in the array are close on the
  ground. `pc-union`, `pc-intersect`, `pc-diff` and `pc-select-data` require sorted indices.
- Commands working per raster chunk (`ras2pc-ras-chunk`, `emperical-co-pc`,
  `emperical-co-emi-temp-coh-pc`) write a directory with one zarr per chunk (`0.zarr`, `1.zarr`, ...), in
  raster chunk order. `pc-concat` merges it back, sorted with the key of `ras2pc-ras-chunk` and, for
  hilbert order, the key of `pc-sort`.

## Interferometric data

- Image pairs `(n_pairs, 2)` int: (reference, secondary) image index; the interferogram is
  `ref * conj(sec)`. Image pair files have these two columns.
- Image pairs are sorted by reference and then secondary index without duplicates, and every reference index is
  smaller than its secondary index (decision 0047), as `moraine image-pairs` writes them. The commands, pipeline
  files, the viewer and `TempNet` reject other image pairs, naming the first wrong pair
  (`moraine.check_image_pairs`).
- Interferograms and phase histories are complex; the phase is `angle(...)`. Filtered interferograms and
  phase histories have unit amplitude.
- Coherence of point clouds is compressed: the upper triangle of the coherence matrix,
  `(n_points, n_pairs)` in the order of `numpy.triu_indices(nimages, 1)` unless image pairs are given;
  `moraine.uncompress_coh` restores full matrices.
- Unwrapped phase: float32 radians, `(n_points, n_pairs)`.
- Unwrapped phase of the images (phase time series): float32 radians, `(n_points, nimages)`, relative to a
  reference image whose column is 0; interferogram (a, b) is `ts[:, a] - ts[:, b]` (decision 0022).
- Displacements (decision 0048): line of sight, float32 millimeters, positive towards the satellite (a shorter
  range), same shape as the phase they come from; velocities in millimeters per year, `(n_points,)`, positive
  towards the satellite (`pc-velocity`, decision 0054).
- DEM errors (decision 0048): float32 meters, `(n_points,)`, the height of the scatterer minus the height used in
  the processing (positive above it): relative to the neighbourhood in the filtered interferograms
  (`pc-su-dem-error`, before the unwrapping), spatially correlated relative to the reference area of the
  displacements (`pc-sc-dem-error`), and their sum, the whole DEM error.

## Polygons

- GeoJSON files (decision 0017): a FeatureCollection of Polygon (or MultiPolygon) features; only the outer
  rings are used, several polygons are united.
- The top level member `moraine_coordinates` gives the vertex coordinates: `lonlat` (longitude, latitude
  in degrees, the GeoJSON default when the member is missing) or `radar_grid` (range, azimuth pixel
  coordinates, pixel (i, j) at range j, azimuth i).
- Masks made from them (`polygon-mask`) are bool arrays of the shape of the data, True for the data to
  keep.
