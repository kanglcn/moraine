# Release notes

<!-- do not remove -->

## Unreleased

Troposphere from GACOS (decision 0058). New command `pc-tropo-gacos` (API `pc_tropo_gacos` and `read_gacos`): the line of sight displacement in millimeters that the troposphere causes at every point in every image relative to a reference image, positive towards the satellite, from the zenith total delay maps of GACOS (binary grids YYYYMMDD.ztd with their .rsc headers, requested by the user at gacos.net for the dates and the time of the images), interpolated bilinearly over the nodes with a value (the 0 of the sea left out) and divided by sin(theta). An alternative to ERA5: the guide of `examples/06_products.toml` shows the step that replaces `era5` and `tropo`.

Ionosphere from global ionosphere maps (decision 0057). New commands `download-ionex`, the final global ionosphere maps of JPL (IONEX, 2.5 by 5 degrees, every 2 hours) of the days of the images from JPL's server without an account, and `pc-iono-tec` (API `pc_iono_tec`, with `read_ionex`, `pierce_point` and `ionex_vtec`): the line of sight displacement in millimeters that the ionosphere causes at every point in every image relative to a reference image, positive towards the satellite, from the vertical TEC of the maps at the pierce point of the look vector of the point (`pc_theta`, `pc_phi`) through the layer of the maps, interpolated in the maps turned with the Sun, the `times` of the metadata and the radar wavelength; `ratio` for the part of the TEC below the satellite. Validated against MintPy's interpolation. Optional: the guide of `examples/06_products.toml` shows the three steps to add before the spatial reference.

Solid earth tides (decision 0056). New command `pc-solid-tide` (API `pc_solid_tide`, and `solid_tide` for the east, north and up displacement at one time): the line of sight displacement in millimeters that the tides of the Sun and the Moon cause at every point in every image relative to a reference image, positive towards the satellite, from the longitude, latitude and look vector (`pc_theta`, `pc_phi`) of the points and the `times` of the metadata (IERS Conventions 2010, validated against their test cases and PySolid). Optional: the guide of `examples/06_products.toml` shows the two steps to add before the spatial reference.

The maps of `moraine.cli.view` and `moraine view`: the time series of a clicked pixel or point is drawn against the dates (YYYYMMDD or YYYY-MM-DD, one per value), with ticks of days, months or years, so that gaps between images show; it was drawn with the images evenly spaced. The colour bars have ticks at round values between the colour limits; web mercator maps have a scale bar in metres; the sliders over the images have buttons that step one image, and the arrow keys of a focused slider step it without moving the notebook between cells, applied once the stepping pauses

Export of points to GIS software (decision 0055). New command `pc-export`: writes points to a GeoPackage file (`.gpkg`, opened by QGIS and GDAL), one layer named after the file with a point geometry at the longitude and latitude (WGS84, EPSG:4326), the field `point` (the index of the point in the arrays), one field per array given with `--kw NAME=path` (`[step.kw]` in a pipeline), and with `ts` and `dates` one field per image named D followed by YYYYMMDD; `mask` selects points. Values are written in the units of the arrays, nan as NULL, float32 ones as their shortest decimal; written with Python's sqlite3, with a spatial index, no new dependency. `examples/06_products.toml` has an `export` step that writes `disp/points.gpkg` with the field names of MintPy's `save_qgis`: VEL, V_STDEV, HEIGHT, COHERENCE, DEM_ERROR, RMS and the displacement without the DEM error per date

`examples/06_products.toml` has a variable `era5_dir`, the directory of the ERA5 files (`era5` in the working directory by default, as before): working directories of the same scene can share one with `--var era5_dir=/path/to/WORK/era5`, and the `era5` step then only checks the files instead of downloading them again (less than a second instead of about 9.5 minutes from the NSF NCAR archive on the sample data)

The velocity of every point (decision 0054). New command `pc-velocity` (array function `moraine.pc_velocity`): least squares, with equal weights, of the displacement of every point (mm) by a straight line in time, plus optional periodic terms (`periods` in years, e.g. `[1]` or `[1, 0.5]`), over the dates not in `exclude` (YYYYMMDD) at which the point has a value; outputs the velocity (mm per year, positive towards the satellite), its standard deviation from the residuals (for uncorrelated noise), optionally the residual RMS of every point (mm), the coefficients, and the residual RMS of every image over the points of a mask (mm, the excluded dates included), which the log lists from the largest, to choose the dates to exclude. Dates are never excluded automatically and the reference date does not change; this replaces steps 6 and 7 of decision 0048. `examples/06_products.toml` has a `velocity` step on the displacement without the DEM error, with the variable `exclude` (`--var exclude=20190327,20200601`), and pyramids of the velocity, its standard deviation and the residual RMS of the points

The troposphere stratified with height from the displacement itself (decision 0053). New command `pc-tropo-powerlaw` (array function `moraine.pc_tropo_powerlaw`): in every image the displacement of the points of a mask (an area without deformation that varies with the height; all points by default) is fitted with a constant and K (h0 - h)^alpha, a power law of the height above the geoid (Bekaert et al., 2015; alpha 1 for a linear function of the height), and the troposphere K ((h0 - h)^alpha - (h0 - h_m)^alpha) of every point is written in millimeters with the sign of `pc-disp`, with K and its standard deviation per image. Defaults alpha 1.6, h0 10 000 m. One K per image for the whole scene; `docs/workflows/06_products.md` shows it as an optional step of example 06, before or after the correction with ERA5

`moraine.cli.view` rejects an `opacity` outside 0 - 1, or nan, with a ValueError when the view is made, "opacity must be a number from 0 to 1, not 2.0"; it was taken, and `.png()` blended the colours out of their range (matplotlib clipped them with a warning) or drew nan

`ras-pyramid` and `pc-pyramid` stop with an argument error (a usage error, exit code 2, on the command line) before they clean the output directory for chunk sizes and numbers of workers below 1 (`chunks`, `ras_chunks`, `pc_chunks`, `n_workers`), e.g. "n_workers must be 1 or more, not 0", and for a `ras_resolution` that is not a positive number; they cleaned the directory and failed later with processing errors ("Chunk size must be positive or -1, got 0", "max_workers must be greater than 0", "math domain error", "cannot convert float infinity to integer")

`moraine image-pairs` of fewer than 2 images (`--nimages 1`, an rslc stack of one image) or with `--bandwidth` below 1 stops with an argument error (a usage error, exit code 2) before it writes the file, e.g. "image pairs need 2 or more images, got 1"; it wrote a file without pairs, which every command rejects

`moraine.cli.view` rejects `sliders`, the ranges of the sliders of a show function, given with another show ("sliders is used only by a show function, not by the default show") and names in them that are not sliders of the function, with a ValueError when the view is made; they were ignored without a word, as `image_pairs` without a coherence show were

The help of `rows` of `ras-pyramid` estimates the memory of a process as 0.5 GB plus B x rows x width bytes with B = 64 for complex64 and max(42, 6.25 x itemsize) otherwise (42 for float32, 50 for float64), the larger of the two methods as measured; it said max(40, 8 x itemsize), 64 for float64, which needs 49.6 since a band is released before the next one is read

`.png(path)` of the views of `moraine.cli.view` of a name ending with a dot, e.g. `x.`, writes x.png and returns that name, as for a name without a suffix: it returned `x.`, a file that did not exist, while matplotlib wrote x.png (or x.pdf, ... with another `savefig.format` of its configuration)

`moraine.cli.view` rejects `sliders` of a show function with fewer than one value when the view is made, e.g. `sliders={'i': 0}`, with a ValueError "sliders={'i': 0}: slider 'i' has 0 values; a slider needs at least one"; it made a slider 0 .. -1, outside whose range every value was, also its own 0 ("slider 'i' = 0 is outside its range 0 .. -1" of `.png(index=...)` and `.index = {...}`)

Image pairs given without a show that uses them are an error, "image_pairs is used only by show='coh' / 'coh_abs', not by the default show": a ValueError of `moraine.cli.view(image_pairs=...)` when the view is made, a usage error (exit code 2) of `moraine quicklook` and `moraine view` with `--image_pairs` and without `--show coh` / `coh_abs`, before they draw or write anything. They were ignored without a word (`moraine view` checks it, as the maps of its notebook would fail with this error when run)

An image pair file that numpy cannot read, e.g. with a header line without `#`, or a `.npy` file that is text or empty, and lists of pairs of different lengths are usage errors (exit code 2) of the processing commands, with the message that `moraine quicklook` and `moraine view` give, "image pairs 'FILE': could not convert string 'reference' to float64 at row 0, column 1."; they were processing errors (exit code 1)

Image pairs whose values are not integers, e.g. a file with the line "0.5 1", are an error that names the first such value, "image indices must be integers, got 0.5 in pair 0": a usage error (exit code 2) of the commands that take `image_pairs`, of `moraine quicklook` and `moraine view`, a ValueError of `moraine.cli.view(image_pairs=...)`. Image pair files were read as integers, which truncated 0.5 to 0 without a word. Floats of integer values, as `np.savetxt` writes them by default, are read as before

Without h5py, `download-era5` and `pc-tropo-era5` report a wrong argument as such, a usage error (exit code 2), and only right arguments as the missing h5py (an ImportError, exit code 1): they checked for h5py first, so any call failed with "ImportError: ... needs h5py"

The `outputs` and `inputs` of a command (`--json`, the state of a pipeline step) leave out arguments that are empty strings, which are not paths: as the working directory they were listed as an output when the command made a file in it (`"outputs": ["era5", ""]` of `download-era5 --out_dir era5 --times ''`), otherwise as an input

`download-era5` without a time, e.g. `--times ''`, stops with "times must have the time of at least one image", an argument error (a usage error, exit code 2, on the command line), before it makes the output directory, as `pc-tropo-era5` does; it made an empty directory and succeeded

An empty list for a required list argument of a command, e.g. `times = []` of `download-era5` in a pipeline file, is a usage error (exit code 2) before anything runs: "download-era5: argument times needs at least one value, got an empty list: ..."; it failed with "IndexError: list index out of range" (exit code 1). An optional list argument passes an empty list to the command, which decides: `pc-sort` with `pc_in = []` and `pc = []` sorts the index and has no data to sort

`moraine quicklook` and `moraine view` accept their options with a dash for an underscore, `--image-pairs` for `--image_pairs`, as the processing commands accept `--a-b` for `--a_b`; argparse stopped with "unrecognized arguments: --image-pairs" (exit code 2). The help shows `--image_pairs`, as that of the processing commands shows their options with underscores

`emcf-pc` checks `dates` as `pc-sc-dem-error` does, before it reads the points or writes anything: nimages dates YYYYMMDD in increasing order (a list, or text with commas or spaces); anything else is an argument error, a usage error (exit code 2) on the command line, e.g. "dates must be YYYYMMDD, got '2021-01-01'" or "dates must increase (the images in date order): 20210525 is followed by 20210113". A date that is not YYYYMMDD failed with "ValueError: time data '2021-01-01' does not match format '%Y%m%d'" (exit code 1), and dates out of order were taken. `load-gamma-flatten-rslc` and `load-gamma-metadata` check that `reference` is a date of the images in `rslc_dir`, as `load-gamma-bperp` does, before they read the par files, run GAMMA or write anything: "reference 2020-01-13 is not a date of RSLC_DIR", a usage error (exit code 2); they failed with "ValueError: '2020-01-13' is not in list" and with a FileNotFoundError of the par file of the reference (exit code 1)

`pc-pyramid` with `x` and `y` and also `yx` stops before it cleans the output directory with "give the coordinates of the points with `x` and `y` or with `yx`, not with both", an argument error (a usage error, exit code 2, on the command line). It ignored `yx` and rendered the points at `x` and `y`

`download-era5` and `pc-tropo-era5` report wrong arguments as usage errors (exit code 2), as decision 0052 says, before they download, read or write anything: a `bbox` that is not four numbers [west, south, east, north] with west < east and south < north, a `source` other than 'ncar' or 'cds', `times` that are not ISO 8601 date-times, `lon`, `lat`, `hgt` or `theta` that are not floating point or not of one shape (n_points,), a `ref` that is not the index of an image, and a `geoid` outside -150 .. 150 m, which only the tasks checked, after the output was created. They were processing errors (exit code 1). `pc-tropo-era5` with `times` without a time, e.g. `--times ""`, failed with an IndexError; it is a usage error too, "times must have the time of at least one image". In Python the checks of the arguments of `moraine.pc_tropo_era5` and `moraine.era5_zenith_delay` and of the shapes and dtypes of their arrays raise `ArgumentError`, a ValueError. Problems in the values of the data stay processing errors (ValueErrors): points outside the grid of ERA5, a grid that is not equally spaced, pressures that are not positive or not different, fields that are not finite, temperatures that are not positive, `theta` outside (0, pi/2], hours of the images without fields, and ERA5 files that are missing or malformed

`None` for a required argument is a usage error (exit code 2) before the command runs, with a message that names the argument: `--shape None` of `pc2ras`, `pc-hix`, `pc-gix` and `gix2bool` ("--shape is required: it needs 2 integers (raster shape (nlines, width)), got 'None'; write e.g. --shape 1000 1000"), and of any other required argument, e.g. `--wavelength None` of `pc-disp` or `--image_pairs None` of `mcf-pc` ("pc-disp: argument wavelength is required and cannot be None: ..."), also `shape = "None"` in a pipeline file. They reached the command and failed with a TypeError or an IndexError (exit code 1). `None` stays the default of an optional argument, now also for `image_pairs` (`--image_pairs None` of `temp-coh`, `emperical-co-pc` and `pc-su-dem-error` failed with a TypeError)

`ras-pyramid` and `pc-pyramid` check their inputs before they clean the output directory, and stop with an argument error (a usage error, exit code 2, on the command line) that says what is wrong. `ras-pyramid` of an empty raster or stack, e.g. of shape (0, width) or (nlines, width, 0): "the raster is empty: RAS has shape (0, 5); a raster pyramid needs at least one value" (it cleaned the output directory and failed with "ValueError: math domain error" or "Chunk size must be positive or -1, got 0"); of data with fewer than 2 dimensions: "ras must have shape (nlines, width) or (nlines, width, ...), got (5,)" ("not enough values to unpack"). `pc-pyramid`: a `yx` that is not of shape (n_points, 2) (checked after the output directory was cleaned), `x` and `y` of different shapes or not 1D, coordinates with another number of points than `pc` (they failed while the points were rendered, or with "could not broadcast"), `x` without `y` or no coordinates at all (a zarr error of the missing path), and a point cloud of shape (n_points, 0) (it wrote a broken pyramid)

Errors in the arguments of a command are usage errors (exit code 2) wherever moraine finds them, in the command, in the CLI function or in the API function it calls (decision 0052): values outside their allowed values or range, arguments missing or excluding each other, inputs whose number of dimensions, shape, dtype or chunks do not fit the help or each other. Many were processing errors (exit code 1), e.g. `rows` and `method` of `ras-pyramid`, `method` of `pc-pyramid`, "exactly one of `x` and `y`, `gix` or `shape`" of `polygon-mask`, "shape (nlines, width) is needed when a grid index is empty" of `pc-union`, `pc-intersect`, `pc-diff`, `pc-select-data` and `pc-sort`, inputs of different shapes of `math`, `transform` and `temp-coh`, the image pairs, dates and reference image of the unwrapping and deformation commands, and an `operation` that is not a supported expression. The message is printed without the name of the exception and without the --traceback hint, and the JSON output is that of an error. Problems found in the values of the data stay processing errors, e.g. a reference mask without points, indices that are not sorted, collinear points, unwrapped phases that do not rewrap, incomplete GAMMA parameter files. In Python these argument errors are `ArgumentError`, a ValueError, defined in `moraine.api.utils_` and importable from `moraine.cli.utils_` as before: `except ValueError` catches them. A pipeline step that fails with one fails as before (exit code 1 of `moraine run`), its error names `ArgumentError` instead of `ValueError`

`moraine.cli.view` rejects data whose stack has no images or image pairs, e.g. (nlines, width, 0) or (n_points, 0), for every show when the view is made, with a ValueError that names their shape: "data of shape (30, 20, 0): a stack without images or image pairs (a stack dimension of length 0); there is nothing to show"; `moraine quicklook` makes it a usage error (exit code 2). The default show made a view with a slider i 0 .. -1 that failed with an IndexError when drawn (`quicklook` exit code 1); `show='coh'` of such data gave the message of data that are not compressed coherence

`moraine quicklook` and `moraine view` have a new option `--image_pairs FILE`, the image pairs of the compressed coherence shown with `--show coh` / `coh_abs`: a text file as made by `moraine image-pairs`, given to `moraine.cli.view(image_pairs=...)`. Without it, the coherence of a network that is not all pairs of its images could not be drawn from the command line ("show='coh' needs compressed coherence (..., n_pairs) ..."). The file is read and checked like the `image_pairs` of the processing commands (also a .npy file or a list); a file that cannot be read or breaks the data conventions is a usage error (exit code 2), and so is, in quicklook, a number of pairs that is not the number of columns. The notebook of `moraine view` gives the maps the absolute path of a text file, the pairs themselves of a .npy file or a list. `moraine.command.summary.quicklook` and `view` take `image_pairs`

`moraine.cli.view` checks `clim` when the view is made: anything but two finite numbers with low < high is a ValueError with the message of `moraine quicklook --clim`, "clim must be two numbers LOW,HIGH with LOW < HIGH, the values of the first and the last colour (e.g. -11,6), got (5, 1)". It was not checked: a reversed, empty, nan or infinite range, e.g. (5, 1) or (1, 1), drew everything in the first colour, and a text of two digits was taken for two numbers ('15' for (1, 5))

`moraine view -o NAME` without a suffix writes NAME.ipynb and reports it, also as `notebook` of the JSON output, as `moraine quicklook -o NAME` appends .png; it was an error. Another suffix than .ipynb, e.g. `-o x.txt`, and an existing notebook without `--overwrite` are usage errors (exit code 2) raised before anything is read, also before the pyramids are checked; they were processing errors (exit code 1, after `ValueError: ` / `FileExistsError: `). `moraine.command.summary.view` raises them as `moraine.command.UsageError` and returns the name of the notebook it wrote

The troposphere from ERA5 (decision 0051). New commands `download-era5`, which downloads the ERA5 pressure levels of the whole hours around the image times (one netCDF4 file per hour; files already there are kept) from the NSF NCAR archive of ERA5 on AWS (`source='ncar'`, the default, no account) or the Copernicus Climate Data Store (`source='cds'`), and `pc-tropo-era5` (array functions `moraine.pc_tropo_era5` and `moraine.era5_zenith_delay`), the line of sight displacement in millimeters that the troposphere causes at every point relative to a reference image, from ERA5 at the height of the point, interpolated between the two hours around the image, positive towards the satellite as `pc-disp`: the corrected displacement is `disp - tropo`. The heights are taken above the WGS84 ellipsoid with `geoid`, the height of the geoid at the scene, a required value (0 for heights above the geoid). Both need the new optional extra `era5` (`pip install 'moraine[era5]'`: h5py, and cdsapi for the Climate Data Store, which needs an account with its key in `~/.cdsapirc`). `examples/06_products.toml` follows the order of decision 0048: `pc-disp` first (`disp/pc_disp_unref.zarr`), then the troposphere (`era5/`, `disp/pc_tropo.zarr`, `disp/pc_disp_tropocor.zarr`), then `pc-reference` in millimeters (`disp/pc_disp.zarr`, `disp/ref_value.zarr` in millimeters instead of radians) and `pc-sc-dem-error`; `disp/pc_ts_ref.zarr` (the phase relative to the reference area) is no longer written. It needs `times` in `raw/meta.toml` (`load-gamma-metadata` of this version) and the value `geoid` (46 m in the example)

`ras-pyramid` keeps one band of `rows` lines of a channel in memory at a time: a band is released before the next one is read. The previous band stayed in memory while the next one was read and, with `method = "decimate"`, while its statistics were computed, as a decimated level was a view of it. Traced by Python while a channel of 8192 x 4160 in chunks of 1000 x 1000 renders in bands of 1024 lines, a process needs per pixel of a band 30.1 instead of 34.1 bytes for float32 with decimate, 48.9 instead of 55 - 57 for complex64 with decimate, 49.6 instead of 57.6 for float64 with both methods, and as before 40.1 for float32 and 64.2 for complex64 with mean, which keep the estimate of the help of `rows`. The peak RSS of the process rendering a channel of 4096 x 16384 is 1.08 instead of 1.16 GB for float32 and 1.42 - 1.48 instead of 1.61 - 1.64 GB for complex64 with decimate. The pyramids do not change, bit for bit

`HilbertRtree.build` of no points gives a tree whose queries (`maybe_covered_ranges`, `bbox_query`) find no points, also once saved and loaded; it raised an OverflowError. The trees of points do not change. `pc-pyramid` of a point cloud without points stops before it cleans the output directory with "the point cloud is empty: PC has no points; a point cloud pyramid needs at least one", as the grid of a pyramid (its bounds and levels) is placed on the points, which the pyramid contract now says; it cleaned the output directory and failed while reading the coordinates with "slice start 0 is outside the shape 0 of dimension 0"

`pc-select-data` of a grid index `idx_in` by a hilbert index `idx` without `shape`, which its help says is needed then, stops before it reads the indices with "shape (nlines, width) is needed when a grid index and a hilbert index are mixed: idx_in is a grid index, idx a hilbert index", in the words of the other point cloud commands, and writes nothing; on the command line it is a usage error (exit code 2), in Python a ValueError (`moraine.cli.utils_.ArgumentError`, which the command line reports as a usage error for any command). It failed in `pc_hix` with "TypeError: cannot unpack non-iterable NoneType object", a processing error (exit code 1). The help of `shape` says when it is needed: for a grid index by a hilbert index, and for two grid indices of which one is empty (not for two hilbert indices). The other commands that take grid or hilbert indices need no such check: `pc-union`, `pc-intersect` and `pc-diff` reject a grid index with a hilbert index, `ras2pc` converts a hilbert index with the shape of the raster, and `pc2ras`, `pc-hix` and `pc-gix` require `shape`

`.png(path)` of the views of `moraine.cli.view` appends .png to a name without a suffix and returns that name, as `moraine quicklook -o` does: it returned the name given, a file that did not exist, while matplotlib wrote the name with the suffix and in the format of its configuration (`savefig.format`, png by default, e.g. a PDF named NAME.pdf with another configuration). Names with a suffix are written as before

`moraine quicklook --extent` takes a value whose first number has a minus sign, e.g. `--extent -122.5,37.5,-122,38` west of Greenwich or `--extent -0.5,-0.5,100,100` from the edge of the first pixel, as the views give extents; argparse took the value for an unknown option and stopped with "argument --extent: expected one argument" (`--extent=-122.5,...` worked)

`moraine.cli.view` of point data without points (`x`, `y` and the data of length 0, arrays or zarr paths) raises a ValueError that says so when the view is made: "the point data have no points: x (0,), y (0,) and data (0, 3); there is nothing to view". It was numpy's "zero-size array to reduction operation minimum which has no identity"

`moraine.cli.view` rejects data with three or more stack dimensions, e.g. (nlines, width, 2, 3, 4) or (n_points, 2, 3, 4), without a `show` function when the view is made, with a ValueError that names their shape, the shows that exist and the stack dimensions they take, and gives a show function for them, e.g. `show=lambda v, i, j: v[..., i, j, 0], sliders={'i': 2, 'j': 3}`; `moraine quicklook` makes it a usage error (exit code 2). The default show has the two sliders i and j: such a view was made and failed in every tile of the map, `.png()` and `quicklook` (exit code 1) with "2 indices given for data with 3 index dimensions". The named shows did not fit such data before either, and show functions draw them as before

Two messages of `moraine.cli.view` and `moraine quicklook` are clearer. An extent of words, e.g. `--extent west,south,east,north` typed as it is written in the help, says that the extent is four numbers and what they are: "extent must be four numbers (range_min, azimuth_min, range_max, azimuth_max), pixels on the radar grid, got ('west', 'south', 'east', 'north')", (west, south, east, north) longitudes and latitudes in degrees on web mercator; it was "could not convert string to float: 'west'". `show='coh'` / `'coh_abs'` of data that are not compressed coherence says what compressed coherence is, with the shape of the data: "show='coh' needs compressed coherence (..., n_pairs), not shape (30, 20, 4): one column per image pair, n_pairs = n (n - 1) / 2 for all pairs of n images (1, 3, 6, 10, ...) or the number of the image pairs given (none are given)"; it was "input is not correct value of number of all pairs", "3 image pairs for data with 6 pairs" with `image_pairs`, and a numpy error for data without columns. The shape in the messages of point data is that of the points, no longer that of their raster

`moraine view` and `moraine info` reject a pyramid as `moraine quicklook` does: a path that is not a pyramid (`view`) and a pyramid to rebuild or of a newer moraine (both) are usage errors (exit code 2) with the messages of quicklook, without the name of the exception in front; they were processing errors (exit code 1, after `ValueError: `), and the message of `view` for a path that is not a pyramid did not give the command to build one. The JSON output is that of an error (`ok` false, `error`). `moraine info` still summarizes arrays, groups, directories and files that are not pyramids, and a missing path stays a processing error. `moraine.command.summary.view` raises these errors as `moraine.command.UsageError` instead of a ValueError, as `quicklook` does

`moraine quicklook -o NAME` without a suffix writes NAME.png and reports it, also as `png` of the JSON output; it reported NAME, a file that did not exist, while matplotlib wrote NAME.png (NAME with the suffix of its default format). Another suffix than .png (in any case) is a usage error (exit code 2), before anything is drawn: matplotlib failed after drawing for a suffix it does not know, e.g. `.txt` (exit code 1), and wrote another format for those it knows, e.g. a PDF for `.pdf`. `moraine.command.summary.quicklook` returns the name of the file it wrote

`moraine quicklook` has a new option `--clim LOW,HIGH`, the colour range: the values of the first and the last colour, LOW < HIGH, as `clim` of `moraine.cli.view`. The default range of the differences of two images of a real stack, ±(p99 - p01) of the statistics of the data, is too wide for sequential images: on Campi Flegrei a sequential difference spans -11 .. 6 mm of the default ±215 mm; `--clim -11,6` spreads it over all the colours. A LOW with a minus sign is the value of the option, `--clim -11,6` is read as `--clim=-11,6` (argparse would take `-11,6` for an unknown option). Anything but two finite numbers with LOW < HIGH is a usage error (exit code 2), before anything is drawn. `moraine.command.summary.quicklook` takes `clim` as the text or as two numbers

`pc_sort` of a grid index without `shape`, and so the command `pc-sort` (whose default is no `shape`), raises a ValueError when the grid index is empty: "shape (nlines, width) is needed when a grid index is empty", as the set operations do, as the raster shape cannot be inferred from it. It raised numpy's ValueError "zero-size array to reduction operation maximum which has no identity" (cupy's on the GPU). With `shape`, and for hilbert indices, it works as before, also with empty indices

`download_dl_model` checks the HTTPS certificates of the server with urllib's default context where the environment variable `SSL_CERT_FILE` (a file of certificate authorities) or `SSL_CERT_DIR` (a directory of them) is set and not empty, e.g. to the certificate authority of a company's TLS-inspecting proxy: that context reads them, each in place of the default file or directory of the Python installation. Otherwise it checks them with the CA bundle of certifi where the package certifi can be imported, and with the certificates of the Python installation (of the system or the conda environment) where it cannot; certifi is not a dependency. moraine 0.10.0 checked them through requests: with the CA bundle of certifi, or with the certificate authorities of `REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE`, which are no longer read; it ignored `SSL_CERT_FILE` and `SSL_CERT_DIR`. python.org builds of Python on macOS have no certificates until their "Install Certificates" command is run: without certifi and the variables the download fails there with "certificate verify failed", printed and not raised as before. A CA bundle of certifi that cannot be loaded is a failed download too: printed, not raised, no file written

Wrong inputs of `moraine quicklook` are usage errors (exit code 2), as a wrong `--index` already was: a path that is not a pyramid or a pyramid to rebuild, an `--extent` that is not four numbers with the minimum before the maximum, a `--show` that does not fit the data (e.g. `phase` of real data, `coh` of a stack that is not compressed coherence, `intf_seq` of a raster without a stack). They were processing errors (exit code 1). The messages are the same, without the name of the exception (`ValueError: `) in front, and the JSON output is that of an error (`ok` false, `error`); an error while drawing stays a processing error. `moraine.command.summary.quicklook` raises them as `moraine.command.UsageError` instead of a ValueError. `moraine.cli.view` rejects a named `show` that does not fit the data when the view is made, with the ValueError it raised when the view was drawn: 'phase' needs complex data with one stack dimension, 'intf_0', 'intf_seq' and 'intf_all' one or two stack dimensions, 'intf_seq' two images or more. Such views failed in every tile of the map, `.png()` and `quicklook`, and 'intf_all' of data without a stack failed with an IndexError when it was made

Setting the slider values of a view of `moraine.cli.view` from Python, `v.index = {...}`, takes the sliders of the view within their ranges, as `png(index=...)` does, and raises a ValueError that names them otherwise, before the map draws anything; the sliders keep their values. A value outside the range of its slider reached the tiles of the map: a zarr BoundsCheckError for the images of a stack, nothing drawn (nan) for coherence

`png(index=...)` of the views of `moraine.cli.view` and `moraine quicklook --index` take the sliders of the view only, and name them otherwise: a name of a dict index that is not a slider ("no slider 'images'; the view has the slider image 0 .. 3") and more values than sliders ("--index 0 6: 2 values for 1 slider; the view has the slider i 0 .. 3" for the default show of a real stack) are errors, on the command line a usage error (exit code 2). They were ignored: `moraine quicklook --index 0 6` drew image 0 of a stack

The named shows 'intf_0', 'intf_seq' and 'intf_all' of real data in `moraine.cli.view` and `moraine quicklook --show` are coloured like other real values: viridis, with the name of the layer on the colour bar; the differences of two images of a real stack (e.g. unwrapped phase in radians, a displacement time series in mm) over ±(p99 - p01) of the statistics of the data, the range of the differences of two values within its 1 % - 99 % range, and the elements (i, j) of real stacks of matrices (..., n, n) over p01 .. p99. They had the cyclic colours of phases over (-pi, pi] and the colour bar 'phase (rad)': differences beyond ±pi saturated, and a time series in mm was labelled in radians. Complex data keep the colours of phases; the views of complex data, and of real data with the other shows, are the same bit for bit

`read_gamma_pdata` (`moraine.api.utils_.gamma_io`), the reader of GAMMA point data, sets float and complex values with an absolute value below 1e-30 (GAMMA's no data) to nan, as `read_gamma_image` does; before, only exact zeros were nan. Its only user is `gamma_mcf_pt` (command `gamma-mcf-pt`), for the unwrapped phases of GAMMA `mcf_pt`, where a nonzero phase below 1e-30 rad does not occur in practice

The package metadata give the license as `GPL-3.0-or-later`, the GNU General Public License version 3 or (at your option) any later version, as the LICENSE file has always said; 0.10.0 declared `GPL-3.0-only`. The README and the manual name it the same way

`TempNet.image_pairs_idx` takes numpy integer scalars (e.g. `np.int64`, `np.int32`) as `ref` and `sec` like Python ints, and gives one np.int64 for them, and `image_pairs` as a list or tuple of pairs (e.g. `[(0, 1), (1, 2)]`, or empty) like an array, with the same results, -1 for the pairs not in the network. It raised a TypeError for them: "len() of unsized object" for numpy integers, "list indices must be integers or slices, not tuple" for a list of pairs. A sequence `ref` with an integer `sec` raises the TypeError "ref and sec must both be integers or both sequences", as an integer `ref` with a sequence `sec` did

`pc_union` and `pc_intersect` with cupy arrays return the dtypes of the CPU. With int32 hilbert indices the positions of `pc_union` (the points of `idx1` and the new points of `idx2` in the union, the new points in `idx2`) are int32 on the GPU too, instead of int64: for hilbert indices those of the points of `idx1` have the dtype of `idx1`, the others that of `idx2`. `pc_intersect` of an int32 `idx1` and an int64 `idx2` gives an int64 intersection on the GPU too, instead of int32. The values, grid indices and `pc_diff` do not change; the docstrings give the dtypes

`pc_union` and `pc-union` of an int32 hilbert index `idx1` and an int64 `idx2` give the union in int64 on the CPU, as on the GPU, numpy's promotion of the two dtypes. It had the dtype of `idx1`, which cut the values of `idx2` beyond the int32 range: the union of [1, 5] (int32) and [3, 2**33] was [1, 3, 5, 0]. The other dtypes, grid indices and the positions returned do not change

`pc_union`, `pc_intersect` and `pc_diff` of grid indices without `shape`, and so the commands `pc-union`, `pc-intersect`, `pc-diff` and `pc-select-data` (whose default is no `shape`), raise a ValueError when a grid index is empty: "shape (nlines, width) is needed when a grid index is empty", as the raster shape cannot be inferred from it. They raised an IndexError, "index -1 is out of bounds for axis 0 with size 0". With `shape` they work as before, also with empty grid indices

`png(index=...)` of the views of `moraine.cli.view` and `moraine quicklook --index` take slider values within the ranges of the sliders only, and name the ranges otherwise, e.g. "slider 'sec' = 6 is outside its range 0 .. 3; the sliders are ref 0 .. 3, sec 0 .. 3" for `--show coh --index 0 6` with 4 images; on the command line it is a usage error (exit code 2). A value beyond the images drew nan for coherence (`show='coh'`, `'coh_abs'`) and failed with an IndexError for stacks; a negative value failed when the title of the image was written or, with `dates`, drew the image counted from the end (nan for coherence)

The default view (`show` not given) of `moraine.cli.view` and `moraine quicklook` of complex data with two stack dimensions, e.g. coherence matrices (nlines, width, n, n) or (n_points, n, n), shows the phase of element (i, j) of the sliders `i` and `j` in the cyclic colours of phases, as real data with two stack dimensions show the value of the element. It failed with a TypeError wherever it was drawn: the tiles of the map, `.png()` and `moraine quicklook`

Where cupy is installed, `import moraine` no longer imports cupy (and pytest, which cupy imports) through zarr: moraine imports zarr with cupy hidden (decision 0050), and the GPU code paths import cupy when they run. A command, every worker process and the forkserver of the pyramids start about 0.36 s faster (`import moraine.cli` with `CUDA_VISIBLE_DEVICES` set: 1.46 - 1.49 instead of 1.82 - 1.87 s). zarr's GPU buffers (`zarr.config.enable_gpu()`), which moraine does not use, do not work in a process that imports moraine before zarr; a script that needs them imports zarr or cupy first

requests is no longer a dependency: `download_dl_model` downloads the models with the standard library (`urllib.request`); the certificates are checked as said above. Errors are handled as before: a failed download (an HTTP error, no connection) prints the error and raises nothing, a missing output directory raises; a file cut short (fewer bytes than the server announced) is a failed download now, and a failed download writes no file (it could leave a partial file before, with urllib3 1.x even reported as downloaded)

toml (unmaintained) is no longer a dependency: moraine reads TOML files with the standard library's `tomllib` (`view(dates=...)` and `--dates`, point cloud pyramids) and writes `meta.toml` (`load-gamma-metadata`) and `bounds.toml` (`pc-pyramid`) itself. The files have the same keys, values and types as before, read with `tomllib` or with `toml`; only the spaces in the lists differ. Scripts that read them with `toml.load` need toml installed, or the standard library as in the tutorials: `with open('meta.toml', 'rb') as f: meta = tomllib.load(f)`

numcodecs is no longer a dependency of its own: moraine does not import it, and zarr, which requires it, still installs it

`ras-pyramid` renders a channel with the memory of a band of `rows` lines at a time, as its help says, instead of holding the whole channel until it is done: every band left a float64 copy of its values (for the statistics) and, with `method = "decimate"`, the band itself (a view of it was kept for the coarser levels). A channel of 16384 x 8192 float32 in bands of 1024 lines took 1680 MiB in its process (traced by Python, without the process itself) instead of 336 MiB now; for large scenes the difference is 8 bytes per pixel of a channel (plus the size of a pixel with `decimate`), in every process. The pyramids and their statistics do not change

The standard deviation of the statistics of a pyramid (`std` / `amplitude_std` of its marker and of `moraine info`, the `std` column of `stats.zarr`) keeps its digits where the mean is large against it. It came from the sums of the values and of their squares, which lose the digits of the variance: 0.0100038 instead of 0.0100067 for a million values of 1e4 ± 0.01, 0 for 1e6 ± 0.01, and a few percent off for the amplitude of complex data of modulus 1 (phase histories, filtered interferograms), e.g. 5.5755e-08 instead of 5.34541e-08 for the DS phases of the Campi Flegrei sample data, and up to 7 % for their single images in `stats.zarr`. The parts of the data (bands of lines, channels) are now combined by their numbers, means and sums of squared deviations from the mean. The other statistics and the levels do not change; the other pyramids of the Campi Flegrei examples get the same statistics in their marker (6 digits) and standard deviations that differ by about 1e-15 in `stats.zarr`. Pyramids built before keep their statistics until they are rebuilt

Pyramids made before moraine 0.10.0 are no longer read (decision 0049) and must be rebuilt with `moraine ras-pyramid` / `moraine pc-pyramid` from their data; in a pipeline with `moraine run FILE --only STEP --force`, as a step whose arguments and inputs did not change is not run again. These are the pyramids without the marker of `0.zarr` (0.9.0), with a marker without the statistics (development versions of 2026-09-28 to 2026-10-09) and point cloud pyramids without `rtree.zarr`. `moraine info`, `quicklook`, `view` and `moraine.cli.view` reject them with an error that asks to rebuild them; they took their statistics from a coarse level (`stats_level` > 0) and built the tree of the points from all the coordinates. A pyramid whose `ras-pyramid` / `pc-pyramid` did not finish has no marker either and is rejected the same way; it passed as an old pyramid, with the statistics of a coarse level. Pyramid summaries always have `method`, and `stats_level` stays in them (JSON output version 1), always 0; `moraine.command.summary.summarize` has no `max_bytes` any more

`ras-pyramid` and `pc-pyramid` write the marker of a pyramid (the attribute `moraine_pyramid` of `0.zarr`) after everything else, as the pyramid contract now says: a pyramid is complete when it has the marker. They wrote the per channel statistics table `stats.zarr` after it, so a pyramid whose table could not be written (a full disk, a killed process) was read as complete, without the warnings of `moraine info` about single images or channels

The DEM error of every point is estimated in two parts (decision 0048, which supersedes 0040), as StaMPS does. New command `pc-su-dem-error` (array function `moraine.pc_su_dem_error`), which replaces `temp-coh` in `examples/04_refine.toml`: the DEM error of every candidate relative to its neighbourhood in the filtered interferograms (a roof above the ground around it), the one within +-`max_dh` (20 m by default, 100 m in the example) that maximizes its temporal coherence, and that temporal coherence, which selects the points; the phase of the points without it, `pc/pc_ph_demcor.zarr`, is the input of `examples/05_unwrap.toml`. A point above or below its neighbourhood looked noisy to the temporal coherence: on Campi Flegrei 336 830 points are kept instead of 330 754 (+1.8 %, none lost, all PS candidates; 11 % of them more than 15 m from their neighbourhood), while random phases reach 0.35 (p99.99) with the fit. The height, look vector, slant range and perpendicular baselines of 04 are taken for the candidates. New command `pc-sc-dem-error` (array function `moraine.pc_sc_dem_error`), a step of `examples/06_products.toml`: the rest, the spatially correlated DEM error, and the displacement without it, from the perpendicular baselines, the slant range and the look vector elevation of the points and the dates of the images (`dates` of `raw/meta.toml`, read by the pipeline), by least squares with equal weights of the differences of the displacement between neighbouring dates by a constant, a constant velocity and the DEM error term, with the baselines of every point and without clamping to the range of the neighbours, instead of the quadratic model of the deformation of 0040 (the residual time series is no longer an output); a `math` step adds both parts, `disp/pc_dem_error.zarr`. The DEM error term agrees with GAMMA's `phase_sim_orb` of a height 500 m above and below the DEM to 6e-5. On Campi Flegrei the two parts add up to the DEM error estimated in one part (correlation 0.998); the part relative to the neighbourhood is 0.0 m in the median (1.0 m median absolute deviation) and marks the buildings; the spatially correlated part, relative to the reference area (p01 -5.9, p50 7.2, p99 18.7 m), is at the scale of a kilometer mostly atmosphere that correlates by chance with the baselines (its 1 km means repeat between the odd and the even dates by a correlation of 0.27 only); the smooth uplift of Pozzuoli puts less than 0.3 m into it, and the displacements change by a few millimeters (Pozzuoli at most 3.3 mm). `pc-su-dem-error` 4.2 s for the 675 687 candidates of the sample data and 51 s and 1.3 GB for 10 million candidates and 92 images, `pc-sc-dem-error` 1.2 s for its 336 830 points and 27 s and 3.4 GB for 10 million points and 92 images (4 threads)

The usage lines of the manual's command reference show `STR` instead of `PATH` for lists of values that are not paths, as `--help` does (e.g. `--dates` of `pc-sc-dem-error`)

With a GPU visible (`CUDA_VISIBLE_DEVICES` set), moraine imports cupy only when it computes on the GPU, no longer when it is imported or computes on the CPU: `import moraine` and the commands no longer fail where cupy is not installed (e.g. a CPU-only environment on a GPU node) and run on the CPU without it

`emperical-co-pc` has a new output `coh_mean`, to find images of low coherence: the mean coherence magnitude of every image pair over the points, (nimages, nimages) float32, symmetric, 1 on the diagonal, NaN for the image pairs not in `image_pairs` and for those without a finite coherence; an image with low values in its row has a low coherence with the other images. The tasks of the command sum |coherence| and count the points with a finite coherence for every image pair while the coherence of their raster chunk is in memory, on the CPU and the GPU, and the command divides the sums at the end: the coherence is not read again, and the mean is that over all points whatever the processing chunks and workers. The sums take 0.22 s on the CPU (128 cores) and 5 ms on an A100 for a chunk of 200 000 points x 4186 image pairs (6.7 GB of coherence), with no temporary array of the size of the coherence; on the 4.14 million DS candidates of the sample data `emperical-co-pc` takes the same time and memory with and without `coh_mean` (10.4 - 12.0 s on the CPU, 11.7 - 14.9 s on the GPU, outputs on a local disk), and the CPU and the GPU give the same `coh_mean` bit for bit. `moraine.cli.executor.chunk_task` returns the results of its function after those written to the outputs (they were discarded), so that a task can return such small results

`moraine.cli.data_reduce` is removed, and with it the list of functions that the command registry left out (it took Python functions as arguments, so it was never a command). It served to average the coherence magnitude over the points and was slow and not exact: one task per zarr chunk, and compressed coherence has one chunk per image pair; a second reading of the whole coherence after `emperical-co-pc`; and with its default `reduce_func` the mean of the means of the chunks, which is not the mean when the last chunk is smaller. `coh_mean` of `emperical-co-pc` replaces it, as in the Xinpu DS tutorial

`pc_intersect` with cupy arrays and an empty second point cloud returns empty indices: cupy's `intersect1d` read outside the empty array, an illegal memory access after which no CUDA call of the process worked. `pc_union`, `pc_intersect`, `pc_diff` and their commands reject indices of more than two dimensions with the message on gix and hix (before: a numba typing error, an IndexError, or the intersection of the flattened indices), and `pc_diff` no longer warns that numpy's `in1d` is deprecated.

Removed public functions of the Python API (`moraine.*`, `moraine.api.ds.co`): `ad_intf_pc`, the coherence of one image pair of point clouds, which is `emperical_co_pc` of the stack of the two images (`emperical_co_pc(np.stack([ref_rslc, sec_rslc], axis=-1), idx, pc_is_shp)[:, 0]`, the same values to float32 rounding); `isPD`, `nearestPD` and `regularize_spectral`, superseded by the regularization of the coherence matrices inside `emi` (decision 0023). The commands do not change

`emperical_co`, the covariance and coherence matrices of every pixel of a raster from its SHPs, runs on the CPU with numpy arrays; it raised NotImplementedError and needed a GPU. Its outputs do not change: `cov` and `coh`, (nlines, width, nimages, nimages), complex64 (the dtype of `rslc`), numpy or cupy like the input; `block_size` still has no effect. The coherence of a pixel is that of `emperical_co_pc` for the pixel as a point with its SHPs, with the same handling of nan and of the SHPs, on both devices; the CPU and the GPU agree to float32 rounding, and the GPU results are the same as before bit for bit. On one core of an AMD EPYC 7742, 100 x 100 pixels of 92 images with 7 x 27 windows take 100 µs per pixel (`emperical_co_pc` of the same pixels as points: 69 µs, without the full matrices), 19 µs with 16 threads; the memory is that of the outputs, 16 x nimages² bytes per pixel (135 kB for 92 images)

`TempNet.save` and `TempNet.load` are removed, and so is the option `tnet` of `ds-temp-coh`, which read the image pairs of its coherence from a zarr file saved by `TempNet.save`. No command wrote such a file; image pairs are text files, given to the commands with `image_pairs`. `ds-temp-coh` takes the coherence of all image pairs, as it did without `tnet`

`TempNet.image_pairs_idx` gives -1 for a pair with an image index outside 0 .. n_images - 1, as for any pair not in the network. It gave the row of the pair whose code `ref * n_images + sec` was the same: with the pairs `[[0, 1], [0, 2], [1, 2]]` that of (1, 2) for (0, 5) and that of (0, 2) for (1, -1). So the coherence views of `moraine.cli.view` (`show='coh'`, `'coh_abs'`) drew the coherence of another pair at slider values beyond the last image given to `png(index=...)` or `moraine quicklook --index`, e.g. that of (1, 2) at (0, 6) with 4 images; they draw nan there now, and `png` and `moraine quicklook` reject such slider values (see above)

`TempNet.image_pairs_idx` gives -1 for every query of a pair not in the network that is asked for more than once. In networks such as every image with the next three of 92 images, all such queries but the last gave the row of the next pair of the network, e.g. row 3, the pair (1, 2), for (0, 50), or after the last pair the number of pairs, which is no row; pairs asked for once and pairs of the network were right

`moraine quicklook` and `moraine view` no longer accept `--post_proc`, the name of `--show` for one day in
2026-09 that was never released; use `--show`.

A variable of a pipeline file can be the value of a key of a TOML file, e.g. `[vars] wavelength = { file = "raw/meta.toml", key = "radar_wavelength" }`, the file relative to the working directory (pipeline file contract, still version 1). The file is read when the pipeline file is loaded and again before each step using the variable runs, so an earlier step or pipeline may make it; until it exists, the steps using the variable are planned to run, and they fail if it is still missing when they run. A value that is exactly `"${name}"` is the value of the variable with its type, so a list stays a list (e.g. the dates of `meta.toml`); inside a longer string `${name}` is replaced by its text as before. The step hash holds the values read: a step reruns when a value changes, not when only other keys of the file change. The 05 and 06 examples read the pixel spacings and the radar wavelength from `raw/meta.toml` of `01_load` instead of copies in `[vars]`, and need no `--var` for them. A `[vars]` value that is a TOML number, boolean or list and is the whole value of an argument keeps its type now instead of becoming text, which changes the hash of its steps once; the steps of the examples keep their hashes

A boolean argument given as text, e.g. `cuda = "${gpu}"` in a pipeline file with `--var gpu=false` or with `[vars] gpu = false`, was true whatever the text (Python's `bool` of a non-empty string). Text is `true` or `false` now, in any case, and other text is an error. Booleans written as TOML values (`cuda = false`) and the options of the commands (`--no-cuda`) were right

Image pairs are sorted by reference and then secondary index without duplicates, and every reference index is smaller than its secondary index (data conventions, decision 0047). The commands and pipeline files (`image_pairs` text files, `.npy` files and lists), the viewer (`moraine.cli.view`) and `TempNet` reject other image pairs and name the first wrong pair; the new `moraine.check_image_pairs` checks them. The viewer showed the coherence of another pair for some positions of its sliders with an image pair file in another order, e.g. that of (0, 2) for (0, 1) with the pairs (0, 2), (0, 1), (1, 2), and a pair written (2, 0) as missing. Files made by `moraine image-pairs` are unchanged; the API functions `emcf_pc` and `emperical_co_pc` still take image pairs in any order and direction

The coherence views of `moraine.cli.view` (`show='coh'`, `'coh_abs'`) with `image_pairs` have sliders up to the largest image index of the pairs. They stopped at the secondary image of the last pair, e.g. at image 2 for the pairs (0, 1), (0, 3), (1, 2), and the pair (0, 3) could not be shown

`TempNet` checks that its image pairs link all the images (every image to every other one through a chain of pairs), are sorted by reference and then secondary index without duplicates, and have every reference index smaller than its secondary index. It rejected connected networks such as `[[0, 1], [0, 2], [1, 3], [2, 3]]`, as it only checked that the first pair of every reference image was with the next image, and accepted networks in two parts such as `[[0, 1], [2, 3]]` and duplicate pairs. Its number of images is the largest image index + 1 instead of the secondary index of the last pair + 1: `image_pairs_idx` found the wrong pair in networks whose last pair does not hold the last image, e.g. pair 3 instead of 4 for (1, 2) in `[[0, 1], [0, 3], [0, 4], [0, 5], [1, 2]]`. The errors name the first wrong pair or the images not linked to image 0

`load-gamma-metadata` writes `times` to `meta.toml`: the time of the centre line of every image (UTC, to the microsecond, TOML date-times in the order of `dates`), from `date` and `center_time` of the `*.rslc.par` files; `dates` (YYYYMMDD) do not change. For time axes and corrections that need the time of an acquisition, not only its day (Campi Flegrei: 05:12:13.78 to 05:12:31.89 UTC). The 01 guide no longer lists a heading in `meta.toml`, which was never written.

`ras-pyramid` and `pc-pyramid` start their processes from a forkserver instead of forking the calling process (decision 0046). A fork copies only the thread that calls it, and the locks of the other threads (zarr's I/O thread, numba's threads, ...) stay locked in the child, which can hang; the `DeprecationWarning` "This process is multi-threaded, use of fork() may lead to deadlocks in the child" is gone. The server imports moraine when the first pyramid of a process starts, about 1.4 s; the next pyramids of the process start as fast as before, and the server (about 170 MB) stays until the process ends. A script that calls `ras_pyramid` or `pc_pyramid` needs the `if __name__ == '__main__':` guard, as for the commands with processes or GPUs. `pc-pyramid` shares the indices of the points and cells with its processes through memory mapped files in `TMPDIR` (8 bytes per point and about 4 per cell, removed at the end) instead of the memory of the fork. The pyramids are the same bit for bit. On 10 million points x 16 channels (`method='mean'`, a new process each time) `pc-pyramid` takes 8.8 - 9.0 instead of 7.4 - 7.9 s, with the same memory (6.6 - 8.2 GB for all its processes at the peak). The 14 pyramid steps of the examples on Campi Flegrei, in one process as with `moraine run`, take 21.7 instead of 23.5 - 25.0 s: the first one 2 s longer, the start of the server, the next ones the same or up to 1.2 s faster

The expressions of `math`, `pc-logic-ras` and `pc-logic-pc` are evaluated by moraine (`moraine.api.utils_.expr`) instead of numexpr, which is no longer a dependency, nor pandas (decision 0045). numexpr started its threads when it was imported, as many as `OMP_NUM_THREADS` asks for (128 on the development cluster), in every moraine process, so every later fork of the process, e.g. by the pyramids, was a fork of a multi-threaded process; pandas imports numexpr wherever it is installed, and moraine used it only to list the files of a GAMMA directory and to read the baselines of `base_calc`. `import moraine.cli` starts no threads now (130 before). The syntax is that of numexpr: numbers, the names of the arrays, `+ - * / ** % << >>`, comparisons, `& | ~` and numexpr's elementwise functions; its reductions `sum`, `prod`, `min`, `max`, which gave one result per chunk in `math`, are errors now. The dtype of a result follows numpy's rules: `math` of float32 data with a float constant (e.g. `a*2.5`) writes float32 instead of float64, and `abs` of complex data is real. The seven steps of the examples with an expression give the same outputs bit for bit on Campi Flegrei, in the same time. On 100 million pixels (float64) `math` takes 2.0 instead of 2.4 s for a comparison and 4.1 instead of 5.5 - 7.0 s for `sin(a) * exp(b / 100) / 2`, `pc-logic-ras` 1.2 instead of 1.1 s, with the same memory

New command `load-gamma-bperp`, a step of `examples/01_load.toml`: the perpendicular baseline of every image relative to the reference of the co-registration at every pixel, `raw/bperp.zarr` (nlines, width, nimages) float32 meters, from the orbit state vectors of the `*.rslc.par` files and the positions of the pixels (decision 0044); the 04 example (`pc/pc_bperp.zarr`, (n_points, nimages)) and the 04 tutorials convert it with `ras2pc` to the refined points. Unlike the scene centre values of `meta.toml` it follows the change of the baseline over the scene (about a quarter of the parallel baseline over a Sentinel-1 frame), which the DEM error of decision 0048 needs. It agrees with GAMMA: with the height sensitivity of `phase_sim_orb` to 3e-6 at the same pixel positions, and within 6 mm of `base_calc` at the scene centre (Campi Flegrei). The pixel positions of the 01 step include the offsets of the geocoding `diff_par`, which `phase_sim_orb` does not apply; there B⊥ differs from that of `phase_sim_orb` by up to 3 mm on Campi Flegrei and 16 mm on an ALOS-2 sample (B⊥ = -184 m), 2e-5 and 9e-5 of a DEM error. 5 s for the 981 x 4160 x 92 sample data

`transform` uses `epsg_in` and `epsg_out`: since 2023 it transformed to web mercator from longitude / latitude whatever they were (the default of the examples, 4326 to 3857, was right). It transforms the chunks of `xx_in` in threads of its process (new arguments `n_workers`, `threads_per_worker`, 4 chunks at a time by default) instead of reading the whole arrays and starting a process per CPU core: the `DeprecationWarning` "This process is multi-threaded, use of fork() may lead to deadlocks in the child" is gone, and the memory no longer grows with the data. On 100 million pixels (float64, chunks of 1000 x 1000) it takes 0.7 instead of 5.1 GB and 6.0 instead of 7.8 s (2.1 s with 16 threads), on Campi Flegrei 0.26 instead of 2.0 s; the values are the same bit for bit. It checks that `yy_in` has the shape of `xx_in` and that the outputs are not the inputs, and the help says that the web mercator y is north (it said south)

`HilbertRtree` (the point queries of `moraine.cli.view`) can be pickled: pickling set the search structure of the tree to None, in the tree and in its copy, and both then failed with an AttributeError. The search of the tree is compiled with numba: 0.016 instead of 1.4 ms per query on 8.7 million points; the results are the same

The DS step on the CPU no longer calls BLAS or LAPACK inside numba's parallel loops (decision 0043): the coherence of point clouds (`emperical_co_pc`, `emperical-co-pc`) computes the upper triangle of the coherence matrices with its own register blocked kernel, the EMI phase linking (`emi`, `emi`) uses the algorithm of the GPU kernel (decision 0031), and `emperical-co-emi-temp-coh-pc` both. A threaded BLAS (MKL with its OpenMP runtime) called from numba's threads oversubscribed the cores and made any later fork of the process hang, e.g. at the first pyramid after the DS step of a pipeline with `cuda = false`; the process wide limit of the BLAS threads and the dependency `threadpoolctl` are gone. On one core the coherence is 1.6 - 2.1 times faster (69 instead of 128 µs per point for 92 images and 7 x 27 windows) and the EMI 1.5 - 2.1 times (432 instead of 801 µs per point for 92 images); on 128 cores both are faster too, and the phase linking step of the Campi Flegrei example on the CPU takes 19 instead of 23.5 s. Results change by float32 rounding: the coherence by at most 9e-7, the EMI phase by about 4e-5 rad. Where the two smallest eigenvalues of the EMI matrix are close, the new phase is closer to a float64 EMI than the old one: on the sample data the phase of 0.06 % of the candidates, all of low temporal coherence, changes by more than 0.01 rad, with a median error against float64 of 0.004 instead of 0.015 rad; the DS selected are the same. A point with a non-finite coherence gets NaN phase on the CPU, as on the GPU, instead of meaningless values (with the regularization) or an error (without)

The manual has a Theory section with a page, in English and Chinese, on the principle of EMCF unwrapping: unwrapping as one problem over all points and images with its costs on the spatial gradients of the interferograms, why that problem is no minimum cost flow, the time step and the space step of EMCF as two relaxations of it and the phase closure correction as the way back to consistent image phases. Formulas in the manual are LaTeX, typeset in the browser by MathJax from the jsdelivr CDN (decision 0042)

The API modules are grouped by processing stage (decision 0041): the internal utilities in `moraine.api.utils_` (`jit`, `device`, `chunk`, `coord`, `gamma_io`), the foundations `moraine.api.pc` (`index`, `sets`, `raster`, `rtree`), `tnet`, `polygon` and `slc` (`rslc2amp`, `calamp`, `intf`, `multi_look`), the stages `ps`, `ds` (`shp`, `co`, `pl`), `dl` (`model`, `raster`, `pc`), `pqm`, `unwrap` and `ts`. The names of `moraine.*` and `moraine.cli.*`, the commands and the data formats do not change; code that imports modules of `moraine.api` does (`moraine.api.co` -> `moraine.api.ds.co`, `moraine.api.rtree` -> `moraine.api.pc.rtree`, `moraine.api.chunk_` -> `moraine.api.utils_.chunk`, ...), and `moraine.*` no longer holds module objects (`mr.co`, `mr.gamma`). The manual has one API page per stage or foundation

The 05 example unwraps with EMCF on the network of every image with the next three (270 interferograms of 92 images) and corrects the unwrapping errors by phase closure: it gives the unwrapped phase of every image (`unw/pc_ts.zarr`), the misclosure and change fractions and the regions of the points, as the Campi Flegrei tutorial did already (decision 0048; `unw/pc_unw.zarr` holds the 270 interferograms of the network instead of the 91 sequential ones). The guide describes the sequential interferograms with `mcf-pc` as an alternative. New example `06_products.toml` with its guide and the Campi Flegrei tutorial `06_products.ipynb`: the image phases relative to a reference area (`math` mask of a longitude / latitude box, or `polygon-mask`), `pc-reference`, `pc-disp`; on the sample data Pozzuoli rose 255 mm along the line of sight from 2019-01-02 to 2021-12-29 relative to a box in Naples

New command `pc-disp` (array function `moraine.pc_disp`): line of sight displacement in millimeters from the unwrapped phase of point clouds, `1000 * wavelength / (4 pi)` millimeters per radian (Sentinel-1: 4.41 mm), positive towards the satellite; the radar wavelength in meters is an argument (`radar_wavelength` of the metadata). Displacements are float32 millimeters and velocities millimeters per year everywhere (data conventions, decision 0048)

New command `pc-reference` (module `moraine.cli.ts`, array function `moraine.pc_reference`): point cloud data relative to a reference, e.g. the image phases of `unwrap-correct-closure-pc` relative to a stable area. From every image the median of the values of the reference points of a bool mask (e.g. from `polygon-mask`) is subtracted, optionally their mean or the value of one point (e.g. the point of a double click on a map); the median is not moved by a few reference points with unwrapping errors. It is the first step of the deformation products of decision 0040: displacements in millimeters (positive towards the satellite), the DEM error with a quadratic deformation model, the residual RMS of every image and the velocity in millimeters per year follow

moraine requires zarr 3.4.1 or later on Python 3.12 and later: zarr 3.4.1 writes chunks about 2 times faster than the versions before in its own code (on a RAM disk; on the Lustre file system of the development cluster the gain is within the run-to-run variation of the pipelines). Arrays stay one file per chunk: zarr v3 sharding was measured slower for every access pattern of moraine on Lustre (reads per block 2-3 times, tile reads of the viewer 2-5 times, writes per image 13 times slower) and fewer files was its only gain (decision 0039)

The manual is back, at https://kanglcn.github.io/moraine/ (decision 0037, superseding 0004): a MkDocs Material website in English and Chinese built by `mkdocs build --strict` from the docstrings (Python API reference, one page per `moraine.api` module with examples that run at build time), the command registry (command line reference, one page per `moraine.cli` module with the argument tables of `--help` and the steps of `examples/*.toml` that use each command), the markdown of `docs/` (workflows, contracts, decisions, development, roadmap), the Campi Flegrei tutorial notebooks (text and code) and a recorded session of an AI agent processing the Campi Flegrei data set. `pip install -e '.[docs]'` installs the tools (new optional dependency group `docs`); the CI builds the site on every push and deploys `main` to the `gh-pages` branch

The sample data set of the examples and the workflow guides is Campi Flegrei (decision 0038, superseding the data set of 0009): the `[vars]` defaults of `examples/*.toml` (reference 20200707, geocoding prefix 20200707, shape 981 x 4160, pixel spacings 2.329562 m and 13.9516 m) and the expected results, run times and figures of `docs/workflows/` come from a run of the five pipelines on it (2026-10-08); the tests keep using `data/gamma`

The 04 example merges the DS before the PS candidates (`pc-union` keeps the data of its first input for a point in both): a point that is a DS and a PS candidate now goes into the refinement with its phase linked history instead of the raw phase of its pixel. On the sample data 29 % of the DS are PS candidates too; with the raw phase 10 % of them passed the n2ft refinement, with the linked phase 91 % (Campi Flegrei: 23 % of the DS, 1 % -> 99.9 %), so the refined points are 477 440 instead of 352 482 (Campi Flegrei 241 064 instead of 223 847) with the same share of good points among the others. The tutorials of Campi Flegrei and Xinpu merge in the same order

The 03 example selects the DS with a weighted temporal coherence of at least 0.85 instead of 0.9 (`t_coh_w_min`): measured against the n2ft refinement, the quality of the DS rises with the weighted temporal coherence all the way to 1 (sample data: 69 % of the points between 0.85 and 0.9 pass the refinement, 83 % between 0.9 and 0.95, 87 % above), so the lower threshold adds points of a quality the refinement sorts out; the refined points of the sample data are 549 341 instead of 477 440. `alpha` of `shp-test` stays 0.05: a larger value loses points without a cleaner phase history (0.2: 82 % instead of 88 % pass the refinement). With about 90 images the SHP window should be larger: the Campi Flegrei tutorial uses `az_half_win = 3`, `r_half_win = 13` (7 x 27 pixels, about 100 m x 60 m on the ground) with at least 80 SHPs, which doubles the DS at the same quality (167 007 instead of 77 295 with `t_coh_w_min` 0.85)

`moraine.cli.view(..., terrain=True)` shows web mercator layers in 3D over the terrain in a notebook (decision 0036): the layers and the satellite base map are draped over the terrain of public elevation tiles (AWS Terrain Tiles, heights of about 30 m up to zoom level 15, fetched by the browser like the base map, no key), the right mouse button (or ctrl + drag) tilts and rotates the view, which zooms two levels further than the 2D map, the cursor shows the height of the terrain with the values, and the clicked point, the reference and the polygons are shown on the terrain (polygons are drawn on 2D maps). Another service of Terrarium encoded tiles can be given as a URL template; beyond its last zoom level the terrain of a tile is interpolated from its parent tile, so that the meshes and the textures draped over them follow the zoom of the view. The base map of the 3D views is Esri's satellite imagery: its tiles may be read by the GPU, which CARTO and OpenStreetMap refuse. `moraine view --terrain` writes notebooks of such maps. The 3D view loads deck.gl from the jsdelivr CDN, for 3D views only; the 2D maps are unchanged and `.png` stays the 2D image

The 04 example keeps, for the refined points, their longitude, latitude and temporal coherence (`pc/pc_lon`, `pc_lat`, `pc_temp_coh`) and takes their height, look vector and slant range from the rasters of 01 (`pc/pc_hgt`, `pc_theta`, `pc_phi`, `pc_range`, new step `geometry`): the inputs of the deformation products

## 0.10.0

`ras-pyramid` and `pc-pyramid` have a `method`: the levels of a pyramid are the mean of the blocks of the data (`method = "mean"`: nan left out, complex data averaged as complex numbers, integer and boolean data as float32 levels) or, as before and by default, every 2nd pixel (`decimate`) / the first point of each block (`first`). The mean is a multilook, so the whole scene of a mean pyramid shows the fringes of a phase history or of filtered interferograms and the smooth values of coherences, counts and unwrapped phases, where a decimated one shows speckle. It is right for real values and for phases relative to a reference image, not for the SLC pixels of an rslc stack (the scatterer phases of neighbouring pixels differ), so the rslc pyramid stays decimated while the other pyramids of the example pipelines are made with `method = "mean"`, and the 02 example builds a mean pyramid of the n2f interferograms to check the fringes of the whole scene (decision 0035). The marker of a pyramid records the `method`, `moraine info` reports it. Bug fixed on the way: the cells without points of the pyramid of an integer point cloud (e.g. `n_components`) held 0 instead of nan and were drawn as the value 0; the cells of integer and boolean point clouds are float32 now, nan where empty

`ras-pyramid` reads the raster in bands of `rows` lines (a power of 2, default 1024) instead of a whole channel per process, so that its memory is bounded for any raster size: a process needs about 1 GB plus 3 x rows x width x itemsize bytes (an 8000 x 8000 complex64 raster: 1.4 GB with the default, 2.9 GB for a whole channel before). The pyramid is the same bit for bit

`ras-pyramid` and `pc-pyramid` compute the statistics of all the data while they build the pyramid and store them in it (the marker of `0.zarr`, and per image or channel in `stats.zarr`): `moraine info` and the colour range of `moraine.cli.view` are exact (nan fraction, minimum, maximum, mean and standard deviation of all the values, percentiles of a regular sample of 8 million values) and instant instead of being computed from a coarse level at every call (0.3 s for the Campi Flegrei rslc pyramid); `info` also names the images of a stack that are all nan or constant. The statistics of pyramids made before still come from a coarse level
The probes of the maps of `moraine.cli.view` (the values under the cursor, the clicked pixel or point) give what is drawn at the zoom shown: for rasters the value of the cell of the pyramid level on screen (before: the full resolution pixel under the cursor, which is not what the colour shows at coarse levels), for point clouds the point of that cell and its value (before: the nearest point within 4 screen pixels, found with a bounding box tree built from all coordinates at the first probe; the tree is now used only where the points are drawn one by one)

`pc-pyramid` saves the bounding box tree of the points (`rtree.zarr`) and the views read it: the first zoom to single points, or the first probe of a point, no longer builds the tree from all coordinates (0.2 s per million points, several seconds more when the numba cache is cold). Pyramids made before get the tree built as before
The maps of `moraine.cli.view` take the width of the notebook (at most 700 pixels high) with the aspect of the scene instead of a fixed 900 x 700 frame, `view(..., size=(width, height))` sets their size, and the lower right corner of a map can be dragged to resize it. Zooming is continuous: the scene fills the map at the start (before, the zoom was a power of 2 and the scene took 50 - 100 % of the frame)

Changing the image of a stack with a slider of `moraine.cli.view` no longer blanks the map until the new tiles arrive: the new tiles are drawn over the old ones, which stay until all are in; and only the layers that depend on the moved slider are redrawn (an amplitude background under a stack, or a point cloud without that slider, is not requested again)
The tiles of `moraine.cli.view` are sent to the browser as 8 bit palette PNGs (255 colours and a transparent index) instead of RGBA PNGs: a 256 x 256 tile of an interferogram is 66 instead of 206 kB and is encoded in 1.5 instead of 8.9 ms (Campi Flegrei rslc pyramid, one of about 15 tiles on screen), so panning and changing the image are faster over a slow connection. The colours have 255 instead of 256 levels (a change of at most one level); `render` of a layer gives the palette indices (uint8) instead of RGBA, `colorize` is unchanged. nan values stay transparent when the colour limits are equal
Wrong arguments are reported with the argument, the expected shape and the actual one (`rslc must have 3 dimensions (nlines, width, nimages), got shape (4, 5)`, `give one path or a list of paths for all of ras, pc: ras is a list, pc is a path`, `idx must be sorted and unique`, ...) instead of a bare `AssertionError`; the checks run with `python -O` too, which drops asserts. The commands check their inputs before they create outputs. Spelling in messages and help texts fixed (`dimentation`, `hypothetic test`, `implented`, `Homogenious`)

`bool2gix` wrote the grid index as a bool array (every index 1): it writes the integer index now; the command has a test

The help of a list argument that is not a list of paths shows `STR` instead of `PATH` (`emcf-pc --dates STR [STR ...]`)

`n2f` runs its network in half precision (float16) on the GPU (the command with `cuda`, the API with a cupy input), weights and activations in the channels last layout of the tensor core kernels; the output is normalized again in float32, so the amplitude stays 1. An A100 filters a (1000, 1000) processing chunk in 12 instead of 21 ms, the activations take half the memory; the `n2f` command on Campi Flegrei (981 x 4160 pixels, 91 image pairs) takes 18 instead of 22 s from the start of the workers to the end (the rest reads the rslc and writes the interferograms), the `n2f` step of the 02 pipeline 18 instead of 21 s on Campi Flegrei and 9.3 instead of 9.6 s on the sample data, where the step is mostly its fixed costs. With the same input the phases differ from the TF32 convolutions used before by 4e-4 rad for the typical pixel, by 3e-3 rad (Campi Flegrei) to 8e-3 rad (sample data) for 99 % of the pixels and up to 0.3 rad (3 rad on the sample data) at single pixels of noise; the TF32 model was itself off strict float32 by 1.6e-3 and 3.4e-3 rad for 99 % of the pixels. The PS candidates of the 02 pipeline change by about 0.1 %: on Campi Flegrei 587 of 530 000 candidates of the temporal coherence are lost and 574 gained, the same order as between two runs of the same code (526 and 537), which give a random phase to the pixels without data. The CPU keeps float32, `n2fs3d` keeps float32 (TF32 on the GPU)

The worker processes of the commands (the GPU workers, and the CPU workers with `processes`) read the chunks of the next task while a task runs: the main process sends one task more than a worker runs at a time, and the worker reads its inputs before handing it to the task threads. A worker holds the inputs of one task more. The steps bound by reading gain the overlap: `shp-test` on Campi Flegrei 11.1 instead of 12.6 s, `temp-coh` on the GPU 11.1 instead of 12.0 s; steps bound by computing (the phase linking) or by reading alone (`amp-disp`) do not change; identical results. The GPU workers keep one task at a time: numba loads a kernel wrongly when two threads launch it for the first time at once

A number given to a command as text that is not one, e.g. an empty `--var NAME=` substituted into a pipeline step, is reported as such when the arguments are read (`mcf-pc: argument range_pixel_spacing = '' is not a number`) instead of failing inside the command with `could not convert string to float`

`temp-coh` (command and API) checks that the interferograms and the rslc have the same points or pixels and that the image pairs fit them, and names the likely cause (`intf` and `rslc` swapped); before, swapped inputs indexed outside the arrays and the GPU reported an illegal address

`load-gamma-flatten-rslc` failed with a numba typing error since the commands run their tasks through the executor: the numba decorator had moved from the flattening loop to the task that reads the GAMMA files and writes the zarr

The point cloud commands (`ras2pc`, `ras2pc-ras-chunk`, `pc2ras`, `pc-concat`, `pc-sort`, `pc-union`, `pc-intersect`, `pc-diff`, `pc-select-data`, `data-reduce`) run 4 threads by default instead of 1: their tasks are a few zarr chunk operations per channel, each a round trip to zarr's event loop of about 5 ms, and the threads overlap them. Campi Flegrei commands: `pc-union` 4 instead of 17 s, `pc-select-data` 3 instead of 11 s, `ras2pc` 4 instead of 15 s, `pc-concat` 5 instead of 13 s (wall time, the old numbers with a cold file cache); the same results. `threads_per_worker` still sets it

`shp-test` selects the SHPs in the same pass as the test: its outputs are now `is_shp` and `shp_num` (with `alpha`, default 0.05), what `select-shp` computes from the p values, and the p values are an optional output `pvalue` after the window sizes in the argument order (`shp_test(rslc, is_shp, shp_num, az_half_win, r_half_win, alpha=0.05, pvalue=None, ...)`). The 03 example no longer writes the p values (2 GB for the sample data) nor runs `select-shp`, which stays for p values kept with `pvalue`. `shp_test` + `select_shp` of the 03 pipeline: 13 instead of 31 s on the sample data, 20 instead of 29 s on Campi Flegrei (A100); the same SHPs

The window arrays of the SHP test (`shp-test` p values, `select-shp` SHP flags, both `(nlines, width, az_win, r_win)`, and the point windows of `ras2pc-ras-chunk`, `(n_points, az_win, r_win)`) are chunked with the whole window of a pixel in one chunk instead of one window cell per chunk (decision 0032): every block was written and read through 121 chunk operations for an 11 x 11 window. Campi Flegrei (981 x 4160 pixels, 92 images): `select-shp` 8.5 instead of 19 s, `ras2pc-ras-chunk` of the SHP flags 2.2 instead of 4.6 s; sample data (2500 x 1834, 17 images): 12 instead of 10 s and 3.4 instead of 9.3 s (a block of p values is now one 484 MB chunk, decompressed by one thread). The values are the same, arrays with the old chunks are still read, and `pc-concat` keeps the layout of its input

The example pipelines run `amp-disp` and `temp-coh` on the CPU (`cuda = false` in their steps): the commands read the stack once and reduce it, and starting a GPU worker costs more than the GPU saves (Campi Flegrei, 981 x 4160 x 92: the `amp-disp` command takes 7 instead of 15 s, `temp-coh` 9 instead of 16 s; the results differ by 1e-6). The GPU versions stay

rmm is no longer used (decision 0034): the GPU workers allocate through cupy's own memory pool and torch through its own caching allocator, nothing is reserved; the commands lose `rmm_pool_size` (pipeline files that set it fail with an unknown argument; the `rmm_pool_size` of `n2ft` described below is gone with it). On Campi Flegrei (A100) every step takes the same time with and without the rmm pool, and `n2ft --compile` tunes its kernels in every case. (`n2f` without a pool had torch allocating through rmm's plain cudaMalloc / cudaFree, 3 times slower: 72 instead of 23 s.) A worker process of a command that dies without reporting (killed, a crash in a kernel, a script without the `if __name__ == '__main__'` guard that `spawn` needs) is an error naming the worker and its exit code; before, the command waited for it without end

dask is no longer a dependency (decision 0034): the commands run their tasks with moraine's own workers, threads of the command's process (CPU) or processes started with `spawn`, one per GPU of `CUDA_VISIBLE_DEVICES` (`cuda`), allocating from cupy's memory pool. dask-cuda is no longer needed for the GPU; `psutil` is a dependency of its own. Breaking: the commands lose `**dask_cluster_arg`, so pipeline files with dask options in `[step.kw]` (e.g. `memory_limit`) fail with "unknown worker arguments"; `moraine.cli.dask_from_zarr`, `dask_from_zarr_overlap` and `dask_to_zarr` are removed and the zarr helpers (`parallel_read_zarr`, `parallel_write_zarr`, `ZarrDir`) live in `moraine.cli.zarr_`. A GPU command starts its workers in 2 to 3 s instead of 4 to 7 s and stops them at once; the pipelines 02 to 05 of Campi Flegrei on one A100 take 155 instead of 178 s (`amp-disp` 6 instead of 11 s, `shp-test` 16 instead of 20, the fused DS step 21 instead of 25, `pc-union` 4 instead of 7)

The commands run their work through `moraine.cli.executor` (decision 0033): a task is a plain function on chunks of zarr arrays (`Chunk`, `chunk_task`), run by an `Executor` in threads, processes or one process per GPU, instead of a dask array graph built by hand in every command. The results are the same (checked bit for bit on a crop of the sample data and on Campi Flegrei); the progress is logged at every tenth of the tasks instead of a progress bar, and the steps are faster without the graph (Campi Flegrei on one A100: 03_ds 109 -> 71 s, phase linking 51 -> 25 s). Output chunks are the chunk size given, no longer clipped to the array shape (e.g. (1000, 1000) instead of (981, 1000) for a raster of 981 lines). `math` writes the dtype of its expression (before: always float64, which dropped the imaginary part of complex results); `temp-coh` accepts an integer chunk size for point clouds (it failed before). `moraine.cli.dask_from_zarr`, `dask_from_zarr_overlap` and `dask_to_zarr` are no longer used by the commands

`pc-pyramid` and `ras-pyramid` render the channels in 8 forked processes (`n_workers`) instead of a dask cluster of one worker with 2 threads: the work per channel is Python code that threads cannot share, and the cluster took longer to start than the rendering. Campi Flegrei on an A100 node: the pyramid of 223 890 points x 92 images takes 6 instead of 25 s, of the 981 x 4160 x 92 rslc 8 instead of 28 s, of one 981 x 4160 raster 4 instead of 9 s; the pyramids are identical. The arguments `processes`, `threads_per_worker` and the dask cluster arguments of the two commands are gone: remove them from pipeline files that set them

The batch norm layers of the loaded `n2f` and `n2fs3d` models are folded into their convolutions (`fold_batch_norms` of the UNet): the model runs 17 % faster on an A100 (981 x 4160 pixels: 86 instead of 104 ms per interferogram); the results change by rounding (float32 up to 3e-5, typically 2e-4 rad with the TF32 convolutions of the GPU)

`n2f` (command) filters one output chunk of the raster with all image pairs per task instead of one image pair of the whole raster: the rslc of a processing chunk is read once for all pairs, the output chunk is written once, and the filtered interferograms stay on the GPU until the chunk is done. On 981 x 4160 Campi Flegrei pixels with 91 image pairs the computing takes 19 instead of 29 s on an A100 (command 31 instead of 39 s); the results are the same up to rounding and the random phase given to pixels without data. The processing chunks (`chunks`, with `depths` of overlap) are cut at the output chunks (`out_chunks`); a task holds the rslc of one processing chunk for all images and the filtered output chunk (8 bytes per pixel and image / image pair), on the GPU with `cuda`

`n2ft --compile` failed in the GPU workers when torch.compile tuned its kernels for the first time on a machine (`CUDAPluggableAllocator does not yet support getDeviceStats`): torch allocated from the rmm pool, which has no memory statistics. The command no longer makes an rmm pool by default (`rmm_pool_size=None`, the model allocates with torch); with a pool, the compiled model runs without the kernel tuning (about 2 times slower)

A model call of `n2ft` (API and command) filters as many interferograms of a processing chunk as a fifth of the GPU memory holds (about 8 kB per point and interferogram; 200 000 point-interferograms on the CPU as before) instead of 200 000 point-interferograms: more work per kernel. On an 80 GB A100 the eager model takes 0.24 instead of 0.35 µs per point and interferogram; the `n2ft` step of the 04 pipeline takes 29 instead of 37 s on Campi Flegrei (590 667 points, 91 pairs) and 17 instead of 19 s on the sample data; the phases change by rounding (at most 1.8e-4 rad)

The batch norm layers of the loaded `n2ft` model are replaced by the per channel affine function they compute in evaluation mode (`fold_batch_norms`): the eager model runs 8 % faster on an A100 (200 000 Campi Flegrei points x 91 pairs: 7.0 instead of 7.6 s), and the compiled model no longer compiles again (34 s each time) when the batch of interferograms crosses a size threshold of the cuDNN batch norm kernels; the phases change by rounding (at most 1.8e-4 rad)

The neighbour searches of the `n2ft` structure (16 and 3 nearest neighbours at the 4 sampling levels of a processing chunk) run in 8 threads instead of one per core: the structure of a 23 000-point chunk takes 70 instead of 190 ms on a 128-core machine (the queries 21 instead of 120 ms). It runs in parallel to the model, so the filtering only gets faster where the model is faster than the structure (`compile`, or a slow CPU)

`n2ft` with `compile` compiled the model a second time (14 s) when the interferograms of a processing chunk did not divide into its batches and the last batch was a single interferogram (e.g. 91 interferograms in batches of 9): the batches of a chunk are now as equal as possible and never a single interferogram, and the model sees the same tensor layout for every batch size, so the model is compiled once per process; on 590 667 Campi Flegrei points with 91 image pairs the compiled model takes 2.7 instead of 8.2 s per 200 000 points after its compilation

The halo search of `n2ft` (command and API: the k nearest neighbours of the points of every processing chunk) queries one KD-tree of all points in 32 threads instead of building a tree per chunk in joblib processes: 0.5 instead of 7.5 s for the 590 667 Campi Flegrei points (30 chunks) in the command, and 6 instead of 11 s for 10 million points; the main process needs 16 x `k` x `chunks` bytes per thread (41 MB by default). The `n2ft` step of the 04 pipeline takes 37 instead of 42 s on Campi Flegrei and 19 instead of 29 s on the sample data (A100). The halos are now exactly the nearest neighbours: before, the halo of a chunk was estimated from the k-th neighbour distances of its border points and could miss some (sample data: 15 of the 1.2 million halo points, in 6 of 50 chunks), and since the filter sees the whole chunk, the phases of those chunks change (p99 0.1 rad, refined points 352 433 instead of 352 434); on Campi Flegrei nothing changes. joblib is no longer a dependency

`n2ft` (API and command) filters several interferograms of the same points in one model call (up to 200 000 point-interferograms, about 1.6 GB of GPU memory), the command filters all image pairs of a processing chunk at once instead of one pair at a time, the sampling and neighbour structure and the phasors of the next two processing chunks are prepared in threads while the model filters the current one, and the phasors are normalized on the GPU: on 590 667 Campi Flegrei points with 91 image pairs the `n2ft` step takes 42 instead of 69 s on an A100 (sample data: 29 instead of 38 s); the phases differ by rounding (at most 1.4e-4 rad) and the refined points are the same. The command has a `compile` option like the API: the model is compiled with torch.compile in every worker (15-40 s once per worker, less when torch has cached it) and then runs about 3 times faster; by default (`compile` not given) it is compiled when points times image pairs is at least 1e8, which is where the compilation pays off (not for Campi Flegrei with 5.4e7, where the compiled command is slower); the command logs the choice

`emperical_co_emi_temp_coh_pc` (API and command) processes as many points at once as 1 GiB of coherence matrices hold instead of 1000: thousands of small GPU operations per batch made the command slow for few images. On the sample data (17 images, 4.1 M candidates) the command takes 41 instead of 75 s on an A100 and 28 instead of 42 s on the CPU; with 92 images the batch is about 32 000 points and a point takes 25 instead of 28 µs on the GPU. A task holds up to about 2 GiB (the coherence matrices and, on the GPU, the samples of their estimation; CPU peak 4.7 instead of 2.9 GB with the default 2 threads on the sample); `batch_size` still sets the number of points

The GPU kernels are cached on disk like the CPU functions (decision 0029): the first GPU `emi` or `emperical-co-emi-temp-coh-pc` of a process (every pipeline step, every dask worker) no longer compiles the EMI kernel for 15 s, it loads it in about 0.5 s; the other GPU kernels save 0.3-0.9 s each

The GPU `emi` chooses its block size (128, 256 or 512 threads) by the number of images: the size whose blocks fit the most times into a multiprocessor. With many images only one block fits and a wider block divides the work of a step among more warps: on an A100 per point 13 instead of 14 µs for 128 images (128 CPU cores 24 µs), 26 instead of 36 µs for 150 images (CPU 26 µs), 48 instead of 67 µs for 196 images (CPU 54 µs); up to about 100 images nothing changes

The GPU `emi` gave a wrong phase history (errors up to π: the second eigenvector) for rare points: when a pivot of the Sturm sequence of its eigenvalue search rounded to exactly 0, it was counted as non-negative but used as a negative pivot (2 of the 4.1 M DS candidates of the sample data). The pivot is now replaced before it is counted, as in LAPACK

The GPU kernel of `emi` is 2.1-2.5 times faster: on an A100 4.7 instead of 10.2 µs per point for 92 images (128 CPU cores: 11 µs), 2.1 instead of 5.1 µs for 60 images, 14 instead of 31 µs for 128 images (CPU 24 µs), 36 instead of 79 µs for 150 images (CPU 26 µs), 67 instead of 141 µs for 196 images (CPU 54 µs). The phases differ from before by float32 rounding (max phase difference to the float64 EMI on 2000 Campi Flegrei DS candidates, 92 images: p99 2.5e-4 instead of 3.3e-4 rad, max 1.1e-3 instead of 2.7e-3; CPU 2.7e-4 / 1.1e-3). The loops are controlled with 32-bit integers, the loops over the triangle of the matrices have a uniform trip count, the inverse is swept four pivots at a time, the matrix-vector products use 2 / 4 threads per row for small trailing blocks, and the kernel is compiled with at most 72 registers. The fused command `emperical-co-emi-temp-coh-pc` takes 30 instead of 36 µs per point on 20 000 Campi Flegrei candidates (92 images, batch 1000)

`select_shp` (command `select-shp`) selected the wrong pixels: it kept the pixels whose KS p value is below `p_max`, i.e. those whose amplitude distribution differs significantly from the centre pixel, so the DS candidates were mostly bright or dark pixels among different neighbours and their coherence was dominated by a few bright pixels (patchy phase in low coherence interferograms). The SHPs are now the pixels whose p value is at least the significance level, and the argument `p_max` is renamed `alpha` (default 0.05; a larger value keeps fewer SHPs). Pipeline files and scripts with `p_max` must change it to `alpha`. The KS p value of identical samples (the centre pixel itself) is now 1 instead of 0. Every result from `select-shp` on needs to be recomputed

`emi` (also in the commands `emi` and `emperical-co-emi-temp-coh-pc`) with the default `regularize=True` runs in a numba.cuda kernel on the GPU instead of cupy (decision 0031): on 20 000 Campi Flegrei DS candidates (92 images) on an A100 10 instead of 43 µs per point, and no GPU memory beyond the input and output instead of 445 kB per point (8.5 GiB for 20 000 points); the fused command takes 39 instead of 72 µs per point (batch 1000) and 35 instead of 68 µs with batches of 10 000 points, which need 2.0 instead of 6.0 GiB. The phases are closer to the CPU (max difference per point p99 3e-4 instead of 2e-3 rad); on the sample data the selected DS do not change. With 30 or fewer images the speed is about the same as before (10 images: 0.5 instead of 0.2 µs). With many images the GPU slows down faster than the CPU (128 images 31 µs, 196 images 132 µs per point; 128 CPU cores: 24, 54): see the 03 guide. `regularize=False` and more than 198 images (A100) still use cupy

With numba-cuda, GPU kernels failed to compile when the python of a conda environment was run without activating it (libnvvm not found: e.g. scripts, batch jobs or the pre-commit hook calling the python by its path); moraine now sets `CUDA_HOME` to that environment when neither `CUDA_HOME`, `CUDA_PATH` nor `CONDA_PREFIX` is set

`numba-cuda` (NVIDIA) is a GPU dependency, installed with conda like cupy (README): the GPU kernels are numba.cuda kernels (decision 0030), and it starts them about 4 times faster than the deprecated CUDA target built into numba (110 instead of 450 us per launch)

No cupy ElementwiseKernel is left; the GPU kernels are numba.cuda kernels or cupy matrix products. `temp_coh` (one warp per point) takes 1.8 instead of 7.9 ms for 981 x 1000 points and 91 image pairs on an A100, `amp_disp` (one warp per pixel) 1.7 instead of 2.2 ms for 981 x 1000 x 92, `emperical_co` 9 instead of 64 ms for 100 x 100 x 92; the small per pixel kernels of `n2f` / `n2fs3d` and `ad_intf_pc` take 0.1-1 ms more per call, the launch overhead of numba.cuda. The results are the same, or differ by float32 rounding; `emperical_co` ignores `block_size`

Compiled numba functions are cached on disk, in a directory named after a hash of the moraine sources (`~/.cache/moraine/numba/`, decision 0029): the first call in a process takes 0.4 instead of 11 s for the fused DS step and 0.2 instead of 5 s for the SHP test, once a version of the code has run. The functions that used numba's own cache (unwrapping, chunking, amplitude) could keep old machine code after a change of another file; they use the new cache too

`ks_test` (command `shp-test`) looks the p value up in a table of the n + 1 possible KS statistics and uses the symmetry of the test: 2.2 times faster on the CPU (300 x 1000 pixels, 92 images, 11 x 11 window: 158 instead of 344 ms), the same p values bit for bit; on the GPU a numba.cuda kernel replaces the cupy kernels (43 instead of 53 ms) and the results are now the same as on the CPU (they differed by up to 2e-7). With `return_dist` the CPU left `dist` uninitialized where the other pixel is nan; it is nan there now

`emperical_co_pc` (also in `emperical-co-pc` and `emperical-co-emi-temp-coh-pc`) computes the coherence of all image pairs of a point from one matrix product of its SHP samples: on 20 000 Campi Flegrei DS candidates (92 images, 4186 pairs) 2.0 instead of 37 µs per point on an A100 and 2.8 instead of 13 µs on 128 CPU cores; the fused command takes 73 instead of 258 µs per point on the GPU and 30 instead of 45 µs on the CPU. The GPU uses up to 1 GiB more memory. The coherence changes by float32 rounding (at most 2e-6), the DS selected on that sample do not change; `block_size` has no effect any more

`n2ft` (command) filters one output chunk of points with all image pairs per task instead of all points per image pair: the sampling and neighbour structure of every processing chunk is computed once instead of once per image pair, and a worker holds the rslc of its chunk instead of whole images. 531 k points (Campi Flegrei PS candidates) on one A100: 62 s instead of 438 s for 91 image pairs, worker peak memory 1.4 instead of 2.8 GB; on the CPU 289 s instead of 351 s for 10 image pairs. 10 million points, 2 image pairs: 125 s instead of 200 s, worker 1.4 instead of 2.3 GB, main process 1.1 instead of 1.2 GB. The results are identical; the processing chunks no longer cross the output chunks, and when `chunks` divides `out_chunks` (as in the examples) they are the same as before

Errors of the parallel zarr reads and writes of the commands (e.g. a corrupted chunk, a read-only output) are raised; before, a failed read returned uninitialized values and a failed write was ignored

`pc_union`, `pc_intersect` and `pc_diff` (commands `pc-union`, `pc-intersect`, `pc-diff`, `pc-select-data`) check that the indices are sorted and without duplicates, as `docs/contracts/data.md` requires: the check let unsorted indices through (`pc_union` then merged them wrongly) and rejected point clouds of zero or one point

`temp_coh` on the CPU no longer normalizes the arrays passed to it (`intf`, `rslc`) in place; the results are the same

`n2f` and `n2fs3d` no longer change the interferogram passed to them (pixels with an amplitude below 1e-30, no data in GAMMA files, were set to NaN in place); the results are the same

`examples/03_ds.toml` selects the DS by the connectivity of the coherent image pairs (`n_components == 1`) and the weighted temporal coherence (`t_coh_w_min`, 0.9) instead of the plain temporal coherence >= 0.8 (decision 0028, `docs/workflows/03_ds.md`): `ds_temp_coh(..., n_looks=...)` also returns `n_components`, the number of connected components of the graph of the images whose edges are the coherent image pairs (`alpha`, default 1e-3, is the probability that a point without any coherent pair has all images connected); the commands `ds-temp-coh` and `emperical-co-emi-temp-coh-pc` get the output `n_components` / `n_components_dir` and the input `alpha`. Breaking: the weighted outputs of `ds_temp_coh` and `emperical_co_emi_temp_coh_pc` have one more element. The weighted value is higher than the plain one, so 0.8 would keep too many points; on the sample data the selection is a little looser than the plain 0.8. The tutorials follow in a separate change.

`emi` on the CPU (also inside `emperical-co-emi-temp-coh-pc`) was about 2·10⁴ times slower than it should be on many-core machines: the multithreaded BLAS (MKL, OpenBLAS) started its own threads in every call from the numba threads (128 x 128 threads on 128 cores; 187 ms instead of 7.6 µs per point for 60 images). Its threads are now limited to one while the kernel runs (new dependency `threadpoolctl`). The kernel also computes only the smallest eigenpair (LAPACK `cheevr`) instead of all: 1.5-1.8 times faster, 3.4-5 µs per point for 60 images, 8-12 µs for 92 images on 128 cores; the phase histories change only by float32 rounding

Faster CPU kernels of decisions 0024 and 0025: `ds_temp_coh` 1.6-3 times (real arithmetic; 100 000 points x 4186 image pairs: 46 instead of 86 ms), the effective number of looks of the SHP sets 30-95 times (pair counts per lag by popcount; identical results), the speckle correlation of a 1000 x 1000 chunk 6 times (local power normalization in numba instead of scipy, 9 instead of 57 ms)

The DS tutorials (`nbs/Tutorials/CLI/*/03_ds.ipynb`, `nbs/Tutorials/DS_Processing.ipynb`) and `nbs/Introduction/software_architecture.ipynb` use `emi` without the EMI quality and select DS by temporal coherence, as `examples/03_ds.toml`; `Xinpu/03_ds.ipynb` also shows the effective number of looks of the SHPs (`emperical-co-pc --n_looks_dir`) and compares the temporal coherence with the weighted one and the effective number of image pairs (`ds-temp-coh --n_looks`, and the same from the fused command)

`emi` returns the phase history only and `emperical_co_emi_temp_coh_pc` returns `(ph, t_coh)` (with `weighted=True` also `t_coh_w`, `eff_n_pairs`): the EMI quality is no longer an output, and the commands lose `emi_quality` (`emi`) and `emi_quality_dir` (`emperical-co-emi-temp-coh-pc`). With the regularization it is not comparable between points; select DS by temporal coherence. `ph, quality = emi(coh)` becomes `ph = emi(coh)` (`emi(coh)[0]` still runs, but gives the phase history of the first point) (decision 0027)

Weighted DS temporal coherence: `ds_temp_coh(coh, ph, n_looks=...)` (command `ds-temp-coh` with the input `n_looks` and the outputs `t_coh_w`, `eff_n_pairs`) also returns the temporal coherence with the image pairs weighted by their squared coherence without the noise bias, so that incoherent pairs (long time spans in vegetation) do not lower it, and the effective number of image pairs it rests on. `n_looks` is the effective number of independent looks of the SHP set of each point, from the positions of the SHPs and the speckle correlation measured in the rslc (neighbouring pixels are correlated: with Sentinel-1 IW 121 SHPs are about 45 independent looks): `emperical_co_pc(..., return_n_looks=True)` (command `emperical-co-pc --n_looks_dir`). The fused `emperical_co_emi_temp_coh_pc(..., weighted=True)` (command: `t_coh_w_dir`, `eff_n_pairs_dir`) gives the same results. On Xinpu the points with temporal coherence < 0.6 but a weighted one >= 0.8 agree with their neighbours (spatial consistency 0.5 against 0.15 for a weighted one < 0.6). CPU numba, GPU numba.cuda: 5 ms for 100 000 points x 4186 image pairs on an A100 (decisions 0024, 0025, 0027)

`emi` and `emperical_co_emi_temp_coh_pc` (commands `emi`, `emperical-co-emi-temp-coh-pc`) regularize the coherence matrices that are not positive definite (`regularize`, default True). EMI needs a positive definite coherence magnitude matrix, which most DS candidates lack when the number of images approaches the number of independent looks of the SHPs: their phase history was noise (Campi Flegrei, 92 images, 11 x 11 window: 97 % of 1.79 million candidates). Such points get the coherence matrix (1 - beta) coh + beta I with the smallest beta their data need (median 0.27 there); points with a well conditioned positive definite matrix do not change. On Campi Flegrei 1 187 702 candidates reach a temporal coherence of 0.8 instead of 49 089, with continuous fringes of the caldera uplift. `examples/03_ds.toml` selects DS by temporal coherence alone; `regularize = false` gives the old results (decisions 0023, 0026)

`ds_temp_coh` on the GPU is 5 times faster (numba.cuda kernel with one warp per point; 100 000 points x 4186 image pairs: 3.9 ms instead of 22 ms on an A100); the results differ only by float32 rounding

`load-gamma-flatten-rslc` has the argument `gamma_threads` (default: the number of CPU cores, at most 64): the number of threads of each `phase_sim_orb` run (GAMMA uses 8 without it); on 128 cores one image takes 1.5 s instead of 10 s with the same result

The CLI tutorials (`nbs/Tutorials/CLI/`) use two sample data sets, one folder each with the same five notebooks (`01_load` ... `05_unwrap`): `Xinpu/` (landslide, Three Gorges, Sentinel-1 ascending) and `CampiFlegrei/` (caldera uplift, Sentinel-1 descending); the data are in `data/` and read from the GAMMA results

`moraine quicklook --extent` and `view(...).png(..., extent=...)` draw a part of the scene, from the finest pyramid level that fits, down to the data (degrees on web mercator maps, pixels on the radar grid); the title gives the extent and the level, `repr` of a view the extent and the finest cell of every layer, so that agents can zoom into what they look at

Data conventions (`docs/contracts/data.md`): stacks are chunked by blocks in space and one image (or image pair) per chunk; commands expect this layout (decision 0019)

The API modules moved from `moraine/` to `moraine/api/`, phase unwrapping to `moraine/api/unwrap/` (`mcf.py`, `emcf.py`, `gamma.py`, `delaunay_.py`; `moraine/pu.py` is split). `import moraine` still exports the same names (`moraine.mcf_pc`, ...); code importing modules directly changes, e.g. `from moraine.pu import mcf_pc` becomes `from moraine.api.unwrap import mcf_pc`. The downloaded deep learning models stay in `moraine/dl_model/`

Deep learning models run on PyTorch instead of ONNX Runtime; torch is an optional dependency (`pip install moraine[dl]`) and the models are downloaded as `.pth` files by `download_dl_model()`

`n2ft` results are reproducible (fixed farthest point sampling start)

Development moved from nbdev notebooks to plain python: packaging in `pyproject.toml`, numpy style docstrings, pytest tests in `tests/`; the nbdev documentation site is removed

`moraine ... --json` output has `version` and `ok` fields; pyramids record their format version in `0.zarr`; pipeline files may declare `[pipeline] version`. The formats are specified in `docs/contracts/`

New `emcf_pc`: extended minimum cost flow (EMCF) unwrapping of the interferograms of any network of image pairs (`image_pairs`, by default every image with the next three); the loops of the network are used against unwrapping errors; `temporal_cost` (constant or time span) and `spatial_cost` (constant, edge length, point `weight`; both constant by default) choose where corrections go; by default as many interferograms are unwrapped at the same time as the available cores and half of the available memory allow. On a synthetic benchmark with known truth (`tests/unwrap_benchmark.py`, every image with the next three): median 0.83 % wrong (point, interferogram) against 1.54 % for `mcf_pc`. Decisions 0012 (stage 3) and 0020. The `emcf-pc` command takes the image pairs (e.g. from `image-pairs --bandwidth 3`), the pixel spacings and optionally the dates instead of `meta.toml`, needs `ph` chunked one image per chunk and processes the points in blocks and the interferograms one by one (10 million points, 100 images: 8.2 GB peak memory with 4 interferograms at the same time); `misclosure`, the `pairs` output, `t_scale`, `bperp_scale`, `repair` and `exclude` are removed

New `unwrap_correct_closure_pc`: correction of unwrapping errors by phase closure per region, as in MintPy (Yunjun et al. 2019): where the unwrapped interferograms of a loop of image pairs do not add up to zero, the interferograms of every region (points connected without long edges, e.g. an island) are corrected by whole cycles; points of small regions one by one. Works after any unwrapper; returns the unwrapped phase of every image `ts` (n_points, nimages) relative to the reference image `ref` (default 0), whose differences close every loop, the per point `misclosure_fraction` (before the correction), `change_fraction` (interferograms changed by the correction, a point quality for masking; errors that close every loop are not seen) and the regions. After `emcf_pc` on the benchmark: median 0.81 % wrong. Decisions 0021 and 0022 (no separate time series inversion). Command `unwrap-correct-closure-pc` (per block of points, per interferogram, per block of points; optional outputs `misclosure_fraction`, `change_fraction` and `region`; 10 million points, 100 images, 294 interferograms: 145 s, 3.3 GB)

One viewer, `moraine.cli.view(data, ...)`, replaces the holoviews plots: interactive maps in Jupyter / VS Code notebooks (no server or port forwarding) of pyramids, rasters in memory and point data; `show=` a name ('phase', 'intf_seq', 'intf_all', 'coh', ...) or a function `lambda v, ref, sec: ...` whose arguments are sliders; `a * b` overlays views, `a + b` shows them side by side with linked zoom and pan; click a pixel / point for its time series (`series=`), double click for its reference; web mercator data over a satellite / street base map; polygons drawn on the map saved to `polygons='file.geojson'`; `.selected`, `.reference`, `.index` in python; `repr` describes a view and `.png(path)` saves an image. `moraine view PYRAMID ... -o view.ipynb [--show] [--dates]` writes a notebook of such maps and `moraine quicklook` draws with it (`--show`, the old `--post_proc` still works). Removed: `ras_plot`, `pc_plot`, `ts_plot`, `bg_alpha`, `view_pyramid` and the dependencies holoviews, bokeh, jupyter_bokeh; anywidget is a dependency

New command `polygon-mask`: bool mask of a raster or point cloud inside or outside the polygons of a GeoJSON file (longitude / latitude or radar grid coordinates); `moraine.read_polygons`, `write_polygons`, `polygons_contain`

`mcf_pc` / `mcf-pc`: new option `spatial_cost` ('constant', the default and the former behaviour, or 'length': phase jumps first on long edges). The `mcf-pc` command takes the pixel spacings (`range_pixel_spacing`, `azimuth_pixel_spacing`; the grid index is converted to meters), needs `ph` chunked one image per chunk and unwraps the interferograms in threads instead of dask processes: one copy of the network, `n_workers` by default bounded by the cores and half of the available memory; `threads_per_worker` and the dask cluster arguments are removed (10 million points, 16 interferograms, 8 at the same time: 28 s and 10 GB against 36 s and 17.5 GB with processes)

`mcf_pc` / `mcf-pc` use an own Delaunay triangulation and a successive shortest path min cost flow on its half-edges: exactly optimal, independent of the point order, about 7 times faster than before (10 million points in 16 s, GAMMA mcf_pt 35 s) with about 5 times less memory; new option `earth_cost` (default 1). OR-Tools is no longer a dependency

`gamma_mcf_pt`: float64 weights are converted to the FLOAT type mcf_pt reads (they were misread); the `gamma-mcf-pt` command passes `ref_point` on (it was ignored and the first point always used) and its default is 0, the first point as documented

`pc_pyramid` / `pc-pyramid`: the grid reaches the cells of the largest coordinates; the points of the last line and column were merged into the previous cells (one point per cell kept), and whether they were depended on rounding for coordinates that are not multiples of `ras_resolution`. Rebuild point cloud pyramids to see those points

Commands recognize outputs named without `/` or `.` (e.g. `--out_dir pyr`); `main()` returns 1 for a failed pipeline instead of raising `SystemExit`

`emi` command: `ref` was ignored, the first image was always the reference

Bugs squashed: CPU `ad_intf_pc` (undefined name), `isPD`/`nearestPD` on numpy arrays, `HilbertRtree.save`/`load` with zarr 3

## 0.9.0

Add mcf_pc API and CLI

Add interative point plot tool

## 0.8.5

## 0.8.4

Add n2ft model

Add API for plot

## 0.8.3

Move two deep learning models out of the package to prevent too big pypi package

update cli.co use image_pairs in memory rather than tnet file;

fix plot bugs in functions for general read zarr file, and change seq_intf from (i, i-1) to (i,i+1);

add multilook and intf to api.co;

finish gamma phase wrapping API and CLI;

move read/write gamma file to a seperate module from cli.load

## 0.8.2

bug fixed for cli.emperical_co_pc

### Bugs Squashed

- Data format scomplex is not supported. ([#20](https://github.com/kanglcn/moraine/issues/20))
  - ### Description of the problem

The package doesn't support scomplex data, so if the preprocessed rslc data is saved as scomplex, you are supposed to convert it to fcomplex and then process it with this package. 

### Minimal Complete Verifiable Example

_No response_

### Full error message

_No response_

### System information

```bash
numpy version 1.22.4
```

### Are you willing to help fix this bug?

No

## 0.8.1

implement parallel zarr io

modify `emperical_co_pc` and necessary utils
for independent ras chunkwise processing 

add `emperical_co_emi_temp_coh_pc` to 
- only processing a small batch in one chunk to prevent
holding the coherence matrix for all chunk which may exceed
memory limit;
- prevent writing coherence matrix which may exceed disk space limit.

## 0.8.0

- add cpu version of all functions and make use cpu as default
- add default args to dask cluster and allow users to configure that
- only calculate low tri of coherence matrix and copy its conj to up tri
- more flexiable plot functions
- carefully deal with nan values for all functions
- Update `pl.temp_coh` with elementwise kernel

## 0.7.0
Make cuda depedency optional

## 0.6.6
Test

## 0.6.5
Test

## 0.6.4
Test

## 0.6.3
Test

## 0.6.2
Test

## 0.6.1

Bug fix

## 0.6.0

Rename to Moraine

Add CLI plot

Package Reconstruction

## 0.5.1

Fix the doc generation

## 0.5.0

New features:

Add CLI for temporal coherence estimation for DS

Add dispersion index calculation for PS

Add logic operation for pc index

Add `transform` for coordinate reprojection

Add holoviews plot

Maintain:

Using `with ... as:` to prevent dask cluster unclosed

Remove all plot options in CLI

Set all thread per worker for local cuda cluster to 1

Use progressbar

Update doc theme

Reorginaze Tutorial

## 0.4.2

Finish point cloud manipulation functions and commands

Add utils for automatically determine chunk_size

## 0.4.1

Fix a small deploy issue

## 0.4.0

Modify gamma load function for more precise look vector

Add point cloud manipulation

Add Introduction section and add more detail on readme

Add utils, logger.zarr_info logger.darr_info

Rename emperical_co_sp to emperical_co_pc

## 0.3.2

Modify the gamma load funtion to make it faster

## 0.3.1

Add DS processing from CLI tutorial and fix bugs

## 0.3.0

Add interface to load gamma result

## 0.2.0

Add ks_test, select_ds_can, emperical_co_sp, emi CLI

Add log and sparse utils

Add test script

## 0.1.0

Refine phase linking EMI

Add function to estimate temporal coherence

Add tutorial for dask processing

Update the test in API notebooks

## 0.0.4

Add covariance/coherence matrix estimation for sparse data

Add phase linking method: EMI

Add tutorial for DS processing (still under construction)

## 0.0.3

Add ks test

Add covariance/coherence matrix estimation

Add tutorial for adaptive multilooking

## 0.0.2

Remove cupy requirement for automatically publish to pypi

## 0.0.1

