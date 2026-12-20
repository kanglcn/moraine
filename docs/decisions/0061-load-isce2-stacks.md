# 0061 Every processor has its own loader that writes the same raw/ files; ISCE2 topsStack

## Status

Accepted

## Date

2026-12-18

## Context

Only results of GAMMA could be loaded. The steps after the load read nothing but `WORK/raw/`, so another processor needs
a loader only. They differ in what they give for a coregistered stack:

- ISCE2 topsStack (Sentinel-1): merged images, already flattened, and the longitude, latitude, height and look angles
  of every pixel; the orbits in XML files.
- GMTSAR: aligned images that are not flattened (the phase of the topography is removed when an interferogram is
  made), and no coordinates per pixel, only the radar coordinates of the DEM posts (`trans.dat`).
- The stacks of ISCE2 for other sensors (stripmapStack, alosStack) keep their metadata in pickled python objects of
  ISCE2 or in other XML files.

topsStack: `resamp_slc` resamples every burst to the grid of the reference and multiplies it by
exp(j 4 pi/wavelength times the range offset), with the range offset from the orbits and the DEM, the phase that
`load-gamma-flatten-rslc` removes. The merged images have the size of the bursts (a frame: 13000 x 68000), 0 where no
burst has data. `los.rdr` has the incidence angle at the pixel and the azimuth of the direction to the satellite,
counterclockwise from north. The merged files are images with or without an ENVI header (the multilooking step deletes
some), or virtual (VRT files of the bursts, themselves VRT files).

## Decision

- What a loader writes is part of the contract [data conventions](../contracts/data.md): the arrays and the keys of
  `raw/meta.toml`. Every processor has its own commands, `load-<processor>-*`, in a module of its own
  (`load.py` is GAMMA's), and an example `01_load_<processor>.toml` that writes these files; no common class or
  command with a processor argument.
- `load-isce2-metadata`, `-rslc`, `-geometry` and `-bperp` read a topsStack directory. ISCE2 is not needed: the XML
  files are read with the standard library, the images with rasterio (GDAL reads the images with and without a
  header and the nested VRT files), an optional dependency (`moraine[isce2]`).
- The window: `load-isce2-metadata` finds the smallest part of the images with all pixels in `lonlat_bbox` and writes
  it to `raw/meta.toml`; the others take it as an argument, in the pipeline a variable read from that file.
- The grid of the merged images (first time, near range, size) is computed from the XML files of the reference as
  topsStack does, and compared with the size of every image.
- The reference is the date of `merged/SLC` that is not in `secondarys`; the order of the images is that of the dates.
- The perpendicular baselines and the times come from the state vectors with the orbit geometry that the GAMMA loader
  uses (decision 0044), not from the baseline grids of topsStack. The azimuth pixel spacing is the speed on the ground
  of the point seen at a constant range and height, at the scene centre.
- Order of the next ones: GMTSAR (needs the flattening phase from the orbits, and the coordinates of every pixel from those
  of the DEM posts; decision 0063), then others as needed.

## Consequences

- Tests: a small synthetic topsStack directory, whose coordinates, look angles, times, spacing and baselines are
  computed from known orbits on the ellipsoid.
- Real data (2026-12-18): the 92 dates of the sample scene processed with topsStack of ISCE2 2.6.5, against the GAMMA
  stack of the same data and DEM. Range the same; look angles within 0.04 mrad at 99 % of the pixels (at most
  0.42, on cliffs); times within 2.2 ms (one line);
  perpendicular baselines within 0.5 mm where the heights are the same (up to 41 mm on cliffs, where they differ by up to
  210 m: the coordinates of GAMMA are shifted by 2.01 range pixels, the offset of its `diff_par`; those of ISCE2 agree
  with the orbit: 0.4 mm in range and less than 0.0001 lines in the median). The 91 sequential interferograms (10 x 40 looks, coherence above
  0.5 on land) differ from those of GAMMA by one phase per interferogram and 0.045 rad (median standard deviation, at
  most 0.107). The pipelines 02 to 10 give the same velocities (median difference -0.04 mm per year, spread 0.12 mm per
  year at 305 422 common points).
- The whole merged images, 2850 x 22998 pixels and 92 dates (43 GB of output): metadata 2.7 s and 0.8 GB, rslc 24 s and
  2.2 GB with the default four threads (63 s and 1.1 GB with one, 32 s and 3.8 GB with eight), geometry 4 s and 3.3 GB,
  baselines 78 s and 1.1 GB on the CPU. A task holds one row of chunks of one image, so the memory grows with the width
  of the window, not with the number of lines or images.
- The sea is not nan as in the GAMMA stack; a water mask is a step of its own, for every processor.

## Do not

- Do not flatten the images of topsStack again.
- Do not add a dependency on ISCE2 or copies of its code.
- Do not let a later step depend on the processor: what it needs belongs in `raw/`, written by every loader.
