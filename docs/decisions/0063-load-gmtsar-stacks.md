# 0063 Stacks of GMTSAR: one subswath of Sentinel-1, coordinates interpolated between the posts of its DEM

## Status

Accepted

## Date

2026-12-19

## Context

GMTSAR is the next processor with a loader (decision 0061). For every subswath of Sentinel-1 it gives:

- aligned images in `raw/`: 16 bit integers with a parameter file (`.PRM`) and an orbit file (`.LED`), not flattened: the
  phase of the topography is removed from every interferogram;
- `topo/trans.dat`: range, azimuth, height, longitude and latitude of every post of the DEM, from the orbit of the
  reference (`SAT_llt2rat`). A post every 30 m is about 8 samples and 2 lines apart;
- `topo/topo_ra.grd`, the height on a grid of 2 by 2 pixels, a smooth surface fitted to the posts, and longitudes and
  latitudes only on a grid of 16 by 32 pixels while a result is geocoded.

Decision 0061 and the roadmap said that the coordinates of the pixels had to be computed from the orbit and a DEM. They
need not: `trans.dat` has them at the posts, and only the interpolation to the pixels is missing.

Conventions that the files do not tell, found in the source of GMTSAR and checked on real data:

- the samples of Sentinel-1 count from 1: `near_range` is the slant range one sample before the first one
  (`make_s1a_tops.c`), and so are the ranges of `trans.dat`. The lines count from 0;
- the day of the year counts from 0;
- the height of `trans.dat` is above a sphere, whose radius is `earth_radius` of `topo/master.PRM`;
- the file of the reference image may have a few lines more than its parameters say.

## Decision

- `load-gmtsar-metadata`, `-geometry`, `-rslc` and `-bperp` read the directory of one subswath (`F1`, `F2`, `F3`) and write
  the files of `raw/`. GMTSAR is not needed, and no new dependency. Merging subswaths is a step of its own, later.
- The reference image is that of `topo/master.PRM`.
- Between the posts the ground is made of two triangles per cell of the DEM. A pixel gets the point of the triangle at
  its range and azimuth, so its slant range from the orbit is that of the pixel. The triangles come from the neighbours in
  longitude and latitude, not from a triangulation in radar coordinates, which joins points that are not neighbours on
  the ground on steep slopes (heights up to 144 m off in a mountain area).
- In layover several points of the ground have the range and azimuth of a pixel: it gets the highest one. No choice is
  right there; this one does not depend on the chunks.
- The look vector comes from the orbit (`look_vector` in `moraine/api/utils_/orbit.py`), the flattening, the baselines
  and the times as for the other loaders (decisions 0044, 0062).
- No data are runs of at least 32 zeros along a line and the zeros at the ends of the lines. Single zeros are dark pixels
  whose value is rounded to 0 (0.004 to 0.026 % of the samples of an image): as nan they would remove up to 2 % of the
  pixels of a stack of 92 images from every step that needs all images.
- Only Sentinel-1, whose conventions were checked. A `topo` directory made for a part of the images (`region_cut`) is an
  error.
- The coordinates are not corrected for the delay of the atmosphere, as those of ISCE2: the points lie about 8 m too
  far from the satellite on Campi Flegrei.

## Consequences

- The pipelines run on stacks of GMTSAR without a change. On the 92 dates of Campi Flegrei (subswath IW1), with the DEM of
  the ISCE2 stack of decision 0061, against that stack: baselines within 0.05 mm at the scene centre; coordinates 0.004 m
  (north), 0.011 m (east) and 0.002 m (height) apart in the median, 1.2, 6.6 and 4.7 m at 99 % of the pixels, more on
  cliffs (layover); look vectors 0.011 mrad at 99 %.
- The sequential interferograms (10 by 40 looks, coherence above 0.5) differ from those of GAMMA by 0.029 rad (median of
  the standard deviations), less than those of ISCE2 do (0.045 rad). The velocities of the points found with both differ
  from those of GAMMA by -0.03 mm per year in the median with a spread of 0.11 mm per year.
- The zeros that are kept must not harm the later steps. `n2ft` did not cope with them: 9 zeros in 669 181 points of 92
  images made 82 800 points nan. It now takes a point without a value as noise, as `n2f` does with a pixel, and only this
  value is nan in the result.
- Memory does not depend on the size of the images: the whole subswath F2 of Ridgecrest (12192 by 25272 samples, 20.6
  million posts) takes at most 1.0 GB with 4 threads; metadata 17 s, geometry 42 s, images 20 s and baselines 12 s for 2
  dates.

## Do not

- Do not triangulate the posts in radar coordinates.
- Do not set every sample of 0 to nan.
- Do not take `near_range` for the range of the first sample.
- Do not flatten with `topo_ra.grd`: it is smoothed.
