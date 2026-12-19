# Roadmap

Planned features that are not started yet, with the reason for them. When one is started it gets a branch
and, if it is a design choice, a record in `docs/decisions/`; remove it here when it is merged.

## Loading the results of GMTSAR and other processors

Decision 0061: every processor gets a loader that writes the files of `raw/`; GAMMA and ISCE2 topsStack have one. GMTSAR
is next. Its aligned images (`F?/SLC/*.SLC`, 16 bit integer complex, with `.PRM` and `.LED` files) are not flattened,
and it gives the coordinates of the DEM posts only (`topo/trans.dat`), so its loader needs two things more:

- the flattening phase, 4 pi/wavelength times the difference of the ranges to every pixel, from the orbits
  (`moraine/api/utils_/orbit.py` has the zero Doppler geometry), which would also replace `phase_sim_orb` of GAMMA,
  the slowest part of its load;
- the longitude, latitude and height of every pixel from the orbit of the reference and a DEM.

Its subswaths are separate stacks. Then, as needed and after a look at real files: geocoded SLC stacks (OPERA CSLC-S1,
COMPASS), SNAP, NISAR, and stripmapStack and alosStack of ISCE2.

## Detection of decorrelated images

Unwrapping (`emcf-pc`, `mcf-pc`) fails where images are decorrelated, e.g. by snow; such images can be
left out of the image pairs, but the user has to find them. On the former sample data (`data/gamma`, now the data of
the tests; 2026-09-29) the interferograms
using 2021-10-25 and the images from 2022-09-12 to 2022-10-24 differed in 35 - 70 % of the points between
EMCF settings, even 14 day interferograms, against 1 - 15 % for the other images; leaving out 2021-10-25
reduced the triangles of images that do not close from 13 % to 5 % (refined points, constant spatial cost).

Idea: a quality score per image from the data before unwrapping, e.g. how often the wrapped phase
difference between neighbouring points exceeds a threshold in the short interferograms using the image, or
the phase linking quality around its date; report it (`moraine info`, a pyramid of per image scores) so that
users and agents choose the images to leave out of the image pairs, and possibly lower the weight of
interferograms using bad images instead of leaving the images out. Validate on `tests/unwrap_benchmark.py`
with images made decorrelated on purpose.

## Vegetated areas: short temporal baselines and intermittent points (Xinpu)

Not started; recorded 2026-10-04 so that it can be picked up later. Starting point: the Xinpu tutorial
(`nbs/Tutorials/CLI/Xinpu/`, Sentinel-1 ascending track 84, 60 dates, 12 days, Three Gorges Reservoir
landslide complex, vegetated) selects almost no DS and poor PS with the parameters of the sample data.

Measured on the Xinpu results of the tutorial (5130 x 1225 pixels, 60 images, window 11 x 11):

- PS: ADI p50 0.55, only 39 349 points with ADI < 0.4 (0.6 %); the n2f temporal coherence (sequential
  pairs) has p50 0.42, p90 0.59, p99 0.77, so `> 0.58` selects 699 003 points (11 %), mostly noise.
- DS: 3 394 016 candidates (>= 50 SHP, 54 % of the pixels), 98.8 % of them with EMI quality < 1 (coherence
  matrix not positive definite), temporal coherence p50 0.016, 19 321 refined DS.
- Mean |coherence| of the DS candidates by time lag (12 day steps): 1: 0.32, 2: 0.28, 3 (36 days): 0.26,
  5: 0.24, 10 and more: 0.21 (a floor). Only pairs of up to about 36 days carry signal.

Why: a 60 x 60 coherence matrix is estimated from 50 - 121 samples (rank deficient, ill conditioned), and
the long pairs are noise. The SHP test compares amplitude distributions only, so decorrelated vegetation
passes it. Loosening the refinement thresholds only lets noise in.

What others do (checked 2026-10-04, abstracts and search results only, not the full texts):

- Zheng et al. (2023, Geomatics, Natural Hazards & Risk, doi 10.1080/19475705.2023.2289835) on the same
  landslide: 112 interferograms from the 60 scenes with a temporal baseline <= 36 days and a spatial
  baseline <= 150 m; intermittent multi-temporal InSAR assisted by ICA: intermittently coherent points are
  connected in a Delaunay network, the deformation of every arc comes from spatial integration, ICA gives
  the reliable deformation signals. The details are in their supporting information, not read.
- ISBAS (intermittent SBAS, Sowter et al.): pixels that are coherent only in part of the interferograms are
  kept, every pixel is inverted with its own valid pairs; coverage 39 - 99 % of the land pixels against
  4 - 12 % for SBAS. Threshold and inversion details not read.
- Sequential phase linking (mini-stacks, compressed SLCs; e.g. arXiv 2502.09248): lowers the cost of long
  stacks. With coherence at the noise floor beyond 36 days, compressed SLCs would not link the mini-stacks.

How time segments connect: not through the phase of one point (a point may be coherent in one summer only)
but through space (in one interferogram the valid points are connected by a triangulation and unwrapped
across the arcs) and through the network of interferograms (a connected network of short pairs and one
spatial reference for all of them give the image phases by inversion). A time span in which all pairs are
decorrelated (snow) breaks the network.

What moraine has and lacks: `n2f` / `temp-coh` take `image_pairs` (a bandwidth 3 network can be used now);
`emcf-pc` unwraps any network of image pairs (decision 0020) and `unwrap-correct-closure-pc` corrects by
loops. Missing: phase linking limited to short pairs (`emi` uses the whole matrix); a validity mask per
interferogram (the points are one fixed set with a phase in every image). The spatial reference exists (`pc-reference`),
for such a fixed set.

Steps, each its own change, in this order:

1. No code: PS selection with a bandwidth 3 network (`image-pairs --bandwidth 3`, `n2f`, `temp-coh`,
   n2f threshold from 0.7); count the points that stay coherent within 36 days.
2. DS phase linking on short pairs (mini-stacks of 10 - 15 images, or a coherence matrix limited to a
   bandwidth); validate on Xinpu and CampiFlegrei.
3. Intermittent points: a validity mask of points per interferogram through selection, unwrapping, closure
   correction, inversion and the spatial reference. Largest change, needs a decision record.

## The troposphere from the displacement: bands and windows

`pc-tropo-powerlaw` (decision 0053) fits one K per image for the whole scene on the points of a mask. The next steps
of the method of Bekaert et al. (2015): the fit in spatial bands (2 to 128 km in TRAIN) with a consistency test that
rejects the bands spoiled by deformation, which removes the need for a mask where deformation and topography differ
in scale; overlapping windows with a K that varies over the scene, for scenes larger than the stratification; h0 and
alpha from the profiles of ERA5 instead of the defaults. Points need a grid for the band filtering.

## Corrections of every image: solid earth tides, ionosphere, GACOS

Step 3 of decision 0048: corrections of every image from models or external data, each optional, each a field per
image at the points that is subtracted from the displacement before the spatial reference. The troposphere from ERA5
(decision 0051), from GACOS (decision 0058) and from the displacement (decision 0053), the solid earth tides (decision
0056) and the ionosphere from the global ionosphere maps of JPL (decision 0057) are done. Left:

- Solid earth tides at the time of every point (zero Doppler time from the orbits, as `load-gamma-bperp`) instead of
  one time per image (decision 0056): within 12 s of the centre time the error is at most 0.5 mm, more for stacks
  of several frames.
- Ionosphere (decision 0057): other maps, the high resolution maps of JPL (JPLH, 2 by 2 degrees, every hour, from
  2023-12-11 on), CODE or the 15 minute maps of UPC (LZW compressed), the rapid maps for the weeks before the final
  ones; the split spectrum method for the smaller structures, strong ionosphere and L band.
- GACOS (decision 0058): its GeoTIFF files (smaller, but their pixel registration is not documented and the example of
  GACOS does not settle it), the heights of the points instead of those of the DEM of GACOS (about 0.05 mm per meter
  of difference between two images).

## Next stages of decision 0012

Deformation products (stage 5): started, the steps and their order are decision 0048
(`docs/decisions/0048-dem-error-in-two-parts.md`): the spatial reference of the image phases of
`unwrap-correct-closure-pc`, the displacement and the DEM error (relative to the neighbourhood in 04, spatially
correlated in 08), the corrections of every image (step 3, see above), the velocity and the residual of every image
(decision 0054) and the export of points to GeoPackage (decision 0055) are done. Left: the rest of the corrections
listed above, rasters to GeoTIFF (the results are on the radar grid or as points; the web mercator levels of a
pyramid are regular grids), the turbulent atmosphere (step 8). Stage 4 (time series inversion) is replaced by those
image phases (decision 0022).

## Latitudes and longitudes of exactly 0

`load-gamma-lat-lon-hgt` sets every latitude, longitude and height with an absolute value below 1e-30 to NaN, each
value on its own, as GAMMA writes 0 where it has no data (the rule of all readers of GAMMA files,
`moraine/api/utils_/gamma_io.py`). A latitude or longitude of exactly 0, a pixel on the equator or on the prime
meridian, becomes NaN this way, and so do the values computed from it, e.g. the perpendicular baselines of
`load-gamma-bperp`. Idea: find out what `pt2geo` writes for a pixel without data (e.g. 0 for all three values) and
take only such pixels as no data.

## Visualization

Open items of the viewer (`moraine.cli.view`), with their reasons and the measurements in `docs/viewer.md`;
the 3D view over the terrain is decision 0036.

- 3D: drawing polygons on the terrain (drawn on 2D maps only); points as 3D sprites standing on the terrain
  instead of disks draped over it; points at their own heights (`z=`); a DEM served by the kernel (`pc-pyramid`
  of `hgt` with `x=e`, `y=n`) for offline use or the DEM of the processing; the interpolated elevation tiles
  made in a Worker; Google photorealistic 3D Tiles with the user's key.
- Both views: one message for all the tiles of a screen instead of one per tile; Leaflet and deck.gl shipped
  with the package for offline use and for China; a Tianditu base map with a key; quicklooks of `moraine run`
  with `show` / `index` per step.
- Pyramids: level 0 as a symlink to the source array; colorcet and pillow as dependencies.
