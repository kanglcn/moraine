# 0066 The Delaunay triangulation is exact on the grid of the pixels, with its spacings

## Status

Accepted

## Date

2027-01-01

## Context

The unwrapping (`mcf_pc`, `emcf_pc`, `unwrap_correct_closure_pc`) works on the Delaunay triangulation of the points
(decision 0013). Its predicates were exact only for integer coordinates of a span below 2**15; the commands gave the
pixel indices times the pixel spacings in meters, so the orientation and in-circle tests were always decided in
floating point. On the grid of the pixels many points are exactly collinear (rows, columns, diagonals) or cocircular;
in meters, after rounding, they are nearly so, and the sign of a floating point determinant is then arbitrary. A
wrong orientation against an edge of the hull adds triangles that overlap the others: the triangulation folds,
without any error. This depends on the density of the points, not on their number: a full grid of 100 x 800
Sentinel-1 pixels in meters (2.33 m x 13.9 m) folds, a third of it filled does not. On whole scenes of dense points
the triangles covered the convex hull up to several times (the ALOS-2 sample of the tests, 486 059 points: 2.2
times). The residues and the minimum cost flow are then computed on a network that is not planar: on the sample the
closure correction found 400 regions and a median change fraction of 0.111 (mean 0.117), on the exact triangulation
177 and 0.067 (mean 0.055).
Nothing checked the triangulation.

## Decision

- The triangulation is that of points on a grid: `delaunay_halfedges`, `delaunay`, `mcf_pc`, `emcf_pc` and
  `unwrap_correct_closure_pc` take integer coordinates `x`, `y` (integers, or floats of integer values; a span below
  2**31) and the lengths of a grid step `x_spacing`, `y_spacing` (default 1.0; their ratio 1e-6 to 1e6). The result is
  the Delaunay triangulation in the metric (x x_spacing, y y_spacing), e.g. in meters; the lengths of the edges (the
  spatial cost 'length', the regions of the closure correction) are in the same metric. Coordinates that are not
  integers are an `ArgumentError`. The commands give the pixel indices of `gix` and the pixel spacings: their
  arguments do not change.
- Both predicates are exact for every spacing:
  - orientation: the spacings are positive, so the sign is that of the integer determinant (int64);
  - in-circle: the determinant in the metric is x_spacing**3 y_spacing (D1 + rho D2) with rho = (y_spacing /
    x_spacing)**2 in float64 and the integer determinants D1, D2 of the lifts x**2 and y**2. A floating point filter
    on the exact coordinate differences decides where its value exceeds its error bound (below 8 2**-53 times the
    permanent, tested against 2**-48 times it); the rest (near ties, e.g. cocircular points) is computed in int64
    where the coordinate differences are below 2**15, else in 128-bit integers. Where D1 and D2 have opposite signs,
    |D1| and rho |D2| are compared in floating point if they differ by more than a relative 2**-48, else exactly with
    rho = m 2**e (integers of 512 bits).
  - D1 + rho D2 = 0 (cocircular points) is a tie: no flip. Ties stay decided by the coordinates, not the point order
    (decision 0013).
  - Floating point decides only the seed triangle, the order of insertion and the angular hash. A point can come
    inside the hull at its turn only where rounded distances from the seed change the order of points farther than
    about 4e7 times the smaller spacing (90 000 km for Sentinel-1): then it is a `RuntimeError`, never a wrong
    triangulation. Duplicated points are a `ValueError`.
- The result is checked after the sweep: the twin half-edges consistent, every triangle strictly clockwise, as many
  triangles as a triangulation of a disk with all points (2 n - n_hull - 2), the hull one cycle turning one way once
  around (a convex polygon), every interior edge locally Delaunay. Together this is a Delaunay triangulation of the
  convex hull of the points; a failure is a `RuntimeError`.

Measured on 100 009 195 points (90 % of a grid of 12 000 x 9 260 Sentinel-1 pixels, CPU, the checks on 8 threads):
373 s instead of 330 s (+13 %, +17 % on 1e7 points), of which 3 s for the checks; 7.8 GB above the input instead of
5.6 GB, from int64 copies of the coordinates (0.6 GB more in the commands, which no longer make the coordinates in
meters). Without the floating point filter the in-circle test in integers made it 40 % slower.

## Consequences

- Whole scenes are triangulated exactly, whatever the density of the points and the spacings: the claim of decision
  0013 ("exact integer predicates") holds for the coordinates the commands give.
- Results of dense point clouds change where the old triangulation folded (the sample: see the context; the whole
  cycles of the image phases differ at 9 % of the points and images). Where it was valid (Campi Flegrei, Xinpu) only
  triangles of cocircular points change: on Campi Flegrei 86 regions instead of 87, the same fractions, other whole
  cycles at 0.06 % of the points and images (0.24 % of the points).
- Five API functions take other coordinates: calls with coordinates in meters (not integers) are an error; give the
  pixel indices and the spacings.
- Tests: dense grids that folded before, the predicates against rational arithmetic (exact ties, near ties in the
  128-bit range, rho next to the ratio of a configuration), equality with Qhull on random points spanning up to 2**30,
  independence of the point order.
- The half-edge indices stay int32: at most about 3.5e8 points (decision 0013).

## Do not

- Do not give the triangulation coordinates in meters (pixel indices times spacings); give the grid and the spacings.
- Do not decide an orientation or an in-circle test in floating point, with or without a tolerance.
- Do not drop the checks after the sweep to save time.
