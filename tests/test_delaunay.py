"""Delaunay triangulation of points on a grid: identical to scipy (Qhull) where unique, a valid Delaunay
triangulation in the metric of the grid spacings where points are cocircular (dense grids), independent of the
point order; the predicates against exact rational arithmetic."""
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.spatial import ConvexHull, Delaunay

from moraine.api.utils_.errors import ArgumentError
from moraine.api.unwrap.delaunay_ import _in_circle, _in_circle_exact, delaunay

S1 = (2.329562, 13.90658)        # range and azimuth pixel spacing of Sentinel-1 IW in meters


def tri_set(simplices):
    return {tuple(sorted(t)) for t in simplices.tolist()}


def check_valid(x, y, simp, nb):
    """A triangulation of the convex hull of all points, by exact integer arithmetic: every triangle counter
    clockwise, twins consistent, every point used, the areas adding up to the area of the convex hull."""
    x, y = np.asarray(x, np.int64), np.asarray(y, np.int64)
    n = len(x)
    a, b, c = simp[:, 0], simp[:, 1], simp[:, 2]
    area2 = (x[b] - x[a]) * (y[c] - y[a]) - (y[b] - y[a]) * (x[c] - x[a])
    assert (area2 > 0).all(), f'{int((area2 <= 0).sum())} triangles not counter clockwise'
    assert len(np.unique(simp)) == n, 'not every point is used'
    t, k = np.nonzero(nb >= 0)
    u = nb[t, k]
    assert (nb[u] == t[:, None]).any(1).all(), 'neighbours not symmetric'
    hull = ConvexHull(np.stack((x, y), -1).astype(float)).vertices     # counter clockwise hull vertices
    hx, hy = x[hull], y[hull]
    hull2 = (hx * np.roll(hy, -1) - np.roll(hx, -1) * hy).astype(object).sum()     # python integers: no overflow
    assert area2.astype(object).sum() == hull2, 'the triangles overlap or leave holes'


def in_circle_oracle(a, b, c, p, rho):
    """Sign of the in-circle determinant in the metric (x, sqrt(rho) y), exact: > 0 if p is inside the circle through
    the counter clockwise a, b, c."""
    (dx, dy), (ex, ey), (fx, fy) = ((int(q[0]) - int(p[0]), int(q[1]) - int(p[1])) for q in (a, b, c))
    ka, kb, kc = ex * fy - ey * fx, fx * dy - fy * dx, dx * ey - dy * ex
    d1 = dx * dx * ka + ex * ex * kb + fx * fx * kc
    d2 = dy * dy * ka + ey * ey * kb + fy * fy * kc
    v = d1 + Fraction(rho) * d2
    return (v > 0) - (v < 0)


def check_delaunay(x, y, simp, nb, rho):
    """No point of a neighbouring triangle strictly inside the circumcircle in the metric (exact)."""
    bad = 0
    for t in range(len(simp)):
        for k in range(3):
            u = nb[t, k]
            if u < t:
                continue
            d = [v for v in simp[u] if v not in simp[t]][0]
            bad += in_circle_oracle(*((x[v], y[v]) for v in simp[t]), (x[d], y[d]), rho) > 0
    assert bad == 0, f'{bad} edges violate the Delaunay condition'


def rho_of(spacing):
    return (spacing[1] / spacing[0]) ** 2


@pytest.mark.parametrize('seed', range(10))
def test_random_equals_scipy(seed):
    """Random points on a grid spanning up to 2**30 (128-bit predicates), any spacings."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 3000))
    span = int(2 ** rng.uniform(12, 30))
    xy = np.unique(rng.integers(-span, span, (n, 2)), axis=0)
    x, y = xy[:, 0], xy[:, 1]
    sp = (float(rng.uniform(0.5, 20)), float(rng.uniform(0.5, 20)))
    simp, nb = delaunay(x, y, *sp)
    check_valid(x, y, simp, nb)
    assert tri_set(simp) == tri_set(Delaunay(np.stack((x * sp[0], y * sp[1]), -1)).simplices)


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('span', [8, 40, 300])
@pytest.mark.parametrize('spacing', [(1.0, 1.0), S1, (3.0, 1.0)])
def test_lattice(seed, span, spacing):
    """Many cocircular points: a valid Delaunay triangulation in the metric."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, min(span * span, 1500)))
    cells = rng.choice(span * span, n, replace=False)
    y, x = np.divmod(cells, span)
    x, y = x - span // 3, y + 7               # negative and offset coordinates
    if np.linalg.matrix_rank(np.stack((x - x[0], y - y[0]), -1)) < 2:
        pytest.skip('collinear')
    simp, nb = delaunay(x, y, *spacing)
    check_valid(x, y, simp, nb)
    check_delaunay(x, y, simp, nb, rho_of(spacing))


@pytest.mark.parametrize('shape, fill', [((100, 800), 1.0), ((200, 1200), 0.9), ((150, 1200), 1.0)])
@pytest.mark.parametrize('offset', [(0, 0), (1, 0), (0, 1)])
def test_dense_grid_is_valid(shape, fill, offset):
    """Dense grids in meters of Sentinel-1 pixels folded with floating point predicates (overlapping
    triangles, several layers over the scene)."""
    rng = np.random.default_rng(0)
    y, x = np.divmod(np.flatnonzero(rng.random(shape[0] * shape[1]) < fill), shape[1])
    x, y = x + offset[0], y + offset[1]
    simp, nb = delaunay(x, y, *S1)
    check_valid(x, y, simp, nb)


def test_order_invariance():
    rng = np.random.default_rng(0)
    for spacing in [(1.0, 1.0), S1]:
        for _ in range(5):
            span = 30
            cells = rng.choice(span * span, 400, replace=False)
            y, x = np.divmod(cells, span)
            simp, _ = delaunay(x, y, *spacing)
            perm = rng.permutation(len(x))
            simp2, _ = delaunay(x[perm], y[perm], *spacing)
            assert tri_set(perm[simp2]) == tri_set(simp)


def test_wide_lattice_ties():
    """Cocircular points far apart (128-bit predicates): a lattice scaled by a large factor."""
    rng = np.random.default_rng(1)
    cells = rng.choice(30 * 30, 300, replace=False)
    y, x = np.divmod(cells, 30)
    for k in (1 << 12, 1 << 20, (1 << 26) + 3):
        for spacing in [(1.0, 1.0), S1]:
            simp, nb = delaunay(x * k, y * k - 5, *spacing)
            check_valid(x * k, y * k - 5, simp, nb)
            check_delaunay(x * k, y * k - 5, simp, nb, rho_of(spacing))


def _in_circle_ccw(a, b, c, p, rho):
    """`_in_circle` with a counter clockwise triangle (the triangles of the sweep are clockwise)."""
    f, e = math.frexp(rho)
    return _in_circle(int(a[0]), int(a[1]), int(c[0]), int(c[1]), int(b[0]), int(b[1]), int(p[0]), int(p[1]), rho,
                      int(f * 2.0 ** 53), e - 53)


def _ccw(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0


def test_in_circle_exact_ties():
    """Points on the ellipse i**2 + 9 j**2 = 90 are cocircular in the metric of spacings 1 and 3 (a tie, not
    inside); rho 9 +- 2**-49 leaves the floating point comparison undecided, the exact one decides. Small and
    wide (scaled) coordinates."""
    a, b, c, p = (9, 1), (3, 3), (-9, 1), (-3, -3)
    for k in (1, 1 << 14, (1 << 28) + 1):
        q = [(u * k + 12345, v * k - 999) for u, v in (a, b, c, p)]
        if not _ccw(*q[:3]):
            q[1], q[2] = q[2], q[1]
        for rho in (9.0, 9.0 + 2.0 ** -49, 9.0 - 2.0 ** -49, 9.0 + 2.0 ** -45):
            s = in_circle_oracle(*q, rho)
            assert s == 0 if rho == 9.0 else s != 0
            assert _in_circle_ccw(*q, rho) == (s > 0), (k, rho)


def test_in_circle_random_wide():
    """Random points up to 2**31 apart and rho equal to (or next to) the ratio that makes them cocircular: the
    floating point filter, the integer arithmetic (int64 and 128-bit, also where the filter decides) and the exact
    comparison against rational arithmetic."""
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(3000):
        lim = int(2 ** rng.uniform(4, 31)) - 1
        q = [tuple(int(v) for v in rng.integers(0, lim, 2, endpoint=True)) for _ in range(4)]
        if (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) == (q[1][1] - q[0][1]) * (q[2][0] - q[0][0]):
            continue
        if not _ccw(*q[:3]):
            q[1], q[2] = q[2], q[1]
        p = q[3]
        (dx, dy), (ex, ey), (fx, fy) = ((u - p[0], v - p[1]) for u, v in q[:3])
        ka, kb, kc = ex * fy - ey * fx, fx * dy - fy * dx, dx * ey - dy * ex
        d1 = dx * dx * ka + ex * ex * kb + fx * fx * kc
        d2 = dy * dy * ka + ey * ey * kb + fy * fy * kc
        rhos = [float(rng.uniform(1e-3, 1e3))]
        if d1 and d2 and (d1 > 0) != (d2 > 0) and 1e-12 < -d1 / d2 < 1e12:
            r = float(Fraction(-d1, d2))
            rhos += [r, float(np.nextafter(r, 0)), float(np.nextafter(r, np.inf))]
        for rho in rhos:
            s = in_circle_oracle(*q, rho)
            assert _in_circle_ccw(*q, rho) == (s > 0)
            f, e = math.frexp(rho)
            assert _in_circle_exact(dx, dy, ex, ey, fx, fy, rho, int(f * 2.0 ** 53), e - 53) == s
            checked += 1
    assert checked > 5000


def test_small_cases_and_errors():
    simp, nb = delaunay([0, 1, 0], [0, 0, 1])
    assert len(simp) == 1
    with pytest.raises(ValueError, match='collinear'):
        delaunay([0, 1, 2, 3], [0, 1, 2, 3])
    with pytest.raises(ValueError, match='1 points have the coordinates of another point'):
        delaunay([0, 1, 1, 0, 5], [0, 0, 0, 1, 7])
    for args, message in [
        (([0, 1], [0, 1]), 'need at least 3 points'),
        (([0, 1.5, 0], [0, 0, 1]), 'x must be integer grid coordinates'),
        (([0, 1, 0], [0, 0, np.nan]), 'y must be integer grid coordinates'),
        (([0, 1, 0], [0, 0, 1], 0.0), 'must be positive'),
        (([0, 1, 0], [0, 0, 1], 1.0, 1e7), 'within'),
        (([0, 2 ** 31, 0], [0, 0, 1]), 'span of x must be below 2\\*\\*31'),
        (([True, False, True], [0, 0, 1]), 'must be numbers'),
    ]:
        with pytest.raises(ArgumentError, match=message):
            delaunay(*args)
