"""2D Delaunay triangulation (sweep-hull) of points on a grid, used by the phase unwrapping of point clouds.

Points are added in order of distance from the circumcenter of a seed triangle; each new point is
connected to the part of the convex hull it sees, and edges are flipped until the Delaunay condition
holds again. The hull is a doubly linked list with an angular hash for finding a visible edge.

- The points are on a grid: integer coordinates (i, j) in the metric (i sx, j sy), e.g. radar pixels in
  meters. The predicates are exact for any spacing and any span below 2**31 (decision 0066):
  - orientation: sx sy > 0, so its sign is that of the integer determinant (int64, exact);
  - in-circle in the metric: the determinant is sx**3 sy (D1 + rho D2), rho = (sy / sx)**2, with the integer
    determinants D1 and D2 of the lifts i**2 and j**2; int64 for differences below 2**15, 128-bit integers
    (two uint64) above. A floating point filter with a proven error bound decides all but near ties; then the
    sign of D1 + rho D2 is plain where D1 and D2 agree, by floating point where |D1| and rho |D2| differ by more
    than 2**-48, else by an exact comparison with rho = m 2**e (32-bit limbs).
  Cocircular points (frequent on the grid, D1 = D2 = 0) are ties: no flip. Only the order of insertion, the
  seeds and the angular hash use floating point; they do not decide the triangulation.
- The result is checked (`_check`): twin half-edges consistent, every triangle strictly clockwise, the Euler
  characteristic of a disk, the hull one cycle that turns one way and once around, every interior edge locally
  Delaunay. Together they make it a Delaunay triangulation of the convex hull; a failure raises RuntimeError.
- Independent of the input order: sort and seed ties are broken by the coordinates, not the index.
- Output as half-edges: `tri` (3 n_tri,) the start vertex of every half-edge (clockwise triangles,
  half-edge e goes from tri[e] to tri[e - e % 3 + (e + 1) % 3]), `half` (3 n_tri,) the twin half-edge,
  -1 on the convex hull. Triangle of half-edge e: e // 3.

The algorithm and the structure of this implementation follow Delaunator
(https://github.com/mapbox/delaunator), distributed under the ISC license:

    ISC License

    Copyright (c) 2026, Mapbox

    Permission to use, copy, modify, and/or distribute this software for any purpose
    with or without fee is hereby granted, provided that the above copyright notice
    and this permission notice appear in all copies.

    THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
    REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND
    FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
    INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
    OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER
    TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF
    THIS SOFTWARE.
"""

__all__ = ['delaunay_halfedges', 'delaunay']

import math
import numpy as np
from numba import prange
from ..utils_.jit import mjit
from ..utils_.errors import ArgumentError

_U0 = np.uint64(0)
_U1 = np.uint64(1)
_U32 = np.uint64(32)
_U63 = np.uint64(63)
_M32 = np.uint64(0xFFFFFFFF)
_TWO64 = 2.0 ** 64
_SMALL = 1 << 15         # coordinate differences below: D1, D2 in int64
_TOL = 2.0 ** -48        # relative margin of the floating point comparison of |D1| and rho |D2|
_LIMBS = 16              # 32-bit limbs of the exact comparison: 512 bits
_MAX_SPAN = 2 ** 31
_MAX_RATIO = 1e6         # y_spacing / x_spacing within 1 / _MAX_RATIO and _MAX_RATIO


@mjit(nopython=True, inline='always')
def _cross(px, py, qx, qy, rx, ry):
    """Integer orientation determinant of p, q, r (int64, exact for differences below 2**31)."""
    return (qy - py) * (rx - qx) - (qx - px) * (ry - qy)


@mjit(nopython=True, inline='always')
def _orient(px, py, qx, qy, rx, ry):
    """True if p, q, r are counter clockwise (x right, y up); the triangles are clockwise, `_cross` > 0."""
    return _cross(px, py, qx, qy, rx, ry) < 0


# 128-bit integers: (hi, lo) uint64, two's complement

@mjit(nopython=True, inline='always')
def _umul(a, b):
    """Full product of two uint64 as (hi, lo)."""
    a0 = a & _M32
    a1 = a >> _U32
    b0 = b & _M32
    b1 = b >> _U32
    p00 = a0 * b0
    p01 = a0 * b1
    p10 = a1 * b0
    p11 = a1 * b1
    mid = (p00 >> _U32) + (p01 & _M32) + (p10 & _M32)
    lo = (p00 & _M32) | ((mid & _M32) << _U32)
    hi = p11 + (p01 >> _U32) + (p10 >> _U32) + (mid >> _U32)
    return hi, lo


@mjit(nopython=True, inline='always')
def _neg(hi, lo):
    return ~hi + (_U1 if lo == _U0 else _U0), ~lo + _U1


@mjit(nopython=True, inline='always')
def _smul(a, b):
    """Product of two int64 with absolute values below 2**63."""
    hi, lo = _umul(np.uint64(abs(a)), np.uint64(abs(b)))
    if (a < 0) != (b < 0):
        hi, lo = _neg(hi, lo)
    return hi, lo


@mjit(nopython=True, inline='always')
def _add(h1, l1, h2, l2):
    lo = l1 + l2
    return h1 + h2 + (_U1 if lo < l1 else _U0), lo


@mjit(nopython=True, inline='always')
def _sign_abs(hi, lo):
    """Sign (-1, 0, 1) and magnitude (hi, lo) of a 128-bit integer."""
    if hi >> _U63:
        hi, lo = _neg(hi, lo)
        return -1, hi, lo
    return (0 if hi == _U0 and lo == _U0 else 1), hi, lo


# exact comparison |D1| <> rho |D2|, rho = m 2**e, on 32-bit limbs (little endian) in uint64

@mjit(nopython=True, inline='always')
def _add_at(c, pos, val):
    carry = val
    p = pos
    while carry != _U0:
        s = c[p] + (carry & _M32)
        c[p] = s & _M32
        carry = (carry >> _U32) + (s >> _U32)
        p += 1


@mjit(nopython=True)
def _shift_left(c, k):
    words = k // 32
    bits = np.uint64(k % 32)
    for i in range(c.shape[0] - 1, -1, -1):
        v = c[i - words] if i - words >= 0 else _U0
        if bits != _U0:
            v = (v << bits) & _M32
            if i - words - 1 >= 0:
                v |= c[i - words - 1] >> (_U32 - bits)
        c[i] = v


@mjit(nopython=True)
def _compare_exact(ah, al, bh, bl, m, e):
    """Sign of A - m B 2**e for the 128-bit magnitudes A = (ah, al), B = (bh, bl) and 0 < m < 2**53."""
    a = np.zeros(_LIMBS, np.uint64)
    c = np.zeros(_LIMBS, np.uint64)
    a[0] = al & _M32
    a[1] = al >> _U32
    a[2] = ah & _M32
    a[3] = ah >> _U32
    b = (bl & _M32, bl >> _U32, bh & _M32, bh >> _U32)
    mm = np.uint64(m)
    ms = (mm & _M32, mm >> _U32)
    for i in range(4):
        for j in range(2):
            _add_at(c, i + j, b[i] * ms[j])
    if e >= 0:
        _shift_left(c, e)
    else:
        _shift_left(a, -e)
    for i in range(_LIMBS - 1, -1, -1):
        if a[i] != c[i]:
            return 1 if a[i] > c[i] else -1
    return 0


@mjit(nopython=True)
def _combine(s1, s2, ah, al, bh, bl, rho, m, e):
    """Sign of D1 + rho D2 from the signs and magnitudes of D1 and D2."""
    if s2 == 0:
        return s1
    if s1 == 0 or s1 == s2:
        return s2
    fa = float(ah) * _TWO64 + float(al)
    fb = rho * (float(bh) * _TWO64 + float(bl))
    if fa > fb * (1 + _TOL):
        return s1
    if fa < fb * (1 - _TOL):
        return s2
    c = _compare_exact(ah, al, bh, bl, m, e)
    return s1 if c > 0 else (s2 if c < 0 else 0)


@mjit(nopython=True)
def _in_circle_wide(dx, dy, ex, ey, fx, fy, ka, kb, kc, rho, m, e):
    h, lo = _smul(dx * dx, ka)
    h2, l2 = _smul(ex * ex, kb)
    h, lo = _add(h, lo, h2, l2)
    h2, l2 = _smul(fx * fx, kc)
    h, lo = _add(h, lo, h2, l2)
    s1, ah, al = _sign_abs(h, lo)
    h, lo = _smul(dy * dy, ka)
    h2, l2 = _smul(ey * ey, kb)
    h, lo = _add(h, lo, h2, l2)
    h2, l2 = _smul(fy * fy, kc)
    h, lo = _add(h, lo, h2, l2)
    s2, bh, bl = _sign_abs(h, lo)
    return _combine(s1, s2, ah, al, bh, bl, rho, m, e)


@mjit(nopython=True)
def _in_circle_exact(dx, dy, ex, ey, fx, fy, rho, m, e):
    """Sign (-1, 0, 1) of D1 + rho D2 of the differences d, e, f (int64) to the fourth point."""
    ka = ex * fy - ey * fx
    kb = fx * dy - fy * dx
    kc = dx * ey - dy * ex
    if max(abs(dx), abs(dy), abs(ex), abs(ey), abs(fx), abs(fy)) < _SMALL:
        d1 = dx * dx * ka + ex * ex * kb + fx * fx * kc
        d2 = dy * dy * ka + ey * ey * kb + fy * fy * kc
        s1 = 1 if d1 > 0 else (-1 if d1 < 0 else 0)
        s2 = 1 if d2 > 0 else (-1 if d2 < 0 else 0)
        return _combine(s1, s2, _U0, np.uint64(abs(d1)), _U0, np.uint64(abs(d2)), rho, m, e)
    return _in_circle_wide(dx, dy, ex, ey, fx, fy, ka, kb, kc, rho, m, e)


@mjit(nopython=True, inline='always')
def _in_circle(ax, ay, bx, by, cx, cy, px, py, rho, m, e):
    """True if p is strictly inside the circle through the clockwise a, b, c in the metric; ties are False."""
    dx = ax - px
    dy = ay - py
    ex = bx - px
    ey = by - py
    fx = cx - px
    fy = cy - py
    # floating point filter on the exact differences: the error of v is below 8 2**-53 p, far within the margin;
    # only near ties (cocircular points) go to the exact integer arithmetic
    gdx, gdy, gex, gey, gfx, gfy = float(dx), float(dy), float(ex), float(ey), float(fx), float(fy)
    la = gdx * gdx + rho * (gdy * gdy)
    lb = gex * gex + rho * (gey * gey)
    lc = gfx * gfx + rho * (gfy * gfy)
    v = la * (gex * gfy - gey * gfx) + lb * (gfx * gdy - gfy * gdx) + lc * (gdx * gey - gdy * gex)
    p = (la * (abs(gex * gfy) + abs(gey * gfx)) + lb * (abs(gfx * gdy) + abs(gfy * gdx))
         + lc * (abs(gdx * gey) + abs(gdy * gex)))
    b = _TOL * p
    if v > b:
        return False
    if v < -b:
        return True
    return _in_circle_exact(dx, dy, ex, ey, fx, fy, rho, m, e) < 0


@mjit(nopython=True, inline='always')
def _circumradius2(ax, ay, bx, by, cx, cy):
    dx = bx - ax
    dy = by - ay
    ex = cx - ax
    ey = cy - ay
    den = dx * ey - dy * ex
    if den == 0:
        return np.inf
    bl = dx * dx + dy * dy
    cl = ex * ex + ey * ey
    d = 0.5 / den
    x = (ey * bl - dy * cl) * d
    y = (dx * cl - ex * bl) * d
    return x * x + y * y


@mjit(nopython=True, inline='always')
def _circumcenter(ax, ay, bx, by, cx, cy):
    dx = bx - ax
    dy = by - ay
    ex = cx - ax
    ey = cy - ay
    bl = dx * dx + dy * dy
    cl = ex * ex + ey * ey
    d = 0.5 / (dx * ey - dy * ex)
    return ax + (ey * bl - dy * cl) * d, ay + (dx * cl - ex * bl) * d


@mjit(nopython=True, inline='always')
def _less(d1, x1, y1, d2, x2, y2):
    """Lexicographic (d, x, y) comparison: ties are decided by the coordinates, not the index."""
    if d1 != d2:
        return d1 < d2
    if x1 != x2:
        return x1 < x2
    return y1 < y2


@mjit(nopython=True)
def _seeds(X, Y, sx, sy):
    """Seed triangle: the point nearest to the centre of the bounding box, its nearest neighbour, and the point
    making the smallest circumcircle with them, not collinear with them (exact)."""
    n = X.shape[0]
    cx = (X.min() + X.max()) / 2 * sx
    cy = (Y.min() + Y.max()) / 2 * sy
    i0 = 0
    best = np.inf
    for i in range(n):
        d = (X[i] * sx - cx) ** 2 + (Y[i] * sy - cy) ** 2
        if i == 0 or _less(d, X[i], Y[i], best, X[i0], Y[i0]):
            best = d
            i0 = i
    i1 = -1
    best = np.inf
    for i in range(n):
        if i == i0:
            continue
        d = ((X[i] - X[i0]) * sx) ** 2 + ((Y[i] - Y[i0]) * sy) ** 2
        if d > 0 and (i1 == -1 or _less(d, X[i], Y[i], best, X[i1], Y[i1])):
            best = d
            i1 = i
    i2 = -1
    best = np.inf
    if i1 == -1:
        return i0, i1, i2
    for i in range(n):
        if i == i0 or i == i1 or _cross(X[i0], Y[i0], X[i1], Y[i1], X[i], Y[i]) == 0:
            continue
        r = _circumradius2(X[i0] * sx, Y[i0] * sy, X[i1] * sx, Y[i1] * sy, X[i] * sx, Y[i] * sy)
        if i2 == -1 or _less(r, X[i], Y[i], best, X[i2], Y[i2]):
            best = r
            i2 = i
    return i0, i1, i2


@mjit(nopython=True, inline='always')
def _pseudo_angle(dx, dy):
    p = dx / (abs(dx) + abs(dy))
    return (3 - p if dy > 0 else 1 + p) / 4


@mjit(nopython=True, inline='always')
def _hash_key(x, y, cx, cy, size):
    return int(np.floor(_pseudo_angle(x - cx, y - cy) * size)) % size


@mjit(nopython=True, inline='always')
def _link(halfedges, a, b):
    halfedges[a] = b
    if b != -1:
        halfedges[b] = a


@mjit(nopython=True)
def _sweep(X, Y, sx, sy, rho, m, e2, ids, i0, i1, i2, cx, cy):
    n = X.shape[0]
    max_tri = max(2 * n - 5, 1)
    triangles = np.empty(max_tri * 3, np.int32)
    halfedges = np.empty(max_tri * 3, np.int32)
    hash_size = int(np.ceil(np.sqrt(n)))
    hull_prev = np.empty(n, np.int32)
    hull_next = np.empty(n, np.int32)
    hull_tri = np.empty(n, np.int32)
    hull_hash = np.full(hash_size, -1, np.int32)
    stack = np.empty(1 << 16, np.int64)

    hull_start = i0
    hull_next[i0] = i1; hull_prev[i2] = i1
    hull_next[i1] = i2; hull_prev[i0] = i2
    hull_next[i2] = i0; hull_prev[i1] = i0
    hull_tri[i0] = 0; hull_tri[i1] = 1; hull_tri[i2] = 2
    hull_hash[_hash_key(X[i0] * sx, Y[i0] * sy, cx, cy, hash_size)] = i0
    hull_hash[_hash_key(X[i1] * sx, Y[i1] * sy, cx, cy, hash_size)] = i1
    hull_hash[_hash_key(X[i2] * sx, Y[i2] * sy, cx, cy, hash_size)] = i2

    tlen = 0
    # add_triangle(i0, i1, i2, -1, -1, -1)
    triangles[0] = i0; triangles[1] = i1; triangles[2] = i2
    halfedges[0] = -1; halfedges[1] = -1; halfedges[2] = -1
    tlen = 3
    skipped = 0

    for k in range(ids.shape[0]):
        i = ids[k]
        if i == i0 or i == i1 or i == i2:
            continue
        x, y = X[i], Y[i]
        # a visible hull edge through the angular hash
        start = 0
        key = _hash_key(x * sx, y * sy, cx, cy, hash_size)
        for j in range(hash_size):
            start = hull_hash[(key + j) % hash_size]
            if start != -1 and start != hull_next[start]:
                break
        start = hull_prev[start]
        e = start
        while True:
            q = hull_next[e]
            if _orient(x, y, X[e], Y[e], X[q], Y[q]):
                break
            e = q
            if e == start:
                e = -1
                break
        if e == -1:
            skipped += 1          # duplicate point (or inside the hull, impossible with the insertion order)
            continue

        # first triangle from the point
        t = tlen
        triangles[t] = e; triangles[t + 1] = i; triangles[t + 2] = hull_next[e]
        _link(halfedges, t, -1); _link(halfedges, t + 1, -1); _link(halfedges, t + 2, hull_tri[e])
        tlen += 3
        ar, hull_start = _legalize(t + 2, triangles, halfedges, X, Y, rho, m, e2, hull_tri, hull_prev,
                                   hull_start, stack)
        hull_tri[i] = ar
        hull_tri[e] = t

        # walk forward through the hull
        nn = hull_next[e]
        while True:
            q = hull_next[nn]
            if not _orient(x, y, X[nn], Y[nn], X[q], Y[q]):
                break
            t = tlen
            triangles[t] = nn; triangles[t + 1] = i; triangles[t + 2] = q
            _link(halfedges, t, hull_tri[i]); _link(halfedges, t + 1, -1); _link(halfedges, t + 2, hull_tri[nn])
            tlen += 3
            ar, hull_start = _legalize(t + 2, triangles, halfedges, X, Y, rho, m, e2, hull_tri, hull_prev,
                                       hull_start, stack)
            hull_tri[i] = ar
            hull_next[nn] = nn        # removed from the hull
            nn = q

        # walk backward from the other side
        if e == start:
            while True:
                q = hull_prev[e]
                if not _orient(x, y, X[q], Y[q], X[e], Y[e]):
                    break
                t = tlen
                triangles[t] = q; triangles[t + 1] = i; triangles[t + 2] = e
                _link(halfedges, t, -1); _link(halfedges, t + 1, hull_tri[e]); _link(halfedges, t + 2, hull_tri[q])
                tlen += 3
                ar, hull_start = _legalize(t + 2, triangles, halfedges, X, Y, rho, m, e2, hull_tri, hull_prev,
                                           hull_start, stack)
                hull_tri[q] = t
                hull_next[e] = e
                e = q

        hull_start = e
        hull_prev[i] = e
        hull_next[e] = i
        hull_prev[nn] = i
        hull_next[i] = nn
        hull_hash[_hash_key(x * sx, y * sy, cx, cy, hash_size)] = i
        hull_hash[_hash_key(X[e] * sx, Y[e] * sy, cx, cy, hash_size)] = e
    return triangles[:tlen], halfedges[:tlen], skipped


@mjit(nopython=True)
def _legalize(a, triangles, halfedges, X, Y, rho, m, e2, hull_tri, hull_prev, hull_start, stack):
    i = 0
    ar = 0
    while True:
        b = halfedges[a]
        a0 = a - a % 3
        ar = a0 + (a + 2) % 3
        if b == -1:
            if i == 0:
                break
            i -= 1
            a = stack[i]
            continue
        b0 = b - b % 3
        al = a0 + (a + 1) % 3
        bl = b0 + (b + 2) % 3
        p0 = triangles[ar]
        pr = triangles[a]
        pl = triangles[al]
        p1 = triangles[bl]
        if _in_circle(X[p0], Y[p0], X[pr], Y[pr], X[pl], Y[pl], X[p1], Y[p1], rho, m, e2):
            triangles[a] = p1
            triangles[b] = p0
            hbl = halfedges[bl]
            if hbl == -1:       # the flipped edge was on the hull: fix the hull triangle reference
                e = hull_start
                while True:
                    if hull_tri[e] == bl:
                        hull_tri[e] = a
                        break
                    e = hull_prev[e]
                    if e == hull_start:
                        break
            _link(halfedges, a, hbl)
            _link(halfedges, b, halfedges[ar])
            _link(halfedges, ar, bl)
            br = b0 + (b + 1) % 3
            if i >= stack.shape[0]:
                raise RuntimeError('delaunay: flip stack overflow')
            stack[i] = br
            i += 1
        else:
            if i == 0:
                break
            i -= 1
            a = stack[i]
    return ar, hull_start


@mjit(nopython=True, parallel=True)
def _check_triangles(triangles, halfedges, X, Y, rho, m, e2):
    """Numbers of inconsistent twins, triangles not strictly clockwise (`_cross` > 0) and edges not locally
    Delaunay."""
    n_half = triangles.shape[0]
    twins = 0
    turned = 0
    not_delaunay = 0
    for a in prange(n_half):
        a0 = a - a % 3
        p = triangles[a]
        q = triangles[a0 + (a + 1) % 3]
        if a % 3 == 0 and _cross(X[p], Y[p], X[q], Y[q], X[triangles[a + 2]], Y[triangles[a + 2]]) <= 0:
            turned += 1
        b = halfedges[a]
        if b < 0:
            continue
        b0 = b - b % 3
        if halfedges[b] != a or triangles[b] != q or triangles[b0 + (b + 1) % 3] != p:
            twins += 1
        elif a < b:
            p0 = triangles[a0 + (a + 2) % 3]
            p1 = triangles[b0 + (b + 2) % 3]
            if _in_circle(X[p0], Y[p0], X[p], Y[p], X[q], Y[q], X[p1], Y[p1], rho, m, e2):
                not_delaunay += 1
    return twins, turned, not_delaunay


@mjit(nopython=True)
def _check_hull(triangles, halfedges, X, Y, n):
    """Hull half-edges (-1 twin): their number, and 0 if they make one cycle that turns one way (as the
    triangles, `_cross` >= 0, straight on but no reversal) and once around, else 1."""
    start = np.full(n, -1, np.int32)
    n_hull = 0
    for a in range(triangles.shape[0]):
        if halfedges[a] < 0:
            n_hull += 1
            p = triangles[a]
            if start[p] != -1:
                return n_hull, 1
            start[p] = a
    if n_hull < 3:
        return n_hull, 1
    first = -1
    for a in range(triangles.shape[0]):
        if halfedges[a] < 0:
            first = a
            break
    a = first
    steps = 0
    wraps = 0
    while True:
        p = triangles[a]
        q = triangles[a - a % 3 + (a + 1) % 3]
        b = start[q]
        if b < 0:
            return n_hull, 1
        r = triangles[b - b % 3 + (b + 1) % 3]
        c = _cross(X[p], Y[p], X[q], Y[q], X[r], Y[r])
        ux, uy = X[q] - X[p], Y[q] - Y[p]
        vx, vy = X[r] - X[q], Y[r] - Y[q]
        if c < 0 or (c == 0 and ux * vx + uy * vy <= 0):
            return n_hull, 1
        # direction classes by angle: lower (-pi, 0], upper (0, pi]; the angle decreases (`_cross` > 0), so
        # every turn around has one upper -> lower change
        lower_u = uy < 0 or (uy == 0 and ux > 0)
        lower_v = vy < 0 or (vy == 0 and vx > 0)
        if lower_v and not lower_u:
            wraps += 1
        steps += 1
        a = b
        if a == first or steps > n_hull:
            break
    return n_hull, (0 if a == first and steps == n_hull and wraps == 1 else 1)


def _check(tri, half, X, Y, rho, m, e):
    """Raise RuntimeError if the half-edges are not a Delaunay triangulation of the convex hull of the points."""
    twins, turned, not_delaunay = _check_triangles(tri, half, X, Y, rho, m, e)
    n_hull, bad_hull = _check_hull(tri, half, X, Y, X.shape[0])
    n_tri = tri.shape[0] // 3
    problems = []
    if twins:
        problems.append(f'{twins} inconsistent twin half-edges')
    if turned:
        problems.append(f'{turned} triangles not strictly clockwise')
    if n_tri != 2 * X.shape[0] - n_hull - 2:
        problems.append(f'{n_tri} triangles for {X.shape[0]} points and {n_hull} hull edges (not a disk)')
    if bad_hull:
        problems.append('the hull is not a convex polygon going once around')
    if not_delaunay:
        problems.append(f'{not_delaunay} edges not locally Delaunay')
    if problems:
        raise RuntimeError('delaunay: invalid triangulation: ' + ', '.join(problems))


@mjit(nopython=True)
def _distances(X, Y, sx, sy, cx, cy):
    d = np.empty(X.shape[0], np.float64)
    for i in range(X.shape[0]):
        d[i] = (X[i] * sx - cx) ** 2 + (Y[i] * sy - cy) ** 2
    return d


@mjit(nopython=True)
def _break_ties(ids, d, X, Y):
    """Within runs of equal distance, order by (x, y), so the order does not depend on the input order
    (insertion sort: runs are short)."""
    n = ids.shape[0]
    i = 0
    while i < n:
        j = i + 1
        while j < n and d[ids[j]] == d[ids[i]]:
            j += 1
        for a in range(i + 1, j):
            v = ids[a]
            b = a - 1
            while b >= i and (X[ids[b]] > X[v] or (X[ids[b]] == X[v] and Y[ids[b]] > Y[v])):
                ids[b + 1] = ids[b]
                b -= 1
            ids[b + 1] = v
        i = j
    return ids


def _grid(x, y, x_spacing, y_spacing):
    """Integer coordinates relative to their minimum (int64), the spacings and rho = (y / x spacing)**2 = m 2**e."""
    X, Y = (np.asarray(v) for v in (x, y))
    if X.ndim != 1 or X.shape != Y.shape:
        raise ArgumentError(f'x and y must have the same shape (n,), got {X.shape} and {Y.shape}')
    for name, v in (('x', X), ('y', Y)):
        if v.dtype.kind not in 'iuf':
            raise ArgumentError(f'{name} must be numbers, got dtype {v.dtype}')
        if v.dtype.kind == 'f' and not (np.isfinite(v).all() and (v == np.round(v)).all()):
            raise ArgumentError(f'{name} must be integer grid coordinates (e.g. pixel indices) without nan; '
                                f'give the length of a grid step as {name}_spacing')
    if X.shape[0] < 3:
        raise ArgumentError('need at least 3 points')
    if 6 * X.shape[0] >= 2 ** 31:
        raise ArgumentError(f'{X.shape[0]} points: too many for the int32 half-edge indices')
    sx, sy = float(x_spacing), float(y_spacing)
    if not (np.isfinite(sx) and np.isfinite(sy) and sx > 0 and sy > 0):
        raise ArgumentError(f'x_spacing and y_spacing must be positive, got {x_spacing} and {y_spacing}')
    if not 1 / _MAX_RATIO <= sy / sx <= _MAX_RATIO:
        raise ArgumentError(f'y_spacing / x_spacing must be within {1 / _MAX_RATIO:g} and {_MAX_RATIO:g}, got {sy / sx:g}')
    out = []
    for name, v in (('x', X), ('y', Y)):
        lo, hi = v.min(), v.max()
        if float(hi) - float(lo) >= _MAX_SPAN:
            raise ArgumentError(f'the span of {name} must be below 2**31, got {float(hi) - float(lo):g}')
        out.append((v - lo).astype(np.int64))
    rho = (sy / sx) ** 2
    f, E = math.frexp(rho)
    return out[0], out[1], sx, sy, rho, int(f * 2.0 ** 53), E - 53


def delaunay_halfedges(x, y, x_spacing=1.0, y_spacing=1.0):
    """Delaunay triangulation of unique points on a grid as half-edges.

    The triangulation is the exact Delaunay triangulation in the metric (x x_spacing, y y_spacing), e.g. of the
    radar pixels of the points in meters; cocircular points are decided independently of the point order.

    Parameters
    ----------
    x : np.ndarray
        x coordinate on the grid, integers (e.g. the range pixel index), shape (n,); a span below 2**31
    y : np.ndarray
        y coordinate on the grid, integers (e.g. the azimuth pixel index), shape (n,); a span below 2**31
    x_spacing : float, default: 1.0
        length of a step of x, e.g. the range pixel spacing in meters; positive
    y_spacing : float, default: 1.0
        length of a step of y in the unit of `x_spacing`; positive, 1e-6 to 1e6 times `x_spacing`

    Returns
    -------
    tri : np.ndarray
        start vertex of every half-edge, shape (3 * n_tri,), np.int32; triangles are clockwise
    half : np.ndarray
        twin half-edge, shape (3 * n_tri,), np.int32; -1 on the convex hull
    """
    X, Y, sx, sy, rho, m, e = _grid(x, y, x_spacing, y_spacing)
    i0, i1, i2 = _seeds(X, Y, sx, sy)
    if i1 == -1 or i2 == -1:
        raise ValueError('points are collinear or duplicated')
    if _orient(X[i0], Y[i0], X[i1], Y[i1], X[i2], Y[i2]):
        i1, i2 = i2, i1
    cx, cy = _circumcenter(X[i0] * sx, Y[i0] * sy, X[i1] * sx, Y[i1] * sy, X[i2] * sx, Y[i2] * sy)
    d = _distances(X, Y, sx, sy, cx, cy)
    ids = _break_ties(np.argsort(d), d, X, Y)     # by distance, ties by coordinates; numpy's argsort is fastest
    del d
    tri, half, skipped = _sweep(X, Y, sx, sy, rho, m, e, ids, i0, i1, i2, cx, cy)
    if skipped:
        n_unique = np.unique(X * (int(Y.max()) + 1) + Y).shape[0]
        if n_unique < X.shape[0]:
            raise ValueError(f'{X.shape[0] - n_unique} points have the coordinates of another point')
        # a point inside the hull when it is added: the order by floating point distance failed
        raise RuntimeError(f'delaunay: {skipped} points were not triangulated (insertion order)')
    _check(tri, half, X, Y, rho, m, e)
    return tri, half


def delaunay(x, y, x_spacing=1.0, y_spacing=1.0):
    """Delaunay triangulation of unique points on a grid in the format of scipy.spatial.Delaunay.

    The triangulation is the exact Delaunay triangulation in the metric (x x_spacing, y y_spacing), e.g. of the
    radar pixels of the points in meters; cocircular points are decided independently of the point order.

    Parameters
    ----------
    x : np.ndarray
        x coordinate on the grid, integers (e.g. the range pixel index), shape (n,); a span below 2**31
    y : np.ndarray
        y coordinate on the grid, integers (e.g. the azimuth pixel index), shape (n,); a span below 2**31
    x_spacing : float, default: 1.0
        length of a step of x, e.g. the range pixel spacing in meters; positive
    y_spacing : float, default: 1.0
        length of a step of y in the unit of `x_spacing`; positive, 1e-6 to 1e6 times `x_spacing`

    Returns
    -------
    simplices : np.ndarray
        vertices of the triangles, counter clockwise, shape (n_tri, 3)
    neighbors : np.ndarray
        neighbors[t, k] is the triangle opposite vertex k of triangle t, -1 on the hull, shape (n_tri, 3)
    """
    tri, half = delaunay_halfedges(x, y, x_spacing, y_spacing)
    simplices = tri.reshape(-1, 3)
    opp = half.reshape(-1, 3)
    neighbors = np.full(simplices.shape, -1, np.int64)
    for j in range(3):   # half-edge j goes from vertex j to vertex j+1; the vertex opposite to it is j+2
        neighbors[:, (j + 2) % 3] = np.where(opp[:, j] >= 0, opp[:, j] // 3, -1)
    # clockwise -> counter clockwise: swap vertices 1 and 2 and the neighbors opposite them
    return np.ascontiguousarray(simplices[:, [0, 2, 1]]), np.ascontiguousarray(neighbors[:, [0, 2, 1]])
