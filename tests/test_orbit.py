"""Slant ranges, look vectors and perpendicular baselines from the orbit state vectors (moraine.api.utils_.orbit), on synthetic
orbits."""
import math

import numpy as np
import pytest
from pyproj import Transformer

from moraine.api.utils_ import orbit
from moraine.api.utils_.orbit import bperp, look_vector, slant_range
from moraine.api.utils_ import ArgumentError

A, H, V = 6378137.0, 700e3, 7000.0     # WGS84 semi-major axis, orbit height, speed


def _line(x, y, t0=0.0, dt=10.0, n=15):
    """state vectors (n, dt s apart) of a straight orbit along z through (x, y), at z = V (t + t0) centred on the
    equator"""
    t = np.arange(n)*dt
    pos = np.stack([np.full(n, x), np.full(n, y), V*(t + t0 - (n - 1)*dt/2)], -1)
    return t, pos, np.tile([0.0, 0.0, V], (n, 1))


def _circle(r, t0=0.0, dt=10.0, n=15):
    """state vectors (n, dt s apart) of a circular polar orbit of radius r over longitude 0, at the angle
    w (t + t0) from the equator, centred on the equator"""
    w = math.sqrt(3.986004418e14/r**3)
    t = np.arange(n)*dt
    a = w*(t + t0 - (n - 1)*dt/2)
    pos = np.stack([r*np.cos(a), np.zeros(n), r*np.sin(a)], -1)
    return t, pos, np.stack([-r*w*np.sin(a), np.zeros(n), r*w*np.cos(a)], -1)


def _points(n, seed=0):
    """points right of the orbits, near the equator"""
    rng = np.random.default_rng(seed)
    return rng.uniform(2.5, 5.5, n), rng.uniform(-1, 1, n), rng.uniform(0, 2000, n).astype(np.float32)


def _ecef(lon, lat, hgt):
    """earth centred, earth fixed coordinates (pyproj) and the upward normal of the ellipsoid"""
    x, y, z = Transformer.from_crs('EPSG:4979', 'EPSG:4978', always_xy=True).transform(lon, lat, np.float64(hgt))
    phi, lam = np.radians(lat), np.radians(lon)
    return np.stack([x, y, z], -1), np.stack([np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)], -1)


def _perp(S, w, P, up):
    """unit vector perpendicular to the line of sight from S to P and to the flight direction w, pointing upwards"""
    u = P - S
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    n = np.cross(u, w)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n*np.sign((n*up).sum(-1, keepdims=True))


def _stack(*orbits):
    return tuple(np.stack(a) for a in zip(*orbits))


def test_geodetic_to_ecef_as_pyproj():
    lon, lat, hgt = _points(50)
    lat = np.linspace(-89, 89, 50)
    P, up = _ecef(lon, lat, hgt)
    for i in range(50):
        x = orbit._geodetic_to_ecef(lon[i], lat[i], np.float64(hgt[i]))
        np.testing.assert_allclose(x[:3], P[i], rtol=0, atol=1e-6)
        np.testing.assert_allclose(x[3:], up[i], rtol=0, atol=1e-12)


def test_slant_range_straight_orbit():
    """a satellite on a straight line along z sees a point at the z of the point: the range is the distance in the x-y
    plane, for points in an array of any shape and any time origin"""
    lon, lat, hgt = _points(2000)
    P, _ = _ecef(lon, lat, hgt)
    expected = np.hypot(P[:, 0] - (A + H), P[:, 1] - 150.0)
    for t0 in (0.0, 3.7):
        R = slant_range(lon, lat, hgt, *_line(A + H, 150.0, t0))
        assert R.shape == (2000,) and R.dtype == np.float64
        np.testing.assert_allclose(R, expected, rtol=0, atol=1e-6)
    grid = slant_range(*(a.reshape(40, 50) for a in (lon, lat, hgt)), *_line(A + H, 150.0))
    np.testing.assert_allclose(grid, expected.reshape(40, 50), rtol=0, atol=1e-6)


@pytest.mark.parametrize('dt, n', [(10.0, 15), (60.0, 11)])
def test_slant_range_circular_orbit(dt, n):
    """state vectors 10 s or 60 s apart on a curved orbit: the range is the distance to the closest point of the circle,
    1e-4 m at most from it, 0.02 rad of the flattening phase at C band, at the ends of an orbit with 60 s"""
    r = A + H
    lon, lat, hgt = _points(500, seed=1)
    P, _ = _ecef(lon, lat, hgt)
    expected = np.hypot(np.hypot(P[:, 0], P[:, 2]) - r, P[:, 1])
    np.testing.assert_allclose(slant_range(lon, lat, hgt, *_circle(r, 0.0, dt, n)), expected, rtol=0, atol=1e-4)


def test_slant_range_nan_and_errors():
    orbit = _line(A + H, 0.0)
    lon = np.array([[3.0, np.nan, 3.0, 3.0], [3.0, 3.0, 3.0, 3.0]])
    lat = np.array([[0.0, 0.0, 0.0, np.nan], [0.0, 20.0, 0.0, 0.0]])    # 20 degrees north: beyond the end of the orbit
    hgt = np.array([[0.0, 0.0, np.nan, 0.0], [0.0, 0.0, 10.0, 0.0]], dtype=np.float32)
    R = slant_range(lon, lat, hgt, *orbit)
    np.testing.assert_array_equal(np.isnan(R), [[False, True, True, True], [False, True, False, False]])
    with pytest.raises(ArgumentError, match='same shape'):
        slant_range(lon, lat[0], hgt, *orbit)
    with pytest.raises(ArgumentError, match=r'n_state_vectors, 3\)'):
        slant_range(lon, lat, hgt, *(a[None] for a in orbit))             # the orbits of `bperp`
    with pytest.raises(ValueError, match='at least 4 state vectors at increasing times'):
        slant_range(lon, lat, hgt, *(a[:3] for a in orbit))


@pytest.mark.parametrize('side', [1, -1])
def test_look_vector(gpu, side):
    """the direction from the point to the satellite in its east, north, up frame, for points on both sides of an orbit;
    nan like the slant range"""
    xp = pytest.importorskip('cupy') if gpu else np
    lon, lat, hgt = _points(2000)
    lon, lat = side*lon, lat + 0.5
    P, up = _ecef(lon, lat, hgt)
    S = np.stack([np.full(2000, A + H), np.full(2000, 150.0), P[:, 2]], -1)     # at the z of the point
    u = (S - P)/np.linalg.norm(S - P, axis=1, keepdims=True)
    lam = np.radians(lon)
    e = np.stack([-np.sin(lam), np.cos(lam), 0*lam], -1)
    n = np.cross(up, e)
    lon[5], lat[7], hgt[11], lat[13] = np.nan, np.nan, np.nan, 20.0              # the last one is not seen
    theta, phi = look_vector(*(xp.asarray(a.reshape(40, 50)) for a in (lon, lat, hgt)), *_line(A + H, 150.0))
    assert theta.shape == phi.shape == (40, 50) and theta.dtype == phi.dtype == np.float64
    theta, phi = (np.asarray(a.get() if gpu else a).reshape(-1) for a in (theta, phi))
    nan = np.isin(np.arange(2000), (5, 7, 11, 13))
    np.testing.assert_array_equal(np.isnan(theta), nan)
    np.testing.assert_array_equal(np.isnan(phi), nan)
    np.testing.assert_allclose(theta[~nan], np.arcsin((u*up).sum(-1))[~nan], rtol=0, atol=1e-11)
    d = phi[~nan] - np.arctan2((u*n).sum(-1), (u*e).sum(-1))[~nan]
    assert abs((d + np.pi) % (2*np.pi) - np.pi).max() < 1e-11
    west = abs(phi[~nan]) > 3                                                    # points in the east look to the west
    assert west.all() if side == 1 else not west.any()


def test_flatten_gives_the_phase_of_the_reference(gpu):
    """a scatterer seen from two orbits has the phases -4 pi/lambda R: flattened, the secondary image has that of the
    reference, to the precision of complex64"""
    xp = pytest.importorskip('cupy') if gpu else np
    lon, lat, hgt = (xp.asarray(a.reshape(40, 50)) for a in _points(2000))
    R0, R1 = (slant_range(lon, lat, hgt, *_circle(A + H + dr, t0)) for dr, t0 in ((0.0, 0.0), (150.0, 2.2)))
    assert float(xp.ptp(R1 - R0)) > 10                                   # many cycles
    lam = 0.0555
    s0, s1 = (xp.exp(-4j*np.pi/lam*R).astype(np.complex64) for R in (R0, R1))
    s1[3, 4], R1[5, 6] = np.nan, np.nan
    flat = orbit._flatten(s1, R1, R0, lam)
    assert flat.shape == (40, 50) and flat.dtype == np.complex64
    nan = np.zeros((40, 50), bool)
    nan[3, 4] = nan[5, 6] = True
    flat, s0 = (np.asarray(a.get() if gpu else a) for a in (flat, s0))
    np.testing.assert_array_equal(np.isnan(flat), nan)
    np.testing.assert_allclose(flat[~nan], s0[~nan], rtol=0, atol=1e-6)


def test_bperp_parallel_straight_orbits():
    """Parallel straight orbits: the satellites see a point at the same z, the baseline is their offset in the x-y
    plane; the orbits of the images have different time origins."""
    offsets = [(0.0, 0.0, 0.0), (40.0, 150.0, 3.7), (-25.0, -80.0, -2.1)]
    otime, opos, ovel = _stack(*(_line(A + H + dx, dy, t0) for dx, dy, t0 in offsets))
    lon, lat, hgt = _points(2000)
    B = bperp(lon, lat, hgt, otime, opos, ovel, ref=0)
    assert B.shape == (2000, 3) and B.dtype == np.float32
    assert (B[:, 0] == 0).all()
    P, up = _ecef(lon, lat, hgt)
    S = np.stack([np.full(2000, A + H), np.zeros(2000), P[:, 2]], -1)
    n = _perp(S, np.array([0, 0, 1.0]), P, up)
    for j, (dx, dy, _) in enumerate(offsets[1:], 1):
        np.testing.assert_allclose(B[:, j], (n*[dx, dy, 0.0]).sum(-1), rtol=0, atol=1e-4)
    # another reference: the baselines relative to image 1
    B1 = bperp(lon, lat, hgt, otime, opos, ovel, ref=1)
    assert (B1[:, 1] == 0).all()
    S1 = S + [40.0, 150.0, 0.0]
    n1 = _perp(S1, np.array([0, 0, 1.0]), P, up)
    np.testing.assert_allclose(B1[:, 0], (n1*[-40.0, -150.0, 0.0]).sum(-1), rtol=0, atol=1e-4)


def test_bperp_is_the_height_sensitivity_of_the_range_difference():
    """Moving a pixel up on the range circle of the reference changes the range of image j relative to the reference
    by -bperp / (R sin(incidence)) per meter of height."""
    otime, opos, ovel = _stack(_line(A + H, 0.0), _line(A + H + 40.0, 150.0, 3.7), _line(A + H - 90.0, 30.0, -1.0))
    lon, lat, hgt = _points(20, seed=3)
    B = bperp(lon, lat, hgt, otime, opos, ovel, ref=0)
    P, up = _ecef(lon, lat, hgt)
    inv = Transformer.from_crs('EPSG:4978', 'EPSG:4979', always_xy=True)
    for i in range(20):
        S = np.array([A + H, 0.0, P[i, 2]])
        R = np.linalg.norm(P[i] - S)
        u = (P[i] - S)/R
        n = _perp(S, np.array([0, 0, 1.0]), P[i], up[i])
        sin_inc = math.sqrt(1 - (u @ up[i])**2)
        P2 = S + R*(math.cos(1e-5)*u + math.sin(1e-5)*n)      # same range, 1e-5 rad upwards on the range circle
        dh = inv.transform(*P2)[2] - float(hgt[i])
        for j, b in ((1, [40.0, 150.0, 0.0]), (2, [-90.0, 30.0, 0.0])):
            Sj = S + b
            ddrho = (np.linalg.norm(P2 - Sj) - R) - (np.linalg.norm(P[i] - Sj) - R)
            np.testing.assert_allclose(ddrho/dh, -B[i, j]/(R*sin_inc), rtol=1e-3)


@pytest.mark.parametrize('dt, n', [(10.0, 15), (60.0, 11)])
def test_bperp_circular_orbits(dt, n):
    """A curved orbit, state vectors 10 s or 60 s apart: the same path sampled at other times has no baseline; an
    orbit 100 m higher in the same plane has the baseline of the radial offset."""
    r = A + H
    otime, opos, ovel = _stack(_circle(r, 0.0, dt, n), _circle(r, 4.3, dt, n), _circle(r + 100.0, 0.0, dt, n))
    lon, lat, hgt = _points(500, seed=1)
    B = bperp(lon, lat, hgt, otime, opos, ovel, ref=0)
    np.testing.assert_allclose(B[:, 1], 0, atol=1e-3)
    P, up = _ecef(lon, lat, hgt)
    a = np.arctan2(P[:, 2], P[:, 0])                       # zero Doppler on a circle: the velocity is normal to P
    S = r*np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], -1)
    w = np.stack([-np.sin(a), np.zeros_like(a), np.cos(a)], -1)
    n = _perp(S, w, P, up)
    np.testing.assert_allclose(B[:, 2], 100.0*(n*S/r).sum(-1), rtol=0, atol=1e-3)


def test_bperp_nan_and_points_not_seen():
    otime, opos, ovel = _stack(_line(A + H, 0.0), _line(A + H + 40.0, 150.0))
    lon = np.array([[3.0, np.nan, 3.0], [3.0, 3.0, 3.0]])
    lat = np.array([[0.0, 0.0, 0.0], [0.0, 20.0, 0.0]])    # 20 degrees north: beyond the end of the orbits
    hgt = np.array([[0.0, 0.0, np.nan], [0.0, 0.0, 10.0]], dtype=np.float32)
    B = bperp(lon, lat, hgt, otime, opos, ovel)
    assert B.shape == (2, 3, 2)
    expect_nan = np.array([[False, True, True], [False, True, False]])
    assert (np.isnan(B).all(-1) == expect_nan).all() and not np.isnan(B[~expect_nan]).any()


def test_bperp_input_errors():
    otime, opos, ovel = _stack(_line(A + H, 0.0), _line(A + H + 40.0, 150.0))
    lon, lat, hgt = _points(5)
    with pytest.raises(ArgumentError, match='same shape'):
        bperp(lon, lat[:4], hgt, otime, opos, ovel)
    with pytest.raises(ArgumentError, match='ref'):
        bperp(lon, lat, hgt, otime, opos, ovel, ref=2)
    with pytest.raises(ValueError, match='increasing'):
        bperp(lon, lat, hgt, otime[:, ::-1], opos, ovel)
    with pytest.raises(ArgumentError, match='shape'):
        bperp(lon, lat, hgt, otime, opos[:, :, :2], ovel)
