"""Satellite orbits: slant ranges, look vectors and perpendicular baselines at points on the ground, from the state
vectors of the orbits, independent of the SAR processor"""

__all__ = ['slant_range', 'look_vector', 'bperp']

import math

import numpy as np
from numba import prange

from .device import get_array_module, is_cuda_available
from .jit import launch_per_point, mcuda_jit, ngjit, ngpjit
from .errors import ArgumentError

# WGS84 ellipsoid
_A = 6378137.0
_F = 1/298.257223563
_E2 = _F*(2 - _F)

# The orbit of an image is given by state vectors: time, position and velocity in an earth centred, earth fixed frame,
# e.g. 10 s or 60 s apart. Between two samples the position is the cubic Hermite polynomial of the positions and
# velocities at both ends; its error is below (dt/2)^4/24 max|x''''|, with x'''' ~ omega^4 r ~ 1e-5 m/s^4 on a low
# orbit: 0.2 mm for samples 10 s apart, but 0.3 m for 60 s. The state vectors are therefore first resampled every
# _STEP s by Lagrange interpolation of the positions and of the velocities over the _ORDER nearest state vectors (error
# ~ max|x^(8)| prod|t - t_i| / 8! ~ omega^8 r 50 dt^8 / 8!: 5e-5 m at the ends of an orbit with 60 s, much less
# inside), then interpolated by the Hermite polynomials of these samples (2e-8 m). The velocity and the acceleration
# are the derivatives of the Hermite polynomial.
#
# The satellite sees a point P at the zero-Doppler time t, where f(t) = (S(t) - P).V(t) = 0. f'(t) = |V|^2 + (S - P).A
# is positive on any orbit (|V|^2 ~ 5e7, |S - P| |A| ~ 7e6 m^2/s^2), so f increases with time: the interval of the
# state vectors where f changes sign is found by bisection, then Newton iterations converge in a few steps. The
# satellite of every image is taken at its own zero-Doppler time of P, so the time axes of the orbits of different
# images need not be related.
#
# The baseline b = S_j - S_ref is split along the line of sight u of the reference satellite to P, its velocity w (u
# and w are perpendicular at zero Doppler) and n = u x w, the direction perpendicular to both. The perpendicular
# baseline is b.n with n pointing upwards at P (n.up = sin of the incidence angle > 0): moving a pixel up by dh on its
# range circle changes the range of the satellite of image j relative to that of the reference by
# -b.n dh / (R sin(incidence)).
#
# An image resampled to the grid of the reference has at a pixel P the phase -4 pi/lambda R_j(P) of its own range (the
# resampling moves the values and leaves their phase). Multiplied by exp(i 4 pi/lambda (R_j(P) - R_ref(P))) it has the
# phase of the range of the reference, so the interferograms keep neither the flat earth nor the topography.

_STEP = 1.0     # s, time step of the resampled orbits
_ORDER = 8      # state vectors in the Lagrange interpolation

def _resample(t, pos, vel, n_out):
    """positions and velocities of one orbit at n_out times evenly spaced over the times of its state vectors, by
    Lagrange interpolation over the _ORDER nearest state vectors"""
    n = t.shape[0]
    m = min(_ORDER, n)
    t_out = np.linspace(t[0], t[-1], n_out)
    k0 = np.clip(np.searchsorted(t, t_out) - m//2, 0, n - m)
    idx = k0[:, None] + np.arange(m)
    tn = t[idx]
    w = np.ones((n_out, m))
    for i in range(m):
        for j in range(m):
            if j != i:
                w[:, i] *= (t_out - tn[:, j])/(tn[:, i] - tn[:, j])
    return t_out, (w[:, :, None]*pos[idx]).sum(1), (w[:, :, None]*vel[idx]).sum(1)

@ngjit
def _geodetic_to_ecef(lon, lat, hgt):
    """earth centred, earth fixed coordinates (m) of a point at longitude, latitude (degrees) and height above the
    WGS84 ellipsoid (m), and the unit normal of the ellipsoid there (upwards)"""
    phi = lat*math.pi/180
    lam = lon*math.pi/180
    sphi = math.sin(phi)
    cphi = math.cos(phi)
    slam = math.sin(lam)
    clam = math.cos(lam)
    N = _A/math.sqrt(1 - _E2*sphi*sphi)
    x = (N + hgt)*cphi*clam
    y = (N + hgt)*cphi*slam
    z = (N*(1 - _E2) + hgt)*sphi
    return x, y, z, cphi*clam, cphi*slam, sphi

@ngjit
def _comb(c0, c1, c2, c3, k, c, pos, vel):
    return c0*pos[k, c] + c1*vel[k, c] + c2*pos[k+1, c] + c3*vel[k+1, c]

@ngjit
def _hermite(t, k, tt, pos, vel):
    """position, velocity and acceleration of one orbit at time t, by the cubic Hermite polynomial of the state
    vectors k and k + 1"""
    h = tt[k+1] - tt[k]
    s = (t - tt[k])/h
    s2 = s*s
    s3 = s2*s
    # basis of the position, of the velocity and of the acceleration, for (position k, velocity k, position k + 1,
    # velocity k + 1)
    b0, b1, b2, b3 = 2*s3 - 3*s2 + 1, (s3 - 2*s2 + s)*h, -2*s3 + 3*s2, (s3 - s2)*h
    d0, d1, d2, d3 = (6*s2 - 6*s)/h, 3*s2 - 4*s + 1, (-6*s2 + 6*s)/h, 3*s2 - 2*s
    e0, e1, e2, e3 = (12*s - 6)/(h*h), (6*s - 4)/h, (-12*s + 6)/(h*h), (6*s - 2)/h
    return (_comb(b0, b1, b2, b3, k, 0, pos, vel), _comb(b0, b1, b2, b3, k, 1, pos, vel),
            _comb(b0, b1, b2, b3, k, 2, pos, vel),
            _comb(d0, d1, d2, d3, k, 0, pos, vel), _comb(d0, d1, d2, d3, k, 1, pos, vel),
            _comb(d0, d1, d2, d3, k, 2, pos, vel),
            _comb(e0, e1, e2, e3, k, 0, pos, vel), _comb(e0, e1, e2, e3, k, 1, pos, vel),
            _comb(e0, e1, e2, e3, k, 2, pos, vel))

@ngjit
def _doppler_at_node(k, pos, vel, px, py, pz):
    return (pos[k, 0] - px)*vel[k, 0] + (pos[k, 1] - py)*vel[k, 1] + (pos[k, 2] - pz)*vel[k, 2]

@ngjit
def _zero_doppler(tt, pos, vel, px, py, pz):
    """zero-Doppler time of the point (px, py, pz) on one orbit and the position and velocity of the satellite then;
    nan if the satellite does not see the point within the time of the state vectors"""
    n = tt.shape[0]
    nan = np.nan
    lo = 0
    hi = n - 1
    flo = _doppler_at_node(lo, pos, vel, px, py, pz)
    fhi = _doppler_at_node(hi, pos, vel, px, py, pz)
    if not (flo <= 0 <= fhi):
        return nan, nan, nan, nan, nan, nan, nan
    while hi - lo > 1:
        mid = (lo + hi)//2
        fmid = _doppler_at_node(mid, pos, vel, px, py, pz)
        if fmid <= 0:
            lo = mid
            flo = fmid
        else:
            hi = mid
            fhi = fmid
    k = lo
    t = tt[lo] - flo*(tt[hi] - tt[lo])/(fhi - flo) if fhi > flo else tt[lo]
    for it in range(30):
        while k > 0 and t < tt[k]:
            k -= 1
        while k < n - 2 and t > tt[k+1]:
            k += 1
        sx, sy, sz, vx, vy, vz, ax, ay, az = _hermite(t, k, tt, pos, vel)
        dx = sx - px
        dy = sy - py
        dz = sz - pz
        f = dx*vx + dy*vy + dz*vz
        fp = vx*vx + vy*vy + vz*vz + dx*ax + dy*ay + dz*az
        dt = f/fp
        t -= dt
        if abs(dt) < 1e-10:
            break
    while k > 0 and t < tt[k]:
        k -= 1
    while k < n - 2 and t > tt[k+1]:
        k += 1
    sx, sy, sz, vx, vy, vz, ax, ay, az = _hermite(t, k, tt, pos, vel)
    return t, sx, sy, sz, vx, vy, vz

@ngjit
def _bperp_point(i, lon, lat, hgt, tt, pos, vel, ref, out):
    """perpendicular baseline (m) of every image at point i"""
    nimages = tt.shape[0]
    lo = lon[i]
    la = lat[i]
    h = np.float64(hgt[i])
    for j in range(nimages):
        out[i, j] = np.nan
    if not (math.isfinite(lo) and math.isfinite(la) and math.isfinite(h)):
        return
    px, py, pz, upx, upy, upz = _geodetic_to_ecef(lo, la, h)
    t, rx, ry, rz, rvx, rvy, rvz = _zero_doppler(tt[ref], pos[ref], vel[ref], px, py, pz)
    if not math.isfinite(t):
        return
    # line of sight u from the reference satellite to P, its velocity w, n = u x w pointing upwards at P
    ux = px - rx
    uy = py - ry
    uz = pz - rz
    r = math.sqrt(ux*ux + uy*uy + uz*uz)
    ux /= r
    uy /= r
    uz /= r
    w = math.sqrt(rvx*rvx + rvy*rvy + rvz*rvz)
    wx = rvx/w
    wy = rvy/w
    wz = rvz/w
    nx = uy*wz - uz*wy
    ny = uz*wx - ux*wz
    nz = ux*wy - uy*wx
    nn = math.sqrt(nx*nx + ny*ny + nz*nz)
    if nx*upx + ny*upy + nz*upz < 0:
        nn = -nn
    nx /= nn
    ny /= nn
    nz /= nn
    for j in range(nimages):
        if j == ref:
            out[i, j] = 0
            continue
        t, sx, sy, sz, vx, vy, vz = _zero_doppler(tt[j], pos[j], vel[j], px, py, pz)
        out[i, j] = (sx - rx)*nx + (sy - ry)*ny + (sz - rz)*nz

@ngpjit
def _bperp_numba(lon, lat, hgt, tt, pos, vel, ref, out):
    for i in prange(lon.shape[0]):
        _bperp_point(i, lon, lat, hgt, tt, pos, vel, ref, out)

if is_cuda_available():
    from numba import cuda

    @mcuda_jit()
    def _bperp_cuda(lon, lat, hgt, tt, pos, vel, ref, out):
        i = cuda.grid(1)
        if i < lon.shape[0]:
            _bperp_point(i, lon, lat, hgt, tt, pos, vel, ref, out)

@ngjit
def _slant_range_point(i, lon, lat, hgt, tt, pos, vel, out):
    """range (m) from the satellite of one orbit to point i"""
    lo = lon[i]
    la = lat[i]
    h = np.float64(hgt[i])
    out[i] = np.nan
    if not (math.isfinite(lo) and math.isfinite(la) and math.isfinite(h)):
        return
    px, py, pz, upx, upy, upz = _geodetic_to_ecef(lo, la, h)
    t, sx, sy, sz, vx, vy, vz = _zero_doppler(tt, pos, vel, px, py, pz)
    out[i] = math.sqrt((sx - px)**2 + (sy - py)**2 + (sz - pz)**2)

@ngpjit
def _slant_range_numba(lon, lat, hgt, tt, pos, vel, out):
    for i in prange(lon.shape[0]):
        _slant_range_point(i, lon, lat, hgt, tt, pos, vel, out)

@ngjit
def _look_vector_point(i, lon, lat, hgt, tt, pos, vel, theta, phi):
    """elevation and orientation angle (rad) of the direction from point i to the satellite of one orbit"""
    lo = lon[i]
    la = lat[i]
    h = np.float64(hgt[i])
    theta[i] = np.nan
    phi[i] = np.nan
    if not (math.isfinite(lo) and math.isfinite(la) and math.isfinite(h)):
        return
    px, py, pz, upx, upy, upz = _geodetic_to_ecef(lo, la, h)
    t, sx, sy, sz, vx, vy, vz = _zero_doppler(tt, pos, vel, px, py, pz)
    if not math.isfinite(t):
        return
    dx = sx - px
    dy = sy - py
    dz = sz - pz
    slam = math.sin(lo*math.pi/180)
    clam = math.cos(lo*math.pi/180)
    sphi = math.sin(la*math.pi/180)
    cphi = math.cos(la*math.pi/180)
    east = clam*dy - slam*dx
    north = cphi*dz - sphi*(clam*dx + slam*dy)
    up = dx*upx + dy*upy + dz*upz
    theta[i] = math.atan2(up, math.sqrt(east*east + north*north))
    phi[i] = math.atan2(north, east)

@ngpjit
def _look_vector_numba(lon, lat, hgt, tt, pos, vel, theta, phi):
    for i in prange(lon.shape[0]):
        _look_vector_point(i, lon, lat, hgt, tt, pos, vel, theta, phi)

@ngjit
def _flatten_point(i, slc, rho, ref_rho, k, out):
    """value i of an image with the phase of the range of the reference; k: radians per meter"""
    a = k*(rho[i] - ref_rho[i])
    out[i] = slc[i]*complex(math.cos(a), math.sin(a))

@ngpjit
def _flatten_numba(slc, rho, ref_rho, k, out):
    for i in prange(slc.shape[0]):
        _flatten_point(i, slc, rho, ref_rho, k, out)

if is_cuda_available():
    @mcuda_jit()
    def _slant_range_cuda(lon, lat, hgt, tt, pos, vel, out):
        i = cuda.grid(1)
        if i < lon.shape[0]:
            _slant_range_point(i, lon, lat, hgt, tt, pos, vel, out)

    @mcuda_jit()
    def _look_vector_cuda(lon, lat, hgt, tt, pos, vel, theta, phi):
        i = cuda.grid(1)
        if i < lon.shape[0]:
            _look_vector_point(i, lon, lat, hgt, tt, pos, vel, theta, phi)

    @mcuda_jit()
    def _flatten_cuda(slc, rho, ref_rho, k, out):
        i = cuda.grid(1)
        if i < slc.shape[0]:
            _flatten_point(i, slc, rho, ref_rho, k, out)

def slant_range(
    lon:np.ndarray,
    lat:np.ndarray,
    hgt:np.ndarray,
    orbit_time:np.ndarray,
    orbit_pos:np.ndarray,
    orbit_vel:np.ndarray,
)->np.ndarray:
    """Slant range from the satellite of one image to points on the ground, from its orbit.

    Parameters
    ----------
    lon : np.ndarray
        longitude of the points (WGS84), degrees, float64, any shape, numpy or cupy
    lat : np.ndarray
        latitude of the points (WGS84), degrees, float64, shape of `lon`
    hgt : np.ndarray
        height of the points above the WGS84 ellipsoid, meters, float32 or float64, shape of `lon`
    orbit_time : np.ndarray
        times of the orbit state vectors, seconds, float64, shape (n_state_vectors,), at least 4, increasing
    orbit_pos : np.ndarray
        satellite positions at these times in earth centred, earth fixed coordinates (WGS84), meters, float64, shape
        (n_state_vectors, 3)
    orbit_vel : np.ndarray
        satellite velocities at these times, meters per second, float64, shape (n_state_vectors, 3)

    Returns
    -------
    np.ndarray
        distance from the satellite to the point when the satellite sees it (zero Doppler), meters, float64, shape of
        `lon`, numpy or cupy like `lon`; nan where `lon`, `lat` or `hgt` is nan or the point is not seen within the
        times of the orbit
    """
    xp = get_array_module(lon)
    lon, lat, hgt = _points(xp, lon, lat, hgt)
    orbit = _one_orbit(orbit_time, orbit_pos, orbit_vel)
    out = xp.empty(lon.size, dtype=np.float64)
    args = (*(xp.ascontiguousarray(a).reshape(-1) for a in (lon, lat, hgt)), *(xp.asarray(a) for a in orbit), out)
    if xp is np:
        _slant_range_numba(*args)
    else:
        launch_per_point(_slant_range_cuda, lon.size, *args)
    return out.reshape(lon.shape)

def look_vector(
    lon:np.ndarray,
    lat:np.ndarray,
    hgt:np.ndarray,
    orbit_time:np.ndarray,
    orbit_pos:np.ndarray,
    orbit_vel:np.ndarray,
)->tuple[np.ndarray, np.ndarray]:
    """Direction from points on the ground to the satellite of one image, from its orbit.

    Parameters
    ----------
    lon : np.ndarray
        longitude of the points (WGS84), degrees, float64, any shape, numpy or cupy
    lat : np.ndarray
        latitude of the points (WGS84), degrees, float64, shape of `lon`
    hgt : np.ndarray
        height of the points above the WGS84 ellipsoid, meters, float32 or float64, shape of `lon`
    orbit_time : np.ndarray
        times of the orbit state vectors, seconds, float64, shape (n_state_vectors,), at least 4, increasing
    orbit_pos : np.ndarray
        satellite positions at these times in earth centred, earth fixed coordinates (WGS84), meters, float64, shape
        (n_state_vectors, 3)
    orbit_vel : np.ndarray
        satellite velocities at these times, meters per second, float64, shape (n_state_vectors, 3)

    Returns
    -------
    theta : np.ndarray
        elevation angle of the look vector (from the point to the satellite when it sees the point, zero Doppler) above
        the horizontal, radians, float64, shape of `lon`, numpy or cupy like `lon`; nan where `lon`, `lat` or `hgt` is
        nan or the point is not seen within the times of the orbit
    phi : np.ndarray
        orientation angle of the look vector, radians counterclockwise from east, -pi .. pi, dtype, shape and nan like
        `theta`
    """
    xp = get_array_module(lon)
    lon, lat, hgt = _points(xp, lon, lat, hgt)
    orbit = _one_orbit(orbit_time, orbit_pos, orbit_vel)
    theta, phi = (xp.empty(lon.size, dtype=np.float64) for _ in range(2))
    args = (*(xp.ascontiguousarray(a).reshape(-1) for a in (lon, lat, hgt)), *(xp.asarray(a) for a in orbit), theta, phi)
    if xp is np:
        _look_vector_numba(*args)
    else:
        launch_per_point(_look_vector_cuda, lon.size, *args)
    return theta.reshape(lon.shape), phi.reshape(lon.shape)

def _flatten(slc, rho, ref_rho, wavelength):
    """the values of an image resampled to the grid of a reference image (complex64) without the phase of the flat earth
    and the topography: times exp(i 4 pi/wavelength (rho - ref_rho)), `rho` and `ref_rho` the `slant_range` (m) of the
    image and of the reference to the pixels, arrays of the same shape, numpy or cupy; nan where one of them is nan"""
    xp = get_array_module(slc)
    out = xp.empty(slc.size, dtype=np.complex64)
    args = (*(xp.ascontiguousarray(a).reshape(-1) for a in (slc, rho, ref_rho)), 4*math.pi/wavelength, out)
    if xp is np:
        _flatten_numba(*args)
    else:
        launch_per_point(_flatten_cuda, slc.size, *args)
    return out.reshape(slc.shape)

def _points(xp, lon, lat, hgt):
    """the coordinates of points as arrays of the module `xp` with the dtypes of the kernels, of the same shape"""
    lon = xp.asarray(lon, dtype=np.float64)
    lat = xp.asarray(lat, dtype=np.float64)
    hgt = xp.asarray(hgt)
    if lat.shape != lon.shape or hgt.shape != lon.shape:
        raise ArgumentError(f'lon, lat and hgt must have the same shape, not {lon.shape}, {lat.shape}, {hgt.shape}')
    return lon, lat, hgt

def _one_orbit(orbit_time, orbit_pos, orbit_vel):
    """the orbit of one image, checked and resampled (`_resample`)"""
    orbit = tuple(np.ascontiguousarray(a, dtype=np.float64) for a in (orbit_time, orbit_pos, orbit_vel))
    nsv = orbit[0].size
    if orbit[0].shape != (nsv,) or orbit[1].shape != (nsv, 3) or orbit[2].shape != (nsv, 3):
        raise ArgumentError('orbit_time, orbit_pos and orbit_vel must have the shapes (n_state_vectors,), '
                            f'(n_state_vectors, 3) and (n_state_vectors, 3), not {", ".join(str(a.shape) for a in orbit)}')
    _check_times(orbit[0][None])
    n_out = int(np.ceil((orbit[0][-1] - orbit[0][0])/_STEP)) + 1
    return tuple(np.ascontiguousarray(a) for a in _resample(*orbit, n_out))

def _check_times(orbit_time):
    """`orbit_time` (nimages, n_state_vectors) has enough state vectors to interpolate, in the order of time"""
    if orbit_time.shape[1] < 4 or not (np.diff(orbit_time, axis=1) > 0).all():
        raise ValueError('every orbit needs at least 4 state vectors at increasing times')

def _seen_from(lon, lat, hgt, orbit_time, orbit_pos, orbit_vel):
    """the satellite of every image when it sees one point (degrees, degrees, m; zero Doppler): time (s, shape
    (nimages,)), position (m) and velocity (m/s), shapes (nimages, 3); nan where it does not see the point within the
    times of its state vectors. The orbits are those of `bperp`."""
    point = _geodetic_to_ecef(lon, lat, hgt)[:3]
    out = []
    for orbit in zip(orbit_time, orbit_pos, orbit_vel):
        n_out = int(np.ceil((orbit[0][-1] - orbit[0][0])/_STEP)) + 1
        out.append(_zero_doppler(*(np.ascontiguousarray(a) for a in _resample(*orbit, n_out)), *point))
    out = np.array(out)
    return out[:, 0], out[:, 1:4], out[:, 4:7]

def _ground_speed(lon, lat, hgt, orbit_time, orbit_pos, orbit_vel):
    """speed (m/s) on the ground of the point that the satellite of one orbit sees at a constant slant range and height,
    at the point (degrees, degrees, m): the azimuth pixel spacing is this speed times the azimuth time interval; the
    orbit is one of those of `bperp`"""
    t, sat, vel = (a[0] for a in _seen_from(lon, lat, hgt, orbit_time[None], orbit_pos[None], orbit_vel[None]))
    point = _geodetic_to_ecef(lon, lat, hgt)
    acc = np.array([np.interp(t, orbit_time, np.gradient(v, orbit_time)) for v in orbit_vel.T])
    los = sat - point[:3]
    # the velocity of the point: perpendicular to the line of sight (constant range) and to the vertical (constant
    # height), and the time derivative of los.vel = 0 (zero Doppler)
    return float(np.linalg.norm(np.linalg.solve([los, point[3:], vel], [0, 0, vel.dot(vel) + los.dot(acc)])))

def bperp(
    lon:np.ndarray,
    lat:np.ndarray,
    hgt:np.ndarray,
    orbit_time:np.ndarray,
    orbit_pos:np.ndarray,
    orbit_vel:np.ndarray,
    ref:int=0,
)->np.ndarray:
    """Perpendicular baseline of every image relative to a reference image at points on the ground, from the orbits.

    Parameters
    ----------
    lon : np.ndarray
        longitude of the points (WGS84), degrees, float64, any shape, numpy or cupy
    lat : np.ndarray
        latitude of the points (WGS84), degrees, float64, shape of `lon`
    hgt : np.ndarray
        height of the points above the WGS84 ellipsoid, meters, float32 or float64, shape of `lon`
    orbit_time : np.ndarray
        times of the orbit state vectors of every image, seconds, float64, shape (nimages, n_state_vectors), at
        least 4 per image, increasing along the second axis; each image may have its own time origin
    orbit_pos : np.ndarray
        satellite positions at these times in earth centred, earth fixed coordinates (WGS84), meters, float64, shape
        (nimages, n_state_vectors, 3)
    orbit_vel : np.ndarray
        satellite velocities at these times, meters per second, float64, shape (nimages, n_state_vectors, 3)
    ref : int, default: 0
        index of the reference image, 0 .. nimages - 1

    Returns
    -------
    np.ndarray
        perpendicular baseline, meters, float32, shape (`lon.shape`, nimages), numpy or cupy like `lon`: the component
        of the position of the satellite of each image relative to that of the reference image, each when it sees the
        point (zero Doppler), perpendicular to the line of sight of the reference and to its flight direction, positive
        upwards; 0 for the reference image; nan where `lon`, `lat` or `hgt` is nan or the point is not seen within the
        times of an orbit
    """
    xp = get_array_module(lon)
    lon, lat, hgt = _points(xp, lon, lat, hgt)
    orbit_time = np.ascontiguousarray(orbit_time, dtype=np.float64)
    orbit_pos = np.ascontiguousarray(orbit_pos, dtype=np.float64)
    orbit_vel = np.ascontiguousarray(orbit_vel, dtype=np.float64)
    nimages, nsv = orbit_time.shape
    if orbit_pos.shape != (nimages, nsv, 3) or orbit_vel.shape != (nimages, nsv, 3):
        raise ArgumentError(f'orbit_pos and orbit_vel must have the shape {(nimages, nsv, 3)}, '
                         f'not {orbit_pos.shape} and {orbit_vel.shape}')
    _check_times(orbit_time)
    if not 0 <= ref < nimages:
        raise ArgumentError(f'ref must be in 0 .. {nimages - 1}, not {ref}')
    n_out = int(np.ceil((orbit_time[:, -1] - orbit_time[:, 0]).max()/_STEP)) + 1
    orbit_time, orbit_pos, orbit_vel = (np.ascontiguousarray(np.stack(a)) for a in
                                        zip(*(_resample(*o, n_out) for o in zip(orbit_time, orbit_pos, orbit_vel))))
    out = xp.empty((lon.size, nimages), dtype=np.float32)
    args = (*(xp.ascontiguousarray(a).reshape(-1) for a in (lon, lat, hgt)),
            *(xp.asarray(a) for a in (orbit_time, orbit_pos, orbit_vel)), ref, out)
    if xp is np:
        _bperp_numba(*args)
    else:
        launch_per_point(_bperp_cuda, lon.size, *args)
    return out.reshape(*lon.shape, nimages)
