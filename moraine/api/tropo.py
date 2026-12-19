"""Tropospheric delay of points

It comes from the ERA5 reanalysis on pressure levels (decision 0051) or from the zenith delay maps of GACOS (decision
0058); its part stratified with height also from the displacement itself, as a power law of the height (decision 0053).
"""

__all__ = ['era5_zenith_delay', 'pc_tropo_era5', 'read_gacos', 'pc_tropo_gacos', 'pc_tropo_powerlaw']

import datetime
import math
from pathlib import Path

import numpy as np
from numba import prange

from .utils_.device import get_array_module, is_cuda_available
from .utils_.errors import ArgumentError
from .utils_.times import _times
from .utils_.jit import launch_per_point, mcuda_jit, ngjit, ngpjit

# Refractivity 1e6 (n - 1) = k1 Pd / T + k2 e / T + k3 e / T^2 with the constants of PyAPS (Jolivet et al., 2011),
# split into the hydrostatic part k1 Rd rho, whose integral follows from the pressure alone, and the wet part
# k2' e / T + k3 e / T^2 with k2' = k2 - k1 Rd / Rv (Davis et al., 1985).
_K1 = 0.776                     # K / Pa
_K2 = 0.716                     # K / Pa
_K3 = 3.75e3                    # K^2 / Pa
_RD = 287.05                    # J / (kg K), dry air
_RV = 461.495                   # J / (kg K), water vapour
_K2P = _K2 - _K1 * _RD / _RV    # 0.233 K / Pa
_EPS = _RD / _RV
_G0 = 9.80665                   # m / s^2, standard gravity of the geopotential height
_HOUR = datetime.timedelta(hours=1)


# ---------------------------------------------------------------- times

def _hour_weights(times)->list:
    """(hour before, weight of the hour after) of every time: the hour before is the whole hour at or before the time,
    the weight (0 <= weight < 1) the fraction of an hour from it to the time"""
    out = []
    for t in times:
        h0 = t.replace(minute=0, second=0, microsecond=0)
        out.append((h0, (t - h0) / _HOUR))
    return out


def _era5_hours(times)->list:
    """the whole hours (naive UTC datetimes, sorted) of ERA5 that the delays at `times` need: the hour before every
    time and the hour after it unless the time is a whole hour"""
    hours = set()
    for h0, w in _hour_weights(_times(times)):
        hours.add(h0)
        if w > 0:
            hours.add(h0 + _HOUR)
    return sorted(hours)


def _geoid(geoid)->float:
    """the height of the geoid above the WGS84 ellipsoid in meters as a float, between -150 and 150"""
    geoid = float(geoid)
    if not -150 <= geoid <= 150:
        raise ArgumentError(f'geoid must be the height of the geoid above the WGS84 ellipsoid in meters, between -150 '
                            f'and 150, got {geoid}')
    return geoid


# ---------------------------------------------------------------- profiles of the grid nodes

def _geometric_height(geopotential, lat):
    """height above the geoid in meters of a geopotential (m^2 / s^2) at the latitude `lat` (degrees)"""
    # Mahoney (2008), as RAiDER: the gravity at sea level and the radius of the ellipsoid as functions of latitude
    phi = np.deg2rad(lat)
    g = 9.80616 * (1 - 0.002637 * np.cos(2 * phi) + 0.0000059 * np.cos(2 * phi) ** 2)
    a, b = 6378137.0, 6356752.3142
    re = np.sqrt(1 / (np.cos(phi) ** 2 / a ** 2 + np.sin(phi) ** 2 / b ** 2))
    h = geopotential / _G0
    return h * re / (g / _G0 * re - h)


def _layer_integral(n0, n1, dz):
    """integral over layers of thickness dz of a refractivity exponential in height from n0 at the bottom to n1 at
    the top (linear where n0 or n1 is not positive)"""
    expo = (n0 > 0) & (n1 > 0)
    log = np.log(np.where(expo, n0, 1.0) / np.where(expo, n1, 1.0))
    curved = expo & (np.abs(log) > 1e-6)
    return np.where(curved, (n0 - n1) * dz / np.where(curved, log, 1.0), 0.5 * (n0 + n1) * dz)


def _columns(pressure, grid_lat, geopotential, temperature, specific_humidity):
    """the profile of every grid node from the lowest level to the highest one, arrays (n_lat, n_lon, n_levels)
    float64: height above the geoid (m), wet refractivity, wet delay from the level to the highest level (m); and
    ln(pressure) of the levels (n_levels,)"""
    order = np.argsort(-pressure, kind='stable')               # the highest pressure (lowest level) first
    p = pressure[order].astype(np.float64)
    z = geopotential[order].astype(np.float64)
    t = temperature[order].astype(np.float64)
    q = specific_humidity[order].astype(np.float64)
    hz = _geometric_height(z, np.asarray(grid_lat, dtype=np.float64)[None, :, None])
    if not np.all(np.diff(hz, axis=0) > 0):
        raise ValueError('the heights of the levels (from the geopotential) must increase as the pressure decreases')
    e = q * p[:, None, None] / (_EPS + (1 - _EPS) * q)          # water vapour pressure, Pa
    nw = _K2P * e / t + _K3 * e / t ** 2
    layer = _layer_integral(nw[:-1], nw[1:], hz[1:] - hz[:-1])
    wc = np.zeros_like(hz)
    wc[:-1] = 1e-6 * np.cumsum(layer[::-1], axis=0)[::-1]
    columns = tuple(np.ascontiguousarray(np.moveaxis(a, 0, -1)) for a in (hz, nw, wc))
    return columns, np.log(p)


# ---------------------------------------------------------------- delays at points

@ngjit
def _column_delay(h, ln_p, hz, nw, wc):
    """pressure (Pa) and wet zenith delay (m) at the height h of one grid node: ln(pressure) linear in height and the
    wet refractivity exponential in height between levels (extended from the lowest layer below the lowest level)"""
    n_lev = hz.shape[0]
    if h <= hz[0]:
        lev = 0
    elif h >= hz[n_lev - 1]:
        lev = n_lev - 2
    else:
        lo, hi = 0, n_lev - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if hz[mid] <= h:
                lo = mid
            else:
                hi = mid
        lev = lo
    dz = hz[lev + 1] - hz[lev]
    f = (h - hz[lev]) / dz
    pres = math.exp(ln_p[lev] + f * (ln_p[lev + 1] - ln_p[lev]))
    if h >= hz[n_lev - 1]:
        return pres, 0.0
    n0 = nw[lev]
    n1 = nw[lev + 1]
    rest = hz[lev + 1] - h                 # from h to the level above
    part = 0.5 * (n0 + f * (n1 - n0) + n1) * rest
    if n0 > 0 and n1 > 0:
        lam = math.log(n0 / n1) / dz       # 1 / scale height of the layer
        if abs(lam * rest) > 1e-6:
            part = (n0 * math.exp(-lam * (h - hz[lev])) - n1) / lam
    return pres, 1e-6 * part + wc[lev + 1]


@ngjit
def _zenith_delay(x, y, h, lon0, dlon, lat0, dlat, ln_p, hz, nw, wc):
    """zenith delay (m) at longitude x, latitude y (degrees) and height h (m above the geoid)"""
    n_lat, n_lon = hz.shape[0], hz.shape[1]
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(h)):
        return math.nan
    fy = (y - lat0) / dlat
    fx = (x - lon0) / dlon
    iy = min(max(int(math.floor(fy)), 0), n_lat - 2)
    ix = min(max(int(math.floor(fx)), 0), n_lon - 2)
    wy = fy - iy
    wx = fx - ix
    pres = 0.0
    wet = 0.0
    for a in range(2):
        for b in range(2):
            w = (wy if a else 1.0 - wy) * (wx if b else 1.0 - wx)
            if w == 0.0:
                continue
            p_node, wet_node = _column_delay(h, ln_p, hz[iy + a, ix + b], nw[iy + a, ix + b], wc[iy + a, ix + b])
            pres += w * p_node
            wet += w * wet_node
    # hydrostatic delay from the pressure: the mean gravity of the air column (Saastamoinen, 1972)
    gm = 9.784 * (1.0 - 0.00266 * math.cos(2.0 * math.radians(y)) - 0.00028e-3 * h)
    return 1e-6 * _K1 * _RD * pres / gm + wet


@ngpjit
def _zenith_delay_numba(lon, lat, hgt, lon0, dlon, lat0, dlat, ln_p, hz, nw, wc, out):
    for i in prange(lon.shape[0]):
        out[i] = _zenith_delay(lon[i], lat[i], hgt[i], lon0, dlon, lat0, dlat, ln_p, hz, nw, wc)


if is_cuda_available():
    from numba import cuda

    @mcuda_jit()
    def _zenith_delay_cuda(lon, lat, hgt, lon0, dlon, lat0, dlat, ln_p, hz, nw, wc, out):
        i = cuda.grid(1)
        if i < lon.shape[0]:
            out[i] = _zenith_delay(lon[i], lat[i], hgt[i], lon0, dlon, lat0, dlat, ln_p, hz, nw, wc)


def _grid_axis(values, name):
    """(first, step, flip) of equally spaced grid coordinates, increasing after the flip"""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size < 2:
        raise ArgumentError(f'{name} must have shape (n,) with n >= 2, got shape {v.shape}')
    flip = v[1] < v[0]
    if flip:
        v = v[::-1]
    step = (v[-1] - v[0]) / (v.size - 1)
    if not step > 0 or np.abs(np.diff(v) - step).max() > 1e-6 * step:
        raise ValueError(f'{name} must be equally spaced and increasing or decreasing')
    return v[0], step, bool(flip)


def _era5_points(lon, lat, hgt)->tuple:
    """checked longitude, latitude and height of the points, float64 (n_points,), numpy or cupy like `lon`"""
    xp = get_array_module(lon)
    pts = [xp.asarray(a) for a in (lon, lat, hgt)]
    for name, a in zip(('lon', 'lat', 'hgt'), pts):
        if a.ndim != 1 or a.shape != pts[0].shape:
            raise ArgumentError(f'lon, lat and hgt must have one shape (n_points,), got {name} of shape {a.shape}')
        if not np.issubdtype(a.dtype, np.floating):
            raise ArgumentError(f'{name} must be floating point, got {a.dtype}')
    return tuple(a.astype(np.float64) for a in pts)


def _era5_levels(pressure, grid_lon, grid_lat)->tuple:
    """checked pressure, float64 (n_levels,), and (first, step, number, flip) of the longitudes and of the latitudes of
    the grid"""
    pressure = np.asarray(pressure, dtype=np.float64)
    if pressure.ndim != 1 or pressure.size < 2:
        raise ArgumentError(f'pressure must have shape (n_levels,) with n_levels >= 2, got shape {pressure.shape}')
    if not np.all(pressure > 0) or np.unique(pressure).size != pressure.size:
        raise ValueError('pressure must be (n_levels,) different positive pressures in pascals')
    axes = []
    for name, values in (('grid_lon', grid_lon), ('grid_lat', grid_lat)):
        first, step, flip = _grid_axis(values, name)
        axes.append((first, step, len(values), flip))
    return pressure, *axes


def _era5_columns(pressure, lon_axis, lat_axis, geopotential, temperature, specific_humidity):
    """`_columns` of the checked fields of one time"""
    shape = (pressure.size, lat_axis[2], lon_axis[2])
    fields = []
    for name, a in (('geopotential', geopotential), ('temperature', temperature),
                    ('specific_humidity', specific_humidity)):
        a = np.asarray(a)
        if a.shape != shape:
            raise ArgumentError(f'{name} must have shape (n_levels, n_lat, n_lon) = {shape}, got {a.shape}')
        if not np.all(np.isfinite(a)):
            raise ValueError(f'{name} has values that are not finite')
        if lat_axis[3]:
            a = a[:, ::-1]
        if lon_axis[3]:
            a = a[:, :, ::-1]
        fields.append(a)
    if not np.all(fields[1] > 0):
        raise ValueError('temperature must be in kelvin, positive')
    return _columns(pressure, lat_axis[0] + lat_axis[1] * np.arange(shape[1]), *fields)


def _lon_in_grid(x, y, h, lon_axis, lat_axis):
    """the longitudes x (float64) in the convention of the grid; ValueError for points outside the grid"""
    lon0, dlon, n_lon = lon_axis[:3]
    lat0, dlat, n_lat = lat_axis[:3]
    x = lon0 + np.mod(x - lon0, 360.0)
    x = np.where(np.isclose(x, lon0 + 360.0, rtol=0, atol=1e-9), lon0, x)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(h)
    tol = 1e-9
    outside = ok & ((x > lon0 + dlon * (n_lon - 1) + tol) | (y < lat0 - tol) | (y > lat0 + dlat * (n_lat - 1) + tol))
    if outside.any():
        raise ValueError(f'{int(outside.sum())} points are outside the grid (longitude {lon0:.4f} to '
                         f'{lon0 + dlon * (n_lon - 1):.4f}, latitude {lat0:.4f} to {lat0 + dlat * (n_lat - 1):.4f})')
    return x


def _delay_from_columns(x, y, h, lon_axis, lat_axis, columns, ln_p):
    """zenith delay (m) of the points (float64, numpy or cupy, the longitudes of `_lon_in_grid`) from the profiles of
    the grid nodes (`_columns`)"""
    xp = get_array_module(x)
    out = xp.empty(x.shape, dtype=np.float64)
    args = (x, y, h, *lon_axis[:2], *lat_axis[:2], xp.asarray(ln_p), *(xp.asarray(a) for a in columns), out)
    if xp is np:
        _zenith_delay_numba(*args)
    else:
        launch_per_point(_zenith_delay_cuda, x.size, *args)
    return out


def era5_zenith_delay(
    lon,
    lat,
    hgt,
    pressure,
    grid_lon,
    grid_lat,
    geopotential,
    temperature,
    specific_humidity,
):
    """Zenith tropospheric delay at points from the fields of one time of ERA5 on pressure levels.

    Parameters
    ----------
    lon : np.ndarray
        longitude of the points in degrees, shape (n_points,), floating point, numpy or cupy
    lat : np.ndarray
        latitude of the points in degrees, shape (n_points,), floating point
    hgt : np.ndarray
        height of the points above the geoid (mean sea level) in meters, shape (n_points,), floating point
    pressure : np.ndarray
        pressure of the levels in pascals, shape (n_levels,), at least 2 levels, e.g. the 37 levels of ERA5 from 100
        to 100000 Pa
    grid_lon : np.ndarray
        longitudes of the grid in degrees, shape (n_lon,), at least 2, equally spaced, increasing or decreasing
        (`longitude` of ERA5)
    grid_lat : np.ndarray
        latitudes of the grid in degrees, shape (n_lat,), at least 2, equally spaced, increasing or decreasing
        (`latitude` of ERA5)
    geopotential : np.ndarray
        geopotential of the levels in m^2/s^2, shape (n_levels, n_lat, n_lon), floating point (`z` of ERA5)
    temperature : np.ndarray
        temperature in kelvin, shape (n_levels, n_lat, n_lon), floating point (`t` of ERA5)
    specific_humidity : np.ndarray
        specific humidity in kg/kg, shape (n_levels, n_lat, n_lon), floating point (`q` of ERA5)

    Returns
    -------
    ztd : np.ndarray
        zenith delay in meters, shape (n_points,), float64, numpy or cupy like `lon`: the hydrostatic plus the wet
        delay of the atmosphere above the point, positive; nan where `lon`, `lat` or `hgt` is nan

    Raises
    ------
    ValueError
        when a point is outside the grid
    """
    x, y, h = _era5_points(lon, lat, hgt)
    pressure, lon_axis, lat_axis = _era5_levels(pressure, grid_lon, grid_lat)
    columns, ln_p = _era5_columns(pressure, lon_axis, lat_axis, geopotential, temperature, specific_humidity)
    x = _lon_in_grid(x, y, h, lon_axis, lat_axis)
    return _delay_from_columns(x, y, h, lon_axis, lat_axis, columns, ln_p)


def pc_tropo_era5(
    lon,
    lat,
    hgt,
    theta,
    times:list,
    geoid:float,
    era5_times:list,
    pressure,
    grid_lon,
    grid_lat,
    geopotential,
    temperature,
    specific_humidity,
    ref:int=0,
):
    """Line of sight displacement caused by the troposphere at points, from ERA5, relative to a reference image.

    The delay of a point in an image is its zenith delay from ERA5 (`era5_zenith_delay`), interpolated linearly in
    time between the whole hours around the time of the image, divided by sin(theta).

    Parameters
    ----------
    lon : np.ndarray
        longitude of the points in degrees, shape (n_points,), floating point, numpy or cupy
    lat : np.ndarray
        latitude of the points in degrees, shape (n_points,), floating point
    hgt : np.ndarray
        height of the points in meters, shape (n_points,), floating point: above the WGS84 ellipsoid, or above the
        geoid with `geoid` 0
    theta : np.ndarray
        elevation angle of the look vector of the points in radians (90 degrees minus the incidence angle), shape
        (n_points,), floating point, 0 < theta <= pi/2
    times : list of datetime or str
        time of every image in UTC, nimages date-times (datetime, numpy.datetime64 or ISO 8601 text, e.g.
        2019-01-02T05:06:07.123456Z), e.g. the `times` of `load_gamma_metadata`
    geoid : float
        height of the geoid above the WGS84 ellipsoid at the points in meters (`hgt` - `geoid` is the height above
        the geoid), between -150 and 150; 0 when `hgt` is the height above the geoid
    era5_times : list of datetime or str
        time of the ERA5 fields in UTC, n_hours whole hours: for every image the hour at or before its time and,
        unless it is a whole hour, the hour after it
    pressure : np.ndarray
        pressure of the levels in pascals, shape (n_levels,), as in `era5_zenith_delay`
    grid_lon : np.ndarray
        longitudes of the grid in degrees, shape (n_lon,), as in `era5_zenith_delay`
    grid_lat : np.ndarray
        latitudes of the grid in degrees, shape (n_lat,), as in `era5_zenith_delay`
    geopotential : np.ndarray
        geopotential in m^2/s^2, shape (n_hours, n_levels, n_lat, n_lon), floating point, the hours of `era5_times`
    temperature : np.ndarray
        temperature in kelvin, shape (n_hours, n_levels, n_lat, n_lon), floating point
    specific_humidity : np.ndarray
        specific humidity in kg/kg, shape (n_hours, n_levels, n_lat, n_lon), floating point
    ref : int, default: 0
        the image the displacement is relative to, 0 .. nimages - 1

    Returns
    -------
    tropo : np.ndarray
        line of sight displacement in millimeters that the troposphere causes in every image relative to the image
        `ref`, shape (n_points, nimages), float32, numpy or cupy like `lon`: minus the change of the delay, positive
        towards the satellite (a smaller delay); the column of `ref` is 0; the displacement corrected for the
        troposphere is `disp` - `tropo`; nan where `lon`, `lat`, `hgt` or `theta` of the point is nan

    Raises
    ------
    ValueError
        when the fields of an hour that an image needs are missing, or a point is outside the grid
    """
    t_img = _times(times)
    nimages = len(t_img)
    if nimages == 0:
        raise ArgumentError('times must have the time of at least one image')
    if isinstance(ref, (bool, np.bool_)) or not isinstance(ref, (int, np.integer)) or not 0 <= ref < nimages:
        raise ArgumentError(f'ref must be the index of one of the {nimages} images, got {ref!r}')
    geoid = _geoid(geoid)
    xp = get_array_module(lon)
    scale = _slant_scale(theta, np.shape(lon), xp)

    t_era = _times(era5_times)
    if len(set(t_era)) != len(t_era):
        raise ArgumentError('era5_times must be different hours')
    if any(t != t.replace(minute=0, second=0, microsecond=0) for t in t_era):
        raise ArgumentError('era5_times must be whole hours')
    index = {t: i for i, t in enumerate(t_era)}
    shape = (len(t_era), np.size(pressure), np.size(grid_lat), np.size(grid_lon))
    for name, a in (('geopotential', geopotential), ('temperature', temperature),
                    ('specific_humidity', specific_humidity)):
        if np.shape(a) != shape:
            raise ArgumentError(f'{name} must have shape (n_hours, n_levels, n_lat, n_lon) = {shape}, '
                                f'got {np.shape(a)}')
    plan, missing = [], []
    for h0, w in _hour_weights(t_img):
        need = [h0, h0 + _HOUR] if w > 0 else [h0]
        missing += [h for h in need if h not in index]
        plan.append(([index.get(h) for h in need], w))
    if missing:
        hours = sorted(set(missing))
        raise ValueError(f'no ERA5 fields of {len(hours)} hours that the images need: '
                         f'{", ".join(f"{h:%Y-%m-%d %H:00}" for h in hours[:5])}{" ..." if len(hours) > 5 else ""}')

    x, y, h = _era5_points(lon, lat, xp.asarray(hgt, dtype=np.float64) - geoid)
    pressure, lon_axis, lat_axis = _era5_levels(pressure, grid_lon, grid_lat)
    x = _lon_in_grid(x, y, h, lon_axis, lat_axis)

    def delay(k):
        """zenith delay of image k, m"""
        idx, w = plan[k]
        d = [_delay_from_columns(x, y, h, lon_axis, lat_axis,
                                 *_era5_columns(pressure, lon_axis, lat_axis, geopotential[i], temperature[i],
                                                specific_humidity[i])) for i in idx]
        return d[0] if len(d) == 1 else (1 - w) * d[0] + w * d[1]

    d_ref = delay(ref)
    out = xp.empty((x.size, nimages), dtype=np.float32)
    for k in range(nimages):
        d = d_ref if k == ref else delay(k)
        out[:, k] = (d - d_ref) * scale + 0.0          # + 0.0: 0 instead of -0 in the column of `ref`
    return out


# ---------------------------------------------------------------- GACOS

# The zenith total delay maps of GACOS (Yu et al., 2018) come as binary grids, YYYYMMDD.ztd: 4 byte floats, little
# endian, rows from the north, with a header YYYYMMDD.ztd.rsc of the ROI_PAC style; the node of row r and column c is
# at X_FIRST + c X_STEP, Y_FIRST + r Y_STEP (GACOS's own reader and ReadMe). A value of 0 is a node without delay
# (the sea): a total delay is about 2.3 m at sea level.

def _rsc(path)->dict:
    """the keys and values of a .rsc header"""
    out = {}
    for line in Path(path).read_text(errors='replace').splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0].upper()] = parts[1]
    return out


def _gacos_grid(path)->tuple:
    """(width, length, x_first, x_step, y_first, y_step) of the GACOS binary grid `path`, checked against the size of
    the file"""
    head = Path(str(path) + '.rsc')
    if not head.is_file():
        raise ValueError(f'{path}: no header {head.name}')
    rsc = _rsc(head)
    try:
        width, length = int(rsc['WIDTH']), int(rsc['FILE_LENGTH'])
        x0, dx, y0, dy = (float(rsc[k]) for k in ('X_FIRST', 'X_STEP', 'Y_FIRST', 'Y_STEP'))
    except (KeyError, ValueError):
        raise ValueError(f'{head}: a header without WIDTH, FILE_LENGTH, X_FIRST, X_STEP, Y_FIRST or Y_STEP') from None
    if width < 2 or length < 2 or dx == 0 or dy == 0:
        raise ValueError(f'{head}: a grid of {width} x {length} nodes with steps {dx} and {dy}')
    size = Path(path).stat().st_size
    if size != 4 * width * length:
        raise ValueError(f'{path}: {size} bytes, not those of {width} x {length} 4 byte floats')
    return width, length, x0, dx, y0, dy


def _gacos_values(a)->np.ndarray:
    """float32 delays of a GACOS map, nan where the map has none (0 or not finite)"""
    a = np.asarray(a, dtype=np.float32)
    return np.where(np.isfinite(a) & (a > 0), a, np.float32(np.nan))


def read_gacos(path)->dict:
    """Read a zenith total delay map of GACOS.

    GACOS (Generic Atmospheric Correction Online Service for InSAR, Yu et al., 2018) gives the zenith total delay of
    the troposphere over an area at a time of a day as a binary grid (YYYYMMDD.ztd) with a header (YYYYMMDD.ztd.rsc).

    Parameters
    ----------
    path : str or pathlib.Path
        the binary grid of GACOS (YYYYMMDD.ztd); its header is the file with .rsc appended

    Returns
    -------
    gacos : dict
        'ztd': zenith total delay in meters, shape (ny, nx), float32, rows from the first latitude, nan where the map
        has no value (the sea);
        'lon': longitude of the columns in degrees, shape (nx,), float64;
        'lat': latitude of the rows in degrees, shape (ny,), float64
    """
    width, length, x0, dx, y0, dy = _gacos_grid(path)
    ztd = _gacos_values(np.fromfile(path, dtype='<f4').reshape(length, width))
    return {'ztd': ztd, 'lon': x0 + dx * np.arange(width), 'lat': y0 + dy * np.arange(length)}


@ngjit
def _ztd(x, y, ztd, lon0, dlon, lat0, dlat):
    """delay of a map at longitude x and latitude y, bilinear over the nodes with a value: the nodes without (the sea
    next to the coast) are left out and the weights of the others scaled to a sum of 1; nan where none has a value"""
    if not (math.isfinite(x) and math.isfinite(y)):
        return math.nan
    ny, nx = ztd.shape
    fy = (y - lat0) / dlat
    fx = (x - lon0) / dlon
    iy = min(max(int(math.floor(fy)), 0), ny - 2)
    ix = min(max(int(math.floor(fx)), 0), nx - 2)
    wy = min(max(fy - iy, 0.0), 1.0)
    wx = min(max(fx - ix, 0.0), 1.0)
    total = 0.0
    weight = 0.0
    for a in range(2):
        for b in range(2):
            w = (wy if a else 1.0 - wy) * (wx if b else 1.0 - wx)
            v = ztd[iy + a, ix + b]
            if w > 0.0 and math.isfinite(v) and v > 0.0:
                total += w * v
                weight += w
    return total / weight if weight > 0.0 else math.nan


@ngpjit
def _ztd_numba(lon, lat, ztd, lon0, dlon, lat0, dlat, out):
    for i in prange(lon.shape[0]):
        out[i] = _ztd(lon[i], lat[i], ztd, lon0, dlon, lat0, dlat)


if is_cuda_available():
    @mcuda_jit()
    def _ztd_cuda(lon, lat, ztd, lon0, dlon, lat0, dlat, out):
        i = cuda.grid(1)
        if i < lon.shape[0]:
            out[i] = _ztd(lon[i], lat[i], ztd, lon0, dlon, lat0, dlat)


def _even_axis(values, name, n)->tuple:
    """(first, step) of `n` evenly spaced coordinates, increasing or decreasing"""
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (n,) or n < 2:
        raise ArgumentError(f'{name} must have shape ({n},) with at least 2 nodes, got shape {v.shape}')
    step = (v[-1] - v[0]) / (n - 1)
    if step == 0 or np.abs(np.diff(v) - step).max() > 1e-6 * abs(step):
        raise ArgumentError(f'{name} must be evenly spaced')
    return float(v[0]), float(step)


def _gacos_ztd(lon, lat, ztd, lon0, dlon, lat0, dlat):
    """zenith total delay of a map at the points (float64, numpy or cupy), float64; ValueError for points outside the
    map"""
    ny, nx = ztd.shape
    tol = 1e-9
    with np.errstate(invalid='ignore'):
        fy, fx = (lat - lat0) / dlat, (lon - lon0) / dlon
        outside = (fy < -tol) | (fy > ny - 1 + tol) | (fx < -tol) | (fx > nx - 1 + tol)
    if outside.any():
        west, east = sorted((lon0, lon0 + dlon * (nx - 1)))
        south, north = sorted((lat0, lat0 + dlat * (ny - 1)))
        raise ValueError(f'{int(outside.sum())} points are outside the map (longitude {west:.4f} to {east:.4f}, '
                         f'latitude {south:.4f} to {north:.4f})')
    xp = get_array_module(lon)
    out = xp.empty(lon.shape, dtype=np.float64)
    if xp is np:
        _ztd_numba(lon, lat, ztd, lon0, dlon, lat0, dlat, out)
    else:
        launch_per_point(_ztd_cuda, lon.size, lon, lat, xp.ascontiguousarray(xp.asarray(ztd)), lon0, dlon, lat0, dlat,
                         out)
    return out


def _slant_scale(theta, shape, xp=np):
    """-1000 / sin(theta): m of zenith delay -> mm of line of sight displacement, numpy or cupy (xp)"""
    theta = xp.asarray(theta)
    if theta.shape != shape:
        raise ArgumentError(f'theta must have the shape (n_points,) of lon, got shape {theta.shape}')
    if not np.issubdtype(theta.dtype, np.floating):
        raise ArgumentError(f'theta must be floating point, got {theta.dtype}')
    th = theta.astype(np.float64)
    with np.errstate(invalid='ignore'):
        bad = np.isfinite(th) & ~((th > 0) & (th <= np.pi / 2 + 1e-6))
    if bad.any():
        raise ValueError('theta must be the elevation angle of the look vector in radians, between 0 and pi/2; got '
                         f'{int(bad.sum())} values outside')
    return -1000.0 / np.sin(th)


def pc_tropo_gacos(
    lon,
    lat,
    theta,
    ztd,
    ztd_lon,
    ztd_lat,
    ref:int=0,
):
    """Line of sight displacement caused by the troposphere at points, from zenith delay maps of GACOS, relative to a reference image.

    The delay of a point in an image is the zenith total delay of its map, interpolated bilinearly over the nodes
    with a value, divided by sin(theta).

    Parameters
    ----------
    lon : np.ndarray
        longitude of the points in degrees, shape (n_points,), floating point, numpy or cupy
    lat : np.ndarray
        latitude of the points in degrees, shape (n_points,), floating point
    theta : np.ndarray
        elevation angle of the look vector of the points in radians (90 degrees minus the incidence angle), shape
        (n_points,), floating point, 0 < theta <= pi/2
    ztd : np.ndarray
        zenith total delay of every image in meters, shape (nimages, ny, nx), floating point, nan or 0 where the map
        has no value (the 'ztd' of `read_gacos` of every image)
    ztd_lon : np.ndarray
        longitude of the columns of the maps in degrees, evenly spaced, shape (nx,)
    ztd_lat : np.ndarray
        latitude of the rows of the maps in degrees, evenly spaced, shape (ny,)
    ref : int, default: 0
        the image the displacement is relative to, 0 .. nimages - 1

    Returns
    -------
    tropo : np.ndarray
        line of sight displacement in millimeters that the troposphere causes in every image relative to the image
        `ref`, shape (n_points, nimages), float32, numpy or cupy like `lon`: minus the change of the delay, positive
        towards the satellite (a smaller delay); the column of `ref` is 0; the displacement corrected for the
        troposphere is `disp` - `tropo`; nan where `lon`, `lat` or `theta` of the point is nan, or the four nodes around it have no value in the map of
        the image or of `ref`

    Raises
    ------
    ValueError
        when a point is outside the maps
    """
    xp = get_array_module(lon)
    lon, lat = xp.asarray(lon), xp.asarray(lat)
    for name, a in (('lon', lon), ('lat', lat)):
        if a.ndim != 1 or a.shape != lon.shape:
            raise ArgumentError(f'lon and lat must have one shape (n_points,), got {name} of shape {a.shape}')
        if not np.issubdtype(a.dtype, np.floating):
            raise ArgumentError(f'{name} must be floating point, got {a.dtype}')
    scale = _slant_scale(theta, lon.shape, xp)
    ztd = xp.asarray(ztd)
    if ztd.ndim != 3 or not np.issubdtype(ztd.dtype, np.floating):
        raise ArgumentError(f'ztd must be floating point of shape (nimages, ny, nx), got {ztd.dtype} of shape '
                            f'{ztd.shape}')
    nimages = ztd.shape[0]
    if nimages == 0:
        raise ArgumentError('ztd must have the map of at least one image')
    if isinstance(ref, (bool, np.bool_)) or not isinstance(ref, (int, np.integer)) or not 0 <= ref < nimages:
        raise ArgumentError(f'ref must be the index of one of the {nimages} images, got {ref!r}')
    lon0, dlon = _even_axis(ztd_lon, 'ztd_lon', ztd.shape[2])
    lat0, dlat = _even_axis(ztd_lat, 'ztd_lat', ztd.shape[1])
    x, y = lon.astype(np.float64), lat.astype(np.float64)
    d_ref = _gacos_ztd(x, y, ztd[ref], lon0, dlon, lat0, dlat)
    out = xp.empty((lon.size, nimages), dtype=np.float32)
    for k in range(nimages):
        d = d_ref if k == ref else _gacos_ztd(x, y, ztd[k], lon0, dlon, lat0, dlat)
        out[:, k] = (d - d_ref) * scale + 0.0          # + 0.0: 0 instead of -0 in the column of `ref`
    return out


# ---------------------------------------------------------------- stratified troposphere from the displacement

def _powerlaw_x(hgt, geoid, alpha, h0):
    """(h0 - (hgt - geoid))^alpha of every point, float64, nan where hgt is nan"""
    alpha, h0 = float(alpha), float(h0)
    if not 0 < alpha <= 5:
        raise ArgumentError(f'alpha must be the exponent of the power law, between 0 and 5, got {alpha}')
    h = hgt.astype(np.float64) - _geoid(geoid)
    top = float(np.nanmax(h)) if np.isfinite(h).any() else -np.inf
    if alpha != 1 and not h0 > top:
        raise ArgumentError(f'h0 must be above the highest point ({top:.1f} m above the geoid), got {h0}')
    return (h0 - h) ** alpha


def _estimation_points(x, mask):
    """bool (n_points,) of the points of the estimation (in `mask` with a height) and the value of x at their median
    height"""
    est = np.isfinite(x)
    if mask is not None:
        est &= mask
    if est.sum() < 3:
        raise ValueError(f'the power law needs at least 3 points with a height in the mask, got {int(est.sum())}')
    return est, float(np.median(x[est]))


def _powerlaw_column(d, x, est, x_m):
    """the stratified troposphere of one image (n_points,) or (n_points, 1) float32, and (K, standard deviation of K)
    float64 (2,): the least squares of d = c + K x over the points `est` with a value"""
    xp = get_array_module(d)
    x, est = xp.asarray(x), xp.asarray(est)
    d1 = d.reshape(d.shape[0], -1)[:, 0].astype(np.float64)
    sel = est & np.isfinite(d1)
    n = int(sel.sum())
    if n < 3:
        raise ValueError(f'the power law needs at least 3 points of the mask with a value in every image, got {n}')
    xs, ds = x[sel], d1[sel]
    if not float(xs.max() - xs.min()) > 1e-9 * float(np.abs(xs).max()):         # a relative test: the mean of equal values may round
        raise ValueError('the points of the mask all have the same height: the power law needs points at different '
                         'heights')
    xc = xs - xs.mean()
    sxx = float(xc @ xc)
    k = float(xc @ (ds - ds.mean())) / sxx
    res = ds - ds.mean() - k * xc
    std = math.sqrt(float(res @ res) / max(n - 2, 1) / sxx)
    tropo = (k * (x - x_m)).astype(np.float32) + np.float32(0)
    return tropo.reshape(d.shape), np.array([k, std])


def pc_tropo_powerlaw(
    disp,
    hgt,
    geoid:float,
    mask=None,
    alpha:float=1.6,
    h0:float=10000.0,
):
    """Line of sight displacement caused by the troposphere stratified with height, from the displacement itself.

    In every image the displacement of the points of `mask` is fitted by least squares with c + K (h0 - h)^alpha, h the
    height of the point above the geoid: a constant and a power law of the height (with alpha 1 a linear function of
    the height, whatever h0). The troposphere of every point is K ((h0 - h)^alpha - (h0 - h_m)^alpha), h_m the median
    height of the points of `mask`. Deformation that varies with the height among the points of `mask` gets into it:
    give the points of an area without such deformation.

    Parameters
    ----------
    disp : np.ndarray
        line of sight displacement in millimeters, shape (n_points,) or (n_points, n), floating point, numpy or cupy:
        of every image relative to a reference image, e.g. `pc_disp`, or the displacement corrected with
        `pc_tropo_era5`
    hgt : np.ndarray
        height of the points in meters, shape (n_points,), floating point: above the WGS84 ellipsoid, or above the
        geoid with `geoid` 0
    geoid : float
        height of the geoid above the WGS84 ellipsoid at the points in meters, between -150 and 150; 0 when `hgt` is
        the height above the geoid
    mask : np.ndarray, optional
        the points of the fit, bool, shape (n_points,), at least 3 points at different heights; all points by default
    alpha : float, default: 1.6
        exponent of the power law, 0 < alpha <= 5; 1 for a linear function of the height
    h0 : float, default: 10000.0
        height above the geoid in meters above which the troposphere of the images does not differ, above the highest
        point; not used with alpha 1

    Returns
    -------
    tropo : np.ndarray
        line of sight displacement in millimeters that the troposphere stratified with height causes, same shape as
        `disp`, float32, numpy or cupy like `disp`; 0 at the median height of the points of `mask` and 0 in an image
        that is 0 everywhere (the reference image); the corrected displacement is `disp` - `tropo`; nan where `hgt` is
        nan
    k : np.ndarray
        K and its standard deviation of every image in millimeters per meter^alpha, shape (n, 2), or (2,) for `disp`
        of shape (n_points,), float64, numpy

    Raises
    ------
    ValueError
        when the points of `mask` with a value are fewer than 3 or all at the same height
    """
    xp = get_array_module(disp)
    disp = xp.asarray(disp)
    if disp.ndim not in (1, 2):
        raise ArgumentError(f'disp must have shape (n_points,) or (n_points, n), got shape {disp.shape}')
    if not np.issubdtype(disp.dtype, np.floating):
        raise ArgumentError(f'disp must be floating point, got {disp.dtype}')
    hgt = xp.asarray(hgt)
    if hgt.shape != disp.shape[:1] or not np.issubdtype(hgt.dtype, np.floating):
        raise ArgumentError(f'hgt must be floating point of shape ({disp.shape[0]},), got {hgt.dtype} {hgt.shape}')
    if mask is not None:
        mask = xp.asarray(mask)
        if mask.dtype != bool or mask.shape != hgt.shape:
            raise ArgumentError(f'mask must be bool of shape ({disp.shape[0]},), got {mask.dtype} {mask.shape}')
    x = _powerlaw_x(hgt, geoid, alpha, h0)
    est, x_m = _estimation_points(x, mask)
    if disp.ndim == 1:
        return _powerlaw_column(disp, x, est, x_m)
    tropo = xp.empty(disp.shape, dtype=np.float32)
    k = np.empty((disp.shape[1], 2))
    for j in range(disp.shape[1]):
        tropo[:, j], k[j] = _powerlaw_column(disp[:, j], x, est, x_m)
    return tropo, k
