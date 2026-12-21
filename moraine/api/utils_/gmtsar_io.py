"""Read the products of GMTSAR of a subswath of Sentinel-1: parameter files, orbits, images, coordinates of the pixels"""

__all__ = ['read_gmtsar_prm', 'gmtsar_grid', 'read_gmtsar_orbit', 'read_gmtsar_slc', 'gmtsar_posts',
           'read_gmtsar_posts', 'gmtsar_coordinates']

import datetime
import math
import os
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.constants import speed_of_light

from .jit import ngjit
from .orbit import _A, _E2

_POST = np.dtype('<f8'), 5      # a post of trans.dat: range, azimuth, height, longitude, latitude
_BLOCK = 512                    # posts per block of the index of trans.dat
_BATCH = 2048*_BLOCK            # posts read at once when the whole file is read, 42 MB
_NO_DATA_RUN = 32               # samples


def read_gmtsar_prm(path:str)->dict:
    """Read a parameter file of an image.

    Parameters
    ----------
    path : str
        parameter file (.PRM)

    Returns
    -------
    dict
        name -> value (str), the last one where a name is repeated
    """
    values = {}
    for line in Path(path).read_text().splitlines():
        name, sep, value = line.partition('=')
        if sep:
            values[name.strip()] = value.strip()
    return values

def _time(prm, which):
    """UTC time of the first ('start') or the last line ('stop'). The year is in SC_clock_start only (YYYYDDD.fraction),
    which GMTSAR keeps to 1e-10 days, 0.01 lines; clock_start (DDD.fraction, the day of the year counted from 0) has 1e-12"""
    year = int(Decimal(prm[f'SC_clock_{which}']))//1000
    start = datetime.datetime(year, 1, 1, tzinfo=datetime.timezone.utc)
    return start + datetime.timedelta(microseconds=round(Decimal(prm[f'clock_{which}'])*86400000000))

def gmtsar_grid(path:str)->dict:
    """The radar grid and the times of an image of Sentinel-1.

    Parameters
    ----------
    path : str
        parameter file (.PRM) of the image

    Returns
    -------
    dict
        `shape`: (nlines, width) of the image; `start` and `stop`: time of the first and the last line (aware UTC
        datetime); `azimuth_time_interval` (s); `starting_range`: slant range of the first sample (m);
        `range_pixel_size` (m); `wavelength` (m); `earth_radius`: radius of the sphere of the heights of
        trans.dat (m); `slc`: name of the image file
    """
    # GMTSAR counts the samples of Sentinel-1 from 1: near_range is the range one sample before the first one
    # (make_s1a_tops.c: near_range = (slantRangeTime - 1/fs) c/2), the image itself is not moved. The lines count from 0
    prm = read_gmtsar_prm(path)
    try:
        if int(prm['SC_identity']) != 10:
            raise ValueError(f'{path} is an image of satellite {prm["SC_identity"]} of GMTSAR; only Sentinel-1 (10) is '
                             'supported')
        dr = speed_of_light/2/float(prm['rng_samp_rate'])
        return {'shape': (int(prm['num_lines']), int(prm['num_rng_bins'])),
                'start': _time(prm, 'start'), 'stop': _time(prm, 'stop'),
                'azimuth_time_interval': 1/float(prm['PRF']), 'starting_range': float(prm['near_range']) + dr,
                'range_pixel_size': dr, 'wavelength': float(prm['radar_wavelength']),
                'earth_radius': float(prm['earth_radius']), 'slc': prm['SLC_file']}
    except KeyError as e:
        raise ValueError(f'{path} is not the parameter file of an aligned image: it has no {e.args[0]}') from None

def read_gmtsar_orbit(path:str)->tuple:
    """Read the orbit of an image of Sentinel-1.

    Parameters
    ----------
    path : str
        orbit file (.LED)

    Returns
    -------
    first : datetime.datetime
        time of the first state vector, aware UTC datetime
    time : np.ndarray
        times of the state vectors after the first one, seconds, float64, shape (n_state_vectors,)
    pos : np.ndarray
        satellite positions at these times in earth centred, earth fixed coordinates, meters, float64, shape
        (n_state_vectors, 3)
    vel : np.ndarray
        satellite velocities at these times, meters per second, float64, shape (n_state_vectors, 3)
    """
    # first line: number of state vectors, year, day, second, interval; then year, day, second, position and velocity,
    # the day of the year counted from 0
    rows = [line.split() for line in Path(path).read_text().splitlines()[1:] if line.strip()]
    if not rows or any(len(row) != 9 for row in rows):
        raise ValueError(f'{path} is not an orbit file of GMTSAR: a state vector has 9 values')
    times = [datetime.datetime(int(year), 1, 1, tzinfo=datetime.timezone.utc)
             + datetime.timedelta(days=int(day), microseconds=round(Decimal(second)*1000000)) for year, day, second, *_ in rows]
    state = np.array([row[3:] for row in rows], dtype=np.float64)
    return times[0], np.array([(t - times[0]).total_seconds() for t in times]), state[:, :3], state[:, 3:]

@ngjit
def _complex(raw, skip, at_start, at_end, run, out):
    """lines of 16 bit integer (real, imaginary) samples as complex numbers, without the first `skip` samples of `raw`;
    nan in runs of at least `run` zeros and in runs that reach the first or the last sample of the image"""
    ny, nx = out.shape
    n = raw.shape[1]
    for y in range(ny):
        for x in range(nx):
            out[y, x] = complex(raw[y, skip+x, 0], raw[y, skip+x, 1])
        x = 0
        while x < n:
            if raw[y, x, 0] != 0 or raw[y, x, 1] != 0:
                x += 1
                continue
            first = x
            while x < n and raw[y, x, 0] == 0 and raw[y, x, 1] == 0:
                x += 1
            if x - first >= run or (at_start and first == 0) or (at_end and x == n):
                for k in range(max(first, skip), min(x, skip+nx)):
                    out[y, k-skip] = complex(np.nan, np.nan)

def read_gmtsar_slc(path:str, width:int, lines:tuple, samples:tuple)->np.ndarray:
    """Read a part of an image.

    Parameters
    ----------
    path : str
        image file (.SLC), 16 bit integer real and imaginary parts
    width : int
        number of samples per line of the image
    lines : tuple
        (first line, number of lines)
    samples : tuple
        (first sample, number of samples)

    Returns
    -------
    np.ndarray
        the values, complex64, shape (number of lines, number of samples); nan where the image has no data: in runs of
        at least 32 zeros along a line and in the zeros at both ends of the lines of the image. Other zeros are
        samples whose value is rounded to 0
    """
    (y0, ny), (x0, nx) = lines, samples
    # the samples next to the part, to see the whole length of the runs up to _NO_DATA_RUN
    left, right = max(0, x0 - _NO_DATA_RUN + 1), min(width, x0 + nx + _NO_DATA_RUN - 1)
    raw = np.empty((ny, right - left, 2), '<i2')
    with open(path, 'rb', buffering=0) as f:
        for y, line in enumerate(raw):
            if os.preadv(f.fileno(), [line], ((y0 + y)*width + left)*4) != line.nbytes:
                raise ValueError(f'{path} ends before line {y0 + y} of {width} samples')
    out = np.empty((ny, nx), np.complex64)
    _complex(raw, x0 - left, left == 0, right == width, _NO_DATA_RUN, out)
    return out

# trans.dat has the radar coordinates of the posts of a regular DEM in longitude and latitude, row by row, only those
# within the image. Between the posts the ground is the plane through three posts of a cell of the DEM, two triangles per
# cell; a pixel gets the point of the triangle at its range and azimuth. Triangles of neighbouring points in radar
# coordinates instead (Delaunay) would join points that are not neighbours on the ground where the terrain is steep.
# Range and azimuth are so close to linear within a cell that the range of the point found is that of the pixel to 1e-4
# samples.
#
# The ranges in the file count the samples from 1 (see gmtsar_grid); they are counted from 0 as soon as they are read.
#
# The pixels are computed in parts (chunks). A part needs the posts of all triangles that reach into it: those
# within twice the largest difference of range and azimuth between two neighbouring posts. The file is not sorted by
# radar coordinates, so the index keeps the smallest and the largest range and azimuth of every block of _BLOCK posts.

def _read_posts(file, first, count):
    p = np.empty((count, _POST[1]), _POST[0])
    if os.preadv(file.fileno(), [p], first*_POST[1]*8) != p.nbytes:
        raise ValueError(f'{file.name} ends before post {first + count}')
    p[:, 0] -= 1
    return p

def _batches(path, n):
    with open(path, 'rb', buffering=0) as file:
        for first in range(0, n, _BATCH):
            yield _read_posts(file, first, min(_BATCH, n - first))

def _step(d):
    """sum of the differences `d` (> 0) of the coordinates of posts and the number of steps of the DEM they span, to
    average the rounding (1e-6 degrees) of the coordinates; differences across large gaps are left out"""
    k = np.rint(d/np.median(d))
    d, k = d[(k > 0) & (k < 50)], k[(k > 0) & (k < 50)]
    return d.sum(), k.sum()

@ngjit
def _largest_difference(rg, az, lon, lat, west, north, dlon, dlat, row_of, rg_of, az_of, reach):
    """update `reach`, the largest differences of range and azimuth of neighbouring posts, with some posts; `row_of`,
    `rg_of` and `az_of` are the last post of every column. Returns the largest deviation from the grid in steps"""
    off = 0.0
    for i in range(rg.shape[0]):
        x = (lon[i] - west)/dlon
        y = (north - lat[i])/dlat
        col = int(np.rint(x))
        row = int(np.rint(y))
        off = max(off, abs(x - col), abs(y - row))
        if off > 0.25:
            return off
        if row_of[col] == row - 1:
            reach[0] = max(reach[0], abs(rg[i] - rg_of[col]))
            reach[1] = max(reach[1], abs(az[i] - az_of[col]))
        if col > 0 and row_of[col-1] == row:
            reach[0] = max(reach[0], abs(rg[i] - rg_of[col-1]))
            reach[1] = max(reach[1], abs(az[i] - az_of[col-1]))
        row_of[col] = row
        rg_of[col] = rg[i]
        az_of[col] = az[i]
    return off

def gmtsar_posts(path:str)->dict:
    """Index of the radar coordinates of the posts of the DEM, to read those of a part of the image.

    Parameters
    ----------
    path : str
        `topo/trans.dat` of GMTSAR: range (samples, the first one is 1), azimuth (lines, the first one is 0), height,
        longitude and latitude (degrees) of every post of a DEM regular in longitude and latitude, float64

    Returns
    -------
    dict
        `path`; `n`: number of posts; `west`, `north`: smallest longitude and largest latitude (degrees); `dlon`,
        `dlat`: spacing of the DEM (degrees); `reach`: samples and lines around a part of the image that hold all posts
        of the DEM cells in it; `blocks`: smallest and largest range, smallest and largest azimuth of every block of
        512 posts, samples and lines counted from 0, float64, shape (n_blocks, 4)
    """
    size = os.path.getsize(path)
    n = size//(8*_POST[1])
    if size % (8*_POST[1]) or n < 3:
        raise ValueError(f'{path} is not the trans.dat of GMTSAR: it has not 5 float64 values per post')
    west, east, south, north = np.inf, -np.inf, np.inf, -np.inf
    sums = np.zeros((2, 2))
    blocks, last = [], None
    for p in _batches(path, n):
        if not np.isfinite(p).all():
            raise ValueError(f'{path} has values that are not finite')
        lon, lat = p[:, 3], p[:, 4]
        west, east, south, north = min(west, lon.min()), max(east, lon.max()), min(south, lat.min()), max(north, lat.max())
        dlon, dlat = (np.diff(a, prepend=a[0] if last is None else last[k]) for k, a in ((3, lon), (4, lat)))
        last = p[-1].copy()
        for k, d in enumerate((dlon[(dlat == 0) & (dlon > 0)], abs(dlat[dlat != 0]))):
            if len(d):
                sums[k] += _step(d)
        first = np.arange(0, len(p), _BLOCK)
        blocks.append(np.stack([f.reduceat(p[:, k], first) for k in (0, 1) for f in (np.minimum, np.maximum)], 1))
    if not sums[:, 1].all():
        raise ValueError(f'{path} has not the posts of a DEM, row by row')
    dlon, dlat = (float(a) for a in sums[:, 0]/sums[:, 1])
    ncols = int(np.rint((east - west)/dlon)) + 1
    row_of, rg_of, az_of, reach = np.full(ncols, -2), np.zeros(ncols), np.zeros(ncols), np.zeros(2)
    for p in _batches(path, n):
        off = _largest_difference(*(np.ascontiguousarray(p[:, k]) for k in (0, 1, 3, 4)), west, north, dlon, dlat,
                                  row_of, rg_of, az_of, reach)
        if off > 0.25:
            raise ValueError(f'the posts of {path} are not on a regular grid in longitude and latitude ({dlon:.8f} by '
                             f'{dlat:.8f} degrees)')
    return {'path': str(path), 'n': n, 'west': float(west), 'north': float(north), 'dlon': dlon, 'dlat': dlat,
            'reach': tuple(float(2*a + 1) for a in reach), 'blocks': np.concatenate(blocks)}

def read_gmtsar_posts(posts:dict, lines:tuple, samples:tuple)->np.ndarray:
    """Read the posts of the DEM within a part of the image.

    Parameters
    ----------
    posts : dict
        index of the posts (`gmtsar_posts`)
    lines : tuple
        (first line, number of lines), may reach beyond the image
    samples : tuple
        (first sample, number of samples), may reach beyond the image

    Returns
    -------
    np.ndarray
        range (samples) and azimuth (lines), both counted from 0, height, longitude and latitude (degrees) of the posts
        with a range from the first to the last sample and an azimuth from the first to the last line, float64, shape
        (number of posts, 5)
    """
    (y0, ny), (x0, nx) = lines, samples
    y1, x1 = y0 + ny - 1, x0 + nx - 1
    b = posts['blocks']
    use = np.flatnonzero((b[:, 0] <= x1) & (b[:, 1] >= x0) & (b[:, 2] <= y1) & (b[:, 3] >= y0))
    parts = [np.empty((0, _POST[1]))]
    with open(posts['path'], 'rb', buffering=0) as file:
        for run in np.split(use, np.flatnonzero(np.diff(use) > 1) + 1) if len(use) else ():
            end = min((int(run[-1]) + 1)*_BLOCK, posts['n'])
            for first in range(int(run[0])*_BLOCK, end, _BATCH):
                p = _read_posts(file, first, min(_BATCH, end - first))
                parts.append(p[(p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)])
    return np.concatenate(parts)

def _ellipsoid_height(lat, height, earth_radius):
    """height above the WGS84 ellipsoid (m) of points at the latitude `lat` (degrees) and the height `height` (m) above the
    sphere of the radius `earth_radius` (m) around the centre of the earth"""
    s2 = np.sin(np.radians(lat))**2
    n = _A/np.sqrt(1 - _E2*s2)
    # |point|^2 = ((n + h) cos)^2 + ((n (1 - e2) + h) sin)^2, solved for h
    b = n*(1 - _E2*s2)
    c = n**2*(1 - s2 + (1 - _E2)**2*s2) - (earth_radius + height)**2
    return np.sqrt(b**2 - c) - b

@ngjit
def _fill_triangles(rg, az, lon, lat, hgt, out_lon, out_lat, out_hgt):
    """longitude, latitude and height of the pixels in the triangles of the cells of a DEM; `rg` and `az`: sample and line
    of its posts relative to the first pixel, nan where there is no post. The highest point where several triangles
    cover a pixel (layover)"""
    ny, nx = out_hgt.shape
    for i in range(rg.shape[0] - 1):
        for j in range(rg.shape[1] - 1):
            for half in range(2):
                pi, pj = i + half, j + half
                x0, y0 = rg[pi, pj], az[pi, pj]
                x1, y1 = rg[i, j+1], az[i, j+1]
                x2, y2 = rg[i+1, j], az[i+1, j]
                d = (x1 - x0)*(y2 - y0) - (x2 - x0)*(y1 - y0)
                if not d*d > 0:                                 # no post, or the triangle is seen from its edge
                    continue
                first_x = max(0, math.ceil(min(x0, x1, x2)))
                last_x = min(nx - 1, math.floor(max(x0, x1, x2)))
                for y in range(max(0, math.ceil(min(y0, y1, y2))), min(ny - 1, math.floor(max(y0, y1, y2))) + 1):
                    for x in range(first_x, last_x + 1):
                        u = ((x - x0)*(y2 - y0) - (x2 - x0)*(y - y0))/d
                        v = ((x1 - x0)*(y - y0) - (x - x0)*(y1 - y0))/d
                        if u < -1e-9 or v < -1e-9 or u + v > 1 + 1e-9:
                            continue
                        h = hgt[pi, pj] + u*(hgt[i, j+1] - hgt[pi, pj]) + v*(hgt[i+1, j] - hgt[pi, pj])
                        if out_hgt[y, x] >= h:                  # false for nan
                            continue
                        out_hgt[y, x] = h
                        out_lon[y, x] = lon[pi, pj] + u*(lon[i, j+1] - lon[pi, pj]) + v*(lon[i+1, j] - lon[pi, pj])
                        out_lat[y, x] = lat[pi, pj] + u*(lat[i, j+1] - lat[pi, pj]) + v*(lat[i+1, j] - lat[pi, pj])

def gmtsar_coordinates(posts:dict, earth_radius:float, lines:tuple, samples:tuple)->tuple:
    """Coordinates of the pixels of a part of the image, interpolated between the posts of the DEM.

    Parameters
    ----------
    posts : dict
        index of the posts (`gmtsar_posts`)
    earth_radius : float
        radius of the sphere of the heights of the posts, m (`gmtsar_grid` of `topo/master.PRM`)
    lines : tuple
        (first line, number of lines)
    samples : tuple
        (first sample, number of samples)

    Returns
    -------
    lon : np.ndarray
        longitude of the pixels (WGS84), degrees, -180 .. 180, float64, shape (number of lines, number of samples); nan
        where the DEM has no posts around the pixel. The highest point of the DEM at the range and azimuth of the pixel
        where there are several (layover)
    lat : np.ndarray
        latitude (WGS84), degrees, shape, dtype and nan like `lon`
    hgt : np.ndarray
        height above the WGS84 ellipsoid, m, shape, dtype and nan like `lon`
    """
    (y0, ny), (x0, nx) = lines, samples
    lon, lat, hgt = (np.full((ny, nx), np.nan) for _ in range(3))
    rx, ry = (math.ceil(a) for a in posts['reach'])
    p = read_gmtsar_posts(posts, (y0 - ry, ny + 2*ry), (x0 - rx, nx + 2*rx))
    if len(p):
        i = np.rint((posts['north'] - p[:, 4])/posts['dlat']).astype(np.int64)
        j = np.rint((p[:, 3] - posts['west'])/posts['dlon']).astype(np.int64)
        i -= i.min()
        j -= j.min()
        dem = np.full((5, i.max() + 1, j.max() + 1), np.nan)
        dem[:, i, j] = (p[:, 0] - x0, p[:, 1] - y0, p[:, 3], p[:, 4], _ellipsoid_height(p[:, 4], p[:, 2], earth_radius))
        _fill_triangles(*dem, lon, lat, hgt)
        lon[lon > 180] -= 360
    return lon, lat, hgt
