"""Load the coregistered Sentinel-1 stacks of ISCE2 (topsStack), with the same outputs as the GAMMA loader"""

__all__ = ['load_isce2_metadata', 'load_isce2_rslc', 'load_isce2_geometry', 'load_isce2_bperp']

import datetime
import logging
import math
import re
from pathlib import Path

import numpy as np
import zarr

from ..api.utils_.chunk import all_chunk_slices
from ..api.utils_.isce2_io import read_isce2_swath, isce2_grid, isce2_image, isce2_image_shape, read_isce2_image
from ..api.utils_.orbit import bperp as _bperp, _ground_speed, _seen_from
from .executor import Chunk, Executor
from .load import _bperp_zarr, _merca_bbox
from .logging import mc_logger
from .utils_ import ArgumentError, _bbox, write_toml

# The coregistered images of topsStack are flattened already: it resamples the bursts of every date to the grid of the
# reference with the range offsets from the orbits and the DEM and multiplies them by exp(j 4 pi/wavelength offset), the
# range offset in m (resamp_slc with the reference as `flatten`), which is the orbital and topographic phase that
# `load_gamma_flatten_rslc` removes. A range misregistration estimated from the images is part of the offset: it adds
# one phase to all pixels of an image, as the reference point of the unwrapped phase does.

_GEOMETRY = 'merged/geom_reference'


def _swaths(directory):
    """metadata of the swaths in `directory` (IW1.xml, ...), list of `read_isce2_swath`"""
    files = sorted(Path(directory).glob('IW?.xml'))
    if not files:
        raise FileNotFoundError(f'no IW?.xml in {directory}')
    return [read_isce2_swath(str(f)) for f in files]

def _slc(stack_dir, date):
    return str(Path(stack_dir)/'merged'/'SLC'/date/f'{date}.slc')

def _dates(stack_dir):
    """the dates of the merged images, sorted, and the index of the reference, the one that is not in secondarys/"""
    is_date = lambda p: p.is_dir() and re.fullmatch(r'\d{8}', p.name)
    merged, secondarys = (sorted(p.name for p in (Path(stack_dir)/d).glob('*') if is_date(p))
                          for d in ('merged/SLC', 'secondarys'))
    if not merged:
        raise ArgumentError(f'stack_dir {stack_dir} has no images merged/SLC/YYYYMMDD: it must be the working directory of '
                            'stackSentinel.py after its last step')
    reference = [date for date in merged if date not in secondarys]
    if len(reference) != 1:
        raise ValueError(f'one date of {stack_dir}/merged/SLC, the reference, must not be in {stack_dir}/secondarys; '
                         f'found {reference}')
    return merged, merged.index(reference[0])

def _window(window, shape):
    """`window` checked against the (nlines, width) of the merged images; the whole images for None"""
    if window is None:
        return 0, shape[0], 0, shape[1]
    y0, ny, x0, nx = (int(v) for v in window)
    if not (0 <= y0 and 1 <= ny and y0 + ny <= shape[0] and 0 <= x0 and 1 <= nx and x0 + nx <= shape[1]):
        raise ArgumentError(f'window [first line, number of lines, first sample, number of samples] = {[y0, ny, x0, nx]} '
                            f'is not inside the images of {shape[0]} lines and {shape[1]} samples')
    return y0, ny, x0, nx

def _image(path, shape, bands=1):
    """the file of a merged image, checked against the grid of the reference"""
    file = isce2_image(path)
    found = isce2_image_shape(file)
    if found != (bands, *shape):
        raise ValueError(f'{file} has (bands, lines, samples) = {found}, the swaths of the reference give {(bands, *shape)}')
    return file

def _geometry(stack_dir, shape, *names):
    return [_image(str(Path(stack_dir)/_GEOMETRY/f'{name}.rdr'), shape, 2 if name == 'los' else 1) for name in names]

def _orbits(stack_dir, dates, ref):
    """the state vectors of every date, the same number for all of them: times (s after the first one of the date),
    positions and velocities, shapes (nimages, n), (nimages, n, 3), (nimages, n, 3), and the first times (datetime)"""
    orbits = []
    for k, date in enumerate(dates):
        swaths = _swaths(Path(stack_dir)/'reference' if k == ref else Path(stack_dir)/'secondarys'/date)
        orbit = {t: v for s in swaths for t, v in s['orbit'].items()}
        start = min(s['bursts'][0]['sensingstart'] for s in swaths)
        stop = max(s['bursts'][-1]['sensingstop'] for s in swaths)
        orbits.append((sorted(orbit), orbit, start + (stop - start)/2))
    # topsStack keeps the state vectors within 1 min of the bursts: their number differs by one between the dates
    n = min(len(times) for times, _, _ in orbits)
    time, pos, vel, first = [], [], [], []
    for times, orbit, middle in orbits:
        k0 = min(max(sum(t < middle for t in times) - n//2, 0), len(times) - n)
        times = times[k0:k0+n]
        first.append(times[0])
        time.append([(t - times[0]).total_seconds() for t in times])
        pos.append([orbit[t][0] for t in times])
        vel.append([orbit[t][1] for t in times])
    return np.array(time), np.array(pos, dtype=np.float64), np.array(vel, dtype=np.float64), first

def _line_blocks(y0, ny, nx):
    """(first line, number of lines) of blocks of about 16 million samples"""
    step = max(1, 2**24//nx)
    return [(y, min(step, y0 + ny - y)) for y in range(y0, y0 + ny, step)]

def _lonlat(files, lines, samples):
    """longitude and latitude of a part of the images, nan where no burst has data (both are 0)"""
    lon, lat = (read_isce2_image(f, lines, samples) for f in files)
    nodata = (lon == 0) & (lat == 0)
    lon[nodata], lat[nodata] = np.nan, np.nan
    return lon, lat

def _box_window(files, shape, bbox):
    """the smallest window with all pixels inside `bbox`"""
    w, s, e, n = bbox
    lines, samples = [], np.zeros(shape[1], dtype=bool)
    for y, ny in _line_blocks(0, *shape):
        lon, lat = _lonlat(files, (y, ny), (0, shape[1]))
        inside = ((lon >= w) & (lon <= e) | (lon + 360 >= w) & (lon + 360 <= e)) & (lat >= s) & (lat <= n)
        lines.append(inside.any(1))
        samples |= inside.any(0)
    lines, samples = np.flatnonzero(np.concatenate(lines)), np.flatnonzero(samples)
    if len(lines) == 0:
        raise ArgumentError(f'no pixel of the images is in the lonlat_bbox {list(bbox)}')
    return tuple(int(v) for v in (lines[0], lines[-1] - lines[0] + 1, samples[0], samples[-1] - samples[0] + 1))

@mc_logger
def load_isce2_metadata(stack_dir:str,
                        meta_file:str,
                        lonlat_bbox:list[float]|str=None,
                       ):
    """Metadata of a stack of ISCE2 topsStack (dates, wavelength, pixel spacings, extent, window) as a toml file.

    Parameters
    ----------
    stack_dir : str
        input: working directory of topsStack (`stackSentinel.py -W slc`) with `reference`, `secondarys` and `merged`
    meta_file : str
        output: toml file with `dates`, the date of every image (YYYYMMDD), nimages strings in date order; `times`, the
        time at which the satellite saw the scene centre in every image (UTC, to the microsecond), nimages date-times in
        the order of `dates`; `radar_wavelength`, `range_pixel_spacing` (slant range) and `azimuth_pixel_spacing` (on
        the ground at the scene centre) in m; `lonlat_bbox` (degrees) and `merca_bbox` (web mercator, m) of the pixels
        of the window, [west, south, east, north]; `perpendicular_baseline`, that of every image relative to the
        reference image at the scene centre (m), nimages values in the order of `dates`; `window`, the part of the
        merged images to load, [first line, number of lines, first sample, number of samples], counted from 0
    lonlat_bbox : list of float, optional
        area to load, [west, south, east, north] in degrees: the window is the smallest one with all pixels in it.
        Default: the whole images
    """
    logger = logging.getLogger(__name__)
    if lonlat_bbox is not None:
        lonlat_bbox = _bbox(lonlat_bbox, 'lonlat_bbox')
    dates, ref = _dates(stack_dir)
    grid = isce2_grid(_swaths(Path(stack_dir)/'reference'))
    shape = grid['shape']
    logger.info(f'number of images: {len(dates)}, reference: {dates[ref]}, merged images of {shape[0]} lines and '
                f'{shape[1]} samples')
    *lonlat, hgt_file = _geometry(stack_dir, shape, 'lon', 'lat', 'hgt')

    y0, ny, x0, nx = _box_window(lonlat, shape, lonlat_bbox) if lonlat_bbox is not None else _window(None, shape)
    logger.info(f'window: lines {y0} to {y0+ny-1}, samples {x0} to {x0+nx-1}')
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for lines in _line_blocks(y0, ny, nx):
        for i, v in enumerate(_lonlat(lonlat, lines, (x0, nx))):
            if not np.isnan(v).all():
                low[i], high[i] = min(low[i], np.nanmin(v)), max(high[i], np.nanmax(v))
    if not np.isfinite(low).all():
        raise ValueError(f'no pixel of the window has coordinates in {lonlat[0]}')

    # scene centre: the pixel with coordinates nearest to the centre of the window on its centre line
    centre = (y0 + ny//2, 1)
    lon, lat = (v[0] for v in _lonlat(lonlat, centre, (x0, nx)))
    valid = np.flatnonzero(~np.isnan(lon))
    if len(valid) == 0:
        raise ValueError(f'no pixel of the centre line of the window (line {centre[0]}) has coordinates')
    j = int(valid[np.argmin(abs(valid - nx//2))])
    point = float(lon[j]), float(lat[j]), float(read_isce2_image(hgt_file, centre, (x0 + j, 1))[0, 0])
    logger.info(f'scene centre: line {ny//2}, sample {j} of the window, longitude {point[0]:.5f}, latitude {point[1]:.5f}, '
                f'height {point[2]:.1f} m')
    *orbits, first = _orbits(stack_dir, dates, ref)
    seconds = _seen_from(*point, *orbits)[0]
    if not np.isfinite(seconds).all():
        raise ValueError(f'the orbits of {[d for d, t in zip(dates, seconds) if not np.isfinite(t)]} do not see the scene '
                         'centre within the times of their state vectors')
    base = _bperp(*(np.array([v]) for v in point), *orbits, ref)[0]
    speed = _ground_speed(*point, *(a[ref] for a in orbits))

    box = [float(low[0]), float(low[1]), float(high[0]), float(high[1])]
    meta = {'dates': dates,
            'times': [t0 + datetime.timedelta(seconds=float(t)) for t0, t in zip(first, seconds)],
            'radar_wavelength': grid['wavelength'],
            'range_pixel_spacing': grid['range_pixel_size'],
            'azimuth_pixel_spacing': speed*grid['azimuth_time_interval'],
            'lonlat_bbox': box,
            'merca_bbox': _merca_bbox(box),
            'perpendicular_baseline': base,
            'window': [y0, ny, x0, nx]}
    Path(meta_file).parent.mkdir(parents=True, exist_ok=True)
    logger.info('All meta data: \n' + write_toml(meta_file, meta))
    logger.info('Done.')

def _slc_task(file, lines, samples, out, part):
    """read a part of one image and write it to the zarr `out`, nan where no burst has data"""
    slc = read_isce2_image(file, lines, samples)
    slc[slc == 0] = np.nan + 1j*np.nan
    Chunk(out, part).write(slc[:, :, None])

@mc_logger
def load_isce2_rslc(stack_dir:str,
                    rslc:str,
                    window:tuple[int,int,int,int]=None,
                    chunks:tuple[int,int]=(1000,1000),
                    processes=False,
                    n_workers=1,
                    threads_per_worker=4,
                   ):
    """Flattened rslc stack of the merged images of ISCE2 topsStack: their orbital and topographic phase is removed.

    Parameters
    ----------
    stack_dir : str
        input: working directory of topsStack (`stackSentinel.py -W slc`) with `reference`, `secondarys` and `merged`;
        the images are `merged/SLC/YYYYMMDD/YYYYMMDD.slc.full`
    rslc : str
        output: flattened rslc stack, shape (nlines, width, nimages), complex64, the images in date order; nan where no
        burst has data
    window : tuple[int, int, int, int], optional
        part of the images to load, (first line, number of lines, first sample, number of samples), counted from 0: the
        `window` of `load-isce2-metadata`. Default: the whole images
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of `rslc`
    processes : default: False
        use processes for the workers instead of threads
    n_workers : default: 1
        number of workers
    threads_per_worker : default: 4
        tasks a worker runs at the same time; a task holds the lines of one chunk of one image in memory
    """
    logger = logging.getLogger(__name__)
    dates, ref = _dates(stack_dir)
    shape = isce2_grid(_swaths(Path(stack_dir)/'reference'))['shape']
    y0, ny, x0, nx = _window(window, shape)
    files = [_image(_slc(stack_dir, date), shape) for date in dates]
    logger.info(f'images of {shape[0]} lines and {shape[1]} samples, reference {dates[ref]}:\n'
                + '\n'.join(f'{k:4d}  {date}  {file}' for k, (date, file) in enumerate(zip(dates, files))))
    logger.info(f'window: lines {y0} to {y0+ny-1}, samples {x0} to {x0+nx-1}')
    out = zarr.open(rslc, mode='w', shape=(ny, nx, len(dates)), dtype=np.complex64, chunks=(*chunks, 1))
    logger.zarr_info(rslc, out)
    # one task per image and row of chunks
    tasks = [(file, (y0 + sl.start, sl.stop - sl.start), (x0, nx), rslc, (sl, slice(0, nx), slice(k, k+1)))
             for k, file in enumerate(files) for sl, in all_chunk_slices((ny,), (chunks[0],))]
    with Executor(n_workers=n_workers, threads_per_worker=threads_per_worker, processes=processes) as ex:
        ex.map(_slc_task, tasks, desc='images')
    logger.info('done.')

def _wrapped(x):
    """angle in -pi .. pi"""
    return (x + math.pi) % (2*math.pi) - math.pi

def _geometry_task(files, lines, samples, starting_range, dr, outs, part):
    """read the geometry of some lines and write the latitude, longitude, height, look vector and range"""
    lon, lat = _lonlat(files[:2], lines, samples)
    nodata = np.isnan(lon)
    hgt = read_isce2_image(files[2], lines, samples).astype(np.float32)
    # los.rdr: incidence angle at the pixel and azimuth of the direction to the satellite, counterclockwise from
    # north, in degrees
    incidence, azimuth = (np.radians(read_isce2_image(files[3], lines, samples, band=b).astype(np.float64)) for b in (1, 2))
    theta, phi = (a.astype(np.float32) for a in (math.pi/2 - incidence, _wrapped(azimuth + math.pi/2)))
    for a in (hgt, theta, phi):
        a[nodata] = np.nan
    slant = np.broadcast_to((starting_range + np.arange(samples[0], samples[0] + samples[1])*dr).astype(np.float32), lon.shape)
    for out, a in zip(outs, (lat, lon, hgt, theta, phi, slant)):
        Chunk(out, part).write(a)

@mc_logger
def load_isce2_geometry(stack_dir:str,
                        lat_zarr:str,
                        lon_zarr:str,
                        hgt_zarr:str,
                        theta_zarr:str,
                        phi_zarr:str,
                        range_zarr:str,
                        window:tuple[int,int,int,int]=None,
                        chunks:tuple[int,int]=(1000,1000),
                        processes=False,
                        n_workers=1,
                        threads_per_worker=2,
                       ):
    """Coordinates, look vector and slant range of every pixel, from the merged geometry of ISCE2 topsStack.
    Pixels where no burst has data are nan in all outputs but the slant range.

    Parameters
    ----------
    stack_dir : str
        input: working directory of topsStack (`stackSentinel.py -W slc`) with `reference` and
        `merged/geom_reference/{lat,lon,hgt,los}.rdr.full`
    lat_zarr : str
        output: latitude (WGS84) in degrees, shape (nlines, width), float64
    lon_zarr : str
        output: longitude (WGS84) in degrees, shape (nlines, width), float64
    hgt_zarr : str
        output: height of the DEM of topsStack, meters above the WGS84 ellipsoid, shape (nlines, width), float32
    theta_zarr : str
        output: elevation angle of the look vector (from the pixel to the satellite) above the horizontal, radians, shape
        (nlines, width), float32
    phi_zarr : str
        output: orientation angle of the look vector, radians counterclockwise from east, -pi .. pi, shape
        (nlines, width), float32
    range_zarr : str
        output: slant range in meters, shape (nlines, width), float32
    window : tuple[int, int, int, int], optional
        part of the images to load, (first line, number of lines, first sample, number of samples), counted from 0: the
        `window` of `load-isce2-metadata`. Default: the whole images
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of the outputs
    processes : default: False
        use processes for the workers instead of threads
    n_workers : default: 1
        number of workers
    threads_per_worker : default: 2
        tasks a worker runs at the same time; a task holds the lines of one chunk in memory
    """
    logger = logging.getLogger(__name__)
    grid = isce2_grid(_swaths(Path(stack_dir)/'reference'))
    y0, ny, x0, nx = _window(window, grid['shape'])
    files = _geometry(stack_dir, grid['shape'], 'lon', 'lat', 'hgt', 'los')
    logger.info(f'images of {grid["shape"][0]} lines and {grid["shape"][1]} samples, window: lines {y0} to {y0+ny-1}, '
                f'samples {x0} to {x0+nx-1}')
    outs = [lat_zarr, lon_zarr, hgt_zarr, theta_zarr, phi_zarr, range_zarr]
    for path, dtype in zip(outs, (np.float64, np.float64, *[np.float32]*4)):
        logger.zarr_info(path, zarr.open(path, mode='w', shape=(ny, nx), dtype=dtype, chunks=tuple(chunks)))
    tasks = [(files, (y0 + sl.start, sl.stop - sl.start), (x0, nx), grid['starting_range'], grid['range_pixel_size'], outs,
              (sl, slice(0, nx))) for sl, in all_chunk_slices((ny,), (chunks[0],))]
    with Executor(n_workers=n_workers, threads_per_worker=threads_per_worker, processes=processes) as ex:
        ex.map(_geometry_task, tasks, desc='rows of chunks')
    logger.info('done.')

@mc_logger
def load_isce2_bperp(stack_dir:str,
                     lat_zarr:str,
                     lon_zarr:str,
                     hgt_zarr:str,
                     bperp_zarr:str,
                     chunks:tuple[int,int]=None,
                     cuda:bool=False,
                     processes=None,
                     n_workers=None,
                     threads_per_worker=None,
                    ):
    """Perpendicular baseline of every image relative to the reference image at every pixel, from the orbits.

    Parameters
    ----------
    stack_dir : str
        input: working directory of topsStack (`stackSentinel.py`) with `reference`, `secondarys` and `merged`; the images
        are in date order, as in `load-isce2-rslc`
    lat_zarr : str
        input: latitude of the pixels (WGS84), degrees, shape (nlines, width), float64 (`load-isce2-geometry`)
    lon_zarr : str
        input: longitude of the pixels (WGS84), degrees, shape (nlines, width), float64 (`load-isce2-geometry`)
    hgt_zarr : str
        input: height of the pixels above the WGS84 ellipsoid, meters, shape (nlines, width), float32
        (`load-isce2-geometry`)
    bperp_zarr : str
        output: perpendicular baseline, meters, shape (nlines, width, nimages), float32, chunks (`chunks`, 1): the
        component of the position of the satellite of each image relative to that of the reference image, each when
        it sees the pixel, perpendicular to the line of sight of the reference and to its flight direction, positive
        upwards; 0 for the reference image; nan where the latitude, longitude or height is nan
    chunks : tuple[int, int], optional
        data processing chunk size, same as `lat_zarr` by default
    cuda : bool, default: False
        if use cuda for processing, false by default
    processes : optional
        use processes (True) or threads (False) for the workers, only for cpu processing. Default: False
    n_workers : optional
        number of workers. Default: 1 for cpu, one per GPU for cuda
    threads_per_worker : optional
        tasks a worker runs at the same time. Default: 1
    """
    logger = logging.getLogger(__name__)
    dates, ref = _dates(stack_dir)
    *orbits, _ = _orbits(stack_dir, dates, ref)
    logger.info(f'number of images: {len(dates)}, reference: {dates[ref]}, state vectors per image: {orbits[0].shape[1]}')
    _bperp_zarr(orbits, ref, lat_zarr, lon_zarr, hgt_zarr, bperp_zarr, None, chunks, cuda, processes, n_workers,
                threads_per_worker)
    logger.info('done.')
