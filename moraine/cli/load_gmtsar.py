"""Load the aligned Sentinel-1 stacks of GMTSAR (one subswath), with the same outputs as the GAMMA loader"""

__all__ = ['load_gmtsar_metadata', 'load_gmtsar_geometry', 'load_gmtsar_rslc', 'load_gmtsar_bperp']

import datetime
import functools
import logging
import re
from pathlib import Path

import numpy as np
import zarr

from ..api.utils_.chunk import all_chunk_slices
from ..api.utils_.gmtsar_io import (_batches, gmtsar_coordinates, gmtsar_grid, gmtsar_posts, read_gmtsar_orbit,
                                    read_gmtsar_slc)
from ..api.utils_.orbit import look_vector
from .executor import Chunk, Executor
from .load import _bperp_zarr, _coordinates_shape, _flatten_zarr, _window, _write_metadata
from .logging import mc_logger
from .utils_ import ArgumentError, _bbox

# GMTSAR aligns the images of a subswath to the reference (raw/) and computes the radar coordinates of the posts of the
# DEM from the orbit of the reference (topo/trans.dat). It removes the phase of the flat earth and the topography from
# every interferogram, not from the images: here they are flattened with the coordinates and the orbits as those of GAMMA
# (decision 0062).

def _stack(swath_dir):
    """the images of a subswath in date order: dates, parameters (`gmtsar_grid`), image files, orbit files, the index of
    the reference"""
    raw, master = Path(swath_dir)/'raw', Path(swath_dir)/'topo'/'master.PRM'
    if not master.is_file():
        raise ArgumentError(f'swath_dir {swath_dir} has no topo/master.PRM: it must be the directory of a subswath of GMTSAR, '
                            'such as F1, with the aligned images in raw and the radar coordinates of the DEM in topo')
    topo = gmtsar_grid(str(master))
    stem = topo['slc'].removesuffix('.SLC')
    form = re.fullmatch(r'S1_\d{8}_(ALL|\d{6})(_F\d)', stem)
    if form is None:
        raise ValueError(f'{master}: the reference image {topo["slc"]} is not named S1_YYYYMMDD_ALL_F? or '
                         'S1_YYYYMMDD_HHMMSS_F?')
    # the parameter files of the parts that were joined to an image remain in raw: S1_YYYYMMDD_HHMMSS next to _ALL
    pattern = r'S1_(\d{8})_' + ('ALL' if form[1] == 'ALL' else r'\d{6}') + form[2]
    stems = {}
    for path in sorted(raw.glob('S1_*.PRM')):
        name = re.fullmatch(pattern, path.stem)
        if name is None or not path.with_suffix('.SLC').is_file():
            continue
        if name[1] in stems:
            raise ValueError(f'{raw} has two images of {name[1]}: {stems[name[1]]} and {path.stem}')
        stems[name[1]] = path.stem
    if stem not in stems.values():
        raise ValueError(f'{raw} has no image {stem}, the reference of {master}')
    dates = list(stems)
    ref = list(stems.values()).index(stem)
    grids = [gmtsar_grid(str(raw/f'{s}.PRM')) for s in stems.values()]
    if any(grids[ref][k] != topo[k] for k in ('shape', 'starting_range', 'start')):
        raise ValueError(f'{master} has another grid than {raw/stem}.PRM: the radar coordinates of the DEM were computed for '
                         'a part of the images (region_cut of GMTSAR), which is not supported')
    for date, grid, s in zip(dates, grids, stems.values()):
        if grid['shape'] != topo['shape']:
            raise ValueError(f'{raw/s}.PRM: an image of {grid["shape"][0]} lines and {grid["shape"][1]} samples, the '
                             f'reference has {topo["shape"]}: it is not aligned to it')
        size = (raw/f'{s}.SLC').stat().st_size
        if size % (4*grid['shape'][1]) or size < 4*grid['shape'][0]*grid['shape'][1]:
            raise ValueError(f'{raw/s}.SLC has {size} bytes, not those of {grid["shape"][0]} lines of {grid["shape"][1]} '
                             'samples')
        day = datetime.datetime.strptime(date, '%Y%m%d').replace(tzinfo=datetime.timezone.utc)
        # an image named after its date may start just after midnight
        if not datetime.timedelta(0) <= grid['start'] - day < datetime.timedelta(days=1, minutes=1):
            raise ValueError(f'{raw/s}.PRM: the first line is of {grid["start"]}, not of {date}')
    return dates, grids, [str(raw/f'{s}.SLC') for s in stems.values()], [str(raw/f'{s}.LED') for s in stems.values()], ref

def _orbits(grids, files):
    """the state vectors of every image within 1 min of its lines, the same number for all of them: times (s after the
    first one of the image), positions and velocities, shapes (nimages, n), (nimages, n, 3), (nimages, n, 3), and the first
    times (datetime)"""
    margin = datetime.timedelta(minutes=1)
    orbits = []
    for grid, file in zip(grids, files):
        first, time, pos, vel = read_gmtsar_orbit(file)
        k = np.flatnonzero((time >= (grid['start'] - margin - first).total_seconds())
                           & (time <= (grid['stop'] + margin - first).total_seconds()))
        orbits.append((first, time[k], pos[k], vel[k]))
    n = min(len(time) for _, time, _, _ in orbits)
    if n < 4:
        raise ValueError(f'{files[int(np.argmin([len(o[1]) for o in orbits]))]} has {n} state vectors within 1 min of the '
                         'image, 4 are needed')
    firsts = [first + datetime.timedelta(seconds=float(time[0])) for first, time, _, _ in orbits]
    return (np.array([time[:n] - time[0] for _, time, _, _ in orbits]), np.array([pos[:n] for _, _, pos, _ in orbits]),
            np.array([vel[:n] for _, _, _, vel in orbits]), firsts)

def _posts(swath_dir):
    path = Path(swath_dir)/'topo'/'trans.dat'
    if not path.is_file():
        raise ArgumentError(f'swath_dir {swath_dir} has no topo/trans.dat, the radar coordinates of the DEM that '
                            'dem2topo_ra.csh of GMTSAR computes')
    return gmtsar_posts(str(path))

def _line_blocks(y0, ny, nx):
    """(first line, number of lines) of blocks of about 4 million samples"""
    step = max(1, 2**22//nx)
    return [(y, min(step, y0 + ny - y)) for y in range(y0, y0 + ny, step)]

def _inside(lon, lat, bbox):
    w, s, e, n = bbox
    return ((lon >= w) & (lon <= e) | (lon + 360 >= w) & (lon + 360 <= e) | (lon - 360 >= w) & (lon - 360 <= e)) \
        & (lat >= s) & (lat <= n)

def _box_window(posts, earth_radius, shape, bbox):
    """the smallest window with all pixels inside `bbox`"""
    # first the window of the DEM cells in the box: that of the posts within one step of it
    w, s, e, n = bbox
    around = w - posts['dlon'], s - posts['dlat'], e + posts['dlon'], n + posts['dlat']
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for p in _batches(posts['path'], posts['n']):
        p = p[_inside(p[:, 3], p[:, 4], around), :2]
        if len(p):
            low, high = np.minimum(low, p.min(0)), np.maximum(high, p.max(0))
    none = ArgumentError(f'no pixel of the images is in the lonlat_bbox {list(bbox)}')
    if not np.isfinite(low).all():
        raise none
    x0, y0 = (max(0, int(v)) for v in np.floor(low))
    x1, y1 = (min(m - 1, int(v)) for m, v in zip(shape[::-1], np.ceil(high)))
    if x1 < x0 or y1 < y0:
        raise none
    lines, samples = [], np.zeros(x1 - x0 + 1, dtype=bool)
    for block in _line_blocks(y0, y1 - y0 + 1, x1 - x0 + 1):
        lon, lat, _ = gmtsar_coordinates(posts, earth_radius, block, (x0, x1 - x0 + 1))
        inside = _inside(lon, lat, bbox)
        lines.append(inside.any(1))
        samples |= inside.any(0)
    lines, samples = np.flatnonzero(np.concatenate(lines)), np.flatnonzero(samples)
    if len(lines) == 0:
        raise none
    return (y0 + int(lines[0]), int(lines[-1] - lines[0]) + 1, x0 + int(samples[0]), int(samples[-1] - samples[0]) + 1)

@mc_logger
def load_gmtsar_metadata(swath_dir:str,
                         meta_file:str,
                         lonlat_bbox:list[float]|str=None,
                        ):
    """Metadata of a stack of GMTSAR (dates, wavelength, pixel spacings, extent, window) as a toml file.

    Parameters
    ----------
    swath_dir : str
        input: directory of a subswath of Sentinel-1 of GMTSAR, such as F1, with the aligned images in `raw`
        (S1_*.PRM, .LED, .SLC) and `topo/master.PRM` and `topo/trans.dat`
    meta_file : str
        output: toml file with `dates`, the date of every image (YYYYMMDD, from the file names), nimages strings in date
        order; `times`, the time at which the satellite saw the scene centre in every image (UTC, to the microsecond),
        nimages date-times in the order of `dates`; `radar_wavelength`, `range_pixel_spacing` (slant range) and
        `azimuth_pixel_spacing` (on the ground at the scene centre) in m; `lonlat_bbox` (degrees) and `merca_bbox` (web
        mercator, m) of the pixels of the window, [west, south, east, north]; `perpendicular_baseline`, that of every
        image relative to the reference image at the scene centre (m), nimages values in the order of `dates`; `window`,
        the part of the images to load, [first line, number of lines, first sample, number of samples], counted from 0
    lonlat_bbox : list of float, optional
        area to load, [west, south, east, north] in degrees: the window is the smallest one with all pixels in it.
        Default: the whole images
    """
    logger = logging.getLogger(__name__)
    if lonlat_bbox is not None:
        lonlat_bbox = _bbox(lonlat_bbox, 'lonlat_bbox')
    dates, grids, _, leds, ref = _stack(swath_dir)
    grid = grids[ref]
    logger.info(f'number of images: {len(dates)}, reference: {dates[ref]}, images of {grid["shape"][0]} lines and '
                f'{grid["shape"][1]} samples')
    posts = _posts(swath_dir)
    logger.info(f'{posts["n"]} posts of the DEM, {posts["dlon"]*3600:.3f} by {posts["dlat"]*3600:.3f} arc seconds')
    radius = grid['earth_radius']

    y0, ny, x0, nx = (_box_window(posts, radius, grid['shape'], lonlat_bbox) if lonlat_bbox is not None
                      else _window(None, grid['shape']))
    logger.info(f'window: lines {y0} to {y0+ny-1}, samples {x0} to {x0+nx-1}')
    low, high = np.full(2, np.inf), np.full(2, -np.inf)
    for lines in _line_blocks(y0, ny, nx):
        for i, v in enumerate(gmtsar_coordinates(posts, radius, lines, (x0, nx))[:2]):
            if not np.isnan(v).all():
                low[i], high[i] = min(low[i], np.nanmin(v)), max(high[i], np.nanmax(v))
    if not np.isfinite(low).all():
        raise ValueError(f'no pixel of the window has coordinates: the DEM of {posts["path"]} does not cover it')

    # scene centre: the pixel with coordinates nearest to the centre of the window on its centre line
    lon, lat, hgt = (v[0] for v in gmtsar_coordinates(posts, radius, (y0 + ny//2, 1), (x0, nx)))
    valid = np.flatnonzero(~np.isnan(lon))
    if len(valid) == 0:
        raise ValueError(f'no pixel of the centre line of the window (line {y0 + ny//2}) has coordinates')
    j = int(valid[np.argmin(abs(valid - nx//2))])
    point = float(lon[j]), float(lat[j]), float(hgt[j])
    logger.info(f'scene centre: line {ny//2}, sample {j} of the window, longitude {point[0]:.5f}, latitude {point[1]:.5f}, '
                f'height {point[2]:.1f} m')
    *orbits, first = _orbits(grids, leds)
    _write_metadata(meta_file, dates, ref, orbits, first, point, grid['wavelength'], grid['range_pixel_size'],
                    grid['azimuth_time_interval'], [float(low[0]), float(low[1]), float(high[0]), float(high[1])],
                    (y0, ny, x0, nx))
    logger.info('Done.')

def _geometry_task(posts, grid, orbit, y0, x0, outs, part):
    """compute the coordinates, look vector and range of a part of the window and write them"""
    lines, samples = ((o + s.start, s.stop - s.start) for o, s in zip((y0, x0), part))
    lon, lat, hgt = gmtsar_coordinates(posts, grid['earth_radius'], lines, samples)
    theta, phi = look_vector(lon, lat, hgt, *orbit)
    slant = np.broadcast_to(grid['starting_range'] + np.arange(samples[0], samples[0] + samples[1])*grid['range_pixel_size'],
                            lon.shape)
    for out, a in zip(outs, (lat, lon, hgt, theta, phi, slant)):
        Chunk(out, part).write(a if a is lat or a is lon else a.astype(np.float32))

@mc_logger
def load_gmtsar_geometry(swath_dir:str,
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
                         threads_per_worker=4,
                        ):
    """Coordinates, look vector and slant range of every pixel, from the radar coordinates of the DEM of GMTSAR.
    Pixels that the DEM does not cover are nan in all outputs but the slant range.

    Parameters
    ----------
    swath_dir : str
        input: directory of a subswath of Sentinel-1 of GMTSAR, such as F1, with the aligned images in `raw`
        (S1_*.PRM, .LED, .SLC) and `topo/master.PRM` and `topo/trans.dat`
    lat_zarr : str
        output: latitude (WGS84) in degrees, shape (nlines, width), float64
    lon_zarr : str
        output: longitude (WGS84) in degrees, shape (nlines, width), float64
    hgt_zarr : str
        output: height of the DEM of GMTSAR, meters above the WGS84 ellipsoid, shape (nlines, width), float32. A pixel
        that sees several points of the DEM (layover) has the coordinates of the highest one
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
        `window` of `load-gmtsar-metadata`. Default: the whole images
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of the outputs, also the data processing chunk size
    processes : default: False
        use processes for the workers instead of threads
    n_workers : default: 1
        number of workers
    threads_per_worker : default: 4
        tasks a worker runs at the same time, each with one chunk of pixels
    """
    logger = logging.getLogger(__name__)
    dates, grids, _, leds, ref = _stack(swath_dir)
    grid = grids[ref]
    y0, ny, x0, nx = _window(window, grid['shape'])
    logger.info(f'reference {dates[ref]}, images of {grid["shape"][0]} lines and {grid["shape"][1]} samples, window: lines '
                f'{y0} to {y0+ny-1}, samples {x0} to {x0+nx-1}')
    posts = _posts(swath_dir)
    orbit = [a[0] for a in _orbits([grid], [leds[ref]])[:3]]
    outs = [lat_zarr, lon_zarr, hgt_zarr, theta_zarr, phi_zarr, range_zarr]
    for path, dtype in zip(outs, (np.float64, np.float64, *[np.float32]*4)):
        logger.zarr_info(path, zarr.open(path, mode='w', shape=(ny, nx), dtype=dtype, chunks=tuple(chunks)))
    with Executor(n_workers=n_workers, threads_per_worker=threads_per_worker, processes=processes) as ex:
        shared = ex.put(posts)
        ex.map(_geometry_task, [(shared, grid, orbit, y0, x0, outs, part) for part in all_chunk_slices((ny, nx), chunks)],
               desc='chunks')
    logger.info('done.')

def _read_slc(width, y0, x0, file, lines, samples):
    return read_gmtsar_slc(file, width, (y0 + lines.start, lines.stop - lines.start),
                           (x0 + samples.start, samples.stop - samples.start))

@mc_logger
def load_gmtsar_rslc(swath_dir:str,
                     lat_zarr:str,
                     lon_zarr:str,
                     hgt_zarr:str,
                     rslc:str,
                     window:tuple[int,int,int,int]=None,
                     chunks:tuple[int,int]=(1000,1000),
                     cuda:bool=False,
                     processes=None,
                     n_workers=None,
                     threads_per_worker=None,
                    ):
    """Flattened rslc stack of the aligned images of GMTSAR: the phase of the flat earth and of the topography is removed.
    An image has at a pixel the phase of the difference of its slant range and that of the reference image, both from
    the orbits; it is removed, so the reference image keeps its values.

    Parameters
    ----------
    swath_dir : str
        input: directory of a subswath of Sentinel-1 of GMTSAR, such as F1, with the aligned images in `raw`
        (S1_*.PRM, .LED, .SLC) and `topo/master.PRM`, the parameters of the reference image
    lat_zarr : str
        input: latitude of the pixels of the window (WGS84), degrees, shape (nlines, width), float64
        (`load-gmtsar-geometry`)
    lon_zarr : str
        input: longitude of the pixels of the window (WGS84), degrees, shape (nlines, width), float64
        (`load-gmtsar-geometry`)
    hgt_zarr : str
        input: height of the pixels of the window above the WGS84 ellipsoid, meters, shape (nlines, width), float32
        (`load-gmtsar-geometry`)
    rslc : str
        output: flattened rslc stack, shape (nlines, width, nimages), complex64, chunks (`chunks`, 1), the images in date
        order; nan where an image has no data (at least 32 zeros in a row along a line, and the zeros at the ends of the
        lines; single zeros are dark pixels) or the latitude, longitude or height is nan
    window : tuple[int, int, int, int], optional
        part of the images to load, (first line, number of lines, first sample, number of samples), counted from 0: the
        `window` of `load-gmtsar-metadata`, that of `lat_zarr`. Default: the whole images
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of `rslc`, also the data processing chunk size
    cuda : bool, default: False
        if use cuda for processing, false by default
    processes : optional
        use processes (True) or threads (False) for the workers, only for cpu processing. Default: False
    n_workers : optional
        number of workers. Default: 1 for cpu, one per GPU for cuda
    threads_per_worker : optional
        tasks a worker runs at the same time, each with one chunk of pixels. Default: 4 for cpu, 1 for cuda
    """
    logger = logging.getLogger(__name__)
    dates, grids, files, leds, ref = _stack(swath_dir)
    shape = grids[ref]['shape']
    y0, ny, x0, nx = _window(window, shape)
    logger.info(f'images of {shape[0]} lines and {shape[1]} samples, reference {dates[ref]}, wavelength '
                f'{grids[ref]["wavelength"]} m:\n' + '\n'.join(f'{k:4d}  {date}  {file}' for k, (date, file) in
                                                               enumerate(zip(dates, files))))
    logger.info(f'window: lines {y0} to {y0+ny-1}, samples {x0} to {x0+nx-1}')
    _coordinates_shape(lat_zarr, lon_zarr, hgt_zarr, (ny, nx))
    orbits = list(zip(*_orbits(grids, leds)[:3]))
    _flatten_zarr(functools.partial(_read_slc, shape[1], y0, x0), files, orbits, ref, grids[ref]['wavelength'],
                  (lon_zarr, lat_zarr, hgt_zarr), rslc, (ny, nx), chunks, cuda, processes, n_workers, threads_per_worker)
    logger.info('done.')

@mc_logger
def load_gmtsar_bperp(swath_dir:str,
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
    swath_dir : str
        input: directory of a subswath of Sentinel-1 of GMTSAR, such as F1, with the aligned images in `raw`
        (S1_*.PRM, .LED, .SLC) and `topo/master.PRM`, the parameters of the reference image; the images are in date order,
        as in `load-gmtsar-rslc`
    lat_zarr : str
        input: latitude of the pixels (WGS84), degrees, shape (nlines, width), float64 (`load-gmtsar-geometry`)
    lon_zarr : str
        input: longitude of the pixels (WGS84), degrees, shape (nlines, width), float64 (`load-gmtsar-geometry`)
    hgt_zarr : str
        input: height of the pixels above the WGS84 ellipsoid, meters, shape (nlines, width), float32
        (`load-gmtsar-geometry`)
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
    dates, grids, _, leds, ref = _stack(swath_dir)
    *orbits, _ = _orbits(grids, leds)
    logger.info(f'number of images: {len(dates)}, reference: {dates[ref]}, state vectors per image: {orbits[0].shape[1]}')
    _bperp_zarr(orbits, ref, lat_zarr, lon_zarr, hgt_zarr, bperp_zarr, None, chunks, cuda, processes, n_workers,
                threads_per_worker)
    logger.info('done.')
