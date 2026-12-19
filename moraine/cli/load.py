"""Load the results of GAMMA"""


__all__ = ['load_gamma_flatten_rslc', 'load_gamma_lat_lon_hgt', 'load_gamma_look_vector', 'load_gamma_range',
           'load_gamma_metadata', 'load_gamma_bperp']

from pathlib import Path
import tempfile
import os
import logging
import math
import datetime
from decimal import Decimal
import zarr

import numpy as np
import numba
from ..api.utils_ import mjit
from scipy.constants import speed_of_light

from ..api.utils_.gamma_io import read_gamma_image, read_gamma_plist
from ..api.utils_.chunk import all_chunk_slices
from ..api.utils_.orbit import bperp as _bperp
from .logging import mc_logger
from .executor import Executor, Chunk
from .utils_ import ArgumentError, write_toml

def _read_gamma_par(par):
    """Keys and values of a GAMMA parameter file (image, DEM, ...).

    Parameters
    ----------
    par : str
        GAMMA parameter file, lines 'key: values [units]'

    Returns
    -------
    dict
        key (str, the text before the colon of a line) -> the words after the colon (list of str); of a key given
        more than once, its last line
    """
    values = {}
    with open(par) as f:
        for line in f:
            key, colon, value = line.partition(':')
            if colon:
                values[key.strip()] = value.split()
    return values

def _rdc_width_nlines(image_par):
    """width and number of lines of an image (GAMMA image par file)"""
    par = _read_gamma_par(image_par)
    return int(par['range_samples'][0]), int(par['azimuth_lines'][0])

def _geo_width_nlines(dem_par):
    """width and number of lines of a DEM (GAMMA DEM par file)"""
    par = _read_gamma_par(dem_par)
    return int(par['width'][0]), int(par['nlines'][0])

def _cor_pos_dem(dem_par):
    """latitude and longitude of the corner and the spacings in latitude and longitude of a DEM (GAMMA DEM par file),
    degrees"""
    par = _read_gamma_par(dem_par)
    return tuple(float(par[key][0]) for key in ('corner_lat', 'corner_lon', 'post_lat', 'post_lon'))

def _fetch_slc_par_date(rslc_dir,
                       ):
    """Parameters
    ----------
    rslc_dir
        str / Path

    Returns
    -------
    tuple
        the dates (str, the names of the rslc files without '.rslc'), the rslc files and their par files (Path), three
        lists sorted by file name
    """
    rslc_dir = Path(rslc_dir)
    rslcs = []
    rslc_pars = []
    dates = []
    for rslc in sorted(rslc_dir.glob('*.rslc')):
        rslc_par = rslc.parent / (rslc.name + '.par')
        if not rslc_par.exists():
            raise FileNotFoundError(f'{rslc_par} does not exist')
        date = rslc.stem

        rslcs.append(rslc)
        rslc_pars.append(rslc_par)
        dates.append(date)
    return dates, rslcs, rslc_pars

def _flatten_rslc_task(rslc, sim_orb, width, out, k):
    """read one gamma rslc and its simulated orbital phase, flatten it and write image `k` of the zarr `out`"""
    flat = _flatten_rslc(read_gamma_image(sim_orb, width, dtype='float'), read_gamma_image(rslc, width, dtype='fcomplex'))
    Chunk(out, (slice(0, flat.shape[0]), slice(0, flat.shape[1]), slice(k, k+1))).write(flat[:, :, None])


@mjit(nopython=True, parallel=True, nogil=True)
def _flatten_rslc(sim_orb,rslc):
    y = np.empty(rslc.shape, rslc.dtype)
    for i in numba.prange(len(rslc)):
        y[i] = np.exp(sim_orb[i]*1j)*rslc[i]
    return y

@mc_logger
def load_gamma_flatten_rslc(
    rslc_dir:str,
    reference:str,
    hgt:str,
    scratch_dir:str,
    rslc:str,
    chunks:tuple[int,int]=(1000,1000),
    gamma_threads:int=min(64, os.cpu_count() or 1),
    processes=False,
    n_workers=1,
    threads_per_worker=1,
):
    """Flattened rslc stack of GAMMA rslc images: their orbital and topographic phase is removed.
    `hgt` has the shape of one rslc image, i.e. it comes from a geocoding with 1 by 1 look.
    The flattened rslc of an image is nan where its rslc or its simulated orbital phase has an absolute value below
    1e-30 (GAMMA's no data).

    Parameters
    ----------
    rslc_dir : str
        input: GAMMA rslc directory with '????????.rslc' and '????????.rslc.par' files
    reference : str
        reference date, one of the dates of the images in `rslc_dir`, e.g. '20200202'
    hgt : str
        input: DEM height in radar coordinates (GAMMA float), same size as one rslc
    scratch_dir : str
        directory for the intermediate files of GAMMA, kept
    rslc : str
        output: flattened rslc stack, shape (nlines, width, nimages), complex64
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of `rslc`
    gamma_threads : int, default: min(64, number of CPU cores)
        number of threads of each GAMMA program run for an image (`phase_sim_orb`, set with OMP_NUM_THREADS)
    processes : default: False
        use processes for the workers instead of threads
    n_workers : default: 1
        number of workers
    threads_per_worker : default: 1
        tasks a worker runs at the same time
    """
    logger = logging.getLogger(__name__)
    rslc_path = rslc
    dates, rslcs, rslc_pars = _fetch_slc_par_date(rslc_dir)
    logger.info('rslc found:\n' + '\n'.join(f'{k:4d}  {date}  {rslc_}  {par}'
                                            for k, (date, rslc_, par) in enumerate(zip(dates, rslcs, rslc_pars))))

    if reference not in dates:
        raise ArgumentError(f'reference {reference} is not a date of {rslc_dir}')
    reference_idx = dates.index(reference)
    ref_rslc_par = rslc_pars[reference_idx]
    hgt = Path(hgt)

    n_image = len(rslcs)
    width,nlines = _rdc_width_nlines(ref_rslc_par)
    az_chunk_size, r_chunk_size = chunks
    logger.info(f'number of images: {n_image}.')
    logger.info(f'image number of lines: {nlines}.')
    logger.info(f'image width: {width}.')

    logger.info('run gamma command to generate required data for flattened rslcs:')

    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    sim_orbs = []
    for i,(date,rslc,rslc_par) in enumerate(zip(dates,rslcs,rslc_pars)):
        off_par = scratch_dir/(reference+'_'+date+'.off')
        create_offset_command = f'create_offset {str(ref_rslc_par)} {str(rslc_par)} {str(off_par)} 1 1 1 0 >> {str(scratch_dir/"gamma.log")}'
        logger.info('run command: ' + create_offset_command)
        os.system(create_offset_command)
        sim_orb = scratch_dir/(reference+'_'+date+'.sim_orb')
        # GAMMA uses 8 threads when OMP_NUM_THREADS is not set
        phase_sim_orb_command = f'OMP_NUM_THREADS={gamma_threads} phase_sim_orb {str(ref_rslc_par)} {str(rslc_par)} {str(off_par)} {str(hgt)} {str(sim_orb)} {str(ref_rslc_par)} - - 1 1 >> {str(scratch_dir/"gamma.log")}'
        if sim_orb.exists():
            logger.info(f'{sim_orb} exists. skip running {phase_sim_orb_command}')
        else:
            logger.info('run command: ' + phase_sim_orb_command)
            os.system(phase_sim_orb_command)
        sim_orbs.append(sim_orb)
    logger.info('gamma command finished.')
    logger.info('reading the gamma binary files, flattening the rslcs and saving them to zarr.')
    rslc_zarr = zarr.open(rslc_path, mode='w', shape=(nlines, width, n_image), dtype=np.complex64, chunks=(*chunks, 1))
    logger.zarr_info(rslc_path, rslc_zarr)
    # one task per image: the rslc and its simulated orbital phase in, the flattened rslc out
    tasks = [(rslc, str(sim_orb), width, rslc_path, k) for k, (rslc, sim_orb) in enumerate(zip(rslcs, sim_orbs))]
    with Executor(n_workers=n_workers, threads_per_worker=threads_per_worker, processes=processes) as ex:
        ex.map(_flatten_rslc_task, tasks, desc='images')
    logger.info('done.')

@mc_logger
def load_gamma_lat_lon_hgt(diff_par:str,
                           rslc_par:str,
                           dem_par:str,
                           hgt:str,
                           scratch_dir:str,
                           lat_zarr:str,
                           lon_zarr:str,
                           hgt_zarr:str,
                           chunks:tuple[int,int]=(1000,1000),
                          ):
    """Longitude, latitude and height of every pixel, from the geocoding of GAMMA.
    Values with an absolute value below 1e-30 (GAMMA's no data) are replaced with nan, so a latitude or longitude of
    exactly 0 is nan too.

    Parameters
    ----------
    diff_par : str
        input: geocoding diff_par, using the simulated image as reference
    rslc_par : str
        input: par file of the reference rslc
    dem_par : str
        input: DEM par file
    hgt : str
        input: DEM height in radar coordinates (GAMMA float)
    scratch_dir : str
        directory for the intermediate files of GAMMA, kept
    lat_zarr : str
        output: latitude (WGS84) in degrees, shape (nlines, width), float64
    lon_zarr : str
        output: longitude (WGS84) in degrees, shape (nlines, width), float64
    hgt_zarr : str
        output: height above the WGS84 ellipsoid in meters, shape (nlines, width), float32
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of the outputs
    """
    logger = logging.getLogger(__name__)
    _geo_width_nlines(dem_par)          # a wrong dem_par fails here, before the outputs are created
    rdc_width, rdc_nlines = _rdc_width_nlines(rslc_par)
    logger.info(f'image shape: ({rdc_nlines},{rdc_width})')

    lat_data = zarr.open(lat_zarr,mode='w',shape=(rdc_nlines,rdc_width),chunks = chunks, dtype=np.float64)
    lon_data = zarr.open(lon_zarr,mode='w',shape=(rdc_nlines,rdc_width),chunks = chunks, dtype=np.float64)
    hgt_data = zarr.open(hgt_zarr,mode='w',shape=(rdc_nlines,rdc_width),chunks = chunks, dtype=np.float32)

    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    logger.info('run gamma command to generate longitude, latitude and height:')

    plist = scratch_dir/'plist'
    command =f"mkgrid {str(plist)} {rdc_width} {rdc_nlines} 1 1 >> {str(scratch_dir/'gamma.log')}"
    if plist.exists():
        logger.info(f'{plist} exists. skip running {command}')
    else:
        # pt_i = np.arange(rdc_width,dtype=np.int32)
        # pt_j = np.arange(rdc_nlines,dtype=np.int32)
        # pt_ii,pt_jj = np.meshgrid(pt_i,pt_j)
        # pt_ij = np.stack((pt_ii,pt_jj),axis=-1)
        # write_gamma_plist(pt_ij,scratch_dir/'plist')
        logger.info('run command: ' + command)
        os.system(command)
        logger.info('gamma command finished.')

    phgt_wgs84 = scratch_dir/'phgt_wgs84'
    command = f"pt2geo {str(plist)} - {rslc_par} - {hgt} {dem_par} {diff_par} 1 1 - - {str(scratch_dir/'plat_lon')} {str(phgt_wgs84)} >> {str(scratch_dir/'gamma.log')}"
    if phgt_wgs84.exists():
        logger.info(f'{phgt_wgs84} exists. skip running {command}')
    else:
        logger.info('run command: ' + command)
        os.system(command)
        logger.info('gamma command finished.')
    logger.info('writing zarr file.')
    hgt_data[:] = read_gamma_image(str(phgt_wgs84),width=rdc_width,dtype='float')

    ptlonlat = read_gamma_plist(str(scratch_dir/'plat_lon'),dtype='double').reshape(rdc_nlines, rdc_width, 2)
    lon_data[:], lat_data[:] = ptlonlat[...,0], ptlonlat[...,1]
    logger.info('write done.')

@mc_logger
def load_gamma_look_vector(theta:str,
                           phi:str,
                           lt:str,
                           rslc_par:str,
                           dem_par:str,
                           scratch_dir:str,
                           theta_zarr:str,
                           phi_zarr:str,
                           chunks:tuple[int,int]=(1000,1000),
                          ):
    """Look vector (elevation and orientation angle) of every pixel in radar geometry, from that in map geometry.
    The two inputs are made by the GAMMA program `look_vector`.
    Angles with an absolute value below 1e-30 (GAMMA's no data) are replaced with nan.

    Parameters
    ----------
    theta : str
        input: elevation angle in map geometry (GAMMA lv_theta)
    phi : str
        input: orientation angle in map geometry (GAMMA lv_phi)
    lt : str
        input: lookup table (GAMMA lt_fine)
    rslc_par : str
        input: par file of the reference rslc
    dem_par : str
        input: DEM par file
    scratch_dir : str
        directory for the intermediate files of GAMMA, kept
    theta_zarr : str
        output: elevation angle of the look vector in radians, shape (nlines, width), float32
    phi_zarr : str
        output: orientation angle of the look vector in radians, shape (nlines, width), float32
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of the outputs
    """
    logger = logging.getLogger(__name__)
    geo_width = _geo_width_nlines(dem_par)[0]
    rdc_width, rdc_nlines = _rdc_width_nlines(rslc_par)
    logger.info(f'image shape: ({rdc_nlines},{rdc_width})')

    theta_data = zarr.open(theta_zarr,mode='w',shape=(rdc_nlines,rdc_width),chunks = chunks, dtype=np.float32)
    phi_data = zarr.open(phi_zarr,mode='w',shape=(rdc_nlines,rdc_width),chunks = chunks, dtype=np.float32)

    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    theta_rdc = scratch_dir/'theta_rdc'
    command = f'geocode {lt} {theta} {geo_width} {str(theta_rdc)} {rdc_width} {rdc_nlines} >> {scratch_dir/"gamma.log"}'
    if theta_rdc.exists():
        logger.info(f'{theta_rdc} exists. skip running {command}')
    else:
        logger.info('run gamma command to generate elevation angle in range doppler coordinate:')
        logger.info('run command: ' + command)
        os.system(command)
        logger.info('gamma command finished.')
    logger.info('writing data.')
    theta_data[:] = read_gamma_image(theta_rdc,rdc_width,dtype='float')

    phi_rdc = scratch_dir/'phi_rdc'
    command = f'geocode {lt} {phi} {geo_width} {str(phi_rdc)} {rdc_width} {rdc_nlines} >> {scratch_dir/"gamma.log"}'
    if phi_rdc.exists():
        logger.info(f'{phi_rdc} exists. skip running {command}')
    else:
        logger.info('run gamma command to generate orientation angle in range doppler coordinate:')
        logger.info('run command: ' + command)
        os.system(command)
        logger.info('gamma command finished.')
    logger.info('writing data.')
    phi_data[:] = read_gamma_image(phi_rdc,rdc_width,dtype='float')
    logger.info('Done.')

@mc_logger
def load_gamma_range(rslc_par:str,
                     range_zarr:str,
                     chunks:tuple[int,int]=(1000,1000),
                    ):
    """Slant range of every pixel.

    Parameters
    ----------
    rslc_par : str
        input: par file of one rslc
    range_zarr : str
        output: slant range in meters, shape (nlines, width), float32
    chunks : tuple[int, int], default: (1000, 1000)
        (azimuth, range) chunk size of `range_zarr`
    """
    logger = logging.getLogger(__name__)
    rdc_width, rdc_nlines = _rdc_width_nlines(rslc_par)
    logger.info(f'image shape: ({rdc_nlines},{rdc_width})')
    par = _read_gamma_par(rslc_par)
    rho0, d_rho = float(par['near_range_slc'][0]), float(par['range_pixel_spacing'][0])

    logger.info('Calculating slant range distance.')
    rho1d = np.arange(rdc_width)*d_rho+rho0
    rho2d = np.tile(rho1d,(rdc_nlines,1))
    range_data = zarr.open(range_zarr,mode='w',shape=(rdc_nlines,rdc_width),chunks = chunks, dtype=np.float32)
    logger.info('writing data.')
    range_data[:] = rho2d
    logger.info('Done.')

def _read_gamma_center_time(par):
    """UTC time of the centre line of a GAMMA SLC par file, aware datetime to the microsecond"""
    values = _read_gamma_par(par)
    if 'date' not in values or 'center_time' not in values:
        raise ValueError(f'{par}: no date or center_time')
    # date: year month day; Sentinel-1 adds the start time of the original product
    day = datetime.datetime(*(int(v) for v in values['date'][:3]), tzinfo=datetime.timezone.utc)
    center = Decimal(values['center_time'][0])   # s of that day, read exactly (no float rounding)
    return day + datetime.timedelta(microseconds=round(center*1000000))

def _merca_bbox(lonlat_bbox):
    """[west, south, east, north] in web mercator (m) of a box in degrees"""
    x0, y0, xm, ym = lonlat_bbox
    web_x0, web_xm = (lon*20037508.34/180 for lon in (x0, xm))
    web_y0, web_ym = (math.log(math.tan((90+lat)*math.pi/360))/(math.pi/180)*20037508.34/180 for lat in (y0, ym))
    return [web_x0, web_y0, web_xm, web_ym]

@mc_logger
def load_gamma_metadata(rslc_dir:str,
                        dem_par:str,
                        reference:str,
                        meta_file:str,
                        ):
    """Metadata of the stack (dates, wavelength, pixel spacings, extent) as a toml file.

    Parameters
    ----------
    rslc_dir : str
        input: GAMMA rslc directory with '????????.rslc' and '????????.rslc.par' files
    dem_par : str
        input: DEM par file
    reference : str
        reference date, one of the dates of the images in `rslc_dir`, e.g. '20200202'
    meta_file : str
        output: toml file with `dates`, the date of every image (YYYYMMDD, from the file names), nimages strings in
        date order; `times`, the time of the centre line of every image (UTC, to the microsecond), nimages date-times
        in the order of `dates`; `radar_wavelength`, `range_pixel_spacing` and `azimuth_pixel_spacing` (m) of the
        reference image; `lonlat_bbox` (degrees) and `merca_bbox` (web mercator, m) of the DEM, [west, south, east,
        north]; `perpendicular_baseline`, that of every image relative to the reference image at the scene centre
        (m), nimages values in the order of `dates`
    """
    meta = dict()
    rslc_dir = Path(rslc_dir)
    logger = logging.getLogger(__name__)
    par_files = sorted(rslc_dir.glob('*.rslc.par'))
    dates = [par_file.name[:8] for par_file in par_files]
    if reference not in dates:
        raise ArgumentError(f'reference {reference} is not a date of {rslc_dir}')
    times = [_read_gamma_center_time(par_file) for par_file in par_files]
    meta['dates'] = dates
    meta['times'] = times

    logger.info('fetching slc related metadata.')
    par = _read_gamma_par(rslc_dir/(reference+'.rslc.par'))
    meta['radar_wavelength'] = speed_of_light/float(par['radar_frequency'][0])
    meta['range_pixel_spacing'] = float(par['range_pixel_spacing'][0])
    meta['azimuth_pixel_spacing'] = float(par['azimuth_pixel_spacing'][0])

    logger.info('fetching dem related metadata')
    geo_width, geo_nlines = _geo_width_nlines(dem_par)
    cor_lat, cor_lon, pos_lat, pos_lon = _cor_pos_dem(dem_par)
    x0, xm = cor_lon, cor_lon+(geo_width-1)*pos_lon
    y0, ym = cor_lat+(geo_nlines-1)*pos_lat, cor_lat
    lonlat_bbox = [x0, y0, xm, ym]
    meta['lonlat_bbox'] = lonlat_bbox
    meta['merca_bbox'] = _merca_bbox(lonlat_bbox)

    with tempfile.TemporaryDirectory() as temp_dir:        
        temp_dir = Path(temp_dir)
        slc_tab = temp_dir/'slc_tab'
        bperp = temp_dir/'bperp'
        itab = temp_dir/'itab'

        tab_content = ''
        for date in dates:
            tab_content += str(rslc_dir/(date+'.rslc'))
            tab_content += '      '
            tab_content += str(rslc_dir/(date+'.rslc.par'))
            tab_content += '\n'
        slc_tab.write_text(tab_content)

        logger.info('Run gamma command to calculate baseline:')
        command = f"base_calc {str(slc_tab)} {str(rslc_dir/(reference+'.rslc.par'))} {str(bperp)} {str(itab)} - > {temp_dir/'log'}"
        logger.info('run command: ' + command)
        os.system(command)
        logger.info('gamma command finished.')
        base = np.loadtxt(bperp, usecols=3, ndmin=1).astype(np.float32)   # column 4: B_perp (m)

    meta['perpendicular_baseline'] = base

    Path(meta_file).parent.mkdir(parents=True, exist_ok=True)
    a = write_toml(meta_file, meta)
    logger.info('All meta data: \n'+a)
    logger.info('writing data in toml file.')
    logger.info('Done.')

def _read_gamma_orbit(par):
    """times (s of the day), positions (m) and velocities (m/s) of the orbit state vectors of a GAMMA par file, shapes
    (n,), (n, 3), (n, 3)"""
    values = _read_gamma_par(par)
    pos, vel = {}, {}
    for key, value in values.items():
        if key.startswith('state_vector_position_'):
            pos[int(key.rsplit('_', 1)[1])] = [float(v) for v in value[:3]]
        elif key.startswith('state_vector_velocity_'):
            vel[int(key.rsplit('_', 1)[1])] = [float(v) for v in value[:3]]
    keys = ('number_of_state_vectors', 'time_of_first_state_vector', 'state_vector_interval')
    if any(key not in values for key in keys):
        raise ValueError(f'{par}: incomplete orbit state vectors')
    n, t0, dt = int(values[keys[0]][0]), float(values[keys[1]][0]), float(values[keys[2]][0])
    if sorted(pos) != list(range(1, n+1)) or sorted(vel) != list(range(1, n+1)):
        raise ValueError(f'{par}: incomplete orbit state vectors')
    return (t0 + dt*np.arange(n), np.array([pos[k] for k in range(1, n+1)]),
            np.array([vel[k] for k in range(1, n+1)]))

def _bperp_zarr(orbits, ref, lat_zarr, lon_zarr, hgt_zarr, bperp_zarr, shape, chunks, cuda, processes, n_workers,
                threads_per_worker):
    """write the perpendicular baseline of every image at every pixel to `bperp_zarr`; `orbits`: (orbit_time, orbit_pos,
    orbit_vel) of `moraine.api.utils_.orbit.bperp`; `shape`: (nlines, width) of the images, None: that of `lat_zarr`"""
    logger = logging.getLogger(__name__)
    orbit_time, orbit_pos, orbit_vel = orbits
    nimages = len(orbit_time)
    lat = zarr.open(lat_zarr, mode='r')
    nlines, width = shape if shape is not None else lat.shape
    for name, path in (('lat_zarr', lat_zarr), ('lon_zarr', lon_zarr), ('hgt_zarr', hgt_zarr)):
        found = zarr.open(path, mode='r').shape
        if found != (nlines, width):
            raise ArgumentError(f'{name} {path} has the shape {found}, {"the images" if shape is not None else "lat_zarr"} '
                                f'({nlines}, {width})')
    if chunks is None: chunks = lat.chunks
    chunks = tuple(chunks)
    out = zarr.open(bperp_zarr, mode='w', shape=(nlines, width, nimages), dtype=np.float32, chunks=(*chunks, 1))
    logger.zarr_info(bperp_zarr, out)
    # one task per (azimuth, range) chunk: the coordinates of its pixels in, their perpendicular baselines out
    tasks = [([Chunk(lon_zarr, sl), Chunk(lat_zarr, sl), Chunk(hgt_zarr, sl)],
              [Chunk(bperp_zarr, (*sl, slice(0, nimages)))]) for sl in all_chunk_slices((nlines, width), chunks)]
    logger.info(f'perpendicular baseline of {len(tasks)} chunks of {chunks}')
    with Executor(cuda=cuda, n_workers=n_workers, threads_per_worker=threads_per_worker, processes=processes) as ex:
        ex.map_chunks(_bperp, tasks, desc='perpendicular baseline', orbit_time=orbit_time, orbit_pos=orbit_pos,
                      orbit_vel=orbit_vel, ref=ref)
    c = (nlines//2, width//2)
    centre = out[c[0], c[1]]
    logger.info(f'perpendicular baseline at the scene centre {c} (m): ' + ', '.join(f'{b:.2f}' for b in centre))

@mc_logger
def load_gamma_bperp(rslc_dir:str,
                     reference:str,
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
    rslc_dir : str
        input: GAMMA rslc directory with '????????.rslc' and '????????.rslc.par' files; the images are in date order,
        as in `load-gamma-flatten-rslc`
    reference : str
        reference date of the co-registration, e.g. '20200707'; its perpendicular baseline is 0
    lat_zarr : str
        input: latitude of the pixels (WGS84), degrees, shape (nlines, width), float64 (`load-gamma-lat-lon-hgt`)
    lon_zarr : str
        input: longitude of the pixels (WGS84), degrees, shape (nlines, width), float64 (`load-gamma-lat-lon-hgt`)
    hgt_zarr : str
        input: height of the pixels above the WGS84 ellipsoid, meters, shape (nlines, width), float32
        (`load-gamma-lat-lon-hgt`)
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
    dates, _, pars = _fetch_slc_par_date(rslc_dir)
    if reference not in dates:
        raise ArgumentError(f'reference {reference} is not a date of {rslc_dir}')
    ref = dates.index(reference)
    orbits = [_read_gamma_orbit(par) for par in pars]
    n_sv = {date: len(t) for date, (t, _, _) in zip(dates, orbits)}
    if len(set(n_sv.values())) != 1:
        raise ValueError(f'the images have different numbers of orbit state vectors: {n_sv}')
    orbit_time, orbit_pos, orbit_vel = (np.stack(a) for a in zip(*orbits))
    nimages = len(dates)
    logger.info(f'number of images: {nimages}, reference: {reference}, state vectors per image: {orbit_time.shape[1]}')

    width, nlines = _rdc_width_nlines(pars[ref])
    _bperp_zarr((orbit_time, orbit_pos, orbit_vel), ref, lat_zarr, lon_zarr, hgt_zarr, bperp_zarr, (nlines, width),
                chunks, cuda, processes, n_workers, threads_per_worker)
    logger.info('done.')
