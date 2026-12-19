"""Read the products of the Sentinel-1 stack processor of ISCE2 (topsStack): metadata of the swaths, images"""

__all__ = ['read_isce2_swath', 'isce2_grid', 'isce2_image', 'isce2_image_shape', 'read_isce2_image']

import ast
import datetime
import re
import threading
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# properties of a burst -> type; the names are lower case in the files of ISCE2
_BURST = {'sensingstart': 'time', 'sensingstop': 'time', 'startingrange': float, 'rangepixelsize': float,
          'azimuthtimeinterval': float, 'radarwavelength': float, 'numberofsamples': int}


def _time(text):
    """UTC time of a text such as '2020-07-07 05:12:21.237297' (no fraction when it is 0), aware datetime"""
    return datetime.datetime.fromisoformat(text.strip()).replace(tzinfo=datetime.timezone.utc)

def _components(element, pattern):
    """the components right below `element` whose name matches `pattern`, in the order of the number at its end"""
    found = [(c.get('name', '').lower(), c) for c in element.iterfind('component')]
    found = [(name, c) for name, c in found if re.fullmatch(pattern, name)]
    return [c for name, c in sorted(found, key=lambda nc: int(re.search(r'\d*$', nc[0]).group() or 0))]

def _properties(element):
    """the properties right below `element`: name (lower case) -> text"""
    return {p.get('name', '').lower(): p.findtext('value', '') for p in element.iterfind('property')}

def read_isce2_swath(path:str)->dict:
    """Read the metadata of one swath of one date of topsStack.

    Parameters
    ----------
    path : str
        the file of a swath, 'reference/IW1.xml' or 'secondarys/YYYYMMDD/IW1.xml'

    Returns
    -------
    dict
        `bursts`: one dict per burst in time order, with `sensingstart` and `sensingstop` (time of the first and the
        last line, aware UTC datetime), `startingrange` (slant range of the first sample, m), `rangepixelsize` (m),
        `azimuthtimeinterval` (s), `radarwavelength` (m) and `numberofsamples`;
        `orbit`: dict of the state vectors of all bursts, aware UTC datetime -> (position (m), velocity (m/s)), each a
        list of 3 numbers in earth centred, earth fixed coordinates
    """
    root = ET.parse(path).getroot()
    bursts, orbit = [], {}
    try:
        instance, = _components(root, 'instance')
        group, = _components(instance, 'bursts')
        for burst in _components(group, r'burst\d+'):
            values = _properties(burst)
            bursts.append({k: _time(values[k]) if t == 'time' else t(values[k]) for k, t in _BURST.items()})
            for element in _components(burst, 'orbit'):
                vectors, = _components(element, 'state_vectors')
                for vector in _components(vectors, r'statevector\d+'):
                    v = _properties(vector)
                    orbit[_time(v['time'])] = (ast.literal_eval(v['position']), ast.literal_eval(v['velocity']))
    except (KeyError, ValueError) as e:
        raise ValueError(f'{path} is not the metadata of a swath of topsStack: {type(e).__name__} {e}') from None
    if not bursts or not orbit:
        raise ValueError(f'{path} has no {"bursts" if not bursts else "orbit state vectors"}')
    return {'bursts': bursts, 'orbit': orbit}

def isce2_grid(swaths:list)->dict:
    """The radar grid of the merged images of topsStack.

    Parameters
    ----------
    swaths : list of dict
        the swaths of the reference date (`read_isce2_swath`)

    Returns
    -------
    dict
        `shape`: (nlines, width) of the merged images; `start`: time of the first line (aware UTC datetime);
        `azimuth_time_interval` (s); `starting_range`: slant range of the first sample (m); `range_pixel_size` (m);
        `wavelength` (m)
    """
    # as mergeBursts.py of topsStack, which leaves out a swath with one burst
    swaths = [s['bursts'] for s in swaths if len(s['bursts']) > 1]
    if not swaths:
        raise ValueError('topsStack merges the swaths of at least two bursts, the reference has none')
    top = min(swaths, key=lambda b: b[0]['sensingstart'])[0]
    stop = max(b[-1]['sensingstop'] for b in swaths)
    left = min(swaths, key=lambda b: b[0]['startingrange'])[0]
    far = max(b[0]['startingrange'] + (b[0]['numberofsamples'] - 1)*b[0]['rangepixelsize'] for b in swaths)
    dt, dr = top['azimuthtimeinterval'], left['rangepixelsize']
    nlines = int(np.round((stop - top['sensingstart']).total_seconds()/dt + 1))
    width = int(np.round((far - left['startingrange'])/dr + 1))
    return {'shape': (nlines, width), 'start': top['sensingstart'], 'azimuth_time_interval': dt,
            'starting_range': left['startingrange'], 'range_pixel_size': dr, 'wavelength': top['radarwavelength']}

def _rasterio():
    try:
        import rasterio
    except ImportError:
        raise ImportError("reading ISCE2 images needs rasterio: pip install 'moraine[isce2]'") from None
    return rasterio

_OPEN = threading.Lock()         # catch_warnings changes the filters of all threads

def _open(path):
    rasterio = _rasterio()
    with _OPEN, warnings.catch_warnings():
        warnings.simplefilter('ignore', rasterio.errors.NotGeoreferencedWarning)     # images in radar coordinates
        return rasterio.open(path)

def isce2_image(path:str)->str:
    """The full resolution file of a merged image of topsStack.

    Parameters
    ----------
    path : str
        the image as topsStack names it, without '.full', e.g. 'merged/SLC/20200707/20200707.slc'

    Returns
    -------
    str
        the file to read: the image itself if it is on disk, otherwise the virtual image (.vrt) of the bursts
    """
    _rasterio()
    for name in (f'{path}.full', f'{path}.full.vrt', f'{path}', f'{path}.vrt'):      # no .full with 1 by 1 look
        if Path(name).is_file():
            try:
                _open(name).close()
            except _rasterio().errors.RasterioIOError:      # e.g. an image without its .hdr: the next one
                continue
            return name
    raise FileNotFoundError(f'no image {path}.full or {path}.full.vrt')

def isce2_image_shape(path:str)->tuple:
    """Size of an image file.

    Parameters
    ----------
    path : str
        image file (`isce2_image`)

    Returns
    -------
    tuple
        (number of bands, number of lines, number of samples per line)
    """
    with _open(path) as f:
        return f.count, f.height, f.width

def read_isce2_image(path:str, lines:tuple, samples:tuple, band:int=1)->np.ndarray:
    """Read a part of an image.

    Parameters
    ----------
    path : str
        image file (`isce2_image`)
    lines : tuple
        (first line, number of lines)
    samples : tuple
        (first sample, number of samples)
    band : int, default: 1
        band of the image, from 1

    Returns
    -------
    np.ndarray
        the values, shape (number of lines, number of samples), the dtype of the file (complex64 for SLC images); 0
        where no burst has data
    """
    rasterio = _rasterio()
    # GDAL keeps the blocks it read in a cache, by default up to 5 % of the memory of the machine; nothing is read twice
    with rasterio.Env(GDAL_CACHEMAX=64), _open(path) as f:
        return f.read(band, window=rasterio.windows.Window(samples[0], lines[0], samples[1], lines[1]))
