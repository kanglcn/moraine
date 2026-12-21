"""Loading of the stacks of GMTSAR, on small synthetic subswaths whose every output is known from their orbits"""
import datetime
import functools
import logging
import math
import shutil
import tomllib

import numpy as np
import pytest
import zarr

import moraine.cli as mc
from moraine.api.utils_ import gmtsar_io
from moraine.api.utils_.errors import ArgumentError
from moraine.cli import load_gmtsar
from moraine.command import main
from conftest import REPO, json_out

DATES = ['20191231', '20200112', '20200124']
REF = 1
A, F = 6378137.0, 1/298.257223563
E2 = F*(2 - F)
V = 7000.0                          # m/s, along z
PRF, R0, FS = 486.486310, 800e3, 64345238.125714
DT, DR = 1/PRF, 299792458/2/FS
RE, LAM = 6371259.418177, 0.0554658
DAY0 = datetime.datetime(2020, 1, 12, 5, 12, 21, 237297, tzinfo=datetime.timezone.utc)      # line 0 of the reference
# the satellites: x (m), y (m), seconds of the day after the reference, state vectors
ORBITS = [(A + 700e3 + 40, 150.0, -1.25, 100), (A + 700e3, 0.0, 0.0, 101), (A + 700e3 - 25, -80.0, 2.5, 99)]
NL, W = 100, 400
STEP = 1/3600


class Place:
    """where the images of a subswath are: the first line and sample on the grid of DAY0 and R0, the size, the radius of
    the sphere of its heights, the seed of its scatterers: two subswaths see different ones"""
    def __init__(self, y=0, x=0, nl=NL, w=W, re=RE, seed=0):
        self.y, self.x, self.nl, self.w, self.re, self.seed = y, x, nl, w, re, seed
        self.sel = np.s_[y:y+nl, x:x+w]


ONE = Place()
# the second subswath starts first; they overlap by 150 and 130 samples and meet at 325 and 585
PLACES = {'F1': Place(15, 0, 100, 400, RE + 38, 1), 'F2': Place(0, 250, 104, 400, RE, 2), 'F3': Place(8, 520, 112, 380, RE + 20, 3)}
JOINT = Place(0, 0, 120, 900)
SEAMS = [0, 325, 585, 900]


def _ecef(lon, lat, h):
    lon, lat = np.radians(lon), np.radians(lat)
    n = A/np.sqrt(1 - E2*np.sin(lat)**2)
    return np.stack([(n + h)*np.cos(lat)*np.cos(lon), (n + h)*np.cos(lat)*np.sin(lon), (n*(1 - E2) + h)*np.sin(lat)], -1)


def _radar(lon, lat, h, k=REF):
    """sample and line at which satellite k, on a straight line along z, sees points"""
    x, y = ORBITS[k][:2]
    p = _ecef(lon, lat, h)
    return (np.hypot(p[..., 0] - x, p[..., 1] - y) - R0)/DR, p[..., 2]/V/DT


def _height(lon, lat):
    return 200 + 2e4*(lon - LON0) + 1e4*lat


LON0 = 3.3061                       # seen at sample 0 of line 0; the image is 59 x 47 posts


def _posts(height=_height, lon0=LON0 - 12*STEP, lat0=62*STEP, shape=(80, 240), keep=None, place=ONE):
    """trans.dat of a DEM, row by row from the north, only the posts within 20 samples or lines of the image; the first
    sample of a line has the range 1"""
    lon, lat = np.meshgrid(lon0 + np.arange(shape[1])*STEP, lat0 - np.arange(shape[0])*STEP)
    lon, lat = np.round(lon, 6), np.round(lat, 6)           # GMTSAR passes them as text
    h = height(lon, lat)
    rg, az = _radar(lon, lat, h)
    rg, az = rg - place.x, az - place.y
    t = np.stack([rg + 1, az, np.linalg.norm(_ecef(lon, lat, h), axis=-1) - place.re, lon, lat], -1)
    inside = (rg > -20) & (rg < place.w + 20) & (az > -20) & (az < place.nl + 20)
    return t[inside if keep is None else inside & keep]


def _clock(which, t):
    """with the year it has fewer decimals, as in GMTSAR: here 0.4 lines, too coarse to place an image"""
    start = datetime.datetime(t.year, 1, 1, tzinfo=datetime.timezone.utc)
    day = (t - start)/datetime.timedelta(days=1)
    return {f'SC_clock_{which}': f'{t.year}{day:012.8f}', f'clock_{which}': f'{day:.12f}'}


def _prm(k, name, place=ONE, **change):
    start = DAY0 + datetime.timedelta(days=12*(k - REF), seconds=ORBITS[k][2] + place.y*DT)
    values = {'SC_identity': 10, 'num_lines': place.nl, 'num_rng_bins': place.w, 'rng_samp_rate': FS, 'PRF': PRF,
              'near_range': R0 + (place.x - 1)*DR, **_clock('start', start),
              **_clock('stop', start + datetime.timedelta(seconds=place.nl*DT)),
              'radar_wavelength': LAM, 'earth_radius': 0, 'rshift': 0, 'SLC_file': f'{name}.SLC'} | change
    # a value that is updated is added at the end
    return ''.join(f'{a}\t\t= {b} \n' for a, b in values.items()) + f'rshift =  25 \nearth_radius            = {place.re}\n'


def _led(k):
    x, y, shift, n = ORBITS[k]
    start = DAY0 + datetime.timedelta(days=12*(k - REF), seconds=shift)
    midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
    first = math.floor((start - midnight).total_seconds()/10)*10 - 10*(n//2)
    day = (midnight - datetime.datetime(start.year, 1, 1, tzinfo=datetime.timezone.utc)).days
    text = f'{n} {start.year} {day} {first}.000000 10.000 \n'
    for s in first + 10*np.arange(n):
        z = V*((midnight - start).total_seconds() + float(s))
        text += f'{start.year} {day} {s}.000000 {x:.6f} {y:.6f} {z:.6f} {0:.8f} {0:.8f} {V:.8f} \n'
    return text


@functools.cache
def _ground(place=ONE):
    """longitude, latitude and height of the pixels: the points of the DEM that the reference sees there, by Newton
    iterations"""
    az, rg = np.mgrid[place.sel].astype(float)
    lon, lat = np.full(az.shape, LON0 + 0.008), np.zeros(az.shape)
    for _ in range(12):
        r, a = _radar(lon, lat, _height(lon, lat))
        d = 1e-6
        rx, ax = ((v - u)/d for u, v in zip((r, a), _radar(lon + d, lat, _height(lon + d, lat))))
        ry, ay = ((v - u)/d for u, v in zip((r, a), _radar(lon, lat + d, _height(lon, lat + d))))
        det = rx*ay - ry*ax
        lon, lat = lon - ((r - rg)*ay - (a - az)*ry)/det, lat - ((a - az)*rx - (r - rg)*ax)/det
    return lon, lat, _height(lon, lat)


def _slcs(place=ONE):
    """a scatterer per pixel: every image has the phase of its own range; zeros of no data and single zeros"""
    rng = np.random.default_rng(place.seed)
    s = 3000*rng.uniform(0.5, 1, (place.nl, place.w))*np.exp(2j*np.pi*rng.uniform(size=(place.nl, place.w)))
    lon, lat, h = _ground(place)
    out = []
    for k in range(3):
        rho = _radar(lon, lat, h, k)[0]*DR + R0
        slc = np.round(s*np.exp(-4j*np.pi/LAM*rho))
        slc[20, 90:121] = 0             # 31 zeros: dark pixels
        slc[21, 90:122] = 0             # 32 zeros: no data, also where they are in two chunks
        slc[30:40, :7] = 0              # the ends of the lines: no data
        slc[30:40, -3:] = 0
        slc[50:60, 200+k] = 0
        out.append(slc)
    return np.stack(out, -1)


def _no_data(place=ONE):
    nan = np.zeros((place.nl, place.w), bool)
    nan[21, 90:122] = nan[30:40, :7] = nan[30:40, -3:] = True
    return nan


def _write_slc(path, slc):
    np.stack([slc.real, slc.imag], -1).astype('<i2').tofile(path)


def _write_swath(swath, posts=None, form='ALL', place=ONE):
    (swath/'raw').mkdir(parents=True)
    (swath/'topo').mkdir()
    slc = _slcs(place)
    names = [f'S1_{date}_{form if form == "ALL" else f"05122{k}"}_{swath.name}' for k, date in enumerate(DATES)]
    for k, name in enumerate(names):
        (swath/'raw'/f'{name}.PRM').write_text(_prm(k, name, place))
        (swath/'raw'/f'{name}.LED').write_text(_led(k))
        # the image of the reference has 4 lines more than its parameters say
        _write_slc(swath/'raw'/f'{name}.SLC', np.concatenate([slc[..., k], slc[:4, :, k]]) if k == REF else slc[..., k])
    # what the alignment leaves behind: the parameters of the joined parts, a smaller image of another subswath
    (swath/'raw'/f'S1_20191231_051219_{swath.name}.PRM').write_text(_prm(0, names[0], place, num_lines=7))
    (swath/'raw'/f'S1_20191231_051219_{swath.name}.SLC').write_text('')
    (swath/'raw'/f'S1_20191231_ALL_{swath.name}.PRM0').write_text('')
    (swath/'topo'/'master.PRM').write_text(_prm(REF, names[REF], place))
    (_posts(place=place) if posts is None else posts).astype('<f8').tofile(swath/'topo'/'trans.dat')
    return swath


@pytest.fixture(scope='module')
def swath(tmp_path_factory):
    return _write_swath(tmp_path_factory.mktemp('gmtsar')/'F2')


def _write_swaths(path):
    return {name: str(_write_swath(path/name, place=place)) for name, place in PLACES.items()}


@pytest.fixture(scope='module')
def swaths(tmp_path_factory):
    return _write_swaths(tmp_path_factory.mktemp('gmtsar3'))


NAMES = ['lat', 'lon', 'hgt', 'theta', 'phi', 'range']


def _load_geometry(swath, out, **kwargs):
    paths = [str(out/f'{n}.zarr') for n in NAMES]
    mc.load_gmtsar_geometry(swath if isinstance(swath, list) else str(swath), *paths, **kwargs)
    return dict(zip(NAMES, paths))


def _read(path):
    return zarr.open(str(path), mode='r')[:]


def _orbit(k):
    """state vectors around the image, time from the first line"""
    t = np.arange(13)*10.0 - 60
    return t, np.stack([np.full(13, ORBITS[k][0]), np.full(13, ORBITS[k][1]), V*t], -1), np.tile([0.0, 0.0, V], (13, 1))


def test_metadata(swath, tmp_path):
    from moraine.api.utils_.orbit import bperp
    path = tmp_path/'raw'/'meta.toml'
    mc.load_gmtsar_metadata(str(swath), str(path))
    meta = tomllib.loads(path.read_text())
    assert meta['dates'] == DATES and meta['window'] == [0, NL, 0, W]
    # the scene centre is seen at its line in the reference; the other satellites fly parallel to it
    for k, t in enumerate(meta['times']):
        expected = DAY0 + datetime.timedelta(days=12*(k - REF), seconds=ORBITS[k][2] + (NL//2)*DT)
        assert abs((t - expected).total_seconds()) < 2e-6
    assert meta['radar_wavelength'] == LAM and meta['range_pixel_spacing'] == pytest.approx(DR, rel=1e-12)
    # near the equator a point at a constant range and height moves along z as the satellite does
    assert meta['azimuth_pixel_spacing'] == pytest.approx(V*DT, rel=1e-5)
    lon, lat, h = _ground()
    np.testing.assert_allclose(meta['lonlat_bbox'], [lon.min(), lat.min(), lon.max(), lat.max()], rtol=0, atol=1e-7)
    web = [A*math.radians(meta['lonlat_bbox'][0]), A*math.asinh(math.tan(math.radians(meta['lonlat_bbox'][3])))]
    np.testing.assert_allclose(np.array(meta['merca_bbox'])[[0, 3]], web, rtol=1e-8, atol=1e-3)
    c = NL//2, W//2
    expected = bperp(lon[c], lat[c], h[c], *(np.stack(a) for a in zip(*(_orbit(k) for k in range(3)))), ref=REF)
    np.testing.assert_allclose(meta['perpendicular_baseline'], expected, rtol=0, atol=1e-3)
    assert meta['perpendicular_baseline'][REF] == 0 and abs(expected[0]) > 50


def test_metadata_window(swath, tmp_path):
    """the window is the smallest one with all pixels in the box, also for a box smaller than a cell of the DEM"""
    paths = _load_geometry(swath, tmp_path)
    lon, lat = _read(paths['lon']), _read(paths['lat'])
    for (i0, j0), (i1, j1) in (((40, 100), (70, 250)), ((50, 200), (51, 203))):
        box = [lon[i0, j0] - 1e-9, lat[i0, j0], lon[i1, j1] + 1e-9, lat[i1, j1] + 1e-9]
        mc.load_gmtsar_metadata(str(swath), str(tmp_path/'meta.toml'), lonlat_bbox=box)
        meta = tomllib.loads((tmp_path/'meta.toml').read_text())
        i, j = np.nonzero((lon >= box[0]) & (lon <= box[2]) & (lat >= box[1]) & (lat <= box[3]))
        assert meta['window'] == [i.min(), np.ptp(i) + 1, j.min(), np.ptp(j) + 1]
        y0, ny, x0, nx = meta['window']
        sel = np.s_[y0:y0+ny, x0:x0+nx]
        np.testing.assert_allclose(meta['lonlat_bbox'], [lon[sel].min(), lat[sel].min(), lon[sel].max(), lat[sel].max()],
                                   rtol=0, atol=1e-12)
    for box in ([100, 0, 101, 1], [LON0 - 2.1*STEP, 0.001, LON0 - 0.9*STEP, 0.002]):      # the second: posts, no pixel
        with pytest.raises(ArgumentError, match='no pixel of the images is in the lonlat_bbox'):
            mc.load_gmtsar_metadata(str(swath), str(tmp_path/'m.toml'), lonlat_bbox=box)
    with pytest.raises(ArgumentError, match='lonlat_bbox must be'):
        mc.load_gmtsar_metadata(str(swath), str(tmp_path/'m.toml'), lonlat_bbox=[1, 0, 0, 1])
    assert not (tmp_path/'m.toml').exists()


@pytest.mark.parametrize('window', [None, (12, 70, 35, 301)])
def test_geometry(swath, tmp_path, window):
    paths = _load_geometry(swath, tmp_path, window=window, chunks=(32, 64))
    y0, ny, x0, nx = window or (0, NL, 0, W)
    out = {n: _read(p) for n, p in paths.items()}
    for name, a in out.items():
        assert a.shape == (ny, nx) and a.dtype == (np.float64 if name in ('lat', 'lon') else np.float32)
        assert zarr.open(paths[name], mode='r').chunks == (32, 64)
    sel = np.s_[y0:y0+ny, x0:x0+nx]
    lon, lat, h = (a[sel] for a in _ground())
    # within 1 cm of the ground; the DEM of the test is a plane in longitude and latitude
    np.testing.assert_allclose(out['lon'], lon, rtol=0, atol=1e-7)
    np.testing.assert_allclose(out['lat'], lat, rtol=0, atol=1e-7)
    np.testing.assert_allclose(out['hgt'], h, rtol=0, atol=0.01)
    p = _ecef(lon, lat, h)
    los = np.stack([ORBITS[REF][0] - p[..., 0], ORBITS[REF][1] - p[..., 1], 0*lon], -1)
    los /= np.linalg.norm(los, axis=-1, keepdims=True)
    lo, la = np.radians(lon), np.radians(lat)
    e, n, u = ((los*np.stack(np.broadcast_arrays(*a), -1)).sum(-1) for a in (
        (-np.sin(lo), np.cos(lo), 0*lo), (-np.sin(la)*np.cos(lo), -np.sin(la)*np.sin(lo), np.cos(la)),
        (np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la))))
    np.testing.assert_allclose(out['theta'], np.arcsin(u), rtol=0, atol=1e-6)
    d = out['phi'] - np.arctan2(n, e)                       # the satellite is in the west: -pi or pi
    assert abs((d + math.pi) % (2*math.pi) - math.pi).max() < 1e-6 and abs(abs(out['phi']) - math.pi).max() < 0.01
    np.testing.assert_allclose(out['range'], np.tile(R0 + DR*np.arange(x0, x0+nx), (ny, 1)), rtol=0, atol=0.04)


@pytest.mark.parametrize('window', [None, (12, 70, 35, 301)])
def test_rslc(swath, tmp_path, gpu, window):
    """the images have the phase of the reference after the flattening"""
    paths = _load_geometry(swath, tmp_path, window=window)
    mc.load_gmtsar_rslc(str(swath), paths['lat'], paths['lon'], paths['hgt'], str(tmp_path/'rslc.zarr'), window=window,
                        chunks=(32, 50), cuda=gpu)
    z = zarr.open(str(tmp_path/'rslc.zarr'), mode='r')
    assert z.chunks == (32, 50, 1) and z.dtype == np.complex64
    y0, ny, x0, nx = window or (0, NL, 0, W)
    sel = np.s_[y0:y0+ny, x0:x0+nx]
    out, slc, nan = z[:], _slcs()[sel], _no_data()[sel]
    for k in range(3):
        np.testing.assert_array_equal(np.isnan(out[..., k]), nan)
    np.testing.assert_array_equal(out[..., REF][~nan], slc[..., REF][~nan])
    assert (out[~nan] == 0).sum() == (slc[~nan] == 0).sum() > 100           # dark pixels keep their 0
    lit = ~nan & (slc != 0).all(-1)
    for k in (0, 2):
        assert abs(np.angle(slc[lit, k]*slc[lit, REF].conj())).std() > 0.5
        # the integers of the images are 1e-3 rad, 1 cm of height less than 1e-3 rad
        assert abs(np.angle(out[lit, k]*out[lit, REF].conj())).max() < 3e-3


def test_bperp(swath, tmp_path, gpu):
    from moraine.api.utils_.orbit import bperp
    paths = _load_geometry(swath, tmp_path, chunks=(32, 64))
    mc.load_gmtsar_bperp(str(swath), paths['lat'], paths['lon'], paths['hgt'], str(tmp_path/'bperp.zarr'), cuda=gpu)
    out = zarr.open(str(tmp_path/'bperp.zarr'), mode='r')
    assert out.shape == (NL, W, 3) and out.chunks == (32, 64, 1) and out.dtype == np.float32
    expected = bperp(*_ground(), *(np.stack(a) for a in zip(*(_orbit(k) for k in range(3)))), ref=REF)
    np.testing.assert_allclose(out[:], expected, rtol=0, atol=1e-3)


def _joined(values, shape=(), dtype=float, fill=np.nan):
    """the arrays of the three subswaths on the joint grid, each between its seams; nan where none is"""
    out = np.full((JOINT.nl, JOINT.w, *shape), fill, dtype)
    for place, a, b, v in zip(PLACES.values(), SEAMS, SEAMS[1:], values):
        out[place.y:place.y+place.nl, a:b] = v[:, a-place.x:b-place.x]
    return out


JOINT_WINDOW = 3, 100, 290, 60          # the first seam, not the third subswath


@pytest.mark.parametrize('window', [None, JOINT_WINDOW])
def test_swaths(swaths, tmp_path, gpu, window, caplog):
    """neighbouring subswaths are one stack: every pixel has the values of one of them in all images"""
    from moraine.api.utils_.orbit import bperp
    dirs = [swaths[n] for n in ('F2', 'F3', 'F1')]              # in any order
    y0, ny, x0, nx = window or (0, JOINT.nl, 0, JOINT.w)
    sel = np.s_[y0:y0+ny, x0:x0+nx]
    covered = ~np.isnan(_joined([np.zeros((p.nl, p.w)) for p in PLACES.values()])[sel])
    if window is None:
        assert 0.03 < (~covered).mean() < 0.3                   # the subswaths start and end at other lines
    paths = _load_geometry(dirs, tmp_path, window=window, chunks=(32, 64))
    for name, v, atol in zip(('lon', 'lat', 'hgt'), _ground(JOINT), (1e-7, 1e-7, 0.01)):
        np.testing.assert_allclose(_read(paths[name]), np.where(covered, v[sel], np.nan), rtol=0, atol=atol)
    np.testing.assert_allclose(_read(paths['range']), np.tile(R0 + DR*np.arange(x0, x0+nx), (ny, 1)), rtol=0, atol=0.04)
    assert (np.isfinite(_read(paths['theta'])) == covered).all()

    coordinates = paths['lat'], paths['lon'], paths['hgt']
    with caplog.at_level(logging.INFO):
        mc.load_gmtsar_rslc(dirs, *coordinates, str(tmp_path/'rslc.zarr'), window=window, chunks=(32, 50), cuda=gpu)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert caplog.text.count('step of the phase between') == (1 if window else 2)
    out = _read(tmp_path/'rslc.zarr')
    slc = _joined([_slcs(p) for p in PLACES.values()], (3,), np.complex64)[sel]
    nan = _joined([_no_data(p) for p in PLACES.values()], (), bool, True)[sel]
    for k in range(3):
        np.testing.assert_array_equal(np.isnan(out[..., k]), nan)
    np.testing.assert_array_equal(out[..., REF][~nan], slc[..., REF][~nan])
    lit = ~nan & (np.nan_to_num(slc) != 0).all(-1)
    for k in (0, 2):
        assert abs(np.angle(out[lit, k]*out[lit, REF].conj())).max() < 3e-3

    mc.load_gmtsar_bperp(dirs, *coordinates, str(tmp_path/'bperp.zarr'), cuda=gpu)
    expected = bperp(*(v[sel] for v in _ground(JOINT)), *(np.stack(a) for a in zip(*(_orbit(k) for k in range(3)))), ref=REF)
    np.testing.assert_allclose(_read(tmp_path/'bperp.zarr'), np.where(covered[..., None], expected, np.nan), rtol=0, atol=1e-3)


def test_swaths_metadata(swaths, tmp_path):
    """the grid of two subswaths starts at the first line of both and at the near one; boxes on both sides of the seam and
    in either subswath; text has commas between them"""
    path = tmp_path/'meta.toml'
    mc.load_gmtsar_metadata([swaths['F3'], swaths['F2']], str(path))
    meta = tomllib.loads(path.read_text())
    assert meta['window'] == [0, 120, 0, 650]
    assert abs((meta['times'][REF] - (DAY0 + datetime.timedelta(seconds=60*DT))).total_seconds()) < 2e-6
    assert main(['load-gmtsar-metadata', '--swath_dir', swaths['F2'], swaths['F3'], '--meta_file', str(tmp_path/'m.toml'),
                 '-q']) == 0
    assert (tmp_path/'m.toml').read_text() == path.read_text()
    lon, lat, _ = _ground(JOINT)
    for (i0, j0), (i1, j1) in (((40, 300), (60, 350)), ((40, 100), (60, 200)), ((40, 400), (60, 500))):
        box = [lon[i0, j0] - 1e-6, lat[i0, j0] - 1e-6, lon[i1, j1] + 1e-6, lat[i1, j1] + 1e-6]
        mc.load_gmtsar_metadata(f'{swaths["F1"]},{swaths["F2"]}', str(path), lonlat_bbox=box)
        i, j = np.nonzero((lon >= box[0]) & (lon <= box[2]) & (lat >= box[1]) & (lat <= box[3]))
        assert tomllib.loads(path.read_text())['window'] == [i.min(), np.ptp(i) + 1, j.min(), np.ptp(j) + 1]


def test_swaths_window_reads_its_subswaths(swaths, tmp_path):
    """a subswath outside the window needs its parameters only"""
    f3 = tmp_path/'F3'
    shutil.copytree(swaths['F3'], f3)
    (f3/'topo'/'trans.dat').unlink()
    dirs = [swaths['F1'], swaths['F2'], str(f3)]
    paths = _load_geometry(dirs, tmp_path, window=JOINT_WINDOW)
    assert np.isfinite(_read(paths['lon'])[20:]).all()
    with pytest.raises(ArgumentError, match='F3 has no topo/trans.dat'):
        _load_geometry(dirs, tmp_path)


def test_seam_phase(swaths, tmp_path, caplog):
    """a step of the phase between the subswaths gives a warning with the dates, and noise does not"""
    f2 = tmp_path/'F2'
    shutil.copytree(swaths['F2'], f2)
    slc = _slcs(PLACES['F2'])
    # the interferogram is that of the reference and the conjugate of the image
    _write_slc(f2/'raw'/f'S1_{DATES[0]}_ALL_F2.SLC', np.round(slc[..., 0]*np.exp(-0.3j)))
    dirs = [swaths['F1'], str(f2)]
    paths = _load_geometry(dirs, tmp_path)
    with caplog.at_level(logging.INFO):
        mc.load_gmtsar_rslc(dirs, paths['lat'], paths['lon'], paths['hgt'], str(tmp_path/'rslc.zarr'))
    warning, = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert f'on 1 of 2 dates: {DATES[0]}.' in warning and '0.1 rad (0.44 mm)' in warning
    assert f'{DATES[0]}    0.300 +- 0.00' in caplog.text
    for seed in range(20):                                      # a date without coherence has a random step
        noise = np.exp(2j*np.pi*np.random.default_rng(seed).uniform(size=slc.shape[:2]))
        _write_slc(f2/'raw'/f'S1_{DATES[0]}_ALL_F2.SLC', np.round(1000*noise))
        caplog.clear()
        load_gmtsar._check_seams(load_gmtsar._stack(dirs), (0, 115, 0, 650))
        assert not caplog.records


def test_swaths_errors(swaths, tmp_path):
    def fails(dirs, match, error=ValueError):
        with pytest.raises(error, match=match):
            mc.load_gmtsar_metadata(dirs, str(tmp_path/'meta.toml'))
    f1, f2, f3 = swaths.values()
    fails([f1, f3], 'are not neighbouring subswaths', ArgumentError)
    fails([f2, f1, f2], 'are not neighbouring subswaths', ArgumentError)
    fails([f1, f2, f3, f3], 'must be 1 to 3 subswaths', ArgumentError)
    fails([], 'must be 1 to 3 subswaths', ArgumentError)
    fails([f1, str(tmp_path/'F2')], 'has no topo/master.PRM', ArgumentError)
    later = Place(200, 250, 104, 400, RE, 2)                    # after the last line of F1
    fails([f1, str(_write_swath(tmp_path/'later'/'F2', place=later))], 'are not neighbouring', ArgumentError)
    between = Place(0.3, 250, 104, 400, RE, 2)
    fails([f1, str(_write_swath(tmp_path/'between'/'F2', place=between))], 'not a whole number')

    name = [f'S1_{date}_ALL_F2' for date in DATES]
    other = tmp_path/'other'/'F2'
    shutil.copytree(f2, other)
    for change, match in (({'PRF': PRF*1.00001}, 'differ in azimuth_time_interval'),
                          ({'radar_wavelength': 0.05}, 'differ in wavelength')):
        for path in (other/'raw'/f'{name[REF]}.PRM', other/'topo'/'master.PRM'):
            path.write_text(_prm(REF, name[REF], PLACES['F2'], **change))
        fails([f1, str(other)], match)
    (other/'topo'/'master.PRM').write_text(_prm(0, name[0], PLACES['F2']))
    fails([f1, str(other)], f'is aligned to {DATES[REF]} and .*F2 to {DATES[0]}')
    (other/'raw'/f'{name[2]}.SLC').unlink()
    fails([f1, str(other)], f'only one of them has .*{DATES[2]}')


def test_names_of_single_pairs(tmp_path):
    """the images that p2p_processing.csh aligns are named after their time"""
    swath = _write_swath(tmp_path/'F2', form='time')
    (swath/'raw'/'S1_20191231_051219_F2.PRM').unlink()
    mc.load_gmtsar_metadata(str(swath), str(tmp_path/'meta.toml'))
    assert tomllib.loads((tmp_path/'meta.toml').read_text())['dates'] == DATES


def _cliff(lon, lat):
    """a slope steeper than the line of sight between two posts, and a hill behind"""
    k = np.rint((lon - LON0)/STEP)
    return 100.0 + np.where(k == 10, 40.0, 0) + np.where(k == 11, 25.0, 0) + np.where(k == 25, 30.0, 0)


def test_layover(tmp_path):
    """a pixel that sees several points of the DEM gets the highest one, whatever the part of the image computed"""
    path = tmp_path/'trans.dat'
    t = _posts(_cliff)
    t.astype('<f8').tofile(path)
    posts = gmtsar_io.gmtsar_posts(str(path))
    lon, lat, hgt = gmtsar_io.gmtsar_coordinates(posts, RE, (0, NL), (0, W))
    assert np.isfinite(hgt).all()
    # the height does not change with the latitude: on every line the ground is a line through the posts of a row
    k = np.arange(-12, 108)
    x, h = np.round(LON0 + k*STEP, 6), _cliff(LON0 + k*STEP, 0)
    y = 50
    la = np.linspace(0, 0.02, 60)
    la = float(np.interp(y, _radar(0*la + LON0, la, 100.0)[1], la))
    r = _radar(x, la, h)[0]
    expected, count = np.full(W, -np.inf), np.zeros(W, int)
    for i in range(len(k) - 1):
        s = (np.arange(W) - r[i])/(r[i+1] - r[i])
        on = (s >= 0) & (s <= 1)
        expected = np.where(on, np.maximum(expected, h[i] + s*(h[i+1] - h[i])), expected)
        count += on
    assert (count > 1).sum() > 10                               # there is layover
    away = abs(np.gradient(expected)) < 1.5                     # a jump to the top moves by less than a sample
    assert away.sum() > 0.9*W
    np.testing.assert_allclose(hgt[y][away], expected[away], rtol=0, atol=0.2)
    rg, az = _radar(lon, lat, hgt)
    assert abs(rg - np.arange(W)).max() < 1e-2 and abs(az - np.arange(NL)[:, None]).max() < 1e-2
    for y0, ny, x0, nx in ((0, 40, 0, 70), (40, 60, 70, 33), (99, 1, 399, 1)):
        for a, b in zip(gmtsar_io.gmtsar_coordinates(posts, RE, (y0, ny), (x0, nx)), (lon, lat, hgt)):
            np.testing.assert_array_equal(a, b[y0:y0+ny, x0:x0+nx])


def test_dem_with_gaps(tmp_path):
    """no coordinates in the cells of the DEM without a post; they are nan in the geometry and the images"""
    keep = np.ones((80, 240), bool)
    keep[30:34, 35:40] = False
    swath = _write_swath(tmp_path/'F2', _posts(keep=keep))
    paths = _load_geometry(swath, tmp_path)
    nan = np.isnan(_read(paths['lon']))
    _, lat, _ = _ground()
    lon = _ground()[0]
    i, j = (62*STEP - lat)/STEP, (lon - LON0 + 12*STEP)/STEP
    inner = (i > 30) & (i < 33) & (j > 35) & (j < 39)
    outer = (i > 29) & (i < 34) & (j > 34) & (j < 40)
    assert inner.sum() > 50 and nan[inner].all() and not nan[~outer].any()
    for name in NAMES[:-1]:
        np.testing.assert_array_equal(np.isnan(_read(paths[name])), nan)
    assert not np.isnan(_read(paths['range'])).any()
    mc.load_gmtsar_rslc(str(swath), paths['lat'], paths['lon'], paths['hgt'], str(tmp_path/'rslc.zarr'))
    np.testing.assert_array_equal(np.isnan(_read(tmp_path/'rslc.zarr')[..., 0]), nan | _no_data())


def test_posts_errors(tmp_path):
    path = tmp_path/'trans.dat'
    t = _posts()
    t.tofile(path)
    posts = gmtsar_io.gmtsar_posts(str(path))
    assert posts['n'] == len(t) and abs(posts['dlon']/STEP - 1) < 1e-4 and abs(posts['dlat']/STEP - 1) < 1e-4
    path.write_bytes(t.tobytes()[:-8])
    with pytest.raises(ValueError, match='has not 5 float64 values per post'):
        gmtsar_io.gmtsar_posts(str(path))
    t[100:, 3] += 0.4*STEP
    t.tofile(path)
    with pytest.raises(ValueError, match='not on a regular grid'):
        gmtsar_io.gmtsar_posts(str(path))
    t[5, 0] = np.nan
    t.tofile(path)
    with pytest.raises(ValueError, match='not finite'):
        gmtsar_io.gmtsar_posts(str(path))


def test_longitudes_beyond_180(tmp_path):
    """a DEM with longitudes 0 .. 360 gives -180 .. 180"""
    path = tmp_path/'trans.dat'
    t = _posts()
    t[:, 3] += 200
    t.tofile(path)
    lon, _, _ = gmtsar_io.gmtsar_coordinates(gmtsar_io.gmtsar_posts(str(path)), RE, (0, NL), (0, W))
    np.testing.assert_allclose(lon, _ground()[0] - 160, rtol=0, atol=1e-7)


def test_errors(tmp_path, capsys):
    swath = _write_swath(tmp_path/'F2')
    out = [str(tmp_path/f'{n}.zarr') for n in NAMES]
    raw, master = swath/'raw', swath/'topo'/'master.PRM'
    for window in ((0, NL + 1, 0, W), (0, 0, 0, W), (-1, 5, 0, W), (0, NL, W - 5, 6)):
        with pytest.raises(ArgumentError, match='is not inside the images'):
            mc.load_gmtsar_geometry(str(swath), *out, window=window)
    with pytest.raises(ArgumentError, match='has no topo/master.PRM'):
        mc.load_gmtsar_geometry(str(tmp_path), *out)
    assert main(['load-gmtsar-metadata', '--swath_dir', str(tmp_path), '--meta_file', 'm.toml', '--json', '-q']) == 2
    assert 'the directory of a subswath' in json_out(capsys)['error']
    paths = _load_geometry(swath, tmp_path, window=(0, 10, 0, 10))
    with pytest.raises(ArgumentError, match='has the shape'):
        mc.load_gmtsar_rslc(str(swath), paths['lat'], paths['lon'], paths['hgt'], str(tmp_path/'rslc.zarr'))

    def fails(path, text, match, error=ValueError):
        old = path.read_bytes() if path.exists() else None
        path.write_text(text) if isinstance(text, str) else path.write_bytes(text)
        with pytest.raises(error, match=match):
            mc.load_gmtsar_geometry(str(swath), *out)
        path.unlink() if old is None else path.write_bytes(old)

    name = [f'S1_{date}_ALL_F2' for date in DATES]
    fails(master, _prm(REF, name[REF], num_rng_bins=W - 4), 'region_cut')
    fails(master, _prm(REF, name[REF], SC_identity=5), 'only Sentinel-1')
    fails(master, _prm(REF, 'IMG-HH'), 'is not named S1_YYYYMMDD')
    fails(master, _prm(REF, 'S1_20200113_ALL_F2'), 'has no image S1_20200113_ALL_F2')
    fails(master, 'PRF = 1\n', 'has no SC_identity')
    fails(raw/f'{name[0]}.PRM', _prm(0, name[0], num_lines=NL - 1), 'is not aligned')
    fails(raw/f'{name[0]}.PRM', _prm(1, name[0]), 'the first line is of 2020-01-12')
    fails(raw/f'{name[0]}.SLC', b'0'*(4*W*(NL - 1)), 'bytes, not those of 100 lines')
    fails(raw/f'{name[REF]}.LED', '1 2\n3 4\n', 'is not an orbit file')
    fails(raw/f'{name[REF]}.LED', '\n'.join(_led(REF).splitlines()[:20]), 'state vectors within 1 min')
    (swath/'topo'/'trans.dat').unlink()
    with pytest.raises(ArgumentError, match='has no topo/trans.dat'):
        mc.load_gmtsar_geometry(str(swath), *out)


@pytest.mark.parametrize('joint', [False, True])
def test_example(swath, swaths, tmp_path, capsys, joint):
    """examples/01_load_gmtsar.toml writes the files of examples/01_load.toml, the window from the box"""
    lon, lat, _ = _ground(JOINT if joint else ONE)
    box = [lon[40, 100], lat[40, 100], lon[70, 350 if joint else 250], lat[70, 350 if joint else 250]]
    dirs = ','.join(swaths.values()) if joint else str(swath)
    argv = ['run', str(REPO/'examples'/'01_load_gmtsar.toml'), '--workdir', str(tmp_path/'work'), '--var', f'swath_dir={dirs}',
            '--var', 'lonlat_bbox=' + ','.join(map(repr, map(float, box))), '--json', '-q']
    assert main(argv) == 0, json_out(capsys)
    raw = tmp_path/'work'/'raw'
    meta = tomllib.loads((raw/'meta.toml').read_text())
    shape = meta['window'][1], meta['window'][3]
    assert zarr.open(str(raw/'rslc.zarr'), mode='r').shape == (*shape, 3) and shape != (NL, W)

    def outputs(example):
        steps = tomllib.loads((REPO/'examples'/example).read_text())['step']
        return {v for s in steps for v in s.values() if isinstance(v, str) and v.startswith('raw/')} - {'raw/scratch'}
    assert outputs('01_load.toml') == outputs('01_load_gmtsar.toml')
    assert all((raw.parent/f).exists() for f in outputs('01_load.toml'))
