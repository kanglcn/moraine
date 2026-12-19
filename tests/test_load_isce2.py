"""Loading of the stacks of ISCE2 topsStack, on a small synthetic one whose every output is known from its orbits"""
import datetime
import math
import sys
import tomllib

import numpy as np
import pytest
import zarr

import moraine.cli as mc
from moraine.api.utils_.errors import ArgumentError
from moraine.command import main
from conftest import REPO, json_out

rasterio = pytest.importorskip('rasterio')

DATES = ['20200101', '20200113', '20200125']
REF = 1
A, F = 6378137.0, 1/298.257223563
B = A*(1 - F)
V = 7000.0                          # m/s, along z
DT, R0, DR = 0.002055556, 800e3, 2.5
DAY0 = datetime.datetime(2020, 1, 13, 5, 12, 21, 237297, tzinfo=datetime.timezone.utc)      # line 0 of the reference
# the satellites: x (m), y (m), seconds of the day after the reference, state vectors
ORBITS = [(A + 700e3 + 40, 150.0, -1.25, 13), (A + 700e3, 0.0, 0.0, 14), (A + 700e3 - 25, -80.0, 2.5, 12)]
# swath -> first line, first sample, samples; two bursts of 20 lines, the second 15 lines after the first
SWATHS = {1: (0, 0, 30), 2: (3, 25, 40)}
NL, W = 38, 65                      # 3 + 15 + 20 lines, 25 + 40 samples


def _xml(values, name='instance'):
    """nested dicts as the XML of ISCE2: a dict is a component, anything else a property"""
    text = f'<component name="{name}"><factoryname>x</factoryname>'
    for k, v in values.items():
        text += _xml(v, k) if isinstance(v, dict) else f'<property name="{k}"><value>{v}</value><doc>d</doc></property>'
    return text + '</component>'


def _isce_time(t):
    return str(t.replace(tzinfo=None))          # no fraction of a second when it is 0, as in the files of ISCE2


def _write_swaths(directory, k, swaths=SWATHS, n_bursts=2):
    directory.mkdir(parents=True)
    x, y, shift, n_sv = ORBITS[k]
    start = DAY0 + datetime.timedelta(days=12*(k - REF), seconds=shift)
    first = (start - datetime.timedelta(seconds=60)).replace(microsecond=0)
    vectors = {'name': 'state_vectors'}
    for i in reversed(range(n_sv)):             # any order in the file
        t = first + datetime.timedelta(seconds=10*i)
        z = V*(t - start).total_seconds()
        vectors[f'statevector{i+1}'] = {'time': _isce_time(t), 'position': [x, y, z], 'velocity': [0.0, 0.0, V]}
    for s, (line, sample, width) in swaths.items():
        bursts = {}
        for b in range(n_bursts):
            t = start + datetime.timedelta(seconds=(line + 15*b)*DT)
            bursts[f'burst{b+1}'] = {
                'sensingstart': _isce_time(t), 'sensingstop': _isce_time(t + datetime.timedelta(seconds=19*DT)),
                'startingrange': R0 + sample*DR, 'rangepixelsize': DR, 'azimuthtimeinterval': DT,
                'radarwavelength': 0.0555, 'numberofsamples': width, 'numberoflines': 20,
                'orbit': {'orbit_source': 'x.EOF', 'state_vectors': vectors}}
        (directory/f'IW{s}.xml').write_text('<productmanager_name>' + _xml({'mission': 'S1A', 'bursts': bursts})
                                            + '</productmanager_name>')


def _write_envi(path, data):
    """an image of ISCE2: (lines, samples) or bands interleaved by line"""
    data = data[None] if data.ndim == 2 else data
    code = {'complex64': 6, 'float32': 4, 'float64': 5}[data.dtype.name]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(data.transpose(1, 0, 2)).tofile(path)
    path.with_suffix('.hdr').write_text(f'ENVI\nsamples = {data.shape[2]}\nlines = {data.shape[1]}\nbands = {data.shape[0]}\n'
                                        f'header offset = 0\nfile type = ENVI Standard\ndata type = {code}\n'
                                        'interleave = bil\nbyte order = 0\n')


def _ground():
    """the pixels on the ellipsoid that the reference satellite sees at zero Doppler: positions (m), lon, lat, and the
    east, north and up components of the unit vector to the satellite"""
    x, y, _, _ = ORBITS[REF]
    z = V*DT*np.arange(NL)[:, None]
    r = R0 + DR*np.arange(W)
    rho2 = A**2*(1 - z**2/B**2)
    px = (x**2 + rho2 - r**2)/(2*x)
    py = np.sqrt(rho2 - px**2)                  # y = 0: the point is east of the satellite
    p = np.stack(np.broadcast_arrays(px, py, z), -1)
    lon, lat = np.arctan2(p[..., 1], p[..., 0]), np.arctan2(p[..., 2], (1 - F)**2*np.hypot(p[..., 0], p[..., 1]))
    los = np.stack(np.broadcast_arrays(x, y, z), -1) - p
    los /= np.linalg.norm(los, axis=-1, keepdims=True)
    e = np.stack([-np.sin(lon), np.cos(lon), 0*lon], -1)
    n = np.stack([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)], -1)
    u = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], -1)
    return p, np.degrees(lon), np.degrees(lat), [(los*a).sum(-1) for a in (e, n, u)]


def _slcs():
    rng = np.random.default_rng(0)
    slc = (rng.normal(size=(NL, W, 3)) + 1j*rng.normal(size=(NL, W, 3))).astype(np.complex64)
    slc[:4, 50:] = 0                            # no burst has data
    return slc


def _write_stack(tmp_path):
    stack = tmp_path/'stack'
    slc = _slcs()
    for k, date in enumerate(DATES):
        _write_swaths(stack/'reference' if k == REF else stack/'secondarys'/date, k)
        _write_envi(stack/'merged'/'SLC'/date/f'{date}.slc.full', slc[..., k])
    _, lon, lat, (e, n, u) = _ground()
    hgt = np.zeros((NL, W))
    # los.rdr: incidence angle and azimuth of the satellite counterclockwise from north, degrees
    los = np.degrees([np.arccos(u), np.arctan2(-e, n)]).astype(np.float32)
    for a in (lon, lat, hgt, *los):
        a[:4, 50:] = 0
    for name, a in (('lon', lon), ('lat', lat), ('hgt', hgt), ('los', los)):
        _write_envi(stack/'merged'/'geom_reference'/f'{name}.rdr.full', a)
    return stack


@pytest.fixture
def stack(tmp_path):
    return _write_stack(tmp_path)


def _load_geometry(stack, out, **kwargs):
    names = ['lat', 'lon', 'hgt', 'theta', 'phi', 'range']
    paths = [str(out/f'{n}.zarr') for n in names]
    mc.load_isce2_geometry(str(stack), *paths, **kwargs)
    return dict(zip(names, paths))


def test_metadata(stack, tmp_path):
    from moraine.api.utils_.orbit import bperp
    path = tmp_path/'raw'/'meta.toml'
    mc.load_isce2_metadata(str(stack), str(path))
    meta = tomllib.loads(path.read_text())
    assert meta['dates'] == DATES and meta['window'] == [0, NL, 0, W]
    # the scene centre is seen at its line in the reference; the other satellites fly parallel to it
    for k, t in enumerate(meta['times']):
        expected = DAY0 + datetime.timedelta(days=12*(k - REF), seconds=ORBITS[k][2] + (NL//2)*DT)
        assert abs((t - expected).total_seconds()) < 2e-6
    assert (meta['radar_wavelength'], meta['range_pixel_spacing']) == (0.0555, DR)
    p, lon, lat, _ = _ground()
    spacing = np.linalg.norm(p[NL//2+1, W//2] - p[NL//2-1, W//2])/2
    assert meta['azimuth_pixel_spacing'] == pytest.approx(spacing, rel=1e-6)
    data = _slcs()[..., 0] != 0
    np.testing.assert_allclose(meta['lonlat_bbox'], [lon[data].min(), lat[data].min(), lon[data].max(), lat[data].max()],
                               rtol=0, atol=1e-12)
    web = [A*math.radians(meta['lonlat_bbox'][0]), A*math.asinh(math.tan(math.radians(meta['lonlat_bbox'][3])))]
    np.testing.assert_allclose(np.array(meta['merca_bbox'])[[0, 3]], web, rtol=1e-8, atol=1e-3)
    t = np.arange(13)*10.0 - 60
    pos = np.stack([np.stack([np.full(13, x), np.full(13, y), V*t], -1) for x, y, _, _ in ORBITS])
    vel = np.broadcast_to([0.0, 0.0, V], pos.shape)
    c = NL//2, W//2
    expected = bperp(lon[c], lat[c], 0.0, np.tile(t, (3, 1)), pos, vel, ref=REF)
    np.testing.assert_allclose(meta['perpendicular_baseline'], expected, rtol=0, atol=1e-4)
    assert meta['perpendicular_baseline'][REF] == 0 and abs(expected[0]) > 50


def test_metadata_window(stack, tmp_path):
    """the window is the smallest one with all pixels in the box"""
    _, lon, lat, _ = _ground()
    box = [lon[0, 10] - 1e-9, lat[20, 10], lon[0, 30] + 1e-9, lat[30, 10] + 1e-9]
    mc.load_isce2_metadata(str(stack), str(tmp_path/'meta.toml'), lonlat_bbox=box)
    meta = tomllib.loads((tmp_path/'meta.toml').read_text())
    y0, ny, x0, nx = meta['window']
    inside = (lon >= box[0]) & (lon <= box[2]) & (lat >= box[1]) & (lat <= box[3])
    i, j = np.nonzero(inside)
    assert [y0, ny, x0, nx] == [i.min(), np.ptp(i) + 1, j.min(), np.ptp(j) + 1]
    assert 0 < ny < NL and 0 < nx < W
    sel = np.s_[y0:y0+ny, x0:x0+nx]
    np.testing.assert_allclose(meta['lonlat_bbox'], [lon[sel].min(), lat[sel].min(), lon[sel].max(), lat[sel].max()],
                               rtol=0, atol=1e-12)
    with pytest.raises(ArgumentError, match='no pixel of the images is in the lonlat_bbox'):
        mc.load_isce2_metadata(str(stack), str(tmp_path/'m.toml'), lonlat_bbox=[100, 0, 101, 1])
    with pytest.raises(ArgumentError, match='lonlat_bbox must be'):
        mc.load_isce2_metadata(str(stack), str(tmp_path/'m.toml'), lonlat_bbox=[1, 0, 0, 1])
    assert not (tmp_path/'m.toml').exists()


@pytest.mark.parametrize('window', [None, (2, 30, 5, 55)])
def test_rslc(stack, tmp_path, window):
    mc.load_isce2_rslc(str(stack), str(tmp_path/'rslc.zarr'), window=window, chunks=(8, 16))
    out = zarr.open(str(tmp_path/'rslc.zarr'), mode='r')
    y0, ny, x0, nx = window or (0, NL, 0, W)
    expected = _slcs()[y0:y0+ny, x0:x0+nx]
    expected[expected == 0] = np.nan
    assert out.chunks == (8, 16, 1) and out.dtype == np.complex64
    np.testing.assert_array_equal(np.isnan(out[:]), np.isnan(expected))
    np.testing.assert_array_equal(out[:], expected)


def test_rslc_virtual(stack, tmp_path):
    """the merged images of the interferogram workflow are virtual: a .vrt of the files of the bursts"""
    slc = _slcs()
    for k, date in enumerate(DATES):
        directory = stack/'merged'/'SLC'/date
        for f in directory.iterdir():
            f.unlink()
        sources = ''
        for b, lines in enumerate((slice(0, 20), slice(20, NL))):
            _write_envi(stack/'coreg'/date/f'burst_{b}.slc', slc[lines, :, k])
            n = lines.stop - lines.start
            sources += (f'<SimpleSource><SourceFilename relativeToVRT="1">../../../coreg/{date}/burst_{b}.slc</SourceFilename>'
                        f'<SourceBand>1</SourceBand><SrcRect xOff="0" yOff="0" xSize="{W}" ySize="{n}"/>'
                        f'<DstRect xOff="0" yOff="{lines.start}" xSize="{W}" ySize="{n}"/></SimpleSource>')
        (directory/f'{date}.slc.full.vrt').write_text(
            f'<VRTDataset rasterXSize="{W}" rasterYSize="{NL}"><VRTRasterBand dataType="CFloat32" band="1">{sources}'
            '</VRTRasterBand></VRTDataset>')
    mc.load_isce2_rslc(str(stack), str(tmp_path/'rslc.zarr'), chunks=(16, 100))
    np.testing.assert_array_equal(np.nan_to_num(zarr.open(str(tmp_path/'rslc.zarr'), mode='r')[:]), slc)


@pytest.mark.parametrize('window', [None, (2, 30, 5, 55)])
def test_geometry(stack, tmp_path, window):
    paths = _load_geometry(stack, tmp_path, window=window, chunks=(8, 16))
    y0, ny, x0, nx = window or (0, NL, 0, W)
    _, lon, lat, (e, n, u) = _ground()
    expected = {'lat': lat, 'lon': lon, 'hgt': 0*lat, 'theta': np.arcsin(u), 'phi': np.arctan2(n, e)}
    for name, a in expected.items():
        a[:4, 50:] = np.nan
        out = zarr.open(paths[name], mode='r')
        assert out.dtype == (np.float64 if name in ('lat', 'lon') else np.float32) and out.chunks == (8, 16)
        d = out[:] - a[y0:y0+ny, x0:x0+nx]
        if name == 'phi':                       # the satellite is in the west: -pi or pi
            assert np.nanmax(abs(out[:])) < np.float32(math.pi) + 1e-6
            d = (d + math.pi) % (2*math.pi) - math.pi
        np.testing.assert_array_equal(np.isnan(d), np.isnan(a[y0:y0+ny, x0:x0+nx]))
        assert np.nanmax(abs(d)) <= (1e-6 if name in ('theta', 'phi') else 0)
    slant = zarr.open(paths['range'], mode='r')[:]
    assert slant.dtype == np.float32
    np.testing.assert_allclose(slant, np.tile(R0 + DR*np.arange(x0, x0+nx), (ny, 1)), rtol=0, atol=0.04)


def test_bperp(stack, tmp_path, gpu):
    from moraine.api.utils_.orbit import bperp
    paths = _load_geometry(stack, tmp_path, window=(2, 30, 5, 55), chunks=(8, 16))
    mc.load_isce2_bperp(str(stack), paths['lat'], paths['lon'], paths['hgt'], str(tmp_path/'bperp.zarr'), cuda=gpu)
    out = zarr.open(str(tmp_path/'bperp.zarr'), mode='r')
    assert out.shape == (30, 55, 3) and out.chunks == (8, 16, 1) and out.dtype == np.float32
    t = np.arange(13)*10.0 - 60
    pos = np.stack([np.stack([np.full(13, x), np.full(13, y), V*t], -1) for x, y, _, _ in ORBITS])
    lat, lon = (zarr.open(paths[n], mode='r')[:] for n in ('lat', 'lon'))
    expected = bperp(lon, lat, 0*lat, np.tile(t, (3, 1)), pos, np.broadcast_to([0.0, 0.0, V], pos.shape), ref=REF)
    np.testing.assert_allclose(out[:], expected, rtol=0, atol=1e-3)
    assert np.isnan(out[:2, 45:]).all() and (out[4:, :, REF] == 0).all()


def test_grid_of_the_swaths(tmp_path):
    """topsStack merges the swaths on the grid of the earliest line and the nearest sample and leaves out a swath with
    one burst"""
    from moraine.api.utils_.isce2_io import isce2_grid, read_isce2_swath
    _write_swaths(tmp_path/'two', REF)
    swaths = [read_isce2_swath(str(tmp_path/'two'/f'IW{s}.xml')) for s in SWATHS]
    grid = isce2_grid(swaths)
    assert grid['shape'] == (NL, W) and grid['start'] == DAY0 and grid['starting_range'] == R0
    assert [len(s['bursts']) for s in swaths] == [2, 2] and len(swaths[0]['orbit']) == ORBITS[REF][3]
    _write_swaths(tmp_path/'one', REF, {2: SWATHS[2]}, n_bursts=1)
    one = read_isce2_swath(str(tmp_path/'one'/'IW2.xml'))
    assert isce2_grid([swaths[0], one])['shape'] == (35, 30)
    with pytest.raises(ValueError, match='at least two bursts'):
        isce2_grid([one])


def test_errors(stack, tmp_path, monkeypatch, capsys):
    rslc = tmp_path/'rslc.zarr'
    for window in ((0, NL + 1, 0, W), (0, 0, 0, W), (-1, 5, 0, W), (0, NL, 60, 6)):
        with pytest.raises(ArgumentError, match='is not inside the images'):
            mc.load_isce2_rslc(str(stack), str(rslc), window=window)
    with pytest.raises(ArgumentError, match='has no images merged/SLC'):
        mc.load_isce2_rslc(str(tmp_path), str(rslc))
    assert main(['load-isce2-rslc', '--stack_dir', str(stack), '--rslc', str(rslc), '--window', '0 99 0 10', '--json',
                 '-q']) == 2
    assert 'is not inside the images' in json_out(capsys)['error']
    with monkeypatch.context() as m:
        m.setitem(sys.modules, 'rasterio', None)
        with pytest.raises(ImportError, match=r"pip install 'moraine\[isce2\]'"):
            mc.load_isce2_rslc(str(stack), str(rslc))
    # images of another reference
    file = stack/'merged'/'SLC'/DATES[0]/f'{DATES[0]}.slc.full'
    _write_envi(file, _slcs()[:-1, :, 0])
    with pytest.raises(ValueError, match=r'\(1, 37, 65\), the swaths of the reference give \(1, 38, 65\)'):
        mc.load_isce2_rslc(str(stack), str(rslc))
    file.unlink()
    with pytest.raises(FileNotFoundError, match='slc.full'):
        mc.load_isce2_rslc(str(stack), str(rslc))
    (stack/'secondarys'/DATES[0]).rename(tmp_path/DATES[0])
    with pytest.raises(ValueError, match='the reference, must not be in'):
        mc.load_isce2_rslc(str(stack), str(rslc))
    assert not rslc.exists()
    (stack/'reference'/'IW1.xml').write_text('<a><component name="instance"></component></a>')
    with pytest.raises(ValueError, match='IW1.xml is not the metadata of a swath of topsStack'):
        mc.load_isce2_geometry(str(stack), *['x']*6)


def test_example(stack, tmp_path, capsys):
    """examples/01_load_isce2.toml writes the files of examples/01_load.toml, the window from the box"""
    _, lon, lat, _ = _ground()
    box = [lon[0, 10] - 1e-9, lat[10, 10], lon[0, 30] + 1e-9, lat[30, 10]]
    argv = ['run', str(REPO/'examples'/'01_load_isce2.toml'), '--workdir', str(tmp_path/'work'), '--var', f'stack_dir={stack}',
            '--var', 'lonlat_bbox=' + ','.join(map(repr, map(float, box))), '--json', '-q']
    assert main(argv) == 0, json_out(capsys)
    raw = tmp_path/'work'/'raw'
    meta = tomllib.loads((raw/'meta.toml').read_text())
    shape = meta['window'][1], meta['window'][3]
    assert zarr.open(str(raw/'rslc.zarr'), mode='r').shape == (*shape, 3) and shape != (NL, W)

    def outputs(example):
        steps = tomllib.loads((REPO/'examples'/example).read_text())['step']
        return {v for s in steps for v in s.values() if isinstance(v, str) and v.startswith('raw/')} - {'raw/scratch'}
    assert outputs('01_load.toml') == outputs('01_load_isce2.toml')
    assert all((raw.parent/f).exists() for f in outputs('01_load.toml'))
