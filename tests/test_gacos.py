import re

import numpy as np
import pytest
import zarr

import moraine as mr
import moraine.cli as mc
from moraine.api.utils_ import ArgumentError
from moraine.command import main
from conftest import write_zarr, json_out

DATES = ['20190102', '20190114', '20190126']
X0, Y0, STEP = 13.95, 40.95, 1 / 1200          # a grid of GACOS around the Campi Flegrei, nodes 90 m apart
NX, NY = 481, 241                               # 13.95 to 14.35 E, 40.95 to 40.75 N


def _points(n=500, seed=0):
    """points around the Campi Flegrei with the look vector of its descending track"""
    rng = np.random.default_rng(seed)
    lon = 14.0 + 0.3 * rng.random(n)
    lat = 40.78 + 0.14 * rng.random(n)
    theta = np.radians(55.4 + rng.random(n))
    return lon, lat, theta


def _field(k, lon, lat):
    """a zenith total delay in meters, linear in longitude and latitude, different in every image k"""
    return 2.30 + 0.01 * k + (0.02 + 0.005 * k) * (lon - 14.0) - 0.03 * (lat - 40.8)


def _grid(k, dtype=np.float32):
    lon = X0 + STEP * np.arange(NX)
    lat = Y0 - STEP * np.arange(NY)
    return _field(k, lon[None, :], lat[:, None]).astype(dtype)


def _write_gacos(path, ztd, x0=X0, y0=Y0, step=STEP, size=None):
    """a binary grid of GACOS (little endian float32, rows from the north) and its header"""
    ztd = np.asarray(ztd, dtype='<f4')
    ztd.tofile(path)
    ny, nx = ztd.shape
    header = {'WIDTH': nx, 'FILE_LENGTH': ny, 'XMIN': 0, 'XMAX': nx, 'YMIN': 0, 'YMAX': ny, 'X_FIRST': f'{x0:.7f}',
              'Y_FIRST': f'{y0:.7f}', 'X_STEP': f'{step:.15f}', 'Y_STEP': f'{-step:.15f}', 'X_UNIT': 'degres',
              'Y_UNIT': 'degres', 'Z_OFFSET': 0, 'Z_SCALE': 1, 'PROJECTION': 'LATLON', 'DATUM': 'WGS84'}
    if size is not None:
        header.update(size)
    with open(str(path) + '.rsc', 'w') as f:
        f.writelines(f'{k:<14}{v}\n' for k, v in header.items())
    return str(path)


def test_read_gacos(tmp_path):
    ztd = _grid(0)
    ztd[0, :5] = 0.0                                    # the sea
    ztd[3, 4] = np.nan
    got = mr.read_gacos(_write_gacos(tmp_path / '20190102.ztd', ztd))
    assert got['ztd'].dtype == np.float32 and got['ztd'].shape == (NY, NX)
    np.testing.assert_array_equal(np.isnan(got['ztd']), (ztd == 0) | np.isnan(ztd))
    ok = ztd > 0
    np.testing.assert_array_equal(got['ztd'][ok], ztd[ok])
    # the node of row r and column c is at X_FIRST + c X_STEP, Y_FIRST + r Y_STEP (GACOS's convention)
    np.testing.assert_allclose(got['lon'], X0 + STEP * np.arange(NX), rtol=0, atol=1e-9)
    np.testing.assert_allclose(got['lat'], Y0 - STEP * np.arange(NY), rtol=0, atol=1e-9)
    # a header that does not match the file, or no header
    path = _write_gacos(tmp_path / 'bad.ztd', ztd, size={'WIDTH': NX + 1})
    with pytest.raises(ValueError, match=r'bad.ztd: 463684 bytes, not those of 482 x 241 4 byte floats'):
        mr.read_gacos(path)
    (tmp_path / 'alone.ztd').write_bytes(b'\0' * 16)
    with pytest.raises(ValueError, match='alone.ztd: no header alone.ztd.rsc'):
        mr.read_gacos(tmp_path / 'alone.ztd')
    path = _write_gacos(tmp_path / 'nokey.ztd', ztd, size={'X_STEP': 'abc'})
    with pytest.raises(ValueError, match='a header without WIDTH, FILE_LENGTH, X_FIRST, X_STEP, Y_FIRST or Y_STEP'):
        mr.read_gacos(path)


def test_pc_tropo_gacos_linear_scale_sign_reference():
    """maps linear in longitude and latitude: the bilinear interpolation gives them exactly; the displacement is minus
    the change of the zenith delay over sin(theta), in mm"""
    lon, lat, theta = _points()
    ztd = np.stack([_grid(k, np.float64) for k in range(3)])
    ztd_lon, ztd_lat = X0 + STEP * np.arange(NX), Y0 - STEP * np.arange(NY)
    for ref in (0, 2):
        got = mr.pc_tropo_gacos(lon, lat, theta, ztd, ztd_lon, ztd_lat, ref=ref)
        assert got.shape == (500, 3) and got.dtype == np.float32
        np.testing.assert_array_equal(got[:, ref], 0)
        d = np.stack([_field(k, lon, lat) for k in range(3)], axis=1)
        want = -1000 * (d - d[:, ref:ref + 1]) / np.sin(theta)[:, None]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-4)
    # a larger delay than in the reference image: away from the satellite, negative
    assert (mr.pc_tropo_gacos(lon, lat, theta, ztd, ztd_lon, ztd_lat)[:, 1:] < 0).all()


def test_pc_tropo_gacos_nodes_without_value():
    """nodes without a value (the sea, 0 in the files) are left out of the bilinear interpolation; nan where none of
    the four nodes has one"""
    ztd_lon, ztd_lat = X0 + STEP * np.arange(NX), Y0 - STEP * np.arange(NY)
    maps = np.full((2, NY, NX), 2.4)
    maps[1] = 2.5
    maps[1, 100, 200] = 0.0                     # the sea
    maps[1, 100, 201] = 3.0
    maps[1, 101, 200] = 3.5
    maps[1, 101, 201] = 4.0
    # a point at 1/4 of a cell east and south of node (100, 200): weights 9/16, 3/16, 3/16, 1/16
    lon = np.array([ztd_lon[200] + STEP / 4, ztd_lon[300], ztd_lon[50] + STEP / 2])
    lat = np.array([ztd_lat[100] - STEP / 4, ztd_lat[150], ztd_lat[60] - STEP / 2])
    theta = np.full(3, np.pi / 2)
    want = (3 / 16 * 3.0 + 3 / 16 * 3.5 + 1 / 16 * 4.0) / (7 / 16)
    got = mr.pc_tropo_gacos(lon, lat, theta, maps, ztd_lon, ztd_lat)
    np.testing.assert_allclose(got[:, 1], -1000 * (np.array([want, 2.5, 2.5]) - 2.4), rtol=0, atol=1e-3)
    maps[1, 60:62, 50:52] = np.nan              # all four nodes around the third point
    got = mr.pc_tropo_gacos(lon, lat, theta, maps, ztd_lon, ztd_lat)
    assert np.isfinite(got[:2]).all() and np.isnan(got[2, 1]) and got[2, 0] == 0
    # nan inputs
    got = mr.pc_tropo_gacos(np.array([np.nan, lon[1]]), lat[:2], np.array([0.5, np.nan]), maps, ztd_lon, ztd_lat)
    assert np.isnan(got).all()


def test_argument_errors_of_pc_tropo_gacos():
    lon, lat, theta = _points(n=5)
    ztd = np.stack([_grid(k) for k in range(3)])
    ztd_lon, ztd_lat = X0 + STEP * np.arange(NX), Y0 - STEP * np.arange(NY)
    base = dict(lon=lon, lat=lat, theta=theta, ztd=ztd, ztd_lon=ztd_lon, ztd_lat=ztd_lat)
    for kwargs, error in [
            (dict(lon=lon.astype(int)), 'lon must be floating point, got int64'),
            (dict(lat=lat[:4]), 'lon and lat must have one shape (n_points,), got lat of shape (4,)'),
            (dict(theta=theta[:4]), 'theta must have the shape (n_points,) of lon, got shape (4,)'),
            (dict(ztd=ztd[0]), 'ztd must be floating point of shape (nimages, ny, nx), got float32 of shape (241, 481)'),
            (dict(ref=3), 'ref must be the index of one of the 3 images, got 3'),
            (dict(ztd_lon=ztd_lon[:-1]), 'ztd_lon must have shape (481,) with at least 2 nodes, got shape (480,)'),
            (dict(ztd_lat=ztd_lat ** 2), 'ztd_lat must be evenly spaced')]:
        with pytest.raises(ArgumentError, match=f'^{re.escape(error)}$'):
            mr.pc_tropo_gacos(**(base | kwargs))
    for kwargs, error in [
            (dict(theta=np.degrees(theta)), 'theta must be the elevation angle of the look vector in radians'),
            (dict(lon=lon + 1), '5 points are outside the map (longitude 13.9500 to 14.3500, latitude 40.7500 to '
                                '40.9500)')]:
        with pytest.raises(ValueError, match=re.escape(error)) as e:
            mr.pc_tropo_gacos(**(base | kwargs))
        assert not isinstance(e.value, ArgumentError)


def _inputs(tmp_path, n=1000, seed=3):
    lon, lat, theta = _points(n=n, seed=seed)
    lon[[0, 1]] = X0, X0 + STEP * (NX - 1)               # on the first and last node
    lat[[0, 1]] = Y0, Y0 - STEP * (NY - 1)
    lon[2], theta[3] = np.nan, np.nan
    paths = {name: write_zarr(tmp_path / f'{name}.zarr', a, chunks=(256,))
             for name, a in (('lon', lon), ('lat', lat), ('theta', theta))}
    return lon, lat, theta, paths


def test_cli_pc_tropo_gacos(tmp_path):
    gacos = tmp_path / 'gacos'
    gacos.mkdir()
    maps = []
    for k, d in enumerate(DATES):
        ztd = _grid(k)
        ztd[200:205, 100:300] = 0.0                     # some sea
        maps.append(ztd)
        _write_gacos(gacos / f'{d}.ztd', ztd)
    lon, lat, theta, paths = _inputs(tmp_path)
    out = str(tmp_path / 'tropo.zarr')
    dates = [DATES[0], DATES[2], DATES[1], DATES[2]]     # two images of one date
    mc.pc_tropo_gacos(str(gacos), paths['lon'], paths['lat'], paths['theta'], out, dates, ref=1, out_chunks=128)
    z = zarr.open(out, mode='r')
    assert z.dtype == np.float32 and z.shape == (1000, 4) and z.chunks == (128, 1)
    grid = mr.read_gacos(gacos / f'{DATES[0]}.ztd')
    stack = np.stack([np.where(m > 0, m, np.nan) for m in (maps[0], maps[2], maps[1], maps[2])])
    expect = mr.pc_tropo_gacos(lon, lat, theta, stack, grid['lon'], grid['lat'], ref=1)
    np.testing.assert_array_equal(z[:], expect)
    assert np.isnan(z[2:4]).all() and np.isfinite(z[:2]).all() and np.isnan(z[4:]).any(axis=1).sum() < 100
    np.testing.assert_array_equal(z[:, 1], np.where(np.isnan(z[:, 1]), np.nan, 0))


def test_cli_pc_tropo_gacos_data_errors(tmp_path):
    gacos = tmp_path / 'gacos'
    gacos.mkdir()
    _write_gacos(gacos / f'{DATES[0]}.ztd', _grid(0))
    lon, lat, theta, paths = _inputs(tmp_path, n=50)
    out = str(tmp_path / 'tropo.zarr')
    args = (str(gacos), paths['lon'], paths['lat'], paths['theta'], out)
    with pytest.raises(ValueError, match=re.escape(f'{gacos}: no map of GACOS of 2 of the 3 dates of the images, e.g. '
                                                   '20190114.ztd; request them from GACOS')):
        mc.pc_tropo_gacos(*args, DATES)
    _write_gacos(gacos / f'{DATES[1]}.ztd', _grid(1)[1:], y0=Y0 - STEP)        # another area
    with pytest.raises(ValueError, match='20190114.ztd has another grid than .*20190102.ztd: request the maps of all '
                                         'dates over the same area'):
        mc.pc_tropo_gacos(*args, DATES[:2])
    _write_gacos(gacos / f'{DATES[1]}.ztd', _grid(1)[:, :200])                 # too small for the points
    _write_gacos(gacos / f'{DATES[0]}.ztd', _grid(0)[:, :200])
    with pytest.raises(ValueError, match=r'points are outside the GACOS maps \(longitude 13.9500 to 14.1158, latitude '
                                         r'40.7500 to 40.9500\): request maps of a larger area'):
        mc.pc_tropo_gacos(*args, DATES[:2])


def test_cli_argument_errors_are_usage_errors(tmp_path, capsys):
    """pc-tropo-gacos checks its arguments and the shapes and dtypes of the inputs before it writes anything: a wrong
    one is a usage error (exit code 2, decision 0052)"""
    lon, lat, theta = _points(n=10)
    paths = {name: write_zarr(tmp_path / f'{name}.zarr', a) for name, a in
             (('lon', lon), ('lat', lat), ('theta', theta), ('short', lon[:9]), ('int', np.arange(10)))}
    out = tmp_path / 'tropo.zarr'
    base = ['pc-tropo-gacos', '--gacos_dir', str(tmp_path / 'gacos'), '--lon', paths['lon'], '--lat', paths['lat'],
            '--theta', paths['theta'], '--out', str(out)]
    for args, error in [
            (['--dates', *DATES, '--ref', '3'], 'ref must be the index of one of the 3 images, got 3'),
            (['--dates', '2019-01-02'], "dates must be YYYYMMDD, got '2019-01-02'"),
            (['--dates', '20190230'], "dates must be YYYYMMDD, got '20190230'")]:
        assert main([*base, *args, '--json', '-q']) == 2, args
        assert json_out(capsys) == {'version': 1, 'ok': False, 'error': error}
        assert not out.exists()
    for name, error in (('short', 'theta must have shape (10,), got shape (9,)'),
                        ('int', 'theta must be floating point, got int64')):
        args = [a if a != paths['theta'] else paths[name] for a in base]
        assert main([*args, '--dates', *DATES, '--json', '-q']) == 2
        assert json_out(capsys) == {'version': 1, 'ok': False, 'error': error}
        assert not out.exists()
    assert main([*base, '--dates', *DATES, '--json', '-q']) == 1                # no maps: a processing error
    assert json_out(capsys)['error'].startswith('ValueError: ')
