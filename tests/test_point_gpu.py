"""The functions and commands that compute every point on its own give the same on the GPU as on the CPU."""
import datetime

import numpy as np
import pytest

import moraine as mr
from moraine.api.utils_.orbit import bperp, look_vector, slant_range
from conftest import read_zarr, write_zarr

N, NIMAGES = 700, 12
WAVELENGTH = 0.0555
DATES = [(datetime.date(2020, 1, 3) + datetime.timedelta(days=12 * k)).strftime('%Y%m%d') for k in range(NIMAGES)]
TIMES = [f'{d[:4]}-{d[4:6]}-{d[6:]}T05:12:27.25Z' for d in DATES]
SEQ = np.c_[np.arange(NIMAGES - 1), np.arange(1, NIMAGES)]
HOP3 = mr.TempNet.from_bandwidth(NIMAGES, 3).image_pairs
GRID_LON, GRID_LAT = np.linspace(13.75, 14.75, 5), np.linspace(41.25, 40.25, 5)
LEVELS = np.array([1e4, 3e4, 5e4, 7e4, 8.5e4, 9.25e4, 1e5])


def points():
    """the inputs of all functions at N points (a few of them nan), and the grids they are interpolated in"""
    rng = np.random.default_rng(3)
    p = dict(lon=rng.uniform(14.0, 14.3, N), lat=rng.uniform(40.7, 41.0, N), hgt=rng.uniform(40, 900, N),
             theta=rng.uniform(0.7, 1.0, N).astype(np.float32), phi=rng.uniform(-3.0, -2.8, N).astype(np.float32),
             slant_range=rng.uniform(8e5, 9e5, N).astype(np.float32))
    p['lon'][3] = p['lat'][10] = p['hgt'][20] = p['theta'][30] = np.nan
    b = rng.normal(0, 80, (N, NIMAGES)).astype(np.float32)
    p['bperp'] = b - b[:, :1]
    true = np.cumsum(rng.normal(0, 0.8, (N, NIMAGES)), axis=1)
    p['ph'] = np.exp(1j * true).astype(np.complex64)
    noise = np.exp(1j * rng.normal(0, 0.5, (N, NIMAGES - 1)))
    p['intf'] = (p['ph'][:, SEQ[:, 0]] * p['ph'][:, SEQ[:, 1]].conj() * noise).astype(np.complex64)
    jumps = rng.integers(-1, 2, (N, len(HOP3))) * (rng.random((N, len(HOP3))) < 0.1)      # loops that do not close
    p['unw'] = (true[:, HOP3[:, 0]] - true[:, HOP3[:, 1]] + 2 * np.pi * jumps).astype(np.float32)
    p['disp'] = (5 * true - 5 * true[:, :1]).astype(np.float32)
    p['disp'][40] = np.nan                                    # no value
    p['disp'][50, 4] = np.nan                                 # no value in one image
    p['mask'] = rng.random(N) < 0.4
    return p


def atmosphere():
    """fields of ERA5 of the two hours around every image"""
    rng = np.random.default_rng(4)
    hours = [datetime.datetime.strptime(d, '%Y%m%d') + datetime.timedelta(hours=h) for d in DATES for h in (5, 6)]
    shape = (len(hours), len(LEVELS), len(GRID_LAT), len(GRID_LON))
    z = (-9.80665 * 7500 * np.log(LEVELS / 1.013e5))[:, None, None] * rng.uniform(0.99, 1.01, shape)
    t = np.linspace(220, 290, len(LEVELS))[:, None, None] * rng.uniform(0.99, 1.01, shape)
    q = np.linspace(1e-5, 1e-2, len(LEVELS))[:, None, None] * rng.uniform(0.5, 1.5, shape)
    return dict(era5_times=hours, pressure=LEVELS, grid_lon=GRID_LON, grid_lat=GRID_LAT, geopotential=z, temperature=t,
                specific_humidity=q)


def zenith_maps():
    ztd = np.random.default_rng(5).uniform(2.1, 2.4, (NIMAGES, 40, 50)).astype(np.float32)
    ztd[:, 10:20, 10:20] = 0                                  # the sea
    return ztd, np.linspace(13.95, 14.35, 50), np.linspace(41.05, 40.65, 40)


def electron_maps():
    start = datetime.datetime.strptime(DATES[0], '%Y%m%d')
    times = [start + datetime.timedelta(days=12 * k, hours=h) for k in range(NIMAGES) for h in (4, 6)]
    tec = np.random.default_rng(6).uniform(5, 40, (len(times), 71, 73)).astype(np.float32)
    return dict(tec=tec, tec_times=times, tec_lat=np.arange(87.5, -87.6, -2.5), tec_lon=np.arange(-180, 180.1, 5))


def orbits():
    """circular orbits in the earth fixed frame that pass the points, 300 m apart at most"""
    t = np.arange(0.0, 161.0, 10.0)
    lon0, w = np.radians(8.0), 7.5e3 / 7.07e6
    u = np.radians(40.8) + w * (t - 80)
    r = 7.07e6 + np.random.default_rng(7).uniform(-300, 300, NIMAGES)[:, None]
    unit = np.stack([np.cos(u) * np.cos(lon0), np.cos(u) * np.sin(lon0), np.sin(u)], -1)
    tangent = np.stack([-np.sin(u) * np.cos(lon0), -np.sin(u) * np.sin(lon0), np.cos(u)], -1) * w
    return np.tile(t, (NIMAGES, 1)), r[:, :, None] * unit, r[:, :, None] * tangent


# name -> (function of the arrays of the points, names of these arrays, absolute tolerance)
FUNCTIONS = {
    'pc_su_dem_error': (lambda *a: mr.pc_su_dem_error(*a, WAVELENGTH, SEQ, 60.0),
                        ('intf', 'ph', 'bperp', 'slant_range', 'theta'), 1e-3),
    'pc_reference': (mr.pc_reference, ('disp', 'mask'), 1e-5),
    'pc_disp': (lambda a: mr.pc_disp(a, WAVELENGTH), ('disp',), 1e-5),
    'pc_sc_dem_error': (lambda *a: mr.pc_sc_dem_error(*a, DATES), ('disp', 'bperp', 'slant_range', 'theta'), 1e-4),
    'pc_velocity': (lambda a: mr.pc_velocity(a, DATES, DATES[2:3], [1.0]), ('disp',), 1e-3),
    'era5_zenith_delay': (lambda *a: mr.era5_zenith_delay(*a, *[v if k < 3 else v[0] for k, v in enumerate(
        list(atmosphere().values())[1:])]), ('lon', 'lat', 'hgt'), 1e-9),
    'pc_tropo_era5': (lambda *a: mr.pc_tropo_era5(*a, TIMES, 47.0, **atmosphere()), ('lon', 'lat', 'hgt', 'theta'), 1e-4),
    'pc_tropo_gacos': (lambda *a: mr.pc_tropo_gacos(*a, *zenith_maps()), ('lon', 'lat', 'theta'), 1e-4),
    'pc_tropo_powerlaw': (lambda d, h, m: mr.pc_tropo_powerlaw(d, h, 47.0, m), ('disp', 'hgt', 'mask'), 1e-4),
    'solid_tide': (lambda *a: mr.solid_tide(*a, TIMES[1]), ('lon', 'lat'), 1e-12),
    'pc_solid_tide': (lambda *a: mr.pc_solid_tide(*a, TIMES, 2), ('lon', 'lat', 'theta', 'phi'), 1e-4),
    'pierce_point': (mr.pierce_point, ('lon', 'lat', 'theta', 'phi'), 1e-9),
    'ionex_vtec': (lambda *a: mr.ionex_vtec(*a, TIMES[1], **electron_maps()), ('lon', 'lat'), 1e-9),
    'pc_iono_tec': (lambda *a: mr.pc_iono_tec(*a, TIMES, WAVELENGTH, **electron_maps()),
                    ('lon', 'lat', 'theta', 'phi'), 1e-4),
    'bperp': (lambda *a: bperp(*a, *orbits(), ref=1), ('lon', 'lat', 'hgt'), 1e-4),
    'slant_range': (lambda *a: slant_range(*a, *(o[1] for o in orbits())), ('lon', 'lat', 'hgt'), 1e-7),
    'look_vector': (lambda *a: look_vector(*a, *(o[1] for o in orbits())), ('lon', 'lat', 'hgt'), 1e-11),
}


# name -> the reference image of the call above, where the result is 0
REFERENCE = {'pc_tropo_era5': 0, 'pc_tropo_gacos': 0, 'pc_solid_tide': 2, 'pc_iono_tec': 0, 'bperp': 1}


def as_tuple(x):
    return x if isinstance(x, tuple) else (x,)


@pytest.mark.gpu
@pytest.mark.parametrize('name', FUNCTIONS)
def test_function_gpu(name):
    import cupy as cp
    f, names, atol = FUNCTIONS[name]
    p = points()
    expected = as_tuple(f(*[p[k] for k in names]))
    assert any(np.isfinite(e).any() and np.ptp(e[np.isfinite(e)]) > 0 for e in expected)
    result = as_tuple(f(*[cp.asarray(p[k]) for k in names]))
    assert isinstance(result[0], cp.ndarray) and len(result) == len(expected)
    for r, e in zip(result, expected):
        assert r.dtype == e.dtype
        np.testing.assert_allclose(cp.asnumpy(r), e, rtol=1e-5, atol=atol, equal_nan=True)
    if name in REFERENCE:                                     # exactly 0 in the reference image, not 1e-14
        column = cp.asnumpy(result[0])[:, REFERENCE[name]]
        assert (column[np.isfinite(column)] == 0).all() and np.isfinite(column).any()
    # the other arrays follow the first one to the GPU, and no points are no problem
    if name not in ('pc_su_dem_error', 'pc_reference', 'pc_sc_dem_error'):
        mixed = as_tuple(f(cp.asarray(p[names[0]]), *[p[k] for k in names[1:]]))
        np.testing.assert_array_equal(cp.asnumpy(mixed[0]), cp.asnumpy(result[0]))
    if name not in ('pc_reference', 'pc_tropo_powerlaw'):
        empty = as_tuple(f(*[cp.asarray(p[k][:0]) for k in names]))
        assert empty[0].shape == (0, *expected[0].shape[1:])


@pytest.mark.gpu
def test_pc_su_dem_error_in_batches_gpu(monkeypatch):
    import cupy as cp
    from moraine.api import pqm
    f, names, _ = FUNCTIONS['pc_su_dem_error']
    a = [cp.asarray(points()[k]) for k in names]
    whole = f(*a)
    monkeypatch.setattr(pqm, '_WORK_BYTES', 100 * 56 * len(SEQ))         # 100 points at a time
    for r, e in zip(f(*a), whole):
        np.testing.assert_array_equal(cp.asnumpy(r), cp.asnumpy(e))


@pytest.mark.gpu
@pytest.mark.parametrize('batch', [None, 64])
def test_unwrap_correct_closure_pc_gpu(batch, monkeypatch):
    import cupy as cp
    from moraine.api.unwrap import closure
    p = points()
    rng = np.random.default_rng(8)
    y, x = np.divmod(rng.choice(1000 * 1000, N, replace=False), 1000)      # unique pixels
    expected = mr.unwrap_correct_closure_pc(x, y, p['ph'], p['unw'], HOP3, ref=2)
    assert (expected[1] > 0).mean() > 0.5 and (expected[2] > 0).mean() > 0.5
    if batch:
        monkeypatch.setattr(closure, '_WORK_BYTES', batch * (12 * len(HOP3) + 28 * NIMAGES))
    result = mr.unwrap_correct_closure_pc(x, y, cp.asarray(p['ph']), cp.asarray(p['unw']), HOP3, ref=2)
    assert all(isinstance(r, cp.ndarray) for r in result[:3])
    np.testing.assert_allclose(cp.asnumpy(result[0]), expected[0], rtol=1e-6, atol=1e-5)
    for r, e in zip(result[1:], expected[1:]):
        np.testing.assert_array_equal(cp.asnumpy(r), e)
    with pytest.raises(ValueError, match='does not rewrap'):
        mr.unwrap_correct_closure_pc(x, y, cp.asarray(p['ph']), cp.asarray(p['unw'] + 1), HOP3)


# ---------------------------------------------------------------- commands

def _files(tmp_path):
    """the files of the commands: the arrays of `points`, ERA5 and GACOS files"""
    from moraine.cli.tropo import _era5_path, _write_era5
    p = points()
    paths = {k: write_zarr(tmp_path / f'{k}.zarr', v, (300, 1) if v.ndim == 2 else (300,)) for k, v in p.items()}
    rng = np.random.default_rng(9)
    gix = np.stack(np.unravel_index(np.sort(rng.choice(60 * 60, N, replace=False)), (60, 60)), -1).astype(np.int32)
    paths['gix'] = write_zarr(tmp_path / 'gix.zarr', gix, (300, 1))
    a = atmosphere()
    (tmp_path / 'era5').mkdir()
    for k, h in enumerate(a['era5_times']):
        _write_era5(_era5_path(tmp_path / 'era5', h), h, LEVELS, GRID_LAT, GRID_LON, a['geopotential'][k],
                    a['temperature'][k], a['specific_humidity'][k])
    paths['era5'] = str(tmp_path / 'era5')
    ztd, lon, lat = zenith_maps()
    (tmp_path / 'gacos').mkdir()
    for d, m in zip(DATES, ztd):
        m.astype('<f4').tofile(tmp_path / 'gacos' / f'{d}.ztd')
        (tmp_path / 'gacos' / f'{d}.ztd.rsc').write_text(
            f'WIDTH {lon.size}\nFILE_LENGTH {lat.size}\nX_FIRST {lon[0]}\nY_FIRST {lat[0]}\nX_STEP {lon[1] - lon[0]}\n'
            f'Y_STEP {lat[1] - lat[0]}\n')
    paths['gacos'] = str(tmp_path / 'gacos')
    return paths


def _commands(p, o):
    """command name -> its call with the files p, outputs o(name); pc_iono_tec and load_gamma_* are in test_iono.py
    and test_cli_load.py"""
    import moraine.cli as mc
    return {
        'pc_su_dem_error': lambda **kw: mc.pc_su_dem_error(
            p['intf'], p['ph'], p['bperp'], p['slant_range'], p['theta'], o('dh'), o('t_coh'), WAVELENGTH, SEQ,
            out=o('su_ph'), max_dh=60, **kw),
        'pc_reference': lambda **kw: mc.pc_reference(p['disp'], o('ref'), ref_mask=p['mask'], ref_value=o('value'), **kw),
        'pc_disp': lambda **kw: mc.pc_disp(p['disp'], o('disp'), WAVELENGTH, **kw),
        'pc_sc_dem_error': lambda **kw: mc.pc_sc_dem_error(p['disp'], p['bperp'], p['slant_range'], p['theta'],
                                                           o('sc_dh'), o('sc_disp'), DATES, **kw),
        'pc_velocity': lambda **kw: mc.pc_velocity(
            p['disp'], o('v'), o('v_std'), DATES, rms=o('rms'), image_rms=o('image_rms'), coef=o('coef'),
            mask=p['mask'], exclude=DATES[2:3], periods=[1.0], **kw),
        'pc_tropo_era5': lambda **kw: mc.pc_tropo_era5(p['era5'], p['lon'], p['lat'], p['hgt'], p['theta'], o('era5'),
                                                       TIMES, 47.0, **kw),
        'pc_tropo_gacos': lambda **kw: mc.pc_tropo_gacos(p['gacos'], p['lon'], p['lat'], p['theta'], o('gacos'), DATES,
                                                         **kw),
        'pc_tropo_powerlaw': lambda **kw: mc.pc_tropo_powerlaw(p['disp'], p['hgt'], o('power'), 47.0, mask=p['mask'],
                                                               k=o('k'), **kw),
        'pc_solid_tide': lambda **kw: mc.pc_solid_tide(p['lon'], p['lat'], p['theta'], p['phi'], o('tide'), TIMES, **kw),
        'unwrap_correct_closure_pc': lambda **kw: mc.unwrap_correct_closure_pc(
            p['gix'], p['ph'], p['unw'], HOP3, o('ts'), 10.0, 10.0, misclosure_fraction=o('mis'),
            change_fraction=o('change'), region=o('region'), **kw),
    }


@pytest.mark.gpu
@pytest.mark.slow
def test_commands_gpu(tmp_path):
    pytest.importorskip('h5py')
    p = _files(tmp_path)
    results = {}
    for where, kw in (('cpu', {}), ('gpu', dict(cuda=True))):
        (tmp_path / where).mkdir()
        names = []

        def o(name):
            names.append(name)
            return str(tmp_path / where / f'{name}.zarr')
        for name, run in _commands(p, o).items():
            run(**kw)
        results[where] = {n: read_zarr(tmp_path / where / f'{n}.zarr') for n in names}
    assert len(results['cpu']) == 22
    for n, e in results['cpu'].items():
        assert results['gpu'][n].dtype == e.dtype
        np.testing.assert_allclose(results['gpu'][n], e, rtol=1e-4, atol=1e-3, equal_nan=True, err_msg=n)
