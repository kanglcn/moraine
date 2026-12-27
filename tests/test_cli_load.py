"""Loading GAMMA results. Needs the GAMMA software on PATH and the sample GAMMA output."""
import datetime
import os
import tomllib
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

import moraine.cli as mc
from moraine.api.utils_ import ArgumentError
from moraine.command import main
from conftest import data_path, need_gamma, write_zarr, json_out

NLINES, WIDTH, NIMAGES, REF = 2500, 1834, 17, '20220620'


@pytest.fixture(scope='module')
def gamma():
    need_gamma('mkgrid', 'pt2geo', 'base_calc', 'geocode', 'phase_sim_orb', 'create_offset')
    return data_path('gamma')


@pytest.fixture(scope='module')
def coordinates(gamma, tmp_path_factory):
    """lat / lon / hgt rasters of the sample (load-gamma-lat-lon-hgt), made once for the tests of this module"""
    tmp_path, g = tmp_path_factory.mktemp('coordinates'), gamma / 'geocoding'
    rasters = [str(tmp_path / f) for f in ('lat.zarr', 'lon.zarr', 'hgt.zarr')]
    mc.load_gamma_lat_lon_hgt(str(g / '20210802.diff_par'), str(gamma / 'rslc' / f'{REF}.rslc.par'),
                              str(gamma / 'DEM' / 'dem_seg_par'), str(g / '20210802.hgt'), str(tmp_path / 'scratch'),
                              *rasters)
    return rasters


def test_load_gamma_range(gamma, tmp_path):
    mc.load_gamma_range(str(gamma / 'rslc' / f'{REF}.rslc.par'), str(tmp_path / 'range.zarr'))
    r = zarr.open(str(tmp_path / 'range.zarr'), mode='r')[:]
    assert r.shape == (NLINES, WIDTH)
    assert np.all(np.diff(r, axis=1) > 0)          # slant range increases with the range index


def test_load_gamma_metadata(gamma, coordinates, tmp_path):
    mc.load_gamma_metadata(str(gamma / 'rslc'), str(gamma / 'DEM' / 'dem_seg_par'), REF, *coordinates,
                           str(tmp_path / 'meta.toml'))
    meta = tomllib.loads((tmp_path / 'meta.toml').read_text())   # standard TOML: the times are date-times
    assert len(meta['dates']) == NIMAGES
    assert REF in meta['dates']
    times = meta['times']                    # UTC time of the centre line of every image
    assert len(times) == NIMAGES
    assert all(t.utcoffset() == datetime.timedelta(0) for t in times)
    assert [f'{t:%Y%m%d}' for t in times] == meta['dates']
    # 20220620.rslc.par: date 2022 6 20, center_time 33883.591635 s
    utc = datetime.timezone.utc
    assert times[meta['dates'].index(REF)] == datetime.datetime(2022, 6, 20, 9, 24, 43, 591635, tzinfo=utc)


def test_read_gamma_center_time(tmp_path):
    """The day of `date` plus `center_time`; the time that `date` has for Sentinel-1 (the start of the original
    product) is not that of the image."""
    from moraine.cli.load import _read_gamma_center_time
    par = tmp_path / '20200707.rslc.par'
    par.write_text('date:      2020 07 07 05 12 21.23730\nstart_time:             18742.918742   s\n'
                   'center_time:            18743.925965   s\n')
    utc = datetime.timezone.utc
    assert _read_gamma_center_time(par) == datetime.datetime(2020, 7, 7, 5, 12, 23, 925965, tzinfo=utc)
    par.write_text('date:      2020 07 07 05 12 21.23730\n')
    with pytest.raises(ValueError, match='center_time'):
        _read_gamma_center_time(par)


def test_read_gamma_par(tmp_path):
    """A key is the whole text before the colon of a line: other keys containing it and values naming it do not
    count."""
    from moraine.cli.load import _read_gamma_par, _rdc_width_nlines, _geo_width_nlines
    image = tmp_path / 'image.par'
    image.write_text('Gamma Interferometric SAR Processor (ISP) - Image Parameter File\n\ntitle:  range_samples: 5\n'
                     'range_samples:   1834\nazimuth_lines:   2500\noffset_estimation_range_samples:   32\n'
                     'map_azimuth_lines:   0\n')
    assert _read_gamma_par(image) == {'title': ['range_samples:', '5'], 'range_samples': ['1834'],
                                      'azimuth_lines': ['2500'], 'offset_estimation_range_samples': ['32'],
                                      'map_azimuth_lines': ['0']}
    assert _rdc_width_nlines(image) == (1834, 2500)
    dem = tmp_path / 'dem_par'
    dem.write_text('Gamma DIFF&GEO DEM/MAP parameter file\ntitle: width\nwidth:   5741\nnlines:   3223\nmap_width:   12\n')
    assert _geo_width_nlines(dem) == (5741, 3223)


def test_load_gamma_lat_lon_hgt(gamma, tmp_path):
    g = gamma / 'geocoding'
    out = [str(tmp_path / f) for f in ('lat.zarr', 'lon.zarr', 'hgt.zarr')]
    mc.load_gamma_lat_lon_hgt(str(g / '20210802.diff_par'), str(gamma / 'rslc' / f'{REF}.rslc.par'),
                              str(gamma / 'DEM' / 'dem_seg_par'), str(g / '20210802.hgt'), str(tmp_path / 'scratch'), *out)
    lat, lon = zarr.open(out[0], mode='r')[:], zarr.open(out[1], mode='r')[:]
    assert lat.shape == lon.shape == (NLINES, WIDTH)
    assert np.nanmin(lat) >= -90 and np.nanmax(lat) <= 90 and np.nanmin(lon) >= -180 and np.nanmax(lon) <= 360


def test_load_gamma_look_vector(gamma, coordinates, tmp_path):
    """The look vector is that of GAMMA (`look_vector` in map geometry, `geocode` to radar geometry) from the same
    orbit. GAMMA's files of the sample are of 20210802, the date of the geocoding, so the par file of 20210802 is given
    here: 0.0083 mrad (elevation) and 0.0013 mrad (orientation) apart in the median, 0.14 and 0.014 mrad at 99 %, the
    most on steep slopes, where `geocode` interpolates between posts of the DEM of very different heights. From the
    orbit of the reference (20220620, B_perp 97.6 m away) the elevation is 0.12 mrad larger in the median. It is nan
    where the coordinates are."""
    from moraine.api.utils_.gamma_io import read_gamma_image
    from moraine.cli.load import _geo_width_nlines
    g = gamma / 'geocoding'
    out = [str(tmp_path / f) for f in ('theta.zarr', 'phi.zarr')]
    mc.load_gamma_look_vector(str(gamma / 'rslc' / '20210802.rslc.par'), *coordinates, *out)
    geo_width = _geo_width_nlines(gamma / 'DEM' / 'dem_seg_par')[0]
    no_coordinates = np.isnan(zarr.open(coordinates[0], mode='r')[:])
    for name, path, p50, p99 in (('lv_theta', out[0], 0.02e-3, 0.2e-3), ('lv_phi', out[1], 0.005e-3, 0.03e-3)):
        z = zarr.open(path, mode='r')
        assert z.shape == (NLINES, WIDTH) and z.dtype == np.float32
        new = z[:]
        np.testing.assert_array_equal(np.isnan(new), no_coordinates)
        assert os.system(f'geocode {g / f"20210802.lt_fine"} {g / f"20210802.{name}"} {geo_width} {tmp_path / name} '
                         f'{WIDTH} {NLINES} > {tmp_path / "gamma.log"} 2>&1') == 0
        d = np.abs(new - read_gamma_image(str(tmp_path / name), WIDTH, dtype='float'))
        d = d[np.isfinite(d)]
        assert d.size > 0.9*new.size
        assert np.median(d) < p50 and np.percentile(d, 99) < p99, (name, np.median(d), np.percentile(d, 99))


@pytest.mark.slow
def test_load_gamma_flatten_rslc(gamma, tmp_path):
    """The flattened images are those of GAMMA's `phase_sim_orb`, rslc exp(i sim_orb), besides one phase per image: at
    most 0.0165 rad apart, from the 3 range pixels and 2 lines between the pixel positions of `phase_sim_orb` and those
    of the geocoding (load-gamma-lat-lon-hgt)"""
    from moraine.api.utils_.gamma_io import read_gamma_image
    sim_orb, g = data_path('gamma', 'sim_orb'), gamma / 'geocoding'
    rasters = [str(tmp_path / f) for f in ('lat.zarr', 'lon.zarr', 'hgt.zarr')]
    mc.load_gamma_lat_lon_hgt(str(g / '20210802.diff_par'), str(gamma / 'rslc' / f'{REF}.rslc.par'),
                              str(gamma / 'DEM' / 'dem_seg_par'), str(g / '20210802.hgt'), str(tmp_path / 'scratch'),
                              *rasters)
    mc.load_gamma_flatten_rslc(str(gamma / 'rslc'), REF, *rasters, str(tmp_path / 'rslc.zarr'))
    z = zarr.open(str(tmp_path / 'rslc.zarr'), mode='r')
    assert z.shape == (NLINES, WIDTH, NIMAGES) and z.chunks == (1000, 1000, 1) and z.dtype == np.complex64
    for k, file in enumerate(sorted((gamma / 'rslc').glob('*.rslc'))):
        flat, slc = z[:, :, k], read_gamma_image(str(file), WIDTH, dtype='fcomplex')
        expected = slc*np.exp(1j*read_gamma_image(str(sim_orb / f'{REF}_{file.stem}.sim_orb'), WIDTH, dtype='float'))
        ok = np.isfinite(expected)
        np.testing.assert_array_equal(np.isfinite(flat), ok)
        assert ok.mean() > 0.9
        d = flat[ok].astype(np.complex128)*expected[ok].conj()
        assert np.abs(np.angle(d*np.exp(-1j*np.angle(d.sum())))).max() < 0.0165, file.stem
        np.testing.assert_allclose(np.abs(flat[ok]), np.abs(slc[ok]), rtol=1e-6)
        if file.stem == REF:
            np.testing.assert_array_equal(flat[ok], slc[ok])


# flattening and perpendicular baseline: synthetic GAMMA files with straight orbits along z (no GAMMA needed)
_DATES = ['20200101', '20200113', '20200125']
_NL, _W, _FREQ = 20, 30, 5.405e9


def _write_par(path, nlines, width, t0, pos, vel, dt=10.0):
    lines = [f'range_samples:   {width}', f'azimuth_lines:   {nlines}', f'radar_frequency:   {_FREQ!r}   Hz', f'number_of_state_vectors:   {len(pos)}',
             f'time_of_first_state_vector:   {float(t0)!r}   s', f'state_vector_interval:   {float(dt)!r}   s']
    for k, (p, v) in enumerate(zip(pos, vel), 1):
        lines.append(f'state_vector_position_{k}:  {float(p[0])!r}  {float(p[1])!r}  {float(p[2])!r}   m   m   m')
        lines.append(f'state_vector_velocity_{k}:  {float(v[0])!r}  {float(v[1])!r}  {float(v[2])!r}   m/s m/s m/s')
    path.write_text('\n'.join(lines) + '\n')


def _synthetic_gamma(tmp_path, n_sv=(15, 15, 15)):
    """rslc directory of 3 images with straight orbits along z, and lat / lon / hgt rasters chunked (8, 16)"""
    rslc_dir = tmp_path / 'rslc'
    rslc_dir.mkdir()
    a, h, v = 6378137.0, 700e3, 7000.0
    orbits = []
    offsets = [(0.0, 0.0, 18000.0), (40.0, 150.0, 18010.5), (-25.0, -80.0, 17990.0)]   # x, y (m), first time (s)
    for date, (dx, dy, t0), n in zip(_DATES, offsets, n_sv):
        t = np.arange(n)*10.0
        pos = np.stack([np.full(n, a + h + dx), np.full(n, dy), v*(t - 70.0)], -1)
        vel = np.tile([0.0, 0.0, v], (n, 1))
        (rslc_dir / f'{date}.rslc').write_bytes(b'')
        _write_par(rslc_dir / f'{date}.rslc.par', _NL, _W, t0, pos, vel)
        orbits.append((t0 + t, pos, vel))
    lat, lon = np.meshgrid(np.linspace(-0.5, 0.5, _NL), np.linspace(3.0, 5.0, _W), indexing='ij')
    lat[3, 4] = np.nan
    hgt = np.random.default_rng(0).uniform(0, 1500, (_NL, _W)).astype(np.float32)
    rasters = []
    for name, x in (('lat', lat), ('lon', lon), ('hgt', hgt)):
        rasters.append(write_zarr(tmp_path / f'{name}.zarr', x, (8, 16)))
    return rslc_dir, rasters, orbits


def _synthetic_rslc(rslc_dir, rasters, orbits):
    """write the images of one scatterer per pixel, whose phase is that of its range: the straight orbits along z see a
    point at its z, so the range is the distance in the x-y plane; return the reflectivity of the scatterers"""
    from moraine.api.utils_.orbit import _geodetic_to_ecef
    lat, lon, hgt = (zarr.open(r, mode='r')[:].astype(np.float64) for r in rasters)
    P = np.array([[_geodetic_to_ecef(*p)[:3] for p in zip(*line)] for line in zip(lon, lat, hgt)])
    rng = np.random.default_rng(1)
    s = rng.uniform(0.1, 2, (_NL, _W))*np.exp(1j*rng.uniform(-np.pi, np.pi, (_NL, _W)))
    lam = 299792458.0/_FREQ
    for date, (_, pos, _) in zip(_DATES, orbits):
        R = np.hypot(P[:, :, 0] - pos[0, 0], P[:, :, 1] - pos[0, 1])
        slc = np.nan_to_num(s*np.exp(-4j*np.pi/lam*R))
        slc[5, 6 + int(date[-1])] = 0                                                  # no data
        slc.astype('>c8').tofile(rslc_dir / f'{date}.rslc')
    return s


def test_load_gamma_flatten_rslc_synthetic(tmp_path, gpu):
    """Flattened, the images have the phase of the reference image: the interferograms of a scene without change are 0"""
    rslc_dir, rasters, orbits = _synthetic_gamma(tmp_path, n_sv=(15, 14, 15))   # any number of state vectors per image
    s = _synthetic_rslc(rslc_dir, rasters, orbits)
    mc.load_gamma_flatten_rslc(str(rslc_dir), '20200113', *rasters, str(tmp_path / 'rslc.zarr'), chunks=(7, 11), cuda=gpu)
    z = zarr.open(str(tmp_path / 'rslc.zarr'), mode='r')
    assert z.shape == (_NL, _W, 3) and z.chunks == (7, 11, 1) and z.dtype == np.complex64
    out, ref = z[:], np.fromfile(rslc_dir / '20200113.rslc', '>c8').reshape(_NL, _W)
    nan = np.zeros((_NL, _W, 3), bool)
    nan[3, 4] = True                                                                  # no coordinates
    for k, date in enumerate(_DATES):
        nan[5, 6 + int(date[-1]), k] = True
    np.testing.assert_array_equal(np.isnan(out), nan)
    np.testing.assert_array_equal(out[:, :, 1][~nan[:, :, 1]], ref[~nan[:, :, 1]])    # the reference is not changed
    for k in (0, 2):
        intf = (out[:, :, k]*ref.conj())[~nan[:, :, 1] & ~nan[:, :, k]]
        np.testing.assert_allclose(intf, (np.abs(s)**2)[~nan[:, :, 1] & ~nan[:, :, k]], rtol=1e-5, atol=1e-5)


def test_load_gamma_flatten_rslc_errors(tmp_path):
    """wrong inputs are found before the output is made"""
    rslc_dir, rasters, orbits = _synthetic_gamma(tmp_path)
    out = tmp_path / 'rslc.zarr'
    zarr.open(str(tmp_path / 'bad.zarr'), mode='w', shape=(3, 3), dtype=np.float32)
    with pytest.raises(ArgumentError, match=r'hgt_zarr .* has the shape \(3, 3\), the images \(20, 30\)'):
        mc.load_gamma_flatten_rslc(str(rslc_dir), '20200113', *rasters[:2], str(tmp_path / 'bad.zarr'), str(out))
    _write_par(rslc_dir / '20200125.rslc.par', _NL, _W + 1, *orbits[2][0][:1], *orbits[2][1:])
    with pytest.raises(ValueError, match='20200125.rslc.par: the image has not the size of the reference'):
        mc.load_gamma_flatten_rslc(str(rslc_dir), '20200113', *rasters, str(out))
    assert not out.exists()


def test_load_gamma_bperp_synthetic(tmp_path, gpu):
    from moraine.api.utils_.orbit import bperp
    rslc_dir, rasters, orbits = _synthetic_gamma(tmp_path)
    mc.load_gamma_bperp(str(rslc_dir), '20200113', *rasters, str(tmp_path / 'bperp.zarr'), cuda=gpu)
    out = zarr.open(str(tmp_path / 'bperp.zarr'), mode='r')
    assert out.shape == (_NL, _W, 3) and out.chunks == (8, 16, 1) and out.dtype == np.float32
    lat, lon, hgt = (zarr.open(r, mode='r')[:] for r in rasters)
    t, pos, vel = (np.stack(a) for a in zip(*orbits))
    np.testing.assert_allclose(out[:], bperp(lon, lat, hgt, t, pos, vel, ref=1), rtol=0, atol=1e-4 if gpu else 0)
    assert (out[:, :, 1][~np.isnan(lat)] == 0).all() and np.isnan(out[3, 4]).all()
    assert np.isfinite(out[:, :, 0][~np.isnan(lat)]).all()


def test_load_gamma_bperp_errors(tmp_path):
    rslc_dir, rasters, _ = _synthetic_gamma(tmp_path)
    with pytest.raises(ArgumentError, match='not a date'):
        mc.load_gamma_bperp(str(rslc_dir), '20200102', *rasters, str(tmp_path / 'b.zarr'))
    zarr.open(str(tmp_path / 'bad.zarr'), mode='w', shape=(3, 3), dtype=np.float32)
    with pytest.raises(ArgumentError, match='shape'):
        mc.load_gamma_bperp(str(rslc_dir), '20200113', rasters[0], rasters[1], str(tmp_path / 'bad.zarr'),
                            str(tmp_path / 'b.zarr'))
    other = tmp_path / 'other'
    other.mkdir()
    rslc_dir, rasters, _ = _synthetic_gamma(other, n_sv=(15, 14, 15))
    with pytest.raises(ValueError, match='different numbers of orbit state vectors'):
        mc.load_gamma_bperp(str(rslc_dir), '20200113', *rasters, str(other / 'b.zarr'))


def test_load_gamma_look_vector_synthetic(tmp_path, gpu):
    """the look vector of every pixel from the orbit of the par file, nan where a pixel has no coordinates"""
    from moraine.api.utils_.orbit import look_vector
    rslc_dir, rasters, orbits = _synthetic_gamma(tmp_path)
    out = [str(tmp_path / f) for f in ('theta.zarr', 'phi.zarr')]
    mc.load_gamma_look_vector(str(rslc_dir / '20200113.rslc.par'), *rasters, *out, cuda=gpu)
    lat, lon, hgt = (zarr.open(r, mode='r')[:] for r in rasters)
    for z, expected in zip((zarr.open(o, mode='r') for o in out), look_vector(lon, lat, hgt, *orbits[1])):
        assert z.shape == (_NL, _W) and z.chunks == (8, 16) and z.dtype == np.float32
        np.testing.assert_array_equal(np.isnan(z[:]), np.isnan(lat))
        np.testing.assert_allclose(z[:], expected.astype(np.float32), rtol=0, atol=1e-6 if gpu else 0)
    theta = zarr.open(out[0], mode='r')[:]
    assert np.nanmin(theta) > 0.5 and np.nanmax(theta) < np.pi/2     # the satellite is up, at x > the points
    zarr.open(str(tmp_path / 'bad.zarr'), mode='w', shape=(3, 3), dtype=np.float32)
    with pytest.raises(ArgumentError, match=r'hgt_zarr .* has the shape \(3, 3\), the images \(20, 30\)'):
        mc.load_gamma_look_vector(str(rslc_dir / '20200113.rslc.par'), *rasters[:2], str(tmp_path / 'bad.zarr'), *out)


def _synthetic_metadata(rslc_dir, tmp_path):
    """add what load-gamma-metadata reads to the par files of `_synthetic_gamma`, and write a DEM par file"""
    for par in rslc_dir.glob('*.rslc.par'):
        par.write_text(par.read_text() + f'date:  {par.name[:4]} {par.name[4:6]} {par.name[6:8]}\n'
                                         'center_time:  18743.925965   s\nrange_pixel_spacing:  2.3   m\n'
                                         'azimuth_pixel_spacing:  14.0   m\n')
    dem_par = tmp_path / 'dem_par'
    dem_par.write_text('width:  100\nnlines:  50\ncorner_lat:  0.6   decimal degrees\n'
                       'corner_lon:  2.9   decimal degrees\npost_lat:  -0.025   decimal degrees\n'
                       'post_lon:  0.025   decimal degrees\n')
    return str(dem_par)


def test_load_gamma_metadata_baseline(tmp_path):
    """`perpendicular_baseline` is that of every image at the scene centre: the pixel of the centre line with
    coordinates nearest to the centre sample"""
    from moraine.api.utils_.orbit import bperp
    rslc_dir, rasters, orbits = _synthetic_gamma(tmp_path)
    dem_par = _synthetic_metadata(rslc_dir, tmp_path)
    lat, lon, hgt = (zarr.open(r, mode='r')[:] for r in rasters)
    t, pos, vel = (np.stack(a) for a in zip(*orbits))
    meta = tmp_path / 'meta.toml'
    for gap, x in ((None, _W//2), ((14, 17), 13), ((15, 17), 14)):   # centre sample 15 or the nearest with coordinates
        if gap is not None:
            lat = zarr.open(rasters[0], mode='r')[:]
            lat[_NL//2, gap[0]:gap[1]] = np.nan
            write_zarr(tmp_path / 'lat_gap.zarr', lat, (8, 16))
        coordinates = [rasters[0] if gap is None else str(tmp_path / 'lat_gap.zarr'), *rasters[1:]]
        mc.load_gamma_metadata(str(rslc_dir), dem_par, '20200113', *coordinates, str(meta))
        base = np.array(tomllib.loads(meta.read_text())['perpendicular_baseline'])
        y = _NL//2
        expected = bperp(lon[y, x:x+1], lat[y, x:x+1], hgt[y, x:x+1], t, pos, vel, ref=1)[0]
        np.testing.assert_allclose(base, expected, rtol=0, atol=1e-9)
        assert base[1] == 0 and np.abs(base[[0, 2]]).min() > 10
    lat[_NL//2] = np.nan
    write_zarr(tmp_path / 'lat_gap.zarr', lat, (8, 16))
    with pytest.raises(ValueError, match='no pixel of the centre line'):
        mc.load_gamma_metadata(str(rslc_dir), dem_par, '20200113', str(tmp_path / 'lat_gap.zarr'), *rasters[1:],
                               str(meta))


def test_reference_date_is_checked(tmp_path, capsys, monkeypatch):
    """load-gamma-flatten-rslc and load-gamma-metadata check that `reference` is a date of the images in `rslc_dir`,
    as load-gamma-bperp does, before they read the par files, run GAMMA or write anything: "reference 2020-01-13 is not
    a date of RSLC_DIR", an ArgumentError, on the command line a usage error (exit code 2). They failed with
    "ValueError: '2020-01-13' is not in list" (load-gamma-flatten-rslc) and with a FileNotFoundError of the par file of
    the reference (load-gamma-metadata), processing errors (exit code 1)."""
    rslc_dir, rasters, _ = _synthetic_gamma(tmp_path)
    for par in rslc_dir.glob('*.rslc.par'):          # the date and time of the image, for load-gamma-metadata
        par.write_text(par.read_text() + f'date:  {par.name[:4]} {par.name[4:6]} {par.name[6:8]}\n'
                                         'center_time:  18743.925965   s\n')
    monkeypatch.setattr(os, 'system', lambda command: pytest.fail(f'GAMMA is run: {command}'))
    rslc, meta = tmp_path / 'rslc.zarr', tmp_path / 'meta' / 'meta.toml'
    for reference in ('2020-01-13', '20200102'):
        error = f'reference {reference} is not a date of {rslc_dir}'
        with pytest.raises(ArgumentError, match=f'^{error}$'):
            mc.load_gamma_flatten_rslc(str(rslc_dir), reference, *rasters, str(rslc))
        with pytest.raises(ArgumentError, match=f'^{error}$'):
            mc.load_gamma_metadata(str(rslc_dir), str(tmp_path / 'dem_par'), reference, *rasters, str(meta))
        coordinates = [a for n, r in zip(('lat', 'lon', 'hgt'), rasters) for a in (f'--{n}_zarr', r)]
        for argv in (['load-gamma-flatten-rslc', *coordinates, '--rslc', str(rslc)],
                     ['load-gamma-metadata', '--dem_par', str(tmp_path / 'dem_par'), *coordinates, '--meta_file', str(meta)]):
            assert main([*argv, '--rslc_dir', str(rslc_dir), '--reference', reference, '--json', '-q']) == 2, argv
            assert json_out(capsys) == {'version': 1, 'ok': False, 'error': error}
        assert not rslc.exists() and not meta.parent.exists()


def test_load_gamma_bperp(gamma, coordinates, tmp_path, monkeypatch):
    """At the scene centre the perpendicular baselines are close to those of GAMMA's base_calc: same images, order,
    reference and sign. base_calc gives a scene centre model (3 cm from the exact baseline on the ellipsoid on this
    sample, whose state vectors are 60 s apart), and the centre pixel is 380 m above the ellipsoid, where the baseline
    differs by B_par h / (R sin(incidence)), another 6 cm. `perpendicular_baseline` of the metadata is the baseline
    at the centre pixel."""
    from moraine.cli.load import _fetch_slc_par_date
    monkeypatch.chdir(tmp_path)   # base_calc writes base.out / base_calc.log to the working directory
    mc.load_gamma_bperp(str(gamma / 'rslc'), REF, *coordinates, str(tmp_path / 'bperp.zarr'))
    mc.load_gamma_metadata(str(gamma / 'rslc'), str(gamma / 'DEM' / 'dem_seg_par'), REF, *coordinates,
                           str(tmp_path / 'meta.toml'))
    out = zarr.open(str(tmp_path / 'bperp.zarr'), mode='r')
    assert out.shape == (NLINES, WIDTH, NIMAGES)
    centre = out[NLINES//2, WIDTH//2]
    assert np.isfinite(centre).all()
    _, rslcs, pars = _fetch_slc_par_date(gamma / 'rslc')
    (tmp_path / 'slc_tab').write_text(''.join(f'{r}  {p}\n' for r, p in zip(rslcs, pars)))
    assert os.system(f'base_calc {tmp_path / "slc_tab"} {gamma / "rslc" / f"{REF}.rslc.par"} {tmp_path / "base"} '
                     f'{tmp_path / "itab"} - > {tmp_path / "gamma.log"} 2>&1') == 0
    base_calc = np.loadtxt(tmp_path / 'base', usecols=3, ndmin=1)          # column 4: B_perp (m)
    np.testing.assert_allclose(centre, base_calc, rtol=0, atol=0.2)
    base = np.array(tomllib.loads((tmp_path / 'meta.toml').read_text())['perpendicular_baseline'])
    np.testing.assert_allclose(base, centre, rtol=0, atol=1e-5)


@pytest.fixture(scope='module')
def sim_500(gamma, tmp_path_factory):
    """GAMMA's simulated phase (phase_sim_orb) of the image with the longest baseline at the heights of the DEM -+ 500
    m, with the lat / lon / hgt rasters and the perpendicular baselines of the 01 step at the pixel positions of
    phase_sim_orb: the range and time of the reference par at zero Doppler, as pt2geo places them with a diff_par
    without offsets"""
    from scipy.constants import speed_of_light
    from moraine.api.utils_.gamma_io import read_gamma_image, write_gamma_image
    from moraine.cli.load import _fetch_slc_par_date
    tmp_path = tmp_path_factory.mktemp('sim_500')
    g, rslc = gamma / 'geocoding', gamma / 'rslc'
    ref_par = rslc / f'{REF}.rslc.par'
    diff_par = tmp_path / 'diff_par'                  # the geocoding diff_par without its offsets
    with open(g / '20210802.diff_par') as f, open(diff_par, 'w') as out:
        for line in f:
            key, _, values = line.partition(':')
            if key in ('range_offset_polynomial', 'azimuth_offset_polynomial'):
                line = f'{key}:' + '  0.0'*len(values.split()) + '\n'
            out.write(line)
    rasters = [str(tmp_path / f) for f in ('lat.zarr', 'lon.zarr', 'hgt.zarr')]
    mc.load_gamma_lat_lon_hgt(str(diff_par), str(ref_par), str(gamma / 'DEM' / 'dem_seg_par'),
                              str(g / '20210802.hgt'), str(tmp_path / 'scratch'), *rasters)
    mc.load_gamma_bperp(str(rslc), REF, *rasters, str(tmp_path / 'bperp.zarr'))
    dates, _, pars = _fetch_slc_par_date(rslc)
    kr = dates.index(REF)
    b = zarr.open(str(tmp_path / 'bperp.zarr'), mode='r')
    j = int(np.nanargmax(np.abs(b[NLINES//2, WIDTH//2])))           # the image with the longest baseline
    par = rslc / f'{dates[j]}.rslc.par'
    hgt = read_gamma_image(str(g / '20210802.hgt'), WIDTH, dtype='float')
    assert os.system(f'create_offset {ref_par} {par} {tmp_path}/off 1 1 1 0 > {tmp_path}/gamma.log 2>&1') == 0
    sims = []
    for dh in (-500, 500):
        write_gamma_image((hgt + dh).astype(np.float32), str(tmp_path / 'hgt_dh'))
        assert os.system(f'phase_sim_orb {ref_par} {par} {tmp_path}/off {tmp_path}/hgt_dh {tmp_path}/sim {ref_par} '
                         f'- - 1 1 >> {tmp_path}/gamma.log 2>&1') == 0
        sims.append(read_gamma_image(str(tmp_path / 'sim'), WIDTH, dtype='float').astype(np.float64))
    lam = speed_of_light/float(next(l.split()[1] for l in open(ref_par) if l.startswith('radar_frequency')))
    bj = b[:, :, j]
    iy, ix = np.nonzero(np.isfinite(bj) & np.isfinite(sims[0]) & np.isfinite(sims[1]))
    pick = np.random.default_rng(0).choice(len(iy), 300, replace=False)
    return SimpleNamespace(tmp=tmp_path, ref_par=ref_par, rasters=rasters, pars=pars, kr=kr, j=j, bj=bj, sims=sims,
                           lam=lam, pixels=(iy[pick], ix[pick]))


@pytest.mark.slow
def test_load_gamma_bperp_phase_sim_orb(sim_500):
    """The perpendicular baseline is the height sensitivity of GAMMA's simulated phase (phase_sim_orb at the heights
    -+ 500 m): dphi/dh = -4 pi / lambda bperp / (rho_j up.n), rho_j the range of the satellite of the image, up.n the
    change of height per length on the range circle of the reference. phase_sim_orb places a pixel at the range and
    time of the reference par at zero Doppler, as pt2geo does with a diff_par without offsets; there they agree to
    3e-6, the error of the finite difference over 1000 m. At the positions of the 01 step, shifted by the offsets of
    the geocoding (-3.15 range pixels, -2.04 lines), they differ by 9e-5; a wrong sign, image or reference gives
    errors of order 1."""
    from moraine.api.utils_ import orbit
    from moraine.cli.load import _read_gamma_orbit
    s = sim_500
    lam, kr, j, bj, sims = s.lam, s.kr, s.j, s.bj, s.sims
    lat, lon, h = (zarr.open(x, mode='r')[:] for x in s.rasters)
    t, p, v = (np.stack(a) for a in zip(*(_read_gamma_orbit(x) for x in s.pars)))
    n_out = int(np.ceil((t[:, -1] - t[:, 0]).max()/orbit._STEP)) + 1
    t, p, v = (np.stack(a) for a in zip(*(orbit._resample(*o, n_out) for o in zip(t, p, v))))
    rel = []
    for y, x in zip(*s.pixels):
        P = np.array(orbit._geodetic_to_ecef(lon[y, x], lat[y, x], np.float64(h[y, x])))
        up, P = P[3:], P[:3]
        zr = orbit._zero_doppler(t[kr], p[kr], v[kr], *P)
        u = P - np.array(zr[1:4])
        n = np.cross(u, np.array(zr[4:7]))
        n *= np.sign(n @ up)/np.linalg.norm(n)
        rho_j = np.linalg.norm(P - np.array(orbit._zero_doppler(t[j], p[j], v[j], *P)[1:4]))
        k = -4*np.pi/lam*bj[y, x]/(rho_j*(up @ n))
        rel.append(((sims[1][y, x] - sims[0][y, x])/1000 - k)/abs(k))
    assert np.abs(rel).max() < 5e-6, (np.median(rel), np.abs(rel).max())


@pytest.mark.slow
def test_dem_error_phase_sim_orb(gamma, sim_500):
    """The DEM error term of `pc_sc_dem_error` is that of GAMMA's simulated phase. The flattened rslc of image j is
    rslc_j exp(i sim_j), sim_j from the DEM (`load-gamma-flatten-rslc`, as by phase_sim_orb), so a scatterer dh above the
    DEM shifts the phase of image j relative to the reference of the co-registration by -(sim_j(h + dh) - sim_j(h)).
    `pc_disp` of that phase must be c_j dh, c_j = 1000 B_perp / (R cos(theta)) mm per m (0 for the reference) with
    the slant range R of the reference and the elevation theta of the look vector of the 01 step. They agree to 2.8e-4
    at all pixels: R is the range of the reference, not that of image j, which differs by the parallel baseline (2.75e-4
    of R for the image with the longest baseline of the sample); a wrong sign gives -2."""
    import moraine as mr
    from moraine.api.ts import _mm_per_m
    s = sim_500
    mc.load_gamma_range(str(s.ref_par), str(s.tmp / 'range.zarr'))
    mc.load_gamma_look_vector(str(s.ref_par), *s.rasters, str(s.tmp / 'theta.zarr'), str(s.tmp / 'phi.zarr'))
    slant_range, theta = (zarr.open(str(s.tmp / f), mode='r')[:][s.pixels] for f in ('range.zarr', 'theta.zarr'))
    ok = np.isfinite(theta)                       # nan where a pixel has no coordinates
    assert ok.sum() > 250
    shift = -(s.sims[1] - s.sims[0])[s.pixels] / 1000               # radians per meter above the DEM
    disp = mr.pc_disp(shift, s.lam).astype(np.float64)               # mm per meter
    c = _mm_per_m(s.bj[s.pixels], slant_range, theta)
    rel = ((disp - c) / np.abs(c))[ok]
    assert np.abs(rel).max() < 2.8e-4, (np.median(rel), np.abs(rel).max())
