import math

import numpy as np
import pytest

from shinku.kosen import spectrum
from shinku.kosen.direct import Hits
from shinku.kosen.optics import Layer, Reflectivity, fresnel, parse_formula, refractive_index
from shinku.kosen.reflect import Surface, _Spectrum, reflect_light
from shinku.kosen.wall import Wall


def _invented_factors(_):
    e = np.geomspace(10.0, 3e4, 300)
    return e, np.full(300, 20.0), 20.0 * (e / 100.0) ** -1.5


def _constant(r):
    e, a = np.geomspace(1, 1e6, 10), np.geomspace(1e-6, np.pi / 2, 10)
    return Reflectivity(e, a, np.full((10, 10), r))


def _box(lx=1.0, ly=1.0, lz=1.0):
    v = np.array([[x, y, z] for x in (0, lx) for y in (0, ly) for z in (0, lz)], float)
    f = []
    for a, b, c, d in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4),
                       (1, 3, 7, 5)):
        f += [(a, b, c), (a, c, d)]
    return Wall(v, np.array(f))


def _hits(wall, o, d, power=1.0, photons=1e16, ec=5000.0, x=0.0):
    o, d = np.atleast_2d(o).astype(float), np.atleast_2d(d).astype(float)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    from shinku.kosen.scene import Scene
    h = Scene.from_wall(wall).trace(o, d)
    n = len(o)
    return Hits(triangle=h.prim, point=o + h.t[:, None] * d, direction=d,
                power=np.full(n, power), photons=np.full(n, photons),
                source=np.zeros(n, int), x=np.full(n, x), critical_energy=np.full(n, ec),
                cos_incidence=np.abs(np.einsum("ij,ij->i", d, h.normal)), object=h.object,
                tag=h.tag, u=h.u, v=h.v)


def test_fresnel_limits():
    lay = Layer("Cu", 8.96)
    e = np.array([500.0])
    d = refractive_index(lay, e, _invented_factors)
    # normal incidence: |delta / (2 - delta)|^2
    assert fresnel([d], [], e, np.pi / 2)[0] == pytest.approx(abs(d[0] / (2 - d[0])) ** 2)
    assert fresnel([d], [], e, 1e-7)[0] == pytest.approx(1.0, abs=1e-4)
    # a layer of the substrate's material changes nothing; a thick one hides the substrate
    c = refractive_index(Layer("C", 2.2), e, _invented_factors)
    a = 0.05
    assert fresnel([d, d], [5e-9], e, a)[0] == pytest.approx(fresnel([d], [], e, a)[0])
    assert fresnel([c, d], [1e-3], e, a)[0] == pytest.approx(fresnel([c], [], e, a)[0])
    assert parse_formula("Al2O3") == {"Al": 2.0, "O": 3.0}


def test_reflectivity_interpolation(tmp_path):
    lay = Layer("Cu", 8.96)
    r = Reflectivity.from_layers(lay, factors=_invented_factors)
    e, a = np.array([333.0, 4321.0]), np.array([0.013, 0.0021])
    d = refractive_index(lay, e, _invented_factors)
    assert np.allclose(r(e, a), fresnel([d], [], e, a), rtol=2e-3)
    assert r(100.0, 0.0) == 1.0
    p = tmp_path / "t.dat"
    p.write_text("&table\n energy_min = 100 ! eV\n energy_max = 200\n energy_delta = 100\n"
                 " angles = 0, 1, 90\n/\n&row ix_row = 1, p_reflect = 1.0, 0.8, 0.0 /\n"
                 "&row ix_row = 2, p_reflect = 1.0, 0.6, 0.0 /\n")
    t = Reflectivity.read_synrad3d(p)
    assert t(150.0, math.radians(1)) == pytest.approx(0.7, abs=2e-3)
    assert t(100.0, math.radians(0.5)) == pytest.approx(0.9, abs=1e-2)



def test_coarse_table_against_fresnel():
    """Angles as in the usual tables, 1 to 5 degrees apart where R falls steeply."""
    deg = np.array([0, 0.4, 0.8, 1, 2, 3, 4, 5, 6, 7, 10, 15, 20, 30, 45, 60, 75, 90])
    e = np.array([300.0, 600.0, 1200.0])
    d = refractive_index(Layer("Cu", 8.96), e, _invented_factors)
    exact = lambda a: fresnel([d[:, None]], [], e[:, None], np.radians(a)[None, :])  # noqa: E731
    r = Reflectivity.from_table(e, np.radians(deg), np.c_[np.ones(3), exact(deg[1:])])
    a = np.linspace(0.2, 20, 100)
    want = exact(a)
    got = r(e[:, None], np.radians(a)[None, :])
    line = np.array([np.interp(a, deg, row) for row in np.c_[np.ones(3), exact(deg[1:])]])
    # beyond the critical angle: much better than straight lines in R
    far = want < 0.1
    assert np.allclose(got[far], want[far], rtol=0.3, atol=1e-3)
    assert np.abs(got - want).sum() < 0.6 * np.abs(line - want).sum()


def test_energy_spectrum():
    edges, w = spectrum.xi_grid()
    mid = 0.5 * (edges[1:] + edges[:-1])
    # <E> = P / N at every X: mean of xi in number, times the scale
    for x in (0.0, 1.0, 3.0):
        fn = spectrum.pi_fraction(x, "number")
        mean = (1 - fn) * np.sum(w["number", "sigma"] * mid) + fn * np.sum(w["number", "pi"] * mid)
        mean *= spectrum.energy_scale(1.0, x)
        # mean energy over all angles is 8 E_c / (15 sqrt 3)
        exact = spectrum.mean_xi(x) * spectrum.energy_scale(1.0, x)
        assert mean == pytest.approx(exact, rel=5e-4)


def test_energy_sampling_with_reflectivity():
    refl = Reflectivity.from_layers(Layer("Cu", 8.96), factors=_invented_factors)
    sp = _Spectrum(refl)
    rng = np.random.default_rng(1)
    n = 100_000
    for angle in (0.003, 0.05):     # high and very low reflectivity
        e = sp.sample("power", np.zeros(n, bool), np.full(n, 8000.0), np.full(n, angle), rng)
        w = sp.w["power", "sigma"] * refl(8000.0 * sp.mid, angle)
        mean = np.sum(w * sp.mid) / w.sum() * 8000.0
        rms = math.sqrt(np.sum(w * (sp.mid * 8000 - mean) ** 2) / w.sum())
        assert abs(e.mean() - mean) < 5 * rms / math.sqrt(n) + 2e-3 * mean
        assert sp.average("power", "sigma", 8000.0, angle) == pytest.approx(w.sum(), rel=5e-3)


def test_conservation_in_a_closed_box():
    wall = _box()
    h = _hits(wall, [[0.5, 0.5, 0.5]] * 3, [[1, 0.2, 0.1], [0.1, 0.9, 0.3], [0.2, 0.1, -1]])
    r0 = 0.8
    r = reflect_light(h, wall, Surface(_constant(r0), sigma=0.2e-6, corr=5.5e-6),
                      n_photons=40_000, roulette=0.05)
    assert r.first.power.sum() == pytest.approx(3 * (1 - r0))
    assert r.reflected_power == pytest.approx(3 * r0)
    assert r.lost_power < 1e-5 and r.unfinished_power == 0    # rays through the edges
    # absorbed + first = incident, for power and number (statistical: roulette, energies)
    tot, err = r.total(np.ones(3, bool), np.ones(len(r.power), bool))
    assert abs(tot - 3.0) < 5 * err + 1e-3
    assert r.first.photons.sum() + r.photons.sum() == pytest.approx(3e16, rel=0.02)
    # fraction absorbed at each order
    for k in (1, 2, 3):
        assert r.power[r.order == k].sum() == pytest.approx(3 * r0**k * (1 - r0), rel=0.03)


def test_specular_between_plates():
    """Mirror reflections along a channel: hit positions known exactly."""
    wall = _box(10.0, 1.0, 1.0)
    d = np.array([1.0, -0.5, 0.0])
    h = _hits(wall, [[0.1, 0.5, 0.5]], [d])
    r = reflect_light(h, wall, Surface(_constant(0.5)), n_photons=20_000, roulette=0.0,
                      max_reflections=3)
    assert np.allclose(h.point[0], [1.1, 0, 0.5])
    for k, x in ((1, 3.1), (2, 5.1), (3, 7.1)):
        p = r.point[r.order == k]
        assert len(p) == 20_000
        assert np.allclose(p, [x, k % 2, 0.5], atol=1e-6)
    assert r.unfinished_power == pytest.approx(0.5**4, rel=0.03)


def test_absorbing_tags():
    wall = _box()
    h = _hits(wall, [[0.5, 0.5, 0.5]], [[1, 0, 0]])
    r = reflect_light(h, wall, {"wall": Surface(None)}, n_photons=100)
    assert r.reflected_power == 0 and len(r.power) == 0
    assert r.first.power.sum() == pytest.approx(1.0)
    with pytest.raises(KeyError):
        reflect_light(h, wall, {"other": Surface(None)}, n_photons=100)


def test_scattering_factors_without_a_download(tmp_path, monkeypatch):
    from shinku.kosen import optics

    def no_answer(url, path):
        raise AssertionError(url)

    monkeypatch.setattr(optics, "_download", no_answer)
    for element in optics.ATOMIC_WEIGHT:
        e, f1, f2 = optics.read_scattering_factors(optics.fetch_scattering_factors(element, tmp_path))
        assert e[0] < 31 and e[-1] == 30000 and np.all(np.diff(e) >= 0) and np.all(f2 > 0)
    assert not list(tmp_path.iterdir())
    own = tmp_path / "cu.nff"           # a file of one's own comes first
    own.write_text("E(eV) f1 f2\n30 1 1\n")
    assert optics.fetch_scattering_factors("Cu", tmp_path) == own


def test_download_error_says_what_to_do(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    from shinku.kosen import optics

    calls, code = [], [522]

    def no_answer(url, timeout):
        calls.append(url)
        raise HTTPError(url, code[0], "<none>", None, None)

    monkeypatch.setattr(optics.urllib.request, "urlopen", no_answer)
    monkeypatch.setattr(optics.time, "sleep", lambda s: None)
    monkeypatch.setattr(optics.importlib.util, "find_spec", lambda name: None)      # not installed
    with pytest.raises(OSError, match="522") as e:
        optics.fetch_scattering_factors("Cu", tmp_path)
    assert str(tmp_path / "cu.nff") in str(e.value) and len(calls) == 3
    code[0] = 404                       # no use in asking again
    with pytest.raises(OSError, match="404"):
        optics.fetch_scattering_factors("Cu", tmp_path)
    assert len(calls) == 4 and not list(tmp_path.iterdir())
