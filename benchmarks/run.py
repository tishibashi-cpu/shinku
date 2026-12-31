#!/usr/bin/env python3
"""Shinku/Kosen against theory, SAD's PhotonList and synrad3d, on invented cases.

    python3 benchmarks/run.py analytic
    python3 benchmarks/run.py sad [--particles 400]
    python3 benchmarks/run.py synrad3d --program /path/to/synrad3d --reflectivity Cu.dat
    python3 benchmarks/run.py published

"sad" needs SHINKU_SAD (a build that agrees with the checks of shinku-sadcheck);
"synrad3d" needs the program of the Bmad project, which is only run from outside,
and one of its reflectivity files; "published" compares with curves of synrad3d and
Synrad+ read from a figure of a paper and needs no other program. Results:
docs/benchmarks.md. Every row gives the reference, Kosen, the relative difference and,
for Monte Carlo references, the difference in standard deviations. The exit code is 1
if a row is outside its limit.
"""

import argparse
import math
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from shinku.constants import ALPHA, E_CHARGE, HBARC, MC2, R_E
from shinku.kosen import reflect as reflection
from shinku.kosen.builder import WallBuilder, circle, cut, racetrack, rectangle
from shinku.kosen.direct import direct_light
from shinku.kosen.optics import Layer, Reflectivity
from shinku.kosen.post import deposits, energy_edges, energy_spectrum
from shinku.kosen.reflect import Surface, reflect_light
from shinku.kosen.sources import build_sources
from shinku.kosen.wall import element_frame

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from ring import ring_table  # noqa: E402  (the lattice tables of the tests)

FAILED = []


def row(name, ref, got, err=0.0, rel=1e-3, sigmas=4.0, unit="", known=False):
    """One line of the table. Good if within rel, or within sigmas * err. known: a
    difference with a reason given in docs/benchmarks.md does not count as a failure."""
    d = got - ref
    ok = abs(d) <= max(rel * abs(ref), sigmas * err)
    if not ok and not known:
        FAILED.append(name)
    print(f"| {name} | {ref:.6g}{f' ± {err:.2g}' if err else ''} {unit} | {got:.6g} | "
          f"{d / ref if ref else math.nan:+.1e} | {f'{d / err:+.1f}' if err else ''} | "
          f"{'ok' if ok else 'known' if known else 'OUTSIDE'} |")


def head(title, ref):
    print(f"\n### {title}\n\n| Quantity | {ref} | Kosen | difference | sigma | |\n"
          "|---|---|---|---|---|---|")


# ---- theory ----------------------------------------------------------------------

def bend_table(rho, n, after):
    """A sector bend of 2 pi / n and a straight behind it, 4 GeV, orbit on the axis."""
    t = ring_table(n=n, straight=after, length=rho * 2 * math.pi / n)       # bend, straight, bend, ...
    k = np.arange(1, 4)
    return replace(t, name=t.name[1:3] + ["END"], type=t.type[1:3] + ["END"],
                   s=t.s[k] - t.s[1], orbit=t.orbit[k], geometry=t.geometry[k],
                   param={q: np.r_[v[1:3], 0.0] for q, v in t.param.items()})


def analytic():
    from scipy.integrate import quad
    from scipy.special import kv

    rho, n, after, a, current = 50.0, 100, 12.0, 0.04, 1.0
    angle = 2 * math.pi / n
    t, L = bend_table(rho, n, after), rho * angle
    gamma = t.gamma
    src, _ = build_sources(t, ds_max=0.01)
    wall = WallBuilder().pipe(0, t.s[-1], rectangle(a, 0.3)).build()
    scene = wall.to_scene(t, tol=1e-6)
    # the light of the orbit's plane travels with the bend towards -x and lands at +x
    h = direct_light(src, t, scene, current=current, h_res=2e-3, n_power=48, n_number=96)
    d = deposits(h, scene, src, t)
    ec = 1.5 * HBARC * gamma**3 / rho
    power = (2 / 3) * R_E * MC2 * gamma**4 * angle / rho * current
    rate = 5 * ALPHA / (2 * math.sqrt(3)) * gamma * angle * current / E_CHARGE
    head("Light of one bend in a rectangular pipe", "theory")
    row("power 2/3 r_e mc² γ⁴ θ/ρ · I", power, h.power.sum() + h.lost_power, rel=1e-5, unit="W")
    row("photon rate 5α/(2√3) γθ · I/e", rate, h.photons.sum() + h.lost_photons, rel=1e-5,
        unit="1/s")
    row("critical energy 3/2 ħc γ³/ρ", ec, src.critical_energy[src.g > 0].mean(), rel=1e-6,
        unit="eV")

    # a ray leaves the bend at the angle u before its end and meets x = a of the straight
    def lands(z):
        """Angle to the straight of the ray that lands at z behind the bend."""
        lo, hi = 0.0, angle
        for _ in range(80):
            u = 0.5 * (lo + hi)
            # start of the ray at (x, s) = (-rho (1 - cos u), -rho sin u), slope +u
            x = -rho * (1 - math.cos(u)) + (z + rho * math.sin(u)) * math.tan(u)
            lo, hi = (u, hi) if x < a else (lo, u)
        return 0.5 * (lo + hi)

    for z0, z1 in ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0)):
        want = power * (lands(z0) - lands(z1)) / angle
        m = (d.s > L + z0) & (d.s <= L + z1) & (d.x > a - 1e-4)
        row(f"power on the wall {z0:g} to {z1:g} m behind the bend", want, d.power[m].sum(),
            rel=2e-3, unit="W")
    # height of the light at one place: distance times the angular distribution
    z = 3.0
    u = lands(z)
    dist = (z + rho * math.sin(u)) / math.cos(u)
    m = (np.abs(d.s - L - z) < 0.05) & (d.x > a - 1e-4)
    rms = math.sqrt(np.average(d.y[m] ** 2, weights=d.power[m]))
    # <X²> of the power: 21/32 int X² (1+X²)^-5/2 (1 + 5/7 X²/(1+X²)) dX = 21/32 (2/3 + 5/7 2/5)
    x2 = 21 / 32 * (2 / 3 + 5 / 7 * 2 / 5)
    row("rms height of the power at 3 m", 1e3 * dist / gamma * math.sqrt(x2), 1e3 * rms, rel=2e-2,
        unit="mm")

    # the light sent out at the last lands(after) of the bend leaves through the open end
    on_wall = 1 - lands(after) / angle
    head("Spectrum of the light on the wall", "theory")
    bands = np.array([0.01, 0.1, 1.0, 3.0, 8.0])
    q = energy_spectrum(h, edges=bands * ec)

    def tail(y):
        return quad(lambda v: kv(5 / 3, v), y, 80, limit=300)[0]

    def s_int(lo, hi):
        return quad(lambda y: 9 * math.sqrt(3) / (8 * math.pi) * y * tail(y), lo, hi)[0]

    def n_int(lo, hi):          # number: int_lo^hi K-tail dy, normalized to 5 pi / 3
        return quad(tail, lo, hi)[0] * 3 / (5 * math.pi)

    for i, (lo, hi) in enumerate(zip(bands[:-1], bands[1:])):
        row(f"power, {lo:g} to {hi:g} E_c", on_wall * power * s_int(lo, hi), q.power[i],
            rel=3e-3, unit="W")
        row(f"photons, {lo:g} to {hi:g} E_c", on_wall * rate * n_int(lo, hi), q.photons[i],
            rel=5e-3, unit="1/s")
    row("mean energy 8/(15√3) E_c", 8 / (15 * math.sqrt(3)) * ec,
        h.power.sum() / h.photons.sum() / E_CHARGE, rel=1e-3, unit="eV")

    head("Photons above an energy on the wall", "theory")
    for y in (1e-3, 3e-3, 1e-2, 0.1, 1.0, 3.0):
        # int_y^inf of the tail, by parts and in log(v)
        want = quad(lambda u: (math.exp(u) - y) * kv(5 / 3, math.exp(u)) * math.exp(u),
                    math.log(y), math.log(100), limit=500)[0] * 3 / (5 * math.pi)
        row(f"photons above {y:g} E_c ({y * ec:.3g} eV)", on_wall * rate * want,
            h.above(y * ec)[1].sum(), rel=3e-3, unit="1/s")

    head("Reflected light, constant reflectivity 0.8, ring closed on itself", "theory")
    tr = ring_table(n=8, straight=1.0, length=1.0)
    sr, _ = build_sources(tr)
    sc = WallBuilder().pipe(0, tr.s[-1], racetrack(0.04, 0.02)).build().to_scene(tr)
    hr = direct_light(sr, tr, sc)
    flat = Reflectivity([1e-3, 1e9], [1e-9, 2.0], [[0.8, 0.8], [0.8, 0.8]])
    r = reflect_light(hr, sc, Surface(flat, 0.0, 1.0), n_photons=200_000)
    tot = hr.power.sum()
    row("absorbed at the first hit, 1 - R", 0.2, r.first.power.sum() / tot, rel=1e-3)
    for k in (1, 2, 5, 10):
        f = r.order == k
        w = r.power[f] / tot
        row(f"absorbed after {k} reflections, (1 - R) R^{k}", 0.2 * 0.8**k, w.sum(),
            err=0.0, rel=5e-3)
    above = hr.above(10.0)[1].sum()
    for k in (0, 1, 5):
        n = r.first_above(10.0)[1].sum() if k == 0 else \
            r.photons[(r.order == k) & (r.energy >= 10.0)].sum()
        row(f"photons above 10 eV absorbed after {k} reflections", 0.2 * 0.8**k, n / above,
            rel=1e-2)
    n = above + r.arriving[r.energy >= 10.0].sum()
    row("photons above 10 eV that arrive, 1 / (1 - R)", 5.0, n / above, rel=1e-2)
    lost = r.lost_power + r.unfinished_power
    row("sum of everything", 1.0, (r.first.power.sum() + r.power.sum() + lost) / tot, rel=3e-3)


# ---- a common chamber for SAD and synrad3d ----------------------------------------------

def test_ring():
    from shinku.sad.export import export_lattice

    lattice = (ROOT / "examples/test_ring/test_ring.sad").read_text()
    return lattice, export_lattice(lattice, use="RING")


def chamber(length):
    r = racetrack(0.045, 0.025)
    w = WallBuilder("-y").pipe(0, 10, r).taper(10, 10.5, r, circle(0.03))
    w.pipe(10.5, 16, circle(0.03)).pipe(16, length, rectangle(0.04, 0.02, corner=0.006))
    # the light lands at +x: a mask with ramps, a step, an antechamber
    w.modify(8.0, 8.05, lambda q: cut(q, x_max=0.030), ramp=(0.3, 0.05))
    w.modify(18.5, 18.6, lambda q: cut(q, x_max=0.030))
    slot, deep = rectangle(0.008, 0.004, center=(0.02, 0)), rectangle(0.03, 0.006,
                                                                      center=(0.06, 0))
    return w.side_chamber("ante", [(12, slot), (12.5, deep), (15, deep), (15.5, slot)]).build()


REGIONS = [("pipe in front of the mask", 0, 7.7), ("mask", 7.7, 8.0501),
           ("shadow and pipe behind it", 8.0501, 10), ("taper and round pipe", 10, 12),
           ("antechamber", 12, 15.5), ("round pipe to the step", 15.5, 16.0001),
           ("pipe with a small mask", 16.0001, 20), ("20 to 40 m", 20, 40)]


THRESHOLDS = (10.0, 30.0, 1000.0)


def compare_photons(s, energy, rate, result, scene, src, t, limits, known=()):
    """Photons absorbed above some energies, by region. rate: photons per second of
    each photon of the reference."""
    for e in THRESHOLDS:
        d = deposits(result, scene, src, t, e_min=e)
        for name, a, b in REGIONS:
            m, k = (s >= a) & (s < b) & (energy >= e), (d.s >= a) & (d.s < b)
            got, eg = d[k].total("photons")
            row(f"above {e:g} eV: {name}", rate[m].sum(), got,
                math.hypot(math.sqrt((rate[m] ** 2).sum()), eg), rel=limits, unit="1/s",
                known=name in known)


def compare(s, power, d, limits, known=()):
    """Rows for the regions; s, power: photons of the reference."""
    for name, a, b in REGIONS:
        m, k = (s >= a) & (s < b), (d.s >= a) & (d.s < b)
        p, e = power[m].sum(), math.sqrt((power[m] ** 2).sum())
        got, eg = d[k].total()
        row(name, p, got, math.hypot(e, eg), rel=limits, unit="W", known=name in known)


def sad(particles):
    from shinku.kosen.post import source_labels
    from shinku.sad.photons import photon_list

    lattice, t = test_ring()
    src, _ = build_sources(t)
    pl = photon_list(lattice, use="RING", particles=particles)
    e, el = pl["energy"], pl["element"]
    per_w = 1.0 / particles                       # W at 1 A per eV of one photon
    p = src.power * src.ds
    head(f"SAD's PhotonList, whole ring, {particles} particles, 1 A", "SAD")
    row("power", (e * per_w).sum(), p.sum(), math.sqrt((e**2).sum()) * per_w, rel=0, unit="W")
    names, k = source_labels(src, t, "name")
    base = np.array([re.sub(r"\.\d+$", "", q) for q in t.name])
    for name in names:
        m = base[el] == name
        if m.sum() < 200:
            continue
        w = e[m] * per_w
        row(f"power of {name}", w.sum(), p[k == list(names).index(name)].sum(),
            math.sqrt((w**2).sum()), rel=0, unit="W")
    row("photons per particle", len(e) / particles, (src.flux * src.ds).sum(),
        math.sqrt(len(e)) / particles, rel=0)

    # the photons of SAD on the same wall
    scene = chamber(t.s[-1]).to_scene(t, s_range=(0, 60))
    use = t.s[el] < 38.4
    pos = np.stack([pl[q][use] for q in ("gx", "gy", "gz")], axis=1)
    dirn = np.stack([pl[q][use] for q in ("nx", "ny", "nz")], axis=1)
    h = scene.trace(pos, dirn)
    sel = np.asarray(t.s)[src.element] < 38.4
    hits = direct_light(src, t, scene, select=sel)
    d = deposits(hits, scene, src, t)
    ok = h.object >= 0
    s = scene.interpolate("sxy", h.object, h.prim, h.u, h.v)[:, 0]
    print(f"\n{(~ok).sum()} of {len(ok)} photons of SAD hit nothing")
    head("The photons of SAD traced to the test chamber", "SAD")
    compare(s[ok], e[use][ok] * per_w, d, 0.0)
    head("Number of these photons on the wall", "SAD")
    compare_photons(s[ok], e[use][ok], np.full(ok.sum(), per_w / E_CHARGE), hits, scene, src, t, 0.0)
    head("Spectrum of these photons", "SAD")
    q = energy_spectrum(hits, edges=energy_edges(1e-3, 1e7, 40))
    eu = e[use]
    for lo, hi in ((10, 100), (100, 1e3), (1e3, 1e4), (1e4, 1e5)):
        m = (eu >= lo) & (eu < hi)
        pw, nn = np.subtract(q.above(lo), q.above(hi))
        row(f"power, {lo:g} to {hi:g} eV", eu[m].sum() * per_w, pw,
            math.sqrt((eu[m] ** 2).sum()) * per_w, rel=0, unit="W")
        row(f"photons, {lo:g} to {hi:g} eV", m.sum() * per_w / E_CHARGE, nn,
            math.sqrt(m.sum()) * per_w / E_CHARGE, rel=0, unit="1/s")


# ---- synrad3d -----------------------------------------------------------------------------

INIT = """&synrad3d_parameters
  lattice_file = 'test_ring.bmad'
  wall_file = 'chamber.wall3d'
  dat_file = 'synrad3d.dat'
  ix_ele_track_start = 0
  ix_ele_track_end = 38
  photon_direction = 1
  num_photons = {n}
  ds_step_min = 0.001
  emit_a = 1e-16
  emit_b = 1e-16
  sig_pz = 1e-12
  sr3d_params%allow_reflections = {reflect}
  sr3d_params%bend_fringe_radiation = True
  surface_reflection_file = '{table}'
  surface_roughness_rms = {rms}
  roughness_correlation_len = {corr}
  random_seed = {seed}
/
"""
RMS, CORR = 2e-7, 5.5e-6


def synrad3d(program, table, photons, seeds, n_reflected):
    _, t = test_ring()
    src, _ = build_sources(t)
    wall = chamber(t.s[-1])
    scene = wall.to_scene(t, s_range=(0, 100))
    sel = np.asarray(t.s)[src.element] < 38.4

    with tempfile.TemporaryDirectory(prefix="shinku_bench_") as tmp:
        def run(job):
            reflect, seed = job
            w = Path(tmp) / f"{'on' if reflect else 'off'}{seed}"
            w.mkdir()
            (w / "test_ring.bmad").write_text((ROOT / "benchmarks/test_ring.bmad").read_text())
            wall.write(w / "chamber.wall3d", title="invented")
            (w / "synrad3d.init").write_text(INIT.format(
                n=photons, reflect=reflect, table=Path(table).resolve(), rms=RMS, corr=CORR,
                seed=100 + seed))
            q = subprocess.run([program, "synrad3d.init"], cwd=w, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            f = w / "synrad3d.dat"
            if q.returncode or not f.exists():
                raise RuntimeError("synrad3d failed:\n" + q.stdout[-2000:])
            with open(f) as g:
                factor = float(g.readline().split("=")[1].split()[0])
            a = np.loadtxt(f, comments="#", usecols=(1, 2, 7, 14))   # hits, energy, s0, s1
            return reflect, a, np.full(len(a), factor / seeds)     # W per eV, own to each run

        jobs = [(r, i) for r in (False, True) for i in range(seeds)]
        with ThreadPoolExecutor(2) as pool:
            done = list(pool.map(run, jobs))

    hits = direct_light(src, t, scene, select=sel)
    light = reflect_light(hits, scene, Surface(Reflectivity.read_synrad3d(table), RMS, CORR),
                          n_photons=n_reflected)
    e_bins = ((30, 300), (300, 3000), (3e3, 3e4))
    for reflect, result, kind in ((False, hits, "absorbed"), (True, light, "absorbed")):
        a = np.concatenate([q for r, q, _ in done if r == reflect])
        f = np.concatenate([w for r, _, w in done if r == reflect])
        hit, e, s0, s1 = a.T
        p = e * f
        d = deposits(result, scene, src, t, kind)
        head(f"synrad3d, reflection {'on' if reflect else 'off'}, {len(e):.3g} photons, 1 A",
             "synrad3d")
        got, eg = d.total()
        row("power on the wall", p.sum(), got, math.hypot(math.sqrt((p**2).sum()), eg), rel=1e-3,
            unit="W")
        compare(s1, p, d, 2e-3, known=["pipe in front of the mask"])
        compare_photons(s1, e, f / E_CHARGE, result, scene, src, t, 5e-3,
                        known=["pipe in front of the mask"])
        q = energy_spectrum(result, kind, energy_edges(1e-3, 1e7, 40))
        for lo, hi in e_bins:
            m = (e >= lo) & (e < hi)
            pw, _ = np.subtract(q.above(lo), q.above(hi))
            row(f"power, {lo:g} to {hi:g} eV", p[m].sum(), pw, math.sqrt((p[m] ** 2).sum()),
                rel=5e-3, unit="W")
        if reflect:
            for name, m, k in (("after 1 reflection", hit == 2, d.order == 1),
                               ("after 2 to 5", (hit > 2) & (hit <= 6),
                                (d.order > 1) & (d.order <= 5)),
                               ("after more", hit > 6, d.order > 5)):
                got, eg = d[k].total()
                row("absorbed " + name, p[m].sum(), got,
                    math.hypot(math.sqrt((p[m] ** 2).sum()), eg), rel=5e-3, unit="W",
                    known=name == "after more")
        else:
            for r in d.by_element("name")[:4]:
                base = np.array([re.sub(r"\.\d+$", "", n) for n in t.name])
                i = np.clip(np.searchsorted(t.s, s0, side="right") - 1, 0, len(t) - 1)
                m = base[i] == r.name
                if r.name == "B":      # the outer halves of its ramps lie in the drifts
                    b = np.nonzero(base[:-1] == "B")[0]
                    edge = np.sort(np.r_[t.s[b], t.s[b + 1]])
                    k = np.clip(np.searchsorted(edge, s0), 1, len(edge) - 1)
                    near = np.minimum(np.abs(s0 - edge[k - 1]), np.abs(s0 - edge[k])) < 0.1001
                    m |= near & np.isin(base[i], ["L1", "L2"])
                row(f"from {r.name}", p[m].sum(), r.power, math.sqrt((p[m] ** 2).sum()), rel=2e-2,
                    unit="W", known=r.name != "B")


# ---- a published comparison of synrad3d and Synrad+ ---------------------------------

# A. Natochii, arXiv:2408.11709v4 (2026), sec. 4: 18 GeV, 1 A, a bend of 5 m and 10 mrad,
# a copper pipe of 50 m; its square section as in the author's input files,
# https://github.com/eic/synradg4-benchmark (Synrad3D/sim/synrad3d.wall3d).
# Photons absorbed between 40 and 45 m in these bands [eV], 1e15 1/s: the sums over the
# bins of 20 eV of Fig. 8a and 8c of arXiv:2408.11709v4, taken from the lines of the
# vector figures in the arXiv source.
PUBLISHED_EV = [40, 100, 200, 300, 500, 800, 1000, 1500, 2000, 3000, 5000, 8000, 13000, 20000]
PUBLISHED = {
    "mirror, synrad3d": [
        121.8, 121.6, 83.27, 120.0, 128.0, 54.5, 94.67, 79.87, 116.3, 109.1,
        58.54, 42.63, 25.56],
    "mirror, Synrad+": [
        117.8, 120.9, 83.73, 121.0, 128.6, 44.39, 94.12, 79.17, 115.4, 112.7,
        75.37, 57.23, 22.3],
    "rough, synrad3d": [
        120.8, 99.28, 62.79, 76.34, 61.65, 19.07, 26.73, 18.89, 23.56, 24.1,
        19.44, 15.25, 10.75],
    "rough, Synrad+": [
        98.04, 87.84, 61.28, 88.71, 88.13, 26.87, 53.25, 42.32, 60.04, 67.81,
        47.33, 34.42, 19.88],
}


def published_pipe():
    """The lattice table and the wall of the pipe."""
    from test_sources import _table

    t = replace(_table([("DRIFT", {"L": 5.0}), ("BEND", {"L": 5.0, "ANGLE": 0.010}),
                        ("DRIFT", {"L": 40.0})]), momentum=18e9)
    for i in range(len(t) - 1):
        r, _, _, es = element_frame(t, i, t.s[i + 1])
        t.geometry[i + 1, :3] = r
        t.geometry[i + 1, 3] = math.atan2(es[1], es[0])
    a, b, c = (rectangle(h, h) for h in (0.025, 0.020, 0.010))
    w = WallBuilder().pipe(0, 20, a).taper(20, 25, a, b).pipe(25, 30, b).taper(30, 35, b, c)
    return t, w.pipe(35, 50, c).build()


def gaussian_diffuse(exact=None):
    """Diffuse reflection as in Synrad+ and SynradG4 (eqs. 2 and 3 of the paper): the angle
    to the normal and the azimuth about it are Gaussian around the mirror direction.
    exact: "polar" or "azimuth", this angle is taken from Kosen's own distribution."""
    own = reflection.sample_diffuse

    def sample(energy, cos_in, sigma, corr, rng, *args):
        slope, grazing = sigma / corr, np.arcsin(cos_in)
        normal = np.pi / 2 - grazing
        polar = np.full(len(grazing), -1.0)
        while np.any(m := (polar <= 0) | (polar > np.pi / 2)):
            polar[m] = grazing[m] + rng.normal(0, 2.9264 * slope, m.sum())
        width = (2.80657 * normal**-1.00238 - 1.00293 * normal**1.22425) * slope
        azimuth = rng.normal(0, 1, len(grazing)) * np.abs(width)
        if exact:
            v = own(energy, cos_in, sigma, corr, rng, *args)
            if exact == "polar":
                polar = np.arctan2(v[:, 2], v[:, 0])
            else:
                azimuth = np.arctan2(v[:, 1], np.abs(v[:, 0]))
        return np.c_[np.cos(polar) * np.cos(azimuth), np.cos(polar) * np.sin(azimuth),
                     np.sin(polar)]
    return sample


def limit_diffuse():
    """Kosen's own distribution in its high-energy limit (g >> 1) at every energy."""
    own = reflection.sample_diffuse
    return lambda energy, cos_in, sigma, corr, rng, *args: own(energy, cos_in, sigma, corr,
                                                               rng, 0.0)


def synrad_table(path):
    """Reflectivity table of Synrad+: energies [eV] down, angles [rad] across."""
    rows = np.genfromtxt(path, delimiter=",", skip_header=1)
    with open(path) as f:
        angles = [float(v) for v in f.readline().split(",")[1:]]
    return Reflectivity.from_table(rows[:, 0], angles, rows[:, 1:])


def published(n_reflected, seeds=4, table=None):
    copper = Reflectivity.from_layers(Layer("Cu", 8.96))
    copper_synrad = synrad_table(table) if table else copper
    edges = np.array(PUBLISHED_EV, dtype=float)
    bands = [f"{a:g}-{b:g} eV" for a, b in zip(edges, edges[1:])]
    rough = Surface(copper, sigma=50e-9, corr=10e-6)
    rough_synrad = Surface(copper_synrad, sigma=50e-9, corr=10e-6)
    t, wall = published_pipe()
    scene = wall.to_scene(t, tol=1e-6)
    src, _ = build_sources(t, ds_max=0.01)
    h = direct_light(src, t, scene, current=1.0, h_res=2e-3)

    def rate(surface, sampler=None):
        """Mean over the seeds and its standard error."""
        q = []
        for seed in range(1, seeds + 1):
            with mock.patch.object(reflection, "sample_diffuse",
                                   sampler or reflection.sample_diffuse):
                r = reflect_light(h, scene, surface, n_photons=n_reflected, seed=seed)
            d = deposits(r, scene, src, t, kind="absorbed")
            m, n = (d.s > 40) & (d.s < 45), len(r.first)
            q.append(energy_spectrum(r, edges=edges, where=m[:n],
                                     where_later=m[n:]).photons)
        return np.mean(q, axis=0), np.std(q, axis=0, ddof=1) / math.sqrt(seeds)

    head("Published pipe, photons", "figure")
    mirror = rate(Surface(copper))
    got = {"mirror, synrad3d": mirror,
           "mirror, Synrad+": rate(Surface(copper_synrad)) if table else mirror,
           "rough, synrad3d": rate(rough), "rough, Synrad+": rate(rough_synrad, gaussian_diffuse())}
    for key, (value, err) in got.items():
        for i, (band, ref) in enumerate(zip(bands, PUBLISHED[key])):
            # different tables of reflectivities, see docs/benchmarks.md
            other = {"mirror, synrad3d": edges[i] >= 13000,
                     "mirror, Synrad+": edges[i] >= 5000 or (edges[i] == 800 and not table),
                     "rough, Synrad+": edges[i] == 800 and not table}
            row(f"{key}, {band}", ref * 1e15, value[i], err[i], rel=0.2, unit="1/s",
                known=other.get(key, False))
    if not table:
        head("Which angle matters: Gaussian angles against the exact distribution", "exact")
        exact, err = got["rough, synrad3d"]
        for label, sampler in (("both Gaussian", None),
                               ("exact polar angle", gaussian_diffuse("polar")),
                               ("exact azimuth", gaussian_diffuse("azimuth")),
                               ("exact, high-energy limit", limit_diffuse())):
            q, e = rate(rough, sampler) if sampler else got["rough, Synrad+"]
            for i, band in enumerate(bands):
                row(f"{label}, {band}", exact[i], q[i], math.hypot(err[i], e[i]), rel=0.2,
                    unit="1/s", known=label in ("both Gaussian", "exact azimuth"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=["analytic", "sad", "synrad3d", "published"])
    ap.add_argument("--particles", type=int, default=400)
    ap.add_argument("--program", help="synrad3d")
    ap.add_argument("--reflectivity", help="reflectivity file of synrad3d")
    ap.add_argument("--photons", type=int, default=1_000_000, help="of synrad3d, per seed")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--synrad-table", help="with published: 02-Copper.csv of eic/synradg4-benchmark, "
                                           "for the rows of Synrad+")
    ap.add_argument("--reflected", type=int, default=400_000, help="macro-photons of Kosen")
    a = ap.parse_args()
    if a.part == "analytic":
        analytic()
    elif a.part == "sad":
        sad(a.particles)
    elif a.part == "published":
        published(a.reflected, table=a.synrad_table)
    elif not (a.program and a.reflectivity):
        ap.error("synrad3d needs --program and --reflectivity")
    else:
        synrad3d(a.program, a.reflectivity, a.photons, a.seeds, a.reflected)
    print(f"\n{'all rows within their limits' if not FAILED else 'outside: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
