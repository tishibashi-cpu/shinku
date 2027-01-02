"""Reflectivity of smooth (layered) surfaces for X-rays.

``Reflectivity.from_layers`` computes the Fresnel reflectivity of a
substrate with optional thin layers (Parratt's recursion, Phys. Rev. 95, 359
(1954)) for unpolarized light, from atomic scattering factors f1, f2 (Henke,
Gullikson and Davis, At. Data Nucl. Data Tables 54, 181 (1993)):

    n = 1 - r_e lambda^2 / (2 pi) sum_k n_k (f1_k - i f2_k).

The scattering factors are not part of Shinku. They come with the Python
package ``periodictable``, which is installed with Shinku. A file in the cache
directory ($SHINKU_CACHE, default ~/.cache/shinku, folder ``henke``) is used
first, for example a newer one from the web site of the Center for X-Ray Optics
(LBNL). Without either, ``fetch_scattering_factors`` downloads it from there.

``Reflectivity.from_table`` takes any table R(energy, grazing angle), and
``Reflectivity.read_synrad3d`` reads the reflectivity files of synrad3d
(format as described in its manual).

Energies in eV, grazing angles in rad.
"""

from __future__ import annotations

import importlib.util
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..constants import AVOGADRO, HC, R_E

# standard atomic weights [g/mol] of elements used in vacuum chambers
ATOMIC_WEIGHT = {
    "H": 1.008, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
    "Mg": 24.305, "Al": 26.982, "Si": 28.085, "Ti": 47.867, "V": 50.942, "Cr": 51.996,
    "Mn": 54.938, "Fe": 55.845, "Ni": 58.693, "Cu": 63.546, "Zr": 91.224, "Nb": 92.906,
    "Mo": 95.95, "Pd": 106.42, "Ag": 107.87, "Ta": 180.95, "W": 183.84, "Au": 196.97,
}

HENKE_URL = "https://henke.lbl.gov/optical_constants/sf/{}.nff"


def cache_dir() -> Path:
    """Folder of downloaded data: SHINKU_CACHE, or ~/.cache/shinku."""
    return Path(os.environ.get("SHINKU_CACHE", Path.home() / ".cache" / "shinku"))


def _download(url: str, path: Path, tries: int = 3, pause: float = 3.0) -> bytes:
    """Contents of url. An OSError says what to do when the site does not answer."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except OSError as e:            # also HTTPError and URLError
            error = e
            if 400 <= getattr(e, "code", 0) < 500:
                break
        if i + 1 < tries:
            time.sleep(pause)
    raise OSError(f"no download of the scattering factors from {url} ({error}). Only the first "
                  "calculation with a material needs the site. Try again later, "
                  f"or save the file as {path}") from error


def fetch_scattering_factors(element: str, directory=None) -> Path:
    """Path of the scattering-factor file of an element: in the directory
    (default: the cache), else in the package ``periodictable``, else
    downloaded into the directory."""
    d = Path(directory) if directory is not None else cache_dir() / "henke"
    path = d / f"{element.lower()}.nff"
    if not path.exists():
        package = importlib.util.find_spec("periodictable")
        for folder in (package and package.submodule_search_locations) or ():
            if (file := Path(folder) / "xsf" / path.name).exists():
                return file
        d.mkdir(parents=True, exist_ok=True)
        data = _download(HENKE_URL.format(element.lower()), path)
        if b"f1" not in data[:200]:
            raise RuntimeError(f"unexpected contents for {element} from {HENKE_URL}")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def read_scattering_factors(path):
    """Energy [eV], f1, f2 of a .nff file, without the rows lacking f1."""
    a = np.loadtxt(path, skiprows=1)
    a = a[a[:, 1] > -9000]
    a = a[np.argsort(a[:, 0], kind="stable")]       # two rows of Si are swapped, at 1839 eV
    return a[:, 0], a[:, 1], a[:, 2]


def parse_formula(formula: str) -> dict:
    """{"Al": 2.0, "O": 3.0} for "Al2O3" (no brackets)."""
    parts = re.findall(r"([A-Z][a-z]?)([\d.]*)", formula)
    if "".join(a + b for a, b in parts) != formula or not parts:
        raise ValueError(f"cannot read the formula {formula!r}")
    out: dict = {}
    for a, b in parts:
        out[a] = out.get(a, 0.0) + (float(b) if b else 1.0)
    return out


@dataclass
class Layer:
    """A homogeneous material: chemical formula, density [g/cm^3] and, for a
    layer on the substrate, its thickness [m]."""

    formula: str
    density: float
    thickness: float = np.inf


def refractive_index(layer: Layer, energy, factors) -> np.ndarray:
    """1 - n (complex; positive imaginary part for absorption). factors:
    function element -> (E, f1, f2). Above the last tabulated energy f1 is
    kept and f2 continued with its last slope in log-log scale."""
    energy = np.asarray(energy, dtype=float)
    atoms = parse_formula(layer.formula)
    mass = sum(ATOMIC_WEIGHT[a] * n for a, n in atoms.items())
    total = np.zeros(energy.shape, dtype=complex)
    for a, n in atoms.items():
        e, f1, f2 = factors(a)
        v1 = np.interp(energy, e, f1)
        lf2 = np.interp(np.log(energy), np.log(e), np.log(np.clip(f2, 1e-30, None)))
        k = np.searchsorted(e, 0.5 * e[-1])
        slope = np.log(f2[-1] / f2[k]) / np.log(e[-1] / e[k])
        lf2 += np.where(energy > e[-1], slope * np.log(energy / e[-1]), 0.0)
        total += n * (v1 - 1j * np.exp(lf2))
    number = layer.density * 1e6 * AVOGADRO / mass      # formula units per m^3
    return R_E * (HC / energy) ** 2 / (2 * np.pi) * number * total


def fresnel(delta, thickness, energy, angle) -> np.ndarray:
    """Reflectivity for unpolarized light. delta: 1 - n of the layers from
    the top to the substrate, arrays broadcast with energy and angle;
    thickness [m] of all but the substrate."""
    sin2 = np.sin(angle) ** 2
    k = 2 * np.pi * energy / HC
    eps = [np.ones(np.broadcast(energy, angle).shape, dtype=complex)]
    # n^2 with Im > 0 for absorption (waves exp(+i k z)); 1 - n = delta - i beta
    eps += [(1 - d) ** 2 for d in delta]
    kz = [k * np.sqrt(e - 1 + sin2 + 0j) for e in eps]
    out = 0.0
    for pol in (0, 1):
        r = 0.0
        for j in range(len(delta) - 1, -1, -1):
            a, b = (kz[j], kz[j + 1]) if pol == 0 else (kz[j] / eps[j], kz[j + 1] / eps[j + 1])
            f = (a - b) / (a + b)
            if j + 1 < len(delta):          # phase through the layer below interface j
                p = np.exp(2j * kz[j + 1] * thickness[j])
                f = (f + r * p) / (1 + f * r * p)
            r = f
        out = out + 0.5 * np.abs(r) ** 2
    return out


class Reflectivity:
    """R(energy, grazing angle) on a grid, bilinear in (log E, log angle).

    Below the lowest energy R is that of the lowest energy. Above the
    highest energy E_max it is R(E_max, angle * E / E_max) (R depends on
    E * angle far from absorption edges)."""

    def __init__(self, energy, angle, values):
        self.log_e = np.log(np.asarray(energy, dtype=float))
        angle = np.asarray(angle, dtype=float)
        if angle[0] <= 0:
            raise ValueError("angles must be positive (R = 1 at angle 0 is implied)")
        self.angle = angle
        self.log_a = np.log(angle)
        self.values = np.asarray(values, dtype=float)
        self.e_max = float(energy[-1])
        # equidistant grids allow direct indexing
        self._ue = _step(self.log_e)
        self._ua = _step(self.log_a)

    def __call__(self, energy, angle) -> np.ndarray:
        energy, angle = np.broadcast_arrays(np.asarray(energy, float), np.asarray(angle, float))
        return self._at_energy(energy)(angle)

    def _at_energy(self, energy, *, native=False):
        """Reuse energy interpolation indices over a sweep of angles."""
        i, fe = _locate(self.log_e, self._ue, np.log(np.maximum(energy, 1e-30)))
        return lambda angle: self._evaluate(energy, angle, i, fe, native)

    def _evaluate(self, energy, angle, i, fe, native):
        angle = np.where(energy > self.e_max, np.minimum(angle * energy / self.e_max, np.pi / 2),
                         angle)
        small = angle < self.angle[0]
        j, fa = _locate(self.log_a, self._ua, np.log(np.maximum(angle, self.angle[0])))
        v = self.values
        if native:
            from .. import _kosen
            r = _kosen._interpolate_grid(v, i, fe, j, fa)
        else:
            r = ((1 - fe) * ((1 - fa) * v[i, j] + fa * v[i, j + 1])
                 + fe * ((1 - fa) * v[i + 1, j] + fa * v[i + 1, j + 1]))
        # linear to 1 at angle 0
        return np.where(small, 1 - (1 - r) * angle / self.angle[0], r)

    @classmethod
    def from_layers(cls, layers, factors=None, e_min: float = 30.0, e_max: float = 1e5,
                    n_energy: int = 1000, n_angle: int = 500, angle_min: float = 1e-5):
        """layers: Layer objects from the top to the substrate (one Layer:
        a bare surface). factors: directory with .nff files, or a function
        element -> (E, f1, f2); default: ``fetch_scattering_factors``."""
        if isinstance(layers, Layer):
            layers = [layers]
        if factors is None or isinstance(factors, (str, Path)):
            directory = factors
            loaded: dict = {}

            def factors(a):
                if a not in loaded:
                    loaded[a] = read_scattering_factors(fetch_scattering_factors(a, directory))
                return loaded[a]
        lowest = max(factors(a)[0][0] for ly in layers for a in parse_formula(ly.formula))
        energy = np.geomspace(max(e_min, lowest), e_max, n_energy)
        angle = np.geomspace(angle_min, np.pi / 2, n_angle)
        delta = [refractive_index(ly, energy, factors)[:, None] for ly in layers]
        r = fresnel(delta, [ly.thickness for ly in layers[:-1]], energy[:, None], angle[None, :])
        return cls(energy, angle, r)

    @classmethod
    def from_table(cls, energy, angle, values, n_energy: int = 1000, n_angle: int = 500):
        """Table R(energy, angle) with angle[0] = 0 allowed, resampled
        on a fine grid: linear in the energy, log R by a monotone cubic in the angle. R goes to
        1 at angle 0 below 1/20 of the smallest positive angle, also if the
        table says otherwise."""
        return cls._resample([(np.asarray(energy, float), np.asarray(angle, float),
                               np.asarray(values, float))], n_energy, n_angle)

    @classmethod
    def _resample(cls, tables, n_energy=1000, n_angle=500):
        e = np.geomspace(tables[0][0][0], tables[-1][0][-1], n_energy)
        smallest = min(t[1][t[1] > 0].min() for t in tables)
        a = np.geomspace(smallest / 20, np.pi / 2, n_angle)
        out = np.zeros((n_energy, n_angle))
        for te, ta, tv in tables:           # tables in order of energy; the last one wins
            m = e >= te[0] * (1 - 1e-12) if te is not tables[0][0] else np.ones(len(e), bool)
            # log R by a monotone cubic in the angle: tables are coarse where R falls
            # steeply, and straight lines in R would lie well above it
            log_r = np.log(np.maximum(tv, 1e-20))
            by_angle = np.exp(PchipInterpolator(ta, log_r, axis=1)(np.clip(a, ta[0], ta[-1])))
            i = np.clip(np.searchsorted(te, e[m], side="right") - 1, 0, len(te) - 2)
            f = np.clip((e[m] - te[i]) / (te[i + 1] - te[i]), 0, 1)[:, None]
            out[m] = (1 - f) * by_angle[i] + f * by_angle[i + 1]
        return cls(e, a, out)

    @classmethod
    def read_synrad3d(cls, path):
        """Reflectivity file of synrad3d (namelists &table and &row)."""
        text = Path(path).read_text()
        tables = []
        for block in re.split(r"&table", text)[1:]:
            def num(key):
                return float(re.search(key + r"\s*=\s*([-+.\deEdD]+)", block).group(1))
            head = block[:block.index("/")].replace("\n", " ") if "/" in block else block
            head = re.sub(r"!.*?(?=\w+\s*=|$)", " ", head)
            ang = np.array([float(v) for v in
                            re.search(r"angles\s*=\s*([-+.\deE,\s]+)", head).group(1)
                            .replace(",", " ").split()])
            rows = np.array([[float(v) for v in r.replace(",", " ").split()]
                             for r in re.findall(r"p_reflect\s*=\s*([^/]+)/", block)])
            en = num("energy_min") + num("energy_delta") * np.arange(len(rows))
            tables.append((en, np.radians(ang), rows))
        if not tables:
            raise ValueError(f"no &table in {path}")
        tables.sort(key=lambda t: t[0][0])
        return cls._resample(tables)


def _step(grid):
    d = np.diff(grid)
    return 1.0 / d[0] if np.allclose(d, d[0], rtol=1e-6) else None


def _locate(grid, inv, x):
    n = len(grid)
    if inv is not None:
        u = np.clip((x - grid[0]) * inv, 0.0, n - 1.0)
        i = np.minimum(u.astype(np.int64), n - 2)
        return i, u - i
    i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, n - 2)
    return i, np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
