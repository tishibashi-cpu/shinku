"""From the gauges to the beam: the factor on the mean of the gauges, with its range, from a
one-dimensional model of a ring or a long line (``shinku-kiryu factor``, docs/factor.md)."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._ordered import ordered
from ..inputfile import EACH, NEED, InputError, _filled, _number, _pair, only, read_toml
from .chamber import circle, ellipse, racetrack, rectangle
from .conductance import duct
from .gas import MOLAR_MASS, mean_speed
from .gauges import SERIES, check_series, read_series
from .line import Line

SENSITIVITY = {"H2": 0.45, "CO": 1.05, "CO2": 1.4, "CH4": 1.4, "H2O": 1.0, "N2": 1.0, "Ar": 1.3}
TABLES = {
    "line": {"length": NEED, "ring": True, "cell": 0.1, "leave_out": EACH, "temperature": 293.15},
    "light": {"file": NEED, "column": "photons_absorbed_per_s_m", "floor": 0.02},
    "yield": {"alpha": 0.7, "vary": EACH},
    "mixture": {"gases": NEED, "gauges": EACH, "where": "gauge", "vary": {}},
    "gauges": {"file": NEED, "pump": EACH, "sensitivity": {}, "vary": {}},
    "measured": {"file": NEED, "column": "p_Pa", "lowest": 0.0, "smooth": 0.0,
                 **{k: EACH for k in SERIES}},
    "output": {"folder": EACH, "samples": 300, "seed": 1, "figures": True},
}
LISTS = {
    "duct": {"s": EACH, "diameter": EACH, "ellipse": EACH, "racetrack": EACH, "rectangle": EACH,
             "conductance": EACH, "file": EACH},
    "pump": {"name": NEED, "s": EACH, "range": EACH, "file": EACH, "speed": NEED, "port": EACH,
             "vary": EACH, "vary_port": EACH},
    "section": {"name": NEED, "s": NEED},
}
KINDS = {"reading": "as the gauges read it (N2 equivalent)", "total": "true total pressure",
         "scattering": "N2 with the same scattering on the beam"}


def scattering(gas) -> float:
    """Sum of Z^2 over the atoms of the molecule, relative to N2."""
    from ..kagero.scatter import atoms
    return sum(n * z * z for z, n in atoms(gas).items()) / 98


# ---- the input file ----

def _limits(row, k, where):
    if k in row:
        _pair(row[k], f"{where} {k}")
        if row[k][0] <= 0:
            raise InputError(f"{where}: {k} is [low, high] above 0")


def _gases(row, k, where, known=None):
    """{gas: number}; a single number is that of N2 and follows the speed of the molecules."""
    v = row[k]
    if _number(v) and known is not None:
        row[k] = v = {g: v * mean_speed(g) / mean_speed("N2") for g in known}
    if not isinstance(v, dict) or not all(_number(x) and x >= 0 for x in v.values()):
        raise InputError(f"{where}: {k} is a table such as {{ H2 = 0.6, CO = 0.4 }}")
    bad = sorted(set(v) - set(MOLAR_MASS))
    if bad:
        raise InputError(f"{where}: {k}: unknown gas {', '.join(bad)}")


def _places(x, where, k="s"):
    """[from, to] or a list of them."""
    q = x if isinstance(x, list) and x and isinstance(x[0], list) else [x]
    for r in q:
        _pair(r, f"{where} {k}", up=False)
    return q


def complete(data) -> dict:
    """The input with all defaults filled in; raises ``InputError``."""
    only(data, {"title", *TABLES, *LISTS}, "file")
    out = {"title": str(data.get("title", "From the gauges to the beam"))}
    for k, spec in TABLES.items():
        if k in data or k in ("yield", "output"):
            out[k] = _filled(data.get(k, {}), spec, f"[{k}]", k)
        elif k != "measured":
            raise InputError(f"[{k}] is missing")
    for k, spec in LISTS.items():
        rows = data.get(k, [])
        if not isinstance(rows, list):
            raise InputError(f"[[{k}]] needs double brackets")
        out[k] = [_filled(r, spec, f"[[{k}]] {i + 1}", k) for i, r in enumerate(rows)]
    q = out["line"]
    if not (_number(q["length"]) and q["length"] > 0 and 0 < q["cell"] <= q["length"] / 3):
        raise InputError("[line]: length above 0, with at least three cells")
    q["leave_out"] = _places(q["leave_out"], "[line]", "leave_out") if "leave_out" in q else []
    m = out["mixture"]
    _gases(m, "gases", "[mixture]")
    gases = [g for g, v in m["gases"].items() if v > 0]
    if not gases:
        raise InputError("[mixture]: gases needs at least one gas")
    if m["where"] not in ("gauge", "beam", "unknown"):
        raise InputError('[mixture]: where is "gauge", "beam" or "unknown"')
    if set(SERIES) & set(out.get("measured", {})):
        check_series(out["measured"], "[measured]")
        if "column" in data["measured"]:
            raise InputError("[measured]: column does not go with a table against time; use columns")
    s = out["gauges"]
    _gases(s, "sensitivity", "[gauges]")
    s["sensitivity"] = {**SENSITIVITY, **s["sensitivity"]}
    for row, where in ((m, "[mixture]"), (s, "[gauges]")):
        for g in row["vary"]:
            if g not in gases:
                raise InputError(f"{where}: vary has {g}, which is not in the mixture")
            _limits(row["vary"], g, f"{where} vary")
    _limits(out["yield"], "vary", "[yield]")
    if not out["duct"]:
        raise InputError("[[duct]] is missing")
    for i, r in enumerate(out["duct"]):
        where = f"[[duct]] {i + 1}"
        if len(set(r) - {"s"}) != 1:
            raise InputError(f"{where}: one of diameter, ellipse, racetrack, rectangle, "
                             "conductance and file")
        if "s" in r:
            r["s"] = _places(r["s"], where)
    for r in out["pump"]:
        where = f"[[pump]] {r['name']}"
        if len({"s", "range", "file"} & set(r)) != 1:
            raise InputError(f"{where}: one of s, range and file")
        if "s" in r:
            r["s"] = r["s"] if isinstance(r["s"], list) else [r["s"]]
            if not all(_number(x) for x in r["s"]):
                raise InputError(f"{where}: s is a place or a list of places [m]")
        if "range" in r:
            r["range"] = _places(r["range"], where, "range")
        _gases(r, "speed", where, gases)
        if "port" in r:
            _gases(r, "port", where, gases)
        elif "vary_port" in r:
            raise InputError(f"{where}: vary_port needs port")
        for k in ("vary", "vary_port"):
            _limits(r, k, where)
    if not out["pump"]:
        raise InputError("[[pump]] is missing")
    names = [r["name"] for r in out["pump"]]
    if len(set(names)) < len(names):
        raise InputError("[[pump]]: a name is there twice")
    if "pump" in s and s["pump"] not in names:
        raise InputError(f"[gauges]: there is no [[pump]] {s['pump']}")
    for r in out["section"]:
        r["s"] = _places(r["s"], f"[[section]] {r['name']}")
    return out


# ---- the model ----

@dataclass
class Case:
    """One solution: partial pressures on the beam {gas: [Pa]} at the middle of the cells, and
    the readings of the gauges [Pa]."""

    pressure: dict
    reading: np.ndarray
    factor: dict = field(default_factory=dict)      # of ``KINDS``


class Model:
    """Pressure along the line for the input d (``complete``). The gas follows the photons:
    n (n / mean)^-alpha per metre, in the same way for each gas; its amount for each gas follows
    from the mixture found at the gauges, and the level is free."""

    def __init__(self, d, folder=".", *, duct_backend=None):
        if duct_backend not in (None, "cpu", "metal", "verify", "auto", "adaptive"):
            raise ValueError("invalid duct_backend")
        from ..kagero.pressure import _column, _read, inside
        self.d, folder = d, Path(folder)
        q = d["line"]
        self.length, self.ring = float(q["length"]), q["ring"]
        self.edges = np.linspace(0, self.length, int(np.ceil(self.length / q["cell"])) + 1)
        self.s = 0.5 * (self.edges[1:] + self.edges[:-1])
        self.step = self.edges[1]
        self.gases = [g for g, v in d["mixture"]["gases"].items() if v > 0]
        self._inside = lambda s, r: inside(s, r, self.length)
        # light
        path = folder / d["light"]["file"]
        rows = _read(path)
        x, n = _column(rows, "s_m", path), _column(rows, d["light"]["column"], path)
        self.photons = self._mean(x, n)
        if np.any(n < 0) or not self.photons.any():
            raise InputError(f"{path}: no photons")
        # ducts
        self.duct = np.full(len(self.s), np.nan)
        for r in d["duct"]:
            m = self._inside(self.s, r.get("s"))
            if "file" in r:
                path = folder / r["file"]
                rows = _read(path)
                x, c = _column(rows, "s_m", path), _column(rows, "conductance_m4_per_s", path)
                if np.any(c <= 0):
                    raise InputError(f"{path}: a conductance is not above 0")
                # what adds up along the line is the resistance
                self.duct[m] = 1 / np.mean([self._at(x, 1 / c, self.edges[:-1] + u * self.step)
                                            for u in (0.1, 0.3, 0.5, 0.7, 0.9)], axis=0)[m]
            elif "conductance" in r:
                self.duct[m] = r["conductance"]
            else:
                shape = {"diameter": circle, "ellipse": ellipse, "racetrack": racetrack,
                         "rectangle": rectangle}
                k = next(k for k in shape if k in r)
                v = r[k] if isinstance(r[k], list) else [r[k]]
                self.duct[m] = duct(shape[k](*v), backend=duct_backend)
        if np.isnan(self.duct).any():
            raise InputError(f"no [[duct]] at s = {self.s[np.isnan(self.duct)][0]:g} m")
        # pumps: number, or metres, in each cell
        self.pumps = {}
        for r in d["pump"]:
            w = np.zeros(len(self.s))
            if "s" in r:
                np.add.at(w, self._cell(r["s"], f"[[pump]] {r['name']}"), 1.0)
            elif "range" in r:
                for a, b in r["range"]:
                    self._spread(w, a, b, 1.0)
            else:
                path = folder / r["file"]
                rows = _read(path)
                f = _column(rows, "factor", path) if "factor" in rows[0] else np.ones(len(rows))
                if "from_m" in rows[0]:
                    for a, b, c in zip(_column(rows, "from_m", path), _column(rows, "to_m", path), f):
                        self._spread(w, a, b, c)
                else:
                    np.add.at(w, self._cell(_column(rows, "s_m", path), path), f)
            self.pumps[r["name"]] = w
        self.speeds = {r["name"]: r["speed"] for r in d["pump"]}
        self.ports = {r["name"]: r["port"] for r in d["pump"] if "port" in r}
        # gauges
        path = folder / d["gauges"]["file"]
        rows = _read(path)
        k = next((k for k in ("gauge", "name") if k in rows[0]), None)
        if k is None:
            raise InputError(f"{path}: no column gauge")
        self.names = [r[k].strip() for r in rows]
        if len(set(self.names)) < len(self.names):
            raise InputError(f"{path}: a gauge is there twice")
        at = _column(rows, "s_m", path)
        self.at = self.s[self._cell(at, path)]
        self.gauge_s = at
        one = d["gauges"].get("pump")
        self.beside = [(r.get("pump") or "").strip() or one for r in rows]
        for g, p in zip(self.names, self.beside):
            if p is not None and p not in self.ports:
                raise InputError(f"gauge {g}: [[pump]] {p} needs port, the way from the beam to it")
        out = d["line"]["leave_out"]
        self.used = ~self._inside(self.gauge_s % self.length, out) if out else np.ones(len(at), bool)
        self.counted = ~self._inside(self.s, out) if out else np.ones(len(self.s), bool)
        if not self.used.any() or not self.counted.any():
            raise InputError("[line]: leave_out leaves no gauge or no beam pipe")
        names = d["mixture"].get("gauges", self.names)
        bad = sorted(set(names) - set(self.names))
        if bad:
            raise InputError(f"[mixture]: no gauge {', '.join(bad)}")
        self.reference = np.isin(self.names, names)
        self.fit = self.logged = None
        if "measured" in d:
            q = d["measured"]
            if "current" in q:
                self.logged = read_series(q, folder)
                self._rows = self.logged.rows()
            else:
                self._rows = _read(folder / q["file"])
            self.fit = q

    def _mean(self, x, y):
        """Mean of a table over each cell, so that no narrow peak is missed."""
        x = x % self.length if self.ring else x
        k = np.argsort(x, kind="stable")
        x, y = x[k], y[k]
        inner = np.unique(np.concatenate([self.edges, x[(x > 0) & (x < self.length)]]))
        v = self._at(x, y, inner)
        total = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(inner))]
        return np.diff(np.interp(self.edges, inner, total)) / np.diff(self.edges)

    def _at(self, x, y, s):
        k = np.argsort(x % self.length if self.ring else x, kind="stable")
        if self.ring:
            return np.interp(s, x[k] % self.length, y[k], period=self.length)
        return np.interp(s, x[k], y[k])

    def _cell(self, s, where):
        s = np.asarray(s, dtype=float)
        if self.ring:
            s = s % self.length
        if np.any((s < 0) | (s > self.length)):
            raise InputError(f"{where}: a place outside the line")
        return np.minimum((s / self.step).astype(int), len(self.s) - 1)

    def _spread(self, w, a, b, factor):
        parts = [(a, b)]
        if self.ring:
            a, b = a % self.length, a % self.length + (b - a) % self.length
            parts = [(a, min(b, self.length)), (0.0, b - self.length)]
        for lo, hi in parts:
            w += factor * np.clip(np.minimum(self.edges[1:], hi) - np.maximum(self.edges[:-1], lo),
                                  0, None)

    # ---- what is not known ----

    def ranges(self) -> dict:
        """{(what, name): (low, high)}: alpha itself, and factors on everything else."""
        d, out = self.d, {}
        if "vary" in d["yield"]:
            out["alpha", ""] = tuple(d["yield"]["vary"])
        for r in d["pump"]:
            for k in ("vary", "vary_port"):
                if k in r:
                    out["speed" if k == "vary" else "port", r["name"]] = tuple(r[k])
        out.update({("mixture", g): tuple(v) for g, v in d["mixture"]["vary"].items()})
        out.update({("sensitivity", g): tuple(v) for g, v in d["gauges"]["vary"].items()})
        return out

    def draw(self, rng) -> dict:
        """Each factor even in the logarithm between its limits, alpha even."""
        x = {k: float(rng.uniform(*r) if k[0] == "alpha" else np.exp(rng.uniform(*np.log(r))))
             for k, r in self.ranges().items()}
        if self.d["mixture"]["where"] == "unknown":
            x["where", ""] = str(rng.choice(["beam", "gauge"]))
        return x

    def through(self, x, gas):
        """Pressure at each gauge / pressure on the beam there. Beside a pump of speed S at the
        end of a port of conductance C this is C / (C + S)."""
        out = np.ones(len(self.names))
        for p in set(self.beside) - {None}:
            c = self.ports[p].get(gas, 0.0) * x.get(("port", p), 1.0)
            v = self.speeds[p].get(gas, 0.0) * x.get(("speed", p), 1.0)
            if v > 0:
                out[[b == p for b in self.beside]] = c / (c + v)
        return out

    def solve(self, x=None) -> Case:
        """The pressures for the values x (as from ``draw``), else those of the input."""
        x, d = x or {}, self.d
        mean = self.photons.mean()
        n = np.maximum(self.photons, d["light"]["floor"] * mean)
        gas = n * (n / mean) ** -x.get(("alpha", ""), d["yield"]["alpha"]) / mean * np.diff(self.edges)
        mix, sens = d["mixture"], d["gauges"]["sensitivity"]
        where = x.get(("where", ""), mix["where"])
        p, way = {}, {}
        for g in self.gases:
            line = Line(self.edges, self.duct * mean_speed(g) / mean_speed("N2"), self.ring)
            line.gas = gas
            for name, w in self.pumps.items():
                v = self.speeds[name].get(g, 0.0) * x.get(("speed", name), 1.0)
                if name in self.ports and v > 0:
                    c = self.ports[name].get(g, 0.0) * x.get(("port", name), 1.0)
                    v = c * v / (c + v)
                line.speed = line.speed + v * w
            if not line.speed.any():
                raise InputError(f"nothing pumps {g}; give it a speed or take it out of [mixture]")
            p[g] = line.solve()
            way[g] = self.through(x, g)
        at = {g: np.interp(self.at, self.s, v) for g, v in p.items()}
        for g in self.gases:        # the mixture seen at the gauges fixes the gas of each kind
            # not known where: the case in between
            seen = at[g] * way[g] ** {"beam": 0.0, "gauge": 1.0, "unknown": 0.5}[where]
            f = mix["gases"][g] * x.get(("mixture", g), 1.0) / seen[self.reference].mean()
            p[g], at[g] = p[g] * f, at[g] * f
        read = sum(sens[g] * x.get(("sensitivity", g), 1.0) * way[g] * at[g] for g in self.gases)
        level = 1e-8 / read[self.used].mean()
        c = Case({g: v * level for g, v in p.items()}, read * level)
        c.factor = self.factors(c, x)
        return c

    def weights(self, x=None) -> dict:
        """{kind: {gas: weight}} of the partial pressures in the reading of a gauge, the total
        pressure and the scattering on the beam. x: factors on the
        sensitivities, {("sensitivity", gas): factor}."""
        sens = self.d["gauges"]["sensitivity"]
        return {"reading": {g: sens[g] * (x or {}).get(("sensitivity", g), 1.0) for g in self.gases},
                "total": dict.fromkeys(self.gases, 1.0),
                "scattering": {g: scattering(g) for g in self.gases}}

    def factors(self, c: Case, x=None, cells=None, gauges=None) -> dict:
        """{kind: mean on the beam / mean of the gauges}."""
        cells = self.counted if cells is None else cells
        gauges = self.used if gauges is None else gauges
        return {k: float(sum(w[g] * c.pressure[g] for g in self.gases)[cells].mean()
                         / c.reading[gauges].mean()) for k, w in self.weights(x).items()}

    def fitted(self, c: Case, x=None):
        """With measured readings: the pressure brought to each gauge (``GaugeFit``), and the
        factors on the mean of the gauges that were compared."""
        from ..kagero.pressure import fit_gauges
        q = self.fit
        rows = [{"gauge": n, "s_m": s, "reading_Pa": r} for n, s, r, u in
                zip(self.names, self.gauge_s, c.reading, self.used) if u]
        f = fit_gauges(self._rows, rows, q["lowest"], q["smooth"],
                       self.length if self.ring else 1e9, q["column"], q["file"], "the model")
        y = f.along(self.s)
        return f, {k: float((sum(w[g] * c.pressure[g] for g in self.gases) * y)[self.counted].mean()
                            / f.measured.mean()) for k, w in self.weights(x).items()}


# ---- the command ----

@dataclass
class Result:
    """What ``run`` gives."""

    model: Model
    case: Case
    fit: object                 # GaugeFit or None
    fitted: dict                # factors with it
    values: list                # what was drawn
    varied: dict                # {kind: array}
    varied_fit: dict
    influence: list             # (what, name, low, high, {kind: (at low, at high)})


def run(d, folder=".", say=None, *, workers=1, duct_backend=None) -> Result:
    """Compute the factors for the input d (``complete``) with their ranges. folder: where its files
    are; say: progress callback. workers: threads for independent samples.
    duct_backend selects cpu, auto, adaptive, metal or verify for geometric duct initialization.
    """
    m = Model(d, folder, duct_backend=duct_backend)
    case = m.solve()
    fit, fitted = m.fitted(case) if m.fit else (None, {})
    n = d["output"]["samples"] if m.ranges() or d["mixture"]["where"] == "unknown" else 0
    if say:
        say(f"{len(m.s)} cells, {len(m.names)} gauges, {n} variants")
    rng, values, a, b = np.random.default_rng(d["output"]["seed"]), [], [], []

    def sample(x):
        c = m.solve(x)
        return x, c.factor, m.fitted(c, x)[1] if m.fit else None

    for x, result, measured in ordered(sample, (m.draw(rng) for _ in range(n)), workers):
        values.append(x)
        a.append(result)
        if m.fit:
            b.append(measured)
    influence = []
    for k, r in (m.ranges() if n else {}).items():
        lo, hi = (m.solve({k: v}).factor for v in r)
        influence.append((*k, *r, {q: (lo[q], hi[q]) for q in KINDS}))
    if n and d["mixture"]["where"] == "unknown":
        lo, hi = (m.solve({("where", ""): v}).factor for v in ("beam", "gauge"))
        influence.append(("mixture found at", "", "beam", "gauge",
                          {q: (lo[q], hi[q]) for q in KINDS}))
    influence.sort(key=lambda q: -abs(np.log(q[4]["scattering"][1] / q[4]["scattering"][0])))
    return Result(m, case, fit, fitted, values, {k: np.array([q[k] for q in a]) for k in KINDS},
                  {k: np.array([q[k] for q in b]) for k in KINDS} if b else {}, influence)


def report(r: Result) -> str:
    """The text of report.txt."""
    m, c = r.model, r.case
    n = len(r.values)
    out = [m.d["title"], "", "factor on the mean of the gauges -> mean pressure on the beam"]

    def lines(central, varied):
        for k, text in KINDS.items():
            t = f"  {text:42s} {central[k]:6.3g}"
            if n:
                q = np.percentile(varied[k], [2.5, 50, 97.5])
                t += f"   variants {q[1]:6.3g}  (95 %: {q[0]:.3g} to {q[2]:.3g})"
            out.append(t)
    lines(c.factor, r.varied)
    if r.fit:
        out += ["", f"the same with the pressure brought to each of {len(r.fit.s)} measured gauges "
                f"(their mean: {r.fit.measured.mean():.3g} Pa)"]
        lines(r.fitted, r.varied_fit)
        q = np.quantile(r.fit.ratio, [0.16, 0.5, 0.84])
        out.append(f"  measured / calculated: 68 % within {q[0] / q[1]:.2f} to {q[2] / q[1]:.2f} of "
                   "the median")
        out += [f"  left out, {k}: {len(v)}" for k, v in r.fit.left.items()]
        if m.logged:
            out += [f"  {q}" for q in m.logged.text()]
    out += ["", f"gauges in the mean: {m.used.sum()} of {len(m.names)}; beam pipe in the mean: "
            f"{m.counted.sum() * m.step:.0f} of {m.length:.0f} m"]
    way = {g: m.through({}, g)[m.used].mean() for g in m.gases}
    out += ["", "gas     share on the beam   gauge / beam at the same place   sensitivity"]
    total = sum(v[m.counted].mean() for v in c.pressure.values())
    out += [f"  {g:5s} {100 * c.pressure[g][m.counted].mean() / total:8.1f} %   {way[g]:16.2f}"
            f"   {m.d['gauges']['sensitivity'][g]:23.2f}" for g in m.gases]
    if r.influence:
        out += ["", "varied alone, factor for scattering at the low / high end; total"]
        out += [f"  {(k + ' ' + name).strip()[:34]:34s} {a!s:>6} / {b!s:<6}"
                f" {y['scattering'][0]:6.3g} / {y['scattering'][1]:<6.3g}"
                f" {y['total'][0]:6.3g} / {y['total'][1]:<6.3g}" for k, name, a, b, y in r.influence]
    if m.d["section"]:
        out += ["", "section                        gauges   factor: reading   total   scattering"]
        for q in m.d["section"]:
            cells = m._inside(m.s, q["s"])
            g = m._inside(m.gauge_s % m.length if m.ring else m.gauge_s, q["s"])
            if g.any() and cells.any():
                f = m.factors(c, None, cells, g)
                out.append(f"  {q['name'][:28]:28s} {g.sum():6d}   {f['reading']:15.3g} "
                           f"{f['total']:7.3g}   {f['scattering']:10.3g}")
            else:
                out.append(f"  {q['name'][:28]:28s} {g.sum():6d}   no gauge")
    if n:
        v, k = (r.varied_fit, r.fitted) if r.fit else (r.varied, c.factor)
        q = np.percentile(v["scattering"], [2.5, 97.5]) / k["scattering"]
        q = min(q[0], 1.0), max(q[1], 1.0)
        out += ["", "for shinku-kagero: "
                + ("file = orbit.csv, readings = gauges.csv, gauges = the measured table, "
                   if r.fit else f"gauges = the measured table, factor = {k['scattering']:.3g}, ")
                + f"range = [{q[0]:.2g}, {q[1]:.3g}]"]
    out += ["", "One dimension; gas from the light only, at a level that the gauges set. For a measured "
            "mean, leave out", "gauges at their lower limit and subtract the pressure without beam."]
    return "\n".join(out) + "\n"


def write(r: Result, out, figures=True):
    """report.txt, tables (CSV) and, with ``figures``, the figure into the folder ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m, c = r.model, r.case

    def table(name, head, rows):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(head)
            w.writerows([[f"{v:.8g}" if isinstance(v, float) else v for v in q] for q in rows])
    (out / "report.txt").write_text(report(r), encoding="utf-8")
    level = float(np.median(r.fit.ratio)) if r.fit else 1.0
    table("orbit.csv", ["s_m", *(f"p_{g}_Pa" for g in m.gases), "photons_per_s_m"],
          np.column_stack([m.s, *(v * level for v in c.pressure.values()), m.photons]).tolist())
    table("gauges.csv", ["gauge", "s_m", "reading_Pa", "in_mean"],
          [[g, float(s), float(v * level), int(u)]
           for g, s, v, u in zip(m.names, m.gauge_s, c.reading, m.used)])
    if m.logged:
        m.logged.write(out / "measured.csv")
    if r.values:
        keys = list(r.values[0])
        more = [f"fitted_{k}" for k in r.varied_fit]
        table("variants.csv", [*(" ".join(k).strip() for k in keys), *KINDS, *more],
              [[*(x[k] for k in keys), *(float(v[i]) for v in r.varied.values()),
                *(float(v[i]) for v in r.varied_fit.values())] for i, x in enumerate(r.values)])
    if figures:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from .plots import plot_factor
        except ImportError:
            return
        import matplotlib.pyplot as plt
        fig = plot_factor(r)
        fig.savefig(out / "factor.png", dpi=150)
        plt.close(fig)


def main(argv) -> int:
    """The command ``shinku-kiryu factor``."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="shinku-kiryu factor", description="Factor from the mean of "
                                 "the gauges to the mean pressure on the beam, see docs/factor.md.")
    ap.add_argument("input", help="TOML file")
    ap.add_argument("-o", "--output", help="folder for the results (default: name of the file)")
    a = ap.parse_args(argv)
    path = Path(a.input)
    try:
        d = complete(read_toml(path))
        r = run(d, path.parent, print)
    except (InputError, OSError, ValueError) as e:
        print(f"shinku-kiryu: {e}", file=sys.stderr)
        return 1
    out = Path(a.output or (path.parent / d["output"].get("folder", path.stem + "_out")))
    write(r, out, d["output"]["figures"])
    print(report(r))
    print(f"results in {out}")
    return 0
