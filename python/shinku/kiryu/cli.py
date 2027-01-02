"""``shinku-kiryu chamber.toml``: pressures in a chamber described by a text file.
The file is explained in docs/chambers.md.
``shinku-kiryu convert 5e-9 mbar``: units, to Pa and SI if no other is given."""

from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..inputfile import InputError
from ..result import Result, no_window, save
from . import chamber as shapes
from .chamber import Chamber
from .conductance import conductance, speed_at
from .gas import Adsorption, Diffusion, PowerLaw, bake, table
from .model import Model, write_profile
from .profile import Profile, curve
from .pumpdown import pump_down
from .thermal import Outgassing
from .units import convert, si_unit

LENGTH = {"m": 1.0, "cm": 1e-2, "mm": 1e-3}
SPEED = {"m3/s": 1.0, "l/s": 1e-3}
KINDS = {"pipe": {"shape", "length", "start", "direction", "up", "to", "after", "ends", "solid"},
         "box": {"size", "center", "solid"},
         "bend": {"shape", "radius", "angle", "start", "direction", "toward", "after", "ends"},
         "stl": {"file", "scale", "solid"}}
SECTIONS = {"title", "length_unit", "speed_unit", "model", "part", "mark", "pump", "gas", "line",
            "curve", "conductance", "speed", "wall_temperature", "pump_down",
            "adsorption"}


@dataclass(repr=False)
class ChamberResult(Result):
    """What an input file of a chamber gives. pressure: ``shinku.kiryu.model.Result``, None without
    [[gas]]; lines: {name: pressure along a [[line]] or [[curve]]}; text: conductances, speeds,
    balance."""

    title: str
    text: str
    pressure: object = None
    lines: dict = field(default_factory=dict)
    history: object = None      # ``shinku.kiryu.pumpdown.History`` with [pump_down]

    def report(self) -> str:
        """The text of report.txt."""
        return self.text

    def write(self, out):
        """Report, 3D page, VTK file, tables and figures into the folder ``out``."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.txt").write_text(self.text + "\n", encoding="utf-8")
        if self.pressure is None:
            return
        if self.history is not None:
            self.history.write_csv(out / "history.csv")
        self.pressure.write_html(out / "wall.html", self.title)
        self.pressure.write_vtk(out / "wall.vtk")
        for name, q in self.lines.items():
            if isinstance(q, Profile):
                q.write_csv(out / f"{name}.csv")
            else:
                write_profile(out / f"{name}.csv", q)
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("no figures: they need matplotlib", file=sys.stderr)
        else:
            d = self._drawings()
            save({k: d[k] for k in [*self.lines, *["history"][:self.history is not None]]}, out)

    def _drawings(self) -> dict:
        from . import plots
        if self.pressure is None:
            return {}
        out = {k: lambda ax, k=k, q=q: plots.plot_pressure(
            q, ax, title=k, xlabel="distance along the line [m]") for k, q in self.lines.items()}
        if self.history is not None:
            out["history"] = lambda ax: plots.plot_history(self.history, ax)
        out.setdefault("wall", lambda ax: plots.plot_wall(self.pressure, ax=ax))
        out.setdefault("balance", lambda ax: plots.plot_balance(self.pressure, ax))
        return out


def _only(row, names, where):
    extra = set(row) - set(names)
    if extra:
        raise InputError(f"{where}: unknown entry {', '.join(sorted(extra))}; "
                         f"possible: {', '.join(sorted(names))}")


def _need(row, name, where):
    if name not in row:
        raise InputError(f"{where}: {name} is missing")
    return row[name]


def _shape(q, u, where):
    if isinstance(q, (int, float)):
        return shapes.circle(u * q)
    if isinstance(q, dict) and len(q) == 1:
        (kind, size), = q.items()
        if kind in ("circle", "rectangle", "ellipse", "racetrack", "polygon"):
            size = u * np.asarray(size, dtype=float)
            return getattr(shapes, kind)(*([size] if size.ndim != 1 else size))
    raise InputError(f"{where}: a shape is a diameter or {{rectangle = [width, height]}}, "
                     "{ellipse = ...}, {racetrack = ...}, {polygon = [[x, y], ...]}")


def build(data, folder=Path(".")) -> Chamber:
    """The ``Chamber`` of an input file."""
    _only(data, SECTIONS, "file")
    u = _unit(data, "length_unit", LENGTH, "m")
    ch = Chamber(int(data.get("model", {}).get("n_arc", 48)))
    for k, row in enumerate(data.get("part", []), 1):
        row = dict(row)
        name = row.pop("name", None)
        where = f"part {name or k}"
        if not isinstance(name, str):
            raise InputError(f"{where}: name is missing")
        kind = row.pop("kind", "pipe")
        if kind not in KINDS:
            raise InputError(f"{where}: kind must be one of {', '.join(KINDS)}")
        _only(row, KINDS[kind], where)
        for q in ("shape", "to"):
            if q in row:
                row[q] = _shape(row[q], u, where)
        for q in ("length", "radius", "start", "center", "size"):
            if q in row:
                row[q] = u * np.asarray(row[q], dtype=float)
        if "ends" in row:
            row["ends"] = [e or None for e in row["ends"]]
        needed = {"pipe": ("shape", "length"), "box": ("size",), "stl": ("file",),
                  "bend": ("shape", "radius", "angle")}[kind]
        args = [_need(row, q, where) for q in needed]
        rest = {q: v for q, v in row.items() if q not in needed}
        if kind == "stl":
            args[0] = folder / args[0]
            rest.setdefault("scale", u)
        getattr(ch, kind)(name, *args, **rest)
    if not ch._mesh:
        raise InputError("no part: describe the chamber with [[part]]")
    for k, row in enumerate(data.get("mark", []), 1):
        where = f"mark {k}"
        _only(row, {"tag", "center", "size", "of"}, where)
        ch.mark(_need(row, "tag", where), u * np.asarray(_need(row, "center", where), dtype=float),
                u * np.asarray(_need(row, "size", where), dtype=float), row.get("of"))
    return ch


def _unit(data, name, units, default):
    q = data.get(name, default)
    if q not in units:
        raise InputError(f"{name}: one of {', '.join(units)}")
    return units[q]


def _place(row, u, where):
    if ("tag" in row) == ("center" in row):
        raise InputError(f"{where}: give either tag, or center and radius")
    if "tag" in row:
        return {"tag": row["tag"]}
    return {"center": u * np.asarray(row["center"], dtype=float),
            "radius": u * _need(row, "radius", where)}


def _table(path):
    """x, y, z of a text file, with commas or blanks; lines that are no numbers are left out."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        try:
            rows.append([float(x) for x in line.replace(",", " ").split()[:3]])
        except ValueError:
            continue
    return [r for r in rows if len(r) == 3]


def _decay(row, u, where, heat):
    """The law of [[gas]] decay = {...}; heat: the bakeout of the surface."""
    if row is None:
        return None
    where += ", decay"
    if not isinstance(row, dict) or ("power" in row) == ("thickness" in row):
        raise InputError(f"{where}: give {{power = ...}} or {{thickness = ..., diffusivity = ...}}")
    try:
        if "power" in row:
            _only(row, {"power", "at", "hold"}, where)
            return PowerLaw(**row)
        _only(row, {"thickness", "diffusivity", "at", "hold", "energy", "age", "reference"}, where)
        _need(row, "diffusivity", where)
        return Diffusion(**{**row, "thickness": u * row["thickness"],
                            "energy": 1e3 * row.get("energy", 0.0), "temperature": heat})
    except (ValueError, TypeError) as err:
        raise InputError(f"{where}: {err}") from err


def _heat(row, room):
    """Temperatures against time of [pump_down] bake = {...}, {tag: pairs}; None: all surfaces."""
    if "bake" not in row:
        return {}
    where = "pump_down, bake"
    q = row["bake"]
    _only(q, {"temperature", "start", "duration", "ramp", "tags"}, where)
    try:
        h = bake(*(_need(q, n, where) for n in ("temperature", "start", "duration")),
                 q.get("ramp", 7200.0), room)
        table(h)
    except (ValueError, TypeError) as err:
        raise InputError(f"{where}: {err}") from err
    return {tag: h for tag in q.get("tags", [None])}


def _pump_down(row, model, heat):
    where = "pump_down"
    _only(row, {"until", "from", "per_decade", "start", "off", "bake"}, where)
    end = _need(row, "until", where)
    first = row.get("from", min(1.0, 1e-3 * end))
    if not 0 < first < end:
        raise InputError(f"{where}: from and until [s] must increase from above 0")
    n = int(np.ceil(np.log10(end / first) * row.get("per_decade", 10))) + 1
    times = np.geomspace(first, end, max(n, 2))
    for h in heat.values():                 # show the bakeout, too
        t = np.array([q[0] for q in h])
        t = np.concatenate([np.linspace(a, b, 17) for a, b in zip(t, t[1:])])
        times = np.union1d(times, t[(t > first) & (t < end)])
    times = times[np.r_[True, np.diff(times) > 1e-9 * end]]
    return pump_down(model, times, row.get("start"), row.get("off", ()),
                     temperature=heat.get(None, heat) if heat else None)


def run(data, folder=Path("."), rays=None):
    """(text, result or None, {line name: profile}, history or None) of an input file."""
    ch = build(data, folder)
    u, v = _unit(data, "length_unit", LENGTH, "m"), _unit(data, "speed_unit", SPEED, "m3/s")
    m = data.get("model", {})
    _only(m, {"size", "rays", "temperature", "n_arc", "seed"}, "model")
    temperature = m.get("temperature", 293.15)
    out, profiles, result, history = [], {}, None, None
    for k, row in enumerate(data.get("conductance", []), 1):
        where = f"conductance {k}"
        _only(row, {"from", "to", "gases", "n"}, where)
        a, b = _need(row, "from", where), _need(row, "to", where)
        r = conductance(ch, a, b, row.get("gases", ["H2", "N2", "CO", "CO2"]),
                        row.get("n", 200_000), temperature)
        out.append(f"conductance {a} -> {b}: transmission {r.transmission:.4f}")
        out += [f"  {g:5}{1e3 * r.value[g]:10.4g} +- {1e3 * r.error[g]:.2g} l/s" for g in r.value]
    for k, row in enumerate(data.get("speed", []), 1):
        where = f"speed {k}"
        _only(row, {"at", "gases", "n"}, where)
        at, sticking, speeds = _need(row, "at", where), {}, {}
        for q in data.get("pump", []):
            if "tag" not in q:
                raise InputError(f"{where}: pumps must be given by tag")
            if "speed" in q:
                speeds[q["tag"]] = {g: v * x for g, x in q["speed"].items()}
            else:
                sticking[q["tag"]] = q.get("sticking", 0.0)
        gases = row.get("gases") or list(dict.fromkeys(
            g for q in [*speeds.values(), *[s for s in sticking.values() if isinstance(s, dict)]]
            for g in q)) or ["H2", "N2", "CO", "CO2"]
        r = speed_at(ch, at, sticking, speeds, gases, row.get("n", 200_000), temperature)
        out.append(f"effective speed at {at} (all pumps together)")
        out += [f"  {g:5}{1e3 * r.speed[g]:10.4g} +- {1e3 * r.error[g]:.2g} l/s" for g in r.speed]
    if "gas" in data or "pump_down" in data:
        size = u * _need(m, "size", "model")
        model = Model(ch, size, rays or m.get("rays", 1024), temperature, m.get("seed", 1))
        try:
            model.wall_temperature(data.get("wall_temperature", {}))
        except (KeyError, ValueError, TypeError) as err:
            raise InputError(f"wall_temperature: {err.args[0]}") from err
        for k, row in enumerate(data.get("pump", []), 1):
            where = f"pump {row.get('name', k)}"
            _only(row, {"name", "tag", "center", "radius", "speed", "sticking"}, where)
            s = row.get("speed")
            if s is not None and not isinstance(s, dict):
                raise InputError(f"{where}: speed = {{N2 = ..., H2 = ...}}")
            model.pump(row.get("name", row.get("tag", f"pump {k}")), **_place(row, u, where),
                       speed=None if s is None else {g: v * x for g, x in s.items()},
                       sticking=row.get("sticking"))
        heat = _heat(data.get("pump_down", {}), temperature)
        for k, row in enumerate(data.get("adsorption", []), 1):
            where = f"adsorption {k}"
            _only(row, {"tag", "gas", "coverage", "density", "energy", "sticking", "frequency"}, where)
            if "pump_down" not in data:
                raise InputError(f"{where}: only with [pump_down]; it does not change a steady state")
            q = {n: row[n] for n in ("density", "sticking", "frequency") if n in row}
            try:
                if "energy" in row:
                    q["energy"] = tuple(1e3 * np.broadcast_to(np.asarray(row["energy"], float), 2))
                model.adsorption(_need(row, "tag", where), {row.get("gas", "H2O"): Adsorption(**q)},
                                 row.get("coverage", 1.0))
            except (KeyError, ValueError, TypeError) as err:
                raise InputError(f"{where}: {err.args[0]}") from err
        for k, row in enumerate(data.get("gas", []), 1):
            where = f"gas {row.get('name', k)}"
            _only(row, {"name", "tag", "center", "radius", "rate", "total", "energy", "temperature",
                        "reference", "decay"}, where)
            if ("rate" in row) == ("total" in row):
                raise InputError(f"{where}: give either rate [Pa m^3/(s m^2)] or total [Pa m^3/s]")
            place = _place(row, u, where)
            q = row.get("rate", row.get("total"))
            if ("energy" in row) != ("temperature" in row) or "reference" in row and (
                    "energy" not in row):
                raise InputError(f"{where}: a warm surface needs energy [kJ/mol] and temperature "
                                 "[K]; reference [K] is the temperature of the rate")
            if "energy" in row:
                e = row["energy"]
                q = {g: Outgassing(x, 1e3 * (e[g] if isinstance(e, dict) else e),
                                   row.get("reference", temperature))(row["temperature"])
                     for g, x in q.items()}
            model._spread(row.get("name", row.get("tag", f"gas {k}")),
                          model._where(place.get("tag"), place.get("center"), place.get("radius")),
                          q, "total" in row, _decay(row.get("decay"), u, where,
                                                    heat.get(None, heat.get(row.get("tag")))))
        if "pump_down" in data:
            history = _pump_down(data["pump_down"], model, heat)
            p = history.mean()["total"]
            out += [f"after {t:9.3g} s: {q:.3e} Pa, mean on the wall"
                    for t, q in zip(history.time[::-10][::-1], p[::-10][::-1])]
            out += ["", f"state after {history.time[-1]:g} s"]
            result = history.state()
        else:
            result = model.solve()
        out.append(result.report())
        for k, row in enumerate(data.get("line", []), 1):
            where = f"line {row.get('name', k)}"
            _only(row, {"name", "from", "to", "n"}, where)
            a, b = (u * np.asarray(_need(row, q, where), dtype=float) for q in ("from", "to"))
            profiles[row.get("name", f"line{k}")] = result.along(a, b, row.get("n", 101))
        for k, row in enumerate(data.get("curve", []), 1):
            where = f"curve {row.get('name', k)}"
            _only(row, {"name", "points", "file", "n", "step", "smooth"}, where)
            if ("points" in row) == ("file" in row):
                raise InputError(f"{where}: give either points or file")
            if "step" in row and "n" in row:
                raise InputError(f"{where}: give step or n, not both")
            try:
                p = row["points"] if "points" in row else _table(folder / row["file"])
                p = u * np.asarray(p, dtype=float)
                step = u * row["step"] if "step" in row else None
                p = curve(p, step, None if step else row.get("n", 101), row.get("smooth", False))
            except (ValueError, OSError) as err:
                raise InputError(f"{where}: {err}") from err
            profiles[row.get("name", f"curve{k}")] = result.on_curve(p)
    elif not out:
        raise InputError("nothing to compute: give [[gas]], [pump_down], [[conductance]] or [[speed]]")
    return "\n".join(out), result, profiles, history


def _convert(argv) -> int:
    ap = argparse.ArgumentParser(prog="shinku-kiryu convert", description="Convert pressures, "
                                 "pumping speeds, gas flows and outgassing.")
    ap.add_argument("value", type=float)
    ap.add_argument("unit", help='for example mbar, Torr, l/s, "mbar l/s", "Torr l/(s cm2)"')
    ap.add_argument("to", nargs="?", help="default: the SI unit, Pa for a pressure")
    ap.add_argument("--temperature", type=float, default=293.15,
                    help="[K], for molecules and sccm (default 293.15)")
    a = ap.parse_args(argv)
    try:
        to = a.to or si_unit(a.unit)
        print(f"{a.value:g} {a.unit} = {convert(a.value, a.unit, to, a.temperature):.6g} {to}")
    except ValueError as e:
        print(f"shinku-kiryu: {e}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    """The command ``shinku-kiryu``."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["convert"]:
        return _convert(argv[1:])
    if argv[:1] == ["gauges"]:
        from .gauges import main as gauges
        return gauges(argv[1:])
    if argv[:1] == ["scrubbing"]:
        from .scrubbing import main as scrubbing
        return scrubbing(argv[1:])
    if argv[:1] == ["factor"]:
        from .factor import main as factor
        return factor(argv[1:])
    ap = argparse.ArgumentParser(prog="shinku-kiryu", description="Molecular-flow pressure, "
                                 "conductance and effective pumping speed of a chamber. "
                                 "Units: shinku-kiryu convert 5e-9 mbar. "
                                 "Measured pressures: shinku-kiryu gauges table.csv, "
                                 "shinku-kiryu scrubbing first.csv second.csv .... "
                                 "From the gauges to the beam: shinku-kiryu factor factor.toml")
    ap.add_argument("input", help="TOML file, see docs/chambers.md")
    ap.add_argument("-o", "--output", help="folder for the results (default: name of the file)")
    ap.add_argument("--rays", type=int, help="rays per cell instead of those of the file")
    a = ap.parse_args(argv)
    try:
        import tomllib
    except ImportError:             # Python 3.10
        try:
            import tomli as tomllib
        except ImportError:
            print("shinku-kiryu: needs Python 3.11, or pip install tomli", file=sys.stderr)
            return 1
    path = Path(a.input)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            text, result, profiles, history = run(data, path.parent, a.rays)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"shinku-kiryu: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
            return 1
        finally:
            for q in dict.fromkeys(str(w.message) for w in notes):
                print(f"shinku-kiryu: warning: {q}", file=sys.stderr)
    print(text)
    out = Path(a.output or path.stem)
    no_window()
    ChamberResult(data.get("title", path.stem), text, result, profiles, history).write(out)
    print(f"\nwrote {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
