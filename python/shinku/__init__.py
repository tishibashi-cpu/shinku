"""Shinku: vacuum-system simulation for accelerators, driven by SAD lattices.

``load`` reads any input file and returns a ``Case`` to change and run; ``Lattice`` is a ring of SAD
with its optics (docs/python.md). The parts are in ``shinku.kosen`` (light and heat),
``shinku.kiryu`` (gas and pressure), ``shinku.kagero`` (beam lifetime) and ``shinku.hamon``
(impedance, new).
"""

__version__ = "0.3.1"
_FROM = {"load": "case", "Case": "case", "Result": "result", "InputError": "inputfile",
         "Lattice": "sad.lattice", "SadError": "sad.runner"}
__all__ = ["Case", "InputError", "Lattice", "Result", "SadError", "load"]


def __getattr__(name):
    if name not in _FROM:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = globals()[name] = getattr(import_module(f".{_FROM[name]}", __name__), name)
    return value


def __dir__():
    return sorted({*globals(), *__all__})
