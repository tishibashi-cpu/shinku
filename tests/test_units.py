import numpy as np
import pytest

from shinku.kiryu import cli
from shinku.kiryu.units import KINDS, convert, si_unit


def test_pascal_is_the_default():
    assert convert(5e-9, "mbar") == pytest.approx(5e-7)
    assert convert(1.0, "Torr") == pytest.approx(133.322368, rel=1e-8)
    assert convert(1, "atm", "Torr") == pytest.approx(760)
    assert si_unit("mbar") == "Pa"
    assert convert(3e-8, "Pa") == 3e-8


def test_other_quantities():
    assert convert(300, "L/s") == pytest.approx(0.3)
    assert convert(3600, "m^3/h", "l/s") == pytest.approx(1000)
    assert convert(1, "mbar l/s") == pytest.approx(0.1)
    assert convert(1, "mbar l/(s cm^2)") == pytest.approx(1000)
    # 1 sccm = 4.478e17 molecules/s at any temperature; density of air at 0 deg C (Loschmidt)
    for t in (273.15, 300.0):
        assert convert(1, "sccm", "molecules/s", t) == pytest.approx(4.47796e17, rel=1e-5)
    assert convert(1, "atm", "molecules/m3", 273.15) == pytest.approx(2.686780e25, rel=1e-6)


def test_round_trip_and_arrays():
    x = np.array([1e-9, 2.0])
    for si, units in KINDS.values():
        for u in units:
            assert convert(convert(x, si, u), u) == pytest.approx(x)


def test_wrong_units():
    with pytest.raises(ValueError, match="pressure"):
        convert(1, "mbar", "l/s")
    with pytest.raises(ValueError, match="unknown unit"):
        convert(1, "psi2")


def test_command(capsys):
    assert cli.main(["convert", "5e-9", "mbar"]) == 0
    assert capsys.readouterr().out == "5e-09 mbar = 5e-07 Pa\n"
    assert cli.main(["convert", "1", "mbar", "l/s"]) == 1
