"""H2 mass: MMOL block of the snapshot or pressure law (tag MolecularGas)."""
import numpy as np
import pytest

from galpost.particles import ParticleData


def _data(mmol):
    d = object.__new__(ParticleData)
    d.mp = np.array([True, True, False])
    d.mcld = np.array([100.0, 200.0, 50.0], dtype=np.float32)
    d.mmol = None if mmol is None else np.array(mmol, dtype=np.float32)
    return d


PRES = np.array([20000.0, 60000.0, 1.0])
LAW = [50.0, 150.0, 0.0]


@pytest.mark.parametrize("choice,mmol,expected", [
    ("auto", [10.0, 20.0, 0.0], [10.0, 20.0, 0.0]),
    ("snapshot", [10.0, 20.0, 0.0], [10.0, 20.0, 0.0]),
    ("pressure", [10.0, 20.0, 0.0], LAW),
    ("auto", None, LAW)])
def test_molecular_mass(choice, mmol, expected):
    got = _data(mmol).molecular_mass(PRES, {"MolecularGas": choice, "Pressure": 20000.0})
    np.testing.assert_allclose(got, expected)


def test_molecular_gas_errors():
    with pytest.raises(ValueError):
        _data(None).h2_from_snapshot("snapshot")
    with pytest.raises(ValueError):
        _data(None).h2_from_snapshot("krumholz")
