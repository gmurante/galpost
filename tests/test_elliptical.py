# galpost - galaxy post-processing for OpenGadget/MUPPI simulations
# Copyright (C) 2026 INAF - Istituto Nazionale di Astrofisica and
#                    Università degli Studi di Trieste
# Authors: Giuseppe Murante (INAF - Osservatorio Astrofisico di Torino),
#          Pierluigi Monaco (Università degli Studi di Trieste)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Synthetic tests of the sub-grid model handling and of the elliptical analyses."""
import math
import struct
import types

import numpy as np
import pytest

from galpost.extra import elliptical as ell
from galpost.extra.common import G
from galpost.gadget_io import Snapshot, detect_position_shift
from galpost.params import read_params
from galpost.particles import detect_subgrid


# ---------------------------------------------------------------- snapshots
def _rec(f, payload):
    f.write(struct.pack("<I", len(payload)) + payload + struct.pack("<I", len(payload)))


def _block(f, name, payload):
    _rec(f, name.ljust(4).encode() + struct.pack("<i", len(payload) + 8))
    _rec(f, payload)


def _info(entries):
    return b"".join(n.ljust(4).encode() + t.ljust(8).encode() + struct.pack("<i6i", d, *p)
                    for n, t, d, p in entries)


def _header(npart, nfiles=1, box=100.0):
    h = struct.pack("<6I6d2d2i6I2i4d2i6I", *npart, *([0.0] * 6), 1.0, 0.0, 1, 1, *npart,
                    1, nfiles, box, 0.25, 0.75, 0.73, 1, 1, 0, 0, 0, 0, 0, 0)
    return h.ljust(256, b"\0")


def _write(path, npart, blocks, info, nfiles=1, box=100.0):
    with open(path, "wb") as f:
        _block(f, "HEAD", _header(npart, nfiles, box))
        _block(f, "INFO", _info(info))
        for k, v in blocks.items():
            _block(f, k, v.tobytes())


def test_multifile_companion_name(tmp_path):
    """OpenGadget names companions snap_NNN.K.muppi."""
    info = [("POS", "FLOATN", 3, [1, 0, 0, 0, 0, 0]), ("EOUT", "FLOAT", 1, [1, 0, 0, 0, 0, 0])]
    for k in range(2):
        pos = np.full((2, 3), k + 1, np.float32)
        _write(tmp_path / f"snap_005.{k}", [2, 0, 0, 0, 0, 0], {"POS": pos}, info, nfiles=2)
        with open(tmp_path / f"snap_005.{k}.muppi", "wb") as f:
            _block(f, "EOUT", np.array([10 * k, 10 * k + 1], np.float32).tobytes())
    s = Snapshot(str(tmp_path / "snap_005"))
    assert "EOUT" in s.blocks
    assert np.allclose(s.read("EOUT", 0), [0, 1, 10, 11])
    assert detect_subgrid(s) == "muppi"


def test_subgrid_and_shift_detection(tmp_path):
    info = [("POS", "FLOATN", 3, [1, 0, 0, 0, 0, 0]), ("SFR", "FLOAT", 1, [1, 0, 0, 0, 0, 0])]
    pos = np.array([[-10.0, 5, 5], [20, -3, 1]], np.float32)
    _write(tmp_path / "snap_001", [2, 0, 0, 0, 0, 0],
           {"POS": pos, "SFR": np.array([0.0, 1.0], np.float32)}, info)
    s = Snapshot(str(tmp_path / "snap_001"))
    assert detect_subgrid(s) == "lt07"
    assert detect_position_shift(s) == pytest.approx(50.0)
    _write(tmp_path / "snap_002", [2, 0, 0, 0, 0, 0], {"POS": np.abs(pos)}, info[:1])
    s2 = Snapshot(str(tmp_path / "snap_002"))
    assert detect_subgrid(s2) == "none"
    assert detect_position_shift(s2) == 0.0


def test_logical_tag_off(tmp_path):
    p = tmp_path / "par"
    p.write_text("Snapshot snap_001\nVolumeDensity\nGalaxyType elliptical\nToomreQ 0\n"
                 "IFUKinematics on\nGadgetParamfile x\n")
    pr = read_params(str(p), check=False)
    assert pr["ToomreQ"] is False and pr["IFUKinematics"] is True
    from galpost.extra import _on
    assert not _on(pr, "ToomreQ", "elliptical")
    assert _on(pr, "SersicProfile", "elliptical")
    assert not _on(pr, "SersicProfile", "disk")
    assert _on(pr, "IFUKinematics", "disk")          # explicit wins


# ---------------------------------------------------------------- SH03
def test_sh03_cold_fraction():
    """x from SFR inverts GADGET's sfr = (1-beta) x m / t_sfr; x from u agrees."""
    from galpost.particles import ParticleData
    from galpost.units import CONST, Units
    gp = dict(FactorSN="0.1", FactorEVP="1000", TempSupernova="1e8", TempClouds="1000",
              MaxSfrTimescale="1.5", CritPhysDensity="0")
    u = Units(3.085678e21, 1.989e43, 1e5, 0.7, 0.0, False, True, True, gp)
    n = 50
    rng = np.random.default_rng(3)
    thr = 1e-3
    rho = thr * 10 ** rng.uniform(0.0, 2.0, n)
    rho[0] = thr                                        # densest = threshold estimate
    x_true = rng.uniform(0.6, 0.99, n)
    m = np.full(n, 1e-4)
    tsfr = 1.5 * np.sqrt(thr / rho)
    sfr_code = 0.9 * x_true * m / tsfr
    sfr = sfr_code * (u.unit_mass_g / CONST.SOLAR_MASS) / (u.unit_time_s / CONST.SEC_PER_YEAR)
    kmp = CONST.BOLTZMANN / CONST.PROTONMASS / CONST.GAMMA_MINUS1 / u.unit_velocity_cms ** 2
    X = CONST.HYDROGEN_MASSFRAC
    uc = kmp * 1000 / (4 / (1 + 3 * X))
    ush = kmp * 1e8 / (4 / (8 - 5 * (1 - X)))
    uh = ush / (1 + 1000 * (rho / thr) ** -0.8) + uc
    ueff = (1 - x_true) * uh + x_true * uc
    d = ParticleData.__new__(ParticleData)
    d.units = u
    d.header = types.SimpleNamespace(time=1.0)
    d.npart = np.array([n, 0, 0, 0, 0, 0])
    d.mass = (m * u.mass_msun).astype(np.float32)
    d.sfr = sfr.astype(np.float32)
    d.u = ueff.astype(np.float32)
    d._read = lambda name, t: rho.astype(np.float32)
    d._phys_dens_thresh = 0.0
    for k in ("mhot", "mcld", "msf", "ehot"):
        setattr(d, k, np.zeros(n, np.float32))
    d.mp = np.zeros(n, bool)
    d._sh03_phases()
    assert d.mp.all()
    assert np.allclose(d.mcld / d.mass, x_true, rtol=2e-3)
    assert d.sh03_info["dx_median"] < 2e-3
    assert d.sh03_info["rho_th_from"].startswith("minimum")


# ---------------------------------------------------------------- shapes, fits
def test_shape_iterative():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(200000, 3)) * [1.0, 0.6, 0.3]
    q, s, axes, _ = ell.shape_iterative(p, np.ones(len(p)), 3.0)
    assert q == pytest.approx(0.6, abs=0.03) and s == pytest.approx(0.3, abs=0.03)
    assert abs(axes[0][0]) > 0.99 and abs(axes[2][2]) > 0.99


def test_sersic_fit_recovers_n():
    R = np.logspace(-0.5, 1.7, 30)
    for n in (1.0, 4.0):
        sig = ell.sersic_sigma(R, 2.0, math.log10(5.0), n)
        p, chi2 = ell._fit_single(R, sig, np.full(len(R), 0.01), 5.0)
        assert p[2] == pytest.approx(n, rel=1e-3)
        assert 10 ** p[1] == pytest.approx(5.0, rel=1e-3)


def test_classify():
    assert ell.classify("dt_eps", -1, 0.7, np.nan)[0] == "disk"
    assert ell.classify("dt_eps", -1, 0.2, np.nan)[0] == "elliptical"
    assert ell.classify("kappa_co", -1, np.nan, 0.45)[0] == "disk"
    assert ell.classify("kappa_co", 0.5, np.nan, 0.45)[0] == "elliptical"


def test_two_maxwellian():
    rng = np.random.default_rng(2)
    v1 = np.linalg.norm(rng.normal(size=(40000, 3)) * 200, axis=1)
    v2 = np.linalg.norm(rng.normal(size=(60000, 3)) * 600, axis=1)
    s1, s2, f1, _ = ell._two_maxwellian(np.concatenate([v1, v2]), np.ones(100000))
    assert s1 == pytest.approx(200, rel=0.05) and s2 == pytest.approx(600, rel=0.05)
    assert f1 == pytest.approx(0.4, abs=0.03)


# ---------------------------------------------------------------- IFU
def _view(pos, vel, mass, rgal=20.0):
    r = np.linalg.norm(pos, axis=1)
    v = types.SimpleNamespace(pos=pos, vel=vel, mass=mass, type=np.full(len(mass), 4), r=r,
                              R=np.hypot(pos[:, 0], pos[:, 1]), z=pos[:, 2],
                              g=types.SimpleNamespace(gal_id=0, rgal=rgal))
    v.of = lambda t: v.type == t
    return v


class _Names:
    def __init__(self, d):
        self.d = d

    def per_gal(self, prefix, gid):
        return str(self.d / f"{prefix}.gal{gid}")


def test_lambda_r_rotator_vs_dispersion(tmp_path):
    rng = np.random.default_rng(4)
    n = 200000
    R = rng.exponential(3.0, n)
    phi = rng.uniform(0, 2 * math.pi, n)
    pos = np.column_stack([R * np.cos(phi), R * np.sin(phi), rng.normal(0, 0.3, n)])
    vrot = 200 * np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(n)])
    params = dict(Projections=0, IFUPixel="auto", IFUMinParticles=10)
    rhalf = [ell.half_radius(np.hypot(pos[:, 1], pos[:, 2]), np.ones(n), 20),
             ell.half_radius(np.hypot(pos[:, 0], pos[:, 2]), np.ones(n), 20),
             ell.half_radius(R, np.ones(n), 20)]
    disc = ell.ifu_kinematics(_Names(tmp_path), params,
                              _view(pos, vrot + rng.normal(0, 20, (n, 3)), np.ones(n)),
                              np.eye(3), rhalf)
    hot = ell.ifu_kinematics(_Names(tmp_path), params,
                             _view(pos, rng.normal(0, 200, (n, 3)), np.ones(n)), np.eye(3), rhalf)
    assert disc["lambda_re"] > 0.6 and hot["lambda_re"] < 0.15
    assert disc["fast_rot"] > 0.5 and hot["slow_rot"] >= 1 / 3
