# galpost - galaxy post-processing for OpenGadget/MUPPI simulations
# Copyright (C) 2026 INAF - Istituto Nazionale di Astrofisica and
#                    Università degli Studi di Trieste
# Authors: Giuseppe Murante (INAF - Osservatorio Astrofisico di Torino),
#          Pierluigi Monaco (Università degli Studi di Trieste)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Synthetic tests of the extra analyses."""
import math
import numpy as np
import pytest

from galpost.extra.common import G, solar_log_ratio
from galpost.extra.structure import circularity_energy, spherical_potential


class _FakeView:
    """Point mass at the centre + test stars on circular orbits in the x-y plane."""
    def __init__(self, n=200, mpoint=1e11, sign=1.0):
        rng = np.random.default_rng(5)
        r = rng.uniform(1.0, 20.0, n)
        phi = rng.uniform(0, 2 * np.pi, n)
        vc = np.sqrt(G * mpoint / r)
        pos = np.column_stack([r * np.cos(phi), r * np.sin(phi), np.zeros(n)])
        vel = sign * np.column_stack([-vc * np.sin(phi), vc * np.cos(phi), np.zeros(n)])
        self.pos = np.vstack([[0, 0, 0], pos])
        self.vel = np.vstack([[0, 0, 0], vel])
        self.mass = np.r_[mpoint, np.full(n, 1e-6 * mpoint / n)]
        self.type = np.r_[1, np.full(n, 4)]
        self.r = np.sqrt((self.pos ** 2).sum(1))

        class G_:
            rvir = 50.0
        self.g = G_()

    def of(self, t):
        return self.type == t


def test_spherical_potential_point_mass():
    r = np.array([0.0])
    m = np.array([1e10])
    rg = np.array([1.0, 10.0])
    phi, menc = spherical_potential(r, m, rg)
    np.testing.assert_allclose(phi, -G * 1e10 / rg, rtol=1e-12)


def test_circularity_energy_circular_orbits():
    eps, st, _ = circularity_energy(_FakeView(sign=+1.0), 50.0)
    np.testing.assert_allclose(eps, 1.0, atol=5e-3)
    eps, st, _ = circularity_energy(_FakeView(sign=-1.0), 50.0)
    np.testing.assert_allclose(eps, -1.0, atol=5e-3)


def test_solar_ratio():
    # [Fe/H] of the Sun is 0 by construction; mass ratio Fe/H ~ 1.3e-3 / 0.74
    assert abs(10 ** solar_log_ratio("Fe") - 1.29e-3 / 0.738) / (1.29e-3 / 0.738) < 0.05


def test_shrinking_sphere_finds_dense_clump():
    from galpost.track import shrinking_sphere
    rng = np.random.default_rng(7)
    clump = rng.normal([10.0, 20.0, 30.0], 0.5, (300, 3))        # main clump
    other = rng.normal([60.0, 20.0, 30.0], 3.0, (150, 3))        # smaller, diffuse one
    c = shrinking_sphere(np.vstack([clump, other]), np.array([30.0, 20.0, 30.0]), 1e5, False)
    assert np.linalg.norm(c - [10.0, 20.0, 30.0]) < 0.3


def test_so_radius_uniform_sphere():
    from galpost.track import so_radius
    rng = np.random.default_rng(8)
    n, R, M = 200000, 100.0, 1e12
    r = R * rng.random(n) ** (1.0 / 3.0)                          # uniform sphere
    rho = M / (4.0 / 3.0 * math.pi * R ** 3)
    # threshold = half the mean density -> R_delta ~ R (density drops to 0 outside)
    rd, md = so_radius(r, np.full(n, M / n), rho / 400.0, 200.0)
    assert abs(rd - R) / R < 0.01 and abs(md - M) / M < 0.01


def test_bar_strength_ignores_outer_satellite(tmp_path):
    """A2max comes from the inner bar, not from a satellite at the edge of rgal."""
    import types
    from galpost.extra.structure import bar_strength
    rng = np.random.default_rng(7)
    n = 400000
    R = rng.exponential(3.0, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    x, y = R * np.cos(phi), R * np.sin(phi)
    bar = R < 3.0
    x[bar] *= 1.3                                     # elongated inner region: a bar along x
    y[bar] *= 0.8
    sat = rng.normal([22.0, 0.0, 0.0], 0.5, (40000, 3))
    pos = np.vstack([np.column_stack([x, y, rng.normal(0, 0.3, n)]), sat])
    g = types.SimpleNamespace(gal_id=0, rgal=24.0, rvir=240.0)
    v = types.SimpleNamespace(g=g, pos=pos, mass=np.ones(len(pos)), z=pos[:, 2],
                              r=np.linalg.norm(pos, axis=1), type=np.full(len(pos), 4))
    v.of = lambda t: v.type == t
    names = types.SimpleNamespace(per_gal=lambda pre, gid: str(tmp_path / f"{pre}.gal{gid}"))
    params = dict(ExtraRmax="rgal", ExtraBins=30, ExtraLog=False, ExtraZmax=5.0,
                  BarRmax="auto")
    res = bar_strength(names, params, v)
    assert 0.2 < res["a2max"] < 0.6 and res["bar_length"] < 6.0
    params["BarRmax"] = "rgal"
    assert bar_strength(names, params, v)["a2max"] > 0.6     # old behaviour: the satellite


def _sample(sigma, n, rng, rmax=30.0):
    """n projected radii drawn from the surface density sigma(R)."""
    r = np.linspace(1e-4, rmax, 20001)
    c = np.cumsum(sigma(r) * r)
    return np.interp(rng.uniform(0, c[-1], n), c, r)


def _bd_view(R, rng, rgal=25.0):
    import types
    phi = rng.uniform(0, 2 * np.pi, len(R))
    pos = np.column_stack([R * np.cos(phi), R * np.sin(phi), np.zeros(len(R))])
    v = types.SimpleNamespace(g=types.SimpleNamespace(gal_id=0, rgal=rgal, rvir=10 * rgal),
                              pos=pos, R=R, r=R, mass=np.full(len(R), 1.0e5),
                              type=np.full(len(R), 4))
    v.of = lambda t: v.type == t
    return v


BD_PARAMS = dict(BulgeFitRmin="0.4", BulgeFitRmax="13", BulgeFitNmin=0.5, BulgeFitBins=48)


def test_broken_exponential_mass():
    from galpost.extra.bulgedisc import broken_exponential, broken_exponential_mass
    q = (2.0, 6.0, 2.5, 8.0)
    x = np.linspace(0, 20, 200001)
    y = 2 * np.pi * x * broken_exponential(x, *q)
    num = np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    assert abs(broken_exponential_mass(20.0, *q) / num - 1) < 1e-6


@pytest.mark.parametrize("n", [0.7, 2.0])
def test_bulge_disc_fit_recovers_input(tmp_path, n):
    import math
    import types
    from galpost.extra.bulgedisc import broken_exponential, bulge_disc_fit
    from galpost.extra.elliptical import sersic_sigma
    rng = np.random.default_rng(3)
    N, bt = 600000, 0.25
    R = np.concatenate([_sample(lambda r: sersic_sigma(r, 0.0, math.log10(1.5), n), int(bt * N), rng),
                        _sample(lambda r: broken_exponential(r, 0.0, 6.0, 2.5, 8.0), int((1 - bt) * N), rng)])
    v = _bd_view(R, rng)
    names = types.SimpleNamespace(per_gal=lambda pre, gid: str(tmp_path / f"{pre}.gal{gid}"))
    res = bulge_disc_fit(names, BD_PARAMS, v, log=lambda *a: None)
    print(res)
    assert abs(res["bt_fit"] - bt) < 0.05
    assert abs(res["re_bulge"] - 1.5) < 0.3 and abs(res["r_break"] - 8.0) < 0.5
    assert abs(res["h_out"] - 2.5) < 0.2
    assert np.loadtxt(tmp_path / "bdfit.gal0").shape[1] == 9


def test_bulge_disc_fit_pure_disc_and_few_particles(tmp_path):
    import types
    from galpost.extra.bulgedisc import broken_exponential, bulge_disc_fit
    rng = np.random.default_rng(4)
    names = types.SimpleNamespace(per_gal=lambda pre, gid: str(tmp_path / f"{pre}.gal{gid}"))
    R = _sample(lambda r: broken_exponential(r, 0.0, 6.0, 2.5, 8.0), 300000, rng)
    res = bulge_disc_fit(names, BD_PARAMS, _bd_view(R, rng), log=lambda *a: None)
    print(res)
    assert res["bt_fit"] < 0.05
    res = bulge_disc_fit(names, BD_PARAMS, _bd_view(R[:50], rng), log=lambda *a: None)
    assert np.isnan(res["bt_fit"])
