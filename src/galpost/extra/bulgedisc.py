# galpost - galaxy post-processing for OpenGadget/MUPPI simulations
# Copyright (C) 2026 INAF - Istituto Nazionale di Astrofisica and
#                    Università degli Studi di Trieste
# Authors: Giuseppe Murante (INAF - Osservatorio Astrofisico di Torino),
#          Pierluigi Monaco (Università degli Studi di Trieste)
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Bulge/disc decomposition of the face-on stellar mass profile: Sersic bulge plus
exponential disc with a break (tag BulgeDiscFit, file bdfit.*).
"""

from __future__ import annotations

import math

import numpy as np

from .common import GalaxyView, radius_value, write_table
from .elliptical import _bn, sersic_sigma, sersic_total
from .structure import half_mass_radius_2d

NMIN_PART = 10       # minimum number of star particles of a fitted bin
FLOOR = 0.05         # error floor (dex), added in quadrature to the Poisson error
N_MAX = 8.0          # upper limit of the Sersic index
PARAMS = ("log10 Sigma_e", "R_e", "n", "log10 Sigma_0", "h_in", "h_out", "R_break")


def broken_exponential(R, log_s0, h1, h2, rb):
    """Exponential disc with scale length h1 inside rb and h2 outside (continuous)."""
    return 10.0 ** log_s0 * np.exp(-np.minimum(R, rb) / h1 - np.maximum(R - rb, 0.0) / h2)


def broken_exponential_mass(Rmax, log_s0, h1, h2, rb):
    """Mass within Rmax, in units of Sigma x length^2."""
    def part(R, h):                                   # int_0^R x exp(-x/h) dx
        return h * h * (1.0 - math.exp(-R / h) * (1.0 + R / h))
    s0 = 10.0 ** log_s0
    r1 = min(Rmax, rb)
    m = s0 * part(r1, h1)
    if Rmax > rb:
        m += s0 * math.exp(-rb / h1 + rb / h2) * (part(Rmax, h2) - part(rb, h2))
    return 2.0 * math.pi * m


def sersic_mass(Rmax, log_sig_e, re, n):
    """Mass of the Sersic profile within the projected radius Rmax (0 without bulge)."""
    if not np.isfinite(re):
        return 0.0
    from scipy.special import gammainc
    return (sersic_total(log_sig_e, math.log10(re), n)
            * gammainc(2.0 * n, _bn(n) * (Rmax / re) ** (1.0 / n)))


def fit_bulge_disc(R, sigma, count, rhalf, rmin, rmax, nmin=0.5):
    """Least-squares fit of log10 Sigma(R) with Sersic + broken exponential.

    The bulge is kept only if it improves on the broken exponential alone by the
    Bayesian information criterion, N ln(chi2_disc / chi2) > 3 ln N: without this
    test part of a pure disc can be fitted as a bulge. All starting points and
    limits scale with the projected half-mass radius rhalf; the best of 12
    starting points is kept.

    Returns (parameters as in PARAMS, rms of the residuals in dex, parameters at
    a limit, rms of the disc-only fit); R_e and n are NaN without bulge. With too
    few bins everything is NaN."""
    from scipy.optimize import least_squares
    bad = np.full(7, np.nan), np.nan, [], np.nan
    ok = (R >= rmin) & (R <= rmax) & (count >= NMIN_PART) & (sigma > 0)
    if ok.sum() < 10 or not rhalf > 0 or rmax <= 0.6 * rhalf:
        return bad
    x, y = R[ok], np.log10(sigma[ok])
    err = np.hypot(FLOOR, 1.0 / (np.log(10.0) * np.sqrt(count[ok])))

    def res(q):
        mod = sersic_sigma(x, q[0], math.log10(q[1]), q[2]) + broken_exponential(x, *q[3:])
        return (np.log10(np.maximum(mod, 1e-300)) - y) / err

    def res_disc(q):
        return (np.log10(np.maximum(broken_exponential(x, *q), 1e-300)) - y) / err

    def rms(f):
        return float(np.sqrt(np.mean((f.fun * err) ** 2)))
    top = y.max()
    lo = np.array([top - 6, 0.02 * rhalf, nmin, top - 6, 0.1 * rhalf, 0.08 * rhalf, 0.5 * rhalf])
    hi = np.array([top + 3, 1.5 * rhalf, N_MAX, top + 3, 5.0 * rhalf, 5.0 * rhalf, rmax])
    disc = None
    for h0 in (0.4, 0.7, 1.2):
        for b0 in (0.65, 0.8):
            q0 = np.clip([top, h0 * rhalf, 0.4 * rhalf, b0 * rmax], lo[3:] + 1e-3 * (hi - lo)[3:],
                         hi[3:] - 1e-3 * (hi - lo)[3:])
            f = least_squares(res_disc, q0, bounds=(lo[3:], hi[3:]), x_scale=(hi - lo)[3:])
            if disc is None or f.cost < disc.cost:
                disc = f
    best = None
    for n0 in (nmin + 0.1, 1.5, 3.0):
        for h0 in (0.7, 1.2):
            for b0 in (0.65, 0.8):
                q0 = np.array([top - 0.3, 0.3 * rhalf, n0, top - 0.5, h0 * rhalf, 0.4 * rhalf,
                               b0 * rmax])
                q0 = np.clip(q0, lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
                f = least_squares(res, q0, bounds=(lo, hi), x_scale=hi - lo)
                if best is None or f.cost < best.cost:
                    best = f
    nb = len(x)
    if nb * math.log(max(disc.cost, 1e-300) / max(best.cost, 1e-300)) > 3.0 * math.log(nb):
        q, f, first = best.x, best, 0
    else:
        q, f, first = np.concatenate([[-np.inf, np.nan, np.nan], disc.x]), disc, 3
    lim = [PARAMS[i] for i in range(first, 7)
           if min(q[i] - lo[i], hi[i] - q[i]) < 1e-3 * (hi[i] - lo[i])]
    return q, rms(f), lim, rms(disc)


def _auto_rmin(view):
    """Plummer-equivalent stellar softening at the snapshot redshift (physical kpc)."""
    u = view.d.units
    eps = u.gparam("SofteningStarsMaxPhys") or u.gparam("SofteningStars")
    if not eps:
        return 0.5
    return eps * u.length_kpc * (1.0 + u.redshift) * view.d.header.time


def bulge_disc_fit(names, params, view: GalaxyView, log=print):
    """Sersic + broken-exponential fit of the face-on stellar surface density of
    the stars within rgal (file bdfit.*)."""
    g = view.g
    st = view.of(4) & (view.r <= g.rgal)
    R, m = view.R[st], view.mass[st]
    nan = dict(bt_fit=np.nan, re_bulge=np.nan, n_bulge=np.nan, h_in=np.nan, h_out=np.nan,
               r_break=np.nan)
    if len(R) < 100:
        log(f"   galaxy {g.gal_id}: BulgeDiscFit skipped, {len(R)} star particles")
        return nan
    rhalf = half_mass_radius_2d(R, m)

    def opt(tag, default):
        s = str(params[tag]).strip().lower()
        return default() if s == "auto" else radius_value(s, g)
    rmin = opt("BulgeFitRmin", lambda: _auto_rmin(view))
    rmax = min(opt("BulgeFitRmax", lambda: 2.0 * rhalf), g.rgal)
    nmin = float(params["BulgeFitNmin"])
    dr = rmax / int(params["BulgeFitBins"])
    edges = dr * np.arange(int(math.ceil(g.rgal / dr - 1e-9)) + 1)
    edges[-1] = g.rgal
    rmid = 0.5 * (edges[1:] + edges[:-1])
    cnt, _ = np.histogram(R, bins=edges)
    sig = np.histogram(R, bins=edges, weights=m)[0] / (math.pi * np.diff(edges ** 2) * 1.0e6)

    def masses(q):
        return (1.0e6 * sersic_mass(g.rgal, *q[:3]), 1.0e6 * broken_exponential_mass(g.rgal, *q[3:]))
    q, rms, lim, rms_disc = fit_bulge_disc(rmid, sig, cnt, rhalf, rmin, rmax, nmin)
    if not np.isfinite(rms):
        log(f"   galaxy {g.gal_id}: BulgeDiscFit: too few bins between {rmin:.3g} and {rmax:.3g} kpc")
        return nan
    mb, md = masses(q)
    bt = mb / (mb + md)
    # sensitivity to the choices of the fit: range over 8 variants (the reference included)
    var = [bt]
    for k, (a, b, c) in enumerate((a, b, c) for a in (1.0, 2.8) for b in (1.0, 1.2) for c in (1.0, 0.6)):
        if k:
            p, s, _, _ = fit_bulge_disc(rmid, sig, cnt, rhalf, a * rmin, min(b * rmax, g.rgal), c * nmin)
            if np.isfinite(s):
                b1, d1 = masses(p)
                var.append(b1 / (b1 + d1))
    bulge = bool(np.isfinite(q[1]))
    sb = sersic_sigma(rmid, q[0], math.log10(q[1]), q[2]) if bulge else np.zeros(len(rmid))
    sd = broken_exponential(rmid, *q[3:])
    with np.errstate(divide="ignore", invalid="ignore"):
        dex = np.where(sig > 0, np.log10(sig / (sb + sd)), np.nan)
    used = (rmid >= rmin) & (rmid <= rmax) & (cnt >= NMIN_PART)
    write_table(names.per_gal("bdfit", g.gal_id),
                ["R_min (kpc)", "R_max (kpc)", "R_mid (kpc)", "stellar surface density (Msun/pc^2)",
                 "number of star particles", "Sersic component (Msun/pc^2)",
                 "broken exponential disc (Msun/pc^2)", "log10(data/model) (dex)",
                 "1 if the bin is used in the fit"],
                np.column_stack([edges[:-1], edges[1:], rmid, sig, cnt, sb, sd, dex, used]),
                header_lines=[
                    f"Sersic + broken exponential fit of the face-on stellar mass profile of galaxy "
                    f"{g.gal_id}, stars within rgal",
                    f"fit range {rmin:.4f} - {rmax:.4f} kpc, n >= {nmin:g}; rms residual = {rms:.5f} dex "
                    f"(disc only: {rms_disc:.5f} dex)",
                    "no bulge: the broken exponential alone is preferred (BIC)" if not bulge else
                    f"Sersic: R_e = {q[1]:.5f} kpc, n = {q[2]:.4f}, Sigma_e = {10 ** q[0]:.5e} Msun/pc^2",
                    f"disc: h_in = {q[4]:.5f} kpc, h_out = {q[5]:.5f} kpc, R_break = {q[6]:.5f} kpc, "
                    f"Sigma_0 = {10 ** q[3]:.5e} Msun/pc^2",
                    f"masses within rgal: bulge = {mb:.5e} Msun, disc = {md:.5e} Msun, "
                    f"stars = {m.sum():.5e} Msun",
                    f"B/T = {bt:.5f}; range over {len(var)} variants of the fit = "
                    f"{min(var):.5f} - {max(var):.5f}",
                    "parameters at a limit: " + (", ".join(lim) if lim else "none")])
    return dict(bt_fit=bt, re_bulge=q[1], n_bulge=q[2], h_in=q[4], h_out=q[5], r_break=q[6])
