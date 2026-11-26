# galpost - galaxy post-processing for OpenGadget/MUPPI simulations
# Copyright (C) 2026 INAF - Istituto Nazionale di Astrofisica and
#                    Università degli Studi di Trieste
# Authors: Giuseppe Murante (INAF - Osservatorio Astrofisico di Torino),
#          Pierluigi Monaco (Università degli Studi di Trieste)
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Analyses of elliptical galaxies, groups and brightest cluster galaxies.

All quantities use the stellar inertia frame of the galaxy (x, y, z along the
major, intermediate and minor axes of the stars within rgal), independently
of the frame chosen for the ExtractGalaxies profiles. Projected quantities are
computed along the three axes and along `Projections` random directions; the
values in `scaling.*` are medians over all projections.

Units: kpc, km/s, Msun, as the other galpost outputs.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

from .common import G, GalaxyView, radius_value, write_table

__all__ = ["inertia_frame", "shape_iterative", "projections", "sersic_analysis",
           "spherical_kinematics", "ifu_kinematics", "mass_distribution", "so_masses",
           "apertures_and_bcg", "hot_gas_profiles", "classify"]

KPC_CM = 3.085678e21
MSUN_G = 1.989e33
MP_G = 1.6726e-24
KB_KEV = 8.617333e-8           # keV / K
KB_ERG = 1.380649e-16
X_H = 0.76
YR_S = 3.15576e7


# --------------------------------------------------------------------------
# classification (GalaxyType guess)
# --------------------------------------------------------------------------
def classify(criterion: str, threshold: float, dt_eps: float, kappa_co: float) -> Tuple[str, float]:
    """'disk' or 'elliptical' from D/T (eps(E) > DiscCircularity) or kappa_co."""
    c = criterion.lower()
    if c == "kappa_co":
        thr = 0.4 if threshold < 0 else threshold
        val = kappa_co
    else:
        thr = 0.5 if threshold < 0 else threshold
        val = dt_eps
    if not (val == val):
        return "elliptical", val
    return ("disk" if val > thr else "elliptical"), val


# --------------------------------------------------------------------------
# shapes and frames
# --------------------------------------------------------------------------
def shape_iterative(pos, m, a, niter=100, tol=1e-4, nmin=20):
    """Axis ratios q=b/a, s=c/a and axes (rows: major, intermediate, minor) of the
    particles within the ellipsoid of semi-major axis `a`, from the iterated
    reduced inertia tensor (e.g. Allgood et al. 2006)."""
    axes = np.eye(3)
    q = s = 1.0
    for _ in range(niter):
        x = pos @ axes.T
        r2 = x[:, 0] ** 2 + (x[:, 1] / q) ** 2 + (x[:, 2] / s) ** 2
        sel = (r2 <= a * a) & (r2 > 0)
        if sel.sum() < nmin:
            return np.nan, np.nan, np.eye(3), int(sel.sum())
        xs, ms, rs = pos[sel], m[sel], r2[sel]
        w = ms / rs
        I = np.einsum("i,ij,ik->jk", w, xs, xs) / w.sum()
        ev, evec = np.linalg.eigh(I)
        o = np.argsort(ev)[::-1]
        ev = np.maximum(ev[o], 0.0)
        new = evec[:, o].T
        qn, sn = math.sqrt(ev[1] / ev[0]), math.sqrt(ev[2] / ev[0])
        done = abs(qn - q) < tol and abs(sn - s) < tol
        q, s, axes = qn, sn, new
        if done:
            break
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    return q, s, axes, int(sel.sum())


def inertia_frame(view: GalaxyView, rmax: float):
    """Rotation (rows = major, intermediate, minor axis of the stars within
    rmax, in the frame of the view) and the axis ratios."""
    st = view.of(4)
    q, s, axes, n = shape_iterative(view.pos[st], view.mass[st], rmax)
    return axes, q, s


def projections(n_random: int, seed: int = 20261126):
    """Line-of-sight directions in the inertia frame: the three axes, then random."""
    out = [("major", np.array([1.0, 0, 0])), ("intermediate", np.array([0, 1.0, 0])),
           ("minor", np.array([0, 0, 1.0]))]
    rng = np.random.default_rng(seed)
    for k in range(max(0, n_random)):
        v = rng.normal(size=3)
        out.append((f"random{k + 1}", v / np.linalg.norm(v)))
    return out


def _sky_basis(los):
    los = los / np.linalg.norm(los)
    ref = np.array([0, 0, 1.0]) if abs(los[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(ref, los)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(los, e1)
    return e1, e2, los


def _project(pos, vel, los):
    e1, e2, n = _sky_basis(los)
    return pos @ e1, pos @ e2, vel @ n, (e1, e2, n)


# --------------------------------------------------------------------------
# Sersic fits
# --------------------------------------------------------------------------
def _bn(n):
    from scipy.special import gammaincinv
    return gammaincinv(2.0 * n, 0.5)


def sersic_sigma(R, log_sig_e, log_re, n):
    b = _bn(n)
    return 10.0 ** log_sig_e * np.exp(-b * ((R / 10.0 ** log_re) ** (1.0 / n) - 1.0))


def sersic_total(log_sig_e, log_re, n):
    from scipy.special import gamma
    b = _bn(n)
    return (2.0 * math.pi * n * math.exp(b) * b ** (-2.0 * n) * gamma(2.0 * n)
            * 10.0 ** log_sig_e * 10.0 ** (2.0 * log_re))


def _fit_single(R, sig, err, re0):
    from scipy.optimize import curve_fit
    f = lambda R, a, b, n: np.log10(sersic_sigma(R, a, b, n))
    k = np.argmin(np.abs(R - re0))
    p0 = [math.log10(max(sig[k], 1e-30)), math.log10(re0), 4.0]
    try:
        p, _ = curve_fit(f, R, np.log10(sig), p0=p0, sigma=err,
                         bounds=([-10, math.log10(R[0]) - 2, 0.3], [20, math.log10(R[-1]) + 2, 15.0]),
                         maxfev=20000)
        chi2 = float(np.mean(((f(R, *p) - np.log10(sig)) / err) ** 2))
        return p, chi2
    except Exception:
        return np.full(3, np.nan), np.nan


def _fit_double(R, sig, err, p1):
    from scipy.optimize import curve_fit

    def f(R, a1, b1, n1, a2, b2, n2):
        return np.log10(sersic_sigma(R, a1, b1, n1) + sersic_sigma(R, a2, b2, n2))
    if not np.all(np.isfinite(p1)):
        return np.full(6, np.nan), np.nan
    re = p1[1]
    p0 = [p1[0] + 0.5, re - 0.4, 2.0, p1[0] - 0.7, re + 0.5, 1.0]
    lo = [-10, math.log10(R[0]) - 2, 0.3, -10, math.log10(R[0]) - 2, 0.3]
    hi = [20, math.log10(R[-1]) + 2, 15.0, 20, math.log10(R[-1]) + 3, 15.0]
    try:
        p, _ = curve_fit(f, R, np.log10(sig), p0=p0, sigma=err, bounds=(lo, hi), maxfev=40000)
        if p[4] < p[1]:                       # component 2 = the outer one
            p = np.concatenate([p[3:], p[:3]])
        chi2 = float(np.mean(((f(R, *p) - np.log10(sig)) / err) ** 2))
        return p, chi2
    except Exception:
        return np.full(6, np.nan), np.nan


def half_radius(R, m, aperture):
    sel = R <= aperture
    if not sel.any():
        return np.nan
    o = np.argsort(R[sel])
    c = np.cumsum(m[sel][o])
    return float(np.interp(0.5 * c[-1], c, R[sel][o]))


def ellipticity_within(x, y, m, re, niter=20):
    """Ellipticity, minor-axis unit vector (sky coordinates) and semi-axes of the
    ellipse of area pi re^2 from the iterated second moments."""
    q, ang = 1.0, 0.0
    for _ in range(niter):
        a, b = re / math.sqrt(q), re * math.sqrt(q)
        c, s = math.cos(ang), math.sin(ang)
        xp, yp = c * x + s * y, -s * x + c * y
        sel = (xp / a) ** 2 + (yp / b) ** 2 <= 1.0
        if sel.sum() < 10:
            break
        w = m[sel]
        M = np.array([[np.sum(w * x[sel] ** 2), np.sum(w * x[sel] * y[sel])],
                      [np.sum(w * x[sel] * y[sel]), np.sum(w * y[sel] ** 2)]]) / w.sum()
        ev, evec = np.linalg.eigh(M)
        qn = math.sqrt(max(ev[0], 0) / ev[1]) if ev[1] > 0 else 1.0
        angn = math.atan2(evec[1, 1], evec[0, 1])         # major axis angle
        done = abs(qn - q) < 1e-4
        q, ang = qn, angn
        if done:
            break
    minor = np.array([-math.sin(ang), math.cos(ang)])
    return 1.0 - q, minor, ang, re / math.sqrt(q), re * math.sqrt(q)


def sersic_analysis(names, params, view: GalaxyView, frame, double: bool, log=print):
    """Projected stellar profiles and Sersic fits along each projection
    (files sersic.* and sbprofile.*)."""
    g = view.g
    st = view.of(4)
    pos = view.pos[st] @ frame.T
    vel = view.vel[st] @ frame.T
    m = view.mass[st]
    rmax = radius_value(params["EllRmax"], g)
    rmin = _rmin(params, view)
    nb = int(params["EllBins"])
    edges = np.logspace(math.log10(rmin), math.log10(rmax), nb + 1)
    rc = np.sqrt(edges[1:] * edges[:-1])
    area = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    rows, prof_cols, prof = [], [], [rc]
    for name, los in projections(int(params["Projections"])):
        x, y, _, _ = _project(pos, vel, los)
        R = np.hypot(x, y)
        mh, _ = np.histogram(R, bins=edges, weights=m)
        nh, _ = np.histogram(R, bins=edges)
        sig = mh / area / 1e6                                  # Msun / pc^2
        ok = nh >= 10
        rhalf = half_radius(R, m, g.rgal)
        p1, c1 = (np.full(3, np.nan), np.nan)
        p2, c2 = (np.full(6, np.nan), np.nan)
        if ok.sum() >= 5:
            err = 1.0 / (np.log(10.0) * np.sqrt(nh[ok]))       # Poisson error in log10
            p1, c1 = _fit_single(rc[ok], sig[ok], err, rhalf if rhalf == rhalf else rc[ok][len(rc[ok]) // 2])
            if double and ok.sum() >= 8:
                p2, c2 = _fit_double(rc[ok], sig[ok], err, p1)
        fout = np.nan
        if np.all(np.isfinite(p2)):
            l1, l2 = sersic_total(*p2[:3]), sersic_total(*p2[3:])
            fout = l2 / (l1 + l2)
        rows.append([len(rows), *los, rhalf, 10 ** p1[1], p1[2], 10 ** p1[0], c1,
                     10 ** p2[1], p2[2], 10 ** p2[0], 10 ** p2[4], p2[5], 10 ** p2[3], fout, c2])
        prof.append(np.where(nh > 0, sig, 0.0))
        prof_cols.append(f"Sigma_* along {name} (Msun/pc^2)")
    cols = ["projection number", "line of sight x (inertia frame)", "line of sight y", "line of sight z",
            "projected half-mass radius within rgal (kpc)",
            "Sersic R_e (kpc)", "Sersic n", "Sersic Sigma_e (Msun/pc^2)", "reduced chi2 (log10)",
            "double Sersic: inner R_e (kpc)", "inner n", "inner Sigma_e (Msun/pc^2)",
            "outer R_e (kpc)", "outer n", "outer Sigma_e (Msun/pc^2)",
            "outer fraction of the total (BCG+ICL) light", "reduced chi2 (log10)"]
    write_table(names.per_gal("sersic", g.gal_id), cols, rows,
                header_lines=[f"Sersic fits of the projected stellar mass profile of galaxy {g.gal_id}",
                              f"fit range {rmin:.3f} - {rmax:.3f} kpc, {nb} log bins, bins with >= 10 particles",
                              "projections 0-2: lines of sight along the major, intermediate, minor axis"])
    write_table(names.per_gal("sbprofile", g.gal_id), ["R (kpc, geometric bin centre)"] + prof_cols,
                np.column_stack(prof),
                header_lines=[f"Projected stellar surface density of galaxy {g.gal_id}"])
    a = np.array(rows, dtype=float)
    med = lambda k: float(np.nanmedian(a[:, k])) if np.isfinite(a[:, k]).any() else np.nan
    return dict(re_half2d=med(4), re_sersic=med(5), n_sersic=med(6), f_icl_2s=med(15),
                _rhalf=a[:, 4])


def _rmin(params, view):
    s = str(params["EllRmin"])
    if s.lower() != "auto":
        return radius_value(s, view.g)
    u = view.d.units
    eps = u.gparam("SofteningStarsMaxPhys") or u.gparam("SofteningStars")
    if eps:
        eps = eps * u.length_kpc * (1.0 + u.redshift) * view.d.header.time
        return max(2.8 * eps, 0.1)
    return 0.5


# --------------------------------------------------------------------------
# shapes vs radius
# --------------------------------------------------------------------------
def shapes(names, params, view: GalaxyView, re: float):
    g = view.g
    radii = [float(x) * re for x in str(params["ShapeRadii"]).split(",") if x.strip()]
    radii.append(g.rgal)
    rows = []
    out = {}
    st = view.of(4)
    stj = view.pos[st], view.vel[st], view.mass[st]
    jvec = np.sum(stj[2][:, None] * np.cross(stj[0], stj[1]), axis=0)
    jhat = jvec / (np.linalg.norm(jvec) or 1.0)
    for comp, msk in (("stars", st), ("DM", view.of(1))):
        for a in radii:
            q, s, axes, n = shape_iterative(view.pos[msk], view.mass[msk], a)
            T = (1 - q * q) / (1 - s * s) if s == s and s < 1 else np.nan
            ang = math.degrees(math.acos(min(1.0, abs(float(axes[2] @ jhat))))) if q == q else np.nan
            rows.append([0 if comp == "stars" else 1, a, a / re if re else np.nan, q, s, T, ang, n])
            if comp == "stars" and abs(a - re) < 1e-9 * max(re, 1):
                out.update(q_re=q, s_re=s, triax_re=T)
    write_table(names.per_gal("shape", g.gal_id),
                ["component (0 stars, 1 DM)", "semi-major axis a (kpc)", "a / R_e",
                 "b/a", "c/a", "triaxiality T = (1-(b/a)^2)/(1-(c/a)^2)",
                 "angle minor axis - stellar angular momentum (deg)", "particles within the ellipsoid"],
                rows, header_lines=[f"Shapes of galaxy {g.gal_id} from the iterated reduced inertia "
                                    f"tensor, enclosed ellipsoids; R_e = {re:.4f} kpc (projected, median)"])
    return out


# --------------------------------------------------------------------------
# spherical kinematics
# --------------------------------------------------------------------------
def spherical_kinematics(names, params, view: GalaxyView, re: float):
    g = view.g
    st = view.of(4)
    jvec = np.sum(view.mass[st][:, None] * np.cross(view.pos[st], view.vel[st]), axis=0)
    zax = jvec / (np.linalg.norm(jvec) or 1.0)
    xax = np.cross([0.0, 0, 1], zax) if abs(zax[2]) < 0.99 else np.array([1.0, 0, 0])
    xax /= np.linalg.norm(xax)
    yax = np.cross(zax, xax)
    rot = np.vstack([xax, yax, zax])
    rmin, rmax = _rmin(params, view), max(radius_value(params["EllRmax"], g), re)
    nb = int(params["EllBins"])
    edges = np.logspace(math.log10(rmin), math.log10(rmax), nb + 1)
    cols, data = ["r_min (kpc)", "r_max (kpc)"], [edges[:-1], edges[1:]]
    beta_re = np.nan
    for comp, msk in (("stars", st), ("DM", view.of(1))):
        p, v, m = view.pos[msk] @ rot.T, view.vel[msk] @ rot.T, view.mass[msk]
        r = np.linalg.norm(p, axis=1)
        R = np.hypot(p[:, 0], p[:, 1])
        with np.errstate(invalid="ignore", divide="ignore"):
            er = p / r[:, None]
            ephi = np.column_stack([-p[:, 1], p[:, 0], np.zeros(len(p))]) / R[:, None]
        eth = np.cross(ephi, er)
        vr, vphi, vth = (np.einsum("ij,ij->i", v, er), np.einsum("ij,ij->i", v, ephi),
                         np.einsum("ij,ij->i", v, eth))
        ib = np.searchsorted(edges, r, side="right") - 1
        ok = (ib >= 0) & (ib < nb) & np.isfinite(vphi)
        sw = np.bincount(ib[ok], m[ok], nb)
        cnt = np.bincount(ib[ok], minlength=nb)

        def mom(x):
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = np.bincount(ib[ok], m[ok] * x[ok], nb) / sw
                s2 = np.bincount(ib[ok], m[ok] * x[ok] ** 2, nb) / sw - mu ** 2
            return mu, np.sqrt(np.maximum(s2, 0))
        mvr, sr = mom(vr)
        mvp, sp = mom(vphi)
        mvt, stt = mom(vth)
        with np.errstate(invalid="ignore", divide="ignore"):
            beta = 1.0 - (stt ** 2 + sp ** 2) / (2.0 * sr ** 2)
        beta[cnt < 20] = np.nan
        cols += [f"{comp}: mass in shell (Msun)", f"{comp}: mean v_phi (km/s)", f"{comp}: sigma_r (km/s)",
                 f"{comp}: sigma_theta (km/s)", f"{comp}: sigma_phi (km/s)", f"{comp}: beta",
                 f"{comp}: number of particles"]
        data += [sw, mvp, sr, stt, sp, beta, cnt.astype(float)]
        if comp == "stars":
            rc = np.sqrt(edges[1:] * edges[:-1])
            good = np.isfinite(beta)
            beta_re = float(np.interp(math.log(re), np.log(rc[good]), beta[good])) if good.sum() > 1 else np.nan
    write_table(names.per_gal("aniso", g.gal_id), cols, np.column_stack(data),
                header_lines=[f"Spherical velocity moments of galaxy {g.gal_id}; z axis along the "
                              "stellar angular momentum, beta = 1 - (sigma_theta^2+sigma_phi^2)/(2 sigma_r^2)"])
    return dict(beta_re=beta_re)


# --------------------------------------------------------------------------
# pseudo-IFU kinematics
# --------------------------------------------------------------------------
def ifu_kinematics(names, params, view: GalaxyView, frame, rhalf_proj):
    """Mass-weighted line-of-sight velocity and dispersion maps; lambda_R,
    (V/sigma)_e, sigma_e, ellipticity within the half-mass ellipse, kinematic
    misalignment, fast/slow rotator flags (file ifu.*, maps ifumap_*)."""
    g = view.g
    st = view.of(4)
    pos = view.pos[st] @ frame.T
    vel = view.vel[st] @ frame.T
    m = view.mass[st]
    nmin = int(params["IFUMinParticles"])
    rows = []
    for k, (name, los) in enumerate(projections(int(params["Projections"]))):
        re = rhalf_proj[k]
        if not re == re or re <= 0:
            rows.append([k, *([np.nan] * 10)])
            continue
        x, y, vz, (e1, e2, n) = _project(pos, vel, los)
        pix = str(params["IFUPixel"])
        dpx = re / 8.0 if pix.lower() == "auto" else float(pix)
        half = 2.5 * re
        nb = max(4, int(math.ceil(2 * half / dpx)))
        rng = [[-half, half], [-half, half]]
        M, xe, ye = np.histogram2d(x, y, bins=nb, range=rng, weights=m)
        MV, _, _ = np.histogram2d(x, y, bins=nb, range=rng, weights=m * vz)
        MV2, _, _ = np.histogram2d(x, y, bins=nb, range=rng, weights=m * vz * vz)
        N, _, _ = np.histogram2d(x, y, bins=nb, range=rng)
        with np.errstate(invalid="ignore", divide="ignore"):
            V = MV / M
            S = np.sqrt(np.maximum(MV2 / M - V * V, 0.0))
        good = N >= nmin
        V[~good] = np.nan
        S[~good] = np.nan
        eps, minor, ang, a_e, b_e = ellipticity_within(x, y, m, re)
        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        c, s = math.cos(ang), math.sin(ang)
        inside = (((c * X + s * Y) / a_e) ** 2 + ((-s * X + c * Y) / b_e) ** 2 <= 1.0) & good
        F, Vi, Si, Ri = M[inside], V[inside], S[inside], np.hypot(X, Y)[inside]
        if F.sum() > 0:
            lam = float(np.sum(F * Ri * np.abs(Vi)) / np.sum(F * Ri * np.sqrt(Vi ** 2 + Si ** 2)))
            vs = float(math.sqrt(np.sum(F * Vi ** 2) / np.sum(F * Si ** 2)))
            sige = float(math.sqrt(np.sum(F * (Vi ** 2 + Si ** 2)) / F.sum()))
        else:
            lam = vs = sige = np.nan
        # kinematic misalignment: projected angular momentum vs photometric minor axis
        sel = np.hypot(x, y) <= re
        j3 = np.sum(m[sel][:, None] * np.cross(pos[sel], vel[sel]), axis=0)
        jp = np.array([j3 @ e1, j3 @ e2])
        psi = (math.degrees(math.acos(min(1.0, abs(float(jp @ minor)) / (np.linalg.norm(jp) or 1.0))))
               if np.linalg.norm(jp) > 0 else np.nan)
        fast_e11 = float(lam > 0.31 * math.sqrt(eps)) if lam == lam else np.nan
        slow_c16 = float(lam < 0.08 + eps / 4.0 and eps < 0.4) if lam == lam else np.nan
        rows.append([k, re, eps, lam, vs, sige, psi, fast_e11, slow_c16, float(inside.sum()), dpx])
        if k < 3:
            base = names.per_gal(f"ifumap_{name}", g.gal_id)
            np.save(base + ".V.npy", V.T)
            np.save(base + ".sigma.npy", S.T)
            np.save(base + ".mass.npy", M.T)
            with open(base + ".extent", "w") as f:
                f.write(f"{-half:.6g} {half:.6g} {-half:.6g} {half:.6g}\n")
    cols = ["projection number (as in sersic.*)", "projected half-mass radius R_e (kpc)",
            "ellipticity within the ellipse of area pi R_e^2", "lambda_R within R_e",
            "(V/sigma)_e", "sigma_e (km/s)", "kinematic misalignment Psi (deg)",
            "fast rotator, lambda_Re > 0.31 sqrt(eps) (Emsellem et al. 2011)",
            "slow rotator, lambda_Re < 0.08 + eps/4 and eps < 0.4 (Cappellari 2016)",
            "pixels within the ellipse", "pixel size (kpc)"]
    write_table(names.per_gal("ifu", g.gal_id), cols, rows,
                header_lines=[f"Pseudo-IFU stellar kinematics of galaxy {g.gal_id} (mass weighted, "
                              f"pixels with >= {nmin} particles)",
                              "maps of the first three projections: ifumap_<axis>.*.{V,sigma,mass}.npy "
                              "(rows = second sky axis), .extent in kpc"])
    a = np.array(rows, dtype=float)
    med = lambda j: float(np.nanmedian(a[:, j])) if np.isfinite(a[:, j]).any() else np.nan
    frac = lambda j: float(np.nanmean(a[:, j])) if np.isfinite(a[:, j]).any() else np.nan
    return dict(eps_e=med(2), lambda_re=med(3), vsigma_e=med(4), sigma_e=med(5), psi_kin=med(6),
                fast_rot=frac(7), slow_rot=frac(8))


# --------------------------------------------------------------------------
# mass distribution
# --------------------------------------------------------------------------
def mass_distribution(names, params, view: GalaxyView, re: float):
    g = view.g
    r = view.r
    m = view.mass
    o = np.argsort(r)
    rs, mtot = r[o], np.cumsum(m[o])
    st, dm = view.of(4)[o], view.of(1)[o]
    mst, mdm = np.cumsum(m[o] * st), np.cumsum(m[o] * dm)
    rmin, rmax = _rmin(params, view), max(radius_value(params["EllRmax"], g), 2 * re)
    nb = int(params["EllBins"])
    grid = np.logspace(math.log10(rmin), math.log10(rmax), nb)
    M = lambda arr, R: np.interp(R, rs, arr)
    Mt, Ms, Md = M(mtot, grid), M(mst, grid), M(mdm, grid)
    # local density in shells [R/f, R f]
    f = 10 ** (0.5 * math.log10(rmax / rmin) / max(nb - 1, 1))
    rho = (M(mtot, grid * f) - M(mtot, grid / f)) / (4.0 / 3.0 * math.pi * grid ** 3 * (f ** 3 - f ** -3))
    with np.errstate(invalid="ignore", divide="ignore"):
        gam = 3.0 - 4.0 * math.pi * grid ** 3 * rho / Mt
    write_table(names.per_gal("massdist", g.gal_id),
                ["r (kpc)", "total mass within r (Msun)", "stellar mass within r (Msun)",
                 "DM mass within r (Msun)", "DM fraction within r", "total density (Msun/kpc^3)",
                 "mass-weighted total density slope gamma'(<r) (Dutton & Treu 2014)",
                 "circular velocity (km/s)"],
                np.column_stack([grid, Mt, Ms, Md, Md / Mt, rho, gam, np.sqrt(G * Mt / grid)]),
                header_lines=[f"Spherical mass distribution of galaxy {g.gal_id}, R_e = {re:.4f} kpc"])
    out = dict(fdm_re=np.nan, gamma_re=np.nan, slope_re=np.nan, mtot_re=np.nan)
    if re == re and re > 0:
        mt, md = M(mtot, re), M(mdm, re)
        rho_re = (M(mtot, re * 1.25) - M(mtot, re / 1.25)) / (4 / 3 * math.pi * re ** 3 * (1.25 ** 3 - 1.25 ** -3))
        sel = (grid >= 0.5 * re) & (grid <= 2 * re) & (rho > 0)
        slope = -np.polyfit(np.log(grid[sel]), np.log(rho[sel]), 1)[0] if sel.sum() >= 3 else np.nan
        # projected DM fraction within the cylinder R_e (line of sight z of the view)
        cyl = view.R <= re
        fdm2 = view.mass[cyl & view.of(1)].sum() / view.mass[cyl].sum() if cyl.any() else np.nan
        out = dict(fdm_re=md / mt, fdm_re2d=fdm2, gamma_re=3.0 - 4 * math.pi * re ** 3 * rho_re / mt,
                   slope_re=float(slope), mtot_re=mt)
    return out


# --------------------------------------------------------------------------
# spherical overdensity masses
# --------------------------------------------------------------------------
def so_masses(view: GalaxyView, rho_c: float):
    """M500c, R500c, M200c, R200c (Msun, kpc) about the galaxy centre."""
    o = np.argsort(view.r)
    rs, cm = view.r[o], np.cumsum(view.mass[o])
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = cm / (4.0 / 3.0 * math.pi * np.maximum(rs, 1e-6) ** 3)
    for delta in (500, 200):
        above = np.nonzero(dens >= delta * rho_c)[0]
        if len(above) == 0 or above[-1] == len(rs) - 1:
            out[f"r{delta}"], out[f"m{delta}"] = np.nan, np.nan
            continue
        k = above[-1]
        out[f"r{delta}"], out[f"m{delta}"] = float(rs[k]), float(cm[k])
    return out


# --------------------------------------------------------------------------
# apertures, BCG and ICL
# --------------------------------------------------------------------------
def _two_maxwellian(v, w, niter=200):
    """EM fit of the speed distribution with two Maxwell-Boltzmann components;
    returns (sigma1, sigma2, fraction1, membership probability of comp. 1)."""
    s1, s2 = np.percentile(v, 30) / math.sqrt(2), np.percentile(v, 80) / math.sqrt(2)
    f1 = 0.5
    for _ in range(niter):
        def mb(s):
            return np.sqrt(2 / math.pi) * v ** 2 / s ** 3 * np.exp(-v ** 2 / (2 * s * s))
        p1, p2 = f1 * mb(s1), (1 - f1) * mb(s2)
        tot = p1 + p2
        tot[tot == 0] = 1e-300
        r1 = p1 / tot
        w1, w2 = np.sum(w * r1), np.sum(w * (1 - r1))
        if w1 <= 0 or w2 <= 0:
            break
        s1n = math.sqrt(np.sum(w * r1 * v ** 2) / (3 * w1))
        s2n = math.sqrt(np.sum(w * (1 - r1) * v ** 2) / (3 * w2))
        f1n = w1 / (w1 + w2)
        done = abs(s1n - s1) < 1e-4 * s1 and abs(s2n - s2) < 1e-4 * s2
        s1, s2, f1 = s1n, s2n, f1n
        if done:
            break
    if s1 > s2:
        s1, s2, f1, r1 = s2, s1, 1 - f1, 1 - r1
    return s1, s2, f1, r1


def apertures_and_bcg(names, params, halo: GalaxyView, so: dict, analyser, catalog, do_bcg: bool,
                      f_icl_2s: float):
    g = halo.g
    st = halo.of(4)
    out = dict(m500=so.get("m500", np.nan), r500=so.get("r500", np.nan),
               m200=so.get("m200", np.nan), r200=so.get("r200", np.nan))
    radii = [float(x) for x in str(params["ApertureRadii"]).split(",") if x.strip()]
    labels = [f"{r:g} kpc" for r in radii]
    r500 = out["r500"]
    if r500 == r500:
        radii.append(0.1 * r500)
        labels.append("0.1 R500c")
    ms3 = [halo.mass[st & (halo.r <= r)].sum() for r in radii]
    ms2 = [halo.mass[st & (halo.R <= r)].sum() for r in radii]
    for r, lab, a, b in zip(radii, labels, ms3, ms2):
        out[f"mstar_{lab.replace(' ', '')}"] = a
    cols = ["M500c (Msun)", "R500c (kpc)", "M200c (Msun)", "R200c (kpc)"]
    row = [out["m500"], out["r500"], out["m200"], out["r200"]]
    for lab, a, b in zip(labels, ms3, ms2):
        cols += [f"stellar mass within {lab}, 3D (Msun)", f"stellar mass within {lab}, projected (Msun)"]
        row += [a, b]
    hdr = [f"Aperture masses of galaxy {g.gal_id} (projected: line of sight = z of the galaxy frame)"]
    if do_bcg:
        rlim = r500 if r500 == r500 else g.rvir
        inr = halo.r <= rlim
        # stars bound to other subhaloes (satellites) are excluded when known
        sat = np.zeros(len(halo.idx), bool)
        if analyser.sf_member is not None and g.subhalo >= 0:
            memb = analyser.sf_member[halo.idx]
            sat = (memb >= 0) & (memb != g.subhalo)
        diffuse = st & inr & ~sat
        A = float(params["ICLAperture"])
        m_bcg_ap = halo.mass[diffuse & (halo.r <= A)].sum()
        m_icl_ap = halo.mass[diffuse & (halo.r > A)].sum()
        f_ap = m_icl_ap / (m_bcg_ap + m_icl_ap) if m_bcg_ap + m_icl_ap > 0 else np.nan
        # dynamical separation (Dolag et al. 2010): speeds of stars of the main subhalo
        f_dyn = s1 = s2 = np.nan
        if analyser.sf_member is not None and g.subhalo >= 0:
            own = st & inr & (analyser.sf_member[halo.idx] == g.subhalo)
            if own.sum() > 100:
                v = np.linalg.norm(halo.vel[own], axis=1)
                s1, s2, f1, _ = _two_maxwellian(v, halo.mass[own])
                f_dyn = 1.0 - f1
        # offsets: galaxy centre vs centre of mass within rlim and potential minimum
        d = halo.d
        cm_off = float(np.linalg.norm(np.average(halo.pos[inr], axis=0, weights=halo.mass[inr])))
        pot_off = np.nan
        if d.has("POT"):
            pot = np.concatenate([d.raw_block("POT", t) if d.npart[t] else np.zeros(0, "f4")
                                  for t in range(6)])[halo.idx]
            k = np.argmin(np.where(inr, pot, np.inf))
            pot_off = float(halo.r[k])
        # mass gaps from SubFind stellar masses within rlim
        m12 = m14 = np.nan
        if catalog is not None:
            u = d.units
            spos = catalog.subhalo("SPOS").astype(np.float64) * u.length_kpc
            dist = np.linalg.norm(d.pbc_diff(spos - g.com), axis=1)
            smst = catalog.subhalo("SMST").astype(np.float64) * u.mass_msun
            ms = np.sort(smst[(dist <= rlim)] if smst.ndim == 1 else
                         smst[(dist <= rlim), 4])[::-1]
            if len(ms) >= 2 and ms[1] > 0:
                m12 = math.log10(ms[0] / ms[1])
            if len(ms) >= 4 and ms[3] > 0:
                m14 = math.log10(ms[0] / ms[3])
        out.update(f_icl_ap=f_ap, f_icl_dyn=f_dyn, f_icl_2s=f_icl_2s, off_cm=cm_off,
                   off_pot=pot_off, m12=m12, m14=m14)
        cols += [f"BCG stellar mass within {A:g} kpc, satellites excluded (Msun)",
                 f"ICL stellar mass, {A:g} kpc < r < R500c (Msun)", "ICL fraction (aperture)",
                 "ICL fraction (double Sersic, median over projections)",
                 "ICL fraction (two-Maxwellian velocity fit, Dolag et al. 2010)",
                 "sigma of the BCG component (km/s)", "sigma of the ICL component (km/s)",
                 "offset galaxy centre - centre of mass within R500c (kpc)",
                 "offset galaxy centre - potential minimum (kpc)",
                 "log10(M*1/M*2) within R500c", "log10(M*1/M*4) within R500c"]
        row += [m_bcg_ap, m_icl_ap, f_ap, f_icl_2s, f_dyn, s1, s2, cm_off, pot_off, m12, m14]
        if analyser.sf_member is None:
            hdr.append("no SubFind membership (SubUsePartAssignment): satellites not excluded, "
                       "no dynamical ICL separation")
    write_table(names.per_gal("apertures", g.gal_id), cols, [row], header_lines=hdr)
    return out


# --------------------------------------------------------------------------
# hot gas profiles
# --------------------------------------------------------------------------
def hot_gas_profiles(names, params, halo: GalaxyView, so: dict, metal_names):
    """Thermodynamic profiles of the hot gas (file hotgas.*)."""
    g = halo.g
    d = halo.d
    r500 = so.get("r500", np.nan)
    rref = r500 if r500 == r500 else g.rvir
    gas = halo.of(0)
    gi = halo.idx[gas] - d.nstart[0]
    T = d.temp[gi].astype(np.float64)
    hot = (T > float(params["XrayTmin"])) & ~d.mp[gi]
    m = halo.mass[gas][hot]
    r = halo.r[gas][hot]
    T = T[hot]
    rho = d.rho[gi][hot].astype(np.float64) * MSUN_G / (3.085678e18) ** 3        # g/cm^3
    ne_n = (d.ne[gi][hot].astype(np.float64) if d.ne is not None else np.full(len(m), 1.17))
    n_h = X_H * rho / MP_G
    n_e = ne_n * n_h
    mu = 4.0 / (3 * X_H + 1 + 4 * X_H * ne_n)
    n_tot = rho / (mu * MP_G)
    n_i = n_tot - n_e
    lam = 1.2 * 1.42e-27 * np.sqrt(T)                     # erg cm^3 / s, bremsstrahlung
    emis = n_e * n_i * lam                                 # erg / s / cm^3
    vol = (m * MSUN_G) / rho                               # cm^3 of each particle
    lx = emis * vol
    zmet = np.full(len(m), np.nan)
    met = halo.metals()
    if met is not None and metal_names:
        keep = [k for k, n in enumerate(metal_names) if n not in ("H", "He")]
        zmet = np.nansum(met[gas][hot][:, keep], axis=1) / m
    rmin = max(0.005 * rref, _rmin(params, halo))
    rmax = min(1.5 * rref, halo.r.max())
    nb = int(params["EllBins"])
    edges = np.logspace(math.log10(rmin), math.log10(rmax), nb + 1)
    ib = np.searchsorted(edges, r, side="right") - 1
    ok = (ib >= 0) & (ib < nb)

    def bsum(w):
        return np.bincount(ib[ok], w[ok], nb)
    shell_v = 4.0 / 3.0 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3) * KPC_CM ** 3
    mg = bsum(m)
    with np.errstate(invalid="ignore", divide="ignore"):
        ne_sh = bsum(n_e * vol) / shell_v
        n_sh = bsum(n_tot * vol) / shell_v
        tmw = bsum(m * T) / mg
        wsl = np.where(T * KB_KEV > 0.5, rho * T ** -0.75, 0.0)       # Mazzotta et al. 2004
        tsl = bsum(wsl * T) / bsum(wsl)
        tew = bsum(emis * vol * T) / bsum(emis * vol)
        zmw = bsum(np.nan_to_num(zmet) * m) / mg
        K = KB_KEV * tmw * ne_sh ** (-2.0 / 3.0)                       # keV cm^2
        P = KB_KEV * tmw * n_sh                                         # keV / cm^3
        ni_sh = n_sh - ne_sh
        tcool = 1.5 * n_sh * KB_ERG * tmw / (ne_sh * ni_sh * 1.2 * 1.42e-27 * np.sqrt(tmw)) / YR_S / 1e9
    # total mass for t_ff
    o = np.argsort(halo.r)
    rs, cm = halo.r[o], np.cumsum(halo.mass[o])
    rc = np.sqrt(edges[1:] * edges[:-1])
    menc = np.interp(rc, rs, cm)
    gacc = G * menc / rc ** 2                                           # (km/s)^2 / kpc
    tff = np.sqrt(2 * rc / gacc) * KPC_CM / 1e5 / YR_S / 1e9            # Gyr
    cnt = np.bincount(ib[ok], minlength=nb).astype(float)
    write_table(names.per_gal("hotgas", g.gal_id),
                ["r_min (kpc)", "r_max (kpc)", "r / R500c (geometric centre)", "hot gas mass (Msun)",
                 "n_e (cm^-3)", "T mass-weighted (K)", "T spectroscopic-like (K, Mazzotta et al. 2004)",
                 "T emission-weighted (K)", "entropy K = kT n_e^-2/3 (keV cm^2)", "pressure (keV cm^-3)",
                 "metallicity, mass-weighted", "t_cool (Gyr, bremsstrahlung)", "t_ff (Gyr)",
                 "t_cool / t_ff", "number of particles"],
                np.column_stack([edges[:-1], edges[1:], rc / rref, mg, ne_sh, tmw, tsl, tew, K, P, zmw,
                                 tcool, tff, tcool / tff, cnt]),
                header_lines=[f"Hot gas (T > {float(params['XrayTmin']):g} K, multi-phase/star-forming "
                              f"excluded) of galaxy {g.gal_id}; R500c = {r500:.3f} kpc",
                              "cooling: bremsstrahlung only, Lambda = 1.2 x 1.42e-27 sqrt(T) erg cm^3/s"])
    in500 = r <= rref
    core_ex = in500 & (r >= 0.15 * rref)
    with np.errstate(invalid="ignore", divide="ignore"):
        tsl_ce = (np.sum((wsl * T)[core_ex]) / np.sum(wsl[core_ex])) if core_ex.any() else np.nan
    good = np.isfinite(K) & (K > 0)
    k0 = float(np.interp(math.log(0.01 * rref), np.log(rc[good]), K[good])) if good.sum() > 1 else np.nan
    gt = np.isfinite(tcool)
    tc0 = float(np.interp(math.log(0.01 * rref), np.log(rc[gt]), tcool[gt])) if gt.sum() > 1 else np.nan
    ratio = tcool / tff
    return dict(lx500=float(lx[in500].sum()), tsl500=float(tsl_ce), mgas500=float(m[in500].sum()),
                k0=k0, tcool0=tc0, min_tc_tff=float(np.nanmin(ratio)) if np.isfinite(ratio).any() else np.nan)
