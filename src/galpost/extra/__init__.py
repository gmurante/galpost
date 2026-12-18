# galpost - galaxy post-processing for OpenGadget/MUPPI simulations
# Copyright (C) 2026 INAF - Istituto Nazionale di Astrofisica and
#                    Università degli Studi di Trieste
# Authors: Giuseppe Murante (INAF - Osservatorio Astrofisico di Torino),
#          Pierluigi Monaco (Università degli Studi di Trieste)
# SPDX-License-Identifier: GPL-3.0-or-later

"""
galpost extra analyses (beyond ExtractGalaxies). Each one is enabled by its
own tag in the parameter file (see galpost.params.TAGS, section 'extra').
"""

from __future__ import annotations

import math
import os
import warnings

import numpy as np

from . import bulgedisc as _bd
from . import elliptical as _ell
from . import gas as _gas
from . import globalq as _glob
from . import structure as _st
from .common import GalaxyView, radius_value

__all__ = ["run_extras", "extra_enabled", "extra_radius", "FAMILIES", "galaxy_type_of"]

_DISC_TAGS = ["DiscStructure", "KinematicProfiles", "ToomreQ", "BarStrength", "BulgeDiscFit",
              "KSRelation", "MetallicityGradients"]
_ELL_TAGS = ["SersicProfile", "Shapes", "SphericalKinematics", "IFUKinematics",
             "MassDistribution", "Apertures", "BCGAnalysis", "HotGasProfiles"]
_COMMON = ["KinematicDecomposition", "KappaRot", "StellarPopulations", "CentralBH",
           "ScalingRelations", "Maps"]
_TAGS = (["KinematicDecomposition", "KappaRot", "StellarPopulations", "DiscStructure",
          "KinematicProfiles", "ToomreQ", "BarStrength", "BulgeDiscFit", "SphericalFlows", "KSRelation",
          "MetallicityGradients", "DustAnalysis", "HotHaloAnalysis", "CentralBH",
          "ScalingRelations", "Satellites", "Maps"] + _ELL_TAGS)

# analyses switched on by GalaxyType (a tag given explicitly always wins)
FAMILIES = {"disk": _COMMON + _DISC_TAGS, "elliptical": _COMMON + _ELL_TAGS}
_GTYPES = ("none", "disk", "elliptical", "guess")


def _gtype(params) -> str:
    t = str(params["GalaxyType"]).lower()
    if t == "disc":
        t = "disk"
    if t not in _GTYPES:
        raise ValueError(f"GalaxyType must be one of {_GTYPES}, not {params['GalaxyType']!r}")
    return t


def _families(params):
    t = _gtype(params)
    return ("disk", "elliptical") if t == "guess" else (t,)


def _on(params, tag: str, family: str) -> bool:
    """Is analysis `tag` enabled for a galaxy of type `family`?"""
    if tag in params:                       # explicitly given (on or off)
        return bool(params[tag])
    return family in FAMILIES and tag in FAMILIES[family]


def extra_enabled(params) -> bool:
    return _gtype(params) != "none" or any(params[t] for t in _TAGS)


def galaxy_type_of(params, halo, gal, rgal):
    """GalaxyType of one galaxy: (type, value of the guess criterion)."""
    t = _gtype(params)
    if t != "guess":
        return t, float("nan")
    crit = str(params["GuessCriterion"]).lower()
    if crit == "kappa_co":
        val = _st.kappa_rot(gal, float(params["KappaRotRadius"]))[1]
        return _ell.classify(crit, float(params["GuessThreshold"]), np.nan, val)
    eps, st, _ = _st.circularity_energy(halo, halo.g.rvir)
    inr = halo.r[st] <= rgal
    m = halo.mass[st][inr]
    thr = float(params["DiscCircularity"])
    dt = m[eps[inr] > thr].sum() / m.sum() if m.sum() > 0 else np.nan
    return _ell.classify(crit, float(params["GuessThreshold"]), dt, np.nan)


def extra_radius(params, g) -> float:
    """Radius that the loaded region must cover for the extra analyses."""
    if not extra_enabled(params):
        return 0.0
    r = g.rvir
    if any(_on(params, t, f) for t in ("HotGasProfiles", "BCGAnalysis", "Apertures")
           for f in _families(params)):
        r = max(r, 1.2 * g.rvir)
    r = max(r, math.sqrt(2.0) * radius_value(params["ExtraRmax"], g) + float(params["ExtraZmax"]))
    if params["KappaRot"]:
        r = max(r, float(params["KappaRotRadius"]))
    if params["Maps"]:
        r = max(r, math.sqrt(3.0) * radius_value(params["MapSize"], g))
    return r


def _load_subfind(params, snap_path, catalog):
    if catalog is not None:
        return catalog
    from ..catalogs import SubfindCatalog, find_group_dir
    try:
        num = int(os.path.basename(snap_path)[-3:])
        base = params["GroupDir"] or (os.path.dirname(snap_path) or ".")
        return SubfindCatalog(find_group_dir(base, num), num)
    except Exception as e:                      # no SubFind catalogue
        warnings.warn(f"no SubFind catalogue available for Satellites / BCG mass gaps ({e})")
        return None


def run_extras(names, params, analyser, resolver, metal_names, catalog, snap_path, log=print):
    p = params
    if not extra_enabled(p):
        return []
    d = analyser.d
    rows, ids = [], []
    snapnum = int(names.snapnumber) if names.snapnumber.isdigit() else -1
    gtype = _gtype(p)
    fams = _families(p)
    need_sub = any(_on(p, "Satellites", f) or _on(p, "BCGAnalysis", f) for f in fams)
    sub = _load_subfind(p, snap_path, catalog) if need_sub else None
    if any(_on(p, "ScalingRelations", f) for f in fams) and any(not (g.lowres_fraction == g.lowres_fraction)
                                     for g in analyser.gals):
        from ..selection import lowres_fraction
        lr = [int(x) for x in str(p["LowResTypes"]).split(",") if x.strip()]
        lowres_fraction(d.snap, analyser.gals, d.units, lr)
    for igal, g in enumerate(analyser.gals):
        if g.nparticles == 0:
            continue
        log(f"   extra analyses for galaxy {g.gal_id}")
        halo = GalaxyView(analyser, resolver, igal, extra_radius(p, g), restrict=False)
        gal = GalaxyView(analyser, resolver, igal, extra_radius(p, g), restrict=True)
        res = dict(gal_id=g.gal_id, snap=snapnum, redshift=d.header.redshift, rvir=g.rvir,
                   rgal=g.rgal, bt_eg=g.bovert if g.mbulge or g.mdisc else np.nan,
                   lowres=g.lowres_fraction)
        basic = _glob.basic_quantities(gal, resolver)
        rcurve = basic.pop("_rcurve")
        res.update(basic)
        mbulge = g.mbulge if g.mbulge else np.nan
        fam, cval = galaxy_type_of(p, halo, gal, g.rgal)
        if gtype != "none":
            log(f"   galaxy {g.gal_id}: type {fam}"
                + (f" ({p['GuessCriterion']} = {cval:.3f})" if gtype == "guess" else ""))
        res.update(gtype={"none": 0, "disk": 1, "elliptical": 2}[fam], gtype_value=cval)

        def on(tag, _fam=fam):
            return _on(p, tag, _fam)
        if on("KinematicDecomposition"):
            kd, _, _ = _st.kinematic_decomposition(names, p, halo, g.rgal)
            res.update(dt_e=kd["dt_thr"], bt_e=kd["bt_2counter"])
            if not (mbulge == mbulge):
                mbulge = kd["mspheroid_2counter"]
        kappa = None
        if on("KappaRot"):
            kappa = _st.kappa_rot(gal, float(p["KappaRotRadius"]))
            res.update(kappa_rot=kappa[0], kappa_co=kappa[1])
        if on("StellarPopulations"):
            res.update(_st.stellar_populations(names, p, gal, metal_names))
        if on("DiscStructure") or on("MetallicityGradients") or on("ScalingRelations"):
            ds = _st.disc_structure(names, p, gal) if on("DiscStructure") else \
                dict(r_half_2d=res["r_half_2d"], rd=np.nan, r_half_3d=np.nan)
            res.update(ds)
            if res.get("rd", np.nan) == res.get("rd", np.nan):
                r, vc = rcurve
                res["v22"] = float(np.interp(2.2 * res["rd"], r, vc)) if len(r) else np.nan
        if on("KinematicProfiles"):
            _st.kinematic_profiles(names, p, gal, kappa, float(p["KappaRotRadius"]))
        if on("ToomreQ"):
            _st.toomre_q(names, p, gal)
        if on("BarStrength"):
            res.update(_st.bar_strength(names, p, gal))
        if on("BulgeDiscFit"):
            res.update(_bd.bulge_disc_fit(names, p, gal, log))
        if on("SphericalFlows"):
            _gas.spherical_flows(names, p, halo, res["sfr"], metal_names)
        if on("KSRelation"):
            _gas.ks_relation(names, p, gal)
        if on("MetallicityGradients"):
            res.update(_gas.metallicity_gradients(names, p, gal, metal_names, res["r_half_2d"]))
        if on("DustAnalysis"):
            _gas.dust(names, p, gal)
        if on("HotHaloAnalysis"):
            res.update(_gas.hot_halo(names, p, halo, p["GadgetParamfile"]))
        if on("CentralBH"):
            res.update(_glob.central_bh(names, p, gal, mbulge))
        if on("Satellites"):
            _glob.satellites(names, p, halo, sub)
        if on("Maps"):
            _st.maps(names, p, gal)
        _elliptical(names, p, on, halo, gal, analyser, sub, metal_names, res, log)
        rows.append(_glob.scaling_row(res))
        ids.append(g.gal_id)
    if any(_on(p, "ScalingRelations", f) for f in fams) and rows:
        _glob.write_scaling(names, rows, bool(p["WriteTables"]), ids)
    return rows


def _elliptical(names, p, on, halo, gal, analyser, sub, metal_names, res, log):
    """Analyses of elliptical galaxies / BCGs (module elliptical)."""
    if not any(on(t) for t in _ELL_TAGS):
        return
    g = gal.g
    frame, q, s = _ell.inertia_frame(gal, g.rgal)
    re = res.get("r_half_2d", np.nan)
    rhalf = None
    f2s = np.nan
    if on("SersicProfile") or on("IFUKinematics") or on("Shapes") or on("MassDistribution"):
        sres = _ell.sersic_analysis(names, p, gal, frame,
                                    double=bool(p["DoubleSersic"]) or on("BCGAnalysis"), log=log)
        rhalf = sres.pop("_rhalf")
        res.update(sres)
        re = sres["re_half2d"]
        f2s = sres["f_icl_2s"]
    if on("Shapes"):
        res.update(_ell.shapes(names, p, gal, re))
    if on("SphericalKinematics"):
        res.update(_ell.spherical_kinematics(names, p, gal, re))
    if on("IFUKinematics"):
        res.update(_ell.ifu_kinematics(names, p, gal, frame, rhalf))
    if on("MassDistribution"):
        res.update(_ell.mass_distribution(names, p, gal, re))
    so = {}
    if on("Apertures") or on("BCGAnalysis") or on("HotGasProfiles"):
        from ..track import rho_crit
        so = _ell.so_masses(halo, rho_crit(halo.d.header, halo.d.units))
    if on("Apertures") or on("BCGAnalysis"):
        res.update(_ell.apertures_and_bcg(names, p, halo, so, analyser, sub, on("BCGAnalysis"), f2s))
    if on("HotGasProfiles"):
        res.update(_ell.hot_gas_profiles(names, p, halo, so, metal_names))
