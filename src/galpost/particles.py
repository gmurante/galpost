# galpost - galaxy post-processing for OpenGadget/MUPPI simulations
# Copyright (C) 2026 INAF - Istituto Nazionale di Astrofisica and
#                    Università degli Studi di Trieste
# Authors: Giuseppe Murante (INAF - Osservatorio Astrofisico di Torino),
#          Pierluigi Monaco (Università degli Studi di Trieste)
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Particle data in ExtractGalaxies units, for the region around the galaxies.

Reproduces ``read_snapshot()`` of ExtractGalaxies, including its numerical
precision: arrays are float32 obtained as float32(float64(code value) * factor),
temperatures and MUPPI phase masses follow the same rules (single-phase gas
re-assigned to the cold or hot phase, MUPPI particles with a non-pressurised
hot phase demoted to single phase, SFR of single-phase particles set to zero).

Only particles within a sphere around the galaxies are loaded (the original
snapshot order is preserved, so that sums are done in the same order as in
EG); ``index[t]`` gives the position of each loaded particle in the snapshot.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .gadget_io import Snapshot
from .units import CONST, Units

__all__ = ["ParticleData", "region_indices", "E_OVER_M_TO_T", "MU_H", "MU_C", "T_C"]

X_H = CONST.HYDROGEN_MASSFRAC
MU_H = 4.0 / (5.0 * X_H + 3.0)
MU_C = 4.0 / (3.0 * X_H + 1.0)
T_C = 300.0
E_OVER_M_TO_T = (CONST.GAMMA_MINUS1 * 1.0e50 * CONST.PROTONMASS / CONST.BOLTZMANN
                 / CONST.SOLAR_MASS)

f32 = np.float32


def _wrap_diff(d: np.ndarray, box: float) -> np.ndarray:
    """PBC_DISTANCE of EG (one wrap)."""
    half = 0.5 * box
    return np.where(d > half, d - box, np.where(d < -half, d + box, d))


def region_indices(snap: Snapshot, units: Units, centers_kpc: np.ndarray,
                   radius_kpc: float, types: Sequence[int] = range(6)) -> Dict[int, np.ndarray]:
    """Indices (per type) of particles within radius of any of the centres."""
    box = snap.header.boxsize * units.length_kpc
    out = {}
    centers_kpc = np.atleast_2d(centers_kpc)
    # selection in float32 code units, in chunks (no huge temporaries); the
    # radius gets a small safety margin, the exact geometry is applied later
    L = units.length_kpc
    boxc = np.float32(snap.header.boxsize)
    rc = np.float32(radius_kpc / L * (1.0 + 1e-5) + 1e-6)
    cc = (centers_kpc / L).astype(np.float32)
    from .gadget_io import detect_position_shift
    # positions written in [-L/2, L/2) (DS_SHIFT_BOX) always need the periodic wrap
    shifted = units.periodic and detect_position_shift(snap) != 0.0
    need_wrap = [units.periodic and (shifted or bool(np.any(c - rc < 0) or np.any(c + rc > boxc)))
                 for c in cc]
    chunk = 2_000_000
    for t in types:
        if snap.npart[t] == 0:
            out[t] = np.zeros(0, dtype=np.int64)
            continue
        parts = []
        for group in snap.files:
            mm = group[0].memmap("POS", t)
            if mm is not None:
                parts.append(mm)
        ntype = sum(len(x) for x in parts)
        keep = np.zeros(ntype, bool)
        off = 0
        chunks = []
        for mm in parts:
            for s0 in range(0, len(mm), chunk):
                chunks.append((off + s0, mm[s0:s0 + chunk]))
            off += len(mm)
        for s0, pm in chunks:
            p = np.asarray(pm, dtype=np.float32)
            k = np.zeros(len(p), bool)
            for c, wrap in zip(cc, need_wrap):
                d = p - c
                if wrap:
                    d = _wrap_diff(d, boxc)
                k |= np.einsum("ij,ij->i", d, d) <= rc * rc
            keep[s0:s0 + len(p)] = k
        out[t] = np.nonzero(keep)[0]
        del parts, chunks
    return out


SUBGRID_MODELS = ("auto", "muppi", "lt07")


def detect_subgrid(snap: Snapshot) -> str:
    """'muppi' if a .muppi companion is present or MUPPI blocks exist; 'lt07'
    (effective model of Springel & Hernquist 2003 with the chemistry of
    Tornatore et al. 2007) if gas has an SFR block; 'none' otherwise."""
    has_companion = any(gf.path.endswith(".muppi") for group in snap.files for gf in group[1:])
    blocks = set(snap.blocks)
    if has_companion or {"EHOT", "MCLD"} & blocks:
        return "muppi"
    if "SFR" in blocks and snap.npart[0] > 0:
        return "lt07"
    return "none"


class ParticleData:
    """
    Arrays over the loaded particles, ordered by type as in the snapshot.

    Attributes
    ----------
    npart, nstart : per-type counts and offsets in the loaded arrays
    pos, vel, mass, ids : all particles (kpc, km/s, Msun)
    gas arrays (length npart[0]): rho, u, ne, sfr, temp, mhot, mcld, msf, ehot,
        mp (MUPPI multi-phase flag), grad (or None), mmol (molecular mass of
        multi-phase particles from the MMOL block, or None if not in the snapshot)
    metals : (npart[0]+npart[4], nmet) masses in Msun (gas first), or None
    im, age : initial mass and formation time of stars (or None)
    """

    def __init__(self, snap: Snapshot, units: Units,
                 index: Optional[Dict[int, np.ndarray]] = None, subgrid: str = "auto",
                 phys_dens_thresh: float = 0.0):
        self.snap = snap
        subgrid = (subgrid or "auto").lower()
        if subgrid not in SUBGRID_MODELS:
            raise ValueError(f"SubgridModel must be one of {SUBGRID_MODELS}, not {subgrid!r}")
        detected = detect_subgrid(snap)
        if subgrid == "muppi" and not snap.npart[0] == 0 and "EHOT" not in snap.blocks:
            raise ValueError("SubgridModel muppi: the snapshot has no MUPPI blocks (EHOT, MCLD)")
        self.subgrid = detected if subgrid == "auto" else subgrid
        self.subgrid_detected = detected
        self._phys_dens_thresh = float(phys_dens_thresh or 0.0)
        self.sh03_info: Dict[str, float] = {}
        self.units = units
        h = snap.header
        self.header = h
        self.box = h.boxsize * units.length_kpc
        self.half_box = h.boxsize / 2.0 * units.length_kpc
        if index is None:
            index = {t: None for t in range(6)}
        self.index = {t: (np.arange(int(snap.npart[t])) if index.get(t) is None
                          else np.asarray(index[t], dtype=np.int64)) for t in range(6)}
        self.npart = np.array([len(self.index[t]) for t in range(6)], dtype=np.int64)
        self.nstart = np.concatenate([[0], np.cumsum(self.npart)[:-1]])
        self.ntot = int(self.npart.sum())
        self._load()

    # ------------------------------------------------------------------
    def _read(self, name, t):
        return self.snap.read(name, t, self.index[t])

    def _all(self, name, types=range(6), fill=None):
        parts = []
        for t in types:
            if self.npart[t] == 0:
                continue
            parts.append(self._read(name, t))
        return np.concatenate(parts) if parts else np.zeros(0, dtype="f4")

    def has(self, name) -> bool:
        return name in self.snap.blocks

    def _load(self):
        u = self.units
        L, V, M = u.length_kpc, u.vel_kms, u.mass_msun

        pos = self._all("POS").astype(np.float64) * L
        if u.periodic:
            pos = np.where(pos > self.box, pos - self.box, np.where(pos < 0.0, pos + self.box, pos))
        self.pos = pos.astype(f32)
        self.vel = (self._all("VEL").astype(np.float64) * V).astype(f32)
        mass = []
        for t in range(6):
            if self.npart[t] == 0:
                continue
            if self.header.mass[t] > 0:
                m = np.full(self.npart[t], f32(self.header.mass[t]), dtype=f32)
            else:
                m = self._read("MASS", t)
            mass.append(m)
        self.mass = (np.concatenate(mass).astype(np.float64) * M).astype(f32)
        self.ids = self._all("ID")

        ng = int(self.npart[0])
        if ng:
            self.rho = (self._read("RHO", 0).astype(np.float64) * u.dens_msun_pc3).astype(f32)
            self.u = self._read("U", 0)
            self.ne = self._read("NE", 0) if self.has("NE") else None
            self.sfr = self._read("SFR", 0).copy() if self.has("SFR") else np.zeros(ng, f32)
        else:
            self.rho = self.u = self.sfr = np.zeros(0, f32)
            self.ne = None
        uu = self.u.astype(np.float64)
        if self.ne is not None:
            temp = uu * 4.0 / (3 * X_H + 1 + 4 * X_H * self.ne.astype(np.float64)) * u.temp_K
        else:
            temp = uu * (1.0 / (4.0 - X_H)) * u.temp_K
        self.temp = temp.astype(f32)

        self.mmol = None
        self.muppi = self.subgrid == "muppi" and self.has("EHOT")
        if self.muppi and ng:
            self.mhot = (self._read("MHOT", 0).astype(np.float64) * M).astype(f32)
            self.mcld = (self._read("MCLD", 0).astype(np.float64) * M).astype(f32)
            self.msf = (self._read("MSF", 0).astype(np.float64) * M).astype(f32)
            ehot = self._read("EHOT", 0)
            if u.htrue:
                ehot = (ehot.astype(np.float64) / self.header.hubble_param).astype(f32)
            self.ehot = ehot.copy()
            mfst = self._read("MFST", 0)
            self.mp = mfst > 0
            # EG stores MFST in an int array: the raw bits (OpenGadget writes an
            # integer number of multi-phase steps in a block declared FLOAT)
            self.mpsteps = (mfst.view(np.int32) if mfst.dtype.itemsize == 4
                            else mfst.astype(np.int32)).copy()
            if self.has("MMOL"):
                self.mmol = (self._read("MMOL", 0).astype(np.float64) * M).astype(f32)
            self.grad = None
            if self.has("GRAD"):
                self.grad = (self._read("GRAD", 0).astype(np.float64)
                             * u.dens_msun_pc3 / L).astype(f32)
        else:
            z = np.zeros(ng, f32)
            self.mhot, self.mcld, self.msf, self.ehot = z.copy(), z.copy(), z.copy(), z.copy()
            self.mp = np.zeros(ng, bool)
            self.mpsteps = np.zeros(ng, np.int32)
            self.grad = None

        # metals (gas + stars) and initial stellar masses
        self.metals = None
        self.im = None
        self.nmet = 0
        if self.has("Zs"):
            zs = []
            for t in (0, 4):
                if self.npart[t]:
                    zs.append(self._read("Zs", t))
            if zs:
                self.metals = (np.concatenate(zs).astype(np.float64) * M).astype(f32)
                self.nmet = self.metals.shape[1]
        if self.npart[4] and self.has("iM"):
            self.im = (self._read("iM", 4).astype(np.float64) * M).astype(f32)
        self.age = self._read("AGE", 4) if (self.npart[4] and self.has("AGE")) else None

        if self.subgrid == "lt07" and ng and self.has("SFR"):
            self._sh03_phases()
        self._phase_fix()

    def _sh03_phases(self):
        """Cold/hot masses of star-forming gas in the effective model (SH03, LT07).

        GADGET computes sfr = (1 - FactorSN) x m / t_sfr with
        t_sfr = MaxSfrTimescale sqrt(rho_th / rho), so the cold fraction x follows
        exactly from the SFR block. The hot phase has
        u_hot = u_SN / (1 + FactorEVP (rho/rho_th)^-0.8) + u_cold. As a check, x is
        also derived from the effective internal energy u = (1-x) u_hot + x u_cold.
        """
        u = self.units
        gp = u.gparam
        need = ("FactorSN", "FactorEVP", "TempSupernova", "TempClouds", "MaxSfrTimescale")
        missing = [k for k in need if gp(k) is None]
        if missing:
            raise ValueError("SubgridModel lt07: GADGET parameter file lacks " + ", ".join(missing))
        beta, aevp = gp("FactorSN"), gp("FactorEVP")
        a3 = self.header.time ** 3 if u.comoving else 1.0
        rho = self._read("RHO", 0).astype(np.float64) / a3            # physical, code units
        mraw = self.mass[:int(self.npart[0])].astype(np.float64) / u.mass_msun
        sfr = self.sfr.astype(np.float64)                               # Msun/yr
        sf = sfr > 0
        # density threshold (code units, as GADGET: no h correction)
        udens = u.unit_mass_g / u.unit_length_cm ** 3
        thr, how = self._phys_dens_thresh, "parameter PhysDensThresh"
        if thr <= 0 and (gp("CritPhysDensity") or 0) > 0:
            thr = gp("CritPhysDensity") * CONST.PROTONMASS / X_H / udens
            how = "CritPhysDensity"
        if thr <= 0:
            thr = float(rho[sf].min()) if sf.any() else 0.0
            how = "minimum density of star-forming gas"
        if not sf.any() or thr <= 0:
            self.sh03_info = dict(n_sf=0)
            return
        kmp = CONST.BOLTZMANN / CONST.PROTONMASS / CONST.GAMMA_MINUS1 / u.unit_velocity_cms ** 2
        u_cold = kmp * gp("TempClouds") / (4.0 / (1.0 + 3.0 * X_H))
        u_sn = kmp * gp("TempSupernova") / (4.0 / (8.0 - 5.0 * (1.0 - X_H)))
        r = rho[sf] / thr
        tsfr = gp("MaxSfrTimescale") * np.sqrt(1.0 / r)
        sfr_code = sfr[sf] / (u.unit_mass_g / CONST.SOLAR_MASS) * (u.unit_time_s / CONST.SEC_PER_YEAR)
        x = np.clip(sfr_code * tsfr / ((1.0 - beta) * mraw[sf]), 0.0, 1.0)
        u_hot = u_sn / (1.0 + aevp * r ** -0.8) + u_cold
        x_u = np.clip((u_hot - self.u[sf].astype(np.float64)) / (u_hot - u_cold), 0.0, 1.0)
        mass_g = self.mass[:int(self.npart[0])]
        mg = mass_g[sf].astype(np.float64)
        self.mp[sf] = True
        self.mcld[sf] = (x * mg).astype(f32)
        self.mhot[sf] = ((1.0 - x) * mg).astype(f32)
        self.msf[sf] = self.mcld[sf]
        thot = u_hot * u.temp_K * MU_H
        self.ehot[sf] = (thot / MU_H * (1.0 - x) * mg / E_OVER_M_TO_T).astype(f32)
        self.sh03_info = dict(n_sf=int(sf.sum()), rho_th=thr, rho_th_from=how,
                              x_median=float(np.median(x)),
                              dx_median=float(np.median(np.abs(x - x_u))),
                              dx_p90=float(np.percentile(np.abs(x - x_u), 90)))

    def _phase_fix(self):
        """EG: demote MP particles with T_hot < 2000 K; assign single-phase gas."""
        ng = int(self.npart[0])
        if ng == 0:
            return
        mass_g = self.mass[:ng]
        if self.muppi:
            mp = self.mp
            with np.errstate(divide="ignore", invalid="ignore"):
                thot = (self.ehot.astype(np.float64) * MU_H / self.mhot.astype(np.float64)
                        * E_OVER_M_TO_T)
            demote = mp & (thot < 2000.0)
            self._set_cold(demote, mass_g)
            self.sfr[demote] = 0.0
            self.mpsteps[demote] = 0
            self.mp = mp & ~demote
            sp = ~mp
            self.sfr[sp] = 0.0
        else:
            sp = ~self.mp              # LT07: star-forming gas already split by _sh03_phases
        cold = sp & (self.temp < CONST.T_THRESHOLD)
        hot = sp & ~(self.temp < CONST.T_THRESHOLD)
        self._set_cold(cold, mass_g)
        self.mhot[hot] = mass_g[hot]
        self.ehot[hot] = (self.temp[hot].astype(np.float64) / MU_H
                          * self.mhot[hot].astype(np.float64) / E_OVER_M_TO_T).astype(f32)
        self.mcld[hot] = 0.0
        self.msf[hot] = 0.0
        if self.mmol is not None:              # leftover values of single-phase particles
            self.mmol[~self.mp] = 0.0

    def h2_from_snapshot(self, choice: str) -> bool:
        """True if the molecular mass is taken from the MMOL block of the snapshot,
        False if it is computed with the pressure law (tag MolecularGas)."""
        c = str(choice).strip().lower()
        if c not in ("auto", "snapshot", "pressure"):
            raise ValueError(f"MolecularGas must be auto, snapshot or pressure, not {choice!r}")
        if c == "snapshot" and self.mmol is None:
            raise ValueError("MolecularGas snapshot: the snapshot has no MMOL block")
        return c != "pressure" and self.mmol is not None

    def molecular_mass(self, pres, params):
        """Molecular mass (Msun) of the gas particles; `pres` in K cm^-3."""
        if self.h2_from_snapshot(params["MolecularGas"]):
            return self.mmol.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.mp, self.mcld.astype(np.float64)
                            / (1.0 + float(params["Pressure"]) / pres), 0.0)

    def _set_cold(self, sel, mass_g):
        self.mcld[sel] = mass_g[sel]
        self.mhot[sel] = 0.0
        self.msf[sel] = 0.0
        self.ehot[sel] = 0.0

    # ------------------------------------------------------------------
    def type_slice(self, t: int) -> slice:
        return slice(int(self.nstart[t]), int(self.nstart[t] + self.npart[t]))

    def ptype(self) -> np.ndarray:
        return np.repeat(np.arange(6), self.npart)

    def cold_gas(self) -> np.ndarray:
        """EG cold gas flag (multi-phase or T < 1e5 K), length npart[0]."""
        return self.mp | (self.temp < CONST.T_THRESHOLD)

    def hot_gas(self) -> np.ndarray:
        """EG hot gas flag (multi-phase or T > 1e5 K), length npart[0]."""
        return self.mp | (self.temp > CONST.T_THRESHOLD)

    def raw_block(self, name: str, t: int) -> np.ndarray:
        """Any snapshot block for type t, in code units (float32)."""
        return self._read(name, t).astype(f32)

    def pbc_diff(self, d: np.ndarray) -> np.ndarray:
        if not self.units.periodic:
            return d
        return _wrap_diff(d, self.box)

    def _no_wrap_needed(self, center) -> bool:
        """True if |pos - center| < box/2 for every loaded particle, so that the
        periodic correction is the identity (compact region, centre inside)."""
        if not self.units.periodic:
            return True
        if not hasattr(self, "_bounds"):
            if self.ntot == 0:
                self._bounds = (np.zeros(3), np.zeros(3))
            else:
                self._bounds = (self.pos.min(axis=0).astype(np.float64),
                                self.pos.max(axis=0).astype(np.float64))
        lo, hi = self._bounds
        c = np.asarray(center, dtype=np.float64)
        return bool(np.all(np.maximum(hi - c, c - lo) < 0.5 * self.box * 0.999))

    def rel_pos(self, center, idx=None) -> np.ndarray:
        """PBC-corrected positions relative to a centre (float64).

        For the full set the last result is cached (the centres do not change
        after the tracking), avoiding repeated large allocations."""
        if idx is None:
            key = tuple(np.asarray(center, dtype=np.float64))
            cache = getattr(self, "_relpos_cache", None)
            if cache is not None and cache[0] == key:
                return cache[1]
            res = self._rel_pos(center, None)
            res.setflags(write=False)
            self._relpos_cache = (key, res)
            return res
        return self._rel_pos(center, idx)

    def _rel_pos(self, center, idx=None) -> np.ndarray:
        p = self.pos if idx is None else self.pos[idx]
        d = p.astype(np.float64) - center
        if self._no_wrap_needed(center):
            return d
        return self.pbc_diff(d)
