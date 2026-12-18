# Ellipticals, groups and BCGs

These analyses characterise spheroidal galaxies and the central galaxies of
groups and clusters. Like the other galpost extra analyses they are all off by
default; they can be switched on one by one or as a family with `GalaxyType`.

## Galaxy type

```
GalaxyType      guess          # none | disk | elliptical | guess
GuessCriterion  dt_eps         # dt_eps | kappa_co
GuessThreshold  -1             # <0: 0.5 for dt_eps, 0.4 for kappa_co
```

* `disk` switches on the disc analyses: `DiscStructure`, `KinematicProfiles`,
  `ToomreQ`, `BarStrength`, `BulgeDiscFit`, `KSRelation`,
  `MetallicityGradients`;
* `elliptical` switches on `SersicProfile`, `Shapes`, `SphericalKinematics`,
  `IFUKinematics`, `MassDistribution`, `Apertures`, `BCGAnalysis`,
  `HotGasProfiles`;
* both switch on `KinematicDecomposition`, `KappaRot`, `StellarPopulations`,
  `CentralBH`, `ScalingRelations`, `Maps`;
* `guess` classifies each galaxy: with `dt_eps` it is a disc if the fraction of
  stellar mass within rgal with ε = j_z/j_circ(E) > `DiscCircularity` exceeds
  the threshold; with `kappa_co` if κ_co within `KappaRotRadius` does.

A tag given explicitly always wins over the family: `ToomreQ 0` switches the
Toomre analysis off for disc galaxies, `IFUKinematics 1` switches the IFU
analysis on for every galaxy. The chosen type and the value of the criterion
are written in `scaling.*` (columns `galaxy type`, `value of GuessCriterion`).

## Frame and projections

All elliptical analyses use the stellar inertia frame of the galaxy: x, y, z
along the major, intermediate and minor axes of the stars within rgal (from the
iterated reduced inertia tensor), independently of the frame used for the
ExtractGalaxies profiles. Projected quantities are computed with the line of
sight along the three axes (projections 0, 1, 2) and along `Projections` random
directions (default 10, fixed seed); `scaling.*` contains the medians over all
projections (for the fast/slow rotator flags: the fraction of projections).

Profiles use `EllBins` logarithmic bins between `EllRmin` and `EllRmax`
(default: 2.8 times the stellar softening, from `SofteningStarsMaxPhys` or
`SofteningStars` of the GADGET parameter file, and rgal).

## Analyses

| tag | file | content |
|---|---|---|
| `SersicProfile` | `sersic.*`, `sbprofile.*` | projected stellar surface density; Sérsic fit (R_e, n, Σ_e) and projected half-mass radius within rgal for each projection; with `DoubleSersic` (always with `BCGAnalysis`) a two-component fit and the fraction of the outer component |
| `Shapes` | `shape.*` | b/a, c/a, triaxiality T = (1−(b/a)²)/(1−(c/a)²) of stars and DM within ellipsoids of semi-major axis `ShapeRadii` × R_e and rgal; angle between minor axis and stellar angular momentum |
| `SphericalKinematics` | `aniso.*` | mean v_φ, σ_r, σ_θ, σ_φ and anisotropy β = 1 − (σ_θ²+σ_φ²)/(2σ_r²) of stars and DM in spherical shells (z along the stellar angular momentum) |
| `IFUKinematics` | `ifu.*`, `ifumap_*` | mass-weighted line-of-sight velocity and dispersion maps (pixels `IFUPixel`, default R_e/8, with at least `IFUMinParticles` particles); within the ellipse of area πR_e²: ellipticity, λ_R, (V/σ)_e, σ_e; kinematic misalignment between the projected angular momentum and the photometric minor axis; fast-rotator flag λ_Re > 0.31√ε (Emsellem et al. 2011) and slow-rotator flag λ_Re < 0.08 + ε/4 with ε < 0.4 (Cappellari 2016) |
| `MassDistribution` | `massdist.*` | total, stellar and DM mass within r, DM fraction, total density, mass-weighted density slope γ′(<r) = 3 − 4πr³ρ(r)/M(<r) (Dutton & Treu 2014), circular velocity; in `scaling.*` γ′ and the local slope fitted between 0.5 and 2 R_e, f_DM within the sphere and the cylinder of radius R_e |
| `Apertures` | `apertures.*` | M500c, R500c, M200c, R200c about the galaxy centre; stellar masses within `ApertureRadii` (3D and projected) and within 0.1 R500c |
| `BCGAnalysis` | `apertures.*` | BCG/ICL separation with three methods: aperture (`ICLAperture`, default 50 kpc, to R500c), outer component of the double Sérsic fit, two Maxwellians fitted to the speed distribution of the stars of the main subhalo (Dolag et al. 2010); offsets of the galaxy centre from the centre of mass within R500c and from the potential minimum (`POT` block); log stellar-mass gaps M*1/M*2 and M*1/M*4 within R500c |
| `HotGasProfiles` | `hotgas.*` | gas with T > `XrayTmin` (default 5×10⁵ K), multi-phase / star-forming gas excluded, to 1.5 R500c: n_e, mass-weighted, spectroscopic-like (Mazzotta et al. 2004, T > 0.5 keV) and emission-weighted T, entropy K = kT n_e^(−2/3), pressure, metallicity, cooling time, free-fall time and their ratio; in `scaling.*` L_X and gas mass within R500c, core-excised T_sl, K and t_cool at 0.01 R500c |

**Satellites and SubFind.** The BCG analysis excludes the stars bound to other
subhaloes and uses the dynamical method only with SubFind membership
(`ReadSubFindGals` + `SubUsePartAssignment`); the mass gaps need a SubFind
catalogue in `GroupDir`. With a FoF selection these columns are NaN.

**Cooling times** use bremsstrahlung only, Λ = 1.2 × 1.42×10⁻²⁷ √T erg cm³ s⁻¹;
L_X is the corresponding bolometric bremsstrahlung luminosity. Both are
underestimated at T ≲ 2 keV, where line emission dominates.

## Sub-grid model

galpost recognises the star-formation model of the run (`SubgridModel auto`):

* **MUPPI** if `.muppi` files or MUPPI blocks (`EHOT`, `MCLD`, …) are present:
  cold and hot masses of multi-phase particles come from `MCLD` and `MHOT`;
* **lt07**, the effective model of Springel & Hernquist (2003) with the
  chemistry of Tornatore et al. (2007), if gas has an `SFR` block and there is
  nothing of MUPPI. GADGET computes sfr = (1−β) x m / t_sfr with
  t_sfr = t*₀ (ρ/ρ_th)^(−1/2), so the cold fraction x of each star-forming
  particle follows exactly from its SFR and the GADGET parameters `FactorSN`,
  `MaxSfrTimescale` and the threshold ρ_th (`PhysDensThresh` tag, else
  `CritPhysDensity`, else the minimum density of star-forming gas). As a check
  x is also computed from the effective internal energy
  u = (1−x) u_hot + x u_cold; the median difference is printed in the log.
  Star-forming particles are then treated as multi-phase, with cold mass x m.

`SubgridModel muppi` or `lt07` forces the model.

## Notes on OpenGadget outputs

* Runs compiled with `DS_SHIFT_BOX` (Dianoga zoom initial conditions) write
  snapshot and SubFind positions shifted by −BoxSize/2, but FoF `group_tab`
  centres unshifted. `PositionShift auto` detects the shift from negative
  coordinates and moves the FoF centres to the snapshot frame.
* Recent OpenGadget versions take the units and other parameters from compiled
  defaults when they are missing from the parameter file. galpost then reads
  them from `parameters-usedvalues` (or `<paramfile>-usedvalues`) in the same
  directory.
