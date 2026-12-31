# Methods and software references

## Turbulence driving

The [forcing driver](../src/srcterms/turb_driver.cpp) uses the Fourier projection in
[Federrath et al. (2010), equation (6)](https://arxiv.org/abs/0905.1060).
`sol_fraction` weights the transverse component of each mode.
The longitudinal component receives the complementary weight.

For `normalization = rms_acceleration`, the driver follows
[AthenaPK](https://kokkos.org/community/applications/athenapk/)’s `Perturb()`
routine. It subtracts the mass-weighted mean acceleration, then scales
the field to the volume-weighted RMS acceleration `accel_rms`.

## Lagrangian tracers

- Genel, Vogelsberger, Nelson, Sijacki, Springel & Hernquist (2013), [Following the flow: tracer particles in astrophysical fluid simulations](https://doi.org/10.1093/mnras/stt1383).
  In the AREPO transfer rule (§2.2), each outgoing face uses the donor mass
  remaining after the preceding faces. The [MC pusher](../src/particles/particles_pushers.cpp)
  caps each conditional probability at one.
- Moseley, Teyssier & Abel (2026), [Itô tracers: continuous-trajectory Lagrangian particles for Eulerian hydrodynamics](https://doi.org/10.1093/mnras/stag1536).
  The Itô pusher computes the first two displacement moments from cell-face
  mass transfers. It interpolates the moments to the particle using cloud-in-cell
  weights, as in [the mini-RAMSES implementation, §3.2](https://arxiv.org/html/2604.23041v3#S3.SS2).
- Ketcheson (2010), [Runge–Kutta methods with minimum storage implementations](https://doi.org/10.1016/j.jcp.2009.11.006).
  The [tracer flux calculation](lagrangian_tracer_particles.md) propagates the
  contribution of each stage through the two-register RK4 update in Algorithm 3
  and Table 2. AthenaK and Athena++ use this recurrence for the fluid variables.

## Random sampling

- Steele, Lea & Flood (2014), [Fast splittable pseudorandom number generators](https://doi.org/10.1145/2660193.2660195).
  The SplitMix family provides the basis for Sebastiano Vigna’s SplitMix64.
  Tracer and pair sampling use David Stafford’s Mix13 finalizer from SplitMix64.

## Profiles and histograms

The [spatial profile output](../src/outputs/profile.cpp) adapts the parallel
binning in Drummond B. Fielding’s [AthenaK PDF output](../src/outputs/pdf.cpp).
Each spatial bin accumulates the weighted field sum and the total weight.
Their ratio gives the [mean profile](profile_and_pdf_output.md).

## Interface areas

- Lewiner, Lopes, Vieira & Tavares (2003), [Efficient Implementation of Marching Cubes’ Cases with Topological Guarantees](https://doi.org/10.1080/10867651.2003.10487582).
  The case tables and ambiguity tests determine the topology of the triangulated surface.
- van der Walt et al. (2014), [scikit-image](https://doi.org/10.7717/peerj.453), PeerJ 2, e453.
  Lachlan Lancaster’s [marching-cubes implementation](marching_cubes.md#provenance)
  uses Thomas Lewiner’s tables and Almar Klein’s case logic from scikit-image 0.23.2.

The [multiscale area diagnostic](area_output.md) evaluates the surface at
different sampling intervals or after smoothing the phase indicator.

## Structure functions

The [structure-function estimator](structure_function_output.md) samples
cell pairs within and across MeshBlocks. It weights each contribution by
the inverse sampling probability and uses [deterministic draws](#random-sampling)
for reproducible sampling.

[Marcotte (1996), *Fast variogram computation with FFT*](https://doi.org/10.1016/S0098-3004%2896%2900026-X)
expresses binned squared differences through lagged correlations. The
[all-pairs estimator](structure_function_output.md#all-pairs-fft) extends
this identity to pair weights and the longitudinal and transverse projections
of a velocity increment tensor. Its second moment is twice the semivariogram
for the same pairs and weights.

[Metha & Berger, *A “Rosetta Stone” for Studies of Spatial Variation in Astrophysical Data*](https://arxiv.org/pdf/2407.14068#page=26)
give the relation between the second-order structure function, semivariogram
and covariance in equations (40)–(41). The [mask calculation](structure_function_output.md#how-the-fft-counts-pairs)
retains the endpoint sums for each displacement.

## Energy transfer

- Kida & Orszag (1990), [Energy and spectral dynamics in forced compressible turbulence](https://doi.org/10.1007/BF01065580).
  The kinetic energy spectrum uses the Fourier coefficients of
  $\sqrt{\rho}\,\mathbf u$.
- Grete et al. (2017), [Energy transfer in compressible magnetohydrodynamic turbulence](https://arxiv.org/abs/1706.06339).
  The [transfer diagnostic](energy_transfer_output.md) uses the kinetic
  variable $\sqrt{\rho}\,\mathbf u$ and separates magnetic tension from
  magnetic pressure. The [centered derivative](../src/outputs/transfer.cpp#L61)
  uses the same periodic stencil as Philipp Grete’s `MPIderiv2` routine.
- Grete, O’Shea & Beckwith (2021), [As a matter of tension: kinetic energy spectra in MHD turbulence](https://arxiv.org/abs/2009.03342).
  Equations (1)–(7) describe the shell decomposition and transfer channels.
  [`Work::Donor`](../src/outputs/transfer.cpp#L280) evaluates the advection,
  compression, tension and magnetic-pressure terms.
- Beattie et al. (2025), [The spectrum of magnetized turbulence in the interstellar medium](https://arxiv.org/abs/2504.07136).
  Figure 2c–d and Section 8 illustrate how kinetic and magnetic transfer
  matrices distinguish local from nonlocal redistribution.
- Weideman & Reddy (2000), [A MATLAB differentiation matrix suite](https://doi.org/10.1145/365723.365727).
  The Fourier differentiation matrix gives an independent real-space check
  on the spectral derivative.

## Power spectra

The [distributed transform](spectrum_output.md) uses two algorithms for
[local FFTs](../src/fft/local_fft.hpp).

- Stockham (1966), [High-speed convolution and correlation](https://doi.org/10.1145/1464182.1464209).
  Autosorting FFT stages rearrange the data at each radix pass.
- Bluestein (1970), [A linear filtering approach to the computation of discrete Fourier transform](https://doi.org/10.1109/TAU.1970.1162132).
  A chirp convolution handles lengths with unsupported prime factors.

For a cropped axis, the symmetric Hamming window follows the convention of
[SciPy](https://doi.org/10.1038/s41592-019-0686-2) (Virtanen et al. 2020).
The spectrum calculation rescales the window to unit mean square.

## Adaptive mesh refinement

Kengo Tomida’s [Athena++ face-field correction](../THIRD_PARTY_NOTICES.md)
preserves the normal magnetic flux where a newly refined block meets an
existing fine neighbor. The [refinement routines](../src/mesh/mesh_refinement.cpp)
copy that face before prolongating the interior field.

- Zhang & Shu (2010), [On positivity-preserving high order discontinuous Galerkin schemes for compressible Euler equations on rectangular meshes](https://doi.org/10.1016/j.jcp.2010.08.016).
  The [hydro prolongation limiter](../src/mesh/prolongation.hpp) applies this
  scaling principle to a group of child cells. A common factor reduces their
  deviations from the parent state while preserving their mean.

## Thermal conduction

The [field-aligned flux](thermal_conduction.md) uses the normal magnetic field
on each constrained-transport face. The van Leer option uses the face stencil
of Athena (C). The monotonized-central option uses the limiter found in AthenaPK.

- Sharma & Hammett (2007), [Preserving monotonicity in anisotropic diffusion](https://doi.org/10.1016/j.jcp.2007.07.026).
  Equation (8) gives the harmonic face conductivity. Equations (17)–(18)
  describe how to limit transverse temperature gradients near extrema.
- Spitzer & Härm (1953), [Transport Phenomena in a Completely Ionized Gas](https://doi.org/10.1103/PhysRev.89.977).
  The collisional conductivity scales as $T^{5/2}$ at fixed Coulomb logarithm.
- Cowie & McKee (1977), [The evaporation of spherical clouds in a hot gas. I. Classical and saturated mass loss rates](https://doi.org/10.1086/154911).
  The saturation scale is $5\phi\rho c_{\rm iso}^3$.
- Vaidya, Prasad, Mignone, Sharma & Rickler (2017), [Scalable explicit implementation of anisotropic diffusion with Runge–Kutta–Legendre super-time-stepping](https://doi.org/10.1093/mnras/stx2176).
  PLUTO’s equation (2) gives the smooth transition from classical to saturated
  heat flux. Section 4.1.2 describes the saturated sawtooth test.
- Mignone et al. (2012), [The PLUTO Code for Adaptive Mesh Computations in Astrophysical Fluid Dynamics](https://doi.org/10.1088/0067-0049/198/1/7).
  Appendix A gives the donor-pressure prescription used to evaluate the
  saturated heat flux at a face.

### Conduction benchmarks

- Parrish & Stone (2005), [Nonlinear Evolution of the Magnetothermal Instability in Two Dimensions](https://doi.org/10.1086/444589).
  Heat spreads along a circular field in the hot-patch test of Sharma & Hammett §7.1.
- Sovinec et al. (2004), [Nonlinear magnetohydrodynamics simulation using high-order finite elements](https://doi.org/10.1016/j.jcp.2003.10.004).
  The NIMROD equilibrium test measures numerical heat transport across field
  lines. Sharma & Hammett §7.2 give the source-balanced Cartesian problem.
- Albery & Pittard (2026), [von Neumann Stability Analysis of Braginskii MHD: Thermal Conduction, Viscosity, Magnetic Diffusion, and Thermoelectric Effects; and an Implementation in Athena++](https://arxiv.org/abs/2611.05086).
  Section 6.1 gives three-dimensional thermal diffusion modes and their damping rates.

## Viscosity

- Braginskii (1965), [Transport Processes in a Plasma](https://static.ias.edu/pitp/2016/sites/pitp/files/braginskii_1965-1.pdf#page=3),
  *Reviews of Plasma Physics* 1, 205. The parallel stress depends on the rate
  of strain along the magnetic field.
- Parrish, McCourt, Quataert & Sharma (2012), [The Effects of Anisotropic Viscosity on Turbulence and Heat Transport in the Intracluster Medium](https://doi.org/10.1111/j.1365-2966.2012.20650.x).
  Appendix A describes the face stress and work flux in the C version of Athena.
- Kempf, Rincon & Clerc (2023), [Dynamical properties and detectability of the magneto-thermal instability in the intracluster medium](https://doi.org/10.1051/0004-6361/202347123).
  The [parallel viscosity operator](viscosity.md) uses the centered Cartesian
  gradients described for IDEFIX in Appendix B.
- Berlok, Pakmor & Pfrommer (2020), [Braginskii viscosity on an unstructured, moving mesh accelerated with super-time-stepping](https://doi.org/10.1093/mnras/stz3115).
  Equation (52) gives the diffusion timestep scaling. The AREPO benchmarks in
  §4 test wave damping and the conversion of kinetic energy into heat.
- [Albery & Pittard (2026), §6.2 and Table 2](https://arxiv.org/abs/2611.05086).
  Velocity Fourier modes test damping by isotropic and parallel Braginskii viscosity.

### Spitzer viscosity

- Schmidt et al. (2017), [Viscosity, pressure, and support of the gas in simulations of merging cool-core clusters](https://arxiv.org/html/1705.06933#S3.E2).
  Equation (2) gives the dependence of ion dynamic viscosity on temperature,
  ionic charge, ion mass and the Coulomb logarithm.
- FLASH Center, [FLASH User’s Guide 4.8, §23.3.2, Spitzer viscosity](https://web.archive.org/web/20261207231543id_/https://flash.rochester.edu/site/flashcode/user_support/flash_ug_devel.pdf#page=397).
  The viscosity coefficient is dynamic. Divide by mass density to obtain
  kinematic viscosity.

### Hyperviscosity

- Haugen & Brandenburg (2004), [Inertial range scaling in numerical turbulence with hyperviscosity](https://doi.org/10.1103/PhysRevE.70.026405),
  equations (2)–(5), and Lyra et al. (2017), [Orbital Advection with Magnetohydrodynamics and Vector Potential](https://doi.org/10.3847/1538-3881/aa8811), Appendix.
  The fourth-order stress uses the constant dynamic coefficient form of the
  general hyperstress. Haugen & Brandenburg’s simulations used sixth order.
- Nečas, Novotný & Šilhavý (1989), [Global solution to the ideal compressible heat conductive multipolar fluid](https://dml.cz/handle/10338.dmlcz/106776).
  Equation (2.12) and Example 2.21 describe the higher-stress work included
  in the ideal-gas energy flux.

## Ohmic resistivity

The [temperature-dependent Ohmic operator](resistivity.md) averages cell
diffusivities at edges as in [Athena++](https://doi.org/10.3847/1538-4365/ab929b)
`FieldDiffusion::OhmicEMF`. The induction and energy fluxes use the same
edge diffusivities.

- JOREK, [Set Up Resistivity](https://iterorganization.github.io/JOREK/howto/physics_options/plasma_functions_and_coefficients/spitzer_resistivity.html).
  The [Ohmic guide](resistivity.md) converts electrical resistivity to magnetic
  diffusivity for the [Spitzer & Härm](#thermal-conduction) temperature dependence.
- Zier, Springel & Mayer (2024), [Non-ideal magnetohydrodynamics on a moving mesh I: Ohmic and ambipolar diffusion](https://doi.org/10.1093/mnras/stad3200).
  Section 3.3 and Appendix B3 give the resistive Alfvén-wave benchmark.
- [Albery & Pittard (2026), §6.3 and Table 2](https://arxiv.org/abs/2611.05086).
  Magnetic Fourier modes test the rate of Ohmic decay.
