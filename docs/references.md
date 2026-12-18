# Methods and software references

## Turbulence driving

The [forcing driver](../src/srcterms/turb_driver.cpp) uses the Fourier projection in
[Federrath et al. (2010), equation (6)](https://arxiv.org/abs/0905.1060).
`sol_fraction` weights the transverse component of each mode.
The longitudinal component receives the complementary weight.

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
  The tracer routines use David Stafford’s Mix13 finalizer from SplitMix64.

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
