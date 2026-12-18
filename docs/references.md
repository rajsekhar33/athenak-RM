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
