# Methods and software references

## AthenaK and related codes

- Stone et al. (2024), [AthenaK: A Performance-Portable Version of the Athena++ AMR Framework](https://arxiv.org/abs/2409.16053).
  The [Kokkos](https://kokkos.org/) execution model, MeshBlocks and finite-volume solvers.
- Zhu et al. (2024), [Performance-Portable Numerical Relativity with AthenaK](https://arxiv.org/abs/2409.10383),
  and Fields et al. (2024), [Performance-Portable Binary Neutron Star Mergers with AthenaK](https://arxiv.org/abs/2409.10384).
  The Z4c spacetime solver and GRMHD in dynamical spacetimes.
- Stone, Tomida, White & Felker (2020), [The Athena++ Adaptive Mesh Refinement Framework: Design and Magnetohydrodynamic Solvers](https://doi.org/10.3847/1538-4365/ab929b).
  Block refinement, constrained transport and multistage integration.
- Stone, Gardiner, Teuben, Hawley & Simon (2008), [Athena: A New Code for Astrophysical MHD](https://doi.org/10.1086/588755).
  The original C implementation of Athena and its Cartesian MHD algorithms.
- Grete et al. (2023), [Parthenon: A performance portable block-structured adaptive mesh refinement framework](https://doi.org/10.1177/10943420221143775).
  Parthenon provides the mesh framework for [AthenaPK](https://kokkos.org/community/applications/athenapk/).

## Lagrangian tracers

- Genel, Vogelsberger, Nelson, Sijacki, Springel & Hernquist (2013), [Following the flow: tracer particles in astrophysical fluid simulations](https://doi.org/10.1093/mnras/stt1383).
  AREPO transfers Monte Carlo tracers in proportion to mass flux. The paper compares
  their sampling statistics with those of velocity tracers.
- Cadiou, Dubois & Pichon (2019), [Accurate tracer particles of baryon dynamics in the adaptive mesh refinement code RAMSES](https://doi.org/10.1051/0004-6361/201834496).
  A finite-volume Monte Carlo implementation on an adaptive mesh.
- Moseley, Teyssier & Abel (2026), [Itô tracers: continuous-trajectory Lagrangian particles for Eulerian hydrodynamics](https://doi.org/10.1093/mnras/stag1536).
  The Itô method uses the first two displacement moments of the mass transfer.
  Section 3.3 of the [preprint](https://arxiv.org/abs/2604.23041) compares
  Itô tracer-density statistics from mini-RAMSES with Monte Carlo results from RAMSES.
- Ketcheson (2010), [Runge–Kutta methods with minimum storage implementations](https://doi.org/10.1016/j.jcp.2009.11.006).
  Algorithm 3 and Table 2 give the two-register formulation for the
  four-stage, fourth-order fluid update used to accumulate tracer fluxes.

See the [tracer guide](lagrangian_tracer_particles.md) for the update rules
and [random sampling](#random-sampling) for the mixing function.

## Random sampling

- Steele, Lea & Flood (2014), [Fast splittable pseudorandom number generators](https://doi.org/10.1145/2660193.2660195).
  Sebastiano Vigna’s SplitMix64 supplies the 64-bit mixing function used to
  turn deterministic draw keys into pseudorandom values.

## Profiles and histograms

Drummond B. Fielding’s [AthenaK PDF output](../src/outputs/pdf.cpp) accumulates
cell weights in parallel. The [spatial profile output](../src/outputs/profile.cpp)
also accumulates the weighted field value in each bin. See the
[profile and PDF guide](profile_and_pdf_output.md) for the normalization.

## Interface areas

- Lewiner, Lopes, Vieira & Tavares (2003), [Efficient Implementation of Marching Cubes’ Cases with Topological Guarantees](https://doi.org/10.1080/10867651.2003.10487582).
  The case tables and ambiguity tests determine the topology of the triangulated surface.
- van der Walt et al. (2014), [scikit-image](https://doi.org/10.7717/peerj.453), PeerJ 2, e453.
  Lachlan Lancaster’s [AthenaK implementation](marching_cubes.md#provenance)
  uses Thomas Lewiner’s tables and Almar Klein’s case logic from scikit-image 0.23.2.
