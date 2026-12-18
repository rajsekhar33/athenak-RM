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

Kengo Tomida’s Athena++ face-field correction supplies the normal magnetic
field where a newly refined block meets an existing fine block. The
[third-party notice](../THIRD_PARTY_NOTICES.md) identifies the source files
and reproduction terms.

## Cyclic zoom

- Guo, Stone, Quataert & Springel (2025), [Cyclic Zoom: Multiscale GRMHD Modeling of Black Hole Accretion and Feedback](https://arxiv.org/abs/2504.16802).
  Successive changes of the active inner radius connect accretion and feedback
  across scales. See [supported physics and restart limits](cyclic_zoom_limitations.md).

## Turbulence driving

The [turbulence driver](../src/srcterms/turb_driver.cpp) offers fixed-power
driving as in Athena and Athena++. The AthenaPK convention for RMS driving
removes the mass-weighted mean acceleration and sets
$\left(\int |\boldsymbol a|^2\,dV/V\right)^{1/2}$ to `accel_rms`.

- Mignone et al. (2007), [PLUTO: A Numerical Code for Computational Astrophysics](https://doi.org/10.1086/513316).
  The PLUTO 4.3 forcing routine provides an example of stage-weighted work in a Runge–Kutta update.
- Federrath et al. (2010), [Comparing the statistics of interstellar turbulence in simulations and observations](https://doi.org/10.1051/0004-6361/200912437),
  and Federrath (2022), [TurbGen, ASCL 2204.001](https://ui.adsabs.harvard.edu/abs/2022ascl.soft04001F/abstract).
  The forcing mixture sets the relative strengths of solenoidal and compressive modes.
- Wibking & Krumholz (2022), [Quokka: A code for two-moment AMR radiation hydrodynamics on GPUs](https://doi.org/10.1093/mnras/stac439).
  Quokka and the [TurbGen](https://www.mso.anu.edu.au/~chfeder/codes/turbgen/turbgen.html)
  module for FLASH illustrate how to account for energy changes during finite velocity kicks.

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
- Okuta et al. (2017), [CuPy: A NumPy-Compatible Library for NVIDIA GPU Calculations](https://learningsys.org/nips17/assets/papers/paper_16.pdf).
  Gaussian filtering in CuPy and [SciPy](#numerical-libraries) provides an independent
  check on the smoothing in [multiscale area measurements](area_output.md).

## Structure functions

- Sadhukhan, Bhattacharya & Verma (2021), [fastSF: A parallel code for computing the structure functions of turbulence](https://doi.org/10.21105/joss.02185).
  Structure functions measure moments of increments between points at a given separation.
  The [AthenaK estimator](structure_function_output.md) uses sampled cell pairs
  and [deterministic random draws](#random-sampling).

## Power spectra

- Stockham (1966), [High-speed convolution and correlation](https://doi.org/10.1145/1464182.1464209).
  Autosorting FFT stages rearrange the data at each radix pass.
- Bluestein (1970), [A linear filtering approach to the computation of discrete Fourier transform](https://doi.org/10.1109/TAU.1970.1162132).
  A chirp convolution handles transform lengths with unsupported prime factors.
- FLASH Center, [FLASH User’s Guide, §8.10.1, Pfft](https://flash.rochester.edu/site/flashcode/user_support/flash_ug_devel/node64.html).
  FLASH and Athena++ illustrate distributed transforms with data redistribution
  between axes. Parthenon’s spectrum output supplies a comparison for shell counts.
  See the [spectrum guide](spectrum_output.md) for wavenumbers and normalization.

## Numerical libraries

- Harris et al. (2020), [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2).
  NumPy Fourier transforms supply reference coefficients for local and distributed FFTs.
- Virtanen et al. (2020), [SciPy 1.0](https://doi.org/10.1038/s41592-019-0686-2), Nature Methods 17, 261–272.
  The symmetric Hamming window sets the relative weights along a cropped axis.

## Super-time-stepping

- Meyer, Balsara & Aslam (2012), [A second-order accurate Super TimeStepping formulation for anisotropic thermal conduction](https://doi.org/10.1111/j.1365-2966.2012.20744.x),
  with the [2013 erratum](https://academic.oup.com/mnras/article/428/2/1855/1000287).
  The original second-order Runge–Kutta–Legendre (RKL2) diffusion step.
- Meyer, Balsara & Aslam (2014), [A stabilized Runge–Kutta–Legendre method for explicit super-time-stepping of parabolic and mixed equations](https://doi.org/10.1016/j.jcp.2013.08.021).
  The stability polynomial and stage recurrence determine the permitted superstep.
- Vaidya, Prasad, Mignone, Sharma & Rickler (2017), [Scalable explicit implementation of anisotropic diffusion with Runge–Kutta–Legendre super-time-stepping](https://doi.org/10.1093/mnras/stx2176).
  PLUTO’s explicit diffusion and RKL2 calculations include the saturated sawtooth test in §4.1.2.

## Thermal conduction

- Spitzer & Härm (1953), [Transport Phenomena in a Completely Ionized Gas](https://doi.org/10.1103/PhysRev.89.977).
  The collisional conductivity scales as $T^{5/2}$ for a fixed Coulomb logarithm.
- Cowie & McKee (1977), [The evaporation of spherical clouds in a hot gas. I. Classical and saturated mass loss rates](https://doi.org/10.1086/154911).
  The saturation scale is $5\phi\rho c_{\mathrm{iso}}^3$. For the smooth transition
  to the classical flux see [Vaidya et al., equations (2)–(5)](https://arxiv.org/html/1702.05487v2#S2).
- Sharma & Hammett (2007), [Preserving monotonicity in anisotropic diffusion](https://doi.org/10.1016/j.jcp.2007.07.026).
  Equation (8) gives the harmonic face coefficient. The limited transverse
  gradients control heat transport near extrema.
- Parrish & Stone (2005), [Nonlinear Evolution of the Magnetothermal Instability in Two Dimensions](https://doi.org/10.1086/444589).
  Heat spreads around a circular field in the hot-patch benchmark used in Sharma & Hammett §7.1.
- Sovinec et al. (2004), [Nonlinear magnetohydrodynamics simulation using high-order finite elements](https://doi.org/10.1016/j.jcp.2003.10.004).
  The NIMROD equilibrium test measures numerical transport across field lines.
  Sharma & Hammett §7.2 give the source-balanced Cartesian problem.
- Albery & Pittard (2026), [von Neumann Stability Analysis of Braginskii MHD: Thermal Conduction, Viscosity, Magnetic Diffusion, and Thermoelectric Effects; and an Implementation in Athena++](https://arxiv.org/abs/2611.05086).
  Section 6.1 gives three-dimensional thermal diffusion modes and their damping rates.

The [conduction guide](thermal_conduction.md) describes the face field and
slope limiters used in Athena, AthenaPK and AthenaK. See also
[super-time-stepping](#super-time-stepping).

## Viscosity

- Braginskii (1965), [Transport Processes in a Plasma](https://scixplorer.org/abs/1965RvPP....1..205B/abstract),
  *Reviews of Plasma Physics* 1, 205. The magnetized viscous stress depends on
  the rate of strain along the magnetic field.
- Parrish, McCourt, Quataert & Sharma (2012), [The Effects of Anisotropic Viscosity on Turbulence and Heat Transport in the Intracluster Medium](https://doi.org/10.1111/j.1365-2966.2012.20650.x).
  Appendix A describes the face stress and work flux in the C version of Athena.
- Kempf, Rincon & Clerc (2023), [Dynamical properties and detectability of the magneto-thermal instability in the intracluster medium](https://doi.org/10.1051/0004-6361/202347123).
  Appendix B describes the centered Cartesian gradients in the IDEFIX Braginskii operator.
- Berlok, Pakmor & Pfrommer (2020), [Braginskii viscosity on an unstructured, moving mesh accelerated with super-time-stepping](https://doi.org/10.1093/mnras/stz3115).
  The AREPO benchmarks in §4 test wave damping and the conversion of kinetic energy into heat.
- Hopkins (2017), [Anisotropic Diffusion in Mesh-Free Numerical Magnetohydrodynamics](https://doi.org/10.1093/mnras/stw3306).
  GIZMO provides a mesh-free treatment of viscous momentum and energy exchange.
- [Albery & Pittard (2026), §6.2 and Table 2](https://arxiv.org/abs/2611.05086).
  Velocity Fourier modes test damping by isotropic and parallel Braginskii viscosity.
- FLASH Center, [FLASH User’s Guide, §23.3, Viscosity](https://flash.rochester.edu/site/flashcode/user_support/flash_ug_devel/node147.html).
  The coefficient in the [viscosity guide](viscosity.md) is the dynamic viscosity.
  Divide by mass density to obtain kinematic viscosity.

### Hyperviscosity

- Haugen & Brandenburg (2004), [Inertial range scaling in numerical turbulence with hyperviscosity](https://doi.org/10.1103/PhysRevE.70.026405),
  equations (2)–(5), and Lyra et al. (2017), [Orbital Advection with Magnetohydrodynamics and Vector Potential](https://doi.org/10.3847/1538-3881/aa8811), Appendix.
  These give the general hyperstress and distinguish dynamic and kinematic coefficients.
- Nečas, Novotný & Šilhavý (1989), [Global solution to the ideal compressible heat conductive multipolar fluid](https://dml.cz/handle/10338.dmlcz/106776).
  Equation (2.12) and Example 2.21 describe mechanical work from higher stresses.
- [Pencil Code Collaboration (2021)](https://doi.org/10.21105/joss.02807), JOSS 6, 2807,
  and Rempel (2017), [Extension of the MURaM radiative MHD code for coronal simulations](https://doi.org/10.3847/1538-4357/834/1/10).
  Related numerical approaches include finite-difference hyperviscosity in the Pencil Code
  and slope-limited diffusion in MURaM.
- Tan, Aslam & Bertozzi (2025), [Explicit Monotone Stable Super-Time-Stepping Methods for Finite Time Singularities](https://arxiv.org/abs/2507.17062).
  Section 4.2 illustrates [RKL2](#super-time-stepping) for fourth-order surface diffusion.

## Ohmic resistivity

- Lesur et al. (2023), [IDEFIX: A versatile performance-portable Godunov code for astrophysical flows](https://doi.org/10.1051/0004-6361/202346005).
  The IDEFIX solver combines constrained transport with [RKL2](#super-time-stepping).
  The [Athena++](#athenak-and-related-codes) routine `FieldDiffusion::OhmicEMF`
  provides an example of averaging cell diffusivities to edges.
- Zier, Springel & Mayer (2024), [Non-ideal magnetohydrodynamics on a moving mesh I: Ohmic and ambipolar diffusion](https://doi.org/10.1093/mnras/stad3200).
  Section 3.3 and Appendix B3 give moving-mesh diffusion tests.
- JOREK, [Set Up Resistivity](https://iterorganization.github.io/JOREK/howto/physics_options/plasma_functions_and_coefficients/spitzer_resistivity.html).
  The [Ohmic guide](resistivity.md) converts electrical resistivity to magnetic
  diffusivity for the [Spitzer & Härm](#thermal-conduction) temperature dependence.
- Mignone et al. (2012), [The PLUTO Code for Adaptive Mesh Computations in Astrophysical Fluid Dynamics](https://doi.org/10.1088/0067-0049/198/1/7).
  Appendix A gives the donor-pressure prescription for saturated heat transport
  in coupled diffusion problems.
