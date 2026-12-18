# AthenaK

Block-based AMR framework with fluid, particle and numerical relativity solvers in Kokkos.

## Overview

AthenaK is a complete rewrite of the AMR framework and fluid solvers in the Athena++ astrophysical MHD code using the [Kokkos](https://kokkos.org/) programming model.  Note that Athena++ is itself an extension of the original C-version of
Athena.

Using Kokkos enables *performance-portability*.  AthenaK will run on any hardware supported by Kokkos, including CPU, GPUs from various vendors, and ARM processors.

AthenaK is targeting challenging problems that require exascale resources, and as such it does not implement all of the features of Athena++.  Current code features are:
- Block-based AMR with dynamical execution via a task list
- Non-relativistic (Newtonian) hydrodynamics and MHD
- Special relativistic (SR) hydrodynamics and MHD
- General relativistic (GR) hydrodynamics and MHD in stationary spacetimes
- Relativistic radiation transport
- Lagrangian tracer particles, and charged test particles
- Numerical relativity solver using the Z4c formalism
- GR hydrodynamics and MHD in dynamical spacetimes

The numerical algorithms implemented in AthenaK are all based on higher-order finite volume methods with a variety of reconstruction algorithms, Riemann solvers, and time integration methods.

AthenaK was developed in conjunction with the
Parthenon AMR framework and borrows many features
from that effort. It is also closely related to the
[AthenaPK MHD code](https://kokkos.org/community/applications/athenapk/), which is another implementation
of Athena++ based on the Parthenon framework.

## Magnetic refinement and turbulence driving

AthenaK adapts Kengo Tomida’s [Athena++ face-field correction](THIRD_PARTY_NOTICES.md)
for MHD refinement. A new fine block takes the normal magnetic field on a
shared face from its existing fine neighbor. Reconstructing the interior
field from those boundary values preserves the flux resolved on that face.

The [turbulence driver](docs/references.md#turbulence-driving) evaluates
the work of the forcing at each Runge–Kutta stage. Set
`turb_driving/normalization = power` for fixed power or `rms_acceleration`
to prescribe the volume-weighted RMS acceleration with `accel_rms`.

See [Methods and software references](docs/references.md) for the methods
implemented in AthenaK-RM and the benchmarks used to verify them.

## Getting Started

See the [Documentation](https://ias-astrophysics.github.io/athenak-docs) to get started.

In particular, see the complete list of [requirements](https://ias-astrophysics.github.io/athenak-docs/requirements.html), or
instructions on how to [download](https://ias-astrophysics.github.io/athenak-docs/download.html) and [build](https://ias-astrophysics.github.io/athenak-docs/build.html) the code for various devices.
Other pages give instructions for running the code.

## Tutorials ##

The [Sod shock tube tutorial](https://ias-astrophysics.github.io/athenak-docs/quickstart.html)
walks through a complete run. The [sample inputs](inputs/) cover additional problems.

## Code papers

For more details on the features and algorithms implemented in AthenaK, see the code papers:
- [Stone et al (2024)](https://ui.adsabs.harvard.edu/abs/2024arXiv240916053S/abstract): basic framework
- [Zhu et al. (2024)](https://ui.adsabs.harvard.edu/abs/2024arXiv240910383Z/abstract): numerical relativity solver
- [Fields et al. (2024)](https://ui.adsabs.harvard.edu/abs/2024arXiv240910384F/abstract): GR hydro and MHD solver in dynamical spacetimes

Please reference these papers as appropriate for any publications that use AthenaK.
