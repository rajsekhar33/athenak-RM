# Cyclic zoom: scope and current limitations

[Method and software references](references.md#cyclic-zoom)

[Guo et al. (2025)](https://arxiv.org/abs/2504.16802) vary the inner radius of
the active domain to follow accretion and feedback across a wide range of
scales. The restrictions below apply only to cyclic zoom.

## Supported scope versus explicit guards

Cyclic zoom requires a three-dimensional mesh and hydro, MHD and/or radiation.
Its constructor rejects particles, turbulence driving, self-gravity, ion-neutral
two-fluid MHD, Z4c, ADM, dynamical GRMHD and shearing-box configurations.
Fixed-background GR is allowed, as exercised by the Bondi and monopole examples.
Particle support in ordinary AMR does not imply particle support in cyclic zoom.

Radiation and passive scalars have code paths in the zoom routines. Their
accuracy during zoom transitions remains unverified.

## Restart limitations

A cyclic-zoom restart can differ from an
uninterrupted run. In a short hydro test that stores a nonzero zoom zone, active
fields and stored data survived zero-evolution reload exactly, while subsequent
evolution differed by a maximum absolute density of about `1.64e-7`. This number
is fixture-specific, not a general accuracy bound. Zoom masking can modify active
cells after neighbor exchange; a restart refreshes neighboring ghost cells.

**Do not use `single_file_per_rank=true` for cyclic-zoom checkpoints.** A
four-rank test fails while writing stored zoom data and reports a broken restart
file. The zoom read/write routines accept the per-rank flag but do not implement
the required separate-file I/O/metadata handling. Use shared-file mode with the continuation
limitation above. Ordinary per-rank fluid/particle restart support is separate.

Some high-magnetization GRMHD restart differences also occur without zoom. They
must not all be attributed to the zoom mask ordering or treated as a validated
exact-restart mode merely because the stock monopole observable test passes.

## Bondi callback repair and regression

The fork reconstructs the process-local Bondi boundary parameters before the
restart early return in `src/pgen/tests/gr_bondi.cpp`. Fluid initialization
remains fresh-run-only. This fixes a separate pre-existing restart issue; it
does not change the cyclic-zoom algorithm.

`tst/inputs/gr_bondi_restart.athinput` and the four
`tst/test_suite/gr/test_gr_bondi_restart_*.py` wrappers exercise a static-refinement
Bondi problem with user boundaries. They compare cycle-eight fluid fields with
continuation from cycle three, checking finite values, geometry, time and every
conserved field. The fixture deliberately does not enable cyclic zoom.
