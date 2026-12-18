# Lagrangian Tracer Particle Pushers in AthenaK

[Method and software references](references.md#lagrangian-tracers)

This note documents the Lagrangian tracer particle module and its three
interchangeable pusher (update-rule) choices: a flux-based stochastic
cell-jump method, a continuous stochastic-displacement method built from the
same flux moments, and a classical CIC-velocity tracer, plus the RK-integrator
support and optional accuracy constraint added alongside them.

See [Verification](#verification) below for test figures, and the
[particle validation report](feature-validation/particles/README.md) for
results by code revision, source locations, data and plotting instructions.

- `pusher = lagrangian_mc`: flux-based stochastic cell-jump tracer, after
  Genel et al. 2013 (arXiv:1305.2195). After each hydro/MHD update, each
  particle uses the mass fluxes through the faces of its current cell to
  choose whether it jumps to a neighboring cell. In expectation, particles
  sample the same mass transport as the finite-volume fluid update.
- `pusher = ito_2` (aliases `ito2`, `ito`): a continuous Ito-2 tracer built
  from the first two moments of the same local flux transition kernel, after
  Moseley, Teyssier & Abel 2026 (arXiv:2604.23041). Rather than a discrete
  cell jump, the particle receives a continuous stochastic displacement whose
  mean and variance match the MC method's first two moments.
- `pusher = classical` (aliases `classical_lagrangian`, `lagrangian_tracer`):
  an ordinary velocity-field tracer, using cloud-in-cell (CIC) interpolation
  of the primitive velocity onto the particle position.

Genel et al. describe this MC method in AREPO. In the turbulence comparison
of Moseley et al., mini-RAMSES evolved the Itô tracers and RAMSES evolved
the MC tracers.

Set `particle_type = mass_tracer` to select the shared tracer storage,
boundary exchange, restart and output routines. The aliases `lagrangian_mc`
and `lagrangian_tracer` select the same storage. Choose the update rule
separately with `pusher`.

## Where the Code Lives

Core particle module:

- `src/particles/particles.hpp` / `src/particles/particles.cpp`
  `Particles`: particle data arrays, particle types, pusher selection, task
  IDs, and the `<particles>` input block parsing.
- `src/particles/particles_tasks.cpp`
  Registers particle tasks in `after_timeintegrator`, after the fluid time
  integrator, so the completed fluid update and its saved mass fluxes (where
  needed) are available.
- `src/particles/particles_pushers.cpp`
  `Particles::PushLagrangianTracer()`, `Particles::PushLagrangianMC()`,
  `Particles::PushIto2()`, `Particles::AdjustMeshRefinement()`, and
  `Particles::NewTimeStep()` (the optional Ito-2 locality-dt constraint).
- `src/bvals/bvals_part.cpp`
  Particle GID updates and MPI exchange when particles cross
  MeshBlock/rank boundaries.

Restart and output support:

- `src/outputs/res_prtcl.cpp` — particle restart files, `file_type = prst`.
- `src/outputs/bin_prtcl.cpp` — particle diagnostic/analysis files,
  `file_type = pbin`.
- `src/outputs/outputs.cpp` — registers `prst`, `pbin`, `pvtk`, and `trk`.
- `src/pgen/pgen.cpp` — reads particle restart files when run with
  `-p <particle_restart_file>`; also `ProblemGenerator::InitializeLagrangianParticles()`,
  a reusable fresh-run initializer.

Example pgens using the initializer:

- `src/pgen/tests/advection.cpp` (square-wave/advection tests)
- `src/pgen/fluids/turb.cpp` (turbulence tests)

RK-integrator support used by `lagrangian_mc`/`ito_2` (see "RK-Integrator
Support" below):

- `src/hydro/hydro.cpp`/`.hpp`, `src/hydro/hydro_fluxes.cpp` and the MHD
  equivalents `src/mhd/mhd.cpp`/`.hpp`, `src/mhd/mhd_fluxes.cpp` — the
  `SaveFlux()` per-stage density-flux quadrature and the `u0idnsaved`
  start-of-step density snapshot.
- `src/mhd/mhd_tasks.cpp` — `MHD::CopyCons()`'s RK4(4)[2S] stage-register
  update, a general fix independent of particles (any nontrivial MHD+RK4
  evolution needs it; see that section for why).

## Particle State

For `particle_type = mass_tracer`, real particle data (indexed by
`src/athena.hpp`'s `ParticlesIndex` enum):

- `IPX`, `IPY`, `IPZ`: particle position.

None of the three tracer pushers use the particle velocity slots
(`IPVX`/`IPVY`/`IPVZ`) — those are only used by the separate `drift` pusher
(`particle_type = cosmic_ray`). The MC and Ito-2 pushers compute displacement
from fluid mass fluxes; the classical pusher interpolates the fluid velocity
field directly and applies it explicitly.

Integer particle data:

- `PGID`: global MeshBlock ID currently owning the particle.
- `PTAG`: persistent particle tag (used as one input to the deterministic
  random draws below).
- `PLASTMOVE`: status and, for the MC pusher, last-move encoding (see below).
  `>= 0` active; `-1` frozen (crossed a user boundary); `-2` reserved for a
  not-yet-implemented deletion marker.
- `PLASTLEVEL`: refinement level of the particle's previous cell, used by
  `AdjustMeshRefinement()`.

## Pusher Choices and Update Methods

```ini
<particles>
particle_type = mass_tracer
pusher        = classical   # or lagrangian_mc, or ito_2
ppc           = 1.0         # initial per-MeshBlockPack array sizing
target_count  = 100000      # actual fresh-run particle count target
```

`particle_type` selects the shared storage layout. `ppc`
(particles-per-cell) sizes the initial per-pack particle array allocation;
`target_count`, read separately by `InitializeLagrangianParticles()`, is what
actually determines the fresh-run global particle count (see "What a Problem
Generator Must Do").

### Classical Velocity-Field Tracer

`pusher = classical` treats particles as passive points advected by the
cell-centered primitive velocity field. `PushLagrangianTracer()` CIC-
interpolates `w0(IVX/IVY/IVZ)` onto the particle position and applies
`x_new = x_old + dt*v_interp`. It does not request saved mass fluxes and sets
`PLASTMOVE = 0` (it doesn't use the MC face/parity encoding below). It is not
expected to exactly reproduce finite-volume density transport — the fluid
density is updated by face-integrated mass fluxes, while these particles move
by an interpolated velocity field. That mismatch is exactly what the Ito-2
and MC methods are designed to avoid.

### Lagrangian Monte Carlo Tracer

`pusher = lagrangian_mc` uses the saved density fluxes from the
just-completed fluid update (see "RK-Integrator Support"). For each active
particle, `PushLagrangianMC()`:

1. Locates the particle's owner MeshBlock and active cell.
2. Initializes the remaining donor density from the start-of-step value
   `u0idnsaved(m,k,j,i)`. The saved face fluxes include the factor `dt/dx`,
   so each transfer has the same units as density.
3. Visits active faces in the order `-x1, +x1, -x2, +x2, -x3, +x3`. It skips
   inflow and outward transfers below `1e-12` times the initial donor density.
4. For each eligible face, draws a separate uniform deviate. The probability
   of leaving through that face, conditional on reaching it, is
   `min(outward_transfer / remaining_density, 1)`, or one if the remaining
   density is zero. A rejected transfer reduces the remaining density by
   that amount before the next face is tested.
5. Moves one local cell width through the first accepted face. If no face
   is accepted, the particle stays in its donor cell.
6. Encodes the current cell parity and selected face in `PLASTMOVE`
   (`1`-`6` = left/right `x1`/`x2`/`x3` face; parity bits
   `32*(i%2) + 16*(j%2) + 8*(k%2)` packed into the high bits), and the
   current refinement level in `PLASTLEVEL`.

`AdjustMeshRefinement()` uses that packed `PLASTMOVE` state when a jump
crosses a coarse/fine boundary — this correction is MC-specific, since only
the MC pusher represents motion as a discrete cell-center-to-cell-center jump.

### Ito-2 Tracer

`pusher = ito_2` converts the same left/right outward transition
probabilities into a continuous stochastic displacement per active direction:

```text
dx * (cminus + sqrt(variance) * xi)
cminus   = p_right - p_left
variance = max(p_left + p_right - cminus^2, 0)
```

`cminus` is the mean displacement (in cell-width units) of the corresponding
MC left/stay/right step; the square-root term supplies the matching variance.
`xi` is a stateless uniform deviate rescaled to zero mean, unit variance
(`sqrt(3)*(2*u - 1)`), with independent streams per coordinate.

Per Moseley, Teyssier & Abel 2026 Sec. 3.1, `PushIto2()` **CIC-interpolates**
these moments onto the particle's continuous position, rather than using a
single nearest-grid-point cell (which the paper notes is "much noisier by
nature"). Concretely, for each of the (up to 8) surrounding cells:

1. Compute that cell's `cminus`/`cplus`/`variance` from its own saved fluxes
   and `u0idnsaved` donor mass (skipping any cell whose donor mass is
   `<= 0.0` — unreachable in practice, since AthenaK's density floor keeps
   `u0idnsaved` strictly positive in any valid simulation state).
2. Accumulate the CIC-weighted sum of these **already-derived moments**
   across valid corners — not the raw face probabilities, since interpolating
   before the nonlinear `cminus^2` step would be a different, incorrect
   quantity.

The lower corner is clamped to `[is, ie-1]` (one cell tighter than the
classical pusher's `[is-1, ie]`), since these moments come from
`u0idnsaved`/saved fluxes, which are only guaranteed valid on the active
zone, unlike cell-centered primitives that extend one ghost cell further.

Because a near-vacuum donor cell can leave `p_left`/`p_right` well outside
`[0,1]` (the hydro CFL condition only bounds the net six-face flux
divergence, not any single face's flux/mass ratio in isolation), a single
unbounded displacement could push a particle to an undefined cell index.
`PushIto2()` guards against this by sub-cycling: it splits the total
`cminus`/`variance` (computed once, from the unscaled moments) into `nsub`
equal shares when `Cplus > 1`, rather than rescaling probabilities and
recomputing moments per sub-step (which would inflate the summed variance).
Each active direction draws independent stateless `xi` values.

Ito-2 particles do not run `AdjustMeshRefinement()` — they are continuous
displacements, not discrete cell-center jumps, and don't store a
last-crossed-face state. Ordinary `NewGID()`/boundary-exchange tasks handle
MeshBlock/rank reassignment after the update.

## RK-Integrator Support

`lagrangian_mc`/`ito_2` need the fluid's density flux integrated over the
**full timestep**, not just the flux from whichever RK stage happens to run
last. `Hydro::SaveFlux()`/`MHD::SaveFlux()` (registered in the `stagen` task
list, a no-op unless a mass-conserving pusher calls
`SetSaveUFlxIdn()` on construction) accumulate each stage's density flux with
an **exact quadrature weight**, derived from the driver's actual per-stage
register recurrence (`gam0`/`gam1`/`beta`/`delta`) rather than assuming a
fixed 2-stage (`dt/2`-per-stage) integrator. This makes it correct for
RK1-RK4, not just RK2.

For RK4(4)[2S] specifically, the driver's `u1` register is legitimately
repurposed as a stage accumulator after the first stage (see
`Hydro::CopyCons()`/`MHD::CopyCons()`), so it no longer holds the
start-of-step density the way it does for RK1-RK3. `SaveFlux()` therefore
also snapshots the true stage-1 density into a separate `u0idnsaved` buffer,
and both pushers read their donor mass from that buffer rather than `u1`
directly — this is what makes the transition-probability normalization
correct regardless of integrator.

For the four-stage, fourth-order 2S method in
[Ketcheson (2010), Algorithm 3 and Table 2](https://doi.org/10.1016/j.jcp.2009.11.006),
`MHD::CopyCons()` maintains the conserved and face-field accumulators after
stage 1. The corresponding [Athena++](https://doi.org/10.3847/1538-4365/ab929b)
integrator uses the same register recurrence.

## Optional Ito-2 Locality Timestep Constraint

Moseley, Teyssier & Abel 2026 Eq. 63 gives a stronger, *accuracy*-motivated
locality bound on Ito-2's drift, `|u_i|*dt/h < 1/4`, in addition to the
`Cplus > 1` *stability* guard `PushIto2()` already enforces unconditionally.
The paper itself notes enforcing it "makes little difference to the
results," so it is off by default:

```ini
<particles>
ito2_enforce_locality_dt = true   # default: false
```

When enabled (`ito_2` only; no effect for any other pusher),
`Particles::NewTimeStep()` evaluates `dt_new < dt/(4*max|cminus_i|)` from the
same per-cell saved fluxes `PushIto2()` reads, using the un-interpolated
(host-cell) `cminus_i` — deliberately not CIC-smoothed, since this sets one
scalar `dt` for the whole domain.

## Restart-Safe Randomness

MC and Itô draws use the 64-bit mixing function from Sebastiano Vigna’s
SplitMix64, based on [Steele, Lea & Flood (2014)](https://doi.org/10.1145/2660193.2660195).

Each draw is keyed by the particle tag `PTAG`, cycle number `ncycle` and
`random_seed`. The key also identifies the particular draw within a cycle.

- MC uses the face index 0–5 in the order listed above.
- Itô-2 uses `10000 * direction + isub`, with direction 1, 2 or 3 and
  subdraw index `isub` starting at zero.
- The extra MC draw in `AdjustMeshRefinement()` uses `random_seed + 1`.

The default `random_seed` is `-1` on every rank. Keeping the seed and particle
tags fixed preserves the keys across restarts and changes in rank ownership.

## Boundary Exchange

After the pusher moves particles, `src/bvals/bvals_part.cpp`:

1. `SetNewPrtclGID()` checks whether each particle crossed a MeshBlock
   boundary.
2. Particles destined for another MPI rank are queued for send.
3. `CountSendsAndRecvs()`/`InitPrtclRecv()`/`PackAndSendPrtcls()`/
   `RecvAndUnpackPrtcls()`/`ClearPrtclRecv()`/`ClearPrtclSend()` exchange
   particle data.
4. Local particle arrays are resized and compacted.

Particles that cross a user boundary are frozen (`PLASTMOVE = -1`). Periodic
boundaries wrap positions across the global mesh extent.

## What a Problem Generator Must Do

The particle module allocates arrays, selects the pusher, and handles
movement; a problem generator still owns initial particle placement for a
fresh run:

```cpp
if (restart) return;   // particles are read from -p <file> on restart, not regenerated
...
InitializeLagrangianParticles(pin, u0_);
```

The reusable initializer computes the domain-integrated mass (or volume, with
`uniform_by_volume = true`) and divides by `target_count` to get an expected
per-cell particle count, using stateless draws (`pos_init_seed`) for
fractional counts and in-cell positions. It then calls
`ReallocateParticles(nparticles_thispack)` and fills `PGID`/`PLASTLEVEL`/
`IPX`/`IPY`/`IPZ`; `Mesh::FinalizeParticleDataStructures()` assigns tags via
`Particles::CreateParticleTags()` afterward. A new pgen not using the shared
initializer should follow the same pattern, explicitly setting
`PLASTMOVE = 0` for fresh active particles (negative values stay reserved
for frozen/deletion-marked particles).

## Particle Output and Exact Restarts

`file_type = pbin` (`src/outputs/bin_prtcl.cpp`, written under `pbin/` as
`.prtclbin`) writes particle positions, integer data (`PGID`/`PTAG`/
`PLASTMOVE`), and grid quantities sampled at particle positions (the
`variable` key selects which fields, falling back to a default set if unset).

Pair a fluid checkpoint (`file_type = rst`) with the particle checkpoint
(`file_type = prst`) from the same cycle. The [particle writer](../src/outputs/res_prtcl.cpp)
stores `.prtclrst` files under `prst/`. The [version-1 header](../src/outputs/checkpoint_metadata.hpp)
occupies 64 bytes. It contains six 64-bit integers followed by two doubles.

```text
magic=44, particle_count, version=1, cycle, global_block_count, topology_hash,
time, selected_next_dt
```

The payload contains six double-precision arrays in order, `PGID`, `PTAG`,
`PLASTMOVE`, `IPX`, `IPY` and `IPZ`. The first three encode integers as doubles.
Use a double-precision build with the same byte order. The [reader](../src/pgen/pgen.cpp)
checks the version, cycle, block count, topology hash, time and next timestep
against the fluid checkpoint. It reconstructs `PLASTLEVEL` from the current
owner. Legacy magic-42 particle files pair only with legacy fluid checkpoints.

```bash
./athena -r rst/Problem.00010.rst -p prst/Problem.00010.prtclrst -i athinput
```

Supply `-p` when particles are enabled. Keep the particle type, pusher,
random seeds, physical setup and mesh refinement policy fixed. Shared
checkpoints allow redistribution by block ID on the same mesh. Per-rank
checkpoints require the complete file set and compatible rank ownership.

## Verification

Equal-mass tracers should sample gas mass: the expected number in a cell is
`N_total × cell_mass / total_mass`. Classical tracers follow interpolated
velocity; MC samples the finite-volume mass flux; Itô-2 gives continuous
trajectories by matching the first two marginal moments of that flux-driven
random walk. Their fidelity is best judged from gas/tracer distributions,
alongside the numerical conservation and restart checks.

The [physical validation report](feature-validation/particles/README.md) connects
these comparisons to [Moseley, Teyssier & Abel (2026)](https://arxiv.org/html/2604.23041v1)
and [Genel et al. (2013)](https://arxiv.org/html/1305.2195v2), with equations,
complete inputs, measurement definitions and historical source provenance.
The pulse/turbulence figures below are newly reduced from the corrected
September uniform-grid snapshots; later AMR/restart tests are documented
separately in that report.

### Square-pulse advection

![Density pulse and tracer profiles after three periodic crossings](feature-validation/particles/figures/square_pulse.png)

A density-2 pulse in density-1 gas travels through a periodic box at unit
velocity. This AthenaK comparison uses `128×128×4` cells, kinematic PPMX/RK2
advection and 1,310,720 particles, examined after three crossings. The curves
show transverse-mean gas density and CIC-deposited tracer density normalized
to the same mean. The continuum pulse translates unchanged; the finite-volume
gas broadens. MC and Itô follow that evolved gas, while classical tracers
retain a sharper interface. RMS relative gas/tracer residuals are 4.98%
(classical), 1.21% (Itô-2) and 1.05% (MC).

This addresses the pulse diagnostic in Moseley's Figure 3 with different
geometry, reconstruction and evolution time. It tests fidelity to the
numerical gas as well as the distinction from exact advection.

### Compressible turbulence

![Normalized gas and tracer columns and tracer-to-gas ratios](feature-validation/particles/figures/turbulence_columns.png)

The `64³` isothermal box has 16 tracers per cell. Solenoidal forcing acts until
`t=0.05`, followed by decay to `t=0.2`, when RMS Mach is 3.381. This differs
from Moseley's initially Mach-15 decaying realization. The HLLE/PLM/RK2 gas
solution is identical across these three tracer runs and supplies the reference.
Top: z-projected densities normalized by their box means, with periodic
cell-centered CIC deposition for tracers. Bottom: normalized tracer/gas
column ratios. Classical tracers develop strong small-scale excesses and
deficits; the stochastic tracers follow the gas structures much more closely.

![Three-dimensional joint densities and density-ratio distributions](feature-validation/particles/figures/turbulence_statistics.png)

The joint histograms compare normalized **3-D cell densities**; the dashed
line is equality. The PDF uses `log10(tracer_density/gas_density)`, with
uniform cell-volume weighting and normalization over positive tracer-density
cells. Empty-cell fractions are 6.960% (classical), 0.0580% (Itô-2) and 4.404%
(MC). Full-range conditional standard deviations are 0.756, 0.144 and 0.175 dex.
MC's discrete horizontal bands reflect integer cell occupation. The corresponding
column-density scatter is much smaller: 0.1196, 0.0179 and 0.0166 dex. The
report distinguishes projection, CIC smoothing and finite-count effects.

![Mass-weighted gas environments sampled by tracers and density spectra](feature-validation/particles/figures/turbulence_mass_spectra.png)

Left: tracers sample the gas density of their containing cells. Their PDF
should follow the mass-weighted gas PDF, related to the volume-weighted PDF
by `p_M(s) = 10^s p_V(s)` for `s = log10(rho/mean_rho)`. This global agreement
can coexist with spatial sampling errors, as the classical maps demonstrate.
Middle/right: shell-mean power of `delta = rho/mean_rho − 1` and the tracer/gas
power ratio. Classical tracers show excess small-scale structure; MC adds
sampling noise and Itô/CIC suppresses power at the smallest scales. These
spectra use raw CIC deposition without window correction or noise subtraction.

### Additional coverage

The report includes the `128³`, 64-tracers-per-cell early Mach-0.315 spectrum,
the 45-case converging-flow resolution/seed study, and three figures for
mass-weighted AMR allocation, physical boundaries and restart continuation.
The AMR allocation satisfies its simultaneous statistical bound; repeated
refinement preserves tracer records and restart checks pass. Twelve oblique
SMR reload cases reconstruct a different `PLASTLEVEL` while preserving
positions, ownership and subsequent evolution; these differences are recorded.

All nine figures and their reduced numerical data are stored on this feature
branch. [Reproduction instructions](feature-validation/particles/README.md#reproduction-and-historical-source-provenance)
regenerate them without rerunning simulations.

## Common Gotchas

- Missing `<particles>` block: no particle object is constructed, so pgen
  particle initialization is silently skipped.
- `particle_type = mass_tracer` with `pusher = drift`: the constructor
  exits — `drift` is reserved for `particle_type = cosmic_ray`.
- Fluid restart without `-p` when particles are enabled: hard error by
  design (see "Particle Output and Exact Restarts").
- Mismatched `rst`/`prst` cadence: the fluid and particle states come from
  different cycles, so the restart is not exact.
- MHD with `integrator = rk4` uses `u1` for the RK accumulator. Use the
  saved stage-1 density for the tracer donor mass.
- `ito2_enforce_locality_dt = true`: off by default; per the paper, expect
  it to make little practical difference, and it only affects `ito_2`.
