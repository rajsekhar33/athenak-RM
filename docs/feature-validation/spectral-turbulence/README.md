# Structure functions and energy transfer in MHD turbulence

An energy spectrum loses information about the relative phases of modes.
A shell transfer measures how these modes interact. A structure function
measures how much the fluid velocity changes over a given separation.
The tests below use known wave fields to distinguish those measurements
and a driven periodic box to check them on the same turbulent state.

| Measurement | Algorithm and implementation | Independent check |
|---|---|---|
| Velocity increments | [FFT identity and source](../../structure_function_output.md#how-the-fft-counts-pairs) | [Direct cell pairs](../../../tst/test_suite/onthefly_sf_spectra/fft_cases.py#L98) |
| Shell transfer | [From MeshBlocks to a transfer matrix](../../energy_transfer_output.md#from-meshblocks-to-a-transfer-matrix) | [Physical-space products](../../../tst/test_suite/onthefly_sf_spectra/transfer_cases.py#L22) |
| Transfer sign and amplitude | [Interaction terms](../../../src/outputs/transfer.cpp#L280) | [Wave fields](../../../tst/test_suite/onthefly_sf_spectra/transfer_cases.py#L166) |

The [structure-function guide](../../structure_function_output.md) and
[transfer guide](../../energy_transfer_output.md) give input examples,
units and file formats. [Method references](../../references.md#structure-functions)
cover the estimators, transfer decomposition and FFT algorithms.

## Sampling and FFTs on the same wave

For a sinusoid $q=q_0+A\sin(\mathbf k\cdot\mathbf x)$, the periodic
second-order structure function at a fixed displacement is

$$
S_2(\boldsymbol\ell)=A^2[1-\cos(\mathbf k\cdot\boldsymbol\ell)] .
$$

This follows from the [covariance identity](../../structure_function_output.md#how-the-fft-counts-pairs).
We averaged the prediction over the lattice displacements in each of seven
radial bins up to $L/2$. On a $16^3$ grid the entropy wave has $A=0.2$ and
$\mathbf k=(2\pi/L)(1,0,0)$. The oblique sound wave has velocity amplitude
$0.2$ parallel to $\mathbf k=(2\pi/L)(1,1,1)$. Its longitudinal and
transverse moments multiply the prediction by $\mu^2$ and $1-\mu^2$,
where $\mu=\hat{\mathbf k}\cdot\hat{\boldsymbol\ell}$.

With open vertical boundaries we selected the sound-wave crests at
$\rho\ge1.1$ and $L/8<z<7L/8$. This leaves 1,152 cells. The mask changes
the phase average, so we summed all 315,888 eligible pairs directly,
wrapping separations only in $x$ and $y$.

![Exact structure functions, FFT results and sampled estimates above the sampling errors for three wave fields](matched-wave-sf.png)

Both outputs used unit weights and identical bins at initialization.
The initial sampling budgets were 16,384 draws per MeshBlock, 8,192 global
anchors and 4,096 global samples. Quadrupling each budget reduced the
largest absolute relative error in the density moment from 2.44% to 0.48%.
The maximum error across both velocity moments fell
from 1.67% to 0.55% in the periodic box and from 2.00% to 1.11% for the
selected crests. The larger sample agreed with the FFT within 1.83
jackknife standard errors across all 35 bin measurements (16 replicates).
The FFT recovered the exact pair counts in every bin. Its largest relative
error was $1.28\times10^{-14}$ for the periodic waves and
$2.01\times10^{-13}$ for the selected crests.

## Velocity increments in a sparse phase

Consider a gas moving at uniform velocity through a density fluctuation.
Its velocity increment must vanish. Its momentum-density increment can be
large. This distinction determines how to weight pairs when measuring the
velocity dispersion of dense gas.

The [pair tests](../../../tst/test_suite/onthefly_sf_spectra/fft_cases.py)
start with an entropy wave on an $8^3$ unit cube,
$\rho=1+0.2\sin(2\pi x)$, $P=0.6$ and $u_x=0.1$.
Density-pair weighting gives zero velocity structure function to roundoff.
Field weighting gives $0.01(\Delta\rho)^2$ for the squared vector increment.
The scalar calculation counts all 130,816 distinct pairs when the radius
covers the box. The tests also check a cropped oblique sound wave, an open
vertical boundary, scalar cross-correlations and selections with fewer
than two cells.

For the driven-box comparison, we selected the densest 0.2% of cells at
$t=0.04$. For every accepted pair we evaluated

$$
S_{2,\parallel}(r)=
\frac{\sum_{i<j}\rho_i\rho_j
[(\mathbf u_j-\mathbf u_i)\cdot\hat{\mathbf r}_{ij}]^2}
{\sum_{i<j}\rho_i\rho_j}.
$$

The transverse moment uses the squared vector increment minus its
longitudinal part. It includes both transverse components. We compared
direct pair enumeration with the FFT correlation identity of
[Marcotte (1996)](../../references.md#structure-functions) applied to the
weighted increment tensor.

![Velocity structure functions from direct pairs and FFT beside the number of pairs per separation bin](sparse_velocity_sf.png)

The selection retained 525 of 262,144 cells. There were 68,674 pairs
within $L/2$, occupying 10 of 24 linear bins. The last occupied bin has
only 35 pairs, so the upturn in its longitudinal moment is sensitive to
a small number of cells. The figure omits empty bins. Both methods counted
exactly the same pairs in every bin. The largest relative difference in
either density-weighted moment was $1.20\times10^{-14}$.

## Reversing a transfer at fixed power

The [wave tests](../../../tst/test_suite/onthefly_sf_spectra/transfer_cases.py)
isolate individual terms in the
[Grete et al. (2017, 2021) decomposition](../../references.md#energy-transfer).
In a unit cube at unit density, take $k=2\pi$, $\mathbf B=0$ and

$$
\mathbf u=(A\cos ky,\ 0,\ C\cos kx \ \pm D\sin[k(x+y)]) ,
\qquad (A,C,D)=(0.2,0.3,0.5).
$$

Changing the sign of the diagonal mode leaves the power spectrum unchanged.
Advection by $u_x$ transfers kinetic energy between the axial and diagonal
modes. Projecting $-u_x\partial_x u_z$ onto the receiving mode gives
$T^a_{UU}(1,2)=\pm ACDg/4$. The factor $1/4$ comes from averaging
$\cos^2(ky)\sin^2(kx)$. On the $8^3$ grid, the derivative amplitude $g$
is $8\sin(2\pi/8)$ for centered differences and $2\pi$ for Fourier
differentiation. Two shells per octave separate the modes.

A second field isolates magnetic tension. With $u_x=0.4\cos kz$,
$B_x=0.15\sin kz$ and $B_z=0.7$, the guide field accelerates the flow.
The kinetic gain is $T^T_{BU}(1,1)=0.4(0.15)(0.7)g/2$. Magnetic energy
decreases by the same amount. All other channels should vanish.

![Measured transfers and analytic predictions for the wave tests, with the driven-box magnetic transfer matrix](energy_transfer.png)

**Left.** The kinetic transfer reverses from $+0.047124$ to $-0.047124$
with Fourier differentiation. Tension converts magnetic to kinetic energy
at a rate of $0.131947$ per unit volume. The analytic markers use each
method's derivative amplitude. The four plotted rates agree with their
predictions to within $5.6\times10^{-17}$ in code units.

**Right.** The Fourier measurement for the driven box shows shells 0–12
of 26, with four shells per octave. Red denotes a gain by the receiving
shell. The largest magnetic redistribution is from $Q=1$ to $K=8$
at $5.58\times10^{-4}$ in code energy density per unit time. The blue
entry at the transposed position is the corresponding loss. The early
snapshot identifies a specific exchange. Establishing a persistent cascade
would require time averaging.

## Driven-box checks

The $64^3$ periodic cube uses $16^3$ MeshBlocks, RK2, PLM, LLF, $\gamma=5/3$
and a zero-net-flux seed $B_z=B_0\sin(2\pi x)$ with $2P_0/B_0^2=3$.
The driving band spans modes 1–2 with
`sol_fraction = 0.6`, `dedt = 0.02` and seed 271828. At cycle 12 the
stored fluid, magnetic and forcing arrays agreed exactly with the run
without these diagnostics.

In the continuum, advection and compression together redistribute each
reservoir's energy without changing its total. For each matrix
$T=T^a+T^c$, the fractional imbalance
$|\sum_{Q,K}T(Q,K)|/\sum_{Q,K}|T(Q,K)|$ should vanish.

| Derivative | Kinetic imbalance | Magnetic imbalance |
|---|---:|---:|
| Centered difference | 1.044% | 10.004% |
| Fourier | 0.01532% | 0.0000773% |

The centered derivative has a substantial magnetic imbalance in this
snapshot. A discrete derivative need not obey the product rule, and the
grid products can alias. The Fourier result is preferable for measuring
weak redistribution here. Check the imbalance for each flow and resolution.
The tension and pressure exchanges obey a separate integration-by-parts
identity. The maximum absolute difference between opposite signed
exchanges was $3.5\times10^{-18}$. Summing the Fourier matrix over donors
recovered the net output within $1.4\times10^{-17}$.

## Independent numerical checks

- **Derivative choice.** Evaluating the same $64^3$ checkpoint with the
  default and explicit `derivative = fourier` gave identical rates on the
  CPU. The largest absolute difference across all 5,408 entries on the GPU
  was $1.09\times10^{-19}$ or less. Supplying `centered2` in the
  [restart input](../../energy_transfer_output.md#choosing-an-output)
  reproduced the centered matrix within $3.5\times10^{-18}$.
- **Driven MHD and restart.** On an $8^3$ mesh of lengths $(1,1,0.75)$,
  the reference calculation reconstructed the fields at cycles 0, 2 and
  4 from checkpoints, with a restart at cycle 2. It used full complex
  Fourier shell filters and evaluated all eight channels in physical
  space with centered stencils or a
  [trigonometric differentiation matrix](../../references.md#energy-transfer).
  Across single CPU, four CPU ranks, single GPU and two GPU ranks, the
  largest absolute entry error was $1.04\times10^{-17}$.
- **Odd dimensions.** On a $15\times7\times9$ grid, both derivatives
  agreed with the physical-space reference within $1.22\times10^{-17}$
  on one CPU rank and two GPU ranks. This exercises a real transform
  whose highest stored frequency has a distinct conjugate.
- **Distributed transforms.** Thirty direct Fourier and inverse checks
  on one, four and five CPU ranks covered odd and even lengths, padding,
  uneven partitions and idle ranks. The largest pointwise round-trip
  error was $4.44\times10^{-15}$ in the test fields.

The MPI comparisons used ranks on a single node. The quoted errors are
double-precision measurements for these inputs.
