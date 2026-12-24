# Energy transfer in periodic MHD turbulence

A power spectrum measures the energy at each scale. The transfer matrix
measures the rate at which each scale gains or loses energy through a given
interaction. Two velocity fields can have identical power spectra and opposite
transfer rates if the phases of their modes differ.

`file_type = transfer` evaluates the [compressible MHD shell transfers of
Grete et al.](references.md#energy-transfer) on a uniform three-dimensional
Cartesian mesh with periodic boundaries in all directions. It uses the full
volume of a Newtonian single-fluid MHD simulation.

[Reading a matrix](#reading-a-matrix) · [Equations](#definitions-and-numerical-checks)
· [Source walkthrough](#from-meshblocks-to-a-transfer-matrix)
· [References](references.md#energy-transfer)

## Choosing an output

This example saves a complete matrix every 100 cycles. For a lower-cost time
series of the gain in each receiving shell, set `full_matrix = false`.

```ini
<output8>
file_type         = transfer
id                = mhd
derivative        = fourier
shells_per_octave = 4
full_matrix       = true
dcycle            = 100
```

| Setting | Default | Meaning |
|---|---|---|
| `full_matrix` | `false` | Sum all donors before projection. Set to `true` to identify the scales supplying the energy. |
| `shells_per_octave` | `4` | Positive integer giving the number of logarithmic bands per factor of two in wavenumber. |
| `derivative` | `fourier` | Spectral differentiation. Choose `centered2` for a second-order periodic centered difference. |
| `transport` | `device` | Direct MPI buffers. Choose `host` for host staging when GPU-aware MPI is unavailable. |
| `mode` | `compressible_mhd` | Kinetic and magnetic energy in a compressible fluid. |
| `geometry` | `spherical` | Shells in the magnitude of the three-dimensional wavevector. |

Choose a unique `id` without a slash. Use `dt` instead of `dcycle` for uniform
intervals in simulation time. Each output measures the instantaneous state.
For a time average, weight snapshots by the physical time they represent.

A restart uses the `derivative` saved in each output block. A block that
lacks the key takes the current default. To continue a centered-difference
series from such a checkpoint, include the following block in the input
file passed with `-i` alongside `-r`. Use the original output block number.

```ini
<output8>
derivative = centered2
```

The [restart reader](../src/main.cpp#L283) loads the checkpoint first and
then the input file. A [command-line override](../src/parameter_input.cpp#L370)
requires the key to exist in one of them. Check the `derivative` header
before combining files across restarts.

A net measurement uses one pass over the donor field. A full matrix repeats
that pass for each occupied donor shell. The transforms and MPI transposes
dominate the cost. Start with net output and use a less frequent full matrix
when the donor scale matters. The workspace holds one donor at a time.

## Reading a matrix

Each row in `transfer_<id>/<basename>.NNNNN.transfer` gives a donor shell
$Q$, a receiving shell $K$, their edges and eight signed rates. **Positive
means that the receiver gains energy.** The first letter identifies the donor
reservoir and the second the receiver. For example, `UBT` at $(Q,K)$ measures
the rate at which kinetic energy in shell $Q$ feeds magnetic energy in shell
$K$ through tension.

| Columns | Physical process |
|---|---|
| `UUa`, `UUc` | Advection and compression contributions to kinetic redistribution |
| `BBa`, `BBc` | Advection and compression contributions to magnetic redistribution |
| `UBT`, `BUT` | Magnetic tension, kinetic to magnetic and magnetic to kinetic |
| `UBP`, `BUP` | Magnetic pressure, kinetic to magnetic and magnetic to kinetic |

Rates are shell sums in code energy per unit volume per unit time. Multiply
by the box volume for total power. The table uses $k_d=m_d/L_d$ in cycles
per unit length. A wavelength is $1/|\mathbf{k}|$. Shell 0 contains the mean.
Shell 1 covers $(0,k_0]$ with $k_0=1/\max_d L_d$. Each upper edge thereafter
is the preceding edge multiplied by $2^{1/s}$, where $s$ is
`shells_per_octave`. The last shell includes the grid's Fourier corner.
Empty shells have zero rates.

The [reader](../vis/python/sf_spectra_read.py) returns one array per channel
with the donor index first. A net file has a single donor row labelled
`Q = -1`. Its values equal the sums over the full matrix's donor axis up to
roundoff. This example uses a full matrix and the repository root as the
working directory.

```python
import sys
sys.path.insert(0, "vis/python")
from sf_spectra_read import read_transfer

meta, t = read_transfer("transfer_mhd/run.00000.transfer")
kinetic = t["UUa"] + t["UUc"]
magnetic_gain = (t["UBT"] + t["UBP"]).sum(axis=0)
if meta["full_matrix"] == "1":
    j = 1
    k_cut = t["k_hi"][j]
    downscale = kinetic[:j+1, j+1:].sum()
```

`magnetic_gain[K]` measures conversion from all kinetic scales into magnetic
shell $K$. `downscale` is the signed kinetic transfer from donors at or below
`k_cut` to receivers above it. Sum one side of the cut. Adding the reverse
entries would cancel the forward contribution in an antisymmetric matrix.

## Definitions and numerical checks

Following [Kida & Orszag (1990)](https://doi.org/10.1007/BF01065580),
form $\mathbf w=\sqrt{\rho}\,\mathbf u$ before applying any shell filter.
Density and velocity fluctuations can occupy different bands. Filtering
$\mathbf w$ gives a nonnegative spectrum that sums to the volume mean
kinetic energy density.

Use the cell-centered field to form $\mathbf v_A=\mathbf B/\sqrt{\rho}$ in
units with $\mu_0=1$. The kinetic and magnetic energy densities are
$|\mathbf w|^2/2$ and $|\mathbf B|^2/2$.
A subscript selects Fourier modes in a shell. Unsubscripted fields include
all modes and the mean. Angle brackets denote a volume average.

The equations follow [Grete et al. (2017)](https://arxiv.org/abs/1706.06339)
and [Grete et al. (2021), Section 2.2](https://arxiv.org/pdf/2009.03342#page=3).
The output separates the advection and compression terms and reports their
volume means. For $\mathbf X=\mathbf w$ or $\mathbf B$, these terms are

$$
T^a_{XX}(Q,K)=-\langle\mathbf X_K\cdot(\mathbf u\cdot D)\mathbf X_Q\rangle,
\qquad
T^c_{XX}(Q,K)=-\tfrac12\langle(\mathbf X_K\cdot\mathbf X_Q)D\cdot\mathbf u\rangle .
$$

The tension and magnetic-pressure terms are

$$
\begin{aligned}
T^T_{UB} &= \langle B_{K,i}\,D_j(v_{A,j}w_{Q,i})\rangle, &
T^T_{BU} &= \langle\mathbf w_K\cdot(\mathbf v_A\cdot D)\mathbf B_Q\rangle,\\
T^P_{UB} &= -\tfrac12\langle(\mathbf B_K\cdot\mathbf B)\,D\cdot
(\mathbf w_Q/\sqrt{\rho})\rangle, &
T^P_{BU} &= -\tfrac12\langle(\mathbf w_K/\sqrt{\rho})\cdot
D(\mathbf B\cdot\mathbf B_Q)\rangle .
\end{aligned}
$$

Repeated component indices are summed. The tension and pressure exchanges
each obey $T_{UB}(Q,K)=-T_{BU}(K,Q)$ by periodic integration by parts.
Check those identities separately. For redistribution, test the sum
$T=T^a+T^c$. In the continuum $T(Q,K)=-T(K,Q)$, so the total over both
indices vanishes.

`centered2` applies the symbol $i\sin(2\pi k_d\Delta x_d)/\Delta x_d$.
`fourier` uses $2\pi i k_d$. Both set the derivative of an even grid's
Nyquist mode to zero. Products are evaluated on the original mesh without
dealiasing. Centered differences also incur a discrete product-rule error.
For each reservoir, compare $|\sum_{Q,K}T|$ with $\sum_{Q,K}|T|$ and inspect
the pairwise residual $T+T^\mathsf{T}$ before interpreting a weak cascade.
Fourier differentiation can reduce the residual for smooth, resolved fields.
Near the grid limit, check sensitivity to resolution and the derivative.

The eight channels omit gas-pressure work, forcing, gravity, explicit
dissipation and numerical dissipation. A comparison with the time derivative
of the energy must account for those contributions separately.

## From MeshBlocks to a transfer matrix

1. **Select the volume.** [`Outputs::Outputs`](../src/outputs/outputs.cpp#L508)
   constructs a [`TransferOutput`](../src/outputs/outputs.hpp#L596).
   Its [constructor](../src/outputs/transfer.cpp#L363) checks the grid,
   fluid model and boundaries and sets the shell edges. The
   [output driver](../src/driver/driver.cpp#L49) calls `LoadOutputData`
   at the requested time or cycle.
2. **Transform the fields.** [`Work::Load`](../src/outputs/transfer.cpp#L203)
   reads density and velocity from `w0` and cell-centered field from `bcc0`
   on active cells. It checks the input, computes $D\cdot\mathbf u$ and
   stores the three Fourier components each of $\mathbf w$ and $\mathbf B$.
   [`PencilFFT::Forward`](../src/fft/pencil_fft.cpp#L572) redistributes
   MeshBlock data into complete lines along each axis. MPI transposes
   connect the [one-dimensional FFTs](../src/fft/local_fft.hpp#L215).
3. **Isolate the donor.** [`Work::Shells`](../src/outputs/transfer.cpp#L149)
   maps every mode to a shell using the physical box lengths.
   [`Work::Select`](../src/outputs/transfer.cpp#L244) retains modes in
   $Q$, applies the requested [derivative symbol](../src/outputs/transfer.cpp#L61)
   when needed and calls [`Inverse`](../src/fft/pencil_fft.cpp#L634) to
   recover the filtered field on the original MeshBlocks.
4. **Evaluate the interaction.** [`Work::Donor`](../src/outputs/transfer.cpp#L280)
   forms the products in the equations above. For instance, `UBT` uses
   $v_{A,j}w_{Q,i}$ and differentiates the product. The Alfvén velocity
   contains every mode. The derivative acts on both factors through the
   product, which matters when density varies.
5. **Measure the gain.** [`Work::Bin`](../src/outputs/transfer.cpp#L257)
   projects the transformed interaction onto all receiving shells in
   one pass. [`LoadOutputData`](../src/outputs/transfer.cpp#L443) sums
   the rates across MPI ranks. Rank zero
   [writes the table](../src/outputs/transfer.cpp#L472).
   [`read_transfer`](../vis/python/sf_spectra_read.py#L190) checks the
   header, shell edges and row ordering before returning the arrays.

For example, let $\mathbf R_Q$ be the tension contribution
$R_{Q,i}=\sum_j D_j(v_{A,j}w_{Q,i})$. With $N$ active cells in the
global mesh and an unnormalized forward transform, Parseval's identity gives

$$
T^T_{UB}(Q,K)=\frac{1}{N^2}
\sum_{\mathbf k\in K\ \mathrm{stored}} m_x\,
\operatorname{Re}\!\left[
\widehat{\mathbf B}(\mathbf k)^*\cdot\widehat{\mathbf R}_Q(\mathbf k)
\right].
$$

The [real-to-complex layout](../src/fft/pencil_fft.hpp#L88) retains the
nonnegative $x$ frequencies. The multiplicity $m_x$ is one on the zero
plane and the Nyquist plane for even $N_x$, and two elsewhere. This
accounts for the omitted conjugate modes exactly once. In net mode the
donor filter retains the whole field. Each interaction is linear in that
donor at fixed mediating fields, so one pass gives the sum over $Q$.

For a comparison with [Beattie et al. (2025), Fig. 2c–d and Section 8](https://arxiv.org/html/2504.07136v1#S8),
plot `UUa + UUc` and `BBa + BBc` separately. With donor $Q$ on the horizontal
axis and receiver $K$ on the vertical axis, plot the transpose of each
array returned by the reader. Compare physical shell edges between studies,
since the mean and the lowest modes can be grouped differently.
