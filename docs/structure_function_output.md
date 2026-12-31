# Structure-function output

[Method and software references](references.md#structure-functions)

`file_type = sf` measures field increments and two-point correlations during a
simulation on a uniform Cartesian mesh. Both methods work with periodic and
nonperiodic boundaries.

| Method | Measurements | Pairs |
|---|---|---|
| `sample` (default) | Integer orders through `max_order`, local magnetic-field alignment, optional histograms | Random draws with probability corrections and replicate estimates |
| [`fft`](#all-pairs-fft) | Second-order scalar and longitudinal/transverse increments, first-order auto- and cross-correlations | All eligible pairs in each separation bin |

## Basic configuration

This example samples longitudinal and transverse velocity increments through third order.

```ini
<output5>
file_type      = sf
id             = velocity
mode           = long_trans
variables      = hydro_w_vx, hydro_w_vy, hydro_w_vz
weights        = ones
max_order      = 3
nbin           = 64
logscale       = true
r_min          = 0.0
r_max          = 0.0
ndraw_block    = 4096
nanchor_global = 1048576
nsample_global = 65536
nreplicate     = 4
seed           = 0
dt             = 0.1
```

Use the corresponding `mhd_w_vx`, `mhd_w_vy`, `mhd_w_vz` variables for MHD. Each
output block needs a unique `id`. Files appear in `sf_<id>/`. Without an explicit
`id`, the directory uses the output block name. `dcycle` can replace `dt` to set
an output interval in cycles.

## All-pairs FFT

This example measures the velocity structure function of dense gas in a periodic
MHD cube of side one. The first weight gives every accepted pair equal importance.
The second gives more weight to pairs in which both cells are dense.

```ini
<output7>
file_type        = sf
id               = dense_velocity
method           = fft
mode             = long_trans
orders           = 2
variables        = mhd_w_vx,mhd_w_vy,mhd_w_vz
weights          = ones,mhd_w_d
weight_mode      = pair
select1_variable = mhd_w_d
select1_min      = 1.02
nbin             = 24
logscale         = false
r_max            = 0.5
dcycle           = 20
```

Choose the threshold in code units. Both endpoints must pass the selection.
For `scalar` and `long_trans`, `orders = 2` is the default and only supported
FFT order. For `correlation` use `orders = 1` or omit `orders`. Leave out
`max_order`, `sparse`, sampling budgets, replicate settings and histogram
options. Field-aligned statistics and histograms use `method = sample`.

### Choosing a weight

For a scalar or a projected velocity difference, `weight_mode = pair` gives

$$
S_2(r)=\frac{\sum_{i<j} w_i w_j \lvert q_j-q_i\rvert^2}
             {\sum_{i<j} w_i w_j}.
$$

The sums cover the eligible pairs in the separation bin. Uniform velocity gives
zero even if the two cells have very different densities. The default
`weight_mode = field` measures increments of the product $wq$. With density
weights this is the momentum density for a velocity component. Both choices
give the same structure function for `weights = ones`.

### How the FFT counts pairs

For a fully populated periodic grid with uniform weights, the scalar
second moment at displacement $\boldsymbol\ell$ is twice the difference
between the zero-lag covariance and the covariance at that displacement
([Metha & Berger, equations 40–41](https://arxiv.org/pdf/2407.14068#page=26)).
With a mask, the cells contributing to the mean square change with the
displacement. The FFT must measure their overlap as well.

Let $M_i$ be one for an eligible cell and zero elsewhere. For pair
weighting set $a_i=M_i w_i$ and $f_i=q_i$. For field weighting set
$a_i=M_i$ and $f_i=w_i q_i$. Define a lagged sum
$R(A,B;\boldsymbol\ell)=\sum_i A_i B_{i+\boldsymbol\ell}$. Expanding
the squared difference gives the directed numerator and denominator

$$
\begin{aligned}
N_{\ell} &= R(af^2,a;\boldsymbol\ell)+R(a,af^2;\boldsymbol\ell)
            -2R(af,af;\boldsymbol\ell),\\
D_{\ell} &= R(a,a;\boldsymbol\ell).
\end{aligned}
$$

Sum $N_{\ell}$ and $D_{\ell}$ separately over each radial bin, then
divide the stored numerator by its denominator. Each unordered pair
occurs twice in the directed sums, so both stored sums carry the same
factor of one half. Averaging ratios from individual displacements would give
too much weight to directions containing few pairs.

The implementation uses [Marcotte’s FFT variogram method](references.md#structure-functions)
and extends it to endpoint weights and vector increments.

1. [`SFOutput::LoadOutputData`](../src/outputs/structure_function.cpp#L1528)
   computes requested fields and applies the selections.
   [`MeasureFFT`](../src/outputs/structure_function.cpp#L1586) constructs
   the transform domain. Each weight has its own positive support.
2. [`SFTransform`](../src/outputs/structure_function.cpp#L684) builds the
   masked fields on active cells. It subtracts a common mean from each
   increment field to reduce cancellation. This leaves differences
   unchanged. Raw correlations retain the mean.
3. [`PencilFFT::Forward`](../src/fft/pencil_fft.cpp#L572) transforms
   these fields across MeshBlocks and ranks. Multiplying one transform
   by the complex conjugate of another and applying
   [`InversePencils`](../src/fft/pencil_fft.cpp#L611) gives their lagged
   sums. Only the symmetric part is needed. The mask autocorrelation
   $R(M,M;\boldsymbol\ell)$ supplies the unweighted pair count even when
   the moment uses density weights.
4. [`SFFourierBins::Add`](../src/outputs/structure_function.cpp#L732)
   skips zero lag and empty overlap. For velocity, the six independent
   components of the symmetric increment tensor give the longitudinal
   projection $\hat\ell_i\hat\ell_j N_{ij}$ and its transverse complement
   $\mathrm{tr}(N)-\hat\ell_i\hat\ell_j N_{ij}$. Projection precedes radial
   binning because the direction changes within a bin.
5. [`ReduceAccumulators`](../src/outputs/structure_function.cpp#L2249)
   sums the bins across MPI ranks. [`WriteOutputFile`](../src/outputs/structure_function.cpp#L2309)
   stores the sums and edges. The [`read_sf` function](../vis/python/sf_spectra_read.py#L82)
   returns those arrays. With fewer than two supported cells all sums
   vanish and the normalized moments are undefined.

### Boundaries and cost

On a nonperiodic axis, the FFT pads a selected span of $n>1$ cells to $2n$
with zero support outside the span. A displacement of $m$ cells along this
axis has $n-|m|$ pairs per fully populated line for $0<|m|<n$. No reflected
cells, ghost cells or wraparound pairs enter the sums. For example, a box
periodic in $x,y$ with outflow in $z$ uses horizontal minimum-image distances
and the actual vertical separation. A crop on a periodic axis retains the
original period.

[`SFMinImage`](../src/outputs/structure_function.hpp#L72) keeps the original
sign of a separation exactly equal to half a period.
A longitudinal projection can distinguish the signs of a half-box lag on an
even periodic grid when another displacement component is nonzero. If such
pairs fit in the requested bins, the transform pads the affected axes to
preserve the distinction. For a periodic cube of side $L$, choosing $r_{\max}=L/2$
avoids this extra padding. The default half-diagonal can increase the transform
volume eightfold.

Each transform costs approximately $N\log N$ for $N$ cells on the padded
grid, even for a small filling fraction. Each weight requires a separate
measurement. A single float64 field on a $1024^3$ transform occupies 8 GiB
across all ranks. Budget separately for spectra, masks, FFT work arrays and
communication buffers. Inspect `fft_shape` in the header of a small run before
scaling up.

`transport = device` (default) requires GPU-aware MPI for GPU runs across
ranks. `transport = host` stages communications on the host. `timing = true`
reports the maximum FFT time over ranks. The header's `time_fft` measures
time on the writing rank.

## Quantities and normalization

For a scalar field, the order-p structure function is

$$
S_p(r)=\left\langle |q(\mathbf{x}+\boldsymbol{\ell})-q(\mathbf{x})|^p\right\rangle,
\qquad r=|\boldsymbol{\ell}|.
$$

Pairs contain distinct cell centres within the selected region. Both cells need
positive weight. In each separation bin, `C` counts unordered valid pairs.
Let $\Delta f=f_j-f_i$. The numerator `T` and auxiliary sum `W` have the
following meanings.

| Measurement | Contribution to `T` | Contribution to `W` | Result |
|---|---|---|---|
| Sampled increments or FFT `field` | $\lvert\Delta(wq)\rvert^p$ | $w_i+w_j$ | `T/C` |
| FFT `pair` increments | $w_iw_j\lvert\Delta q\rvert^2$ | $w_iw_j$ | `T/W` |
| Correlations | Symmetrized product given below | $2w_iw_j$ | `T/W` |

Only FFT increments take `weight_mode` as an input. Correlations always use
products of the endpoint weights. Mask bins whose denominator vanishes. With
unit weights, `W = C` for pair-weighted increments and `W = 2*C` for the other
two rows.

Separations use integer cell offsets multiplied by the grid spacing. Periodic
axes use the minimum-image separation. Nonperiodic axes use the actual offset.
This gives the same bin assignment across MeshBlock and MPI decompositions.
Bins satisfy `edges[b] <= r < edges[b+1]`. Logarithmic bins span `r_min` to
`r_max`. Linear bins span zero to `r_max`. Nonpositive `r_min` selects the smallest
active grid spacing, and nonpositive `r_max` selects half the box diagonal. The
outer edge is enlarged by a relative `1e-9`. The first logarithmic edge is reduced
by the same fraction so endpoint pairs are included. The saved edge arrays give
the precise boundaries.

## Measurement modes

### Scalar moments

`mode = scalar` measures each listed variable separately. `nq` equals the number
of variables. For sampling, `max_order` sets the highest integer moment.

### Longitudinal and transverse velocity

`mode = long_trans` takes three vector components in x1, x2, x3 order.
Use $\Delta\mathbf u$ for FFT pair weighting and $\Delta(w\mathbf u)$ for
field weighting. Calling this vector $\mathbf d$ and the separation direction
$\hat{\boldsymbol\ell}$, the two channels measure

- longitudinal magnitude $\lvert\mathbf d\cdot\hat{\boldsymbol\ell}\rvert$ in channel 0,
- transverse magnitude $\sqrt{\lvert\mathbf d\rvert^2-(\mathbf d\cdot\hat{\boldsymbol\ell})^2}$ in channel 1.

The transverse second moment sums both transverse components in three
dimensions. Adding the two second moments gives the full vector structure function.

### Magnetic-field-aligned moments

The sampled `aniso_mhd` mode takes velocity x1, x2, x3 followed by magnetic field x1, x2, x3.

```ini
mode      = aniso_mhd
variables = mhd_w_vx, mhd_w_vy, mhd_w_vz, mhd_bcc1, mhd_bcc2, mhd_bcc3
```

The local magnetic direction `bhat` is the unit vector along the unweighted pair
mean `(B1 + B2)/2`. Pairs with a mean-field magnitude below `1e-30` in code units
are skipped. The four increment channels are `|dv|`, `|dv_perp|`, `|dB|` and
`|dB_perp|`. Perpendicular components are projected relative to `bhat`, and
increments use the requested weights.

Each channel concatenates three separation families along its bin axis.

| Family | Separation and selection |
|---|---|
| Total | `\|l\|`, using all valid pairs. |
| Parallel | `abs(l . bhat)`, with `abs(l . bhat)/\|l\| > cos(theta_prll_max)`. |
| Perpendicular | `sqrt(\|l\|^2 - (l . bhat)^2)`, with `abs(l . bhat)/\|l\| <= cos(theta_perp_min)`. |

Defaults are `nbin_prll = 50`, `nbin_perp = 50`,
`nbin = max(nbin_prll, nbin_perp)`, `theta_prll_max = pi/18` and
`theta_perp_min = pi/2 - pi/18`. Angles are in radians. All three families use the
same radial bounds and spacing rule. Their individual edge arrays and bin counts
are stored in the header and payload.

### Two-point correlations

`mode = correlation` takes one variable for an autocorrelation or two variables
for a cross-correlation. It measures raw correlations of the supplied fields.
Each unordered pair contributes both orientations to the following sums.

```text
T[w,0,p-1,b] += w1*w2 * ((A1*B2)**p + (B1*A2)**p)
W[w,b]       += 2*w1*w2
C[w,b]       += 1
```

The normalized correlation is `T/W`. For `p = 1` this gives the two-point function.
Weights enter through `w1*w2`, and field means are retained. The header's
`products` entry identifies A and B. This mode has one output channel.

## Fields and cell selection

Variables and weights must each name one output component, such as `hydro_w_d`
or `mhd_bcc1`. There can be at most eight distinct loaded fields, eight variables
and eight weights. A passive-scalar selection such as `hydro_w_s` is valid only
when it expands to one component. Variable groups such as `hydro_w` are rejected.

For Newtonian, single-fluid ideal-gas hydro or MHD, two computed variables are
also available for measurement and selection.

- `pressure = (gamma - 1)*eint`
- `temperature = (gamma - 1)*eint/rho`

Both use code units. `temperature` represents pressure divided by density.
These computed fields cannot be used as weights.

Spatial bounds `x1_min`, `x1_max`, and the corresponding x2/x3 keys restrict the
region by cell-centre position. Both methods support up to two additional field
conditions. These settings select a temperature interval.

```ini
select1_variable = temperature
select1_min      = 0.1
select1_max      = 1.0
```

The numeric bounds are in code units and should match the intended physical
phase. A second condition uses `select2_variable`, `select2_min` and
`select2_max`, together with the first condition. Every condition must hold.
Bounds are inclusive. Omitted limits are negative or positive infinity. To
express a strict lower bound, use the next representable value above that bound
in the simulation's precision.

Selection is evaluated at every output. Selected cells retain their requested
weight, while other cells receive zero weight. Thus `weights = ones` measures
increments within the selected phase. With a selection, the total number of
variable and weight entries must be at most eight. The header records the
conditions and the global number of selected cells.

## Sampling, uncertainty and cost

The sampled estimator separates pairs into those within one MeshBlock (E1)
and those across MeshBlocks (E2). E1 samples local lags and anchors. E2 pairs local anchors
with a globally shared sample of cells. Inverse sampling probabilities weight
the contributions to `T`, `W` and `C`. These raw sums estimate the full pair
population. Their ratios have finite-sample uncertainty.

| Parameter | Default | Meaning |
|---|---:|---|
| `ndraw_block` | 4096 | E1 draws per MeshBlock, shared across replicates. |
| `nanchor_global` | 1048576 | Global E2 anchor budget, shared across replicates. |
| `nsample_global` | 65536 | Global E2 sample budget, shared across replicates. |
| `nreplicate` | 4 | Independent sampling replicates. |
| `sparse` | false | Concentrate sampling on cells with positive weight. |

`ndraw_block` must be at least `nreplicate`. Each global E2 budget must be at
least `nreplicate` times the number of ranks containing region cells. With
`sparse = true`, this minimum uses ranks containing positive-weight cells.
To fit the sample into one MPI collective, choose
`nsample_global*(4 + nfield) <= 2^31 - 1`.

Use `sparse = true` when a weight or selection occupies a small fraction of
the region. It changes the sampling proposals while retaining their probability
corrections. An empty weight support writes zero sums. A spatial region
containing no cells is rejected. Rare selections sampled without this option can
have poorly determined moments and unreliable replicate error estimates.

E1 work scales approximately as `local_MeshBlocks*ndraw_block`. E2 work per rank
scales approximately as
`nanchor_global*nsample_global/(nranks*nreplicate)`. Every rank receives the E2
sample. Its records occupy `8*nsample_global*(5 + nfield)` bytes per copy,
including coordinates, sampling factors, fields and MeshBlock identifiers. Allow
additional memory for host/device copies, local anchors and accumulators. Start
with a short timing run, inspect replicate uncertainty and increase budgets
where needed. Higher-order moments generally require more samples.

Draws are determined by the seed, output number, layout and replicate indices.
Counter-based sampling uses David Stafford’s Mix13 finalizer from Sebastiano Vigna’s
SplitMix64. [Steele, Lea & Flood (2014)](https://doi.org/10.1145/2660193.2660195)
describe the SplitMix family.
The diagnostic leaves the simulation’s random-number state unchanged.
Restarted outputs continue their file numbering.
`timing = true` reports sampling times. `kernel = auto` chooses a shared-memory
pair accumulator where it fits. `global` uses global atomics, and `team` requires
the shared-memory accumulator to fit. Reduction ordering can change last-bit sums.

## Increment histograms

With `method = sample`, `histogram = true` adds increment distributions for
`scalar` and `long_trans`.
Scalar histograms use the absolute increment. Longitudinal histograms retain its
sign, and transverse histograms use its magnitude.

The default magnitude-edge template has 96 logarithmic intervals from `1e-4`
to `1e2`. The signed longitudinal template mirrors positive logarithmic edges
about zero and includes a central interval. Configure it with `hist_nbin`
(an even integer of at least two), `hist_min` and `hist_max`.

With `hist_scale = sigma`, edges are multiplied by the weighted standard
deviation of the underlying field, recomputed over valid cells at each output.
For a vector, the scale is `sqrt((sigma_x^2 + sigma_y^2 + sigma_z^2)/3)`. The
variance uses a centered two-pass reduction. A constant field, empty support or
nonfinite scale uses a scale of one. `hist_scale = absolute` uses the template
in the field's units. Exact edges and scales are saved in the file.

Histograms contain importance-weighted counts, including underflow and overflow.
Their sum over increment bins equals `C` for each separation bin. Divide by `C`
and the finite increment-bin width to obtain a probability density. Underflow
and overflow remain probability masses. The payload can include padding columns,
as identified by `hist_nedge` and `hist_ncol`.

## Reading the output

Each `sf_<id>/<basename>.NNNNN.sf` file starts with an ASCII header ending in
`header offset=N`. Binary arrays begin at byte N. The header gives the byte
order, geometry and array layout. The bundled [reader](../vis/python/sf_spectra_read.py)
accepts both formats.

| Method | Stored quantities |
|---|---|
| FFT, version 2 | `rbins[nbin+1]`, `T[nweight,nq,1,nbin]`, `W` and `C` each shaped `[nweight,nbin]` |
| Sampling, version 1 | Separation edges, replicate-averaged `T[nweight,nq,max_order,nbin]`, `W`, `C` and the replicate arrays below |

For an FFT output the sole order index is **0**, including for second moments.
The header identifies the physical order in `orders` and the ratio in
`normalization`. Pair counts and sums use float64. Counts above $2^{53}$
can lose integer precision.

Run this example from the repository root, substituting your output filename.

```python
import sys
import numpy as np
sys.path.insert(0, "vis/python")
from sf_spectra_read import read_sf

meta, a = read_sf("sf_dense_velocity/run.00000.sf")
use_weights = meta["mode"] == "correlation" or meta.get("weight_mode") == "pair"
den = a["W" if use_weights else "C"][:, None, None, :]
S = np.divide(a["T"], den, out=np.full_like(a["T"], np.nan), where=den > 0)
r = 0.5 * (a["rbins"][1:] + a["rbins"][:-1])
S2_longitudinal = S[1, 0, 0]  # density-pair weighting in the example above
S2_transverse = S[1, 1, 0]
```

For sampled outputs, index `p-1` selects order $p$. The field-aligned mode
also stores `rbins_prll` and `rbins_perp`. The replicate arrays `T_er`, `W_er`
and `C_er` distinguish within-block and across-block contributions. The axes
of `T_er` are estimator, replicate, weight, channel, order and separation.
`W_er` and `C_er` omit channel and order. `n_acc_er` records raw accepted
draws as uint64. Population estimates can be nonintegral because they include
sampling corrections. Optional `H`, `H_er`, `hist_edges` and `hist_sigma`
describe the increment distributions.

To estimate sampling uncertainty, add the two estimators within each replicate.
For $R\ge2$ replicates, omit replicate $r$ in both numerator and denominator
and recompute the ratio $S_{(r)}$. The jackknife variance is
$(R-1)/R\sum_r(S_{(r)}-\overline S_{(\cdot)})^2$. For correlations use `W_er`
in the denominator. An exhaustive FFT measurement still has finite-volume
and time-sampling uncertainty.

## Supported configurations

Uniform meshes are supported in one, two and three dimensions. SMR/AMR and
shearing-periodic boundaries are rejected. Both methods use active cells.
For sampling, `sf_halo` has an effective value of zero. Generic output options `gid`,
`ghost_zones` and `slice_x1/2/3` are rejected. Sampling supports histograms for
scalar and longitudinal/transverse moments. Use finite input fields. The FFT
output checks sums and denominators before writing. Fused floating-point
operations can leave roundoff-sized increments between equal weighted values.
