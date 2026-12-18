# Spatial profiles and probability distributions

[Method and software references](references.md#profiles-and-histograms)

Spatial profiles (`file_type = prof`) and histograms (`file_type = pdf`) accumulate
statistics directly from the simulation state at the requested output cadence.
Each output can be restricted to a rectangular region of the mesh. The profile
output uses the parallel binning scheme from Drummond B. Fielding’s AthenaK
PDF implementation.

## `prof`: Spatial Profile Output

Bins cells by a coordinate — `x1`, `x2`, `x3`, or radius `r` — and records the
volume- or mass-weighted mean of **one** variable per bin (one variable per
output block, matching the existing `pdf` convention of `variable`/`variable_2`
rather than a variable list).

```ini
<output2>
file_type     = prof
variable      = hydro_w_d      # any single var_choice entry (outputs.hpp)
coord_axis    = x1             # x1 | x2 | x3 | r
bin_min       = 0.0
bin_max       = 3.0
nbin          = 100
logscale      = false          # log-spaced bins if true (bin_min must be > 0)
mass_weighted = false          # false = volume-weighted (default), true = mass-weighted
dt            = 0.05
id            = dens_vs_x1
```

### Radial profiles

For `coord_axis = r`, `radial_type` defaults to `spherical`. The first example
measures the mass-weighted internal-energy density (`hydro_w_e`) in spherical
shells. The second measures density in cylindrical shells around x3.

```ini
<output3>                      # spherical: r = distance from (xc,yc,zc)
file_type     = prof
variable      = hydro_w_e
coord_axis    = r
radial_type   = spherical
xc = 0.5
yc = 0.5
zc = 0.5
bin_min = 1e-3
bin_max = 1.0
nbin = 64
logscale      = true
mass_weighted = true
dt            = 0.1
id            = eint_vs_r

<output4>                      # cylindrical: R = distance from an axis through (xc,yc,zc)
file_type     = prof
variable      = hydro_w_d
coord_axis    = r
radial_type   = cylindrical
cyl_axis      = x3             # x1 | x2 | x3 -- the symmetry axis
xc = 0.0
yc = 0.0
bin_min = 0.01
bin_max = 5.0
nbin = 50
logscale      = true
dt            = 0.1
id            = dens_vs_cylr
```

The centre `(xc,yc,zc)` defaults to `(0,0,0)`. For a cylindrical profile
around x3 the radius is `sqrt((x1-xc)^2 + (x2-yc)^2)`.

### Output files

- `prof_<id>/<basename>.bins.prof` — written once: bin edges.
- `prof_<id>/<basename>.NNNNN.prof` — one per output dump: three arrays of
  `nbin+2` values each (index `0` and `nbin+1` are the underflow/overflow
  bins): `sum_weight`, `sum_weight_times_var`, and `mean` (the last one
  computed host-side after the MPI reduce, with a `0.0` fallback for empty
  bins, so the file is immediately plot-ready).

## Region Restriction (`pdf` and `prof`)

Both output types accept independent bounds `x1_min`, `x1_max`, `x2_min`,
`x2_max`, `x3_min` and `x3_max`. An omitted bound defaults to the mesh edge.

A cell is included only if its cell-center coordinate falls inside all three
ranges. This is useful for, e.g., a PDF restricted to a post-shock slab, or a
profile restricted to a transverse core region.

```ini
<output5>                      # 2D joint PDF, mass-weighted, x1 in [-0.5, 0.5] only
file_type     = pdf
variable      = hydro_w_d
variable_2    = hydro_w_e
bin_min = 1e-2
bin_max = 1e2
nbin = 100
logscale = true
bin2_min = 1e-2
bin2_max = 1e2
nbin2 = 100
logscale2 = true
mass_weighted = true
x1_min = -0.5
x1_max = 0.5
dt            = 0.1
id            = rho_e_pdf_slab
```

## Binary File Format (both `pdf` and `prof`)

Every file (`.bins.pdf`/`.bins.prof` and each numbered dump) starts with a
short ASCII `key=value` header, one line per key, ending in a fixed-width
`header offset=%012ld` line giving the exact byte at which the binary payload
begins — the same "ASCII header, then raw payload" convention already used by
AthenaK's `file_type = bin` mesh output (`src/outputs/binary.cpp`). The
payload is raw, native-byte-order `Real` values (row-major for the 2D PDF
case) — `size of Real` in the header tells you whether that's 4 or 8 bytes
(depends on whether `SINGLE_PRECISION_ENABLED` was set at build time).

Example for a double-precision payload

```python
import struct

def read_prof_or_pdf(fname):
    with open(fname, "rb") as f:
        meta = {}
        while True:
            key, _, val = f.readline().decode("ascii").strip().partition("=")
            meta[key] = val
            if key == "header offset":
                break
        f.seek(int(meta["header offset"]))
        payload = f.read()
    n = len(payload) // 8   # assumes size of Real == 8; check meta if not
    return meta, struct.unpack(f"={n}d", payload)
```

`pdf`'s per-dump payload is the `(nbin2+2, nbin+2)` result array (`(1, nbin+2)`
if 1D) in row-major order; `prof`'s per-dump payload is the three
`sum_weight`/`sum_weight_times_var`/`mean` arrays back-to-back, each
`nbin+2` values.

## Snapshot comparison

A comparison with the same state saved in a single-precision mesh snapshot
covered Cartesian, spherical and cylindrical profiles and a joint histogram.
The four comparisons agreed to about `1e-7`, the precision of the stored fields.
The radial comparisons used the coordinate origin as the centre.

## Common Gotchas

- `logscale = true` (or `logscale2`) requires the corresponding `bin_min` to be
  `> 0.0` — this is checked at startup and is a fatal error otherwise. For a
  radial profile with `logscale = true`, keep `bin_min` small and positive
  (a bin including the exact center point cannot be log-binned).
- `prof` accepts exactly one `variable` (like `pdf`'s single-variable mode); a
  variable **group** (e.g. `hydro_w`) is rejected the same way `pdf` already
  rejects it — profile multiple variables by adding multiple `<outputN>` blocks.
- Region-restriction bounds are independent per axis; leaving all six unset is
  equivalent to no restriction at all (each defaults to that axis's full mesh
  extent), not to skipping the check.
