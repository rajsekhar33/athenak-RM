"""Read AthenaK structure functions (.sf), spectra (.spec) and transfers (.transfer).

Each reader returns a metadata dictionary (string values) and a dictionary of
NumPy arrays. Binary arrays are read-only views in the file's byte order.
"""

from math import isfinite, prod

import numpy as np


def _read_header(stream, kind):
    """Read an ASCII header and verify the binary payload offset."""
    first = stream.readline()
    key = f"Athena {kind} format_version"
    versions = ("1", "2") if kind == "sf" else ("1",)
    for version in versions:
        if first == f"{key}={version}\n".encode("ascii"):
            break
    else:
        raise ValueError(f"invalid or unsupported Athena {kind} header")
    meta = {key: version}
    while True:
        raw = stream.readline()
        if not raw:
            raise ValueError("file ends inside the header")
        try:
            line = raw.decode("ascii").rstrip("\n")
        except UnicodeDecodeError as exc:
            raise ValueError("header contains non-ASCII bytes") from exc
        key, separator, value = line.partition("=")
        if not separator or key in meta:
            raise ValueError(f"invalid or repeated header key: {key!r}")
        meta[key] = value
        if key == "header offset":
            try:
                offset = int(value)
            except ValueError as exc:
                raise ValueError(f"invalid header offset: {value!r}") from exc
            if offset != stream.tell():
                raise ValueError("header offset differs from the header length")
            break
    if meta.get("byte_order") not in ("little", "big"):
        raise ValueError("byte_order must be 'little' or 'big'")
    return meta


def _dimension(meta, key):
    """Read a required positive integer dimension."""
    try:
        value = int(meta[key])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"missing or invalid dimension {key!r}") from exc
    if value < 1:
        raise ValueError(f"dimension {key!r} must be positive")
    return value


def _triple(meta, key, dtype):
    """Read three positive mesh dimensions or lengths."""
    values = [dtype(v) for v in meta.get(key, "").split(",")]
    if len(values) != 3 or any(v <= 0 or not isfinite(v) for v in values):
        raise ValueError(f"invalid mesh metadata: {key}")
    return values


def _arrays(payload, layout, meta):
    """Check the complete payload size before constructing array views."""
    expected = sum(8 * prod(shape) for _, shape, _ in layout)
    if len(payload) != expected:
        raise ValueError(f"payload is {len(payload)} bytes; expected {expected}")
    order = "<" if meta["byte_order"] == "little" else ">"
    arrays, offset = {}, 0
    for name, shape, dtype in layout:
        count = prod(shape)
        arrays[name] = np.frombuffer(
            payload, dtype=order + dtype, count=count, offset=offset).reshape(shape)
        offset += 8 * count
    return arrays


def read_sf(path):
    """Read sampled (v1) or FFT (v2) structure functions and correlations.

    FFT files store one order, given by ``metadata["orders"]``. The arrays
    are rbins, T[weight, quantity, 0, bin], W[weight, bin] and C[weight, bin].
    C counts unordered pairs. For field weighting, T/C averages squared
    increments of w*f and W sums wi+wj. For pair weighting, T/W averages
    squared increments of f with W = sum(wi*wj). Correlations include both
    orientations, so T/W uses W = 2*sum(wi*wj). Omit empty bins in ratios.
    """
    with open(path, "rb") as stream:
        meta = _read_header(stream, "sf")
        payload = stream.read()
    mode = meta.get("mode")
    if mode not in ("scalar", "long_trans", "aniso_mhd", "correlation"):
        raise ValueError(f"unknown structure-function mode: {mode!r}")
    nw, nq, nb = (_dimension(meta, key) for key in ("nweight", "nq", "nbin"))
    if meta["Athena sf format_version"] == "2":
        nv = _dimension(meta, "nvar")
        _triple(meta, "fft_shape", int)
        # Early FFT headers predate the choice of increment weighting.
        default = "pair" if mode == "correlation" else "field"
        weights = meta.setdefault("weight_mode", default)
        if (weights not in ("field", "pair")
                or (mode == "correlation" and weights != "pair")):
            raise ValueError("invalid FFT weight_mode")
        ratio = "T/W" if weights == "pair" else "T/C"
        if meta.setdefault("normalization", ratio) != ratio:
            raise ValueError("FFT normalization disagrees with weight_mode")
        if (meta.get("method") != "fft" or meta.get("dtype") != "float64"
                or meta.get("transport") not in ("host", "device")
                or meta.get("norder") != "1" or meta.get("histogram") != "0"
                or meta.get("orders") != ("1" if mode == "correlation" else "2")
                or "max_order" in meta or "nreplicate" in meta
                or meta.get("payload") != "rbins[nbin+1],T[nweight,nq,norder,nbin],"
                "W[nweight,nbin],C[nweight,nbin]"):
            raise ValueError("invalid FFT structure-function metadata")
        if (mode == "aniso_mhd" or (mode == "scalar" and nq != nv)
                or (mode == "long_trans" and (nv, nq) != (3, 2))
                or (mode == "correlation" and (nv not in (1, 2) or nq != 1))):
            raise ValueError("invalid FFT mode or variable count")
        for key, count in (("variables", nv), ("weights", nw)):
            names = meta.get(key, "").split(",")
            if len(names) != count or not all(names):
                raise ValueError(f"invalid FFT {key}")
        layout = [("rbins", (nb + 1,), "f8"), ("T", (nw, nq, 1, nb), "f8"),
                  ("W", (nw, nb), "f8"), ("C", (nw, nb), "f8")]
        arrays = _arrays(payload, layout, meta)
        if (not all(np.isfinite(a).all() for a in arrays.values())
                or np.any(np.diff(arrays["rbins"]) <= 0)):
            raise ValueError("invalid FFT structure-function values or bin edges")
        return meta, arrays
    order, nr = (_dimension(meta, key) for key in ("max_order", "nreplicate"))
    if mode == "aniso_mhd":
        bins = [_dimension(meta, key) for key in
                ("nbin_l", "nbin_prll", "nbin_perp")]
        if sum(bins) != nb:
            raise ValueError("anisotropic bin families do not sum to nbin")
        layout = [(name, (n + 1,), "f8") for name, n in
                  zip(("rbins", "rbins_prll", "rbins_perp"), bins)]
    else:
        layout = [("rbins", (nb + 1,), "f8")]
    layout += [("T", (nw, nq, order, nb), "f8"),
               ("W", (nw, nb), "f8"), ("C", (nw, nb), "f8"),
               ("T_er", (2, nr, nw, nq, order, nb), "f8"),
               ("W_er", (2, nr, nw, nb), "f8"),
               ("C_er", (2, nr, nw, nb), "f8"),
               ("n_acc_er", (2, nr, nw, nb), "u8")]
    histogram = meta.get("histogram", "0")
    if histogram not in ("0", "1"):
        raise ValueError("histogram must be 0 or 1")
    if histogram == "1":
        nc = _dimension(meta, "hist_ncol")
        try:
            edges = [int(value) for value in meta["hist_nedge"].split(",")]
        except (KeyError, ValueError) as exc:
            raise ValueError("missing or invalid hist_nedge") from exc
        if mode not in ("scalar", "long_trans") or len(edges) != nq or any(
                n < 1 or n >= nc for n in edges):
            raise ValueError("invalid histogram mode or edge counts")
        layout += [("hist_edges", (nw, nq, nc - 1), "f8"),
                   ("hist_sigma", (nw, nq), "f8"),
                   ("H", (nw, nq, nb, nc), "f8"),
                   ("H_er", (2, nr, nw, nq, nb, nc), "f8")]
    return meta, _arrays(payload, layout, meta)


def read_spec(path):
    """Return ``(metadata, arrays)`` for a version-one scalar or Helmholtz spectrum."""
    with open(path, "rb") as stream:
        meta = _read_header(stream, "spec")
        payload = stream.read()
    nb, nv, nw = (_dimension(meta, key) for key in ("nbin", "nvar", "nweight"))
    layout = [("kbins", (nb + 1,), "f8"), ("k", (nb,), "f8"), ("nk", (nb,), "f8")]
    mode = meta.get("mode")
    if mode == "scalar":
        layout += [("E", (nw, nv, nb), "f8"), ("P_DC", (nw, nv), "f8"),
                   ("sumsq", (nv,), "f8")]
    elif mode == "helmholtz":
        if nv != 3 or nw != 1:
            raise ValueError("Helmholtz spectra require nvar=3 and nweight=1")
        layout += [("E_comp", (nb,), "f8"), ("E_sol", (nb,), "f8"),
                   ("P_DC", (1,), "f8"), ("sumsq", (1,), "f8")]
    else:
        raise ValueError(f"unknown spectrum mode: {mode!r}")
    return meta, _arrays(payload, layout, meta)


def read_transfer(path):
    """Read spherical MHD transfer rates per unit volume and time.

    The eight channels have shape (len(Q), len(K)). Positive entries add
    energy to receiver K from donor Q. Net files have a single row, Q=-1,
    summed over donors. Shell zero holds the mean; the other shells span
    (k_lo, k_hi] in cycles per unit length along both matrix axes.
    """
    channels = "UUa UUc BBa BBc UBT BUT UBP BUP".split()
    columns = ["Q", "K", "q_lo", "q_hi", "k_lo", "k_hi"] + channels
    meta = {}
    with open(path, encoding="ascii") as stream:
        for prefix in ("# AthenaK transfer ", "# ", "# ", "# "):
            line = stream.readline()
            if not line.startswith(prefix):
                raise ValueError("invalid AthenaK transfer header")
            for word in line[len(prefix):].split():
                key, sep, value = word.partition("=")
                if not sep or not key or not value or key in meta:
                    raise ValueError(f"invalid or repeated transfer key: {key!r}")
                meta[key] = value
        if stream.readline().split() != ["#"] + columns:
            raise ValueError("invalid transfer columns")
        fixed = {"format": "1", "mode": "compressible_mhd", "geometry": "spherical",
                 "magnetic_field": "cell_centered", "k": "cycles_per_length",
                 "shells": "(lo,hi]", "DC": "0", "Q": "donor", "K": "receiver",
                 "rate": "energy_per_volume_per_time", "positive": "receiver_gain"}
        if (any(meta.get(key) != value for key, value in fixed.items())
                or meta.get("derivative") not in ("centered2", "fourier")
                or meta.get("full_matrix") not in ("0", "1")
                or not isfinite(float(meta.get("time", "nan")))
                or int(meta.get("cycle", "-1")) < 0
                or int(meta.get("file_number", "-1")) < 0):
            raise ValueError("invalid transfer metadata")
        cells = _triple(meta, "cells", int)
        lengths = _triple(meta, "length", float)
        density = _dimension(meta, "shells_per_octave")
        nk = _dimension(meta, "nshell")
        full = meta["full_matrix"] == "1"
        nq = nk if full else 1
        rows = np.loadtxt(stream, comments=None, ndmin=2)
    if (nk < 2 or rows.shape != (nq * nk, len(columns))
            or not np.isfinite(rows).all()):
        raise ValueError("invalid transfer table size or nonfinite values")
    table = rows.reshape(nq, nk, len(columns))
    k = np.arange(nk)
    q = k.copy() if full else np.array([-1])
    if not (np.all(table[:, :, 0] == q[:, None]) and np.all(table[:, :, 1] == k)):
        raise ValueError("invalid donor or receiver index order")
    lo, hi = table[0, :, 4], table[0, :, 5]
    expected = np.exp2(k[:-1] / density) / max(lengths)
    corner = np.linalg.norm((np.array(cells) // 2) / lengths)
    # Allow a last edge at the box corner to round to either side of it.
    if (lo[0] != 0 or hi[0] != 0 or not np.array_equal(lo[1:], hi[:-1])
            or not np.allclose(hi[1:], expected, rtol=1e-13, atol=0)
            or hi[-1] < corner * (1 - 1e-13) or hi[-2] > corner * (1 + 1e-13)
            or not np.all(table[:, :, 4] == lo) or not np.all(table[:, :, 5] == hi)
            or not np.all(table[:, :, 2] == (lo[:, None] if full else 0))
            or not np.all(table[:, :, 3] == (hi[:, None] if full else hi[-1]))):
        raise ValueError("inconsistent transfer shell bounds")
    arrays = {"Q": q, "K": k, "k_lo": lo, "k_hi": hi}
    arrays.update({name: table[:, :, i] for i, name in enumerate(channels, 6)})
    return meta, arrays
