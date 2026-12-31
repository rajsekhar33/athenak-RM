"""Compare FFT structure functions against every unordered pair on an 8³ grid."""

from pathlib import Path
import sys

import numpy as np

from test_suite.imported_features.feature_utils import INPUTS

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "vis" / "python"))
from sf_spectra_read import read_sf  # noqa: E402


_VARIABLES = {
    "scalar": "hydro_w_d,pressure",
    "long_trans": "hydro_w_vx,hydro_w_vy,hydro_w_vz",
    "correlation": "hydro_w_d,temperature",
}
_INCREMENTS = ("scalar", "long_trans")
_SPARSE = ("scalar", "correlation")


def _wave():
    base = (INPUTS / "onthefly_sf_spectra.athinput").read_text().split("<output1>")[0]
    return base.replace("nlim = 4", "nlim = 0")


def _input(cropped, pair=False):
    # Reuse the entropy wave. The oblique case is the right-moving acoustic
    # eigenvector at sound speed one, so all six velocity correlations matter.
    base = _wave()
    selection = ""
    if cropped:
        base = base.replace("x3_bc = periodic", "x3_bc = outflow")
        base = base.replace("along_x1 = true", "along_x1 = false")
        base = base.replace("wave_flag = 1", "wave_flag = 4")
        selection = """x1_min = 0.125
x3_min = 0.125
x3_max = 0.875
select1_variable = hydro_w_d
select1_min = 1.0
"""
    for index, mode in enumerate(_INCREMENTS if pair else _VARIABLES, 1):
        base += _block(index, mode, mode, selection, cropped, pair)
    return base


def _block(index, mode, name, selection, cropped=False, pair=False):
    weight_input = "weight_mode = pair\n" if pair else ""
    return f"""
<output{index}>
file_type = sf
id = {name}
mode = {mode}
method = fft
orders = {1 if mode == 'correlation' else 2}
variables = {_VARIABLES[mode]}
weights = ones,hydro_w_d
transport = {"host" if cropped else "device"}
nbin = 9
logscale = false
r_max = {0.5 if mode == 'long_trans' and not cropped else 0.87}
dcycle = 1
{weight_input}{selection}"""


def _read(path, mode, selected, pair):
    """Decode the FFT payload independently of the sampled-output layout."""
    with path.open("rb") as stream:
        assert stream.readline() == b"Athena sf format_version=2\n"
        meta = {}
        while "header offset" not in meta:
            key, value = stream.readline().decode("ascii").rstrip().split("=", 1)
            meta[key] = value
        assert stream.tell() == int(meta["header offset"])
        order = {"little": "<", "big": ">"}[meta["byte_order"]]
        data = np.frombuffer(stream.read(), dtype=order + "f8")
    assert meta["method"] == "fft" and meta["mode"] == mode
    weight_mode = "pair" if pair or mode == "correlation" else "field"
    assert meta["weight_mode"] == weight_mode
    assert meta["orders"] == ("1" if mode == "correlation" else "2")
    assert "max_order" not in meta and "nreplicate" not in meta
    nq = 1 if mode == "correlation" else 2
    dims = ("nweight", "nq", "norder", "nbin")
    assert [int(meta[k]) for k in dims] == [2, nq, 1, 9]
    if selected is not None:
        assert int(meta["ncell_selected"]) == selected
    edges, t, w, c = np.split(data, [10, 10 + 18*nq, 10 + 18*nq + 18])
    t, w, c = t.reshape(2, nq, 1, 9), w.reshape(2, 9), c.reshape(2, 9)
    header, arrays = read_sf(path)
    assert header["orders"] == meta["orders"] and header["method"] == "fft"
    assert header["weight_mode"] == weight_mode
    for key, expected in (("rbins", edges), ("T", t), ("W", w), ("C", c)):
        np.testing.assert_array_equal(arrays[key], expected)
    return edges, t[:, :, 0], w, c


def _pairs(cropped, support):
    if support is None:
        cells = np.indices((8, 8, 8)).reshape(3, -1).T
    else:
        cells = np.array([(i, 3, 3) for i in support]).reshape(-1, 3)
    x = (cells + 0.5) / 8
    phase = x.sum(axis=1) if cropped else x[:, 0]
    wave = 0.2 * np.sin(2 * np.pi * phase)
    if cropped:
        keep = (x[:, 2] > 0.125) & (x[:, 2] < 0.875) & (wave >= 0)
        keep &= x[:, 0] > 0.125
        x, wave = x[keep], wave[keep]
    rho = 1 + wave
    perturbation = wave if cropped else np.zeros_like(wave)
    pressure = 0.6 + perturbation
    direction = np.ones(3) / np.sqrt(3) if cropped else np.array([1., 0., 0.])
    velocity = (0.1 + perturbation[:, None]) * direction
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    nper = 2 if cropped else 3
    dx[:, :nper] -= np.rint(dx[:, :nper])
    r = np.linalg.norm(dx, axis=1)
    return rho, pressure, velocity, i, j, r, dx / r[:, None]


def fft_pairs(tmp_path, backend, run, cropped, pair=False):
    config = tmp_path / "wave.athinput"
    config.write_text(_input(cropped, pair))
    run(tmp_path, backend, input_path=config)
    _check_pairs(tmp_path, cropped, pair=pair)


def fft_sparse(tmp_path, backend, run):
    """Select four, one or zero entropy-wave cells on a single x line."""
    # The four selected cells form six pairs, including one across the
    # periodic seam, two at half the box length and pairs crossing MeshBlocks.
    cases = [("few", 1.0, 0.9, 1.1, [0, 3, 4, 7]),
             ("one", 0.25, 0.9, 1.1, [0]),
             ("empty", 1.0, 1.5, 1.6, [])]
    config = tmp_path / "sparse.athinput"
    text = _wave()
    index = 0
    for name, xmax, low, high, _ in cases:
        selection = f"""x1_max = {xmax}
x2_min = 0.375
x2_max = 0.5
x3_min = 0.375
x3_max = 0.5
select1_variable = hydro_w_d
select1_min = {low}
select1_max = {high}
"""
        for pair, modes in ((False, _SPARSE), (True, _INCREMENTS)):
            for mode in modes:
                index += 1
                label = f"{name}_pair_{mode}" if pair else f"{name}_{mode}"
                text += _block(index, mode, label, selection, pair=pair)
    config.write_text(text)
    run(tmp_path, backend, input_path=config)
    for name, _, _, _, support in cases:
        _check_pairs(tmp_path, False, f"{name}_", support)
        _check_pairs(tmp_path, False, f"{name}_pair_", support, pair=True)


def _check_pairs(tmp_path, cropped, prefix="", support=None, pair=False):
    rho, p, u, i, j, r, rhat = _pairs(cropped, support)
    temp = p / rho
    modes = _VARIABLES if support is None else _SPARSE
    if pair:
        modes = _INCREMENTS
    for mode in modes:
        path = tmp_path / f"sf_{prefix}{mode}" / "Diagnostics.00000.sf"
        selected = len(rho) if cropped or support is not None else None
        edges, t, w, c = _read(path, mode, selected, pair)
        radius = 0.5 if mode == "long_trans" and not cropped else 0.87
        expected = np.linspace(0, radius, 10)
        expected[-1] *= 1 + 1.e-9
        np.testing.assert_allclose(edges, expected, rtol=1.e-14)
        bins = np.searchsorted(edges, r, side="right") - 1

        def total(values=None):
            return np.bincount(bins, weights=values, minlength=9)[:9]

        count = total()
        for iw, weight in enumerate((np.ones_like(rho), rho)):
            a, b = weight[i], weight[j]
            norm = a*b if pair else a + b
            if mode == "scalar":
                if pair:
                    moments = [norm*(f[j] - f[i])**2 for f in (rho, p)]
                else:
                    moments = [(b*f[j] - a*f[i])**2 for f in (rho, p)]
            elif mode == "long_trans":
                du = (u[j] - u[i] if pair else b[:, None]*u[j] - a[:, None]*u[i])
                longitudinal = (du*rhat).sum(axis=1)**2
                moments = [longitudinal, (du**2).sum(axis=1) - longitudinal]
                if pair:
                    moments = [norm*m for m in moments]
            else:
                norm = 2*a*b
                moments = [a*b*(rho[i]*temp[j] + rho[j]*temp[i])]
            np.testing.assert_array_equal(c[iw], count)
            if support is not None:
                assert c[iw].sum() == len(support)*(len(support) - 1) // 2
                np.testing.assert_array_equal(w[iw, count == 0], 0.0)
                np.testing.assert_array_equal(t[iw][:, count == 0], 0.0)
            # Compare sums per pair, including empty bins whose sums must vanish.
            scale = np.maximum(count, 1)
            if pair and iw == 0:
                np.testing.assert_allclose(w[iw], count, rtol=2.e-13, atol=0.)
            if pair and mode == "long_trans" and not cropped:
                # A uniform velocity has no increment, even across density jumps.
                np.testing.assert_allclose(t[iw] / scale, 0., atol=2.e-13)
            for actual, values in zip([w[iw], *t[iw]], [norm, *moments]):
                np.testing.assert_allclose(actual / scale, total(values) / scale,
                                           rtol=2.e-11, atol=2.e-13,
                                           err_msg=f"{mode}, weight {iw}")
