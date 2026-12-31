"""Compare shell transfers with direct real-space products on the same MHD state."""

import numpy as np

from test_suite.imported_features.feature_utils import INPUTS
from turbulence_validation.checkpoint import read_checkpoint


def _snapshot(state):
    """Assemble an x,y,z mesh from double-precision conserved fields and CT faces."""
    shape = state["mesh_xyz"]
    size = np.array(state["shape_xyz"])
    data = np.full((7, *shape), np.nan)
    for loc, cell, field in zip(state["locations"], state["u"], state["bcc"]):
        ix = tuple(slice(a, a + b) for a, b in zip(loc[:3]*size, size))
        data[(slice(None),) + ix] = np.concatenate((cell[:4], field)).transpose(
            0, 3, 2, 1)
    assert np.isfinite(data).all()
    return data[0], data[1:4] / data[0], data[4:]


def _reference(rho, u, b, length, upper, derivative='centered2'):
    """Grete et al. (2021), Eqs. 2-7, with periodic derivatives.

    Use the full complex Fourier grid only to select donors and receivers.
    Evaluate every derivative and every inner product in physical space.
    """
    root = np.sqrt(rho)
    w, va = root*u, b/root
    dx = length/np.asarray(rho.shape)
    kvec = np.meshgrid(*(np.fft.fftfreq(n, h) for n, h in zip(rho.shape, dx)),
                       indexing="ij")
    shell = np.searchsorted(upper*(1+16*np.finfo(float).eps),
                            np.sqrt(sum(k*k for k in kvec)))
    assert shell.max() < len(upper)
    axes = (1, 2, 3)

    def filtered(x):
        f = np.fft.fftn(x, axes=axes)
        return [np.fft.ifftn(f*(shell == q), axes=axes).real for q in range(len(upper))]

    # Independent trigonometric differentiation matrices (Weideman & Reddy,
    # 2000, ACM TOMS 26, 465). Use physical-space matrix products so neither
    # the wave-number mapping nor the Nyquist convention is shared with the code.
    matrices = []
    if derivative == "fourier":
        for n, size in zip(rho.shape, length):
            delta = np.subtract.outer(np.arange(n), np.arange(n))
            angle = np.pi*delta/n
            denom = np.sin(angle) if n % 2 else np.tan(angle)
            matrix = np.divide((-1.)**delta, denom, where=delta != 0,
                               out=np.zeros_like(angle))
            matrices.append(matrix*(np.pi/size))

    def diff(x, d):
        if derivative == "fourier":
            v = np.moveaxis(x, d-3, -1)
            return np.moveaxis(v @ matrices[d].T, -1, d-3)
        return (np.roll(x, -1, d-3) - np.roll(x, 1, d-3)) / (2*dx[d])

    def div(x):
        return sum(diff(x[d], d) for d in range(3))

    def advect(x, y):
        return sum(x[d]*diff(y, d) for d in range(3))

    def avg(x, y):
        return np.mean(np.sum(x*y, axis=0))

    dil = div(u)
    terms = np.zeros((len(upper), len(upper), 8))
    ws, bs = filtered(w), filtered(b)
    for q, (wq, bq) in enumerate(zip(ws, bs)):
        tension = sum(diff(va[d]*wq, d) for d in range(3))
        pressure = np.stack([diff(np.sum(b*bq, axis=0), d) for d in range(3)])
        for k, (wk, bk) in enumerate(zip(ws, bs)):
            terms[q, k] = (-avg(wk, advect(u, wq)), -0.5*avg(wk, wq*dil),
                           -avg(bk, advect(u, bq)), -0.5*avg(bk, bq*dil),
                           avg(bk, tension), avg(wk, advect(va, bq)),
                           -0.5*avg(bk, b*div(wq/root)), -0.5*avg(wk/root, pressure))
    return terms


def transfers(tmp_path, backend, run, derivative="centered2"):
    """Drive a periodic MHD box, then compare full and net transfers after a restart."""
    from sf_spectra_read import read_transfer

    # Compare the default Fourier matrix with an explicitly configured net output.
    option = "" if derivative == "fourier" else f"derivative = {derivative}"
    template = (INPUTS / "public_main_turbulence.athinput").read_text()
    # Use a non-cubic mesh extent and a zero-net-flux seed field.
    template = template.replace("<hydro>", "<mhd>").replace("x3max = 1.0", "x3max = 0.75")
    template = template.replace("d_n = 1.0", "ifield = 1\nbeta = 3.0")
    template = template.replace("sol_fraction = 1.0", "sol_fraction = 0.6")
    config = tmp_path / "mhd.athinput"
    config.write_text(template + f"""
<output3>
file_type = transfer
id = matrix
mode = compressible_mhd
geometry = spherical
shells_per_octave = 2
full_matrix = true
{option}
dcycle = 2

<output4>
file_type = transfer
id = net
transport = host
shells_per_octave = 2
derivative = {derivative}
dcycle = 2
""")
    run(tmp_path, backend, ["time/nlim=2"], input_path=config)
    run(tmp_path, backend, ["time/nlim=4"],
        restart=tmp_path / "rst/PublicTurbulence.00001.rst",
        input_path=None)
    lengths = np.array([1., 1., 0.75])
    kmax = np.linalg.norm(4/lengths)
    edges = np.r_[0., np.exp2(np.arange(1 + np.ceil(2*np.log2(kmax)))/2)]
    n = len(edges)
    for i in range(3):
        stem = f"PublicTurbulence.{i:05d}"
        matrix = np.loadtxt(tmp_path / "transfer_matrix" / f"{stem}.transfer")
        net = np.loadtxt(tmp_path / "transfer_net" / f"{stem}.transfer")
        assert matrix.shape == (n*n, 14) and net.shape == (n, 14)
        np.testing.assert_array_equal(matrix[:, 0], np.repeat(np.arange(n), n))
        np.testing.assert_array_equal(matrix[:, 1], np.tile(np.arange(n), n))
        np.testing.assert_allclose(matrix[:, 3], np.repeat(edges, n), rtol=2e-14)
        np.testing.assert_allclose(matrix[:, 5], np.tile(edges, n), rtol=2e-14)
        assert np.all(net[:, 0] == -1)
        np.testing.assert_array_equal(net[:, 1], np.arange(n))
        np.testing.assert_allclose(net[:, 5], edges, rtol=2e-14)
        for folder, full in (("matrix", 1), ("net", 0)):
            path = tmp_path / f"transfer_{folder}" / f"{stem}.transfer"
            header, data = read_transfer(path)
            assert header["derivative"] == derivative
            assert int(header["cycle"]) == 2*i and int(header["file_number"]) == i
            assert int(header["full_matrix"]) == full and int(header["nshell"]) == n
            np.testing.assert_array_equal(data["K"], np.arange(n))
            np.testing.assert_array_equal(data["Q"], np.arange(n) if full else [-1])
            np.testing.assert_allclose(data["k_hi"], edges, rtol=2e-14)
            np.testing.assert_allclose(data["k_lo"], np.r_[0., edges[:-1]], rtol=2e-14)
            for j, key in enumerate("UUa UUc BBa BBc UBT BUT UBP BUP".split()):
                values = (matrix if full else net)[:, 6+j].reshape(-1, n)
                np.testing.assert_array_equal(data[key], values)
        result = matrix[:, 6:].reshape(n, n, 8)
        np.testing.assert_allclose(net[:, 6:], result.sum(axis=0),
                                   rtol=2e-11, atol=3e-14)
        state = read_checkpoint(tmp_path / "rst" / f"{stem}.rst")
        assert state["cycle"] == 2*i
        reference = _reference(*_snapshot(state), lengths, edges, derivative)
        if i == 0:
            np.testing.assert_allclose(result, 0, atol=2e-14)
        else:
            assert np.all(np.max(np.abs(reference), axis=(0, 1)) > 1e-12)
        np.testing.assert_allclose(result, reference, rtol=2e-11, atol=3e-14)
        np.testing.assert_allclose(net[:, 6:], reference.sum(axis=0),
                                   rtol=2e-11, atol=3e-14)
        for c in (4, 6):
            np.testing.assert_allclose(result[:, :, c], -result[:, :, c+1].T, atol=3e-14,
                                       rtol=2e-11)


def triads(tmp_path, backend, run):
    """Phase reversal at fixed power reverses the cascade.

    A guide field exchanges U and B.

    A, C and D are the amplitudes of u_x(y), u_z(x) and u_z(x+y).
    The product u_x d_x u_z populates the diagonal mode. Its projection
    contains <cos²(y) sin²(x)> = 1/4. For a uniform B_z the tension term
    uses <cos²(z)> = 1/2. The two derivative symbols give distinct amplitudes.
    """
    config = (INPUTS / "public_main_mhd_rk4.athinput").read_text()
    config = config.replace("nx1 = 16", "nx1 = 8").replace("max = 3.0", "max = 1.0")
    config = config.replace("max = 1.5", "max = 1.0").replace("nlim = -1", "nlim = 0")
    wave = tmp_path / "wave.athinput"
    wave.write_text(config + """
<output1>
file_type = transfer
id = matrix
derivative = centered2
full_matrix = true
shells_per_octave = 2
dcycle = 1

<output3>
file_type = transfer
id = fourier
derivative = fourier
full_matrix = true
shells_per_octave = 2
dcycle = 1

<output2>
file_type = rst
dcycle = 1
""")
    run(tmp_path, backend, input_path=wave)
    seed = next((tmp_path / "rst").glob("*.rst"))
    state = read_checkpoint(seed)
    assert state["cycle"] == 0 and state["mesh_xyz"] == (8, 8, 8)

    def angles(loc, shape):
        # Each magnetic component is constant along its own face normal.
        return [2*np.pi*(v-2+4*l+0.5)/8 for v, l in zip(np.indices(shape)[::-1], loc[:3])]

    a, c, d = 0.2, 0.3, 0.5
    speed, b, b0 = 0.4, 0.15, 0.7
    for name, sign in [("forward", 1), ("reverse", -1), ("guide", 0)]:
        path = tmp_path / name
        path.mkdir()
        raw = bytearray(seed.read_bytes())
        # Create a synthetic checkpoint in the test directory. Set all CT faces
        # and conserved fields consistently with rho=1 and internal energy=1.5.
        for m, loc in enumerate(state["locations"]):
            base = state["payload_offset"] + m*state["block_stride"]
            shape = state["full_shape"]
            u = np.ndarray((5, *shape), "<f8", buffer=raw, offset=base)
            x, y, z = angles(loc, shape)
            u[0] = 1.
            if sign:
                u[1], u[2], u[3] = a*np.cos(y), 0., c*np.cos(x)+sign*d*np.sin(x+y)
            else:
                u[1], u[2], u[3] = speed*np.cos(z), 0., 0.
            mag2 = 0 if sign else (b*np.sin(z))**2 + b0*b0
            u[4] = 1.5 + 0.5*(np.sum(u[1:4]**2, axis=0) + mag2)
            for axis, sh in enumerate(state["face_shapes"]):
                off = base + state["face_offsets"][axis]
                face = np.ndarray(sh, "<f8", buffer=raw, offset=off)
                face[:] = 0. if sign else (b*np.sin(angles(loc, sh)[2]), 0., b0)[axis]
        (path / "synthetic.rst").write_bytes(raw)
        run(path, backend, ["time/nlim=0"], restart=path / "synthetic.rst",
            input_path=None)
        for folder, derivative in [("matrix", 8*np.sin(2*np.pi/8)), ("fourier", 2*np.pi)]:
            out = next((path / f"transfer_{folder}").glob("*.transfer"))
            table = np.loadtxt(out)
            n = int(np.sqrt(table.shape[0]))
            mat = table[:, 6:].reshape(n, n, 8)
            expected = np.zeros_like(mat)
            if sign:
                expected[1, 2, 0] = sign*a*c*d*derivative/4
                expected[2, 1, 0] = -expected[1, 2, 0]
            else:
                expected[1, 1, 5] = speed*b0*b*derivative/2
                expected[1, 1, 4] = -expected[1, 1, 5]
            np.testing.assert_allclose(mat, expected, rtol=1.e-12, atol=2.e-14)
