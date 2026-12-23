"""A forced snapshot consumes a filename but leaves the next time slot intact."""

import re
import subprocess

import numpy as np

from test_suite.imported_features.feature_utils import (
    ATHENA, INPUTS, _launcher, history_rows, latest,
)


# Binary fractions keep every step distinct in the driver's float32 comparison.
# Six significant digits cannot round-trip the clock at this nonzero origin.
START = 10000.125
STEP = 1.0 / 64


def _run(directory, *args):
    directory.mkdir()
    launcher, devices = _launcher("cpu")
    result = subprocess.run([*launcher, str(ATHENA), *devices, *args], cwd=directory,
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    return latest(directory, "rst/*.rst")


def _check_records(directory, history_cycles, binary_cycles, first_number):
    for fluid in ("hydro", "user"):
        rows = history_rows(directory / f"PublicHookGeometry.{fluid}.hst")
        np.testing.assert_array_equal(rows[:, 0], START + STEP * np.array(history_cycles))

    paths = sorted(directory.glob("bin/*.bin"))
    assert len(paths) == len(binary_cycles)
    for number, (path, cycle) in enumerate(zip(paths, binary_cycles), first_number):
        assert path.name.endswith(f".{number:05d}.bin")
        with path.open("rb") as stream:
            header = stream.read(256)
        assert int(re.search(rb"cycle=(\d+)", header)[1]) == cycle
        assert float(re.search(rb"time=(\S+)", header)[1]) == START + cycle * STEP


def _check_clocks(checkpoint, cycle, next_binary):
    text = checkpoint.read_bytes().split(b"<par_end>\n", 1)[0].decode()
    for index, period in ((1, 3), (2, 4), (3, 5)):
        block = text.split(f"<output{index}>", 1)[1].split("<", 1)[0]
        saved = float(re.search(r"(?m)^last_time\s*=\s*(\S+)", block)[1])
        assert saved == START + (cycle // period) * period * STEP
        if index == 2:
            assert int(re.search(r"(?m)^file_number\s*=\s*(\d+)", block)[1]) == next_binary


def test_restart_cadence_cpu(tmp_path):
    """Stop at a cycle limit, then a time limit, extending by plain restart."""
    # The hook caps the raw timestep before the CFL factor is applied.
    base = (INPUTS / "public_main_hook_geometry.athinput").read_text().split("<output1>")[0]
    config = tmp_path / "cadence.athinput"
    config.write_text(base.replace("<time>", f"<time>\nstart_time = {START}") + f"""
<output1>
file_type = hst
data_format = %25.17e
dt = {3 * STEP}
<output2>
file_type = bin
variable = hydro_w_d
dt = {4 * STEP}
<output3>
file_type = tab
variable = hydro_w_d
slice_x2 = 0
dt = {5 * STEP}
dt_wall = 1e-6
<output4>
file_type = rst
dcycle = 4
""")
    fresh = ("-i", str(config), "problem/test_dt=0.0625", "time/cfl_number=0.25",
             f"time/tlim={START + 1}")
    reference = tmp_path / "reference"
    _run(reference, *fresh, "time/nlim=12")
    _check_records(reference, [0, 3, 6, 9, 12], [0, 4, 8, 12], 0)
    _check_clocks(reference / "rst/PublicHookGeometry.00001.rst", 4, 2)
    assert len(list(reference.glob("tab/*.tab"))) > 4  # Wall-only writes also occurred.

    # Cycle 4 is regular for binary, extra for history, and a checkpoint cycle.
    first = tmp_path / "first"
    rst = _run(first, *fresh, "time/nlim=4")
    _check_records(first, [0, 3, 4], [0, 4], 0)
    _check_clocks(rst, 4, 2)

    # At tlim the history deadline must be consumed even though Execute defers it.
    second = tmp_path / "second"
    rst = _run(second, "-r", str(rst), "time/nlim=12", f"time/tlim={START + 6 * STEP}")
    _check_records(second, [6], [6], 2)
    _check_clocks(rst, 6, 3)

    third = tmp_path / "third"
    rst = _run(third, "-r", str(rst), f"time/tlim={START + 1}")
    _check_records(third, [9, 12], [8, 12], 3)
    _check_clocks(rst, 12, 5)
