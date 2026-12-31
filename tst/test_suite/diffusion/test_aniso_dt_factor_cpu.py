"""
Test of <mhd>/aniso_dt_factor with field-aligned conduction in 3D (CPU).
Reducing the conservative timestep factor from 4 to 1.13 must reduce the number of RKL2
stages and keep an Orszag-Tang vortex stable and unchanged.
"""

import re
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

import pytest

import athena_read
import test_suite.testutils as testutils

INPUT = "inputs/orszag_tang_sts.athinput"
STAGES = re.compile(r"^viscosity_sts cycle=\d+ .* checked_stages=(\d+) ", re.MULTILINE)
CONDUCTION = [
    "mesh/nx3=8",
    "meshblock/nx3=8",
    "mhd/nu_iso=0.001",
    "mhd/alpha_aniso=0.05",
    "mhd/conductivity_integrator=sts",
    "time/sts_cfl_tolerance=0.002",
]


def run(basename, *flags):
    """Run the vortex and return the process result."""
    # Command-line overrides can only replace keys already in the input.
    # Omit unused parameters so the reference exercises the compiled defaults.
    deck = Path(INPUT).read_text()
    if flags:
        options = "\n".join(flag.split("/", 1)[1] for flag in flags)
        deck = deck.replace("<mhd>", f"<mhd>\n{options}", 1)
    with NamedTemporaryFile("w", suffix=".athinput", dir=".") as tmp:
        tmp.write(deck)
        tmp.flush()
        return subprocess.run(
            ["./athena", "-i", tmp.name, f"job/basename={basename}", *CONDUCTION],
            check=False,
            capture_output=True,
            text=True,
        )


def solve(basename, *flags):
    """Return the stages per run, output text and history of a successful run."""
    result = run(basename, *flags)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr
    stages = sum(int(n) for n in STAGES.findall(result.stdout))
    return stages, result.stdout, athena_read.hst(f"{basename}.mhd.hst")


def test_reduced_factor():
    """The reduced factor needs fewer stages and gives the same solution."""
    try:
        stages, _, reference = solve("aniso_dt_default")
        fewer, output, reduced = solve("aniso_dt_reduced", "mhd/aniso_dt_factor=1.13")
        print(f"RKL2 stages {stages} -> {fewer}")
        assert 0 < fewer < 0.75 * stages
        assert "status=retry" not in output, "a sweep or cycle was rejected"
        energy = reduced["tot-E"]
        assert abs(energy[-1] / energy[0] - 1.0) < 1.0e-12, "energy is not conserved"
        for name in ("1-KE", "2-KE", "1-ME", "2-ME"):
            change = abs(reduced[name][-1] / reference[name][-1] - 1.0)
            print(f"{name}: relative change {change:.2e}")
            assert change < 1.0e-4, f"{name} changed by {change:.2e}"
    finally:
        testutils.cleanup()


@pytest.mark.parametrize(
    "flags, message",
    [
        (["mhd/aniso_dt_factor=0.5"], "must be finite and at least 1"),
        (["mhd/aniso_dt_factor=nan"], "must be finite and at least 1"),
        (
            [
                "mhd/aniso_dt_factor=1.13",
                "mhd/alpha_spitzer=true",
                "mhd/spitzer_kappa0_code=0.1",
                "mhd/spitzer_geometry=field_aligned",
            ],
            "applies only to constant, unsaturated conduction",
        ),
        (
            [
                "mhd/aniso_dt_factor=1.13",
                "mhd/conduction_saturation=cowie_mckee",
            ],
            "applies only to constant, unsaturated conduction",
        ),
    ],
)
def test_rejected_settings(flags, message):
    """Invalid values and unsupported closures stop with a clear message."""
    result = run("aniso_dt_invalid", *flags)
    assert result.returncode != 0
    assert message in result.stdout + result.stderr
