"""
Test of <time>/sts_cfl_tolerance in a decaying viscous Orszag-Tang vortex (CPU).
Heating in the first STS half-sweep moves the fluid timestep bound, so without a
tolerance some cycles are repeated at half the timestep. A small tolerance must avoid
that without exceeding its limit or changing the solution noticeably.
"""

import re
import subprocess

import athena_read
import test_suite.testutils as testutils

INPUT = "inputs/orszag_tang_sts.athinput"
TOLERANCE = 0.002
# Keep the vortex planar. With dz = dx/2 the vertical fast wave sets the CFL
# limit, and viscous heating tightens it during the first half-sweep.
THIN_Z = ["mesh/nx3=4", "meshblock/nx3=4", "mesh/x3min=-0.03125", "mesh/x3max=0.03125"]
CHECK = re.compile(
    r"^viscosity_sts_cfl cycle=(\d+) attempt=\d+ dt=(\S+) bound=(\S+) "
    r"status=(\w+) next_dt=(\S+)",
    re.MULTILINE,
)


def run(basename, *flags):
    """Run the vortex and return the process result."""
    return subprocess.run(
        ["./athena", "-i", INPUT, f"job/basename={basename}", *THIN_Z, *flags],
        check=False,
        capture_output=True,
        text=True,
    )


def solve(basename, *flags):
    """Return the timestep checks and final history row of a successful run."""
    result = run(basename, *flags)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr
    checks = [
        (float(dt), float(bound), status, float(next_dt))
        for _, dt, bound, status, next_dt in CHECK.findall(result.stdout)
    ]
    assert checks and len(checks) == result.stdout.count("viscosity_sts_cfl cycle=")
    assert all(c[2] in ("accepted", "retry") for c in checks)
    history = athena_read.hst(f"{basename}.mhd.hst")
    return checks, {name: values[-1] for name, values in history.items()}


def test_tolerance():
    """The tolerance avoids retries, is never exceeded and preserves the solution."""
    try:
        strict, strict_end = solve("sts_cfl_strict")
        loose, loose_end = solve(
            "sts_cfl_loose", f"time/sts_cfl_tolerance={TOLERANCE}"
        )
        strict_retries = [c for c in strict if c[2] == "retry"]
        loose_retries = [c for c in loose if c[2] == "retry"]
        print(f"checks {len(strict)} -> {len(loose)}, "
              f"retries {len(strict_retries)} -> {len(loose_retries)}")

        # Default: any excess is rejected and the step is halved.
        assert strict_retries, "the test problem no longer triggers a retry"
        for dt, bound, status, next_dt in strict:
            if status == "retry":
                assert dt > bound and next_dt <= 0.5 * dt * (1.0 + 1.0e-12)
            else:
                assert dt <= bound * (1.0 + 1.0e-12)
        # With a tolerance: only a larger excess is rejected, and the step barely shrinks.
        for dt, bound, status, next_dt in loose:
            if status == "retry":
                assert dt > bound * (1.0 + TOLERANCE)
                assert abs(next_dt / (0.99 * bound) - 1.0) < 1.0e-12
            else:
                assert dt <= bound * (1.0 + TOLERANCE) * (1.0 + 1.0e-12)
        assert any(dt > bound and status == "accepted" for dt, bound, status, _ in loose)
        assert len(loose_retries) < 0.2 * len(strict_retries)
        assert len(loose) < len(strict)

        # Exercise both sides of a positive tolerance in a single run.
        tol = 1.0e-4
        mixed, _ = solve("sts_cfl_mixed", f"time/sts_cfl_tolerance={tol}")
        assert any(status == "retry" for _, _, status, _ in mixed)
        assert any(dt > bound and status == "accepted" for dt, bound, status, _ in mixed)
        for dt, bound, status, next_dt in mixed:
            if status == "retry":
                assert dt > bound * (1.0 + tol)
                assert abs(next_dt / (0.99 * bound) - 1.0) < 1.0e-12
            else:
                assert dt <= bound * (1.0 + tol) * (1.0 + 1.0e-12)

        for name in ("1-KE", "2-KE", "1-ME", "2-ME", "tot-E"):
            change = abs(loose_end[name] / strict_end[name] - 1.0)
            print(f"{name}: relative change {change:.2e}")
            assert change < 1.0e-4, f"{name} changed by {change:.2e}"
    finally:
        testutils.cleanup()


def test_upper_endpoint():
    """The upper endpoint of the allowed interval is inclusive."""
    try:
        result = run("sts_cfl_endpoint", "time/sts_cfl_tolerance=0.05", "time/nlim=1")
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr
        assert "Terminating on cycle limit" in result.stdout
    finally:
        testutils.cleanup()


def test_invalid_tolerance():
    """Tolerances outside the allowed range are rejected."""
    for value in ("-0.001", "0.1", "nan"):
        result = run("sts_cfl_invalid", f"time/sts_cfl_tolerance={value}")
        assert result.returncode != 0
        assert "sts_cfl_tolerance must be between" in result.stdout + result.stderr
