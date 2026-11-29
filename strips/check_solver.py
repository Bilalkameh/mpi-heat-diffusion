#!/usr/bin/env python3
"""Check serial/strip field files and summaries on one architecture."""
import argparse
import math
import os
from pathlib import Path
import shlex
import subprocess
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(args):
    argv = [str(x) for x in args]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"timed out: {shlex.join(argv)}") from exc
    require(proc.returncode == 0, f"{shlex.join(argv)} exited {proc.returncode}\n"
                                  f"{proc.stderr}{proc.stdout}")
    return proc.stdout


def summary(output, decomp, p):
    lines = [line for line in output.splitlines() if line.startswith("decomp=")]
    require(len(lines) == 1, f"expected one summary, got {lines!r}")
    fields = dict(word.split("=", 1) for word in lines[0].split())
    require(fields["decomp"] == decomp and int(fields["P"]) == p, lines[0])
    return fields


def check_values(ref, got):
    for key in ("case", "N", "steps"):
        require(got[key] == ref[key], f"{key}: got {got[key]}, expected {ref[key]}")
    for key in ("r_requested", "r_actual", "dt", "final_time"):
        require(float(got[key]) == float(ref[key]), f"{key}: {got[key]} != {ref[key]}")
    if ref["case"] == "V":
        for key in ("err_inf", "err_l2_h"):
            require(float(got[key]) == float(ref[key]),
                    f"{key}: {got[key]} differs from {ref[key]}")
    total, comp, comm = (float(got[k]) for k in ("t_total", "t_comp", "t_comm"))
    require(all(math.isfinite(t) and t >= 0 for t in (total, comp, comm)),
            f"invalid times: {total}, {comp}, {comm}")
    # Each maximum fits within the loop maximum. They can come from different ranks.
    require(max(comp, comm) <= total + max(1e-12, total * 1e-9),
            f"component time exceeds total: {total}, {comp}, {comm}")
    if int(got["steps"]) == 0:
        require(comm == comp == 0, "expected zero accumulated times for zero steps")


def compare_fields(expected, actual):
    try:
        run(["cmp", expected, actual])
    except ValueError as exc:
        if actual.is_file() and actual.stat().st_size == expected.stat().st_size:
            ref = struct.iter_unpack("<d", expected.read_bytes())
            got = struct.iter_unpack("<d", actual.read_bytes())
            difference = max(abs(a - b) for (a,), (b,) in zip(ref, got))
            raise ValueError(f"{exc}\nmax_abs_difference={difference:.17g}") from exc
        raise


def trials():
    for n in (8, 9):
        for p in (1, 2, 3, 4):
            yield 6, n, p, "2", "--steps", "1"
            yield 7, n, p, "V", "--steps", "6"
    yield 6, 4, 3, "V", "--steps", "1"       # one owned row per rank
    yield 6, 2, 4, "1", "--steps", "1"       # trailing empty ranks
    yield 7, 1, 3, "2", "--steps", "3"       # boundary-only grid
    yield 7, 2, 4, "1", "--steps", "5"
    yield 7, 8, 3, "2", "--steps", "0"
    yield 7, 8, 3, "2", "--steps", "7"       # odd number of buffer swaps
    yield 7, 8, 3, "V", "--T", "0.012"       # rounded step count, adjusted dt
    yield 7, 8, 2, "V", "--T", "0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", type=Path, default=ROOT / "step-7" / "heat",
                        help="Part 1 executable to use as the serial reference")
    serial = parser.parse_args().serial.expanduser().resolve()
    launcher = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
    require(launcher, "MPIEXEC must name an MPI launcher")
    with tempfile.TemporaryDirectory() as folder:
        ref_file, new_file = (Path(folder) / name for name in ("serial.bin", "strips.bin"))
        for stage, n, p, case, mode, amount in trials():
            options = ["--case", case, "--N", str(n), "--r", "0.2", mode, amount]
            label = f"step {stage}, N={n}, P={p}, case={case}, {mode} {amount}"
            try:
                ref_file.unlink(missing_ok=True)
                new_file.unlink(missing_ok=True)
                ref = summary(run([serial, "--decomp", "serial", *options, "--out", ref_file]),
                              "serial", 1)
                binary = ROOT / f"step-{stage}" / "heat"
                got = summary(run([*launcher, "-np", str(p), binary, "--decomp", "strips",
                                   *options, "--out", new_file]), "strips", p)
                require(ref_file.stat().st_size == 8 * (n + 1) ** 2, "wrong serial field size")
                compare_fields(ref_file, new_file)
                if (n, case, mode, amount) == (2, "1", "--steps", "1"):
                    known = (1., 1., 1., 1., 4 * 0.2, 1., 1., 1., 1.)
                    require(struct.unpack("<9d", new_file.read_bytes()) == known,
                            "hand check failed: expected center 0.8 and all eight boundaries 1")
                if case == "V" and mode == "--T" and amount == "0":
                    require(float(got["err_inf"]) == float(got["err_l2_h"]) == 0,
                            "Case V at its initial time must have zero error")
                check_values(ref, got)
            except (ValueError, KeyError, OSError) as exc:
                raise ValueError(f"{label}: {exc}") from exc
            print(f"PASS {label}")
    print("PASS all serial/strip comparisons")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"FAIL: {error}")
