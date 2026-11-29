#!/usr/bin/env python3
"""Compare the serial solver's output with Bilal's four saved sanity fields."""
import subprocess
import tempfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOLVER = PROJECT / "heat"
REFERENCE = PROJECT / "evidence" / "sanity"

CASES = [
    ("check1.bin", ["--case", "1", "--N", "2", "--steps", "2", "--r", "0.2"]),
    ("check2.bin", ["--case", "2", "--N", "2", "--steps", "2", "--r", "0.2"]),
    ("checkV.bin", ["--case", "V", "--N", "2", "--r", "0.2", "--T", "0.08"]),
    ("test.bin", ["--case", "2", "--N", "4", "--steps", "2"]),
]


def main():
    if not SOLVER.is_file():
        raise SystemExit("Build the serial solver with make before running this check.")

    with tempfile.TemporaryDirectory() as directory:
        for filename, options in CASES:
            field = Path(directory) / filename
            result = subprocess.run([SOLVER, *options, "--out", field],
                                    capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(f"FAIL {filename}: {result.stderr.strip()}")
            if field.read_bytes() != (REFERENCE / filename).read_bytes():
                raise SystemExit(f"FAIL {filename}: field differs from the reference")
            print(f"PASS {filename} matches the reference byte for byte")

    result = subprocess.run([SOLVER, "--case", "2", "--N", "2", "--steps", "1",
                             "--r", "0.26"], capture_output=True, text=True)
    if result.returncode <= 0 or "0.25" not in result.stderr:
        raise SystemExit("FAIL expected a rejection explaining the 0.25 stability limit")
    print("PASS the solver rejected r=0.26 and reported the stability limit")


if __name__ == "__main__":
    main()
