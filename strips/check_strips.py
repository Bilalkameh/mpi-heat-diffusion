#!/usr/bin/env python3
"""Compare the two strip checkpoints with the serial initial field on tiny grids."""
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
GRIDS = [(8, 1), (8, 2), (8, 3), (7, 3), (4, 3), (2, 3), (1, 3)]


def run(args):
    try:
        proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, timeout=30)
    except subprocess.TimeoutExpired:
        raise ValueError(f"timed out after 30 s: {shlex.join(map(str, args))}")
    if proc.returncode:
        raise ValueError(f"{shlex.join(map(str, args))} exited {proc.returncode}\n"
                         f"{proc.stdout}{proc.stderr}")
    return proc.stdout


def check(condition, message):
    if not condition:
        raise ValueError(message)


def layout(n, p):
    # Build the global row lists independently of the solver's first/last formula.
    count, extra = divmod(n - 1, p)
    first = 1
    for rank in range(p):
        size = count + int(rank < extra)
        yield rank, size, first, first + size - 1
        first += size


def parse_dump(output):
    headers, rows = {}, {}
    for line in output.splitlines():
        if not line.startswith("rank="):
            continue
        fields = dict(word.split("=", 1) for word in line.split())
        rank = int(fields["rank"])
        if "local_rows" in fields:
            check(rank not in headers, f"duplicate header for rank {rank}")
            headers[rank] = fields
        elif "buffer" in fields:
            key = rank, fields["buffer"], int(fields["local"])
            check(key not in rows, f"duplicate row {key}")
            rows[key] = int(fields["global"]), fields["values"].split(",")
        else:
            raise ValueError(f"unexpected dump line: {line}")
    return headers, rows


def check_dump(output, stage, n, p, reference):
    headers, rows = parse_dump(output)
    check(set(headers) == set(range(p)), f"header ranks: {sorted(headers)}")
    expected_keys = set()
    for rank, count, first, last in layout(n, p):
        header = headers[rank]
        actual = tuple(int(header[k]) for k in ("P", "N", "local_rows", "first", "last"))
        check(actual == (p, n, count, first, last), f"incorrect ownership: {header}")
        below = str(rank - 1) if count and first > 1 else "null"
        above = str(rank + 1) if count and last < n - 1 else "null"
        check((header["below"], header["above"]) == (below, above),
              f"incorrect neighbors: {header}")
        if not count:
            continue
        for local in range(count + 2):
            global_row = first - 1 + local
            internal_ghost = (local in (0, count + 1) and 0 < global_row < n)
            for buffer in ("current", "next"):
                key = rank, buffer, local
                expected_keys.add(key)
                check(key in rows, f"missing row {key}")
                reported, values = rows[key]
                check(reported == global_row, f"{key}: global {reported}, expected {global_row}")
                check(len(values) == n + 1, f"{key}: got {len(values)} values, expected {n + 1}")
                for col, token in enumerate(values):
                    value = float(token)
                    if internal_ghost and (stage == 4 or buffer == "next"):
                        check(math.isnan(value), f"{key}, col {col}: expected NaN, got {token}")
                    else:
                        offset = 8 * (global_row * (n + 1) + col)
                        expected = reference[offset:offset + 8]
                        check(struct.pack("<d", value) == expected,
                              f"{key}, col {col}: got {token}, "
                              f"expected {struct.unpack('<d', expected)[0]:.17g}")
    check(set(rows) == expected_keys, f"unexpected rows: {sorted(set(rows) - expected_keys)}")


def main():
    launcher = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
    check(launcher, "MPIEXEC must name an MPI launcher")
    solvers = {s: ROOT / f"step-{s}" / "heat" for s in (4, 5)}
    for path in solvers.values():
        check(os.access(path, os.X_OK), f"build {path} before running this check")
    with tempfile.TemporaryDirectory() as temp:
        field = Path(temp) / "serial.bin"
        references = {}
        for n, p in GRIDS:
            for case in ("1", "2", "V"):
                options = ["--N", str(n), "--case", case, "--steps", "0"]
                if (n, case) not in references:
                    field.unlink(missing_ok=True)
                    run([solvers[4], "--decomp", "serial", *options, "--out", field])
                    raw = field.read_bytes()
                    check(len(raw) == 8 * (n + 1) ** 2, f"wrong serial file size: N={n} case={case}")
                    references[n, case] = raw
                for stage, solver in solvers.items():
                    output = run([*launcher, "-np", str(p), solver, "--decomp", "strips",
                                  *options, "--dump-strips"])
                    try:
                        check_dump(output, stage, n, p, references[n, case])
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"step {stage}, N={n}, P={p}, case={case}: {exc}") from exc
            output = run([*launcher, "-np", str(p), solvers[5], "--decomp", "strips",
                          "--N", str(n), "--case", "2", "--steps", "0", "--check-halo"])
            markers = sorted(line for line in output.splitlines() if "marker=" in line)
            expected = sorted(f"rank={rank} marker=PASS" for rank in range(p))
            check(markers == expected, f"N={n}, P={p}: expected {expected}, got {markers}")
            print(f"PASS N={n} P={p}: steps 4 and 5, cases 1/2/V, marker exchange")
    print("PASS all strip initialization and halo checks")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"FAIL: {error}")
