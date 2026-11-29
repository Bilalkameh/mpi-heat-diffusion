#!/usr/bin/env python3
"""Validate the Step 7 heat solver from the heat_mpi_time_loop directory on heat-hady."""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import shlex
import socket
import struct
import subprocess
import sys
import tempfile


# Each MPI rank records its placement, then becomes the solver in the same process.
RANK_WRAPPER = '''
host=$(hostname -s) || exit 1
arch=$(uname -m) || exit 1
printf 'C2_RANK %s %s %s\\n' "$OMPI_COMM_WORLD_RANK" "$host" "$arch"
if [ "$OMPI_COMM_WORLD_RANK" = 0 ] && [ "$host" != "$1" ]; then
    echo "rank 0 must run on the launching VM for local output" >&2
    exit 1
fi
shift
exec "$@"
'''


def execute(command, log, timeout):
    print("$", shlex.join(map(str, command)), file=log, flush=True)
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout)
    print(result.stdout, file=log, end="", flush=True)
    print(f"[exit {result.returncode}]", file=log, flush=True)
    return result


def solver(command, log, timeout, mode, p):
    result = execute(command, log, timeout)
    if result.returncode:
        raise ValueError(f"{mode} exited {result.returncode}. See commands.log")
    lines = [s for s in result.stdout.splitlines() if s.startswith("decomp=")]
    if len(lines) != 1:
        raise ValueError(f"expected one solver summary, found {len(lines)}")
    fields = dict(item.split("=", 1) for item in lines[0].split())
    if fields["decomp"] != mode or int(fields["P"]) != p:
        raise ValueError(f"unexpected solver summary: {lines[0]}")
    total, comp, comm = [float(fields[key]) for key in ("t_total", "t_comp", "t_comm")]
    if not all(math.isfinite(t) and t >= 0 for t in (total, comp, comm)):
        raise ValueError(f"invalid timing: {lines[0]}")
    if max(comp, comm) > total + max(1e-12, total * 1e-9):
        raise ValueError(f"a phase time exceeds the entire loop: {lines[0]}")
    return fields, result.stdout


def placement(output, p, expected_hosts):
    ranks = {}
    for line in output.splitlines():
        if line.startswith("C2_RANK "):
            _, k, host, arch = line.split()
            k = int(k)
            if k in ranks:
                raise ValueError(f"duplicate placement for rank {k}")
            ranks[k] = host, arch
    hosts = {host for host, arch in ranks.values()}
    if ranks.keys() != set(range(p)) or hosts != expected_hosts:
        raise ValueError(f"expected {p} ranks on {sorted(expected_hosts)}, saw {ranks}")
    return ranks


def maximum_difference(ref, got):
    # Test grids are small and have already been length-checked.
    a = struct.iter_unpack("<d", ref.read_bytes())
    b = struct.iter_unpack("<d", got.read_bytes())
    maximum = 0.0
    for (x,), (y,) in zip(a, b):
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("a field contains a non-finite temperature")
        maximum = max(maximum, abs(x - y))
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("both", "local", "cluster"), default="both")
    parser.add_argument("--peer", default="heat-ali", help="second VM's short hostname")
    parser.add_argument("--ranks", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--serial", type=Path, default=Path("../solver/heat"))
    parser.add_argument("--solver", type=Path, default=Path("step-7/heat"))
    parser.add_argument("--timeout", type=int, default=90, help="seconds per command")
    args = parser.parse_args()
    here = socket.gethostname().split(".")[0]
    if args.scope != "local" and args.peer == here:
        parser.error("--peer must identify a second VM")
    if args.scope == "cluster" and max(args.ranks) < 2:
        parser.error("a two-VM run requires at least two ranks")
    serial, strips = args.serial.resolve(strict=True), args.solver.resolve(strict=True)
    scopes = ["local", "cluster"] if args.scope == "both" else [args.scope]
    results = Path.cwd() / "results"
    results.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(tempfile.mkdtemp(prefix=f"c2-{stamp}-", dir=results))
    print(f"Evidence: {folder}", flush=True)
    failures = mixed_diffs = runs = 0
    with (folder / "commands.log").open("w") as log, (folder / "timings.csv").open("w", newline="") as table:
        rows = csv.writer(table)
        rows.writerow(["scope", "case", "N", "r", "steps", "P", "rank_host_arch", "cmp_exit",
                       "result", "max_abs_difference", "t_total", "t_comp", "t_comm", "serial_t_total"])
        references = {}
        for scope in scopes:
            for case, n in [("2", 8), ("2", 9), ("V", 16)]:
                opts = ["--case", case, "--N", str(n), "--r", "0.2", "--steps", "10"]
                ref = folder / f"serial-{case}-N{n}.bin"
                if (case, n) not in references:
                    references[case, n], _ = solver([serial, "--decomp", "serial", *opts, "--out", ref],
                                                      log, args.timeout, "serial", 1)
                serial_info = references[case, n]
                for p in sorted(set(args.ranks)):
                    if scope == "cluster" and p == 1:
                        continue
                    hosts = {here} if scope == "local" else {here, args.peer}
                    slots = f"{here}:4" if scope == "local" else f"{here}:2,{args.peer}:2"
                    cmd = ["mpirun", "-np", str(p), "--host", slots, "--map-by", "node", "--bind-to", "none"]
                    if scope == "cluster":
                        cmd += ["--mca", "oob_tcp_if_include", "tailscale0",
                                "--mca", "btl_tcp_if_include", "tailscale0", "--mca", "btl", "tcp,self"]
                    got = folder / f"{scope}-{case}-N{n}-P{p}.bin"
                    cmd += ["/bin/sh", "-c", RANK_WRAPPER, "sh", here, strips,
                            "--decomp", "strips", *opts, "--out", got]
                    info, text = solver(cmd, log, args.timeout, "strips", p)
                    ranks = placement(text, p, hosts)
                    for key in ("case", "N", "steps", "r_requested", "r_actual", "dt", "final_time"):
                        if info[key] != serial_info[key]:
                            raise ValueError(f"{key} differs from the serial reference")
                    size = 8 * (n + 1) ** 2
                    if ref.stat().st_size != size or got.stat().st_size != size:
                        raise ValueError(f"expected {size} bytes in both fields")
                    cmp_rc = execute(["cmp", ref, got], log, args.timeout).returncode
                    if cmp_rc not in (0, 1):
                        raise ValueError(f"cmp failed with exit {cmp_rc}")
                    different_arch = len({a for h, a in ranks.values()}) > 1
                    difference = maximum_difference(ref, got)
                    label = "IDENTICAL"
                    if cmp_rc:
                        label = "MIXED-DIFF" if different_arch else "FAIL"
                    failures += label == "FAIL"
                    mixed_diffs += label == "MIXED-DIFF"
                    runs += 1
                    where = " ".join(f"{k}={h}/{a}" for k, (h, a) in sorted(ranks.items()))
                    rows.writerow([scope, case, n, "0.2", 10, p, where, cmp_rc, label, difference,
                                   info["t_total"], info["t_comp"], info["t_comm"], serial_info["t_total"]])
                    table.flush()
                    print(f"{label} {scope} case={case} N={n} P={p} cmp={cmp_rc} max_diff={difference:.5g}", flush=True)
    print(f"Completed {runs} comparisons: {runs-failures-mixed_diffs} byte-identical, "
          f"{mixed_diffs} mixed-architecture differences, {failures} same-architecture failures.")
    return int(failures != 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"INCOMPLETE: {exc}")
