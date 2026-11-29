#!/usr/bin/env python3
"""Part 4 MPI heat diffusion benchmarks for the heat-hady/bilal/ali cluster.

From the unpacked part3_final.zip on heat-hady, use pilot or run. Resume by
running the same command with the same --out. report regenerates plots from
saved measurements without using the cluster. Install Matplotlib on the
launcher for plotting. Benchmark runs use Case 2, no field I/O, and one MPI
job at a time. Keep the laptops powered and record Wi-Fi/relay/load in --notes.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import shlex
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Exact native builds and observed rank placement for the three Ubuntu VMs.

_P4_SLOTS = {"heat-hady": 4, "heat-bilal": 4, "heat-ali": 2}
_P4_HASHES = {
    "main.cpp": "95d77c1ed26d0948f498cb2dc6827038774a57facbb8794d48b61a23632bdb83",
    "Makefile": "d6a28b17c0007de956340ac13959b6cd953091cf23ddcd11a86222c50e217beb",
    "phase4_package.sha256": "2dc25d8b1c5c2e86a9cdd4d1223ff7636648ec0e696e909814b7ac49a7afb60d",
}
_P4_SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2"]
_P4_NATIVE = {}

def _p4_exec(argv, log, timeout):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    with log.open("a", encoding="utf-8") as raw:
        print("$", shlex.join(argv), file=raw, flush=True)
        started = time.monotonic()
        proc = subprocess.Popen(argv, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        interrupted = None
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            interrupted = exc
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
        elapsed = time.monotonic() - started
        stdout = stdout.decode("utf-8", errors="replace")
        stderr = stderr.decode("utf-8", errors="replace")
        print("[stdout]\n" + stdout + "[stderr]\n" + stderr, file=raw)
        print(f"[exit={proc.returncode} wall_s={elapsed:.9g} interrupted={type(interrupted).__name__}]", file=raw)
        if isinstance(interrupted, KeyboardInterrupt):
            raise interrupted
        if interrupted:
            raise RuntimeError(f"timeout after {timeout:g}s; see {log}")
        if proc.returncode:
            raise RuntimeError(f"exit {proc.returncode}; see {log}\n{stderr[-700:]}")
        return stdout, elapsed

def _p4_at(host, argv):
    return argv if host == "heat-hady" else [*_P4_SSH, host, shlex.join(argv)]

# Executed via python3 -c on the machine whose native executable will be used.
_P4_PROBE = r"""
import fcntl, hashlib, json, os, platform, shlex, shutil, subprocess, sys, tempfile
from pathlib import Path
root, machine, capacity, expected, hosts, ssh = sys.argv[1:]
root, expected, hosts, ssh = Path(root), json.loads(expected), json.loads(hosts), json.loads(ssh)
env = dict(PATH=os.environ.get("PATH", os.defpath), HOME=os.path.expanduser("~"), LANG="C", LC_ALL="C")
if "SSH_AUTH_SOCK" in os.environ:
    env["SSH_AUTH_SOCK"] = os.environ["SSH_AUTH_SOCK"]
def run(args, limit=20):
    return subprocess.check_output(args, text=True, env=env, timeout=limit).strip()
def digest(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()
def check(ok, message):
    if not ok: raise SystemExit(machine + ": " + message)
check(run(["hostname", "-s"]) == machine, "unexpected hostname")
check(platform.system() == "Linux", "expected Linux project VM")
cpus = len(os.sched_getaffinity(0))
check(cpus >= int(capacity), "insufficient CPU slots")
run(["ip", "link", "show", "dev", "tailscale0"])
for peer in hosts:
    if peer == machine: continue
    addr = run(["getent", "ahostsv4", peer]).split()[0]
    route = run(["ip", "-4", "route", "get", addr]).split()
    check(any(route[i:i+2] == ["dev", "tailscale0"] for i in range(len(route)-1)),
          "route to " + peer + " does not use tailscale0")
    check(run([*ssh, peer, "hostname -s"]) == peer, "wrong SSH endpoint for " + peer)
for name, value in expected.items():
    check(digest(root/name) == value, "archive checksum mismatch: " + str(root/name))
includes = (root/"phase4_package.sha256").read_text().splitlines()
check(any(l.split() == [expected["main.cpp"], "main.cpp"] for l in includes), "source missing from package manifest")
compiler = shlex.split(run(["mpic++", "--showme:command"]))
check(bool(compiler), "empty MPI compiler command")
cc = shutil.which(compiler[0], path=env["PATH"])
check(cc is not None, "cannot resolve compiler " + compiler[0])
mpi = run(["mpirun", "--version"]).splitlines()[0]
check("Open MPI" in mpi or "OpenRTE" in mpi, "Open MPI launcher required by the project")
flags = "-std=c++17 -O2 -ffp-contract=off"
data = dict(host=machine, arch=platform.machine(), slots=int(capacity), cpus=cpus,
            os=platform.release(), source_sha256=expected["main.cpp"], makefile_sha256=expected["Makefile"],
            manifest_sha256=expected["phase4_package.sha256"], compiler=run(compiler+["--version"]).splitlines()[0],
            compiler_sha256=digest(cc), mpi_version=mpi, compile_flags=flags,
            mpi_compile_flags=run(["mpic++","--showme:compile"]), link_flags=run(["mpic++","--showme:link"]),
            mpi_info_sha256=digest(shutil.which("mpirun",path=env["PATH"])),
            mpi_wrapper_sha256=digest(shutil.which("mpic++",path=env["PATH"])))
key = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
cache = root / ".part4-build" / machine
cache.mkdir(mode=0o700, parents=True, exist_ok=True)
target = cache / key
with (cache / "build.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            work = Path(stage)/"build"
            work.mkdir()
            for name in ("main.cpp", "Makefile"):
                shutil.copyfile(root/name, work/name)
                check(digest(work/name) == expected[name], "source changed during preflight")
            subprocess.run(["make", "-B", "heat"], cwd=work, env=env, check=True, stdout=sys.stderr)
            (work/"heat.sha256").write_text(digest(work/"heat")+"\n")
            os.rename(work,target)
    exe = target/"heat"
    for item in ("main.cpp","Makefile"):
        check(digest(target/item) == expected[item], "cached source mismatch; inspect " + str(target))
    actual = digest(exe)
    check(actual == (target/"heat.sha256").read_text().strip(), "cached binary mismatch; inspect " + str(target))
    linked = {}
    for line in run(["ldd",str(exe)]).splitlines():
        cols = line.split()
        if len(cols) >= 3 and cols[1] == "=>" and cols[0].startswith(("libmpi","libopen-rte","libopen-pal")):
            check(cols[2].startswith("/"), "unresolved MPI library: "+line)
            linked[cols[0]] = digest(cols[2])
    check(any(k.startswith("libmpi.") for k in linked), "missing linked MPI library")
data.update(executable=str(exe), executable_sha256=actual, linked_mpi_sha256=linked)
print(json.dumps(data, sort_keys=True))
"""

def preflight(root: Path, out: Path, timeout: float) -> dict:
    root = Path(root).resolve()
    if socket.gethostname().split(".")[0] != "heat-hady":
        raise RuntimeError("Run this script on heat-hady (the MPI launch and rank-0 output VM).")
    _P4_NATIVE.clear()
    checked = {}
    for host, slots in _P4_SLOTS.items():
        # A remote timeout also bounds builds if the controlling SSH connection drops.
        argv = ["timeout", "-k", "5", str(max(1, math.ceil(timeout))), "python3", "-c",
                _P4_PROBE, str(root), host, str(slots), json.dumps(_P4_HASHES),
                json.dumps(list(_P4_SLOTS)), json.dumps(_P4_SSH)]
        text, _ = _p4_exec(_p4_at(host, argv), Path(out)/"preflight.log", timeout)
        checked[host] = json.loads(text)
    if len({v["mpi_version"] for v in checked.values()}) != 1:
        raise RuntimeError("Open MPI launcher versions differ across VMs; see preflight.log")
    _P4_NATIVE.update(checked)
    return checked

def _p4_order(hostfile, p, mapping):
    parsed = []
    for line in Path(hostfile).read_text().splitlines():
        words = line.partition("#")[0].split()
        if not words: continue
        options = dict(w.split("=", 1) for w in words[1:])
        count = int(options.get("slots", 0))
        if set(options) - {"slots","max_slots"} or int(options.get("max_slots", count)) != count:
            raise ValueError(f"unexpected hostfile options: {line}")
        parsed.append((words[0], count))
    if parsed != list(_P4_SLOTS.items()):
        raise ValueError("hostfile must list heat-hady slots=4, heat-bilal slots=4, heat-ali slots=2 in this order")
    if not 1 <= p <= sum(_P4_SLOTS.values()):
        raise ValueError(f"P={p} exceeds or falls outside the allocation")
    if mapping == "slot":
        return [h for h, c in parsed for _ in range(c)][:p]
    if mapping == "node":
        return [h for i in range(max(_P4_SLOTS.values())) for h,c in parsed if i < c][:p]
    raise ValueError(f"unknown mapping: {mapping}")

def launch(root: Path, hostfile: Path, mode: str, n: int, p: int, mapping: str, steps: int,
           serial_host: str, timeout: float, log: Path, field=None) -> dict:
    if _P4_NATIVE.keys() != _P4_SLOTS.keys():
        raise RuntimeError("preflight must complete before a launch")
    if mode not in {"serial","strips","blocks"} or n < 2 or steps < 0:
        raise ValueError("invalid solver arguments")
    if mode == "serial":
        if p != 1 or serial_host not in _P4_SLOTS:
            raise ValueError("serial requires P=1 and one project VM")
        expected = [serial_host]
    else:
        expected = _p4_order(hostfile, p, mapping)
    # Resolve the native binary on the executing host and emit rank placement in
    # the SAME launch used for timing. File writes, if requested, occur on Hady.
    choices = "\n".join(f"{h}) exe={shlex.quote(meta['executable'])} ;;"
                        for h, meta in _P4_NATIVE.items())
    wrapper = ('set -eu\nhost=$(hostname -s)\nrank=${OMPI_COMM_WORLD_RANK:-0}\n'
               'printf "P4_RANK %s %s\\n" "$rank" "$host"\ncase "$host" in\n' +
               choices + '\n*) exit 79 ;;\nesac\n')
    args = ["--decomp", mode, "--case", "2", "--N", str(n), "--r", "0.24", "--steps", str(steps)]
    published = None
    temp_field = None
    if field is not None:
        if expected[0] != "heat-hady": raise ValueError("field output requires rank 0 on heat-hady")
        wrapper += 'if [ "$rank" = 0 ] && [ "$host" != heat-hady ]; then exit 79; fi\n'
        published = Path(field).resolve()
        published.parent.mkdir(parents=True, exist_ok=True)
        temp_field = published.with_name("." + published.name + "." + uuid.uuid4().hex)
        args += ["--out", str(temp_field)]
    limit = str(max(1, math.ceil(timeout)))
    wrapper += 'exec timeout -k 5 ' + limit + ' "$exe" "$@"'
    command = ["/bin/sh", "-c", wrapper, "rank-wrapper", *args]
    if mode == "serial":
        command = _p4_at(serial_host, command)
    else:
        command = ["mpirun", "-np", str(p), "--hostfile", str(Path(hostfile).resolve()),
                   "--wdir", str(Path(root).resolve()), "--nooversubscribe",
                   "--map-by", mapping, "--rank-by", mapping, "--bind-to", "none",
                   "--mca", "plm_rsh_agent", shlex.join(_P4_SSH),
                   "--mca", "oob_tcp_if_include", "tailscale0", "--mca", "pml", "ob1",
                   "--mca", "btl", "vader,tcp,self", "--mca", "btl_tcp_if_include", "tailscale0", *command]
    try:
        text, wall = _p4_exec(command, log, timeout)
        ran = {}
        summaries = []
        for line in text.splitlines():
            if line.startswith("P4_RANK "):
                _, r, h = line.split()
                rank = int(r)
                if rank in ran: raise RuntimeError(f"duplicate rank {rank}; see {log}")
                ran[rank] = h
            if line.startswith("decomp="):
                summaries.append(dict(word.split("=", 1) for word in line.split()))
        if ran != dict(enumerate(expected)) or len(summaries) != 1:
            raise RuntimeError(f"unexpected placement or summary count; ranks={ran}, expected={expected}; see {log}")
        fields = summaries[0]
        if (fields["decomp"], fields["case"], int(fields["N"]), int(fields["P"]), int(fields["steps"]),
            float(fields["r_requested"]),float(fields["r_actual"])) != (mode,"2",n,p,steps,0.24,0.24):
            raise RuntimeError(f"solver summary disagrees with command; see {log}")
        times = {key:float(fields[key]) for key in ("t_total","t_comp","t_comm")}
        if any(not math.isfinite(t) or t < 0 for t in times.values()) or (steps and times["t_total"] <= 0):
            raise RuntimeError(f"invalid timing data; see {log}")
        if mode == "serial" and times["t_comm"] != 0:
            raise RuntimeError(f"invalid serial communication time; see {log}")
        if temp_field is not None:
            if temp_field.stat().st_size != (n+1)**2*8:
                raise RuntimeError(f"unexpected field size; see {log}")
            os.replace(temp_field, published)
        return {"hosts":";".join(ran[i] for i in range(p)), "n":n, "p":p, "steps":steps,
                "mode":mode, "case":fields["case"], "r":float(fields["r_actual"]), "wall":wall, **times}
    finally:
        if temp_field is not None:
            temp_field.unlink(missing_ok=True)

# Part 4 model. All times below are seconds and payloads are bytes.


def fit_network(network_dir: Path) -> dict:
    """Reproduce the two-regime fit in Part 3's predict_block_communication.py."""
    pairs = {
        "same-host": "hady-local.csv",
        "heat-bilal|heat-hady": "hady-bilal.csv",
        "heat-ali|heat-hady": "hady-ali.csv",
        "heat-ali|heat-bilal": "bilal-ali-run2.csv",
    }
    fits = {}
    for filename in [*pairs.values(), "bilal-ali.csv"]:
        path = Path(network_dir) / filename
        sizes, one_way = [], []
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                size, reps = int(row["bytes"]), int(row["reps"])
                rtt, one = float(row["roundtrip_s"]), float(row["oneway_s"])
                if (reps <= 0 or not math.isfinite(rtt) or not math.isfinite(one)
                        or one <= 0 or rtt <= 0 or not math.isclose(2 * one, rtt, rel_tol=1e-7)):
                    raise ValueError(f"Invalid one-way/round-trip measurement: {path} at {size} bytes")
                sizes.append(size)
                one_way.append(one)
        if sizes != [2**k for k in range(3, 25)]:
            raise ValueError(f"Expected one row per power of two from 8 B through 16 MiB: {path}")
        latency = statistics.median(t for size, t in zip(sizes, one_way) if size <= 128)
        large = [(size, t) for size, t in zip(sizes, one_way) if size >= 2**20]
        seconds_per_byte = sum(size * (t - latency) for size, t in large) / sum(size**2 for size, _ in large)
        if not math.isfinite(seconds_per_byte) or seconds_per_byte <= 0:
            raise ValueError(f"Nonpositive or nonfinite bandwidth fit: {path}")
        fits[filename] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "latency_s": latency,
            "seconds_per_byte": seconds_per_byte,
            "bandwidth_bytes_per_s": 1 / seconds_per_byte,
        }
    return {
        "files": fits,
        "selected": pairs,
        "assumptions": [
            "Symmetric one-way link model: latency + payload_bytes * seconds_per_byte. "
            "Small-message latency is the median through 128 B. The large-message slope is a "
            "least-squares fit from 1 MiB upward with that latency fixed.",
            "The Hady same-VM measurement is a proxy for all intra-VM traffic. "
            "The default Ali/Bilal link uses the repeat, bilal-ali-run2.csv. The original "
            "bilal-ali.csv is retained as a separately fitted observation of link variability.",
            "Each axis uses two successive Sendrecv calls. In each call the simultaneous send "
            "and receive cost the larger one-way link time. A missing peer costs zero. "
            "Blocks exchange rows before columns. Each rank's work and exchange times add; "
            "the maximum rank time estimates the step.",
            "Each rank uses its VM's serial seconds per updated cell at an equivalent square "
            "grid size (1 + square root of owned cell count). Interpolate linearly in log N "
            "between measured sizes and clamp outside that range. This approximates cache "
            "effects and omits shared memory bandwidth contention, strided datatype overhead, "
            "MPI software overhead, and synchronization delays between ranks.",
            "The 1 microsecond interconnect scenario changes inter-VM latency only. "
            "It preserves measured bandwidth, host compute rates, placement, and intra-VM costs.",
        ],
    }


def _model_cell_time(samples: dict, n: float) -> float:
    """Interpolate a host's seconds/cell/step between serial benchmark sizes."""
    points = sorted((int(size), float(value)) for size, value in samples.items())
    if not points or any(k <= 0 or not math.isfinite(t) or t <= 0 for k, t in points):
        raise ValueError("The model needs finite positive serial compute rates")
    for (lo, t_lo), (hi, t_hi) in zip(points, points[1:]):
        if lo <= n <= hi:
            fraction = math.log(n / lo) / math.log(hi / lo)
            return t_lo + fraction * (t_hi - t_lo)
    return points[0][1] if n <= points[0][0] else points[-1][1]


def model_step(n: int, mode: str, hosts: list[str], rates: dict, links: dict,
               latency_override=None) -> float:
    """Estimate wall seconds per step using VM names in observed MPI world-rank order."""
    if not hosts or n < 1 or mode not in ("serial", "strips", "blocks"):
        raise ValueError("Expected N >= 1, a nonempty rank map, and serial, strips or blocks")
    if latency_override is not None and (not math.isfinite(latency_override) or latency_override < 0):
        raise ValueError("latency_override must be finite and nonnegative (seconds)")
    p, interior = len(hosts), n - 1
    if mode == "serial":
        return interior**2 * _model_cell_time(rates[hosts[0]], n)

    if mode == "blocks":
        py = math.isqrt(p)
        while p % py:
            py -= 1
        px = p // py
        if max(px, py) > interior:
            raise ValueError(f"Empty blocks for N={n}, P={p}")
    else:
        px, py = 1, p

    def owned(parts, coord):
        base, extra = divmod(interior, parts)
        return base + int(coord < extra)

    def one_way(host, peer_rank, byte_count):
        peer = hosts[peer_rank]
        same_vm = peer == host
        # MPI_Get_processor_name may include a DNS suffix. Rates use the original names.
        name = host.lower().split(".")[0]
        peer_name = peer.lower().split(".")[0]
        key = "same-host" if same_vm else "|".join(sorted((name, peer_name)))
        fit = links["files"][links["selected"][key]]
        latency = fit["latency_s"] if same_vm or latency_override is None else latency_override
        return latency + byte_count * fit["seconds_per_byte"]

    slowest = 0.0
    for rank, host in enumerate(hosts):
        x, y = divmod(rank, py)  # MPI_Cart_create(reorder=0), dim 1 varies fastest.
        nx, ny = owned(px, x), owned(py, y)
        if not nx or not ny:
            continue  # The strip solver allows trailing empty ranks.
        work = nx * ny
        compute = work * _model_cell_time(rates[host], 1 + math.sqrt(work))
        row_bytes = 8 * (n + 1 if mode == "strips" else nx)
        row_links = []
        if y:
            row_links.append(one_way(host, rank - 1, row_bytes))
        if y + 1 < min(py, interior):
            row_links.append(one_way(host, rank + 1, row_bytes))
        column_links = []
        if x:
            column_links.append(one_way(host, rank - py, 8 * ny))
        if x + 1 < px:
            column_links.append(one_way(host, rank + py, 8 * ny))
        exchange = 2 * (max(row_links, default=0.0) + max(column_links, default=0.0))
        slowest = max(slowest, compute + exchange)
    return slowest

def report(out, rows, links, steps):
    """Summarize successful fixed-step trials. Preserve actual rank placement in every group."""
    import csv
    import math
    from collections import defaultdict
    from pathlib import Path
    from statistics import median

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if steps < 1:
        raise ValueError("Part 4 reports require a positive fixed step count")

    def write_csv(name, columns, data):
        with (out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)

    def ratio(a, b):
        return a / b if a is not None and b is not None and b > 0 else None

    def stats(record, key, values):
        values = [v for v in values if v is not None]
        record[key] = median(values) if values else None
        record[key + "_min"] = min(values) if values else None
        record[key + "_max"] = max(values) if values else None

    keys = ["study", "mode", "mapping", "hosts", "n", "p"]
    groups = defaultdict(list)
    trials = []
    for raw in rows:
        r = dict(raw)
        for key in ("n", "p"):
            r[key] = int(r[key])
        for key in ("t_total", "t_comp", "t_comm", "wall"):
            r[key] = float(r[key])
        r["halo_share"] = ratio(r["t_comm"], r["t_total"])
        trials.append(r)
        groups[tuple(r[k] for k in keys)].append(r)
    write_csv("halo_by_run.csv", keys + ["repeat", "t_total", "t_comm", "halo_share"], trials)
    times = ["t_total", "t_comp", "t_comm", "wall", "halo_share"]
    summaries = []
    rates = defaultdict(dict)
    serial = {}
    for config, group in sorted(groups.items()):
        r = dict(zip(keys, config))
        r["repeats"] = len(group)
        for key in times:
            stats(r, key, [g[key] for g in group])
        cells = (r["n"] - 1) ** 2
        r["updated_cells_per_rank"] = cells / r["p"]
        r["seconds_per_step"] = r["t_total"] / steps
        r["seconds_per_cell_step"] = ratio(r["seconds_per_step"], cells)
        if r["study"] == "serial":
            serial[r["hosts"], r["n"]] = r["t_total"]
            if r["seconds_per_cell_step"] is not None:
                rates[r["hosts"]][r["n"]] = r["seconds_per_cell_step"]
        summaries.append(r)

    def same_config(study, field):
        matching = defaultdict(list)
        for r in summaries:
            if r["study"] == study:
                matching[tuple(r[k] for k in field)].append(r)
        return matching

    weak = same_config("weak", ["mode", "mapping", "p"])
    for r in summaries:
        n, p = r["n"], r["p"]
        if r["study"] == "strong":
            t1 = serial.get(("heat-hady", n))
            r["hady_serial_seconds"] = t1
            r["speedup"] = ratio(t1, r["t_total"])
            r["efficiency"] = ratio(r["speedup"], p)
        elif r["study"] == "weak":
            baselines = weak[r["mode"], r["mapping"], 1]
            if len(baselines) == 1 and baselines[0]["hosts"] == r["hosts"].split(";")[0]:
                r["weak_time_ratio"] = ratio(r["t_total"], baselines[0]["t_total"])
        if r["study"] != "serial":
            hosts = r["hosts"].split(";")
            try:
                if len(hosts) != p or any(not rates.get(h) for h in hosts):
                    raise ValueError("missing rank placement or per-host serial rate")
                r["model_step_s"] = model_step(n, r["mode"], hosts, rates, links)
                r["model_1us_step_s"] = model_step(n, r["mode"], hosts, rates, links,
                                                  latency_override=1e-6)
                r["model_status"] = "ok"
            except (KeyError, ValueError) as error:
                r["model_status"] = f"unavailable: {error}"

    bounds = [name for key in times for name in (key, key + "_min", key + "_max")]
    write_csv("summary.csv", keys + ["repeats"] + bounds + [
        "updated_cells_per_rank", "seconds_per_step", "seconds_per_cell_step",
        "hady_serial_seconds", "speedup", "efficiency", "weak_time_ratio",
        "model_step_s", "model_1us_step_s", "model_status"], summaries)
    baseline_rows = [r for r in summaries if r["study"] == "serial"]
    write_csv("serial_rates.csv", ["hosts", "n", "repeats", "t_total", "t_total_min",
                                  "t_total_max", "seconds_per_step", "seconds_per_cell_step"],
              baseline_rows)

    strong = same_config("strong", ["mode", "n", "p", "mapping"])
    comparisons = []
    compare_keys = sorted({k[:3] for k in strong})
    for mode, n, p in compare_keys:
        node, slot = strong[mode, n, p, "node"], strong[mode, n, p, "slot"]
        c = dict(mode=mode, n=n, p=p)
        if len(node) != 1 or len(slot) != 1:
            c["status"] = "missing or ambiguous placement"
        else:
            a, b = node[0], slot[0]
            c.update(node_hosts=a["hosts"], slot_hosts=b["hosts"])
            if a["hosts"] == b["hosts"]:
                c["status"] = "identical rank placement"
            else:
                c["status"] = "comparable"
                for name, key in (("measured", "t_total"), ("model", "model_step_s"),
                                  ("model_1us", "model_1us_step_s")):
                    c[name] = ratio(a.get(key), b.get(key))
                c["repeat_ranges_overlap"] = (a["t_total_min"] <= b["t_total_max"]
                                              and b["t_total_min"] <= a["t_total_max"])
        comparisons.append(c)
    write_csv("placement_comparison.csv", ["mode", "n", "p", "status", "node_hosts", "slot_hosts",
                                           "measured", "model", "model_1us", "repeat_ranges_overlap"],
              comparisons)
    crossovers = []
    for mode, p in sorted({(c["mode"], c["p"]) for c in comparisons}):
        for metric in ("measured", "model", "model_1us"):
            points = [c for c in comparisons if (c["mode"], c["p"]) == (mode, p)
                      and c.get(metric) is not None]
            if points:
                faster = [c["n"] for c in points if c[metric] < 1]
                crossovers.append(dict(mode=mode, p=p, metric=metric,
                                       tested_n=";".join(str(c["n"]) for c in points),
                                       smallest_n_node_faster=min(faster, default=None)))
    write_csv("crossover.csv", ["mode", "p", "metric", "tested_n", "smallest_n_node_faster"],
              crossovers)
    if not summaries:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"strips": "#185c94", "blocks": "#ac4c15"}
    markers = {"node": "o", "slot": "s"}
    def fig_grid(nrows, ncols, title):
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(5.4*ncols, 3.1*nrows+.6),
                                 constrained_layout=True)
        fig.suptitle(title, fontweight="bold")
        return fig, axes

    def save(fig, stem):
        fig.savefig(out / (stem + ".png"), dpi=155, facecolor="white")
        plt.close(fig)

    def axes_style(ax, title, ylabel, ticks):
        ax.set(title=title, xlabel="MPI processes", ylabel=ylabel)
        ax.set_xticks(ticks)
        ax.grid(axis="y", alpha=.25)

    def lines(ax, points, xkey, value, label, *, marker, color, style="-", interval=None):
        points = sorted(((r[xkey], value(r), r) for r in points if value(r) is not None),
                        key=lambda item: item[0])
        if not points:
            return
        xs = [x for x, _, _ in points]
        # Replicate groups with different observed placement are distinct observations.
        if len(set(xs)) < len(xs):
            style = "None"
        ys = [y for _, y, _ in points]
        ax.plot(xs, ys, linestyle=style, marker=marker, markersize=4, color=color, label=label)
        if interval:
            for x, _, r in points:
                low, high = interval(r)
                if low is not None and high is not None:
                    ax.vlines(x, low, high, color=color, linewidth=1, alpha=.65)
        ax.margins(x=.08)

    def legend(ax):
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, loc="best")

    if baseline_rows:
        fig, axes = fig_grid(1, 2, "Serial baseline by VM")
        for ax, per_cell in zip(axes[0], (False, True)):
            for i, host in enumerate(sorted({r["hosts"] for r in baseline_rows})):
                data = [r for r in baseline_rows if r["hosts"] == host]
                def scale(r):
                    return (1e9 / steps / (r["n"] - 1)**2
                            if per_cell and r["n"] > 1 else (None if per_cell else 1/steps))
                available = [r for r in data if scale(r) is not None]
                lines(ax, available, "n", lambda r: r["t_total"]*scale(r), host,
                      marker="o", color=f"C{i%10}",
                      interval=lambda r: (r["t_total_min"]*scale(r), r["t_total_max"]*scale(r)))
            ax.set(xlabel="N (grid intervals per side)",
                   ylabel="ns / interior cell / step" if per_cell else "seconds / step")
            ax.set_xscale("log", base=2)
            ns = sorted({r["n"] for r in baseline_rows})
            ax.set_xticks(ns, labels=[str(n) for n in ns])
            if not per_cell and all(r["t_total_min"] > 0 for r in baseline_rows):
                ax.set_yscale("log")
            ax.grid(axis="y", alpha=.25)
            legend(ax)
        save(fig, "serial")

    strong_sizes = sorted({r["n"] for r in summaries if r["study"] == "strong"})
    weak_rows = [r for r in summaries if r["study"] == "weak"]
    panels = [(f"Strong scaling · N = {n}", [r for r in summaries
                                            if r["study"] == "strong" and r["n"] == n])
              for n in strong_sizes]
    def curves(panel):
        for mode, mapping in sorted({(r["mode"], r["mapping"]) for r in panel}):
            data = [r for r in panel if (r["mode"], r["mapping"]) == (mode, mapping)]
            yield mode, mapping, data, dict(marker=markers[mapping], color=colors[mode],
                                            style="-" if mapping == "node" else "--")

    if strong_sizes:
        fig, axes = fig_grid(len(panels), 2, "Strong scaling relative to serial on heat-hady")
        for (title, panel), axs in zip(panels, axes):
            ps = sorted({r["p"] for r in panel})
            for ax, key, ylabel in zip(axs, ("speedup", "efficiency"), ("Speed-up", "Efficiency")):
                for mode, mapping, data, options in curves(panel):
                    def bound(r, suffix):
                        val = ratio(r.get("hady_serial_seconds"), r["t_total_" + suffix])
                        return ratio(val, r["p"]) if key == "efficiency" else val
                    lines(ax, data, "p", lambda r: r.get(key), f"{mode} / {mapping}", **options,
                          interval=lambda r: (bound(r,"max"), bound(r,"min")))
                ax.plot(ps, ps if key == "speedup" else [1]*len(ps), ":", color="0.55", label="ideal")
                if not any(r.get(key) is not None for r in panel):
                    ax.text(.5, .45, "Awaiting matching serial baseline", ha="center",
                            transform=ax.transAxes)
                axes_style(ax, title, ylabel, ps)
                legend(ax)
        save(fig, "strong")

    if weak_rows:
        fig, axes = fig_grid(1, 2, "Weak scaling")
        ps = sorted({r["p"] for r in weak_rows})
        for ax, key, ylabel in zip(axes[0], ("t_total","weak_time_ratio"),
                                   ("Loop time (seconds)", "Time relative to P = 1")):
            for mode, mapping, data, options in curves(weak_rows):
                lines(ax, data, "p", lambda r: r.get(key), f"{mode} / {mapping}", **options,
                      interval=(lambda r: (r["t_total_min"], r["t_total_max"]))
                                if key == "t_total" else None)
            if key == "weak_time_ratio":
                ax.axhline(1, color="0.55", linestyle=":", label="ideal")
            axes_style(ax, "Fixed interior work per process (approximately)", ylabel, ps)
            legend(ax)
        save(fig, "weak")
        panels.append(("Weak scaling", weak_rows))

    if panels:
        fig, axes = fig_grid(len(panels), 1, "Halo exchange share of solver loop time")
        for (title, panel), axs in zip(panels, axes):
            ax = axs[0]
            for mode, mapping, data, options in curves(panel):
                positive = [r for r in data if r["halo_share"] is not None]
                lines(ax, positive, "p", lambda r: 100*r["halo_share"], f"{mode} / {mapping}",
                      **options, interval=lambda r: (100*r["halo_share_min"],100*r["halo_share_max"]))
            axes_style(ax, title, "Max halo / max loop time (%)", sorted({r["p"] for r in panel}))
            legend(ax)
        save(fig, "halo_share")

        fig, axes = fig_grid(len(panels), 2, "Time per step: measurement and model")
        duration_styles = (("seconds_per_step", "measured", "-"), ("model_step_s", "model", "--"),
                           ("model_1us_step_s", "1 µs model", ":"))
        for (title, panel), axs in zip(panels, axes):
            for mode, ax in zip(("strips", "blocks"), axs):
                for mapping, color in (("node", "#185c94"),("slot", "#ac4c15")):
                    data = [r for r in panel if (r["mode"], r["mapping"]) == (mode, mapping)]
                    for key, name, style in duration_styles:
                        lines(ax, data, "p", lambda r: r.get(key), f"{mapping} / {name}", marker=(markers[mapping]
                              if key == "seconds_per_step" else ("+" if key == "model_step_s" else "x")),
                              color=color, style=style,
                              interval=(lambda r: (r["t_total_min"]/steps,r["t_total_max"]/steps))
                                       if key == "seconds_per_step" else None)
                axes_style(ax, f"{title} · {mode}", "Seconds / step", sorted({r["p"] for r in panel}))
                legend(ax)
        save(fig, "model")

    available = [c for c in comparisons if c["status"] == "comparable" and c.get("measured")]
    if available:
        from matplotlib.colors import Normalize
        modes = sorted({c["mode"] for c in available})
        fig, axes = fig_grid(len(modes), 3, "Placement comparison: node time / slot time")
        values = [math.log2(c[k]) for c in available for k in ("measured", "model", "model_1us")
                  if c.get(k) and c[k] > 0]
        limit = max(.05, max(abs(v) for v in values))
        norm = Normalize(-limit, limit)
        for mode, axs in zip(modes, axes):
            records = {(c["n"],c["p"]): c for c in available if c["mode"] == mode}
            ns = sorted({n for n,p in records})
            ps = sorted({p for n,p in records})
            for ax, key in zip(axs, ("measured", "model", "model_1us")):
                grid = []
                for i,n in enumerate(ns):
                    row = []
                    for j,p in enumerate(ps):
                        v = records.get((n,p),{}).get(key)
                        row.append(math.log2(v) if v is not None and v>0 else float("nan"))
                        if v is not None and v > 0:
                            ax.text(j,i,f"{v:.2f}",ha="center",va="center",
                                    color="white" if abs(math.log2(v)) > .6*limit else "black")
                    grid.append(row)
                ax.imshow(grid, origin="lower", cmap="RdBu_r", norm=norm, aspect="auto")
                ax.set_xticks(range(len(ps)), labels=ps)
                ax.set_yticks(range(len(ns)), labels=ns)
                ax.set(xlabel="MPI processes", ylabel="N",
                       title=f"{mode} · " + {"measured":"measured", "model":"model",
                                            "model_1us":"1 µs model"}[key])
        fig.supxlabel("Blue (<1): node faster     Red (>1): slot faster     Blank: unavailable")
        save(fig, "placement")

# Study plan, restart protocol and pilot


@dataclass(frozen=True)
class Setting:
    study: str
    mode: str
    mapping: str
    n: int
    p: int
    host: str = "heat-hady"

    def key(self):
        return f"{self.study}-{self.host}-{self.mode}-{self.mapping}-n{self.n}-p{self.p}"


def settings(weak_side):
    if weak_side < 1:
        raise ValueError("weak-side must be positive")
    for p in range(1, sum(_P4_SLOTS.values()) + 1):
        short = math.isqrt(p)
        while p % short:
            short -= 1
        # At this P the solver rejects MPI blocks with no owned interior cell.
        if round(weak_side*math.sqrt(p)) < p//short:
            raise ValueError(f"weak-side={weak_side} gives empty blocks at P={p}; increase --weak-side")
    serial = [Setting("serial", "serial", "serial", n, 1, h) for h in _P4_SLOTS
              for n in (512, 1024, 2048, 4096, 8192)]
    parallel = []
    for p in range(1, sum(_P4_SLOTS.values()) + 1):
        weak_n = 1 + round(weak_side * math.sqrt(p))
        for mode in ("strips", "blocks"):
            for mapping in ("node", "slot"):
                parallel.extend(Setting("strong", mode, mapping, n, p) for n in (512, 2048, 8192))
                parallel.append(Setting("weak", mode, mapping, weak_n, p))
    return serial + parallel


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stored_json(path):
    return json.loads(path.read_text())


COLUMNS = ("key", "stage", "study", "mode", "mapping", "host", "hosts", "n", "p", "repeat",
           "case", "r", "steps", "t_total", "t_comp", "t_comm", "halo_share", "wall", "utc", "raw_log")


def journal(out, stage):
    # Individual atomic receipts are authoritative if interrupted during a CSV append.
    directory = out / "receipts" / stage
    directory.mkdir(exist_ok=True, parents=True)
    records = {}
    for path in sorted(directory.glob("*.json")):
        row = stored_json(path)
        if row["key"] != path.stem or row["stage"] != stage:
            raise ValueError(f"Invalid result receipt: {path}")
        records[row["key"]] = row
    dest = out / ("timings.csv" if stage == "measure" else "pilot.csv")
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        writer.writerows(records.values())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, dest)
    return records, dest


def timed_sample(s, rep, stage, steps, root, out, hostfile, records, csv_path, args):
    key = f"{s.key()}-r{rep}"
    if key in records:
        return records[key]
    for attempt in range(args.retries + 1):
        log = out / "raw" / stage / f"{key}-{stamp()}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            d = launch(root, hostfile, s.mode, s.n, s.p, s.mapping, steps, s.host, args.timeout, log)
            break
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"Attempt {attempt+1} failed for {key}: {exc}", flush=True, file=sys.stderr)
            if attempt >= args.retries: raise
    if d["t_total"] <= 0 or max(d["t_comp"], d["t_comm"]) > d["t_total"] * 1.000001 + 1e-12:
        raise ValueError(f"Inconsistent timing in {log}")
    row = dict(key=key, stage=stage, study=s.study, mapping=s.mapping, host=s.host,
               case="2", r=0.24, repeat=rep, utc=stamp(), raw_log=str(log.relative_to(out)),
               mode=s.mode, n=s.n, p=s.p, steps=steps, hosts=d["hosts"], t_total=d["t_total"],
               t_comp=d["t_comp"], t_comm=d["t_comm"], wall=d["wall"], halo_share=d["t_comm"]/d["t_total"])
    atomic_json(out/"receipts"/stage/(key+".json"), row)
    with csv_path.open("a", newline="") as stream:
        csv.DictWriter(stream, COLUMNS).writerow(row)
        stream.flush()
        os.fsync(stream.fileno())
    records[key] = row
    print(f"[{stage} {len(records)}] {key} loop={d['t_total']:.4g}s wall={d['wall']:.3g}s", flush=True)
    return row


def correctness(root, out, hostfile, timeout):
    directory = out / "checks" / stamp()
    directory.mkdir(parents=True)
    n, steps = 16, 4
    ref = directory / "serial.bin"
    launch(root, hostfile, "serial", n, 1, "serial", steps, "heat-hady", timeout,
           directory/"serial.log", field=ref)
    expected_bytes = ref.read_bytes()
    if len(expected_bytes) != 8*(n+1)**2:
        raise ValueError("Serial correctness field has the wrong length")
    cells = struct.unpack(f"<{(n+1)**2}d", expected_bytes)
    if (not all(math.isfinite(x) and 0 <= x <= 1 for x in cells)
            or not all(x == 1 for x in (*cells[:n+1], *cells[-(n+1):]))
            or not (0 < cells[n+2] < 1) or cells[(n//2)*(n+1)+n//2] != 0):
        raise ValueError("Serial Case 2 correctness field failed its boundary/diffusion check")
    for p, mapping in ((1, "slot"), (4, "slot"), (7, "node"), (10, "node"), (10, "slot")):
        for mode in ("strips", "blocks"):
            tag = f"{mode}-p{p}-{mapping}"
            target = directory / (tag + ".bin")
            log = directory / (tag + ".log")
            launch(root, hostfile, mode, n, p, mapping, steps, "heat-hady", timeout, log, field=target)
            result = subprocess.run(["cmp", str(ref), str(target)], capture_output=True,
                                    text=True, timeout=timeout)
            with log.open("a") as stream:
                print(f"$ cmp {ref} {target}\n{result.stdout}{result.stderr}[exit={result.returncode}]", file=stream)
            if result.returncode:
                raise RuntimeError(f"Correctness failed for {tag}; see {log}. No performance trials started.")
    print("PASS: serial field and ten small strip/block comparisons, including both 10-rank placements.", flush=True)


def pilot_budget(out, plan, pilots, measured, steps, repeats):
    total = remaining = 0.0
    pilot_wall = sum(r["wall"] for r in pilots.values())
    with (out/"pilot-estimate.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "pilot_steps", "pilot_wall_s", "pilot_loop_s", "est_full_wall_per_repeat_s",
                    "remaining_repeats", "est_remaining_s"])
        for s in plan:
            pilot = pilots[s.key()+"-r0"]
            # Parallel t_total is the max elapsed loop time. wall also includes launching,
            # MPI startup, allocation, initialization, destruction and summary collection.
            per = max(0, pilot["wall"]-pilot["t_total"]) + steps*pilot["t_total"]/pilot["steps"]
            left = sum(f"{s.key()}-r{rep}" not in measured for rep in range(1,repeats+1))
            total += per*repeats
            remaining += per*left
            w.writerow([s.key(),pilot["steps"],pilot["wall"],pilot["t_total"],per,left,per*left])
    estimate = dict(measured_phase_estimate_seconds=total, remaining_measurement_seconds=remaining,
                    recorded_pilot_wall_seconds=pilot_wall, pilot_plus_full_measurement_seconds=pilot_wall+total,
                    note="Excludes preflight, retries, correctness and plotting. Network conditions can change.")
    atomic_json(out/"pilot-estimate.json", estimate)
    print(f"Pilot launches {pilot_wall/3600:.2f} h; estimated full measurements {total/3600:.2f} h; "
          f"remaining measurements {remaining/3600:.2f} h.", flush=True)


def save_model_from_baselines(out, plan, pilots, measured, links, steps, repeats):
    """Commit predictions from network fits and serial medians before parallel collection."""
    rates = {host: {} for host in _P4_SLOTS}
    for s in plan:
        if s.study == "serial":
            totals = [measured[f"{s.key()}-r{rep}"]["t_total"] for rep in range(1, repeats+1)]
            rates[s.host][s.n] = statistics.median(totals)/(steps*(s.n-1)**2)
    dest = out/f"model-from-serial-r{repeats}.csv"
    temp = dest.with_suffix(".tmp")
    alternate = dict(links, selected={**links["selected"], "heat-ali|heat-bilal": "bilal-ali.csv"})
    with temp.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["study","mode","mapping","N","P","pilot_rank_hosts","default_s_per_step",
                    "bilal_ali_first_fit_s_per_step","one_us_s_per_step"])
        for s in plan:
            if s.study == "serial": continue
            observed = pilots[s.key()+"-r0"]["hosts"]
            args = (s.n, s.mode, observed.split(";"), rates)
            w.writerow([s.study,s.mode,s.mapping,s.n,s.p,observed,model_step(*args,links),
                        model_step(*args,alternate),model_step(*args,links,latency_override=1e-6)])
    os.replace(temp, dest)


def cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["plan","pilot","run","report"])
    ap.add_argument("--root", type=Path, help="extracted part3_final.zip at the same absolute path on the three VMs (default: current directory)")
    ap.add_argument("--out", type=Path, default=Path("part4-results"), help="persistent output directory on heat-hady")
    ap.add_argument("--steps", type=int, help="fixed measured step count (default 50)")
    ap.add_argument("--repeats", type=int, help="measured trials per configuration (default/minimum 3)")
    ap.add_argument("--pilot-steps", type=int, help="short pilot steps per configuration (default 3)")
    ap.add_argument("--weak-side", type=int, help="target interior side per rank in weak scaling (default 1024)")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds allowed per launcher command")
    ap.add_argument("--retries", type=int, default=1, help="extra attempts per failed timed launch")
    ap.add_argument("--notes", default="", help="optional Wi-Fi/Ethernet, DERP/direct and load notes")
    return ap.parse_args()


def main():
    args = cli()
    # Terminate the active local launcher group on a normal stop. Keep the nohup
    # convention for SIGHUP so a detached run survives an SSH disconnect.
    def stop_requested(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_requested)
    out = args.out.expanduser().resolve()
    if args.retries < 0 or args.timeout <= 0 or not math.isfinite(args.timeout):
        raise ValueError("timeout must be positive and retries nonnegative")
    if args.action == "plan":
        old = stored_json(out/"study.json") if (out/"study.json").is_file() else {}
        side = args.weak_side if args.weak_side is not None else old.get("weak_side",1024)
        reps = args.repeats if args.repeats is not None else old.get("repeats",3)
        if reps < 3: raise ValueError("at least three repeats are required")
        print(f"15 serial + 120 strong + 40 weak = {len(settings(side))} configurations. "
              f"{len(settings(side))} pilot launches; {len(settings(side))*reps} measured launches.")
        print("Weak N for P=1..10:", [1+round(side*math.sqrt(p)) for p in range(1,11)])
        return
    if args.action == "report" and not (out/"study.json").is_file():
        raise ValueError(f"No benchmark found in {out}")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A runner is active in {out}; see timings.csv or the console log.") from exc
        cfg_path = out/"study.json"
        old = stored_json(cfg_path) if cfg_path.is_file() else {}
        measured, timings_path = journal(out, "measure")
        pilots, pilot_path = journal(out, "pilot")
        if args.action == "report":
            report(out, list(measured.values()), stored_json(out/"network-fits.json"), old["steps"])
            print(f"Report regenerated from {len(measured)} committed trials in {out}")
            return
        if args.action == "run":
            import importlib.util
            if importlib.util.find_spec("matplotlib") is None:
                print("Matplotlib is unavailable. Timings and CSVs can still be collected. "
                      "Install python3-matplotlib on heat-hady and run report to render plots.", flush=True)
        root = (args.root or Path(old.get("root", Path.cwd()))).expanduser().resolve()
        current = dict(schema=1, root=str(root), case="2", r=0.24, slots=_P4_SLOTS)
        for key, default in (("steps",50),("repeats",3),("pilot_steps",3),("weak_side",1024)):
            explicit = getattr(args,key)
            current[key] = old.get(key,default) if explicit is None else explicit
        steps, repeats, side = current["steps"], current["repeats"], current["weak_side"]
        if steps < 1 or current["pilot_steps"] < 1 or repeats < 3:
            raise ValueError("steps and pilot-steps must be positive and repeats >= 3")
        plan = settings(side)
        if max(steps, current["pilot_steps"], 1+round(side*math.sqrt(10))) > 2147483647:
            raise ValueError("Parameters exceed the solver's integer input range")
        links = fit_network(root/"network")
        # Bind the scientific input data and calibrated time units to this study.
        current["network_sha256"] = {k:v["sha256"] for k,v in links["files"].items()}
        for name, digest in current["network_sha256"].items():
            if f"{digest}  network/{name}" not in (root/"phase4_package.sha256").read_text().splitlines():
                raise ValueError(f"Network input differs from archive manifest: {name}")
        if old:
            changed = {k for k in current if current[k] != old.get(k)}
            if not measured: changed.discard("steps")   # Retarget the pilot before collection begins.
            if repeats >= old["repeats"]: changed.discard("repeats")
            if changed: raise ValueError(f"Different study options {sorted(changed)}; choose a fresh --out")
        elif measured or pilots:
            raise ValueError("Missing study manifest for existing receipts; inspect output directory")
        # One native binary per CPU architecture. On resume, require the original binaries/toolchains.
        builds = preflight(root, out, args.timeout)
        build_file = out/"builds.json"
        if build_file.exists() and builds != stored_json(build_file):
            raise RuntimeError(f"VM or native build fingerprints changed; use a fresh --out (see {out/'preflight.log'})")
        atomic_json(build_file, builds)
        atomic_json(cfg_path, current)
        atomic_json(out/"network-fits.json", links)
        atomic_json(out/"sessions"/(stamp()+".json"), dict(
            action=args.action, options=vars(args) | {"out":str(out),"root":str(root)}, utc=stamp(),
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        hostfile = out/"hosts"
        hostfile.write_text("".join(f"{h} slots={c} max_slots={c}\n" for h,c in _P4_SLOTS.items()))
        correctness(root,out,hostfile,args.timeout)
        print(f"Pilot: {len(pilots)}/{len(plan)} completed. Measurements: {len(measured)}/{len(plan)*repeats}.", flush=True)
        for s in plan:
            timed_sample(s,0,"pilot",current["pilot_steps"],root,out,hostfile,pilots,pilot_path,args)
        pilot_budget(out,plan,pilots,measured,steps,repeats)
        if args.action == "pilot": return
        # Calibrate with real serial repeats first. Interleave settings deterministically
        # within each repeat so that a placement is not always tested earlier in the night.
        for baseline_phase in (True, False):
            batch = [s for s in plan if (s.study == "serial") == baseline_phase]
            for rep in range(1,repeats+1):
                order = batch.copy()
                random.Random(43109+rep).shuffle(order)
                for s in order:
                    timed_sample(s,rep,"measure",steps,root,out,hostfile,measured,timings_path,args)
            if baseline_phase:
                save_model_from_baselines(out,plan,pilots,measured,links,steps,repeats)
        report(out, list(measured.values()), links, steps)
        print(f"Complete: {len(measured)} measured records in {timings_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted. Re-run the same command to resume committed trials.")
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit(f"Stopped: {exc}")
