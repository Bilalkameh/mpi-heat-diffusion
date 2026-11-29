import math
import os
import shlex
import struct
import subprocess
from pathlib import Path

build = Path(os.environ["PHASE4_BUILD"])
results = Path(os.environ["PHASE4_RESULTS"])
heat = str(build / "heat")
hosts = results / "hosts"
slots = sum(int(line.split("slots=")[1].split()[0])
            for line in hosts.read_text().splitlines() if line.strip())

mpi = [
    "mpirun", "--hostfile", str(hosts), "--wdir", str(build),
    "--map-by", "node", "--rank-by", "node", "--bind-to", "none",
    "--mca", "oob_tcp_if_include", "tailscale0",
    "--mca", "pml", "ob1", "--mca", "btl", "vader,tcp,self",
    "--mca", "btl_tcp_if_include", "tailscale0",
]

wrapper = '''
rank=$OMPI_COMM_WORLD_RANK
host=$(hostname -s) || exit 1
arch=$(uname -m) || exit 1
printf 'RANK_HOST %s %s %s\\n' "$rank" "$host" "$arch"
if [ "$rank" = 0 ] && [ "$host" != heat-bilal ]; then
    echo "rank 0 must run on heat-bilal" >&2
    exit 1
fi
exec "$@"
'''

def run(tag, mode, p, args):
    cmd = [heat, "--decomp", mode, *args]
    if mode != "serial":
        cmd = [*mpi, "-np", str(p), "/bin/sh", "-c", wrapper, "sh", *cmd]
    log = results / f"{tag}-{mode}.log"
    with log.open("w") as out:
        print("$", shlex.join(cmd), file=out, flush=True)
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT,
                       check=True, timeout=int(os.environ.get("PHASE4_TIMEOUT", "300")))

    lines = log.read_text().splitlines()
    summaries = [line for line in lines if line.startswith("decomp=")]
    assert len(summaries) == 1, log
    fields = dict(word.split("=", 1) for word in summaries[0].split())
    assert fields["decomp"] == mode and int(fields["P"]) == p, log
    times = [float(fields[k]) for k in ("t_total", "t_comp", "t_comm")]
    assert all(math.isfinite(t) and t >= 0 for t in times), log
    placement = {}
    if mode != "serial":
        for line in lines:
            if line.startswith("RANK_HOST "):
                _, rank, host, arch = line.split()
                assert int(rank) not in placement, log
                placement[int(rank)] = (host, arch)
        assert set(placement) == set(range(p)), log
        assert {host for host, arch in placement.values()} == {
            "heat-bilal", "heat-hady", "heat-ali"
        }, log
    return fields, placement, lines

def compare(reference, candidate, n, mixed):
    a, b = reference.read_bytes(), candidate.read_bytes()
    assert len(a) == len(b) == 8 * (n + 1) ** 2, candidate
    largest = 0.0
    for (x,), (y,) in zip(struct.iter_unpack("<d", a), struct.iter_unpack("<d", b)):
        assert math.isfinite(x) and math.isfinite(y), candidate
        largest = max(largest, abs(x - y))
    if a == b:
        return "byte-identical"
    assert mixed, f"Same-architecture byte mismatch in {candidate}"
    assert largest <= 1e-12, f"Mixed-architecture difference requires investigation: {candidate}, max_abs_diff={largest:.17g}"
    return f"mixed-architecture byte mismatch, max_abs_diff={largest:.17g} (within 1e-12)"

for p, n, case, expected_degree in [
    (3, 128, "V", 2), (4, 512, "2", 2),
    (8, 2048, "2", 3), (9, 128, "2", 4),
]:
    if p > slots:
        print(f"SKIP P={p}: {slots} slots available")
        continue

    tag = f"correctness-P{p}-N{n}"
    args = ["--case", case, "--N", str(n), "--r", "0.2", "--steps", "10"]
    paths = {mode: results / f"{tag}-{mode}.bin"
             for mode in ("serial", "strips", "blocks")}

    serial, _, _ = run(tag, "serial", 1, [*args, "--out", str(paths["serial"])])
    strips, strip_place, _ = run(tag, "strips", p, [*args, "--out", str(paths["strips"])])
    blocks, block_place, lines = run(tag, "blocks", p, [
        *args, "--out", str(paths["blocks"]), "--dump-block-topology"
    ])
    assert strip_place == block_place, tag
    for candidate in (strips, blocks):
        for k in ("case", "N", "steps", "r_requested", "r_actual", "dt", "final_time"):
            assert candidate[k] == serial[k], (tag, k)
        if case == "V":
            for k in ("err_inf", "err_l2_h"):
                assert math.isclose(float(candidate[k]), float(serial[k]), rel_tol=1e-10, abs_tol=1e-12), (tag, k)

    topology = [
        dict(item.split("=", 1) for item in line.split())
        for line in lines if line.startswith("rank=") and " Px=" in line
    ]
    assert len(topology) == p, tag
    degree = max(sum(r[key] != "null" for key in ("left", "right", "below", "above"))
                 for r in topology)
    assert degree == expected_degree, (tag, degree)

    mixed = len({arch for host, arch in block_place.values()}) > 1
    print(f"{tag}, max_neighbors={degree}")
    for a, b in (("serial", "strips"), ("serial", "blocks"), ("strips", "blocks")):
        print(f"  {a} vs {b}: {compare(paths[a], paths[b], n, mixed)}")

with (results / "communication.tsv").open("w") as table:
    print("P\tN\tstrips_ms_per_step\tblocks_ms_per_step\trank_hosts", file=table)
    for p in (4, 8):
        if p > slots:
            continue
        for n in (512, 2048, 8192):
            tag = f"communication-P{p}-N{n}"
            args = ["--case", "2", "--N", str(n), "--r", "0.2", "--steps", "5"]
            strips, strip_place, _ = run(tag, "strips", p, args)
            blocks, block_place, _ = run(tag, "blocks", p, args)
            assert strip_place == block_place, tag
            s = 1000 * float(strips["t_comm"]) / int(strips["steps"])
            b = 1000 * float(blocks["t_comm"]) / int(blocks["steps"])
            placement = ",".join(block_place[k][0] for k in range(p))
            print(f"{p}\t{n}\t{s:.3f}\t{b:.3f}\t{placement}", file=table, flush=True)

print(f"Results saved in {results}")
