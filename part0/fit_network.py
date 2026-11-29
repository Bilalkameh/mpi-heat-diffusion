import csv
import math
import statistics
import sys

expected_sizes = [2**power for power in range(3, 25)]

print("run,latency_us,bandwidth_MB_per_s")
for path in sys.argv[1:]:
    with open(path, newline="") as stream:
        rows = [
            (int(row["bytes"]), float(row["oneway_s"]))
            for row in csv.DictReader(stream)
        ]

    if [size for size, _ in rows] != expected_sizes:
        sys.exit(f"{path}: expected all 22 sizes from 8 B to 16 MiB")
    if any(not math.isfinite(time) or time <= 0 for _, time in rows):
        sys.exit(f"{path}: invalid timing")

    latency = statistics.median(time for size, time in rows if size <= 128)
    large = [(size, time) for size, time in rows if size >= 2**20]
    seconds_per_byte = (
        sum(size * (time - latency) for size, time in large)
        / sum(size * size for size, _ in large)
    )

    if seconds_per_byte <= 0:
        sys.exit(f"{path}: nonpositive slope, inspect and rerun")

    print(f"{path},{latency * 1e6:.3f},{1e-6 / seconds_per_byte:.3f}")
