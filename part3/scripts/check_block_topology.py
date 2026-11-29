from collections import Counter
from itertools import product
from subprocess import run

def launch(n, p):
    return run(
        ["mpirun", "-np", str(p), "./heat", "--decomp", "blocks", "--N", str(n), "--dump-block-topology"],
        capture_output=True, text=True, timeout=30,
    )

def expected_axis(interior, partitions):
    base, extra = divmod(interior, partitions)
    ranges = []
    first = 1
    for coord in range(partitions):
        length = base + int(coord < extra)
        ranges.append((first, first + length - 1, length))
        first += length
    return ranges

for n, p, px, py in [(8, 1, 1, 1), (8, 3, 3, 1), (8, 4, 2, 2),
                     (9, 4, 2, 2), (3, 4, 2, 2)]:
    result = launch(n, p)
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("rank=")]
    assert len(lines) == p, result.stdout

    x_ranges = expected_axis(n - 1, px)
    y_ranges = expected_axis(n - 1, py)
    owners = Counter()
    ranks_seen = set()

    for line in lines:
        f = dict(token.split("=", 1) for token in line.split())
        rank = int(f["rank"])
        assert 0 <= rank < p and rank not in ranks_seen, line
        ranks_seen.add(rank)

        cx, cy = divmod(rank, py)
        assert (int(f["Px"]), int(f["Py"])) == (px, py), line
        assert (int(f["cx"]), int(f["cy"])) == (cx, cy), line

        x0, x1, nx = (int(f[k]) for k in ("x_first", "x_last", "nx"))
        y0, y1, ny = (int(f[k]) for k in ("y_first", "y_last", "ny"))
        assert (x0, x1, nx) == x_ranges[cx], line
        assert (y0, y1, ny) == y_ranges[cy], line

        expected_neighbors = (
            str(rank - py) if cx > 0 else "null",
            str(rank + py) if cx + 1 < px else "null",
            str(rank - 1) if cy > 0 else "null",
            str(rank + 1) if cy + 1 < py else "null",
        )
        assert tuple(f[k] for k in ("left", "right", "below", "above")) \
            == expected_neighbors, line

        owners.update(product(range(x0, x1 + 1), range(y0, y1 + 1)))

    assert owners == Counter(product(range(1, n), repeat=2)), (n, p, owners)
    print(f"PASS N={n} P={p} grid={px}x{py}, every interior node owned exactly once")

result = launch(2, 4)
assert result.returncode != 0 and "Empty blocks" in result.stderr, result.stderr
print("PASS empty blocks rejected")
