import math
import subprocess

def launch(n, p, *options):
    return subprocess.run(
        ["mpirun", "-np", str(p), "./heat", "--decomp", "blocks",
         "--N", str(n), *options],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout

def records(output, prefix):
    return [
        dict(token.split("=", 1) for token in line.split()[1:])
        for line in output.splitlines()
        if line.startswith(prefix + " ")
    ]

layouts = [(8, 4), (9, 4), (8, 3), (8, 1), (3, 4)]
for n, p in layouts:
    for mode in ("rows", "columns", "both"):
        output = launch(n, p, "--check-block-halos", mode)
        results = records(output, "BLOCK_HALO")
        assert len(results) == p, output
        assert {int(r["rank"]) for r in results} == set(range(p)), output
        assert all(r["mode"] == mode and r["status"] == "PASS" for r in results), output

    for case_id in ("1", "2", "V"):
        output = launch(n, p, "--case", case_id, "--dump-block-init")
        results = records(output, "BLOCK_INIT")
        types = records(output, "BLOCK_COLUMN")
        assert len(types) == p, output
        by_type = {int(r["rank"]): r for r in types}
        assert set(by_type) == set(range(p)), output
        by_buffer = {(int(r["rank"]), r["buffer"]): r for r in results}
        assert len(results) == 2 * p, output
        assert set(by_buffer) == {
            (rank, buffer)
            for rank in range(p)
            for buffer in ("current", "next")
        }, output

        owned = set()
        for rank in range(p):
            a, b = (by_buffer[rank, buffer] for buffer in ("current", "next"))
            keys = ("nx", "ny", "x_first", "y_first")
            assert all(a[k] == b[k] for k in keys), (a, b)
            assert a["values"] == b["values"], (a, b)

            nx, ny, x0, y0 = (int(a[k]) for k in keys)
            width, height = nx + 2, ny + 2
            assert int(by_type[rank]["payload_bytes"]) == 8 * ny, by_type[rank]
            assert int(by_type[rank]["extent_bytes"]) == 8 * ((ny - 1) * width + 1), by_type[rank]
            values = [float(value) for value in a["values"].split(",")]
            assert len(values) == width * height, a

            for j in range(height):
                for i in range(width):
                    x, y = x0 + i - 1, y0 + j - 1
                    ghost_x = i in (0, width - 1)
                    ghost_y = j in (0, height - 1)
                    actual = values[j * width + i]
                    location = (n, p, case_id, rank, x, y)

                    if ghost_x and ghost_y:
                        assert math.isnan(actual), location
                    elif ghost_x or ghost_y:
                        if x in (0, n) or y in (0, n):
                            hot = case_id == "1" or (case_id == "2" and y in (0, n))
                            assert actual == float(hot), location
                        else:
                            assert math.isnan(actual), location
                    else:
                        assert 1 <= x < n and 1 <= y < n and (x, y) not in owned, location
                        owned.add((x, y))
                        if case_id == "V":
                            expected = math.sin(math.pi * x / n) * math.sin(math.pi * y / n)
                            assert math.isclose(actual, expected, rel_tol=1e-13, abs_tol=1e-14), location
                        else:
                            assert actual == 0.0, location

        assert len(owned) == (n - 1) ** 2, (n, p, case_id)

    print(f"PASS N={n} P={p}: rows, columns, both, and initialization for 1, 2, V")

print("PASS all Phase 2 checks")
