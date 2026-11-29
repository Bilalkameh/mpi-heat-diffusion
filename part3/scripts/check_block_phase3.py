import math
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

layouts = [(8, 4), (9, 4), (8, 3), (8, 1), (3, 4)]
time_options = [
    ("--steps", "0"),
    ("--steps", "1"),
    ("--steps", "7"),
    ("--T", "0"),
    ("--T", "0.012"),
]

def run_solver(mode, p, n, case, time_args, output=None):
    cmd = [] if mode == "serial" else ["mpirun", "-np", str(p)]
    cmd += ["./heat", "--decomp", mode, "--case", case,
            "--N", str(n), "--r", "0.2", *time_args]
    if output is not None:
        cmd += ["--out", str(output)]

    result = subprocess.run(cmd, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, (cmd, result.stdout, result.stderr)

    summaries = [line for line in result.stdout.splitlines()
                 if line.startswith("decomp=")]
    assert len(summaries) == 1, (cmd, result.stdout)
    fields = dict(word.split("=", 1) for word in summaries[0].split())
    assert fields["decomp"] == mode and int(fields["P"]) == p, fields
    assert fields["case"] == case and int(fields["N"]) == n, fields
    return fields

def check_field(data, n, case, label):
    width = n + 1
    assert len(data) == 8 * width * width, (label, len(data))
    values = struct.unpack(f"<{width * width}d", data)

    for j in range(width):
        for i in range(width):
            value = values[j * width + i]
            location = (label, i, j, value)
            assert math.isfinite(value), location
            if i in (0, n) or j in (0, n):
                hot = case == "1" or (case == "2" and j in (0, n))
                assert value == float(hot), location

def check_summary(reference, candidate, case, label):
    for key in ("steps", "r_requested", "r_actual", "dt", "final_time"):
        assert float(candidate[key]) == float(reference[key]), (label, key)
    if case == "V":
        for key in ("err_inf", "err_l2_h"):
            expected, actual = float(reference[key]), float(candidate[key])
            assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15), (
                label, key, expected, actual
            )
            if int(reference["steps"]) == 0:
                assert expected == actual == 0.0, (label, key, expected, actual)

with TemporaryDirectory(prefix="heat-phase3-") as tmp:
    root = Path(tmp)
    serial_path, strip_path, block_path = (
        root / name for name in ("serial.bin", "strips.bin", "blocks.bin")
    )
    serial_cache = {}
    checks = 0

    for n, p in layouts:
        for case in ("1", "2", "V"):
            for time_args in time_options:
                label = (n, p, case, *time_args)
                key = (n, case, time_args)

                if key not in serial_cache:
                    serial = run_solver("serial", 1, n, case, time_args, serial_path)
                    serial_cache[key] = (serial, serial_path.read_bytes())
                serial, serial_bytes = serial_cache[key]

                for path in (strip_path, block_path):
                    path.unlink(missing_ok=True)
                strips = run_solver("strips", p, n, case, time_args, strip_path)
                blocks = run_solver("blocks", p, n, case, time_args, block_path)

                block_bytes = block_path.read_bytes()
                check_field(block_bytes, n, case, label)
                assert block_bytes == serial_bytes, (label, "blocks differ from serial")
                assert block_bytes == strip_path.read_bytes(), (label, "blocks differ from strips")
                check_summary(serial, strips, case, label)
                check_summary(serial, blocks, case, label)
                checks += 1

        print(f"PASS N={n} P={p}: all cases and time configurations", flush=True)

    time_args = ("--T", "0.012")
    serial, _ = serial_cache[(8, "V", time_args)]
    no_output = run_solver("blocks", 4, 8, "V", time_args)
    check_summary(serial, no_output, "V", "Case V without --out")
    print(f"PASS {checks} byte-for-byte comparisons against each solver")
    print("PASS Case V norms without --out")
