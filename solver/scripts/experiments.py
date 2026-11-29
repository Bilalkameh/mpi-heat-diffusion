#!/usr/bin/env python3
"""Run background Tasks 7.2 and 6.7 using the compiled serial solver."""
import argparse
import csv
import math
import os
from pathlib import Path
import shlex
import subprocess

import matplotlib
matplotlib.use("Agg")  # The Ubuntu Server VM has no display.
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]


def run_solver(binary, options, log):
    command = [f"./{binary}", "--decomp", "serial", *options]
    print("$ " + shlex.join(command), file=log, flush=True)
    result = subprocess.run(command, cwd=PROJECT, text=True, capture_output=True)
    print(result.stdout, end="", file=log)
    if result.stderr:
        print(result.stderr, end="", file=log)
    if result.returncode:
        raise SystemExit(f"{shlex.join(command)} failed: {result.stderr.strip()}")
    return dict(token.split("=", 1) for token in result.stdout.split())


def convergence(output, log):
    # Task 7.2 fixes r and T while halving h on each successive grid.
    sizes = [16, 32, 64, 128, 256]
    spacings = []
    errors = []
    with (output / "convergence.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["N", "h", "steps", "err_inf", "err_l2_h", "p_obs"])
        for n in sizes:
            measured = run_solver("heat", ["--case", "V", "--N", str(n),
                                           "--r", "0.2", "--T", "0.05"], log)
            h = 1 / n
            steps = int(measured["steps"])
            if steps != n * n // 4 or not math.isclose(float(measured["final_time"]), 0.05):
                raise ValueError(f"N={n}: unexpected step count or final time")
            error = float(measured["err_l2_h"])
            inf_error = float(measured["err_inf"])
            if not all(math.isfinite(e) and e > 0 for e in [error, inf_error]):
                raise ValueError(f"N={n}: expected positive finite errors")
            # Section 7.3: p = log2(E_coarse / E_fine) for refinement by two.
            order = math.log2(errors[-1] / error) if errors else ""
            table.writerow([n, h, steps, inf_error, error, order])
            spacings.append(h)
            errors.append(error)

    fig, ax = plt.subplots(figsize=(6.7, 4.6), constrained_layout=True)
    ax.loglog(spacings, errors, "o-", color="#145f82", lw=2, label="Measured error")
    # Move the slope-two guide above the data so the two curves stay visible.
    guide = [2 * errors[0] * (h / spacings[0])**2 for h in spacings]
    ax.loglog(spacings, guide, "--", color="#a55a28", lw=1.6, label=r"Reference $C h^2$")
    ax.set_xticks(spacings, [f"1/{n}" for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel(r"Grid spacing $h$ (log scale)")
    ax.set_ylabel(r"Discrete error $\|e\|_{2,h}$ (log scale)")
    ax.set_title("Serial convergence, Test V   ($T=0.05$, $r=0.2$)", loc="left", pad=12)
    ax.grid(which="major", alpha=0.22)
    ax.legend(frameon=False)
    fig.savefig(output / "convergence.png", dpi=175)
    plt.close(fig)


def instability(output, log):
    # Case 1 starts at zero inside, with all four edges held at one.
    # The stable reference at step 147 reaches the same time as unstable step 140.
    n = 64
    runs = [("stable", 0.25, 147), ("unstable", 0.2625, 100),
            ("unstable", 0.2625, 120), ("unstable", 0.2625, 140)]
    fields = output / "fields"
    fields.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 7.1), sharex=True, sharey=True,
                             constrained_layout=True)
    palette = plt.get_cmap("viridis").copy()
    palette.set_under("#db4082")
    palette.set_over("#e25617")

    with (output / "instability.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["run", "r", "steps", "final_time", "min", "max",
                        "below_zero", "above_one"])
        for (name, r, steps), ax in zip(runs, axes.flat):
            path = fields / f"{name}-{steps}.bin"
            binary = "heat" if name == "stable" else "heat-unstable"
            measured = run_solver(binary, ["--case", "1", "--N", str(n), "--r", str(r),
                                           "--steps", str(steps), "--out",
                                           os.path.relpath(path, PROJECT)], log)
            grid = np.fromfile(path, dtype="<f8").reshape(n + 1, n + 1)
            if not np.isfinite(grid).all():
                raise ValueError(f"{path}: the field contains non-finite temperatures")
            time = float(measured["final_time"])
            lo, hi = grid.min(), grid.max()
            table.writerow([name, r, steps, time, lo, hi,
                            np.count_nonzero(grid < 0), np.count_nonzero(grid > 1)])

            im = ax.imshow(grid, origin="lower", interpolation="nearest", cmap=palette,
                           vmin=0, vmax=1, extent=(-0.5 / n, 1 + 0.5 / n, -0.5 / n, 1 + 0.5 / n))
            ax.set_title(f"{name.capitalize()}  ·  step {steps}  ·  $r={r}$\n"
                         f"min {lo:.3g}    max {hi:.3g}", fontsize=10.5, pad=6)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
    for ax in axes[-1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    fig.suptitle("Case 1: exceeding the stability limit by 5%", fontsize=15)
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), extend="both", shrink=0.74, pad=0.035)
    bar.set_label("Temperature  (pink < 0, orange > 1)")
    fig.savefig(output / "instability.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results",
                        help="directory for raw runs, CSVs, final fields and figures")
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "raw_runs.txt").open("w") as log:
        convergence(output, log)
        instability(output, log)
    print(f"Wrote both experiments to {output}")


if __name__ == "__main__":
    main()
