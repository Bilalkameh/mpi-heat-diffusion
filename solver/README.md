# Part 1 · Serial heat solver

The serial solver advances the two-dimensional heat equation on the unit square with fixed boundary temperatures and unit thermal diffusivity. Use `--decomp serial` to generate the reference field for the strip and block solvers with the same case, grid, and time settings.

## Build and run

From the repository root on Ubuntu, build with `make -B`. This compiles a native executable with C++17, `-O2`, and `-ffp-contract=off`.

```bash
cd solver
make -B
./heat --decomp serial --case V --N 16 --r 0.2 --T 0.05 --out check.bin
python3 scripts/check_sanity.py
```

| Option | Meaning |
| --- | --- |
| `--decomp serial` | Selects the serial solver, the default for this executable. |
| `--case 1`, `2`, or `V` | Case 1 has four hot edges. Case 2 has hot top and bottom edges, including the corners, and cold sides. Both start with a cold interior. Case V starts with a sine profile and has four zero boundaries. The default is `V`. |
| `--N N` | Grid intervals per axis, with `(N+1) × (N+1)` nodes and spacing `h = 1/N`. The default is `2`. |
| `--r r` | Requested time-step coefficient, with `0 < r ≤ 0.25` for `heat`. The default is `0.2`. |
| `--steps k` | Runs `k` steps with `dt = r h²`. The default is two steps when neither stopping option is given. |
| `--T T` | Sets the final time. The solver chooses an integer step count and adjusts `dt` so that `r_actual ≤ r`. Choose either `--T` or `--steps`. |
| `--out FILE` | Writes the final grid, including boundary nodes, as row-major little-endian binary64 values with no header. |

The summary reports the requested and actual coefficients, `dt`, the final time, and the time-stepping duration `t_total` in seconds. Initialization, field output, and error evaluation are outside the timer. In serial mode, `t_comp` equals `t_total` and `t_comm` is zero.

## Discretization and design

The five-point stencil in background notes §5.2 updates each interior node using `u_new = u + r_actual × (left + right + down + up − 4u)`, where `r_actual = dt/h²`. The stability limit is `r_actual ≤ 1/4` (§6.3). Grid points are accessed through `idx(i, j, width) = j × width + i`. Two contiguous arrays hold the current and next time levels. The update reads from the current array, writes interior values into the next array, and swaps the arrays after each step (§8.2).

## Verification and convergence

The [sanity check](scripts/check_sanity.py) compares four small output fields byte for byte against the [saved reference fields](evidence/sanity/) and confirms that `heat` rejects `r=0.26`.

For Case V, the exact solution is `sin(πx) sin(πy) exp(−2π²t)`. At the final time the solver reports the maximum absolute error (`err_inf`) and the grid-weighted L₂ error `sqrt(h² × sum(e²))` (`err_l2_h`). The Task 7.2 study fixes `T=0.05` and requests `r=0.2` while halving `h` between runs. The observed order is `log₂(E_coarse/E_fine)` using `err_l2_h` for `E`.

| N | Steps | `err_inf` | `err_l2_h` | Observed order |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 64 | 1.66337e−3 | 8.31685e−4 | — |
| 32 | 256 | 4.14182e−4 | 2.07091e−4 | 2.00577 |
| 64 | 1,024 | 1.03442e−4 | 5.17212e−5 | 2.00144 |
| 128 | 4,096 | 2.58542e−5 | 1.29271e−5 | 2.00036 |
| 256 | 16,384 | 6.46314e−6 | 3.23157e−6 | 2.00009 |

Both errors fall by about a factor of four each time `h` halves. This agrees with second-order convergence because the spatial error scales with `h²` and the first-order time error scales with `dt`, which is proportional to `h²` in these runs. [Convergence CSV](results/convergence.csv) · [Log–log plot](results/convergence.png)

## Stability experiment

Task 6.7 uses Case 1 at `N=64` and deliberately exceeds the limit with `r=0.2625` using the `heat-unstable` build. The checkerboard pattern grows and eventually drives temperatures outside the expected range of 0 to 1. At step 140 the field ranges from −1.4946 to 2.6074. The stable run at `r=0.25` reaches the same physical time after 147 steps and stays between 0 and 1. [Instability CSV](results/instability.csv) · [Field plots](results/instability.png)

To reproduce both experiments, run the following from `solver/` with Python 3, NumPy, and Matplotlib installed. Use a fresh output directory for the new results.

```bash
make -B heat heat-unstable
python3 scripts/experiments.py --output results-reproduced
```

The [experiment script](scripts/experiments.py) generates the CSVs, plots, stability fields, and run log. The committed outputs are in [results/](results/), with the commands and solver summaries in [raw_runs.txt](results/raw_runs.txt).
