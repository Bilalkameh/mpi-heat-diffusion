# MPI strip decomposition

This directory records the seven implementation checkpoints for the 1D strip solver (Part 2 of the project brief). Use `step-7/` for the complete strip solver. The independent Part 1 serial solver is in `../solver/`. Each checkpoint has its own C++ source and Makefile.

| Step | Changes |
| --- | --- |
| 1 | Initialize and finalize MPI. Run the existing serial solver on rank 0. |
| 2 | Separate solver dispatch through `--decomp serial\|strips`. |
| 3 | Assign each rank its interior-row count and inclusive global row range. |
| 4 | Allocate local buffers, initialize owned cells and physical boundaries, and identify neighboring ranks. |
| 5 | Exchange ghost rows once and verify their origin with unique cell labels. |
| 6 | Advance one time step and gather the field on rank 0. |
| 7 | Run the full time loop with `--steps` or `--T`, report timing maxima, and report Case V error norms. |

## Row ownership and one time step

Divide the `N-1` interior rows into contiguous ranges. Each rank receives `(N-1)/P` rows using integer division. The first `(N-1)%P` ranks receive one extra row each. Each local buffer has `N+1` columns and one ghost row on either side of the owned rows.

1. Each active rank exchanges its two boundary-adjacent owned rows with its neighbors using `MPI_Sendrecv`. The ghost rows then hold temperatures from the same time level as the owned cells. At a physical edge, a receive from `MPI_PROC_NULL` preserves the fixed boundary values.
2. The five-point stencil reads from the current buffer and updates owned interior cells in the next buffer. The solver swaps the two buffers at the end of the step.
3. After the full loop, `MPI_Gatherv` places the owned rows in global order on rank 0 when the solver needs the full field. Case V uses the gathered field to compute the two error norms. The elementwise maxima of loop, compute, and halo times are reduced to rank 0 with `MPI_MAX`.

### Why use MPI_Sendrecv?

A send-first exchange built with blocking `MPI_Send` and `MPI_Recv` can form a circular wait. For small messages, MPI may buffer a send and let the rank reach its receive, masking the scheduling problem. When a send waits for its matching receive, a circular dependency can hang the exchange. In this implementation, each `MPI_Sendrecv` call supplies a send and a receive together. The two directions use matching tags and a common call order.

## Build and validate

Run on an Ubuntu VM with Open MPI, a C++17 compiler, Make, and Python 3. From the repository root:

```bash
make -C solver heat
make -C strips/step-4 heat
make -C strips/step-5 heat
make -C strips/step-6 heat
make -C strips/step-7 heat
cd strips
python3 check_strips.py
python3 check_solver.py --serial ../solver/heat
python3 validate_c2.py --scope local --serial ../solver/heat
```

The first script checks initialization and halo transfers. The second compares Step 6 and Step 7 against the Part 1 serial executable. The C2 validator checks rank placement, field size, byte equality, maximum absolute cell difference, and timing summaries. Its default local suite uses up to four ranks.

For a two-VM validation, build `step-7/heat` from the same source at the same absolute path on both VMs. Run from the `strips/` directory on the launching VM with passwordless SSH and Tailscale available on both nodes. Replace the peer hostname as needed.

```bash
python3 validate_c2.py --scope cluster --peer heat-ali --serial ../solver/heat
```

## Saved correctness evidence

| Run | Evidence |
| --- | --- |
| Hady alone and Hady–Ali | [Timings and comparisons](results/hady-ali/timings.csv) · [Commands and MPI output](results/hady-ali/commands.log). All 21 comparisons matched, including nine cross-VM cases. |
| Hady–Bilal | [Timings and comparisons](results/hady-bilal/timings.csv) · [Commands and MPI output](results/hady-bilal/commands.log). All nine cross-VM cases matched. |
| Hady–Ali–Bilal | [Comparison summary](results/hady-ali-bilal/summary.txt) · [Actual rank placement](results/hady-ali-bilal/placement.log). All 12 three-VM fields matched their serial counterparts. |

The two-VM validator records `cmp_exit=0` and `max_abs_difference=0` in every saved comparison, including the mixed ARM64/x86-64 runs. Each evidence folder includes the saved binary fields.
