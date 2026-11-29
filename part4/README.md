# Part 4 — Performance study and scaling model

## Objective and experimental setup

Evaluate the explicit 2D heat diffusion solver from [Part 3](../part3/README.md) using serial execution, MPI strips and MPI Cartesian blocks. The study measures strong and weak scaling and compares measured performance with a model calibrated from serial runs and Part 0 network measurements.

The cluster consists of three Ubuntu VMs connected through Tailscale. The allocated slots and native architectures, recorded in `results/builds.json`, are:

| Logical host | CPU slots | Architecture |
|---|---:|---|
| heat-hady | 4 | aarch64 |
| heat-bilal | 4 | x86_64 |
| heat-ali | 2 | x86_64 |

All native builds use Open MPI 4.1.6 and C++17 with `-O2 -ffp-contract=off`. The source SHA-256 is `95d77c1ed26d0948f498cb2dc6827038774a57facbb8794d48b61a23632bdb83`, matching the final Part 3 solver. The network inputs are the five CSVs under `../part3/network/`, with hashes recorded in `results/study.json`.

## Measurement methodology

- Case 2, fixed 50 timesteps, r = 0.24 (below the explicit scheme's 0.25 stability limit). A shorter fixed run than the example of 500 steps keeps the complete campaign tractable over the slow network.
- Three measured repetitions per configuration, with median and minimum/maximum spread. A separate three-step pilot estimates campaign duration; pilot timings are not included in measured medians.
- No oversubscription; at most ten allocated slots. One benchmark job at a time. Serial baselines are collected first, and configuration order is deterministically shuffled within repetitions.
- No field output during timing trials. `t_total` measures only the timestep loop; `t_comp` and `t_comm` measure computation and halo exchange. Parallel fields are independently reduced using MPI_MAX across ranks. `wall` also includes launcher and other non-loop overhead.
- The per-run halo share is `t_comm / t_total`; the summary reports its median and range. Since the independent maxima may come from different ranks, this is an indicator of communication dominance, not an exact additive breakdown of a single rank's runtime.
- Actual rank order is recorded. `node` distributes ranks round-robin across VMs; `slot` fills available slots on each VM first. See [measurement conditions](measurement_conditions.md) for the limitations of the session records.

| Experiment | Configurations | Measured trials |
|---|---:|---:|
| Serial: N = 512, 1024, 2048, 4096, 8192 on each of three VMs | 15 | 45 |
| Strong: N = 512, 2048, 8192; P = 1–10; both decompositions and placements | 120 | 360 |
| Weak: P = 1–10; both decompositions and placements | 40 | 120 |
| Total | 175 | 525 |

There are also 175 successful pilot trials. Two failed initial measurement attempts were retried successfully; their raw logs are retained. Before each of the two benchmark sessions, the runner compared ten small strip/block fields (N = 16, four steps) with a serial reference, including both ten-rank placements. The checks are preserved in `results/checks/`.

## Reproduce the analysis (no cluster needed)

From the repository's `part4/` directory, use Linux/Ubuntu, Python 3 and Matplotlib (`sudo apt install python3-matplotlib` on Ubuntu):

```sh
python3 part4_benchmark.py plan --out results
python3 part4_benchmark.py report --out results
python3 analyze_performance.py results
```

The original runner's `report` action reconstructs the timing journals from individual JSON receipts and regenerates summary CSVs and the six original figures. The supplementary script generates `distributed_crossover.csv`, `predicted_speedup.csv` and `predicted_speedup.png`. Run on a writable working copy; report generation updates derived files and creates a temporary-use lock file. The raw logs and original receipts are the experiment evidence. Neither report command launches MPI jobs.

### Reproduce the physical experiments (optional)

The unmodified runner is specific to the original cluster and expects heat-hady as the launching VM. On all three VMs, deploy the exact Part 3 package at the same absolute path; provide the original logical hostnames, passwordless SSH, verified host keys, the `tailscale0` interface and native MPI/C++17 toolchains. The runner checks the source, Makefile, package manifest, network input hashes and native build fingerprints. Use a fresh output directory for a new experiment, not the archived results. For example, from heat-hady, with the shared Part 3 path set correctly:

```sh
python3 part4_benchmark.py pilot --root "$HOME/heat-mpi-check/part3-final" --out new-results --steps 50 --repeats 3 --pilot-steps 3 --weak-side 1024
python3 part4_benchmark.py run --root "$HOME/heat-mpi-check/part3-final" --out new-results --steps 50 --repeats 3 --pilot-steps 3 --weak-side 1024 --notes 'Record actual connectivity, power and load conditions here'
```

The pilot is optional if running directly; the `run` action completes missing pilots before measured trials. The second command can resume that same new study if interrupted and inputs and native build fingerprints are unchanged. Public metadata is sanitized, so it is not an exact resumable snapshot of the historical cluster environment.

## Performance metrics and findings

For strong scaling, the reference T1(N) is the median serial loop time on heat-hady for the same N and timestep count. Speedup S(P) = T1 / TP, and efficiency E(P) = S(P) / P. Values below one for speedup indicate slowdown relative to the serial reference.

For weak scaling, choose N(P) = 1 + round(1024 sqrt(P)). The interior contains (N−1)^2 cells, so the average work per rank remains approximately 1024^2 cells. Compare the median runtime to the corresponding P=1 run for the same decomposition and placement. Ideal weak scaling would give a runtime ratio near one.

### Strong scaling and distributed crossover

The best local configuration at every tested strong-scaling size is four strips on heat-hady (`slot`). The best distributed configuration is selected among runs whose actual rank map contains more than one VM.

| N | Best local speedup | Best distributed configuration | Best distributed speedup | Median halo share (distributed winner) |
|---:|---:|---|---:|---:|
| 512 | 2.685 | strips, node, P=2 | 0.001003 | 99.94% |
| 2048 | 2.881 | blocks, slot, P=10 | 0.010560 | 99.86% |
| 8192 | 3.498 | blocks, slot, P=6 | 0.059740 | 99.06% |

Even at N=8192, the best distributed run is about 16.7 times slower than the Hady serial reference. No beneficial distributed crossover is observed at any tested N, either against the serial reference or against the best single-VM parallel configuration. This conclusion applies only to the tested sizes and placements, not to every possible larger grid or network.

The original `crossover.csv` compares node and slot placement, rather than testing whether distributed execution beats local execution. The supplementary `distributed_crossover.csv` explicitly compares the best local and distributed results for measured, fitted-model and hypothetical-latency scenarios. In each scenario the winning configurations are selected independently.

### Weak scaling and placement

At P=10, the median loop times for strips/node, strips/slot, blocks/node and blocks/slot are approximately 106.65 s, 24.22 s, 51.40 s and 19.67 s, respectively. Weak scaling is far from ideal because adding machines adds expensive inter-VM halo exchanges. Grouping ranks on the same VM and using rectangular blocks can substantially reduce the penalty. Slot placement wins 51 of the 54 strong-scaling placement comparisons with different actual rank maps (the six P=1 pairs have identical maps and are excluded). This is an empirical tendency, not a universal guarantee.

## Performance model (Section 8.3)

The model uses the per-VM median serial seconds per updated cell and the Part 0 one-way message model `latency + bytes * seconds_per_byte`. Latency is the median for messages through 128 bytes; the large-message slope is fitted from 1 MiB upward with latency fixed. The repeat Ali–Bilal fit is used by default, while the earlier fit is retained as evidence of variability. The measured Hady shared-memory link is a proxy for same-VM traffic on all machines.

For a rank, the compute estimate is its owned cell count multiplied by its VM's interpolated serial cost per cell at an equivalent square grid size. Rates are interpolated in log N and clamped beyond measured sizes. The rectangular subdomain sizes, uneven partitions, rank placement and neighbor link costs determine the halo estimate. Strips send full rows including boundaries; blocks exchange owned edge values, not corners. For each exchange axis, the two sequential Sendrecv operations are approximated by twice the maximum of the two one-way neighbor costs (missing peers contribute zero). The predicted step time is the maximum, over all ranks, of compute plus exchange costs. `model-from-serial-r3.csv` records predictions based on pilots' rank maps and measured serial baselines before parallel collection; the final summary uses the actual measured rank maps.

### Model versus measured crossover

| N | Best measured distributed speedup | Best fitted-model distributed speedup | Best distributed speedup with 1 µs latency |
|---:|---:|---:|---:|
| 512 | 0.001003 | 0.003169 | 0.004622 |
| 2048 | 0.010560 | 0.018231 | 0.020316 |
| 8192 | 0.059740 | 0.086040 | 0.088467 |

Predicted speedup divides the measured Hady serial seconds per step by predicted seconds per step. The fitted model agrees with the measured absence of a distributed crossover, but is not an exact runtime predictor. `predicted_speedup.png` shows best available speedup per process count on logarithmic axes, with each curve independently selecting its best configuration. The measured and model winners may differ. `model.png` retains the original time-per-step comparison.

### Why do model and measurements differ?

The model omits shared memory bandwidth contention, non-contiguous datatype packing costs, MPI software overhead, synchronization between ranks and concurrent network traffic. The latency/bandwidth measurements are historical point-to-point fits, not simultaneous measurements of all links during every MPI run. Heterogeneous compute rates, cache behavior, variable network conditions and blocking halo exchanges can introduce further differences. These are plausible explanations, not separately isolated causal measurements.

### What changes with 1 µs latency?

Only the inter-VM latency parameter changes; measured bandwidth, compute rates, placement and intra-VM costs are unchanged. The model predicts improvements but no distributed speedup over serial at the tested sizes. This is a latency-only sensitivity analysis, not a prediction of a full high-bandwidth HPC interconnect upgrade.

### Practical advice for MPI over Tailscale

Prefer local parallel execution for the tested workload. If distributing is necessary, preserve rank locality, minimize inter-VM edges, consider blocks for sufficiently large grids and benchmark the actual placement rather than assuming it is optimal. Check connectivity and link variability, avoid oversubscription and simultaneous heavy workloads, and use repeated trials. A faster network with both lower latency and higher bandwidth is needed before expecting this stencil to scale effectively across the present VMs.

## Artifact guide

| Path (under `part4/`) | Purpose |
|---|---|
| `part4_benchmark.py` | Original benchmark runner and fitted model |
| `analyze_performance.py` | Supplementary crossover and predicted-speedup analysis |
| `results/study.json`, `builds.json`, `network-fits.json`, `hosts` | Configuration and provenance |
| `results/timings.csv`, `pilot.csv` | Complete successful measured/pilot journals |
| `results/receipts/`, `raw/`, `checks/`, `sessions/` | Individual receipts, raw logs, correctness fields, session metadata (all beneath `results/`) |
| `results/preflight.log`, `overnight.log` | Build/setup and campaign evidence (both beneath `results/`) |
| `results/summary.csv`, `serial_rates.csv`, `halo_by_run.csv` | Aggregated measurements and calibration |
| `results/model-from-serial-r3.csv`, `placement_comparison.csv`, `crossover.csv` | Original predictions and placement analysis |
| `results/distributed_crossover.csv`, `predicted_speedup.csv` | Supplementary distributed-vs-local comparison |
| `results/pilot-estimate.csv`, `pilot-estimate.json` | Pilot-based time-budget estimates |
| `results/serial.png`, `strong.png`, `weak.png`, `halo_share.png`, `model.png`, `placement.png`, `predicted_speedup.png` | Performance figures |

## Evidence integrity and privacy

The original benchmark runner is retained without modifications. The original archive is preserved privately. Public copies of text evidence are sanitized to remove sensitive network addresses and private filesystem paths; logical host labels are retained for reproducibility. Timing values and binary temperature fields are not intentionally changed. The repository omits compiled executables, transient lock files, duplicate archives and earlier solver copies already available in Part 3. Hardware memory-bandwidth measurements and the final convergence proof belong to the wider project submission, not this benchmark campaign.
