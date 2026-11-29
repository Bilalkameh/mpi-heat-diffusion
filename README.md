# Parallel 2D Heat Diffusion with MPI

A C++17 and MPI implementation of the two-dimensional heat equation, exploring numerical accuracy, parallel domain decomposition, distributed communication and performance scalability across three heterogeneous Ubuntu VMs connected through Tailscale.

## Repository Structure

| Folder | Description |
|---|---|
| [`part0/`](part0/) | **Cluster setup and networking:** MPI connectivity, ping-pong benchmarks, latency and bandwidth measurements. |
| [`solver/`](solver/) | **Part 1 — Serial solver:** sequential implementation, numerical validation, stability experiments and convergence analysis. |
| [`strips/`](strips/) | **Part 2 — Strip decomposition:** seven implementation checkpoints covering 1D partitioning, ghost rows, halo exchanges and distributed correctness tests. |
| [`part3/`](part3/) | **Part 3 — Block decomposition:** 2D Cartesian topology, halo exchanges, distributed validation and communication modelling. Contains the final solver supporting all three decomposition modes. |
| [`part4/`](part4/) | **Part 4 — Performance study:** automated benchmarking, strong and weak scaling, rank placement comparisons, predictive modelling and performance figures. |

Each directory includes a dedicated README explaining its implementation, methodology, validation results and reproduction instructions.

## Experimental Environment

- Three Ubuntu VMs with ARM64 and x86-64 architectures.
- Ten allocated vCPUs across the cluster (4 + 4 + 2).
- C++17, Open MPI 4.1.6 and Tailscale.
- Python and Matplotlib for validation and performance analysis.

## Key Results

- Observed second-order numerical convergence.
- Byte-identical temperature fields across serial, strip and block implementations in the recorded validation tests.
- 175 benchmark configurations, 525 measured trials and 175 pilot trials.
- Maximum measured local speedup of approximately 3.50×.
- Distributed execution limited primarily by inter-VM communication costs, with no beneficial crossover within the tested grid sizes.

All source code, validation evidence, raw measurements, analysis scripts and experimental figures are included in the repository.

---

Parallel Programming Course — ESIB, Université Saint-Joseph de Beyrouth. Shoutout to Dr. Maroun Ayli.
