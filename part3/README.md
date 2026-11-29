# Part 3 — 2D MPI Block Decomposition

## Overview

Extension of the serial and 1D strip solvers with a 2D
Cartesian block decomposition for the explicit heat equation.

## Design choices

- MPI_Dims_create for balanced process-grid dimensions.
- MPI_Cart_create and MPI_Cart_shift for topology and neighbors.
- Balanced rectangular subdomains supporting uneven grid sizes.
- Four ghost layers with MPI_Sendrecv halo exchanges.
- MPI_Type_vector for non-contiguous column communication.
- Five-point stencil with double buffering.
- MPI_Gatherv for global field reconstruction.
- MPI_Wtime and MPI_MAX for parallel timing measurements.

Corner ghost cells are not exchanged because the five-point
stencil only requires horizontal and vertical neighbors.

## Build

Requirements: C++17, MPI and Python 3.

    make

## Execution examples

    ./heat --decomp serial --case 2 --N 128 --r 0.2 --steps 100

    mpirun -np 4 ./heat --decomp strips --case 2 --N 128 --r 0.2 --steps 100

    mpirun -np 4 ./heat --decomp blocks --case 2 --N 128 --r 0.2 --steps 100

Use --out filename.bin to save the final temperature field.

## Local validation

    python3 scripts/check_block_topology.py
    python3 scripts/check_block_phase2.py
    python3 scripts/check_block_phase3.py
    python3 scripts/check_block_phase4.py

## Distributed validation

The implementation was tested across three Ubuntu VMs
connected through Tailscale, with a total of 10 CPU slots
and heterogeneous x86-64 and ARM64 architectures.

Distributed configurations:

| Processes | Grid size N | Maximum neighbors |
|-----------|-------------|-------------------|
| 3         | 128         | 2                 |
| 4         | 512         | 2                 |
| 8         | 2048        | 3                 |
| 9         | 128         | 4                 |

All 150 Phase 3 local numerical comparisons passed.
All 12 distributed comparisons between serial, strips
and blocks were bit-for-bit identical.

The distributed checker requires passwordless SSH, a
hostfile and the PHASE4_BUILD and PHASE4_RESULTS environment
variables. The original configuration assumes heat-bilal
is the launching node and hosts rank 0.

## Communication modelling

Generate theoretical predictions:

    python3 scripts/predict_block_communication.py

Compare predictions against recorded measurements:

    python3 scripts/predict_block_communication.py --observed evidence/phase4/cluster.JMCkWy/communication.tsv

Blocks communicated faster in five of six configurations.
Both historical network scenarios correctly predicted
the faster decomposition in five of six configurations.

These preliminary five-step experiments are distinct from
the repeated performance benchmarks of Part 4.

## Timing methodology

Total, computation and communication times measure only
the numerical time loop, excluding initialization,
gathering and file output.

Parallel timing fields are independent maxima across ranks.

## Repository structure

- main.cpp: complete solver implementation.
- Makefile: build configuration.
- scripts/: validation and analysis tools.
- network/: network benchmark input data.
- evidence/: development checkpoints, regression tests,
  binary fields and distributed experimental results.

## Experimental evidence and privacy

Public experimental logs have been sanitized to remove
private network identifiers and personal filesystem paths.
Logical node labels are retained for reproducibility.

Original experimental evidence is retained privately.
Numerical results and binary temperature fields are preserved.

## Integrity verification

    sha256sum -c phase4_package.sha256
    sha256sum -c evidence/phase4/phase4_completed.sha256


## Why corner ghost cells are unnecessary

The five-point stencil accesses the central grid point
and its four immediate horizontal and vertical neighbors.
Consequently, only the four edge ghost layers need to
be exchanged between adjacent blocks.

Diagonal values are never accessed. Exchanging corner
ghost cells would therefore introduce unnecessary
communication overhead.

A nine-point stencil additionally accesses the four
diagonal neighbors and would require corner ghost values.

## Agreement between predictions and measurements

| P | N | Prediction 1 | Prediction 2 | Observed winner |
|---|---|---|---|---|
| 4 | 512 | Strips | Blocks | Blocks |
| 4 | 2048 | Blocks | Blocks | Blocks |
| 4 | 8192 | Blocks | Blocks | Blocks |
| 8 | 512 | Strips | Blocks | Strips |
| 8 | 2048 | Blocks | Blocks | Blocks |
| 8 | 8192 | Blocks | Blocks | Blocks |

Both historical network scenarios correctly predicted
the faster decomposition in five of six configurations.

Both scenarios agreed with measurements for every tested
configuration with N=2048 or N=8192.

For N=512, the winner depended on process count and
network conditions because message latency and the number
of communication partners become more significant relative
to the communicated data volume.

The model generally underestimated absolute communication
times. Possible explanations include network contention,
blocking communication delays, datatype processing and
variations in network latency and bandwidth.

These measurements are preliminary single-run comparisons,
rather than repeated scaling benchmarks.
