# Part 0 — MPI cluster and network measurements

Three Ubuntu VMs share a Tailscale network. Open MPI launches remote ranks with SSH as the `mpi` user. The launch commands select `tailscale0` for MPI control and TCP data traffic. The [hostfile](hosts) assigns one slot per configured vCPU.

| VM | Architecture | vCPUs / MPI slots |
| --- | --- | ---: |
| `heat-hady` | ARM64 | 4 |
| `heat-bilal` | x86-64 | 4 |
| `heat-ali` | x86-64 | 2 |
| **Total** | | **10** |

## Build and check the launch

Run the commands from the repository's `part0/` directory. Each VM needs OpenSSH, Tailscale, Open MPI, and a C++17 compiler. Use the same Open MPI release on all three VMs. The later benchmark preflight recorded Open MPI 4.1.6 on all three.

On each VM, verify passwordless SSH to the other two using their Tailscale hostnames.

```bash
for peer in heat-hady heat-bilal heat-ali; do
  if [ "$peer" != "$(hostname -s)" ]; then
    ssh -o BatchMode=yes -o ConnectTimeout=8 "mpi@$peer" hostname -s
  fi
done
```

Build the two programs locally on each VM so the executables match its CPU architecture. Keep the project at the same absolute path on all three VMs.

```bash
mpic++ -std=c++17 -O2 -ffp-contract=off hello.cpp -o hello
mpic++ -std=c++17 -O2 -ffp-contract=off pingpong.cpp -o pingpong
```

On the launching VM, run the hostname and MPI hello checks.

```bash
mpi_tcp=(mpirun --mca oob_tcp_if_include tailscale0
                --mca btl_tcp_if_include tailscale0
                --mca btl tcp,self)

"${mpi_tcp[@]}" --hostfile hosts -np 10 hostname
"${mpi_tcp[@]}" --hostfile hosts -np 10 "$PWD/hello"
```

Expect four hostname lines for Hady, four for Bilal, and two for Ali. The hello program should report ranks 0 through 9, each with `size=10`. Output order can vary.

## Reproduce the ping-pong measurements

[**pingpong.cpp**](pingpong.cpp) uses exactly two MPI ranks. Rank 0 times a round trip and divides it by two for the one-way time in seconds. The benchmark tests all 22 powers of two from 8 B through 16 MiB. Measured rows are written to standard output as CSV. Rank placement is written to standard error.

For a same-VM reference, run both ranks on Hady using Open MPI's default local transport.

```bash
mkdir -p results-reproduced
mpirun --host heat-hady:2 -np 2 "$PWD/pingpong" \
  > results-reproduced/hady-local.csv
```

For a cross-VM run, launch from the first VM in the pair and put one rank on each VM. Here is Hady–Bilal. Run Hady–Ali from Hady and Bilal–Ali from Bilal with the corresponding hostname and output filename.

```bash
mkdir -p results-reproduced
tailscale ping --c 10 heat-bilal | tee results-reproduced/hady-bilal-link.txt
"${mpi_tcp[@]}" --host heat-hady:1,heat-bilal:1 --map-by ppr:1:node \
  -np 2 "$PWD/pingpong" > results-reproduced/hady-bilal.csv
```

Define `mpi_tcp` in the launcher shell as shown above before running a cross-VM benchmark.

## Recorded results

The fitted one-way message time is `t(m) = t_s + m*t_w`, with `m` in bytes. [**fit_network.py**](fit_network.py) estimates latency `t_s` from the median through 128 bytes and fits the slope `t_w` using messages of at least 1 MiB. Bandwidth is `1/t_w` in bytes per second, converted to decimal MB/s below.

```bash
python3 fit_network.py results_part0/*.csv
```

| Run | One-way latency (ms) | Bandwidth (MB/s) | Path seen in the link probe |
| --- | ---: | ---: | --- |
| [Hady → Hady](results_part0/hady-local.csv) | 0.000331 | 5934.479 | Same VM |
| [Hady → Bilal](results_part0/hady-bilal.csv) | 8.829 | 0.106 | [DERP](results_part0/hady-bilal-link.txt) |
| [Hady → Ali](results_part0/hady-ali.csv) | 20.145 | 0.127 | [DERP](results_part0/hady-ali-link.txt) |
| [Bilal → Ali, original](results_part0/bilal-ali.csv) | 91.372 | 0.162 | [DERP](results_part0/bilal-ali-link.txt) |
| [Bilal → Ali, repeat](results_part0/bilal-ali-run2.csv) | 18.344 | 0.274 | [DERP initially, then direct](results_part0/bilal-ali-link-run2.txt) |

The path column describes the saved Tailscale probes. A probe records the route it used at that moment. The CSV fits represent the timed MPI exchanges. The same-VM bandwidth measures local MPI message transfer.
