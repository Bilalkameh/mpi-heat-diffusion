# Part 4 — Measurement conditions

## Recorded conditions

- Two recorded sessions: pilot and run. Both session `options.notes` fields are empty.
- Three Ubuntu VMs connected via Tailscale, with 4/4/2 allocated CPU slots and heterogeneous ARM64/x86-64 architectures (see `results/builds.json`).
- The original runner performs connectivity, route, toolchain and build checks before collecting trials, and launches one MPI job at a time without oversubscription.
- Fixed Case 2, r = 0.24, 50 measured timesteps, three repetitions; three-step pilots are separate. Actual rank maps, timestamps and min/median/max timings are preserved.
- Two first attempts failed during the campaign: weak scaling, blocks/node, P=7 (peer disconnected); strong scaling, blocks/node, P=9, N=8192 (MPI TCP connection failure). Both configurations were successfully retried. Failed logs are retained and excluded from successful timing medians.

## Conditions confirmed retrospectively by the team

| Condition | heat-hady | heat-bilal | heat-ali |
|---|---|---|---|
| Host network | Wi-Fi | Wi-Fi | Wi-Fi |
| Laptop connected to AC power | Yes | Yes | Yes |
| Competing applications | Mostly closed | Mostly closed | Mostly closed |
| Power profile and background load | Not measured | Not measured | Not measured |
| Direct vs relay during Part 4 | Not recorded | Not recorded | Not recorded |

These conditions were confirmed by the team after the experiments, rather than recorded in the original session notes. Background applications were mostly closed, but background activity was not fully controlled or quantified.

## Historical Tailscale connection evidence

The archived Part 0 connectivity logs show the following:

| Link | Log | Recorded replies |
|---|---|---|
| Hady–Ali | `hady-ali-link.txt` | 10 via DERP Paris |
| Bilal–Ali (first test) | `bilal-ali-link.txt` | 10 via DERP Paris |
| Hady–Bilal | `hady-bilal-link.txt` | 10 via DERP Paris |
| Bilal–Ali (second test) | `bilal-ali-link-run2.txt` | 3 via DERP Frankfurt, then 1 direct |

These observations establish historical routing variability and frequent relay use in the network characterization campaign. They do not establish the path taken during individual Part 4 trials. The Part 4 preflight verifies that peer routes use `tailscale0`, but does not record direct/DERP status. Historical connectivity is relevant context for the fitted network parameters, not proof that the same routing persisted throughout the later scaling study.

The two failed measurement attempts, observed timing spread, Wi-Fi connectivity, unquantified background load and unknown per-trial Tailscale routing should be considered when interpreting scaling and model accuracy. Their individual effects were not isolated experimentally.
