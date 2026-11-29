import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'part4-results')
steps = json.loads((root / 'study.json').read_text())['steps']
with (root / 'summary.csv').open() as f:
    rows = list(csv.DictReader(f))

strong = [r for r in rows if r['study'] == 'strong']
speedups = []
for r in strong:
    assert r['model_status'] == 'ok'
    baseline = float(r['hady_serial_seconds']) / steps
    hosts = set(r['hosts'].split(';'))
    speedups.append({
        'N': int(r['n']),
        'P': int(r['p']),
        'mode': r['mode'],
        'mapping': r['mapping'],
        'machine_count': len(hosts),
        'scope': 'local' if len(hosts) == 1 else 'distributed',
        'serial_step_s': baseline,
        'measured_step_s': float(r['seconds_per_step']),
        'predicted_step_s': float(r['model_step_s']),
        'predicted_1us_step_s': float(r['model_1us_step_s']),
        'measured_speedup': baseline / float(r['seconds_per_step']),
        'predicted_speedup': baseline / float(r['model_step_s']),
        'predicted_1us_speedup': baseline / float(r['model_1us_step_s'])
    })


def write_csv(name, data):
    with (root / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def config(r):
    return f'{r["mode"]}/{r["mapping"]}/P={r["P"]}'


write_csv('predicted_speedup.csv', speedups)
sizes = sorted({r['N'] for r in speedups})
metrics = {
    'measured': 'measured_speedup',
    'predicted': 'predicted_speedup',
    'predicted_1us': 'predicted_1us_speedup'
}
crossover = []
for n in sizes:
    local = [r for r in speedups if r['N'] == n and r['scope'] == 'local']
    distributed = [r for r in speedups if r['N'] == n and r['scope'] == 'distributed']
    for scenario, key in metrics.items():
        best_local = max(local, key=lambda r: r[key])
        best_dist = max(distributed, key=lambda r: r[key])
        ls, ds = best_local[key], best_dist[key]
        crossover.append({
            'N': n,
            'scenario': scenario,
            'best_local_config': config(best_local),
            'best_local_speedup': ls,
            'best_distributed_config': config(best_dist),
            'best_distributed_speedup': ds,
            'distributed_vs_local_speedup': ds / ls,
            'distributed_beats_serial': ds > 1,
            'distributed_beats_local': ds > ls
        })
        print(f'N={n:5d} {scenario:14s} local={ls:.6f}x distributed={ds:.6f}x '
              f'crossover={"YES" if ds > ls else "NO"}')
write_csv('distributed_crossover.csv', crossover)

# Each curve independently selects its best configuration at each process count.
fig, axes = plt.subplots(1, len(sizes), figsize=(16, 5))
for ax, n in zip(axes, sizes):
    panel = [r for r in speedups if r['N'] == n]
    curves = [
        ('local', 'measured_speedup', 'Local measured'),
        ('distributed', 'measured_speedup', 'Distributed measured'),
        ('distributed', 'predicted_speedup', 'Distributed model'),
        ('distributed', 'predicted_1us_speedup', 'Distributed 1 us model')
    ]
    for scope, key, label in curves:
        group = [r for r in panel if r['scope'] == scope]
        ps = sorted({r['P'] for r in group})
        values = [max(r[key] for r in group if r['P'] == p) for p in ps]
        ax.plot(ps, values, marker='o', label=label)
    ax.axhline(1, color='gray', linestyle=':', label='Serial baseline')
    ax.set_yscale('log')
    ax.set_title(f'N = {n}')
    ax.set_xlabel('MPI processes')
    ax.set_ylabel('Speedup vs Hady serial')
    ax.set_xticks(range(1, 11))
    ax.grid(True, which='both', alpha=0.2)
    ax.legend(fontsize=8)
fig.suptitle('Best available speedup by process count')
fig.tight_layout()
fig.savefig(root / 'predicted_speedup.png', dpi=200)
plt.close(fig)
print('\nGenerated all three analysis artifacts.')
