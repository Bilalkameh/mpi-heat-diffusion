"""Reproduce Task 8.2 estimates with Part 0 fits, optionally using observed rank placement."""
import argparse
import csv
import math
import statistics
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--network', type=Path, default=Path('network'))
parser.add_argument('--observed', type=Path, help='communication.tsv from cluster checks')
args = parser.parse_args()


def fit(name):
    with (args.network / name).open(newline='') as f:
        rows = [(int(r['bytes']), float(r['oneway_s'])) for r in csv.DictReader(f)]
    assert [m for m, _ in rows] == [2**k for k in range(3, 25)]
    assert all(math.isfinite(t) and t > 0 for _, t in rows)
    ts = statistics.median(t for m, t in rows if m <= 128)
    large = [(m, t) for m, t in rows if m >= 2**20]
    tw = sum(m * (t - ts) for m, t in large) / sum(m*m for m, t in large)
    assert tw > 0
    return ts, tw


files = ['hady-local.csv', 'hady-bilal.csv', 'hady-ali.csv', 'bilal-ali.csv', 'bilal-ali-run2.csv']
fits = {name: fit(name) for name in files}
print('Part 0 fitted link parameters (decimal MB/s)')
for name, (ts, tw) in fits.items():
    print(f'{name}: latency_ms={ts*1000:.6f} bandwidth_MB_s={1e-6/tw:.6f}')


def link(a, b, scenario):
    if a == b:
        return fits['hady-local.csv']
    pair = frozenset((a, b))
    name = {frozenset(('heat-bilal', 'heat-hady')): 'hady-bilal.csv',
            frozenset(('heat-hady', 'heat-ali')): 'hady-ali.csv',
            frozenset(('heat-bilal', 'heat-ali')): scenario}[pair]
    return fits[name]


def partition(n, p, c):
    q, r = divmod(n-1, p)
    return q + int(c < r)


def estimate(n, p, placement, scenario, mode):
    px = max(d for d in range(1, p+1) if p % d == 0 and d <= math.isqrt(p))
    px, py = p // px, px
    costs = []
    for rank in range(p):
        if mode == 'strips':
            neighbors = [(r, 8*(n+1)) for r in (rank-1, rank+1) if 0 <= r < p]
        else:
            x, y = divmod(rank, py)
            nx, ny = partition(n, px, x), partition(n, py, y)
            neighbors = []
            for r, valid, payload in [(rank-py, x>0, 8*ny), (rank+py, x+1<px, 8*ny),
                                      (rank-1, y>0, 8*nx), (rank+1, y+1<py, 8*nx)]:
                if valid:
                    neighbors.append((r, payload))
        costs.append(sum(ts + m*tw for r, m in neighbors for ts, tw in [link(placement[rank], placement[r], scenario)]))
    return max(costs)*1000


if args.observed:
    with args.observed.open(newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
else:
    hosts = ['heat-bilal', 'heat-hady', 'heat-ali']
    rows = [dict(P=p, N=n, rank_hosts=','.join(hosts[k%3] for k in range(p)))
            for p in (4, 8) for n in (512, 2048, 8192)]
print('\nEstimates in ms/step; max over ranks, one fitted cost per face.')
print('P\tN\tscenario\tstrips_pred\tblocks_pred\tpredicted_faster\tstrips_obs\tblocks_obs\tobserved_faster\trank_hosts')
for row in rows:
    p, n = int(row['P']), int(row['N'])
    placement = row['rank_hosts'].split(',')
    assert len(placement) == p
    for scenario in ('bilal-ali.csv', 'bilal-ali-run2.csv'):
        s, b = (estimate(n,p,placement,scenario,mode) for mode in ('strips','blocks'))
        so, bo = row.get('strips_ms_per_step',''), row.get('blocks_ms_per_step','')
        winner = lambda x,y: 'strips' if x<y else 'blocks' if x>y else 'tie'
        observed = winner(float(so),float(bo)) if so and bo else ''
        print(f'{p}\t{n}\t{scenario}\t{s:.3f}\t{b:.3f}\t{winner(s,b)}\t{so}\t{bo}\t{observed}\t{row["rank_hosts"]}')
