"""Check final CLI, timing and larger local fields on heat-bilal."""
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def run(mode, p, *args, diagnostic=False):
    cmd = ([] if mode == 'serial' else ['mpirun', '-np', str(p)]) + [
        './heat', '--decomp', mode, *args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, (cmd, result.stdout, result.stderr)
    lines = result.stdout.splitlines()
    summaries = [line for line in lines if line.startswith('decomp=')]
    assert len(summaries) == 1, (cmd, lines)
    if not diagnostic:
        assert len(lines) == 1, (cmd, lines)
    fields = dict(word.split('=', 1) for word in summaries[0].split())
    assert fields['decomp'] == mode and int(fields['P']) == p, fields
    total, comp, comm = [float(fields[k]) for k in ('t_total', 't_comp', 't_comm')]
    assert all(math.isfinite(t) and t >= 0 for t in (total, comp, comm)), fields
    # Independent maxima need not add up; each must fit within max total.
    assert max(comp, comm) <= total + 1e-9, fields
    if mode == 'blocks' and int(fields['steps']) == 0:
        assert total == comp == comm == 0, fields
    return fields, lines


f, _ = run('blocks', 4, '--case', 'V', '--N', '128', '--steps', '10')
assert all(math.isfinite(float(f[k])) for k in ('err_inf', 'err_l2_h'))
assert float(f['t_total']) > 0
print('PASS normal output: single summary, timings and Case V norms', flush=True)
run('blocks', 4, '--case', '2', '--N', '8', '--steps', '0')
print('PASS zero-step block timings', flush=True)
_, lines = run('blocks', 4, '--case', '2', '--N', '8', '--steps', '0',
               '--dump-block-topology', '--dump-block-init', '--check-block-halos', 'both', diagnostic=True)
for prefix, count in [('rank=', 4), ('BLOCK_INIT ', 8), ('BLOCK_COLUMN ', 4), ('BLOCK_HALO ', 4)]:
    selected = [line for line in lines if line.startswith(prefix)]
    assert len(selected) == count, (prefix, selected)
    if prefix == 'BLOCK_HALO ':
        assert all('mode=both status=PASS' in line for line in selected), selected
bad = subprocess.run(['./heat', '--decomp', 'serial', '--dump-block-topology'], capture_output=True, text=True, timeout=30)
assert bad.returncode != 0 and 'Block diagnostics require --decomp blocks' in bad.stderr
print('PASS opt-in diagnostics and invalid diagnostic flag rejected', flush=True)

with TemporaryDirectory(prefix='heat-phase4-') as directory:
    root = Path(directory)
    for n, case in [(512, '2'), (2048, 'V')]:
        args = ['--case', case, '--N', str(n), '--r', '0.2', '--steps', '10']
        summaries = {}
        for mode in ('serial', 'strips', 'blocks'):
            summaries[mode], _ = run(mode, 1 if mode == 'serial' else 4, *args, '--out', str(root / (mode + '.bin')))
        reference = (root / 'serial.bin').read_bytes()
        assert len(reference) == 8 * (n + 1)**2
        for mode in ('strips', 'blocks'):
            assert (root / (mode + '.bin')).read_bytes() == reference, (n, mode)
            for key in ('steps', 'r_actual', 'dt', 'final_time'):
                assert float(summaries[mode][key]) == float(summaries['serial'][key])
            if case == 'V':
                for key in ('err_inf', 'err_l2_h'):
                    assert math.isclose(float(summaries[mode][key]), float(summaries['serial'][key]), rel_tol=1e-12, abs_tol=1e-15), (mode, key)
        print(f'PASS N={n} case={case}: serial, strips and blocks byte-identical', flush=True)
print('PASS all local Phase 4 checks')
