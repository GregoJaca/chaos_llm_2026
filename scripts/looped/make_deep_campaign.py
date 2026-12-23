import json
from pathlib import Path

OUT = Path(r'C:\Users\hjaca\AppData\Local\Temp\opencode\deep_campaign_queues')
OUT.mkdir(parents=True, exist_ok=True)
SPARK = '/home/grego/LLM/looped_runs/deep_campaign'
X11 = '/home/grego/LLM/looped_runs_x11/deep_campaign'

BROAD = {
    'ouro14_fp32': (16, 600, 8),
    'ouro26_fp32': (16, 500, 4),
    'huginn_fp32': (24, 600, 8),
    'sensenova_fp32': (12, 600, 8),
    'inkling_fp32': (8, 800, 8),
    'inkling_base_fp32': (8, 800, 8),
}
STATE_N = {'ouro14_fp32': 800, 'ouro26_fp32': 600, 'huginn_fp32': 800,
           'sensenova_fp32': 800, 'inkling_fp32': 1000, 'inkling_base_fp32': 1000}
KEY_R = {
    'ouro14_fp32': [2, 5, 8], 'ouro26_fp32': [4, 8, 12], 'huginn_fp32': [4, 8, 16],
    'sensenova_fp32': [2, 4, 8], 'inkling_fp32': [3, 5], 'inkling_base_fp32': [3, 5],
}
ALPHA_R = {
    'ouro14_fp32': [2, 4, 6, 8, 10, 12], 'ouro26_fp32': [2, 4, 8, 12],
    'huginn_fp32': [2, 4, 8, 16], 'sensenova_fp32': [2, 4, 8],
    'inkling_fp32': [2, 3, 5], 'inkling_base_fp32': [2, 3, 5],
}
ALL_R = {
    'ouro14_fp32': list(range(1, 9)), 'ouro26_fp32': [1, 2, 4, 8, 12],
    'huginn_fp32': [2, 4, 8, 16], 'sensenova_fp32': [1, 2, 4, 8],
    'inkling_fp32': list(range(1, 7)), 'inkling_base_fp32': list(range(1, 7)),
}
LAYERS = {'ouro14_fp32': 24, 'ouro26_fp32': 48, 'huginn_fp32': 8,
          'sensenova_fp32': 32, 'inkling_fp32': 24, 'inkling_base_fp32': 24}


def job(tag, root, phase, *, mode, R, r=0.001, prompt=0, steps=800, dirs=8,
        seed=7101, temp=1.0, alpha=1.0, minimal=True, states=False, readout_only=True,
        all_rows=False, no_lp=True, save_layers=''):
    suffix = ''
    if phase == 'alpha_sweep':
        suffix = f'/a{alpha:g}'
    elif phase in ('temp_phase', 'temp_phase_rand'):
        suffix = f'/T{temp:g}'
    elif phase == 'R_key_seed':
        suffix = f'/s{seed}'
    return dict(mode=mode, prompt='@prompts_long2.txt', prompt_index=prompt,
                steps=steps, dirs=dirs, R=R, r=r, seed=seed, temp=temp,
                loop_alpha=alpha, no_lp=no_lp, minimal=minimal,
                save_states=states, save_readout_only=readout_only,
                save_all_rows=all_rows, save_layers=save_layers,
                out=f'{root}/{tag}/p{prompt}/{phase}/R{R}{suffix}/{mode}')


def write(name, rows):
    p = OUT / name
    p.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    print(name, len(rows))


# Spark broad R grids: three prompts, both modes, fast telemetry.
for tag, (rmax, steps, dirs) in BROAD.items():
    rows = [job(tag, SPARK, 'R_sweep', mode=m, R=R, prompt=p, steps=steps, dirs=dirs)
            for p in range(3) for R in range(1, rmax + 1) for m in ('ar', 'loop')]
    write(f'camp_R_{tag}.jsonl', rows)

# Spark state grids: prompt 0, readout-only states for geometry and periodicity.
for tag, (rmax, _, _) in BROAD.items():
    rows = [job(tag, SPARK, 'R_states', mode=m, R=R, steps=STATE_N[tag], dirs=8,
                minimal=False, states=True, readout_only=True)
            for R in range(1, rmax + 1) for m in ('ar', 'loop')]
    write(f'camp_states_{tag}.jsonl', rows)

# Key-cell direction and seed replication.
for tag, Rs in KEY_R.items():
    rows = [job(tag, SPARK, 'R_key_seed', mode=m, R=R, steps=800, dirs=16,
                seed=s, minimal=False)
            for R in Rs for s in (7101, 7102, 7103) for m in ('ar', 'loop')]
    write(f'camp_key_{tag}.jsonl', rows)

# Continuous-feedback interpolation alpha.
for tag, Rs in ALPHA_R.items():
    rows = [job(tag, SPARK, 'alpha_sweep', mode='loop', R=R, steps=800, dirs=8,
                alpha=a, minimal=False)
            for R in Rs for a in (0.25, 0.5, 0.75)]
    write(f'camp_alpha_{tag}.jsonl', rows)

# High-temperature trained and random controls.
for tag in ('ouro14_fp32', 'ouro26_fp32', 'inkling_fp32', 'inkling_base_fp32'):
    R = 2 if tag == 'sensenova_fp32' else (3 if tag.startswith('inkling') else 4)
    rows = [job(tag, SPARK, 'temp_phase', mode='loop', R=R, r=0.01, steps=800, dirs=8,
                temp=T, minimal=False, states=(T in (1.0, 2.0, 4.0)), readout_only=True)
            for T in (0.5, 1.0, 2.0, 4.0, 8.0)]
    write(f'camp_temp_{tag}.jsonl', rows)
for tag in ('ouro14_fp32', 'ouro26_fp32'):
    rows = [job(tag, SPARK, 'temp_phase_rand', mode='loop', R=4, r=0.01, steps=800, dirs=8,
                temp=T, minimal=False, states=(T in (1.0, 2.0, 4.0)), readout_only=True)
            for T in (0.5, 1.0, 2.0, 4.0, 8.0)]
    write(f'camp_temp_rand_{tag}.jsonl', rows)

# Dense layer-by-pass time series at selected transition cells.
for tag, Rs in KEY_R.items():
    rows = [job(tag, SPARK, 'layer_time', mode=m, R=R, steps=400, dirs=8,
                minimal=True, no_lp=False, save_layers=','.join(str(i) for i in range(LAYERS[tag])))
            for R in Rs for m in ('ar', 'loop')]
    write(f'camp_layer_{tag}.jsonl', rows)

# All-row perturbation subspaces at selected R.
for tag, Rs in ALL_R.items():
    rows = [job(tag, SPARK, 'all_rows', mode=m, R=R, steps=400, dirs=8,
                minimal=True, states=True, readout_only=True, all_rows=True)
            for R in Rs for m in ('ar', 'loop')]
    write(f'camp_allrows_{tag}.jsonl', rows)

# x11 broad Ouro-1.4B grid and feedback interpolation.
rows = [job('ouro14_fp32', X11, 'R_sweep', mode=m, R=R, prompt=p, steps=600, dirs=4)
        for p in range(3) for R in range(1, 25) for m in ('ar', 'loop')]
write('x11_camp_R_ouro14_fp32.jsonl', rows)
rows = [job('ouro14_fp32', X11, 'alpha_sweep', mode='loop', R=R, steps=600, dirs=4,
            alpha=a, minimal=True)
        for R in (2, 4, 6, 8, 10, 12, 16, 20, 24) for a in (0.25, 0.5, 0.75)]
write('x11_camp_alpha_ouro14_fp32.jsonl', rows)
rows = [job('ouro14_fp32', X11, 'R_key_seed', mode=m, R=R, steps=600, dirs=4,
            seed=s, minimal=False)
        for R in (2, 5, 8, 12, 16, 20, 24) for s in (7101, 7102, 7103) for m in ('ar', 'loop')]
write('x11_camp_key_ouro14_fp32.jsonl', rows)
rows = [job('ouro14_fp32', X11, 'temp_phase', mode='loop', R=4, r=0.01, steps=600, dirs=4,
            temp=T, minimal=False) for T in (0.5, 1.0, 2.0, 4.0, 8.0)]
write('x11_camp_temp_ouro14_fp32.jsonl', rows)
rows = [job('ouro14_fp32', X11, 'temp_phase_rand', mode='loop', R=4, r=0.01, steps=600, dirs=4,
            temp=T, minimal=False) for T in (0.5, 1.0, 2.0, 4.0, 8.0)]
write('x11_camp_temp_rand_ouro14_fp32.jsonl', rows)
